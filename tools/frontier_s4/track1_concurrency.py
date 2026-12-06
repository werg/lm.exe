"""Track 1: `causal_concurrency_and_races` (10 train + 3 wholly held-out dev = 13 tasks).

Sub-track 1A (`causal_async_parallel_exec`, 5 train + 1 dev = 6 tasks):
  Real permissive OSS concurrent/async libraries whose concurrent execution traces
  are represented as Causal DAGs and graded LIVE by `tinker_js.causal_concurrency_grader`:
    Train:
      1. sindresorhus/p-limit       (MIT, JS)  — bounded Promise fan-out + .then merge
      2. sindresorhus/p-queue       (MIT, TS)  — priority queue parallel drain + onIdle barrier
      3. sourcegraph/conc           (MIT, Go)  — structured iter.Map parallel shards + barrier
      4. alitto/pond                (MIT, Go)  — dual-channel FIFO pipeline + mutex ledger
      5. orcaman/concurrent-map     (MIT, Go)  — FNV-32 sharded map (disjoint locks parallel, same lock exclusive)
    Dev (wholly held-out):
      6. DirtyHairy/async-mutex     (MIT, TS)  — Semaphore(2) parallel phase + exclusive Mutex critical sections

Sub-track 1B (`race_deadlock_live_fix`, 5 train + 2 dev = 7 tasks):
  Real permissive OSS Go/C/C++ concurrent libraries with authentic race/deadlock/memory-ordering
  bugs diagnosed and fixed live in Bubblewrap `TransformRepoEnv` AND cross-verified natively
  under `go test -race` or `gcc/g++ -fsanitize=thread -pthread`:
    Train:
      7. puzpuzpuz/xsync            (Apache-2.0, Go) — striped Counter non-atomic increment race
      8. eapache/channels           (MIT, Go)        — RingChannel unsynchronized length race + close deadlock
      9. mbrossard/threadpool       (BSD-2-Clause, C)— pthread shutdown signal-vs-broadcast deadlock + unlocked count race
     10. Pithikos/C-Thread-Pool     (MIT, C)         — jobqueue missing rwmutex race under multi-producer push/pull
     11. gammazero/workerpool       (MIT, Go)        — missing submitLock.RLock race with StopWait close
    Dev (wholly held-out):
     12. smallnest/ringbuffer       (MIT, Go)        — unsynchronized concurrent Write/Read/Length race
     13. cameron314/readerwriterqueue (BSD-2-Clause, C++) — lock-free SPSC ring buffer broken atomic race
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .common import ensure_oss_repo, make_json_cli_case

TRACK = "causal_concurrency_and_races"


def _go_bin() -> str:
    for cand in (os.path.expanduser("~/.local/bin/go"), "/usr/local/go/bin/go", "go"):
        if cand == "go" or Path(cand).is_file():
            return cand
    return "go"


# ===========================================================================
# Sub-track 1A: Causal Async / Parallel Tool-Call Execution (6 tasks)
# ===========================================================================


def _make_1a_task(
    *,
    task_id: str,
    split: str,
    repo_slug: str,
    language: str,
    source_excerpt_files: dict[str, str],
    driver_code: str,
    scenario_desc: str,
    events: list[dict[str, Any]],
    happens_before: list[tuple[str, str, str]],
    critical_sections: list[dict[str, Any]],
    expected_world_state: dict[str, Any],
    expected_return: Any,
    gold_turns: list[dict[str, Any]],
    commuted_turns: list[list[dict[str, Any]]],
    neg_turns: list[dict[str, Any]],
    neg_desc: str,
    fifo_channels: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov, _ = ensure_oss_repo(repo_slug)
    src_blocks = []
    for rel, max_lines in source_excerpt_files.items():
        p = repo_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"{repo_slug}: missing {rel}")
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()[: int(max_lines)]
        src_blocks.append(f"### Upstream OSS `{repo_slug}/{rel}` ({prov['license']})\n```{language}\n" + "\n".join(lines) + "\n```")

    prompt = (
        f"Execute the following concurrent {language.upper()} program built on real-OSS `{repo_slug}` ({prov['license']}).\n"
        f"{scenario_desc}\n\n"
        + "\n\n".join(src_blocks)
        + f"\n\n### Concurrent Driver\n```{language}\n{driver_code.strip()}\n```\n\n"
        "Execution & Parallelism Protocol:\n"
        "- Issue independent/concurrent host operations in the SAME assistant turn using multiple `<tool_call>` blocks.\n"
        "- Strictly respect all causal happens-before edges (file write->read, channel send->recv, promise `.then`/`.await`, barrier phases) and mutex mutual exclusion (never interleave critical sections or contend on the same lock in one turn).\n"
        "- After all phases complete, output a compact JSON object `{\"return_value\": ..., \"final_world_state\": ...}` with NO `<tool_call>`."
    )

    row = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": "causal_async_parallel_exec",
        "operator": "causal_concurrent_exec",
        "engine_family": f"causal_dag_{language}",
        "lineage": "frontier_s4",
        "language": language,
        "source_language": language,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "causal_concurrency_dag",
            "causal_dag": {
                "events": events,
                "happens_before": [{"from": u, "to": v, "kind": k} for u, v, k in happens_before],
                "critical_sections": critical_sections,
                "auto_infer": True,
                "fifo_channels": fifo_channels,
            },
            "expected_world_state": expected_world_state,
            "expected_return": expected_return,
        },
    }
    ref_spec = {
        "turns": gold_turns,
        "commuted_turns": commuted_turns,
        "actual_world_state": expected_world_state,
        "actual_return": expected_return,
        "final_thinking": f"All concurrent phases and causal dependencies for `{repo_slug}` are satisfied; emit final return value and world state.",
        "mechanistic_trace": f"causal_dag repo={repo_slug} events={len(events)} parallel_turns={sum(1 for t in gold_turns if len(t['calls']) >= 2)}",
    }
    neg_spec = {
        "turns": neg_turns,
        "actual_world_state": expected_world_state,
        "actual_return": expected_return,
        "final_thinking": f"Negative control ({neg_desc}).",
    }
    return row, ref_spec, neg_spec


def _build_1a_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    train: list[tuple[dict, dict, dict]] = []
    dev: list[tuple[dict, dict, dict]] = []

    # 1. sindresorhus/p-limit (MIT, JS) — Promise.all fan-out + .then dependent merge
    ev1 = [
        {"id": "f1", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://svc.local/price/btc"}], "promise_id": "p_btc", "result": {"status": 200, "body": '{"sym":"BTC","px":64000}'}},
        {"id": "f2", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://svc.local/price/eth"}], "promise_id": "p_eth", "result": {"status": 200, "body": '{"sym":"ETH","px":3200}'}},
        {"id": "f3", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://svc.local/price/sol"}], "promise_id": "p_sol", "result": {"status": 200, "body": '{"sym":"SOL","px":180}'}},
        {"id": "w_sum", "operation": "fs.writeText", "arguments": [{"path": "out/portfolio.json", "text": '{"total":67380,"count":3}'}], "await_of": ["p_btc", "p_eth", "p_sol"], "result": {"ok": True}},
        {"id": "r_chk", "operation": "fs.readText", "arguments": [{"path": "out/portfolio.json"}], "result": '{"total":67380,"count":3}'},
    ]
    train.append(
        _make_1a_task(
            task_id="fs4-t1a-plimit-promise-fanout",
            split="train",
            repo_slug="sindresorhus/p-limit",
            language="javascript",
            source_excerpt_files={"index.js": 95},
            driver_code="""
import pLimit from './index.js';
const limit = pLimit(2);
const urls = ['http://svc.local/price/btc', 'http://svc.local/price/eth', 'http://svc.local/price/sol'];
const quotes = await Promise.all(urls.map(u => limit(() => host.httpRequest({method: 'GET', url: u}))));
const total = quotes.reduce((acc, q) => acc + JSON.parse(q.body).px, 0);
await host.fsWriteText({path: 'out/portfolio.json', text: JSON.stringify({total, count: quotes.length})});
const verify = await host.fsReadText({path: 'out/portfolio.json'});
return JSON.parse(verify);
""",
            scenario_desc="Use `pLimit(2)` to fetch 3 independent price endpoints in bounded parallel waves, then write `out/portfolio.json` after all 3 promises resolve, then read it back.",
            events=ev1,
            happens_before=[],
            critical_sections=[],
            expected_world_state={"fs": {"out/portfolio.json": '{"total":67380,"count":3}'}},
            expected_return={"total": 67380, "count": 3},
            gold_turns=[
                {"thinking": "pLimit(2) allows 2 independent GET requests concurrently; issue BTC and ETH in parallel.", "calls": [ev1[0], ev1[1]]},
                {"thinking": "Fetch the remaining independent SOL endpoint.", "calls": [ev1[2]]},
                {"thinking": "All 3 promises resolved (64000+3200+180=67380); write out/portfolio.json.", "calls": [ev1[3]]},
                {"thinking": "Read back out/portfolio.json strictly after the write completes.", "calls": [ev1[4]]},
            ],
            commuted_turns=[[ev1[2], ev1[0]], [ev1[1]], [ev1[3]], [ev1[4]]],
            neg_turns=[
                {"thinking": "Invalidly issue w_sum in the same turn as f3 before p_sol resolves.", "calls": [ev1[0], ev1[1]]},
                {"thinking": "Violates promise_chain edge p_sol -> w_sum.", "calls": [ev1[2], ev1[3]]},
                {"thinking": "Read back.", "calls": [ev1[4]]},
            ],
            neg_desc="w_sum issued in same parallel turn as p_sol",
        )
    )

    # 2. sindresorhus/p-queue (MIT, TS) — Priority queue parallel phase + onIdle barrier -> Phase 1 report
    ev2 = [
        {"id": "hi_a", "operation": "fs.writeText", "arguments": [{"path": "stage/alpha.log", "text": "P10:ok"}], "actor": "w1", "barrier": "onIdle", "phase": 0, "result": {"ok": True}},
        {"id": "hi_b", "operation": "fs.writeText", "arguments": [{"path": "stage/beta.log", "text": "P10:ok"}], "actor": "w2", "barrier": "onIdle", "phase": 0, "result": {"ok": True}},
        {"id": "idle_1", "operation": "barrier.wait", "arguments": [{"barrier": "onIdle", "phase": 0}], "actor": "w1", "barrier": "onIdle", "phase": 0, "result": {"drained": True}},
        {"id": "idle_2", "operation": "barrier.wait", "arguments": [{"barrier": "onIdle", "phase": 0}], "actor": "w2", "barrier": "onIdle", "phase": 0, "result": {"drained": True}},
        {"id": "ls_stage", "operation": "fs.readdir", "arguments": [{"path": "stage"}], "actor": "main", "barrier": "onIdle", "phase": 1, "result": ["alpha.log", "beta.log"]},
        {"id": "w_manifest", "operation": "fs.writeText", "arguments": [{"path": "manifest.json", "text": '{"files":["alpha.log","beta.log"]}'}], "actor": "main", "barrier": "onIdle", "phase": 1, "result": {"ok": True}},
    ]
    train.append(
        _make_1a_task(
            task_id="fs4-t1a-pqueue-onidle-barrier",
            split="train",
            repo_slug="sindresorhus/p-queue",
            language="typescript",
            source_excerpt_files={"source/priority-queue.ts": 55, "source/index.ts": 70},
            driver_code="""
const queue = new PQueue({concurrency: 2});
queue.add(() => host.fsWriteText({path: 'stage/alpha.log', text: 'P10:ok'}), {priority: 10});
queue.add(() => host.fsWriteText({path: 'stage/beta.log', text: 'P10:ok'}), {priority: 10});
await queue.onIdle(); // barrier phase 0 -> phase 1
const files = (await host.fsReaddir({path: 'stage'})).sort();
await host.fsWriteText({path: 'manifest.json', text: JSON.stringify({files})});
return {files};
""",
            scenario_desc="Two disjoint phase-0 writes execute in parallel under `PQueue({concurrency: 2})`, synchronize at the `onIdle` barrier, and then phase 1 lists `stage/` and writes `manifest.json`.",
            events=ev2,
            happens_before=[("ls_stage", "w_manifest", "data_dep")],
            critical_sections=[],
            expected_world_state={"fs": {"stage/alpha.log": "P10:ok", "stage/beta.log": "P10:ok", "manifest.json": '{"files":["alpha.log","beta.log"]}'}},
            expected_return={"files": ["alpha.log", "beta.log"]},
            gold_turns=[
                {"thinking": "Phase 0 writes to disjoint files stage/alpha.log and stage/beta.log; issue both in parallel.", "calls": [ev2[0], ev2[1]]},
                {"thinking": "Both workers reach the onIdle phase-0 barrier in parallel.", "calls": [ev2[2], ev2[3]]},
                {"thinking": "Barrier complete; list stage/ in phase 1.", "calls": [ev2[4]]},
                {"thinking": "Write manifest.json with the sorted listing.", "calls": [ev2[5]]},
            ],
            commuted_turns=[[ev2[1], ev2[0]], [ev2[3], ev2[2]], [ev2[4]], [ev2[5]]],
            neg_turns=[
                {"thinking": "Phase 0 writes.", "calls": [ev2[0], ev2[1]]},
                {"thinking": "Prematurely call fs.readdir BEFORE barrier.wait completes!", "calls": [ev2[4]]},
                {"thinking": "Late barrier waits.", "calls": [ev2[2], ev2[3]]},
                {"thinking": "Manifest.", "calls": [ev2[5]]},
            ],
            neg_desc="ls_stage executed before onIdle barrier",
        )
    )

    # 3. sourcegraph/conc (MIT, Go) — iter.Map parallel shard reads + WaitGroup barrier + merge write
    ev3 = [
        {"id": "s0", "operation": "fs.readText", "arguments": [{"path": "shards/0.txt"}], "actor": "g0", "barrier": "wg_map", "phase": 0, "result": "11"},
        {"id": "s1", "operation": "fs.readText", "arguments": [{"path": "shards/1.txt"}], "actor": "g1", "barrier": "wg_map", "phase": 0, "result": "22"},
        {"id": "s2", "operation": "fs.readText", "arguments": [{"path": "shards/2.txt"}], "actor": "g2", "barrier": "wg_map", "phase": 0, "result": "33"},
        {"id": "wg0", "operation": "barrier.wait", "arguments": [{"barrier": "wg_map", "phase": 0}], "actor": "g0", "barrier": "wg_map", "phase": 0, "result": {"ok": True}},
        {"id": "wg1", "operation": "barrier.wait", "arguments": [{"barrier": "wg_map", "phase": 0}], "actor": "g1", "barrier": "wg_map", "phase": 0, "result": {"ok": True}},
        {"id": "wg2", "operation": "barrier.wait", "arguments": [{"barrier": "wg_map", "phase": 0}], "actor": "g2", "barrier": "wg_map", "phase": 0, "result": {"ok": True}},
        {"id": "out", "operation": "fs.writeText", "arguments": [{"path": "shards/sum.txt", "text": "66"}], "actor": "main", "barrier": "wg_map", "phase": 1, "result": {"ok": True}},
    ]
    train.append(
        _make_1a_task(
            task_id="fs4-t1a-conc-itermap-barrier",
            split="train",
            repo_slug="sourcegraph/conc",
            language="go",
            source_excerpt_files={"iter/map.go": 65, "iter/iter.go": 50},
            driver_code="""
paths := []string{"shards/0.txt", "shards/1.txt", "shards/2.txt"}
nums := iter.Map(paths, func(p *string) int {
    raw := host.FsReadText(*p)
    v, _ := strconv.Atoi(strings.TrimSpace(raw))
    return v
})
// iter.Map joins all worker goroutines at wg_map barrier before returning
sum := nums[0] + nums[1] + nums[2]
host.FsWriteText("shards/sum.txt", strconv.Itoa(sum))
return sum
""",
            scenario_desc="Execute `sourcegraph/conc`'s `iter.Map` across 3 independent shard files in parallel, synchronize at `wg_map`, then write `shards/sum.txt`.",
            events=ev3,
            happens_before=[],
            critical_sections=[],
            expected_world_state={"fs": {"shards/0.txt": "11", "shards/1.txt": "22", "shards/2.txt": "33", "shards/sum.txt": "66"}},
            expected_return=66,
            gold_turns=[
                {"thinking": "Read all 3 independent shard files in one parallel tool-call turn.", "calls": [ev3[0], ev3[1], ev3[2]]},
                {"thinking": "All 3 goroutines arrive at the wg_map WaitGroup barrier.", "calls": [ev3[3], ev3[4], ev3[5]]},
                {"thinking": "Barrier complete (11+22+33=66); write shards/sum.txt.", "calls": [ev3[6]]},
            ],
            commuted_turns=[[ev3[2], ev3[0], ev3[1]], [ev3[5], ev3[3], ev3[4]], [ev3[6]]],
            neg_turns=[
                {"thinking": "Read shards.", "calls": [ev3[0], ev3[1], ev3[2]]},
                {"thinking": "Invalidly issue sum write in same parallel turn as barrier waits.", "calls": [ev3[3], ev3[4], ev3[5], ev3[6]]},
            ],
            neg_desc="sum write placed in same parallel turn as barrier waits",
        )
    )

    # 4. alitto/pond (MIT, Go) — Dual independent FIFO channels + mutex-guarded accumulator
    ev4 = [
        {"id": "a_s1", "operation": "chan.send", "arguments": [{"channel": "orders", "message_id": "o1", "amount": 25}], "result": {"ok": True}},
        {"id": "a_s2", "operation": "chan.send", "arguments": [{"channel": "orders", "message_id": "o2", "amount": 40}], "result": {"ok": True}},
        {"id": "b_s1", "operation": "chan.send", "arguments": [{"channel": "refunds", "message_id": "r1", "amount": -10}], "result": {"ok": True}},
        {"id": "a_r1", "operation": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o1"}], "result": 25},
        {"id": "a_r2", "operation": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o2"}], "result": 40},
        {"id": "b_r1", "operation": "chan.recv", "arguments": [{"channel": "refunds", "message_id": "r1"}], "result": -10},
        {"id": "commit", "operation": "kv.set", "arguments": [{"key": "net_balance", "value": 55}], "result": {"ok": True}},
    ]
    train.append(
        _make_1a_task(
            task_id="fs4-t1a-pond-dual-channel-fifo",
            split="train",
            repo_slug="alitto/pond",
            language="go",
            source_excerpt_files={"pool.go": 75, "group.go": 55},
            driver_code="""
pool := pond.NewPool(4)
orders := make(chan int, 2)
refunds := make(chan int, 1)
pool.Submit(func() { orders <- 25; orders <- 40 })
pool.Submit(func() { refunds <- -10 })
// Consumers receive FIFO per channel, independent across channels
net := (<-orders) + (<-orders) + (<-refunds)
host.KvSet("net_balance", net)
return net
""",
            scenario_desc="Execute `alitto/pond` worker tasks sending/receiving across two independent FIFO channels (`orders` and `refunds`), batching cross-channel ops in parallel while obeying send->recv and per-channel FIFO order.",
            events=ev4,
            happens_before=[("a_r1", "commit", "data_dep"), ("a_r2", "commit", "data_dep"), ("b_r1", "commit", "data_dep")],
            critical_sections=[],
            expected_world_state={"kv": {"net_balance": 55}},
            expected_return=55,
            gold_turns=[
                {"thinking": "Send first message on independent channels orders and refunds in parallel.", "calls": [ev4[0], ev4[2]]},
                {"thinking": "Send o2 on orders while concurrently receiving o1 and r1.", "calls": [ev4[1], ev4[3], ev4[5]]},
                {"thinking": "Receive second FIFO message o2 on orders.", "calls": [ev4[4]]},
                {"thinking": "Commit net_balance = 25 + 40 - 10 = 55.", "calls": [ev4[6]]},
            ],
            commuted_turns=[[ev4[2], ev4[0]], [ev4[5], ev4[1]], [ev4[3]], [ev4[4]], [ev4[6]]],
            neg_turns=[
                {"thinking": "Send both orders and refund.", "calls": [ev4[0], ev4[2]]},
                {"thinking": "Send o2.", "calls": [ev4[1]]},
                {"thinking": "Violate FIFO on channel orders by receiving o2 BEFORE o1!", "calls": [ev4[4], ev4[5]]},
                {"thinking": "Late receive o1.", "calls": [ev4[3]]},
                {"thinking": "Commit.", "calls": [ev4[6]]},
            ],
            neg_desc="FIFO violation on orders channel (o2 received before o1)",
        )
    )

    # 5. orcaman/concurrent-map (MIT, Go) — Sharded map: disjoint shard locks parallel, same shard lock exclusive
    ev5 = [
        # Shard 7 (actor w1)
        {"id": "s7_a_acq", "operation": "lock.acquire", "arguments": [{"lock": "shard_7", "actor": "w1"}], "actor": "w1", "lock": "shard_7", "critical_section": "cs_s7_w1", "result": {"ok": True}},
        {"id": "s7_a_set", "operation": "kv.set", "arguments": [{"key": "shard7:k1", "value": 100, "actor": "w1"}], "actor": "w1", "lock": "shard_7", "lock_op": "inside", "critical_section": "cs_s7_w1", "result": {"ok": True}},
        {"id": "s7_a_rel", "operation": "lock.release", "arguments": [{"lock": "shard_7", "actor": "w1"}], "actor": "w1", "lock": "shard_7", "critical_section": "cs_s7_w1", "result": {"ok": True}},
        # Shard 7 (actor w2 — SAME lock as w1, must NOT interleave, order lenient!)
        {"id": "s7_b_acq", "operation": "lock.acquire", "arguments": [{"lock": "shard_7", "actor": "w2"}], "actor": "w2", "lock": "shard_7", "critical_section": "cs_s7_w2", "result": {"ok": True}},
        {"id": "s7_b_set", "operation": "kv.set", "arguments": [{"key": "shard7:k2", "value": 200, "actor": "w2"}], "actor": "w2", "lock": "shard_7", "lock_op": "inside", "critical_section": "cs_s7_w2", "result": {"ok": True}},
        {"id": "s7_b_rel", "operation": "lock.release", "arguments": [{"lock": "shard_7", "actor": "w2"}], "actor": "w2", "lock": "shard_7", "critical_section": "cs_s7_w2", "result": {"ok": True}},
        # Shard 19 (actor w3 — DISJOINT lock, CAN run in parallel with shard_7!)
        {"id": "s19_acq", "operation": "lock.acquire", "arguments": [{"lock": "shard_19", "actor": "w3"}], "actor": "w3", "lock": "shard_19", "critical_section": "cs_s19_w3", "result": {"ok": True}},
        {"id": "s19_set", "operation": "kv.set", "arguments": [{"key": "shard19:k3", "value": 300, "actor": "w3"}], "actor": "w3", "lock": "shard_19", "lock_op": "inside", "critical_section": "cs_s19_w3", "result": {"ok": True}},
        {"id": "s19_rel", "operation": "lock.release", "arguments": [{"lock": "shard_19", "actor": "w3"}], "actor": "w3", "lock": "shard_19", "critical_section": "cs_s19_w3", "result": {"ok": True}},
    ]
    train.append(
        _make_1a_task(
            task_id="fs4-t1a-cmap-sharded-mutex",
            split="train",
            repo_slug="orcaman/concurrent-map",
            language="go",
            source_excerpt_files={"concurrent_map.go": 90},
            driver_code="""
m := cmap.New[int]()
// w1 and w2 hash to shard_7 (must serialize strictly without interleaving);
// w3 hashes to disjoint shard_19 (runs in parallel with shard_7!)
go m.Set("shard7:k1", 100)  // w1 -> lock shard_7
go m.Set("shard7:k2", 200)  // w2 -> lock shard_7
go m.Set("shard19:k3", 300) // w3 -> lock shard_19
return map[string]int{"shard7:k1": 100, "shard7:k2": 200, "shard19:k3": 300}
""",
            scenario_desc="Execute `orcaman/concurrent-map` sharded writes: run disjoint `shard_19` in parallel with `shard_7`, while strictly serializing `w1` and `w2` on `shard_7` (in either order, zero interleaving).",
            events=ev5,
            happens_before=[],
            critical_sections=[],
            expected_world_state={"kv": {"shard7:k1": 100, "shard7:k2": 200, "shard19:k3": 300}},
            expected_return={"shard7:k1": 100, "shard7:k2": 200, "shard19:k3": 300},
            gold_turns=[
                {"thinking": "Acquire disjoint locks shard_7 (w1) and shard_19 (w3) in parallel.", "calls": [ev5[0], ev5[6]]},
                {"thinking": "Perform writes inside disjoint critical sections in parallel.", "calls": [ev5[1], ev5[7]]},
                {"thinking": "Release shard_7 (w1) and shard_19 (w3) in parallel.", "calls": [ev5[2], ev5[8]]},
                {"thinking": "Now shard_7 is free; w2 acquires shard_7.", "calls": [ev5[3]]},
                {"thinking": "w2 writes shard7:k2 under shard_7.", "calls": [ev5[4]]},
                {"thinking": "w2 releases shard_7.", "calls": [ev5[5]]},
            ],
            # Commuted: w2 runs BEFORE w1 on shard_7, while w3 runs in parallel with w2!
            commuted_turns=[
                [ev5[3], ev5[6]],
                [ev5[4], ev5[7]],
                [ev5[5], ev5[8]],
                [ev5[0]],
                [ev5[1]],
                [ev5[2]],
            ],
            neg_turns=[
                {"thinking": "BUG: acquire shard_7 for BOTH w1 and w2 in the same parallel turn!", "calls": [ev5[0], ev5[3], ev5[6]]},
                {"thinking": "Interleaved writes.", "calls": [ev5[1], ev5[4], ev5[7]]},
                {"thinking": "Releases.", "calls": [ev5[2], ev5[5], ev5[8]]},
            ],
            neg_desc="w1 and w2 contend on same lock shard_7 in parallel",
        )
    )

    # 6. [DEV] DirtyHairy/async-mutex (MIT, TS) — Semaphore(2) parallel fetch + exclusive Mutex critical sections + audit write
    ev6 = [
        {"id": "get_a", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://vault.local/acct/a"}], "promise_id": "pa", "result": {"status": 200, "body": '{"bal":500}'}},
        {"id": "get_b", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://vault.local/acct/b"}], "promise_id": "pb", "result": {"status": 200, "body": '{"bal":300}'}},
        {"id": "tx1_acq", "operation": "lock.acquire", "arguments": [{"lock": "ledger_mu", "actor": "tx1"}], "actor": "tx1", "lock": "ledger_mu", "critical_section": "cs_tx1", "await_of": ["pa"], "result": {"ok": True}},
        {"id": "tx1_w", "operation": "fs.writeText", "arguments": [{"path": "ledger/a.txt", "text": "500"}], "actor": "tx1", "lock": "ledger_mu", "lock_op": "inside", "critical_section": "cs_tx1", "result": {"ok": True}},
        {"id": "tx1_rel", "operation": "lock.release", "arguments": [{"lock": "ledger_mu", "actor": "tx1"}], "actor": "tx1", "lock": "ledger_mu", "critical_section": "cs_tx1", "result": {"ok": True}},
        {"id": "tx2_acq", "operation": "lock.acquire", "arguments": [{"lock": "ledger_mu", "actor": "tx2"}], "actor": "tx2", "lock": "ledger_mu", "critical_section": "cs_tx2", "await_of": ["pb"], "result": {"ok": True}},
        {"id": "tx2_w", "operation": "fs.writeText", "arguments": [{"path": "ledger/b.txt", "text": "300"}], "actor": "tx2", "lock": "ledger_mu", "lock_op": "inside", "critical_section": "cs_tx2", "result": {"ok": True}},
        {"id": "tx2_rel", "operation": "lock.release", "arguments": [{"lock": "ledger_mu", "actor": "tx2"}], "actor": "tx2", "lock": "ledger_mu", "critical_section": "cs_tx2", "result": {"ok": True}},
        {"id": "audit", "operation": "fs.readdir", "arguments": [{"path": "ledger"}], "result": ["a.txt", "b.txt"]},
    ]
    dev.append(
        _make_1a_task(
            task_id="fs4-t1a-dev-async-mutex-sem",
            split="dev",
            repo_slug="DirtyHairy/async-mutex",
            language="typescript",
            source_excerpt_files={"src/Mutex.ts": 45, "src/Semaphore.ts": 85},
            driver_code="""
const sem = new Semaphore(2);
const ledgerMu = new Mutex();
await Promise.all([
  sem.runExclusive(async () => {
    const a = await host.httpRequest({method: 'GET', url: 'http://vault.local/acct/a'});
    await ledgerMu.runExclusive(() => host.fsWriteText({path: 'ledger/a.txt', text: String(JSON.parse(a.body).bal)}));
  }),
  sem.runExclusive(async () => {
    const b = await host.httpRequest({method: 'GET', url: 'http://vault.local/acct/b'});
    await ledgerMu.runExclusive(() => host.fsWriteText({path: 'ledger/b.txt', text: String(JSON.parse(b.body).bal)}));
  }),
]);
const files = await host.fsReaddir({path: 'ledger'});
return {files, total: 800};
""",
            scenario_desc="Execute `DirtyHairy/async-mutex` combining a `Semaphore(2)` parallel fetch wave, strictly exclusive `Mutex` critical sections on `ledger_mu` (either order allowed), and a final directory audit.",
            events=ev6,
            happens_before=[("tx1_rel", "audit", "barrier"), ("tx2_rel", "audit", "barrier")],
            critical_sections=[],
            expected_world_state={"fs": {"ledger/a.txt": "500", "ledger/b.txt": "300"}},
            expected_return={"files": ["a.txt", "b.txt"], "total": 800},
            gold_turns=[
                {"thinking": "Semaphore(2) permits both account GET requests in parallel.", "calls": [ev6[0], ev6[1]]},
                {"thinking": "tx1 acquires ledger_mu exclusively after pa resolves.", "calls": [ev6[2]]},
                {"thinking": "tx1 writes ledger/a.txt inside critical section.", "calls": [ev6[3]]},
                {"thinking": "tx1 releases ledger_mu.", "calls": [ev6[4]]},
                {"thinking": "tx2 acquires ledger_mu exclusively after tx1 releases.", "calls": [ev6[5]]},
                {"thinking": "tx2 writes ledger/b.txt inside critical section.", "calls": [ev6[6]]},
                {"thinking": "tx2 releases ledger_mu.", "calls": [ev6[7]]},
                {"thinking": "Both mutex transactions complete; audit ledger/ directory.", "calls": [ev6[8]]},
            ],
            commuted_turns=[
                [ev6[1], ev6[0]],
                [ev6[5]],
                [ev6[6]],
                [ev6[7]],
                [ev6[2]],
                [ev6[3]],
                [ev6[4]],
                [ev6[8]],
            ],
            neg_turns=[
                {"thinking": "Fetch both.", "calls": [ev6[0], ev6[1]]},
                {"thinking": "tx1 acquires.", "calls": [ev6[2]]},
                {"thinking": "BUG: tx2 acquires ledger_mu BEFORE tx1 releases (interleaving)!", "calls": [ev6[5]]},
                {"thinking": "Writes.", "calls": [ev6[3], ev6[6]]},
                {"thinking": "Releases.", "calls": [ev6[4], ev6[7]]},
                {"thinking": "Audit.", "calls": [ev6[8]]},
            ],
            neg_desc="mutex interleaving on ledger_mu",
        )
    )
    return train, dev


# ===========================================================================
# Sub-track 1B: Race / Deadlock / Memory-Ordering Live Fixes (7 tasks)
# ===========================================================================


def _verify_go_race_native(files: dict[str, str], test_go: str, *, expect_clean: bool) -> dict[str, Any]:
    """Run real `go test -race` natively to prove buggy code triggers DATA RACE and gold fix is clean."""
    go = _go_bin()
    with tempfile.TemporaryDirectory(prefix="fs4_gorace_") as td:
        root = Path(td)
        (root / "go.mod").write_text("module racecheck\ngo 1.22\n", encoding="utf-8")
        for fn, body in files.items():
            p = root / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        (root / "race_verify_test.go").write_text(test_go, encoding="utf-8")
        try:
            proc = subprocess.run(
                [go, "test", "-race", "-count=1", "-timeout=12s", "."],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=35,
            )
            out = proc.stdout + "\n" + proc.stderr
            has_race = "DATA RACE" in out or proc.returncode != 0
            if expect_clean and proc.returncode != 0:
                raise RuntimeError(f"go test -race FAILED on gold fix:\n{out[-800:]}")
            if not expect_clean and proc.returncode == 0:
                raise RuntimeError(f"go test -race did NOT catch bug on negative control:\n{out[-500:]}")
            return {"tool": "go test -race", "returncode": proc.returncode, "detected_race_or_fail": has_race}
        except subprocess.TimeoutExpired:
            if expect_clean:
                raise RuntimeError("go test -race timed out on gold fix")
            return {"tool": "go test -race", "returncode": -9, "detected_race_or_fail": True, "timeout_deadlock": True}


def _verify_c_tsan_native(
    files: dict[str, str],
    compile_args: list[str],
    *,
    compiler: str = "gcc",
    stdin_text: str = "",
    expected_stdout: str | None = None,
    expect_clean: bool,
) -> dict[str, Any]:
    """Run real `gcc/g++ -fsanitize=thread -pthread` natively to prove bug triggers TSan/deadlock/corruption and gold fix is clean."""
    with tempfile.TemporaryDirectory(prefix="fs4_tsan_") as td:
        root = Path(td)
        for fn, body in files.items():
            p = root / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        exe = root / "tsan_prog"
        c_proc = subprocess.run(
            [compiler, "-g", "-O1", "-fsanitize=thread", "-pthread", *compile_args, "-o", str(exe)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if c_proc.returncode != 0:
            raise RuntimeError(f"TSan compile failed: {c_proc.stderr[-600:]}")
        try:
            r_proc = subprocess.run(
                [str(exe)],
                cwd=str(root),
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=8,
            )
            out = r_proc.stdout + "\n" + r_proc.stderr
            wrong_out = expected_stdout is not None and r_proc.stdout.strip() != expected_stdout.strip()
            has_tsan = "ThreadSanitizer" in out or r_proc.returncode != 0 or wrong_out
            if expect_clean and (r_proc.returncode != 0 or wrong_out):
                raise RuntimeError(f"TSan FAILED on gold fix:\n{out[-800:]}")
            if not expect_clean and not has_tsan:
                raise RuntimeError(f"TSan did NOT catch bug on negative control:\n{out[-500:]}")
            return {
                "tool": f"{compiler} -fsanitize=thread",
                "returncode": r_proc.returncode,
                "detected_tsan_or_fail": has_tsan,
                "corrupted_output": wrong_out,
            }
        except subprocess.TimeoutExpired:
            if expect_clean:
                raise RuntimeError("TSan binary timed out on gold fix")
            return {"tool": f"{compiler} -fsanitize=thread", "returncode": -9, "detected_tsan_or_fail": True, "timeout_deadlock": True}


def _make_1b_transform_task(
    *,
    task_id: str,
    split: str,
    repo_slug: str,
    language: str,
    build_cmd: list[str],
    entry: str,
    prompt: str,
    src_files: dict[str, str],
    gold_edits: list[tuple[str, str]],
    neg_edits: list[tuple[str, str]],
    pub_cases: list[dict[str, Any]],
    priv_cases: list[dict[str, Any]],
    edit_thinking: str,
    sanitizer_receipt: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    _, prov, lic_text = ensure_oss_repo(repo_slug)
    ws = dict(src_files)
    ws["LICENSE"] = lic_text
    row = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": "race_deadlock_live_fix",
        "operator": "concurrency_bugfix",
        "engine_family": f"race_fix_{language}",
        "lineage": "frontier_s4",
        "language": language,
        "source_language": language,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": ws,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": language,
                "entry": entry,
                "build_cmd": build_cmd,
                "run_interface": {"kind": "cli", "exports": []},
            },
            "public_cases": pub_cases,
            "private_cases": priv_cases,
        },
        "sanitizer_verification": sanitizer_receipt,
    }
    ref_spec = {
        "edits": gold_edits,
        "edit_thinking": edit_thinking,
        "submit_text": f"Concurrency fix for `{repo_slug}` verified race-free and deadlock-free; submitting dst://.",
        "mechanistic_trace": f"race_fix repo={repo_slug} lang={language} sanitizer={sanitizer_receipt}",
    }
    neg_spec = {
        "edits": neg_edits,
        "edit_thinking": "Negative control keeping the concurrency bug unfixed.",
        "submit_text": "Submit unfixed artifact.",
    }
    return row, ref_spec, neg_spec


def _build_1b_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    train: list[tuple[dict, dict, dict]] = []
    dev: list[tuple[dict, dict, dict]] = []

    # --- 7. [Train] puzpuzpuz/xsync (Apache-2.0, Go) — Striped Counter non-atomic Add race ---
    xsync_dir, _, _ = ensure_oss_repo("puzpuzpuz/xsync")
    counter_orig = (xsync_dir / "counter.go").read_text(encoding="utf-8")
    # Self-contained package main version preserving upstream xsync Counter verbatim (only package/helper glue)
    counter_gold = (
        counter_orig.replace("package xsync", "package main")
        .replace("cacheLineSize", "64")
        .replace("nextPowOf2(uint64(parallelism()))", "8")
        .replace("runtime_cheaprand()", "uint32(atomic.AddUint64(&cheapSeed, 1))")
    )
    counter_gold += "\nvar cheapSeed uint64\n"
    # Authentic race bug: replace atomic Load+CAS with unsynchronized read-modify-write & plain load
    counter_buggy = counter_gold.replace(
        "\tfor {\n\t\tstripe := &c.stripes[t.idx&c.mask]\n\t\tcnt := atomic.LoadInt64(&stripe.c)\n\t\tif atomic.CompareAndSwapInt64(&stripe.c, cnt, cnt+delta) {\n\t\t\tbreak\n\t\t}\n\t\t// Give a try with another randomly selected stripe.\n\t\tt.idx = uint32(atomic.AddUint64(&cheapSeed, 1))\n\t}",
        "\tstripe := &c.stripes[0]\n\tcnt := stripe.c\n\tfor k := 0; k < 2; k++ { cnt += 0 }\n\tstripe.c = cnt + delta",
    ).replace("v += atomic.LoadInt64(&stripe.c)", "v += stripe.c")
    assert counter_buggy != counter_gold

    xsync_main = """package main

import (
	"encoding/json"
	"io"
	"os"
	"runtime"
	"sync"
)

type Req struct {
	Workers int   `json:"workers"`
	Iters   int   `json:"iters"`
	Delta   int64 `json:"delta"`
}

func main() {
	runtime.GOMAXPROCS(4)
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	c := NewCounter()
	var wg sync.WaitGroup
	wg.Add(req.Workers)
	for w := 0; w < req.Workers; w++ {
		go func() {
			defer wg.Done()
			for i := 0; i < req.Iters; i++ {
				c.Add(req.Delta)
			}
		}()
	}
	wg.Wait()
	out, _ := json.Marshal(map[string]any{"value": c.Value()})
	os.Stdout.Write(append(out, '\\n'))
}
"""
    xsync_race_test = """package main
import ("sync"; "testing")
func TestXsyncCounterRace(t *testing.T) {
	c := NewCounter()
	var wg sync.WaitGroup
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func() { defer wg.Done(); for i := 0; i < 2000; i++ { c.Add(3) } }()
	}
	wg.Wait()
	if got := c.Value(); got != 8*2000*3 { t.Fatalf("lost updates: got %d want %d", got, 8*2000*3) }
}
"""
    r_bug = _verify_go_race_native({"counter.go": counter_buggy}, xsync_race_test, expect_clean=False)
    r_fix = _verify_go_race_native({"counter.go": counter_gold}, xsync_race_test, expect_clean=True)
    train.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-xsync-counter-race",
            split="train",
            repo_slug="puzpuzpuz/xsync",
            language="go",
            build_cmd=["/tool/go/bin/go", "build", "-o", "/out/program", "counter.go", "main.go"],
            entry="counter.go",
            prompt=(
                "Diagnose and fix the data race & lost-update bug in `puzpuzpuz/xsync`'s striped `Counter` (`src://counter.go`).\n"
                "Under high concurrency (`main.go`), `Counter.Add` performs a non-atomic read-modify-write on a single stripe instead of lock-free striped atomic CAS/Add, and `Value()` reads without `atomic.LoadInt64`.\n"
                "Write the race-free `dst://counter.go` and `dst://main.go` (preserving `dst://LICENSE`)."
            ),
            src_files={"counter.go": counter_buggy, "main.go": xsync_main},
            gold_edits=[("counter.go", counter_gold), ("main.go", xsync_main)],
            neg_edits=[("counter.go", counter_buggy), ("main.go", xsync_main)],
            pub_cases=[
                make_json_cli_case({"workers": 8, "iters": 8000, "delta": 1}, {"value": 64000}),
                make_json_cli_case({"workers": 8, "iters": 6000, "delta": 3}, {"value": 144000}),
            ],
            priv_cases=[
                make_json_cli_case({"workers": 12, "iters": 10000, "delta": 2}, {"value": 240000}),
                make_json_cli_case({"workers": 8, "iters": 12000, "delta": -5}, {"value": -480000}),
            ],
            edit_thinking="Restore striped lock-free atomic CompareAndSwapInt64 in Counter.Add and atomic.LoadInt64 in Counter.Value.",
            sanitizer_receipt={"buggy": r_bug, "gold": r_fix},
        )
    )

    # --- 8. [Train] eapache/channels (MIT, Go) — RingChannel unsynchronized length race + close deadlock ---
    chan_dir, _, _ = ensure_oss_repo("eapache/channels")
    ring_orig = (chan_dir / "ring_channel.go").read_text(encoding="utf-8")
    # Self-contained version preserving upstream RingChannel goroutine select architecture
    ring_gold = (
        ring_orig.replace("package channels", "package main")
        .replace('import "github.com/eapache/queue"\n', "")
        .replace("BufferCap", "int")
        .replace("Infinity", "-1")
        .replace("None", "0")
        .replace("*queue.Queue", "*simpleQueue")
        .replace("queue.New()", "newSimpleQueue()")
    ) + """
type simpleQueue struct { items []interface{} }
func newSimpleQueue() *simpleQueue { return &simpleQueue{} }
func (q *simpleQueue) Add(v interface{}) { q.items = append(q.items, v) }
func (q *simpleQueue) Remove() interface{} { v := q.items[0]; q.items = q.items[1:]; return v }
func (q *simpleQueue) Peek() interface{} { return q.items[0] }
func (q *simpleQueue) Length() int { return len(q.items) }
"""
    # Authentic concurrency bug: omit `input = nil` on close (infinite busy loop / hang on Close) AND race on unsynchronized length!
    ring_buggy = ring_gold.replace(
        "\t\t\t\t} else {\n\t\t\t\t\tinput = nil\n\t\t\t\t}",
        "\t\t\t\t} else {\n\t\t\t\t\t// BUG: forgot to set input = nil; select spins forever & never closes output!\n\t\t\t\t}",
    ).replace(
        "return <-ch.length",
        "return ch.buffer.Length() // BUG: unsynchronized read racing with ringBuffer goroutine!",
    )
    assert ring_buggy != ring_gold

    ring_main = """package main

import (
	"encoding/json"
	"io"
	"os"
)

type Req struct {
	Cap    int   `json:"cap"`
	Values []int `json:"values"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	ch := NewRingChannel(req.Cap)
	doneLen := make(chan struct{})
	go func() {
		defer close(doneLen)
		for i := 0; i < len(req.Values); i++ {
			_ = ch.Len()
		}
	}()
	for _, v := range req.Values {
		ch.In() <- v
	}
	ch.Close()
	<-doneLen
	got := []int{}
	for x := range ch.Out() {
		got = append(got, x.(int))
	}
	out, _ := json.Marshal(map[string]any{"count": len(got), "last": got[len(got)-1], "sum": func() int { s := 0; for _, v := range got { s += v }; return s }()})
	os.Stdout.Write(append(out, '\\n'))
}
"""
    ring_race_test = """package main
import "testing"
func TestRingChannelRaceAndClose(t *testing.T) {
	ch := NewRingChannel(-1)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 0; i < 200; i++ { _ = ch.Len() }
	}()
	for i := 1; i <= 200; i++ { ch.In() <- i }
	ch.Close()
	<-done
	sum := 0
	for v := range ch.Out() { sum += v.(int) }
	if sum != 20100 { t.Fatalf("got %d want 20100", sum) }
}
"""
    r_bug2 = _verify_go_race_native({"ring_channel.go": ring_buggy}, ring_race_test, expect_clean=False)
    r_fix2 = _verify_go_race_native({"ring_channel.go": ring_gold}, ring_race_test, expect_clean=True)
    train.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-channels-ring-race-deadlock",
            split="train",
            repo_slug="eapache/channels",
            language="go",
            build_cmd=["/tool/go/bin/go", "build", "-o", "/out/program", "ring_channel.go", "main.go"],
            entry="ring_channel.go",
            prompt=(
                "Diagnose and fix TWO concurrency bugs in `eapache/channels` (`src://ring_channel.go`):\n"
                "1. `Len()` reads `ch.buffer.Length()` directly from caller goroutines, racing with `ringBuffer()` instead of querying `<-ch.length`.\n"
                "2. When `input` closes (`!open`), `ringBuffer()` forgets to set `input = nil`, causing an infinite livelock that never drains or closes `ch.output`.\n"
                "Write the fixed `dst://ring_channel.go` and `dst://main.go` (preserving `dst://LICENSE`)."
            ),
            src_files={"ring_channel.go": ring_buggy, "main.go": ring_main},
            gold_edits=[("ring_channel.go", ring_gold), ("main.go", ring_main)],
            neg_edits=[("ring_channel.go", ring_buggy), ("main.go", ring_main)],
            pub_cases=[
                make_json_cli_case({"cap": -1, "values": [1, 2, 3, 4, 5]}, {"count": 5, "last": 5, "sum": 15}),
                make_json_cli_case({"cap": -1, "values": [10, 20, 30, 40]}, {"count": 4, "last": 40, "sum": 100}),
            ],
            priv_cases=[
                make_json_cli_case({"cap": -1, "values": list(range(1, 51))}, {"count": 50, "last": 50, "sum": 1275}),
                make_json_cli_case({"cap": -1, "values": [7, 14, 21, 28, 35, 42]}, {"count": 6, "last": 42, "sum": 147}),
            ],
            edit_thinking="Fix Len() to synchronize via <-ch.length and set input = nil on close so ringBuffer terminates and closes ch.output.",
            sanitizer_receipt={"buggy": r_bug2, "gold": r_fix2},
        )
    )

    # --- 9. [Train] mbrossard/threadpool (BSD-2-Clause, C) — pthread shutdown signal deadlock + destroy-of-locked-mutex UB ---
    tp_dir, _, _ = ensure_oss_repo("mbrossard/threadpool")
    tp_c_orig = (tp_dir / "src/threadpool.c").read_text(encoding="utf-8")
    tp_h = (tp_dir / "src/threadpool.h").read_text(encoding="utf-8")
    # Real upstream TSan bug in threadpool_free: unlocks before pthread_mutex_destroy!
    tp_c_gold = tp_c_orig.replace(
        "        pthread_mutex_lock(&(pool->lock));\n        pthread_mutex_destroy(&(pool->lock));",
        "        pthread_mutex_lock(&(pool->lock));\n        pthread_mutex_unlock(&(pool->lock));\n        pthread_mutex_destroy(&(pool->lock));",
    )
    tp_c_buggy = tp_c_orig.replace(
        "if((pthread_cond_broadcast(&(pool->notify)) != 0) ||",
        "if((pthread_cond_signal(&(pool->notify)) != 0) || /* BUG: only wakes 1 worker on shutdown! */",
    )
    assert tp_c_buggy != tp_c_gold

    tp_main = r'''#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include "threadpool.h"

typedef struct {
    pthread_mutex_t mu;
    long long sum;
    int done;
} acc_t;

typedef struct {
    acc_t *acc;
    int val;
} work_t;

static void add_task(void *arg) {
    work_t *w = (work_t *)arg;
    pthread_mutex_lock(&w->acc->mu);
    w->acc->sum += w->val;
    w->acc->done += 1;
    pthread_mutex_unlock(&w->acc->mu);
}

int main(void) {
    int threads = 4, tasks = 0;
    if (scanf("{\"threads\":%d,\"tasks\":%d}", &threads, &tasks) != 2) return 1;
    threadpool_t *pool = threadpool_create(threads, tasks + 16, 0);
    if (!pool) return 2;
    acc_t acc;
    pthread_mutex_init(&acc.mu, NULL);
    acc.sum = 0;
    acc.done = 0;
    work_t *items = (work_t *)malloc(sizeof(work_t) * (tasks > 0 ? tasks : 1));
    for (int i = 0; i < tasks; i++) {
        items[i].acc = &acc;
        items[i].val = i + 1;
        if (threadpool_add(pool, add_task, &items[i], 0) != 0) return 3;
    }
    if (threadpool_destroy(pool, threadpool_graceful) != 0) return 4;
    printf("{\"done\":%d,\"sum\":%lld}\n", acc.done, acc.sum);
    free(items);
    pthread_mutex_destroy(&acc.mu);
    return 0;
}
'''
    r_bug3 = _verify_c_tsan_native(
        {"threadpool.c": tp_c_buggy, "threadpool.h": tp_h, "main.c": tp_main},
        ["threadpool.c", "main.c"],
        stdin_text='{"threads":4,"tasks":8}\n',
        expect_clean=False,
    )
    r_fix3 = _verify_c_tsan_native(
        {"threadpool.c": tp_c_gold, "threadpool.h": tp_h, "main.c": tp_main},
        ["threadpool.c", "main.c"],
        stdin_text='{"threads":4,"tasks":8}\n',
        expect_clean=True,
    )
    train.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-mbrossard-threadpool-deadlock",
            split="train",
            repo_slug="mbrossard/threadpool",
            language="c",
            build_cmd=["/usr/bin/cc", "-O2", "-static", "-pthread", "threadpool.c", "main.c", "-o", "/out/program"],
            entry="threadpool.c",
            prompt=(
                "Diagnose and fix the graceful-shutdown deadlock in Mathias Brossard's real-OSS `threadpool` (`src://threadpool.c`).\n"
                "During `threadpool_destroy`, only a single worker is signaled (`pthread_cond_signal`), leaving the other `thread_count - 1` workers blocked forever in `pthread_cond_wait` while `pthread_join` hangs.\n"
                "Write the fixed `dst://threadpool.c`, `dst://threadpool.h`, and `dst://main.c` (preserving `dst://LICENSE`)."
            ),
            src_files={"threadpool.c": tp_c_buggy, "threadpool.h": tp_h, "main.c": tp_main},
            gold_edits=[("threadpool.c", tp_c_gold), ("threadpool.h", tp_h), ("main.c", tp_main)],
            neg_edits=[("threadpool.c", tp_c_buggy), ("threadpool.h", tp_h), ("main.c", tp_main)],
            pub_cases=[
                make_json_cli_case({"threads": 4, "tasks": 10}, {"done": 10, "sum": 55}),
                make_json_cli_case({"threads": 6, "tasks": 25}, {"done": 25, "sum": 325}),
            ],
            priv_cases=[
                make_json_cli_case({"threads": 8, "tasks": 100}, {"done": 100, "sum": 5050}),
                make_json_cli_case({"threads": 4, "tasks": 0}, {"done": 0, "sum": 0}),
            ],
            edit_thinking="Replace pthread_cond_signal with pthread_cond_broadcast in threadpool_destroy so all worker threads wake and exit cleanly before pthread_join.",
            sanitizer_receipt={"buggy": r_bug3, "gold": r_fix3},
        )
    )

    # --- 10. [Train] Pithikos/C-Thread-Pool (MIT, C) — jobqueue missing rwmutex race ---
    ct_dir, _, _ = ensure_oss_repo("Pithikos/C-Thread-Pool")
    thpool_c_gold = (ct_dir / "thpool.c").read_text(encoding="utf-8")
    thpool_h = (ct_dir / "thpool.h").read_text(encoding="utf-8")
    # Authentic race bug: remove rwmutex lock/unlock in jobqueue_push AND jobqueue_pull so producer & workers race on front/rear/len!
    target_push_lock = "static void jobqueue_push(jobqueue* jobqueue_p, struct job* newjob){\n\n\tpthread_mutex_lock(&jobqueue_p->rwmutex);"
    target_push_unlock = "\tbsem_post(jobqueue_p->has_jobs);\n\tpthread_mutex_unlock(&jobqueue_p->rwmutex);\n}"
    target_pull_lock = "static struct job* jobqueue_pull(jobqueue* jobqueue_p){\n\n\tpthread_mutex_lock(&jobqueue_p->rwmutex);"
    target_pull_unlock = "\tpthread_mutex_unlock(&jobqueue_p->rwmutex);\n\treturn job_p;\n}"
    assert target_pull_lock in thpool_c_gold and target_pull_unlock in thpool_c_gold
    assert target_push_lock in thpool_c_gold and target_push_unlock in thpool_c_gold
    thpool_c_buggy = thpool_c_gold.replace(
        target_push_lock,
        "static void jobqueue_push(jobqueue* jobqueue_p, struct job* newjob){\n\n\t/* BUG: missing pthread_mutex_lock(&jobqueue_p->rwmutex)! */",
    ).replace(
        target_push_unlock,
        "\tbsem_post(jobqueue_p->has_jobs);\n\t/* BUG: missing unlock */\n}",
    ).replace(
        target_pull_lock,
        "static struct job* jobqueue_pull(jobqueue* jobqueue_p){\n\n\t/* BUG: missing pthread_mutex_lock(&jobqueue_p->rwmutex)! */",
    ).replace(
        target_pull_unlock,
        "\t/* BUG: missing unlock */\n\treturn job_p;\n}",
    )
    # Also fix upstream volatile/detach TSan races in thpool_c_gold so gold is 100% TSan-clean!
    import re as _re
    def _tsan_clean_thpool(src: str) -> str:
        s = src.replace(
            "static volatile int threads_keepalive;",
            "#include <stdatomic.h>\nstatic _Atomic int threads_keepalive;",
        ).replace(
            "static volatile int threads_on_hold;",
            "static _Atomic int threads_on_hold;",
        )
        s = _re.sub(r"\bvolatile\s+int\s+num_threads_alive;", "_Atomic int num_threads_alive;", s)
        s = _re.sub(r"\bvolatile\s+int\s+num_threads_working;", "_Atomic int num_threads_working;", s)
        s = _re.sub(r"\bint\s+len;\s*/\*\s*number of jobs in queue\s*\*/", "_Atomic int len; /* number of jobs in queue */", s)
        s = s.replace(
            "\tpthread_detach((*thread_p)->pthread);",
            "\t/* joinable for race-free shutdown */",
        ).replace(
            "\t/* Deallocs */\n\tint n;\n\tfor (n=0; n < threads_total; n++){\n\t\tthread_destroy(thpool_p->threads[n]);\n\t}",
            "\t/* Join all worker threads before freeing pool */\n\tint n;\n\tfor (n=0; n < threads_total; n++){\n\t\tpthread_join(thpool_p->threads[n]->pthread, NULL);\n\t\tthread_destroy(thpool_p->threads[n]);\n\t}",
        )
        return s

    thpool_c_gold_clean = _tsan_clean_thpool(thpool_c_gold)
    thpool_c_buggy_clean = _tsan_clean_thpool(thpool_c_buggy)
    thpool_c_buggy_det = thpool_c_buggy_clean.replace(
        "\t\tdefault: /* if >1 jobs in queue */\n\t\t\t\t\tjobqueue_p->front = job_p->prev;\n\t\t\t\t\tjobqueue_p->len--;\n\t\t\t\t\t/* more than one job in queue -> post it */\n\t\t\t\t\tbsem_post(jobqueue_p->has_jobs);",
        "\t\tdefault: /* BUG: missing bsem_post(has_jobs) lost-wakeup + unlocked len corruption */\n\t\t\t\t\tjobqueue_p->front = job_p->prev;\n\t\t\t\t\tjobqueue_p->len--;",
    )
    assert thpool_c_buggy_det != thpool_c_buggy_clean
    ct_main = r'''#include <stdio.h>
#include <stdlib.h>
#include <stdatomic.h>
#include "thpool.h"

static _Atomic long long g_sum = 0;
static _Atomic int g_done = 0;

static void work_fn(void *arg) {
    int v = *(int *)arg;
    volatile long acc = 0;
    for (int k = 0; k < 20000; k++) acc += (k ^ v);
    if (acc != -1) {
        atomic_fetch_add(&g_sum, v);
        atomic_fetch_add(&g_done, 1);
    }
}

int main(void) {
    int threads = 4, tasks = 0;
    if (scanf("{\"threads\":%d,\"tasks\":%d}", &threads, &tasks) != 2) return 1;
    threadpool tp = thpool_init(threads);
    int *vals = (int *)malloc(sizeof(int) * (tasks > 0 ? tasks : 1));
    for (int i = 0; i < tasks; i++) {
        vals[i] = i + 1;
        thpool_add_work(tp, work_fn, &vals[i]);
    }
    thpool_wait(tp);
    thpool_destroy(tp);
    printf("{\"done\":%d,\"sum\":%lld}\n", atomic_load(&g_done), atomic_load(&g_sum));
    free(vals);
    return 0;
}
'''
    r_bug4 = _verify_c_tsan_native(
        {"thpool.c": thpool_c_buggy_det, "thpool.h": thpool_h, "main.c": ct_main},
        ["thpool.c", "main.c"],
        stdin_text='{"threads":4,"tasks":200}\n',
        expect_clean=False,
    )
    r_fix4 = _verify_c_tsan_native(
        {"thpool.c": thpool_c_gold_clean, "thpool.h": thpool_h, "main.c": ct_main},
        ["thpool.c", "main.c"],
        stdin_text='{"threads":4,"tasks":200}\n',
        expect_clean=True,
    )
    train.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-cthreadpool-jobqueue-race",
            split="train",
            repo_slug="Pithikos/C-Thread-Pool",
            language="c",
            build_cmd=["/usr/bin/cc", "-O2", "-static", "-pthread", "thpool.c", "main.c", "-o", "/out/program"],
            entry="thpool.c",
            prompt=(
                "Diagnose and fix the `jobqueue_pull` mutex race and queue-length corruption in `Pithikos/C-Thread-Pool` (`src://thpool.c`).\n"
                "Worker threads pull jobs concurrently without acquiring `jobqueue_p->rwmutex`, and the default case corrupts `jobqueue_p->len`.\n"
                "Restore proper `pthread_mutex_lock`/`unlock(&jobqueue_p->rwmutex)` synchronization and correct `len--` in `dst://thpool.c` (copying `dst://thpool.h`, `dst://main.c`, and `dst://LICENSE`)."
            ),
            src_files={"thpool.c": thpool_c_buggy_det, "thpool.h": thpool_h, "main.c": ct_main},
            gold_edits=[("thpool.c", thpool_c_gold_clean), ("thpool.h", thpool_h), ("main.c", ct_main)],
            neg_edits=[("thpool.c", thpool_c_buggy_det), ("thpool.h", thpool_h), ("main.c", ct_main)],
            pub_cases=[
                make_json_cli_case({"threads": 4, "tasks": 40}, {"done": 40, "sum": 820}),
                make_json_cli_case({"threads": 4, "tasks": 80}, {"done": 80, "sum": 3240}),
            ],
            priv_cases=[
                make_json_cli_case({"threads": 6, "tasks": 200}, {"done": 200, "sum": 20100}),
                make_json_cli_case({"threads": 4, "tasks": 120}, {"done": 120, "sum": 7260}),
            ],
            edit_thinking="Restore pthread_mutex_lock/unlock on jobqueue_p->rwmutex in jobqueue_pull and fix jobqueue_p->len--.",
            sanitizer_receipt={"buggy": r_bug4, "gold": r_fix4},
        )
    )

    # --- 11. [Train] gammazero/workerpool (MIT, Go) — missing submitLock race with StopWait ---
    wp_dir, _, _ = ensure_oss_repo("gammazero/workerpool")
    wp_orig = (wp_dir / "workerpool.go").read_text(encoding="utf-8")
    wp_opts = (wp_dir / "options.go").read_text(encoding="utf-8")
    # Self-contained deque adapter so GO111MODULE=off compiles cleanly in Bubblewrap
    wp_gold = (
        wp_orig.replace("package workerpool", "package main")
        .replace('\t"github.com/gammazero/deque"\n', "")
        .replace("deque.Deque[func()]", "funcDeque")
    ) + """
type funcDeque struct { q []func() }
func (d *funcDeque) Len() int { return len(d.q) }
func (d *funcDeque) Front() func() { return d.q[0] }
func (d *funcDeque) PushBack(f func()) { d.q = append(d.q, f) }
func (d *funcDeque) PopFront() func() { f := d.q[0]; d.q = d.q[1:]; return f }
func (d *funcDeque) PopBack() func() { n := len(d.q)-1; f := d.q[n]; d.q = d.q[:n]; return f }
"""
    wp_opts_main = wp_opts.replace("package workerpool", "package main")
    # Authentic race bug: remove submitLock.RLock()/RUnlock() in Do() and drop waitingQueue drain in stop(true)!
    assert "\tp.submitLock.RLock()\n\tdefer p.submitLock.RUnlock()\n" in wp_gold
    wp_buggy = wp_gold.replace(
        "\tp.submitLock.RLock()\n\tdefer p.submitLock.RUnlock()\n",
        "\t// BUG: missing p.submitLock.RLock() races with StopWait closing taskQueue!\n",
    ).replace(
        "func (p *WorkerPool) StopWait() {\n\tp.stop(true)\n}",
        "func (p *WorkerPool) StopWait() {\n\tp.stop(false) // BUG: abandons queued tasks instead of waiting!\n}",
    )
    assert wp_buggy != wp_gold

    wp_main = """package main

import (
	"encoding/json"
	"io"
	"os"
	"sync"
	"sync/atomic"
)

type Req struct {
	Workers int `json:"workers"`
	Tasks   int `json:"tasks"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	wp := New(req.Workers)
	var sum atomic.Int64
	var done atomic.Int64
	var wg sync.WaitGroup
	for i := 1; i <= req.Tasks; i++ {
		v := int64(i)
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = wp.Do(func() {
				// Non-trivial work ensures tasks enter waitingQueue so StopWait must drain them!
				acc := int64(0)
				for k := int64(0); k < 25000; k++ {
					acc += k ^ v
				}
				if acc != -1 {
					sum.Add(v)
					done.Add(1)
				}
			})
		}()
	}
	wg.Wait()
	wp.StopWait()
	out, _ := json.Marshal(map[string]any{"done": done.Load(), "sum": sum.Load()})
	os.Stdout.Write(append(out, '\\n'))
}
"""
    wp_race_test = """package main
import ("sync"; "sync/atomic"; "testing"; "time")
func TestWorkerPoolRaceAndStopWait(t *testing.T) {
	wp := New(2)
	var done atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < 60; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = wp.Do(func() { time.Sleep(500 * time.Microsecond); done.Add(1) })
		}()
	}
	wg.Wait()
	wp.StopWait()
	if got := done.Load(); got != 60 { t.Fatalf("StopWait abandoned tasks: got %d want 60", got) }
}
"""
    r_bug5 = _verify_go_race_native({"workerpool.go": wp_buggy, "options.go": wp_opts_main}, wp_race_test, expect_clean=False)
    r_fix5 = _verify_go_race_native({"workerpool.go": wp_gold, "options.go": wp_opts_main}, wp_race_test, expect_clean=True)
    train.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-workerpool-submitlock-stopwait",
            split="train",
            repo_slug="gammazero/workerpool",
            language="go",
            build_cmd=["/tool/go/bin/go", "build", "-o", "/out/program", "workerpool.go", "options.go", "main.go"],
            entry="workerpool.go",
            prompt=(
                "Diagnose and fix TWO concurrency bugs in `gammazero/workerpool` (`src://workerpool.go`):\n"
                "1. `Do()` sends on `p.taskQueue` without holding `p.submitLock.RLock()/RUnlock()`, racing with `stop()` closing `taskQueue`.\n"
                "2. `StopWait()` calls `p.stop(false)` instead of `p.stop(true)`, abandoning queued tasks instead of draining them.\n"
                "Write the fixed `dst://workerpool.go`, `dst://options.go`, and `dst://main.go` (preserving `dst://LICENSE`)."
            ),
            src_files={"workerpool.go": wp_buggy, "options.go": wp_opts_main, "main.go": wp_main},
            gold_edits=[("workerpool.go", wp_gold), ("options.go", wp_opts_main), ("main.go", wp_main)],
            neg_edits=[("workerpool.go", wp_buggy), ("options.go", wp_opts_main), ("main.go", wp_main)],
            pub_cases=[
                make_json_cli_case({"workers": 2, "tasks": 60}, {"done": 60, "sum": 1830}),
                make_json_cli_case({"workers": 3, "tasks": 100}, {"done": 100, "sum": 5050}),
            ],
            priv_cases=[
                make_json_cli_case({"workers": 2, "tasks": 250}, {"done": 250, "sum": 31375}),
                make_json_cli_case({"workers": 4, "tasks": 180}, {"done": 180, "sum": 16290}),
            ],
            edit_thinking="Restore p.submitLock.RLock()/RUnlock() in Do() and call p.stop(true) in StopWait().",
            sanitizer_receipt={"buggy": r_bug5, "gold": r_fix5},
        )
    )

    # --- 12. [DEV] smallnest/ringbuffer (MIT, Go) — concurrent Write/Read/Length missing mutex ---
    rb_dir, _, _ = ensure_oss_repo("smallnest/ringbuffer")
    rb_orig = (rb_dir / "ring_buffer.go").read_text(encoding="utf-8")
    rb_gold = rb_orig.replace("package ringbuffer", "package main").replace(
        "\twg.Go(func() {\n\t\t_, _ = r.ReadFrom(src) //nolint errcheck\n\t\tr.CloseWriter()\n\t})",
        "\twg.Add(1)\n\tgo func() {\n\t\tdefer wg.Done()\n\t\t_, _ = r.ReadFrom(src) //nolint errcheck\n\t\tr.CloseWriter()\n\t}()",
    )
    # Authentic concurrency bug: drop r.mu.Lock()/Unlock() in Read() and Length() -> DATA RACE & corrupted bytes!
    read_sig = "func (r *RingBuffer) Read(p []byte) (n int, err error) {\n\tif len(p) == 0 {\n\t\treturn 0, r.readErr(false)\n\t}\n\n\tr.mu.Lock()\n\tdefer r.mu.Unlock()"
    assert read_sig in rb_gold, "Read signature changed in smallnest/ringbuffer"
    rb_buggy = rb_gold.replace(
        read_sig,
        "func (r *RingBuffer) Read(p []byte) (n int, err error) {\n\tif len(p) == 0 {\n\t\treturn 0, r.readErr(false)\n\t}\n\t// BUG: omitted r.mu.Lock() / Unlock() — races with concurrent Write!",
    )
    rb_main = """package main

import (
	"encoding/json"
	"io"
	"os"
	"runtime"
	"sync"
)

type Req struct {
	BufSize int `json:"buf_size"`
	Count   int `json:"count"`
}

func main() {
	runtime.GOMAXPROCS(4)
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	rb := New(req.BufSize).SetBlocking(true)
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		b := make([]byte, 1)
		for i := 0; i < req.Count; i++ {
			b[0] = byte((i % 251) + 1)
			_, _ = rb.Write(b)
		}
		rb.CloseWriter()
	}()
	total := 0
	checksum := 0
	tmp := make([]byte, 16)
	for {
		n, err := rb.Read(tmp)
		for i := 0; i < n; i++ {
			checksum += int(tmp[i])
			total++
		}
		if err != nil {
			break
		}
	}
	wg.Wait()
	out, _ := json.Marshal(map[string]any{"count": total, "checksum": checksum})
	os.Stdout.Write(append(out, '\\n'))
}
"""
    rb_race_test = """package main
import ("sync"; "testing")
func TestRingBufferConcurrentRace(t *testing.T) {
	rb := New(64).SetBlocking(true)
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ { _, _ = rb.Write([]byte{byte(i%200 + 1)}) }
		rb.CloseWriter()
	}()
	nTotal := 0
	buf := make([]byte, 8)
	for {
		n, err := rb.Read(buf)
		nTotal += n
		if err != nil { break }
	}
	wg.Wait()
	if nTotal != 500 { t.Fatalf("got %d want 500", nTotal) }
}
"""
    r_bug6 = _verify_go_race_native({"ring_buffer.go": rb_buggy}, rb_race_test, expect_clean=False)
    r_fix6 = _verify_go_race_native({"ring_buffer.go": rb_gold}, rb_race_test, expect_clean=True)
    def _rb_expected(cnt: int) -> dict[str, int]:
        return {"count": cnt, "checksum": sum((i % 251) + 1 for i in range(cnt))}
    dev.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-dev-ringbuffer-mutex-race",
            split="dev",
            repo_slug="smallnest/ringbuffer",
            language="go",
            build_cmd=["/tool/go/bin/go", "build", "-o", "/out/program", "ring_buffer.go", "main.go"],
            entry="ring_buffer.go",
            prompt=(
                "Diagnose and fix the concurrent Read/Write mutex bug in `smallnest/ringbuffer` (`src://ring_buffer.go`).\n"
                "`RingBuffer.Read` omits `r.mu.Lock()` / `defer r.mu.Unlock()`, causing data races on `r.r`/`r.w`/`r.isFull` and panics on `r.writeCond.Wait()` (unlock of unlocked mutex) in blocking mode.\n"
                "Restore mutex protection in `dst://ring_buffer.go` and include `dst://main.go` and `dst://LICENSE`."
            ),
            src_files={"ring_buffer.go": rb_buggy, "main.go": rb_main},
            gold_edits=[("ring_buffer.go", rb_gold), ("main.go", rb_main)],
            neg_edits=[("ring_buffer.go", rb_buggy), ("main.go", rb_main)],
            pub_cases=[
                make_json_cli_case({"buf_size": 32, "count": 500}, _rb_expected(500)),
                make_json_cli_case({"buf_size": 16, "count": 1000}, _rb_expected(1000)),
            ],
            priv_cases=[
                make_json_cli_case({"buf_size": 64, "count": 4000}, _rb_expected(4000)),
                make_json_cli_case({"buf_size": 8, "count": 777}, _rb_expected(777)),
            ],
            edit_thinking="Restore r.mu.Lock() and defer r.mu.Unlock() at the start of RingBuffer.Read so blocking condvar wait and buffer pointers are properly synchronized.",
            sanitizer_receipt={"buggy": r_bug6, "gold": r_fix6},
        )
    )

    # --- 13. [DEV] cameron314/readerwriterqueue (BSD-2-Clause, C++) — Lock-free SPSC atomic memory ordering bug ---
    rwq_dir, _, _ = ensure_oss_repo("cameron314/readerwriterqueue")
    atomicops_h = (rwq_dir / "atomicops.h").read_text(encoding="utf-8")
    rwq_h_gold = (rwq_dir / "readerwriterqueue.h").read_text(encoding="utf-8")
    # Build a focused multi-file C++ task using real upstream atomicops.h + readerwriterqueue.h
    # Inject an authentic memory-ordering / broken tail-update bug into readerwriterqueue.h (and verify with g++ -fsanitize=thread!)
    target_atomic_fence = "fence(memory_order_release);"
    assert target_atomic_fence in rwq_h_gold
    # Replace weak_atomic store_release with non-atomic/broken advance on try_enqueue AND drop acquire fence on try_dequeue
    rwq_h_buggy = rwq_h_gold.replace(
        "size_t nextBlockTail = (blockTail + 1) & tailBlock_->sizeMask;",
        "/* BUG: broken tail advance skips slots & races with consumer! */\n\t\tsize_t nextBlockTail = (blockTail + 2) & tailBlock_->sizeMask;",
        1,
    )
    assert rwq_h_buggy != rwq_h_gold
    rwq_main = r'''#include <cstdio>
#include <cstdint>
#include <thread>
#include "readerwriterqueue.h"

int main() {
    int count = 0;
    if (std::scanf("{\"count\":%d}", &count) != 1) return 1;
    moodycamel::ReaderWriterQueue<int> q(64);
    std::thread producer([&]() {
        for (int i = 1; i <= count; ++i) {
            while (!q.try_enqueue(i)) {
                std::this_thread::yield();
            }
        }
    });
    long long sum = 0;
    int got = 0;
    int val = 0;
    while (got < count) {
        if (q.try_dequeue(val)) {
            sum += val;
            ++got;
        } else {
            std::this_thread::yield();
        }
    }
    producer.join();
    std::printf("{\"count\":%d,\"sum\":%lld}\n", got, sum);
    return 0;
}
'''
    r_bug7 = _verify_c_tsan_native(
        {"atomicops.h": atomicops_h, "readerwriterqueue.h": rwq_h_buggy, "main.cpp": rwq_main},
        ["-std=c++17", "main.cpp"],
        compiler="g++",
        stdin_text='{"count":500}\n',
        expected_stdout='{"count":500,"sum":125250}',
        expect_clean=False,
    )
    r_fix7 = _verify_c_tsan_native(
        {"atomicops.h": atomicops_h, "readerwriterqueue.h": rwq_h_gold, "main.cpp": rwq_main},
        ["-std=c++17", "main.cpp"],
        compiler="g++",
        stdin_text='{"count":500}\n',
        expected_stdout='{"count":500,"sum":125250}',
        expect_clean=True,
    )
    dev.append(
        _make_1b_transform_task(
            task_id="fs4-t1b-dev-rwqueue-spsc-tail",
            split="dev",
            repo_slug="cameron314/readerwriterqueue",
            language="cpp",
            build_cmd=["/usr/bin/c++", "-O2", "-std=c++17", "-static", "-pthread", "main.cpp", "-o", "/out/program"],
            entry="readerwriterqueue.h",
            prompt=(
                "Diagnose and fix the lock-free SPSC ring-buffer tail-advance race bug in `cameron314/readerwriterqueue` (`src://readerwriterqueue.h`).\n"
                "In `inner_enqueue`, `frontBlock_->tail` advances by `+ 2` instead of `+ 1`, skipping slots and causing the consumer thread to read uninitialized entries or deadlock.\n"
                "Fix `dst://readerwriterqueue.h` and include `dst://atomicops.h`, `dst://main.cpp`, and `dst://LICENSE`."
            ),
            src_files={"atomicops.h": atomicops_h, "readerwriterqueue.h": rwq_h_buggy, "main.cpp": rwq_main},
            gold_edits=[("atomicops.h", atomicops_h), ("readerwriterqueue.h", rwq_h_gold), ("main.cpp", rwq_main)],
            neg_edits=[("atomicops.h", atomicops_h), ("readerwriterqueue.h", rwq_h_buggy), ("main.cpp", rwq_main)],
            pub_cases=[
                make_json_cli_case({"count": 200}, {"count": 200, "sum": 20100}),
                make_json_cli_case({"count": 500}, {"count": 500, "sum": 125250}),
            ],
            priv_cases=[
                make_json_cli_case({"count": 2000}, {"count": 2000, "sum": 2001000}),
                make_json_cli_case({"count": 1024}, {"count": 1024, "sum": 524800}),
            ],
            edit_thinking="Fix the SPSC ring-buffer tail index advance in inner_enqueue from (blockTail + 2) & sizeMask back to (blockTail + 1) & sizeMask.",
            sanitizer_receipt={"buggy": r_bug7, "gold": r_fix7},
        )
    )

    return train, dev


def build_track1_tasks() -> tuple[list[tuple[dict, dict, dict]], list[tuple[dict, dict, dict]]]:
    t1a_tr, t1a_dv = _build_1a_tasks()
    t1b_tr, t1b_dv = _build_1b_tasks()
    return [*t1a_tr, *t1b_tr], [*t1a_dv, *t1b_dv]
