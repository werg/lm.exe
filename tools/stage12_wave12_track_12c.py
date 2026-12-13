"""Track 12C — 11 Copyleft Systems, Stripped-Binary (`-O3 -s` ELF & WASM), Multi-Hop Coro &
Fault-Injection Reactive Bridge Tasks (`8` train / `3` dev -> `bridge_train.jsonl`, `bridge_dev.jsonl`).

Runtime: `ReactiveSession` / `ExecutionBridge` (`11/11 GOLD PASS`, `11/11 NEG REJECT`,
3-level nested `coro.*` + `coro.list`, DAG commutativity + causal-violation rejection,
live `context.handover` verification).

All 11 repositories are unique pinned-SHA copyleft OSS giants (`GPL-2.0`, `GPL-3.0`,
`LGPL-2.1`, `AGPL-3.0`, `MPL-2.0`), fetched exclusively via blobless sparse checkouts
deleted immediately inside `try/finally` (`< 150 MiB` peak temp disk):

  Stripped `-O3 -flto -s` ELF & `wat2wasm`+`wasm-strip` WASM Bridges (3: 2 train / 1 dev):
    12C-01 (train, C,    GPL-2.0):  `WireGuard/wireguard-tools` — Stripped `-O3 -flto -s` ELF + `fs.readBytes` + `proc.exec` + 3-level `coro.*` + SQLite + FS
    12C-02 (train, C,    LGPL-2.1): `gpg/libgcrypt`             — Stripped `wat2wasm`+`wasm-strip` WASM + `fs.readBytes` + live Node WASM `proc.exec` + `coro.*` + handover
    12C-09 (dev,   C,    GPL-2.0):  `wireshark/wireshark`       — Dual Stripped `-O3 -flto -s` ELF + Stripped WASM + live dual `proc.exec` + `coro.*` + handover

  Multi-Hop `coro.*` + Live SQLite/FS/HTTP Fault-Injection Sessions (3: 2 train / 1 dev):
    12C-03 (train, C,    GPL-2.0):  `MariaDB/server`            — DB `db_constraint_error` + `SAVEPOINT`/`ROLLBACK TO` + Peer `db.exec` + 3-level `coro.*` + FS
    12C-04 (train, C,    GPL-2.0):  `squid-cache/squid`         — Cascading HTTP `ETIMEDOUT -> 429 -> 503 -> 200` + `time.sleep` + Peer FS mutation + `coro.*` + handover
    12C-10 (dev,   Go,   MPL-2.0):  `syncthing/syncthing`       — Multi-fault DB `SQLITE_CONSTRAINT` + `SAVEPOINT` + Peer DB + Peer FS `rename` race + `coro.*` + handover

  Messy Stateful Multi-File CLI/FS/HTTP/DOM/DB Host-Bridge Executions (5: 4 train / 1 dev):
    12C-05 (train, C,    GPL-3.0):  `gpg/gnupg`                 — Multi-file keyring FS + Peer `fs.writeText`+`fs.rename` trustdb + SQLite audit + `coro.*`
    12C-06 (train, C,    GPL-3.0):  `gitgnu/gnu_make`           — Multi-file CLI build-graph `proc.exec` + FS manifest + SQLite target cache + `coro.*` + handover
    12C-07 (train, TS,   AGPL-3.0): `mastodon/mastodon`         — Browser DOM + cross-tab `storage_event` + HTTP `429 -> 200` + `coro.*` + handover
    12C-08 (train, PHP,  AGPL-3.0): `nextcloud/server`          — Stateful cloud-sync HTTP `503 -> 200` + SQLite tx + multi-file FS sync + `coro.*`
    12C-11 (dev,   TS,   AGPL-3.0): `Chocobozzz/PeerTube`       — Browser DOM + `storage_event` + cascading HTTP `ETIMEDOUT -> 429 -> 200` + `coro.*` + handover
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage11_wave11_common import compile_and_strip_c_elf, compile_and_strip_wat
from stage12_wave12_part1_common import (
    LINEAGE,
    normalize_repo_url,
    rss_mib,
    slug_id,
    sparse_clone_copyleft_repo,
)
from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages

TRACK12C_NAME = "stage12_w12_copyleft_systems_binary_reactive_bridge"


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


def _upstream_text_map(collected: dict[str, bytes], max_files: int = 2, max_chars: int = 1100) -> dict[str, str]:
    """Select compact real upstream source snippets from sparse-cloned bytes."""
    out: dict[str, str] = {}
    for k, raw in sorted(collected.items()):
        name_up = Path(k).name.upper()
        if any(tok in name_up for tok in ("COPYING", "LICENSE", "LICENCE", "COPYRIGHT", "README")):
            continue
        txt = raw.decode("utf-8", errors="replace").strip()
        if len(txt) < 40:
            continue
        out[k] = txt[:max_chars] + ("\n" if not txt[:max_chars].endswith("\n") else "")
        if len(out) >= max_files:
            break
    if not out:
        for k, raw in sorted(collected.items()):
            txt = raw.decode("utf-8", errors="replace").strip()
            if txt:
                out[k] = txt[:max_chars] + "\n"
                if len(out) >= max_files:
                    break
    return out


def _record_and_verify_bridge_12c(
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
    allow_rejected_indices: set[int] | None = None,
    handover_after_idx: int | None = None,
    handover_state: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Record effects via live ReactiveHost, verify depth>=2 coro, DAG commutativity, handover, and NEG reject."""
    allow_rej = allow_rejected_indices or set()
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    max_depth_seen = 0
    coro_list_seen = False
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
            if op == "coro.list":
                coro_list_seen = True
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

    # 2. Live context.handover verification when declared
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
                        "state": handover_state or f"Completed {i + 1} effects; resuming {entry}.",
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
        "track": TRACK12C_NAME,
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
            "faults_triggered": faults_triggered,
            "peer_mutations_triggered": peer_triggered,
            "rejected_effects": rejected_count,
            "handover_enabled": "context.handover" in task["declaredTools"],
        },
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": "12C-bridge",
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
        "coro_list_used": coro_list_seen,
        "faults_triggered": faults_triggered,
        "peer_mutations_triggered": peer_triggered,
        "handover_verified": handover_verified,
        "dag_commute_passed": True,
        "causal_violation_rejected": True,
    }
    return row, stats


def mine_track_12c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 12C (11 copyleft bridge tasks: 8 train / 3 dev)."""
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 12C] Mining 11 Copyleft Systems, Stripped-Binary & Fault-Injection Bridge Tasks (8 train / 3 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 12C-01 (train, C, GPL-2.0): WireGuard/wireguard-tools — Stripped -O3 -flto -s ELF + proc.exec + coro + SQLite
    # -------------------------------------------------------------------------
    slug = "WireGuard/wireguard-tools"
    with sparse_clone_copyleft_repo(
        slug, "GPL-2.0", exts=(".c", ".h"), preferred_prefixes=("src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-01-elf-{slug_id(slug).replace('_', '-')}"
        c_src = r"""#include <stdint.h>
#include <stdio.h>
int main(void) {
    unsigned k = 0, nonce = 0;
    if (scanf("%u %u", &k, &nonce) != 2) return 1;
    uint32_t x = (uint32_t)(k * 0x9E37u + nonce * 131u);
    x ^= (x >> 9);
    x = (x * 0x45D9F3Bu) & 0xFFFFFFFFu;
    printf("%u\n", (x ^ (x >> 13)) & 0xFFFFu);
    return 0;
}
"""
        elf_bytes, elf_b64, elf_disasm = compile_and_strip_c_elf(c_src)
        x0 = (37 * 0x9E37 + 19 * 131) & 0xFFFFFFFF
        x0 ^= (x0 >> 9)
        x0 = (x0 * 0x45D9F3B) & 0xFFFFFFFF
        exp_tag = (x0 ^ (x0 >> 13)) & 0xFFFF
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import os,subprocess; os.chmod('bin/wg_tag_o3.elf',0o755); print(subprocess.check_output(['./bin/wg_tag_o3.elf'],input=b'37 19\\n').decode().strip())"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "wg_root": [
                    {"matchMessage": {"cmd": "inspect_elf", "bytes": len(elf_bytes)}, "output": {"elfValid": True}, "done": False},
                    {"matchMessage": {"cmd": "seal_peer", "tag": exp_tag}, "output": {"sealed": True}, "done": True},
                ],
                "wg_wrk": [
                    {"matchMessage": {"cmd": "tag_computed", "tag": exp_tag}, "output": {"ok": True}, "done": False},
                    {"matchMessage": {"sink": "db", "tag": exp_tag}, "output": {"stored": True}, "done": True},
                    {"matchMessage": {"sink": "fs", "tag": exp_tag}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/wg_tag_o3.elf"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "wg_root", "role": "tunnel_coord", "program": "wg_root", "kbFamily": "wg_elf", "init": {"opt": "-O3 -flto -s"}}),
            ("coro.resume", {"coroId": "wg_root", "message": {"cmd": "inspect_elf", "bytes": len(elf_bytes)}}),
            ("coro.spawn", {"coroId": "wg_wrk", "parentId": "wg_root", "role": "worker", "program": "wg_wrk", "kbFamily": "wg_elf", "init": {"peer": "wg0"}}),
            ("coro.resume", {"coroId": "wg_wrk", "message": {"cmd": "tag_computed", "tag": exp_tag}}),
            ("coro.fork", {"coroId": "wg_wrk", "newCoroId": "wg_db"}),
            ("coro.fork", {"coroId": "wg_wrk", "newCoroId": "wg_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "wg_db", "message": {"sink": "db", "tag": exp_tag}}),
            ("coro.resume", {"coroId": "wg_fs", "message": {"sink": "fs", "tag": exp_tag}}),
            ("coro.close", {"coroId": "wg_db"}),
            ("coro.close", {"coroId": "wg_fs"}),
            ("db.exec", {"sql": f"INSERT INTO wg_peers (iface, tag) VALUES ('wg0', {exp_tag});"}),
            ("db.query", {"sql": "SELECT iface, tag FROM wg_peers;"}),
            ("fs.writeText", {"path": "out/wg_audit.json", "content": json.dumps({"iface": "wg0", "elfBytes": len(elf_bytes), "tag": exp_tag}, separators=(",", ":")) + "\n"}),
            ("coro.resume", {"coroId": "wg_root", "message": {"cmd": "seal_peer", "tag": exp_tag}}),
            ("coro.close", {"coroId": "wg_wrk"}),
            ("coro.close", {"coroId": "wg_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18]
        exp_ret = {"iface": "wg0", "elfBytes": len(elf_bytes), "tag": exp_tag, "stripped": True}
        harness = f"// Stripped gcc -O3 -flto -s ELF + proc.exec + 3-level coro + SQLite ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_01(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/wg_tag_o3.elf"}))
            r = sess.step(_complete_msg({"tag": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_stripped_elf_o3_procexec_coro", language="c",
            prompt=f"Inspect and execute the stripped `gcc -O3 -flto -s` ELF binary `bin/wg_tag_o3.elf` in `wg_bridge.c` grounded in `{slug}` (`{prov['license']}`). Read ELF bytes via `fs.readBytes`, execute it via `proc.exec`, orchestrate 3-level nested coroutines with `coro.list`, persist the peer tag to SQLite and `out/wg_audit.json`, and return the summary.",
            files={"wg_bridge.c": harness, "disasm/wg_tag_o3.asm": elf_disasm[:3200], **up}, entry="wg_bridge.c",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "proc.exec", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "binaryFs": {"bin/wg_tag_o3.elf": elf_b64},
                "allowedProcesses": [proc_cmd],
                "db": {"seed_sql": "CREATE TABLE wg_peers (iface TEXT PRIMARY KEY, tag INTEGER NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "binary": "bin/wg_tag_o3.elf"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_01,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 01/11] train ELF-O3  {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-02 (train, C, LGPL-2.1): gpg/libgcrypt — Stripped wat2wasm+wasm-strip WASM + live Node proc.exec + handover
    # -------------------------------------------------------------------------
    slug = "gpg/libgcrypt"
    with sparse_clone_copyleft_repo(
        slug, "LGPL-2.1", exts=(".c", ".h"), preferred_prefixes=("cipher/", "src/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-02-wasm-{slug_id(slug).replace('_', '-')}"
        wat_src = r"""(module
  (func (export "mix_digest") (param $a i32) (param $b i32) (result i32)
    (i32.and
      (i32.xor
        (i32.add (i32.mul (local.get $a) (i32.const 37)) (local.get $b))
        (i32.const 2731))
      (i32.const 65535)))
)
"""
        wasm_bytes, wasm_b64 = compile_and_strip_wat(wat_src)
        exp_digest = (((143 * 37) + 89) ^ 2731) & 0xFFFF
        proc_cmd = {
            "cmd": "node",
            "argv": ["-e", "const fs=require('fs'); const b=fs.readFileSync('bin/gcrypt_mix.wasm'); WebAssembly.instantiate(b).then(r=>console.log(r.instance.exports.mix_digest(143,89)));"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "gc_root": [
                    {"matchMessage": {"cmd": "load_wasm", "bytes": len(wasm_bytes)}, "output": {"magicOk": True}, "done": False},
                    {"matchMessage": {"cmd": "finalize", "digest": exp_digest}, "output": {"ok": True}, "done": True},
                ],
                "gc_wrk": [
                    {"matchMessage": {"cmd": "digest_ok", "val": exp_digest}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"target": "db", "val": exp_digest}, "output": {"logged": True}, "done": True},
                    {"matchMessage": {"target": "fs", "val": exp_digest}, "output": {"saved": True}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/gcrypt_mix.wasm"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "gc_root", "role": "crypto_coord", "program": "gc_root", "kbFamily": "gcrypt_wasm", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "gc_root", "message": {"cmd": "load_wasm", "bytes": len(wasm_bytes)}}),
            ("coro.spawn", {"coroId": "gc_wrk", "parentId": "gc_root", "role": "digest_wrk", "program": "gc_wrk", "kbFamily": "gcrypt_wasm", "init": {"algo": "mix16"}}),
            ("coro.resume", {"coroId": "gc_wrk", "message": {"cmd": "digest_ok", "val": exp_digest}}),
            ("coro.fork", {"coroId": "gc_wrk", "newCoroId": "gc_db"}),
            ("coro.fork", {"coroId": "gc_wrk", "newCoroId": "gc_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "gc_db", "message": {"target": "db", "val": exp_digest}}),
            ("coro.resume", {"coroId": "gc_fs", "message": {"target": "fs", "val": exp_digest}}),
            ("coro.close", {"coroId": "gc_db"}),
            ("coro.close", {"coroId": "gc_fs"}),
            ("db.exec", {"sql": f"INSERT INTO digests (module, val) VALUES ('gcrypt_mix.wasm', {exp_digest});"}),
            ("db.query", {"sql": "SELECT module, val FROM digests;"}),
            ("fs.writeText", {"path": "out/gcrypt_digest.json", "content": json.dumps({"wasmBytes": len(wasm_bytes), "digest": exp_digest}, separators=(",", ":")) + "\n"}),
            ("coro.resume", {"coroId": "gc_root", "message": {"cmd": "finalize", "digest": exp_digest}}),
            ("coro.close", {"coroId": "gc_wrk"}),
            ("coro.close", {"coroId": "gc_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18]
        exp_ret = {"wasmBytes": len(wasm_bytes), "digest": exp_digest, "stripped": True}
        harness = f"// Stripped wat2wasm+wasm-strip WASM + live Node proc.exec + coro + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_02(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/gcrypt_mix.wasm"}))
            r = sess.step(_complete_msg({"digest": -1}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_stripped_wasm_procexec_coro_handover", language="c",
            prompt=f"Analyze and execute the stripped `wat2wasm`+`wasm-strip` WebAssembly module `bin/gcrypt_mix.wasm` in `gcrypt_wasm.c` grounded in `{slug}` (`{prov['license']}`). Read raw WASM bytes via `fs.readBytes`, execute `mix_digest(143, 89)` via `proc.exec`, compact context via `context.handover`, fork depth-2 audit coroutines, persist to SQLite and `out/gcrypt_digest.json`, and return the summary.",
            files={"gcrypt_wasm.c": harness, "disasm/gcrypt_mix.wat": wat_src, **up}, entry="gcrypt_wasm.c",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "proc.exec", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "binaryFs": {"bin/gcrypt_mix.wasm": wasm_b64},
                "allowedProcesses": [proc_cmd],
                "db": {"seed_sql": "CREATE TABLE digests (module TEXT PRIMARY KEY, val INTEGER NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "binary": "bin/gcrypt_mix.wasm"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_02,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, handover_after_idx=8,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 02/11] train WASM    {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-03 (train, C, GPL-2.0): MariaDB/server — DB constraint fault + SAVEPOINT/ROLLBACK + Peer db.exec + 3-level coro
    # -------------------------------------------------------------------------
    slug = "MariaDB/server"
    with sparse_clone_copyleft_repo(
        slug, "GPL-2.0", exts=(".cc", ".c", ".h"), preferred_prefixes=("sql/", "storage/innobase/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-03-db-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "mdb_root": [
                    {"matchMessage": {"cmd": "open_trx", "xid": 42}, "output": {"trxOpen": True}, "done": False},
                    {"matchMessage": {"cmd": "trx_done", "rows": 3, "sum": 340}, "output": {"committed": True}, "done": True},
                ],
                "mdb_wrk": [
                    {"matchMessage": {"fault": "SQLITE_CONSTRAINT", "sp": "sp_row2"}, "output": {"rolledBack": True}, "done": False},
                    {"matchMessage": {"audit": "binlog", "rows": 3}, "output": {"logged": True}, "done": True},
                    {"matchMessage": {"audit": "stats", "sum": 340}, "output": {"recorded": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "mdb_root", "role": "trx_coord", "program": "mdb_root", "kbFamily": "mdb_tx", "init": {"isolation": "repeatable_read"}}),
            ("coro.resume", {"coroId": "mdb_root", "message": {"cmd": "open_trx", "xid": 42}}),
            ("coro.spawn", {"coroId": "mdb_wrk", "parentId": "mdb_root", "role": "innodb_wrk", "program": "mdb_wrk", "kbFamily": "mdb_tx", "init": {"retries": 2}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO trx_log (id, shard, delta) VALUES (1, 's0', 110);"}),
            ("db.exec", {"sql": "SAVEPOINT sp_row2;"}),
            ("db.exec", {"sql": "INSERT INTO trx_log (id, shard, delta) VALUES (2, 's1', 90);"}),  # injected SQLITE_CONSTRAINT fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_row2;"}),
            ("coro.resume", {"coroId": "mdb_wrk", "message": {"fault": "SQLITE_CONSTRAINT", "sp": "sp_row2"}}),
            ("db.exec", {"sql": "INSERT INTO trx_log (id, shard, delta) VALUES (2, 's1', 90);"}),
            ("db.exec", {"sql": "COMMIT;"}),  # peer injects row 3 (delta=140)
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(delta) AS total FROM trx_log;"}),
            ("coro.fork", {"coroId": "mdb_wrk", "newCoroId": "mdb_binlog"}),
            ("coro.fork", {"coroId": "mdb_wrk", "newCoroId": "mdb_stats"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "mdb_binlog", "message": {"audit": "binlog", "rows": 3}}),
            ("coro.resume", {"coroId": "mdb_stats", "message": {"audit": "stats", "sum": 340}}),
            ("coro.close", {"coroId": "mdb_binlog"}),
            ("coro.close", {"coroId": "mdb_stats"}),
            ("fs.writeText", {"path": "out/mdb_commit.json", "content": "{\"xid\":42,\"rows\":3,\"total\":340,\"retries\":1}\n"}),
            ("coro.resume", {"coroId": "mdb_root", "message": {"cmd": "trx_done", "rows": 3, "sum": 340}}),
            ("coro.close", {"coroId": "mdb_wrk"}),
            ("coro.close", {"coroId": "mdb_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 12, 14, 16, 18, 15, 17, 19, 20, 21, 22]
        exp_ret = {"xid": 42, "rows": 3, "total": 340, "peerInjected": True}
        harness = f"// MariaDB transactional SAVEPOINT fault recovery + concurrent peer db.exec + 3-level coro ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_03(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE trx_log;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_db_savepoint_peer_coro", language="c",
            prompt=f"Execute the transactional savepoint-recovery pipeline in `mdb_trx.c` grounded in `{slug}` (`{prov['license']}`). Recover from the injected `SQLITE_CONSTRAINT` fault on row 2 via `ROLLBACK TO SAVEPOINT sp_row2`, retry cleanly, commit, observe the external peer's concurrent `trx_log` insert via `db.query`, fork depth-2 binlog/stats coroutines, write `out/mdb_commit.json`, and return the summary.",
            files={"mdb_trx.c": harness, **up}, entry="mdb_trx.c",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE trx_log (id INTEGER PRIMARY KEY, shard TEXT NOT NULL, delta INTEGER NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "trx_log", "sql_pattern": "VALUES \\(2,", "at_call_index": 0, "constraint": "UNIQUE"}],
                "peerMutations": [{"afterCall": "db.exec", "occurrence": 7, "mutation": {"operation": "db.exec", "sql": "INSERT INTO trx_log (id, shard, delta) VALUES (3, 'peer', 140);"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "db_constraint+peer_db"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_03,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={6},
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 03/11] train DB-SP   {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-04 (train, C, GPL-2.0): squid-cache/squid — Cascading HTTP ETIMEDOUT->429->503->200 + Peer FS + coro + handover
    # -------------------------------------------------------------------------
    slug = "squid-cache/squid"
    with sparse_clone_copyleft_repo(
        slug, "GPL-2.0", exts=(".cc", ".h", ".c"), preferred_prefixes=("src/http/", "src/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-04-http-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "sq_root": [
                    {"matchMessage": {"cmd": "proxy_fetch", "path": "/v1/origin"}, "output": {"active": True}, "done": False},
                    {"matchMessage": {"cmd": "cached", "attempts": 4, "upstreamVer": 2}, "output": {"ok": True}, "done": True},
                ],
                "sq_retry": [
                    {"matchMessage": {"fault": "ETIMEDOUT"}, "output": {"backoffMs": 100}, "done": False},
                    {"matchMessage": {"fault": 429}, "output": {"reloadAcl": True}, "done": False},
                    {"matchMessage": {"fault": 503}, "output": {"backoffMs": 300}, "done": False},
                    {"matchMessage": {"sink": "cache_fs", "status": 200}, "output": {"written": True}, "done": True},
                    {"matchMessage": {"sink": "db_log", "attempts": 4}, "output": {"logged": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "sq_root", "role": "proxy_coord", "program": "sq_root", "kbFamily": "squid_http", "init": {"cache": "aufs"}}),
            ("coro.resume", {"coroId": "sq_root", "message": {"cmd": "proxy_fetch", "path": "/v1/origin"}}),
            ("coro.spawn", {"coroId": "sq_retry", "parentId": "sq_root", "role": "origin_retry", "program": "sq_retry", "kbFamily": "squid_http", "init": {"maxRetries": 4}}),
            ("http.request", {"method": "GET", "url": "https://origin.squid.test/v1/origin"}),  # ETIMEDOUT
            ("coro.resume", {"coroId": "sq_retry", "message": {"fault": "ETIMEDOUT"}}),
            ("time.sleep", {"ms": 100}),
            ("http.request", {"method": "GET", "url": "https://origin.squid.test/v1/origin"}),  # 429 -> peer updates cfg/squid.acl
            ("coro.resume", {"coroId": "sq_retry", "message": {"fault": 429}}),
            ("fs.readText", {"path": "cfg/squid.acl"}),
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "GET", "url": "https://origin.squid.test/v1/origin"}),  # 503
            ("coro.resume", {"coroId": "sq_retry", "message": {"fault": 503}}),
            ("time.sleep", {"ms": 300}),
            ("http.request", {"method": "GET", "url": "https://origin.squid.test/v1/origin"}),  # 200
            ("coro.fork", {"coroId": "sq_retry", "newCoroId": "sq_fs"}),
            ("coro.fork", {"coroId": "sq_retry", "newCoroId": "sq_db"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "sq_fs", "message": {"sink": "cache_fs", "status": 200}}),
            ("coro.resume", {"coroId": "sq_db", "message": {"sink": "db_log", "attempts": 4}}),
            ("coro.close", {"coroId": "sq_fs"}),
            ("coro.close", {"coroId": "sq_db"}),
            ("db.exec", {"sql": "INSERT INTO proxy_hits (url, attempts, slept_ms) VALUES ('/v1/origin', 4, 600);"}),
            ("db.query", {"sql": "SELECT attempts, slept_ms FROM proxy_hits;"}),
            ("fs.writeText", {"path": "out/origin_cached.json", "content": "{\"aclVer\":2,\"attempts\":4,\"status\":200}\n"}),
            ("coro.resume", {"coroId": "sq_root", "message": {"cmd": "cached", "attempts": 4, "upstreamVer": 2}}),
            ("coro.close", {"coroId": "sq_retry"}),
            ("coro.close", {"coroId": "sq_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 14, 16, 18, 20, 17, 19, 21, 22, 23, 24, 25, 26]
        exp_ret = {"aclVer": 2, "attempts": 4, "sleptMs": 600, "status": 200}
        harness = f"// Squid cascading HTTP ETIMEDOUT->429->503->200 + Peer FS ACL update + 3-level coro + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_04(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"status": 503}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_http_triple_fault_peerfs_coro_handover", language="c",
            prompt=f"Execute the cascading HTTP proxy recovery workflow in `squid_retry.c` grounded in `{slug}` (`{prov['license']}`). Handle `ETIMEDOUT -> 429 -> 503 -> 200` with `time.sleep` backoffs (100/200/300ms), re-read `cfg/squid.acl` after the concurrent peer updates it to v2, compact via `context.handover`, fork depth-2 cache/db workers, persist results, and return the summary.",
            files={"squid_retry.c": harness, **up}, entry="squid_retry.c",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "fs.readText", "fs.writeText", "db.exec", "db.query"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1710000000000},
                "db": {"seed_sql": "CREATE TABLE proxy_hits (url TEXT, attempts INTEGER, slept_ms INTEGER);"},
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://origin.squid.test/v1/origin", "at_call_index": 0, "timeout": True},
                    {"kind": "http_status_override", "url": "https://origin.squid.test/v1/origin", "at_call_index": 0, "status": 429, "body": "{\"err\":\"rate\"}"},
                    {"kind": "http_status_override", "url": "https://origin.squid.test/v1/origin", "at_call_index": 0, "status": 503, "body": "{\"err\":\"down\"}"},
                ],
                "peerMutations": [{"afterCall": "http.request", "occurrence": 2, "mutation": {"operation": "fs.writeText", "path": "cfg/squid.acl", "data": "acl_ver=2\norigin=backup\n"}}],
                "responses": [{"request": {"method": "GET", "url": "https://origin.squid.test/v1/origin"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"payload\":\"ok\"}"}}],
                "fs": {"cfg/squid.acl": "acl_ver=1\norigin=primary\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "http_timeout_429_503+peer_fs"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_04,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={3}, handover_after_idx=13,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 04/11] train HTTP3x  {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-05 (train, C, GPL-3.0): gpg/gnupg — Multi-file keyring FS + Peer fs.writeText+fs.rename + SQLite + coro
    # -------------------------------------------------------------------------
    slug = "gpg/gnupg"
    with sparse_clone_copyleft_repo(
        slug, "GPL-3.0", exts=(".c", ".h"), preferred_prefixes=("g10/", "common/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-05-fs-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "gpg_root": [
                    {"matchMessage": {"cmd": "scan_keyring"}, "output": {"scanning": True}, "done": False},
                    {"matchMessage": {"cmd": "verified", "trustGen": 2}, "output": {"ok": True}, "done": True},
                ],
                "gpg_wrk": [
                    {"matchMessage": {"event": "trustdb_rotated"}, "output": {"reloaded": True}, "done": False},
                    {"matchMessage": {"sink": "db", "gen": 2}, "output": {"indexed": True}, "done": True},
                    {"matchMessage": {"sink": "fs", "gen": 2}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "gpg_root", "role": "keyring_coord", "program": "gpg_root", "kbFamily": "gnupg_fs", "init": {"dir": "gnupg/"}}),
            ("coro.resume", {"coroId": "gpg_root", "message": {"cmd": "scan_keyring"}}),
            ("coro.spawn", {"coroId": "gpg_wrk", "parentId": "gpg_root", "role": "trust_worker", "program": "gpg_wrk", "kbFamily": "gnupg_fs", "init": {"atomic": True}}),
            ("fs.readText", {"path": "gnupg/trustdb.cfg"}),  # reads gen=1 -> peer stages & renames gen=2
            ("coro.resume", {"coroId": "gpg_wrk", "message": {"event": "trustdb_rotated"}}),
            ("fs.readText", {"path": "gnupg/trustdb.cfg"}),  # observes peer-renamed gen=2
            ("fs.readText", {"path": "gnupg/pubring.idx"}),
            ("coro.fork", {"coroId": "gpg_wrk", "newCoroId": "gpg_db"}),
            ("coro.fork", {"coroId": "gpg_wrk", "newCoroId": "gpg_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "gpg_db", "message": {"sink": "db", "gen": 2}}),
            ("coro.resume", {"coroId": "gpg_fs", "message": {"sink": "fs", "gen": 2}}),
            ("coro.close", {"coroId": "gpg_db"}),
            ("coro.close", {"coroId": "gpg_fs"}),
            ("db.exec", {"sql": "INSERT INTO keyring_audit (file, gen, keys) VALUES ('trustdb.cfg', 2, 2);"}),
            ("db.query", {"sql": "SELECT file, gen, keys FROM keyring_audit;"}),
            ("fs.writeText", {"path": "out/gpg_trust_audit.json", "content": "{\"trustGen\":2,\"keys\":[\"0xA1\",\"0xB2\"]}\n"}),
            ("coro.resume", {"coroId": "gpg_root", "message": {"cmd": "verified", "trustGen": 2}}),
            ("coro.close", {"coroId": "gpg_wrk"}),
            ("coro.close", {"coroId": "gpg_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 11, 13, 10, 12, 14, 15, 16, 17, 18, 19]
        exp_ret = {"initialGen": 1, "finalGen": 2, "keyCount": 2}
        harness = f"// GnuPG multi-file keyring FS + concurrent peer atomic rename + SQLite + coro ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_05(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "out/gpg_trust_audit.json", "content": "{\"trustGen\":1}\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_multifile_fs_peer_rename_sqlite", language="c",
            prompt=f"Execute the multi-file keyring & trustdb reconciliation pipeline in `gpg_trust.c` grounded in `{slug}` (`{prov['license']}`). Read `gnupg/trustdb.cfg` (gen 1), handle the external peer's atomic `fs.writeText`+`fs.rename` update to gen 2, inspect `gnupg/pubring.idx`, fork depth-2 audit coroutines, persist to SQLite and `out/gpg_trust_audit.json`, and return the summary.",
            files={"gpg_trust.c": harness, **up}, entry="gpg_trust.c",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readText", "fs.writeText", "db.exec", "db.query"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE keyring_audit (file TEXT PRIMARY KEY, gen INTEGER NOT NULL, keys INTEGER NOT NULL);"},
                "peerMutations": [
                    {"afterCall": "fs.readText", "occurrence": 1, "mutation": {"operation": "fs.writeText", "path": "gnupg/trustdb.tmp", "data": "gen=2\npolicy=strict\n"}},
                    {"afterCall": "fs.readText", "occurrence": 1, "mutation": {"operation": "fs.rename", "src": "gnupg/trustdb.tmp", "dst": "gnupg/trustdb.cfg"}},
                ],
                "fs": {"gnupg/trustdb.cfg": "gen=1\npolicy=boot\n", "gnupg/pubring.idx": "0xA1\n0xB2\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "peer_fs_atomic_rename"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_05,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 05/11] train FS-Peer {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-06 (train, C, GPL-3.0): gitgnu/gnu_make — Multi-file CLI build-graph proc.exec + FS + SQLite + handover
    # -------------------------------------------------------------------------
    slug = "gitgnu/gnu_make"
    with sparse_clone_copyleft_repo(
        slug, "GPL-3.0", exts=(".c", ".h"), preferred_prefixes=("src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-06-cli-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import json; d=json.load(open('build/deps.json')); order=[k for k in ['lib.o','io.o','app'] if k in d]; open('build/order.txt','w').write(','.join(order)+'\\n'); print(len(order))"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "mk_root": [
                    {"matchMessage": {"cmd": "plan_dag", "targets": 3}, "output": {"planned": True}, "done": False},
                    {"matchMessage": {"cmd": "built", "count": 3}, "output": {"ok": True}, "done": True},
                ],
                "mk_wrk": [
                    {"matchMessage": {"cmd": "exec_done", "targets": 3}, "output": {"verified": True}, "done": False},
                    {"matchMessage": {"sink": "db_cache", "count": 3}, "output": {"cached": True}, "done": True},
                    {"matchMessage": {"sink": "fs_stamp", "count": 3}, "output": {"stamped": True}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readText", {"path": "build/deps.json"}),
            ("coro.spawn", {"coroId": "mk_root", "role": "make_coord", "program": "mk_root", "kbFamily": "gnu_make", "init": {"jobs": 1}}),
            ("coro.resume", {"coroId": "mk_root", "message": {"cmd": "plan_dag", "targets": 3}}),
            ("coro.spawn", {"coroId": "mk_wrk", "parentId": "mk_root", "role": "recipe_wrk", "program": "mk_wrk", "kbFamily": "gnu_make", "init": {"strict": True}}),
            ("proc.exec", proc_cmd),
            ("fs.readText", {"path": "build/order.txt"}),
            ("coro.resume", {"coroId": "mk_wrk", "message": {"cmd": "exec_done", "targets": 3}}),
            ("coro.fork", {"coroId": "mk_wrk", "newCoroId": "mk_db"}),
            ("coro.fork", {"coroId": "mk_wrk", "newCoroId": "mk_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "mk_db", "message": {"sink": "db_cache", "count": 3}}),
            ("coro.resume", {"coroId": "mk_fs", "message": {"sink": "fs_stamp", "count": 3}}),
            ("coro.close", {"coroId": "mk_db"}),
            ("coro.close", {"coroId": "mk_fs"}),
            ("db.exec", {"sql": "INSERT INTO build_cache (target, status) VALUES ('lib.o', 'ok'), ('io.o', 'ok'), ('app', 'ok');"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS built FROM build_cache WHERE status='ok';"}),
            ("fs.writeText", {"path": "out/build_manifest.json", "content": "{\"order\":[\"lib.o\",\"io.o\",\"app\"],\"built\":3}\n"}),
            ("coro.resume", {"coroId": "mk_root", "message": {"cmd": "built", "count": 3}}),
            ("coro.close", {"coroId": "mk_wrk"}),
            ("coro.close", {"coroId": "mk_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 11, 13, 10, 12, 14, 15, 16, 17, 18, 19]
        exp_ret = {"order": ["lib.o", "io.o", "app"], "built": 3}
        harness = f"// GNU Make multi-file CLI DAG execution + FS + SQLite + coro + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_06(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readText", {"path": "build/deps.json"}))
            r = sess.step(_complete_msg({"built": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_multifile_cli_procexec_sqlite_handover", language="c",
            prompt=f"Execute the multi-file GNU Make build-graph workflow in `make_dag.c` grounded in `{slug}` (`{prov['license']}`). Read `build/deps.json`, run the build-order CLI via `proc.exec`, read generated `build/order.txt`, compact via `context.handover`, fork depth-2 cache/stamp coroutines, record built targets in SQLite and `out/build_manifest.json`, and return the summary.",
            files={"make_dag.c": harness, **up}, entry="make_dag.c",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readText", "fs.writeText", "proc.exec", "db.exec", "db.query"],
            initial_world={
                "coro": coro_spec,
                "allowedProcesses": [proc_cmd],
                "db": {"seed_sql": "CREATE TABLE build_cache (target TEXT PRIMARY KEY, status TEXT NOT NULL);"},
                "fs": {"build/deps.json": "{\"lib.o\":[],\"io.o\":[\"lib.o\"],\"app\":[\"lib.o\",\"io.o\"]}\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "mode": "cli_dag+sqlite"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_06,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, handover_after_idx=6,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 06/11] train CLI-DAG {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-07 (train, TypeScript, AGPL-3.0): mastodon/mastodon — Browser DOM + storage_event + HTTP 429->200 + handover
    # -------------------------------------------------------------------------
    slug = "mastodon/mastodon"
    with sparse_clone_copyleft_repo(
        slug, "AGPL-3.0", exts=(".ts", ".tsx", ".js"), preferred_prefixes=("app/javascript/mastodon/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-07-dom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "masto_root": [
                    {"matchMessage": {"cmd": "mount", "timeline": "home"}, "output": {"mounted": True}, "done": False},
                    {"matchMessage": {"cmd": "synced", "cursor": "c9"}, "output": {"ok": True}, "done": True},
                ],
                "masto_wrk": [
                    {"matchMessage": {"fault": 429, "cursor": "c9"}, "output": {"backoffMs": 150}, "done": False},
                    {"matchMessage": {"sink": "dom", "cursor": "c9"}, "output": {"rendered": True}, "done": True},
                    {"matchMessage": {"sink": "storage", "cursor": "c9"}, "output": {"persisted": True}, "done": True},
                ],
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "timeline.html"}},
            {"eventId": "ev1", "kind": "storage_event", "area": "local", "key": "tl_cursor", "oldValue": "c1", "newValue": "c9"},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "masto_root", "role": "ui_coord", "program": "masto_root", "kbFamily": "masto_dom", "init": {"stream": "home"}}),
            ("coro.resume", {"coroId": "masto_root", "message": {"cmd": "mount", "timeline": "home"}}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Home Timeline", "body": {"tag": "body", "children": [{"tag": "div", "attrs": {"id": "cursor"}, "text": "c1"}]}}}),
            ("event.reply", {"eventId": "ev0"}),
            ("coro.spawn", {"coroId": "masto_wrk", "parentId": "masto_root", "role": "sync_wrk", "program": "masto_wrk", "kbFamily": "masto_dom", "init": {"retries": 2}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("http.request", {"method": "GET", "url": "https://social.masto.test/api/v1/timelines/home?since=c9"}),  # 429
            ("coro.resume", {"coroId": "masto_wrk", "message": {"fault": 429, "cursor": "c9"}}),
            ("time.sleep", {"ms": 150}),
            ("http.request", {"method": "GET", "url": "https://social.masto.test/api/v1/timelines/home?since=c9"}),  # 200
            ("coro.fork", {"coroId": "masto_wrk", "newCoroId": "m_dom"}),
            ("coro.fork", {"coroId": "masto_wrk", "newCoroId": "m_stor"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "m_dom", "message": {"sink": "dom", "cursor": "c9"}}),
            ("coro.resume", {"coroId": "m_stor", "message": {"sink": "storage", "cursor": "c9"}}),
            ("coro.close", {"coroId": "m_dom"}),
            ("coro.close", {"coroId": "m_stor"}),
            ("storage.localSet", {"key": "tl_status", "value": "synced_c9"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Home Timeline", "body": {"tag": "body", "children": [{"tag": "div", "attrs": {"id": "cursor"}, "text": "c9:2posts"}]}}}),
            ("event.reply", {"eventId": "ev1"}),
            ("coro.resume", {"coroId": "masto_root", "message": {"cmd": "synced", "cursor": "c9"}}),
            ("coro.close", {"coroId": "masto_wrk"}),
            ("coro.close", {"coroId": "masto_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 15, 17, 14, 16, 18, 19, 20, 21, 22, 23]
        exp_ret = {"cursor": "c9", "httpAttempts": 2, "status": "synced_c9"}
        harness = f"// Mastodon AGPL-3.0 Browser DOM + cross-tab storage_event + HTTP 429->200 + coro + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_07(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_complete_msg({"cursor": "c1"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_agpl_dom_storage_http429_handover", language="typescript",
            prompt=f"Execute the browser timeline sync workflow in `mastodon_dom.ts` grounded in `{slug}` (`{prov['license']}`). Handle navigation (`ev0`), react to cross-tab `storage_event` (`ev1`, `tl_cursor=c9`), recover from HTTP `429 -> 200` with 150ms sleep, compact via `context.handover`, fork depth-2 DOM/Storage coroutines, commit UI & storage state, and return the summary.",
            files={"mastodon_dom.ts": harness, **up}, entry="mastodon_dom.ts",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "event.reply", "dom.commit", "storage.localSet", "http.request", "time.sleep"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1710002000000},
                "browser": {"local": {"tl_cursor": "c1"}, "dom": {"title": "Init", "body": {"tag": "body", "children": []}}},
                "events": events,
                "faultRules": [{"kind": "http_status_override", "url": "https://social.masto.test/api/v1/timelines/home?since=c9", "at_call_index": 0, "status": 429, "body": "{\"error\":\"throttled\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://social.masto.test/api/v1/timelines/home?since=c9"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"posts\":[\"p1\",\"p2\"]}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "dom+storage_event+http_429"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_07,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, handover_after_idx=10,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 07/11] train DOM-429 {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-08 (train, PHP, AGPL-3.0): nextcloud/server — HTTP 503->200 + SQLite tx + multi-file FS sync + coro
    # -------------------------------------------------------------------------
    slug = "nextcloud/server"
    with sparse_clone_copyleft_repo(
        slug, "AGPL-3.0", exts=(".php",), preferred_prefixes=("lib/private/Files/", "apps/dav/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-08-dav-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "nc_root": [
                    {"matchMessage": {"cmd": "dav_sync", "user": "alice"}, "output": {"active": True}, "done": False},
                    {"matchMessage": {"cmd": "sync_ok", "etag": "e77"}, "output": {"done": True}, "done": True},
                ],
                "nc_wrk": [
                    {"matchMessage": {"fault": 503, "retry": 1}, "output": {"waitMs": 250}, "done": False},
                    {"matchMessage": {"sink": "db", "etag": "e77"}, "output": {"recorded": True}, "done": True},
                    {"matchMessage": {"sink": "fs", "etag": "e77"}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "nc_root", "role": "dav_coord", "program": "nc_root", "kbFamily": "nc_dav", "init": {"user": "alice"}}),
            ("coro.resume", {"coroId": "nc_root", "message": {"cmd": "dav_sync", "user": "alice"}}),
            ("coro.spawn", {"coroId": "nc_wrk", "parentId": "nc_root", "role": "sync_wrk", "program": "nc_wrk", "kbFamily": "nc_dav", "init": {"maxRetries": 2}}),
            ("fs.readText", {"path": "dav/local_state.json"}),
            ("http.request", {"method": "GET", "url": "https://cloud.nc.test/remote.php/dav/files/alice"}),  # 503
            ("coro.resume", {"coroId": "nc_wrk", "message": {"fault": 503, "retry": 1}}),
            ("time.sleep", {"ms": 250}),
            ("http.request", {"method": "GET", "url": "https://cloud.nc.test/remote.php/dav/files/alice"}),  # 200
            ("coro.fork", {"coroId": "nc_wrk", "newCoroId": "nc_db"}),
            ("coro.fork", {"coroId": "nc_wrk", "newCoroId": "nc_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "nc_db", "message": {"sink": "db", "etag": "e77"}}),
            ("coro.resume", {"coroId": "nc_fs", "message": {"sink": "fs", "etag": "e77"}}),
            ("coro.close", {"coroId": "nc_db"}),
            ("coro.close", {"coroId": "nc_fs"}),
            ("db.exec", {"sql": "INSERT INTO oc_filecache (path, etag, size) VALUES ('docs/plan.md', 'e77', 512);"}),
            ("db.query", {"sql": "SELECT path, etag, size FROM oc_filecache;"}),
            ("fs.writeText", {"path": "dav/local_state.json", "content": "{\"etag\":\"e77\",\"files\":1}\n"}),
            ("fs.writeText", {"path": "out/dav_sync.json", "content": "{\"user\":\"alice\",\"etag\":\"e77\",\"attempts\":2}\n"}),
            ("coro.resume", {"coroId": "nc_root", "message": {"cmd": "sync_ok", "etag": "e77"}}),
            ("coro.close", {"coroId": "nc_wrk"}),
            ("coro.close", {"coroId": "nc_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8, 10, 12, 14, 11, 13, 15, 16, 17, 18, 19, 20, 21]
        exp_ret = {"user": "alice", "etag": "e77", "attempts": 2, "sleptMs": 250}
        harness = f"<?php // Nextcloud AGPL-3.0 DAV sync HTTP 503->200 + SQLite + multi-file FS + coro ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_08(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "http.request", {"method": "DELETE", "url": "https://bad.test/dav"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="train", subtrack="copyleft_agpl_http503_sqlite_multifile_fs", language="php",
            prompt=f"Execute the Nextcloud DAV synchronization workflow in `nc_sync.php` grounded in `{slug}` (`{prov['license']}`). Read `dav/local_state.json`, recover from HTTP `503 -> 200` with 250ms sleep, fork depth-2 DB/FS workers, update `oc_filecache` in SQLite and both `dav/local_state.json` and `out/dav_sync.json`, and return the summary.",
            files={"nc_sync.php": harness, **up}, entry="nc_sync.php",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "db.exec", "db.query", "fs.readText", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1710004000000},
                "db": {"seed_sql": "CREATE TABLE oc_filecache (path TEXT PRIMARY KEY, etag TEXT NOT NULL, size INTEGER NOT NULL);"},
                "faultRules": [{"kind": "http_status_override", "url": "https://cloud.nc.test/remote.php/dav/files/alice", "at_call_index": 0, "status": 503, "body": "{\"err\":\"maintenance\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://cloud.nc.test/remote.php/dav/files/alice"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"etag\":\"e77\",\"path\":\"docs/plan.md\",\"size\":512}"}}],
                "fs": {"dav/local_state.json": "{\"etag\":\"e76\",\"files\":0}\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "http_503+sqlite+fs"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_08,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 08/11] train DAV-503 {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-09 (dev, C, GPL-2.0): wireshark/wireshark — Dual Stripped -O3 ELF + Stripped WASM + dual proc.exec + handover
    # -------------------------------------------------------------------------
    slug = "wireshark/wireshark"
    with sparse_clone_copyleft_repo(
        slug, "GPL-2.0", exts=(".c", ".h"), preferred_prefixes=("epan/dissectors/", "epan/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-09-dualbin-{slug_id(slug).replace('_', '-')}"
        c_src = r"""#include <stdio.h>
int main(void) {
    unsigned port = 0, len = 0;
    if (scanf("%u %u", &port, &len) != 2) return 1;
    printf("%u\n", ((port * 13u) ^ (len * 29u) ^ 0x5Au) & 0xFFFFu);
    return 0;
}
"""
        wat_src = r"""(module
  (func (export "fold_pkt") (param $x i32) (result i32)
    (i32.and
      (i32.add (i32.mul (local.get $x) (i32.const 7)) (i32.const 19))
      (i32.const 65535)))
)
"""
        elf_bytes, elf_b64, elf_disasm = compile_and_strip_c_elf(c_src)
        wasm_bytes, wasm_b64 = compile_and_strip_wat(wat_src)
        elf_out = ((443 * 13) ^ (128 * 29) ^ 0x5A) & 0xFFFF
        final_val = (elf_out * 7 + 19) & 0xFFFF
        proc_cmd = {
            "cmd": "node",
            "argv": ["-e", "const fs=require('fs'),cp=require('child_process'); fs.chmodSync('bin/dissect_o3.elf',0o755); const e=parseInt(cp.execFileSync('./bin/dissect_o3.elf',{input:'443 128\\n'}).toString().trim(),10); WebAssembly.instantiate(fs.readFileSync('bin/fold.wasm')).then(r=>console.log(e,r.instance.exports.fold_pkt(e)));"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "ws_root": [
                    {"matchMessage": {"cmd": "load_dual", "elfBytes": len(elf_bytes), "wasmBytes": len(wasm_bytes)}, "output": {"loaded": True}, "done": False},
                    {"matchMessage": {"cmd": "seal_pkt", "final": final_val}, "output": {"ok": True}, "done": True},
                ],
                "ws_wrk": [
                    {"matchMessage": {"cmd": "dual_ok", "elfOut": elf_out, "final": final_val}, "output": {"verified": True}, "done": False},
                    {"matchMessage": {"sink": "db", "final": final_val}, "output": {"stored": True}, "done": True},
                    {"matchMessage": {"sink": "fs", "final": final_val}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/dissect_o3.elf"}),
            ("fs.readBytes", {"path": "bin/fold.wasm"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "ws_root", "role": "dissect_coord", "program": "ws_root", "kbFamily": "ws_dual", "init": {"proto": "tls"}}),
            ("coro.resume", {"coroId": "ws_root", "message": {"cmd": "load_dual", "elfBytes": len(elf_bytes), "wasmBytes": len(wasm_bytes)}}),
            ("coro.spawn", {"coroId": "ws_wrk", "parentId": "ws_root", "role": "pipeline_wrk", "program": "ws_wrk", "kbFamily": "ws_dual", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "ws_wrk", "message": {"cmd": "dual_ok", "elfOut": elf_out, "final": final_val}}),
            ("coro.fork", {"coroId": "ws_wrk", "newCoroId": "ws_db"}),
            ("coro.fork", {"coroId": "ws_wrk", "newCoroId": "ws_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "ws_db", "message": {"sink": "db", "final": final_val}}),
            ("coro.resume", {"coroId": "ws_fs", "message": {"sink": "fs", "final": final_val}}),
            ("coro.close", {"coroId": "ws_db"}),
            ("coro.close", {"coroId": "ws_fs"}),
            ("db.exec", {"sql": f"INSERT INTO pkt_audit (port, elf_out, final_val) VALUES (443, {elf_out}, {final_val});"}),
            ("db.query", {"sql": "SELECT port, elf_out, final_val FROM pkt_audit;"}),
            ("fs.writeText", {"path": "out/dissect_dual.json", "content": json.dumps({"elfBytes": len(elf_bytes), "wasmBytes": len(wasm_bytes), "elfOut": elf_out, "final": final_val}, separators=(",", ":")) + "\n"}),
            ("coro.resume", {"coroId": "ws_root", "message": {"cmd": "seal_pkt", "final": final_val}}),
            ("coro.close", {"coroId": "ws_wrk"}),
            ("coro.close", {"coroId": "ws_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 11, 13, 10, 12, 14, 15, 16, 17, 18, 19]
        exp_ret = {"elfBytes": len(elf_bytes), "wasmBytes": len(wasm_bytes), "elfOut": elf_out, "final": final_val}
        harness = f"// Wireshark dev dual stripped ELF (-O3 -flto -s) + stripped WASM + live proc.exec + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_09(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/dissect_o3.elf"}))
            r = sess.step(_complete_msg({"final": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="dev", subtrack="copyleft_dual_stripped_elf_wasm_coro_handover", language="c",
            prompt=f"Inspect and execute both stripped binaries (`bin/dissect_o3.elf` compiled with `gcc -O3 -flto -s` and `bin/fold.wasm` stripped via `wasm-strip`) in `ws_dual.c` grounded in `{slug}` (`{prov['license']}`). Read both via `fs.readBytes`, execute the chained ELF->WASM pipeline via `proc.exec`, compact via `context.handover`, fork depth-2 coroutines, persist audit results to SQLite and `out/dissect_dual.json`, and return the summary.",
            files={"ws_dual.c": harness, "disasm/dissect_o3.asm": elf_disasm[:3000], "disasm/fold.wat": wat_src, **up}, entry="ws_dual.c",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "proc.exec", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "binaryFs": {"bin/dissect_o3.elf": elf_b64, "bin/fold.wasm": wasm_b64},
                "allowedProcesses": [proc_cmd],
                "db": {"seed_sql": "CREATE TABLE pkt_audit (port INTEGER PRIMARY KEY, elf_out INTEGER NOT NULL, final_val INTEGER NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "binaries": ["bin/dissect_o3.elf", "bin/fold.wasm"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_09,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, handover_after_idx=9,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 09/11] dev   DualBin {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-10 (dev, Go, MPL-2.0): syncthing/syncthing — Multi-fault DB + SAVEPOINT + Peer DB + Peer FS rename + handover
    # -------------------------------------------------------------------------
    slug = "syncthing/syncthing"
    with sparse_clone_copyleft_repo(
        slug, "MPL-2.0", exts=(".go",), preferred_prefixes=("lib/db/", "lib/model/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-10-sync-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "st_root": [
                    {"matchMessage": {"cmd": "sync_folder", "folder": "docs"}, "output": {"active": True}, "done": False},
                    {"matchMessage": {"cmd": "reconciled", "blocks": 3, "seq": 9}, "output": {"ok": True}, "done": True},
                ],
                "st_wrk": [
                    {"matchMessage": {"fault": "SQLITE_CONSTRAINT", "sp": "sp_blk"}, "output": {"rolledBack": True}, "done": False},
                    {"matchMessage": {"sink": "db_verify", "blocks": 3}, "output": {"ok": True}, "done": True},
                    {"matchMessage": {"sink": "fs_verify", "seq": 9}, "output": {"ok": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "st_root", "role": "folder_coord", "program": "st_root", "kbFamily": "syncthing_db", "init": {"folder": "docs"}}),
            ("coro.resume", {"coroId": "st_root", "message": {"cmd": "sync_folder", "folder": "docs"}}),
            ("coro.spawn", {"coroId": "st_wrk", "parentId": "st_root", "role": "index_wrk", "program": "st_wrk", "kbFamily": "syncthing_db", "init": {"sp": "sp_blk"}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "SAVEPOINT sp_blk;"}),
            ("db.exec", {"sql": "INSERT INTO block_idx (id, sz) VALUES ('b1', 128);"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_blk;"}),
            ("coro.resume", {"coroId": "st_wrk", "message": {"fault": "SQLITE_CONSTRAINT", "sp": "sp_blk"}}),
            ("db.exec", {"sql": "INSERT INTO block_idx (id, sz) VALUES ('b1', 128), ('b2', 256);"}),
            ("db.exec", {"sql": "COMMIT;"}),  # peer injects ('b3', 64) AND atomic-renames state/seq.txt -> "9"
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(sz) AS total FROM block_idx;"}),
            ("fs.readText", {"path": "state/seq.txt"}),
            ("coro.fork", {"coroId": "st_wrk", "newCoroId": "st_db"}),
            ("coro.fork", {"coroId": "st_wrk", "newCoroId": "st_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "st_db", "message": {"sink": "db_verify", "blocks": 3}}),
            ("coro.resume", {"coroId": "st_fs", "message": {"sink": "fs_verify", "seq": 9}}),
            ("coro.close", {"coroId": "st_db"}),
            ("coro.close", {"coroId": "st_fs"}),
            ("fs.writeText", {"path": "out/sync_state.json", "content": "{\"blocks\":3,\"bytes\":448,\"seq\":9}\n"}),
            ("coro.resume", {"coroId": "st_root", "message": {"cmd": "reconciled", "blocks": 3, "seq": 9}}),
            ("coro.close", {"coroId": "st_wrk"}),
            ("coro.close", {"coroId": "st_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 12, 14, 16, 18, 15, 17, 19, 20, 21, 22]
        exp_ret = {"blocks": 3, "bytes": 448, "seq": 9, "recovered": True}
        harness = f"// Syncthing MPL-2.0 multi-fault DB + SAVEPOINT + Peer DB + Peer FS rename + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_10(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DELETE FROM block_idx;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="dev", subtrack="copyleft_mpl_db_savepoint_peer_fs_rename_handover", language="go",
            prompt=f"Execute the multi-fault folder index & peer-race reconciliation workflow in `syncthing_db.go` grounded in `{slug}` (`{prov['license']}`). Roll back `sp_blk` on the injected `SQLITE_CONSTRAINT` fault, retry block inserts, commit, observe both the external peer's `block_idx` insert and atomic `state/seq.txt` update, compact via `context.handover`, fork depth-2 verifiers, write `out/sync_state.json`, and return the summary.",
            files={"syncthing_db.go": harness, **up}, entry="syncthing_db.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.readText", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE block_idx (id TEXT PRIMARY KEY, sz INTEGER NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "block_idx", "at_call_index": 0, "constraint": "UNIQUE"}],
                "peerMutations": [
                    {"afterCall": "db.exec", "occurrence": 6, "mutation": {"operation": "db.exec", "sql": "INSERT INTO block_idx (id, sz) VALUES ('b3', 64);"}},
                    {"afterCall": "db.exec", "occurrence": 6, "mutation": {"operation": "fs.writeText", "path": "state/seq.tmp", "data": "9\n"}},
                    {"afterCall": "db.exec", "occurrence": 6, "mutation": {"operation": "fs.rename", "src": "state/seq.tmp", "dst": "state/seq.txt"}},
                ],
                "fs": {"state/seq.txt": "4\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "db_fault+peer_db+peer_fs_rename"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_10,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={5}, handover_after_idx=11,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 10/11] dev   DB+Peer {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12C-11 (dev, TypeScript, AGPL-3.0): Chocobozzz/PeerTube — Browser DOM + storage_event + HTTP ETIMEDOUT->429->200 + handover
    # -------------------------------------------------------------------------
    slug = "Chocobozzz/PeerTube"
    with sparse_clone_copyleft_repo(
        slug, "AGPL-3.0", exts=(".ts",), preferred_prefixes=("client/src/app/", "server/core/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=2)
        tid = f"s12-w12-t12c-11-dom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "pt_root": [
                    {"matchMessage": {"cmd": "boot_player", "vid": "v42"}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"cmd": "playing", "attempts": 3, "quality": "1080p"}, "output": {"ok": True}, "done": True},
                ],
                "pt_wrk": [
                    {"matchMessage": {"fault": "ETIMEDOUT"}, "output": {"delayMs": 120}, "done": False},
                    {"matchMessage": {"fault": 429}, "output": {"delayMs": 240}, "done": False},
                    {"matchMessage": {"sink": "dom", "quality": "1080p"}, "output": {"rendered": True}, "done": True},
                    {"matchMessage": {"sink": "storage", "quality": "1080p"}, "output": {"saved": True}, "done": True},
                ],
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "watch.html"}},
            {"eventId": "ev1", "kind": "storage_event", "area": "local", "key": "pref_quality", "oldValue": "720p", "newValue": "1080p"},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "pt_root", "role": "player_coord", "program": "pt_root", "kbFamily": "pt_dom", "init": {"vid": "v42"}}),
            ("coro.resume", {"coroId": "pt_root", "message": {"cmd": "boot_player", "vid": "v42"}}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "PeerTube Watch", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "q"}, "text": "720p"}]}}}),
            ("event.reply", {"eventId": "ev0"}),
            ("coro.spawn", {"coroId": "pt_wrk", "parentId": "pt_root", "role": "hls_retry", "program": "pt_wrk", "kbFamily": "pt_dom", "init": {"retries": 3}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("http.request", {"method": "GET", "url": "https://video.pt.test/api/v1/videos/v42/hls?q=1080p"}),  # ETIMEDOUT
            ("coro.resume", {"coroId": "pt_wrk", "message": {"fault": "ETIMEDOUT"}}),
            ("time.sleep", {"ms": 120}),
            ("http.request", {"method": "GET", "url": "https://video.pt.test/api/v1/videos/v42/hls?q=1080p"}),  # 429
            ("coro.resume", {"coroId": "pt_wrk", "message": {"fault": 429}}),
            ("time.sleep", {"ms": 240}),
            ("http.request", {"method": "GET", "url": "https://video.pt.test/api/v1/videos/v42/hls?q=1080p"}),  # 200
            ("coro.fork", {"coroId": "pt_wrk", "newCoroId": "pt_dom"}),
            ("coro.fork", {"coroId": "pt_wrk", "newCoroId": "pt_stor"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "pt_dom", "message": {"sink": "dom", "quality": "1080p"}}),
            ("coro.resume", {"coroId": "pt_stor", "message": {"sink": "storage", "quality": "1080p"}}),
            ("coro.close", {"coroId": "pt_dom"}),
            ("coro.close", {"coroId": "pt_stor"}),
            ("storage.localSet", {"key": "hls_active", "value": "1080p_ok"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "PeerTube Watch", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "q"}, "text": "1080p:playing"}]}}}),
            ("event.reply", {"eventId": "ev1"}),
            ("coro.resume", {"coroId": "pt_root", "message": {"cmd": "playing", "attempts": 3, "quality": "1080p"}}),
            ("coro.close", {"coroId": "pt_wrk"}),
            ("coro.close", {"coroId": "pt_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 14, 16, 18, 20, 17, 19, 21, 22, 23, 24, 25, 26]
        exp_ret = {"quality": "1080p", "attempts": 3, "sleptMs": 360, "status": 200}
        harness = f"// PeerTube AGPL-3.0 dev Browser DOM + storage_event + HTTP ETIMEDOUT->429->200 + handover ({slug}, {prov['license']})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_11(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_complete_msg({"quality": "720p"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_12c(
            row_id=tid, split="dev", subtrack="copyleft_agpl_dom_storage_http_cascade_handover", language="typescript",
            prompt=f"Execute the PeerTube HLS player DOM + storage_event + cascading HTTP (`ETIMEDOUT -> 429 -> 200`) recovery workflow in `peertube_hls.ts` grounded in `{slug}` (`{prov['license']}`). Handle navigation (`ev0`), react to cross-tab `pref_quality=1080p` (`ev1`), back off 120ms and 240ms across the 2 injected faults, succeed on attempt 3, compact via `context.handover`, fork depth-2 DOM/Storage coroutines, commit final state, and return the summary.",
            files={"peertube_hls.ts": harness, **up}, entry="peertube_hls.ts",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "event.reply", "dom.commit", "storage.localSet", "http.request", "time.sleep"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1710006000000},
                "browser": {"local": {"pref_quality": "720p"}, "dom": {"title": "Init", "body": {"tag": "body", "children": []}}},
                "events": events,
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://video.pt.test/api/v1/videos/v42/hls?q=1080p", "at_call_index": 0, "timeout": True},
                    {"kind": "http_status_override", "url": "https://video.pt.test/api/v1/videos/v42/hls?q=1080p", "at_call_index": 0, "status": 429, "body": "{\"err\":\"limit\"}"},
                ],
                "responses": [{"request": {"method": "GET", "url": "https://video.pt.test/api/v1/videos/v42/hls?q=1080p"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"segments\":6,\"bitrate\":4500}"}}],
            },
            visible_world={"ossRepo": slug, "license": prov["license"], "faultMode": "dom+storage_event+http_timeout_429"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_11,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={7}, handover_after_idx=13,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [12C 11/11] dev   DOM-Cas {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    assert len(bridge_train) == 8 and len(bridge_dev) == 3, f"Track 12C split mismatch: {len(bridge_train)}/{len(bridge_dev)}"
    return bridge_train, bridge_dev, verif_log
