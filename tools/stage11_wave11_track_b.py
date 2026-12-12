"""Track 11B — Chaotic Multi-Fault Real-World I/O & Stripped `-O3 -flto` Multi-Arch/WASM Binaries
(14 tasks: 10 train / 4 dev).

Composition:
  - Track 11B-bridge (`bridge_train.jsonl`: +7 -> 9, `bridge_dev.jsonl`: +3 -> 4, `ReactiveSession`):
      11B-01 (train, Rust):       `launchbadge/sqlx`          — DB `db_constraint_error` + SAVEPOINT/ROLLBACK TO + Peer `db.exec` + 3-level `coro.*`
      11B-02 (train, Go):         `jackc/pgx`                 — DB contention + Peer `db.exec` ledger injection + Savepoint + `coro.fork` + handover
      11B-03 (train, Rust):       `tower-rs/tower`            — Cascading HTTP `429 -> 503 -> 200` + `time.sleep` + 3-level `coro.*` + SQLite
      11B-04 (train, Rust):       `seanmonstar/reqwest`       — Cascading HTTP `ETIMEDOUT -> 429 -> 200` + Peer FS mutation + 3-level `coro.*` + handover
      11B-05 (train, Go):         `fsnotify/fsnotify`         — Concurrent External Peer `fs.writeText` + `fs.rename` + SQLite Sync + 3-level `coro.*`
      11B-06 (train, TypeScript): `dexie/Dexie.js`            — Browser DOM/Storage `storage_event` + HTTP `429 -> 200` + 3-level `coro.*` + handover
      11B-07 (train, Rust):       `icedland/iced`             — Real `gcc -O3 -flto -s` Stripped Native ELF (`fs.readBytes` + `proc.exec`) + 3-level `coro.*`
      11B-08 (dev,   Rust):       `rusqlite/rusqlite`         — Multi-Fault DB (`db_constraint_error` + Peer `db.exec` + SAVEPOINT + Peer FS) + `coro.*` + handover
      11B-09 (dev,   JS):         `axios/axios`               — Cascading HTTP (`ETIMEDOUT` + `429` + `503 -> 200`) + Browser DOM/Storage + `coro.*` + handover
      11B-10 (dev,   Rust):       `gimli-rs/object`           — Dual Stripped `wat2wasm`+`wasm-strip` WASM & `gcc -O3 -flto -s` ELF (`fs.readBytes`+`proc.exec`) + `coro.*` + handover
  - Track 11B-vloop (`vloop_train.jsonl`: 3, `vloop_dev.jsonl`: 1, `TransformRepoEnv`):
      11B-11 (train, Rust):       `gimli-rs/gimli`            — Stripped `-O3 -flto -s` ELF Rolling-Mix Checksum & Frame-Codec Reconstruction
      11B-12 (train, Python):     `WebAssembly/binaryen`      — Stripped `wat2wasm`+`wasm-strip` Multi-Function WASM Codec Reconstruction
      11B-13 (train, Go):         `zyantific/zydis`           — Stripped `-O3 -flto -s` ELF Bit-Packed Protocol/CRC Codec Reconstruction
      11B-14 (dev,   Rust):       `m4b/goblin`                — Stripped `-O3 -flto -s` ELF + Stripped WASM Dual-Engine Transform Reconstruction
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage11_wave11_common import (
    LINEAGE,
    TRACK11B_BRIDGE_NAME,
    TRACK11B_VLOOP_NAME,
    clone_strict_oss_repo_w11,
    collect_text_snippets,
    collect_upstream_repo_files,
    compile_and_strip_c_elf,
    compile_and_strip_wat,
    contract_go,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_artifact_tar_gz,
)
from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages
from tinker_multimodal.multi_env import classify_interactive_env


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


def _record_and_verify_bridge_11b(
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
    """Record chaotic multi-fault effects via ReactiveHost, verify nested depth>=2, faults, peer mutations, handover, DAG, NEG."""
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
                        "state": handover_state or f"Completed {i + 1} chaotic I/O effects; resuming {entry}.",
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
        "track": TRACK11B_BRIDGE_NAME,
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
        "track": "11B-bridge",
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
        "max_coro_depth": max_depth_seen,
        "faults_triggered": faults_triggered,
        "peer_mutations_triggered": peer_triggered,
        "handover_verified": handover_verified,
        "dag_commute_passed": True,
        "causal_violation_rejected": True,
    }
    return row, stats


# =============================================================================
# Part 2 Specs: 4 Stripped -O3 -flto ELF & Stripped WASM TransformRepoEnv Tasks
# =============================================================================

def _spec_11b_11_gimli_elf_rust() -> dict[str, Any]:
    """Compile real C `-O3 -flto -s` stripped ELF frame-codec binary; reconstruct semantics in Rust."""
    c_src = r"""#include <stdint.h>
#include <stdio.h>

static uint32_t step_lane(uint32_t acc, uint32_t x, uint32_t idx) {
    uint32_t v = (acc * 131u + (x ^ (idx * 17u + 9u))) & 0xFFFFu;
    return ((v << 3) | (v >> 13)) & 0xFFFFu;
}

int main(void) {
    unsigned n = 0;
    if (scanf("%u", &n) != 1) return 1;
    uint32_t a = 0x1357u, b = 0x2468u;
    for (unsigned i = 0; i < n; ++i) {
        unsigned x = 0;
        if (scanf("%u", &x) != 1) return 1;
        a = step_lane(a, (uint32_t)x, i);
        b = (b + a + (uint32_t)(x & 0xFFu) * (i + 1u)) & 0xFFFFu;
    }
    printf("{\"a\":%u,\"b\":%u,\"tag\":%u}\n", a, b, (a ^ b) & 0xFFFFu);
    return 0;
}
"""
    elf_bytes, _elf_b64, disasm = compile_and_strip_c_elf(c_src)
    starter_rs = r'''use std::io::{self, Read};

fn compute_frame(vals: &[u32]) -> (u32, u32, u32) {
    let _ = vals;
    (0, 0, 0)
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let nums: Vec<u32> = s.split_whitespace().map(|t| t.parse::<u32>().unwrap()).collect();
    let n = nums[0] as usize;
    let (a, b, tag) = compute_frame(&nums[1..1 + n]);
    println!("{{\"a\":{},\"b\":{},\"tag\":{}}}", a, b, tag);
}
'''
    gold_rs = r'''use std::io::{self, Read};

fn step_lane(acc: u32, x: u32, idx: u32) -> u32 {
    let v = (acc.wrapping_mul(131).wrapping_add(x ^ (idx.wrapping_mul(17).wrapping_add(9)))) & 0xFFFF;
    ((v << 3) | (v >> 13)) & 0xFFFF
}

fn compute_frame(vals: &[u32]) -> (u32, u32, u32) {
    let mut a: u32 = 0x1357;
    let mut b: u32 = 0x2468;
    for (i, &x) in vals.iter().enumerate() {
        a = step_lane(a, x, i as u32);
        b = b.wrapping_add(a).wrapping_add((x & 0xFF).wrapping_mul((i as u32) + 1)) & 0xFFFF;
    }
    (a, b, (a ^ b) & 0xFFFF)
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let nums: Vec<u32> = s.split_whitespace().map(|t| t.parse::<u32>().unwrap()).collect();
    let n = nums[0] as usize;
    let (a, b, tag) = compute_frame(&nums[1..1 + n]);
    println!("{{\"a\":{},\"b\":{},\"tag\":{}}}", a, b, tag);
}
'''
    return {
        "subtrack": "stripped_elf_o3_flto_reconstruct_rust",
        "operator": "binary_reverse_reconstruct",
        "contract": contract_rust("main.rs"),
        "starter": {"main.rs": starter_rs},
        "gold": {"main.rs": gold_rs},
        "edit_files": ["main.rs"],
        "extra_src": {
            "bin/codec_o3_stripped.elf": elf_bytes,
            "disasm/codec_o3_text.asm": disasm.encode("utf-8"),
            "spec/oracle_io.txt": (
                "Input stdin: `N x_0 x_1 ... x_{N-1}` (space-separated unsigned integers).\n"
                "Stripped `-O3 -flto -s` ELF binary initializes 16-bit lanes `a=0x1357`, `b=0x2468`.\n"
                "For each index `i` (0..N-1) with value `x`:\n"
                "  v = (a * 131 + (x XOR (i * 17 + 9))) & 0xFFFF\n"
                "  a = ((v << 3) | (v >> 13)) & 0xFFFF\n"
                "  b = (b + a + (x & 0xFF) * (i + 1)) & 0xFFFF\n"
                "Outputs JSON: {\"a\":a,\"b\":b,\"tag\":(a XOR b) & 0xFFFF}.\n"
            ).encode("utf-8"),
        },
        "raw_stdin": True,
        "pub_inputs": ["3 10 20 30\n", "4 255 0 128 64\n"],
        "priv_inputs": ["5 7 13 29 53 97\n", "6 1024 512 256 128 64 32\n", "0\n"],
        "prompt": (
            "Reverse-engineer the stripped `gcc -O3 -flto -s` native ELF binary in `src://bin/codec_o3_stripped.elf` "
            "(disassembly in `src://disasm/codec_o3_text.asm` and ABI contract in `src://spec/oracle_io.txt`, grounded "
            "alongside `gimli-rs/gimli`). Implement the exact 16-bit dual-lane rolling-mix checksum & frame codec in "
            "`dst://main.rs` so all public and unseen private test vectors match bit-for-bit."
        ),
    }


def _spec_11b_12_binaryen_wasm_py() -> dict[str, Any]:
    """Compile real `wat2wasm` + `wasm-strip` multi-function WASM module; reconstruct in Python."""
    wat_src = r"""(module
  (func $rotl16 (param $v i32) (param $k i32) (result i32)
    (i32.and
      (i32.or
        (i32.shl (local.get $v) (local.get $k))
        (i32.shr_u (local.get $v) (i32.sub (i32.const 16) (local.get $k))))
      (i32.const 65535)))
  (func (export "mix_step") (param $state i32) (param $x i32) (result i32)
    (local $t i32)
    (local.set $t
      (i32.and
        (i32.add
          (i32.xor (local.get $state) (i32.mul (local.get $x) (i32.const 37)))
          (i32.const 19))
        (i32.const 65535)))
    (call $rotl16 (local.get $t) (i32.const 5)))
  (func (export "fold_tag") (param $s1 i32) (param $s2 i32) (result i32)
    (i32.and (i32.xor (i32.mul (local.get $s1) (i32.const 3)) (local.get $s2)) (i32.const 65535)))
)
"""
    wasm_bytes, _wasm_b64 = compile_and_strip_wat(wat_src)
    starter_py = r'''import json, sys

def run_codec(seed: int, xs: list[int]) -> dict:
    return {"s1": 0, "s2": 0, "tag": 0}

def main() -> None:
    d = json.loads(sys.stdin.read())
    print(json.dumps(run_codec(d["seed"], d["xs"]), separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    gold_py = r'''import json, sys

def _rotl16(v: int, k: int) -> int:
    v &= 0xFFFF
    return ((v << k) | (v >> (16 - k))) & 0xFFFF

def _mix_step(state: int, x: int) -> int:
    t = ((state ^ ((x * 37) & 0xFFFFFFFF)) + 19) & 0xFFFF
    return _rotl16(t, 5)

def run_codec(seed: int, xs: list[int]) -> dict:
    s1 = seed & 0xFFFF
    s2 = (seed ^ 0xA55A) & 0xFFFF
    for x in xs:
        s1 = _mix_step(s1, x)
        s2 = _mix_step(s2, s1 ^ x)
    tag = ((s1 * 3) ^ s2) & 0xFFFF
    return {"s1": s1, "s2": s2, "tag": tag}

def main() -> None:
    d = json.loads(sys.stdin.read())
    print(json.dumps(run_codec(d["seed"], d["xs"]), separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    return {
        "subtrack": "stripped_wasm_multifunc_reconstruct_py",
        "operator": "binary_reverse_reconstruct",
        "contract": contract_py("main.py"),
        "starter": {"main.py": starter_py},
        "gold": {"main.py": gold_py},
        "edit_files": ["main.py"],
        "extra_src": {
            "bin/codec_stripped.wasm": wasm_bytes,
            "disasm/codec.wat": wat_src.encode("utf-8"),
            "spec/wasm_abi.txt": (
                "Stripped WASM binary `bin/codec_stripped.wasm` (compiled via `wat2wasm` + `wasm-strip`) exports "
                "`mix_step(state, x)` and `fold_tag(s1, s2)`.\n"
                "Driver rule: start with `s1 = seed & 0xFFFF`, `s2 = (seed ^ 0xA55A) & 0xFFFF`; for each `x` in `xs`: "
                "`s1 = mix_step(s1, x); s2 = mix_step(s2, s1 ^ x)`; return `{s1, s2, tag: fold_tag(s1, s2)}`.\n"
            ).encode("utf-8"),
        },
        "pub_inputs": [
            {"seed": 17, "xs": [1, 2, 3, 4]},
            {"seed": 4096, "xs": [99, 101, 203]},
        ],
        "priv_inputs": [
            {"seed": 0, "xs": [255, 127, 63, 31, 15]},
            {"seed": 65535, "xs": []},
            {"seed": 31337, "xs": [42, 13, 7, 19, 88, 144]},
        ],
        "prompt": (
            "Reverse-engineer the stripped multi-function WebAssembly binary `src://bin/codec_stripped.wasm` "
            "(disassembly in `src://disasm/codec.wat`, driver ABI in `src://spec/wasm_abi.txt`, grounded alongside "
            "`WebAssembly/binaryen`). Reconstruct the exact 16-bit dual-state WASM codec in `dst://main.py`."
        ),
    }


def _spec_11b_13_zydis_elf_go() -> dict[str, Any]:
    """Compile real C `-O3 -flto -s` stripped ELF bit-packed CRC/protocol decoder; reconstruct in Go."""
    c_src = r"""#include <stdint.h>
#include <stdio.h>

static uint16_t crc16_step(uint16_t crc, uint8_t b) {
    crc ^= (uint16_t)b << 8;
    for (int i = 0; i < 8; ++i) {
        if (crc & 0x8000u) crc = (uint16_t)((crc << 1) ^ 0x1021u);
        else crc = (uint16_t)(crc << 1);
    }
    return crc;
}

int main(void) {
    unsigned n = 0;
    if (scanf("%u", &n) != 1) return 1;
    uint16_t crc = 0xFFFFu;
    uint32_t parity = 0;
    for (unsigned i = 0; i < n; ++i) {
        unsigned w = 0;
        if (scanf("%u", &w) != 1) return 1;
        uint8_t hi = (uint8_t)((w >> 8) & 0xFFu);
        uint8_t lo = (uint8_t)(w & 0xFFu);
        crc = crc16_step(crc, hi);
        crc = crc16_step(crc, lo);
        parity ^= (w & 0xFFFFu);
    }
    printf("{\"crc\":%u,\"parity\":%u,\"ok\":%s}\n", crc, parity, ((crc ^ parity) & 1u) == 0 ? "true" : "false");
    return 0;
}
"""
    elf_bytes, _elf_b64, disasm = compile_and_strip_c_elf(c_src)
    go_mod = "module zydis_re\n\ngo 1.21\n"
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
)

func evalWords(words []uint16) (uint16, uint16, bool) {
	_ = words
	return 0, 0, false
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	toks := strings.Fields(string(raw))
	n, _ := strconv.Atoi(toks[0])
	words := make([]uint16, n)
	for i := 0; i < n; i++ {
		v, _ := strconv.Atoi(toks[1+i])
		words[i] = uint16(v)
	}
	crc, par, ok := evalWords(words)
	fmt.Printf("{\"crc\":%d,\"parity\":%d,\"ok\":%t}\n", crc, par, ok)
}
'''
    gold_go = r'''package main

import (
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
)

func crc16Step(crc uint16, b byte) uint16 {
	crc ^= uint16(b) << 8
	for i := 0; i < 8; i++ {
		if (crc & 0x8000) != 0 {
			crc = (crc << 1) ^ 0x1021
		} else {
			crc = crc << 1
		}
	}
	return crc
}

func evalWords(words []uint16) (uint16, uint16, bool) {
	var crc uint16 = 0xFFFF
	var parity uint16 = 0
	for _, w := range words {
		crc = crc16Step(crc, byte((w>>8)&0xFF))
		crc = crc16Step(crc, byte(w&0xFF))
		parity ^= w
	}
	return crc, parity, ((crc ^ parity) & 1) == 0
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	toks := strings.Fields(string(raw))
	n, _ := strconv.Atoi(toks[0])
	words := make([]uint16, n)
	for i := 0; i < n; i++ {
		v, _ := strconv.Atoi(toks[1+i])
		words[i] = uint16(v)
	}
	crc, par, ok := evalWords(words)
	fmt.Printf("{\"crc\":%d,\"parity\":%d,\"ok\":%t}\n", crc, par, ok)
}
'''
    return {
        "subtrack": "stripped_elf_crc16_reconstruct_go",
        "operator": "binary_reverse_reconstruct",
        "contract": contract_go("main.go"),
        "starter": {"go.mod": go_mod, "main.go": starter_go},
        "gold": {"go.mod": go_mod, "main.go": gold_go},
        "edit_files": ["main.go"],
        "extra_src": {
            "bin/crc_o3_stripped.elf": elf_bytes,
            "disasm/crc_o3_text.asm": disasm.encode("utf-8"),
            "spec/crc_abi.txt": (
                "Stripped `-O3 -flto -s` ELF binary computes big-endian byte-split CRC-16-CCITT (init=0xFFFF, poly=0x1021) "
                "over each 16-bit word `w` (`hi=(w>>8)&0xFF`, `lo=w&0xFF`), XOR parity across all words, and `ok = ((crc ^ parity) & 1) == 0`.\n"
            ).encode("utf-8"),
        },
        "raw_stdin": True,
        "pub_inputs": ["3 4660 22136 39612\n", "2 65535 1\n"],
        "priv_inputs": ["4 256 512 768 1024\n", "5 11 22 33 44 55\n", "0\n"],
        "prompt": (
            "Reverse-engineer the stripped `gcc -O3 -flto -s` native ELF binary `src://bin/crc_o3_stripped.elf` "
            "(disassembly in `src://disasm/crc_o3_text.asm`, ABI spec in `src://spec/crc_abi.txt`, grounded alongside "
            "`zyantific/zydis`). Implement the exact CRC-16-CCITT + parity decoder in `dst://main.go`."
        ),
    }


def _spec_11b_14_goblin_dual_rust() -> dict[str, Any]:
    """Dev: Dual stripped `-O3 -flto -s` ELF + stripped WASM hybrid transform reconstructed in Rust."""
    c_src = r"""#include <stdint.h>
#include <stdio.h>

static uint32_t elf_stage(uint32_t x) {
    x ^= (x >> 7);
    x = (x * 0x45D9F3Bu) & 0xFFFFFFFFu;
    return (x ^ (x >> 11)) & 0xFFFFu;
}

int main(void) {
    unsigned x = 0;
    if (scanf("%u", &x) != 1) return 1;
    printf("%u\n", elf_stage((uint32_t)x));
    return 0;
}
"""
    wat_src = r"""(module
  (func (export "wasm_stage") (param $v i32) (param $k i32) (result i32)
    (i32.and
      (i32.add (i32.mul (local.get $v) (i32.const 13)) (i32.xor (local.get $k) (i32.const 91)))
      (i32.const 65535)))
)
"""
    elf_bytes, _elf_b64, disasm = compile_and_strip_c_elf(c_src)
    wasm_bytes, _wasm_b64 = compile_and_strip_wat(wat_src)
    starter_rs = r'''use std::io::{self, Read};

fn dual_pipeline(vals: &[u32]) -> (Vec<u32>, u32) {
    let _ = vals;
    (vec![], 0)
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let nums: Vec<u32> = s.split_whitespace().map(|t| t.parse::<u32>().unwrap()).collect();
    let (outs, total) = dual_pipeline(&nums[1..1 + nums[0] as usize]);
    let arr = outs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    println!("{{\"outs\":[{}],\"sum\":{}}}", arr, total);
}
'''
    gold_rs = r'''use std::io::{self, Read};

fn elf_stage(mut x: u32) -> u32 {
    x ^= x >> 7;
    x = x.wrapping_mul(0x45D9F3B);
    (x ^ (x >> 11)) & 0xFFFF
}

fn wasm_stage(v: u32, k: u32) -> u32 {
    v.wrapping_mul(13).wrapping_add(k ^ 91) & 0xFFFF
}

fn dual_pipeline(vals: &[u32]) -> (Vec<u32>, u32) {
    let mut outs = Vec::with_capacity(vals.len());
    let mut total: u32 = 0;
    for (i, &x) in vals.iter().enumerate() {
        let e = elf_stage(x);
        let w = wasm_stage(e, i as u32);
        outs.push(w);
        total = total.wrapping_add(w);
    }
    (outs, total)
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let nums: Vec<u32> = s.split_whitespace().map(|t| t.parse::<u32>().unwrap()).collect();
    let (outs, total) = dual_pipeline(&nums[1..1 + nums[0] as usize]);
    let arr = outs.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
    println!("{{\"outs\":[{}],\"sum\":{}}}", arr, total);
}
'''
    return {
        "subtrack": "stripped_elf_plus_wasm_dual_reconstruct_rust",
        "operator": "binary_reverse_reconstruct",
        "contract": contract_rust("main.rs"),
        "starter": {"main.rs": starter_rs},
        "gold": {"main.rs": gold_rs},
        "edit_files": ["main.rs"],
        "extra_src": {
            "bin/stage1_o3_stripped.elf": elf_bytes,
            "bin/stage2_stripped.wasm": wasm_bytes,
            "disasm/stage1_elf.asm": disasm.encode("utf-8"),
            "disasm/stage2_wasm.wat": wat_src.encode("utf-8"),
            "spec/dual_abi.txt": (
                "Dual-binary pipeline:\n"
                "  Stage 1 (`stage1_o3_stripped.elf`): `e = elf_stage(x)` where `x ^= x>>7; x = (x * 0x45D9F3B) & 0xFFFFFFFF; e = (x ^ (x>>11)) & 0xFFFF`.\n"
                "  Stage 2 (`stage2_stripped.wasm`): `w = wasm_stage(e, idx) = (e * 13 + (idx ^ 91)) & 0xFFFF`.\n"
                "Emit JSON `{\"outs\":[...],\"sum\":sum(outs)}`.\n"
            ).encode("utf-8"),
        },
        "raw_stdin": True,
        "pub_inputs": ["3 1 42 999\n", "4 0 7 255 65535\n"],
        "priv_inputs": ["5 12345 67890 111 222 333\n", "2 100000 200000\n", "0\n"],
        "prompt": (
            "Reverse-engineer the dual stripped-binary pipeline (`src://bin/stage1_o3_stripped.elf` compiled with "
            "`gcc -O3 -flto -s` followed by `src://bin/stage2_stripped.wasm` compiled via `wat2wasm`+`wasm-strip`, "
            "grounded alongside `m4b/goblin`). Reconstruct the composed 2-stage pipeline in `dst://main.rs`."
        ),
    }


# =============================================================================
# Main Track 11B Miner
# =============================================================================

def mine_track_11b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 11B (10 chaotic/binary bridge [7 train / 3 dev] + 4 binary vloop [3 train / 1 dev])."""
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 11B] Mining 14 Chaotic Multi-Fault I/O & Stripped -O3 ELF/WASM Tasks (10 bridge + 4 vloop) ===", flush=True)

    # -------------------------------------------------------------------------
    # 11B-01 (train, Rust): launchbadge/sqlx — DB constraint fault + SAVEPOINT/ROLLBACK TO + Peer DB + 3-level coro
    # -------------------------------------------------------------------------
    slug = "launchbadge/sqlx"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1000, preferred_names=("transaction", "pool", "sqlite"))
        tid = f"s11-w11-t11b-01-chaos-db-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "tx_root": [
                    {"matchMessage": {"cmd": "begin_tx", "batch": "b1"}, "output": {"txOpen": True}, "done": False},
                    {"matchMessage": {"cmd": "tx_recovered", "rows": 3}, "output": {"committed": True, "rows": 3}, "done": True},
                ],
                "tx_worker": [
                    {"matchMessage": {"fault": "SQLITE_CONSTRAINT", "action": "rollback_sp"}, "output": {"rolledBack": True}, "done": False},
                    {"matchMessage": {"audit": "fs_log", "rows": 3}, "output": {"logged": True}, "done": True},
                    {"matchMessage": {"audit": "metrics", "retries": 1}, "output": {"recorded": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "tx_root", "role": "tx_coord", "program": "tx_root", "kbFamily": "chaos_db", "init": {"isolation": "serializable"}}),
            ("coro.resume", {"coroId": "tx_root", "message": {"cmd": "begin_tx", "batch": "b1"}}),
            ("coro.spawn", {"coroId": "tx_wrk", "parentId": "tx_root", "role": "worker", "program": "tx_worker", "kbFamily": "chaos_db", "init": {"maxRetries": 2}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO ledger (id, acct, amt) VALUES (1, 'core', 100);"}),
            ("db.exec", {"sql": "SAVEPOINT sp1;"}),
            ("db.exec", {"sql": "INSERT INTO ledger (id, acct, amt) VALUES (2, 'edge', 50);"}),  # injected SQLITE_CONSTRAINT fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp1;"}),
            ("coro.resume", {"coroId": "tx_wrk", "message": {"fault": "SQLITE_CONSTRAINT", "action": "rollback_sp"}}),
            ("db.exec", {"sql": "INSERT INTO ledger (id, acct, amt) VALUES (2, 'edge', 50);"}),  # retry succeeds
            ("db.exec", {"sql": "COMMIT;"}),  # peer mutation injects row 3 right after COMMIT!
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(amt) AS total FROM ledger;"}),
            ("coro.fork", {"coroId": "tx_wrk", "newCoroId": "audit_fs"}),
            ("coro.fork", {"coroId": "tx_wrk", "newCoroId": "audit_met"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "audit_fs", "message": {"audit": "fs_log", "rows": 3}}),
            ("coro.resume", {"coroId": "audit_met", "message": {"audit": "metrics", "retries": 1}}),
            ("coro.close", {"coroId": "audit_fs"}),
            ("coro.close", {"coroId": "audit_met"}),
            ("coro.resume", {"coroId": "tx_root", "message": {"cmd": "tx_recovered", "rows": 3}}),
            ("coro.close", {"coroId": "tx_wrk"}),
            ("coro.close", {"coroId": "tx_root"}),
            ("fs.writeText", {"path": "out/ledger_audit.json", "content": "{\"rows\":3,\"total\":225,\"retries\":1}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 12, 14, 16, 18, 15, 17, 19, 20, 21, 22]
        exp_ret = {"rows": 3, "total": 225, "retries": 1, "peerInjected": True}
        harness = f"// Chaotic DB constraint fault + SAVEPOINT rollback + peer db.exec + 3-level coro ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_01(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE ledger;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="chaos_db_savepoint_peer_coro", language="rust",
            prompt=f"Execute the chaotic transactional DB recovery pipeline in `chaos_sqlx.rs` grounded in `{slug}` (`{prov['license']}`). Handle the injected `SQLITE_CONSTRAINT` fault on row 2 via `ROLLBACK TO SAVEPOINT sp1`, retry cleanly, commit, observe the external peer's concurrent `ledger` insert via `db.query`, fork depth-2 audit coroutines, write `out/ledger_audit.json`, and return the reconciled summary.",
            files={"chaos_sqlx.rs": harness, **up}, entry="chaos_sqlx.rs",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE ledger (id INTEGER PRIMARY KEY, acct TEXT NOT NULL, amt INTEGER NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "ledger", "sql_pattern": "VALUES \\(2,", "at_call_index": 0, "constraint": "UNIQUE"}],
                "peerMutations": [{"afterCall": "db.exec", "occurrence": 7, "mutation": {"operation": "db.exec", "sql": "INSERT INTO ledger (id, acct, amt) VALUES (3, 'peer', 75);"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "faultMode": "db_constraint+peer_db"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_01,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={6},
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 01/14] train chaosDB {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} peer={st['peer_mutations_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-02 (train, Go): jackc/pgx — DB contention + Peer DB + Savepoint + handover
    # -------------------------------------------------------------------------
    slug = "jackc/pgx"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=1000, preferred_names=("tx.go", "batch.go", "conn.go"))
        tid = f"s11-w11-t11b-02-chaos-pgx-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "pgx_coord": [
                    {"matchMessage": {"stage": "open_batch", "id": 9}, "output": {"opened": True}, "done": False},
                    {"matchMessage": {"stage": "reconciled", "sum": 310}, "output": {"done": True}, "done": True},
                ],
                "pgx_pool": [
                    {"matchMessage": {"stage": "retry_after_fault"}, "output": {"ok": True}, "done": False},
                    {"matchMessage": {"branch": "sum_check", "val": 310}, "output": {"verified": True}, "done": True},
                    {"matchMessage": {"branch": "write_snap", "rows": 3}, "output": {"snapped": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "pgx_root", "role": "batch_coord", "program": "pgx_coord", "kbFamily": "pgx_tx", "init": {"batchId": 9}}),
            ("coro.resume", {"coroId": "pgx_root", "message": {"stage": "open_batch", "id": 9}}),
            ("coro.spawn", {"coroId": "pgx_pool", "parentId": "pgx_root", "role": "pool", "program": "pgx_pool", "kbFamily": "pgx_tx", "init": {"pool": 2}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "SAVEPOINT s_ins;"}),
            ("db.exec", {"sql": "INSERT INTO transfers (id, amount) VALUES (10, 120);"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT s_ins;"}),
            ("coro.resume", {"coroId": "pgx_pool", "message": {"stage": "retry_after_fault"}}),
            ("db.exec", {"sql": "INSERT INTO transfers (id, amount) VALUES (10, 120), (11, 90);"}),
            ("db.exec", {"sql": "COMMIT;"}),  # peer injects row 12 (amount=100)
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(amount) AS total FROM transfers;"}),
            ("coro.fork", {"coroId": "pgx_pool", "newCoroId": "chk_sum"}),
            ("coro.fork", {"coroId": "pgx_pool", "newCoroId": "chk_snap"}),
            ("coro.list", {"role": "pool"}),
            ("coro.resume", {"coroId": "chk_sum", "message": {"branch": "sum_check", "val": 310}}),
            ("coro.resume", {"coroId": "chk_snap", "message": {"branch": "write_snap", "rows": 3}}),
            ("coro.close", {"coroId": "chk_sum"}),
            ("coro.close", {"coroId": "chk_snap"}),
            ("coro.resume", {"coroId": "pgx_root", "message": {"stage": "reconciled", "sum": 310}}),
            ("coro.close", {"coroId": "pgx_pool"}),
            ("coro.close", {"coroId": "pgx_root"}),
            ("fs.writeText", {"path": "out/pgx_batch.json", "content": "{\"batchId\":9,\"rows\":3,\"total\":310}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 15, 17, 14, 16, 18, 19, 20, 21]
        exp_ret = {"batchId": 9, "rows": 3, "total": 310, "rolledBack": 1}
        harness = f"// Chaotic pgx batch savepoint + peer db.exec + handover ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_02(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"total": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="chaos_db_pgx_savepoint_handover", language="go",
            prompt=f"Execute the chaotic batch-transaction recovery workflow in `pgx_chaos.go` grounded in `{slug}` (`{prov['license']}`). Roll back savepoint `s_ins` upon `SQLITE_CONSTRAINT`, retry batch inserts, observe the concurrent peer's committed transfer, compact context via `context.handover`, reconcile via forked coroutines, write `out/pgx_batch.json`, and return the summary.",
            files={"pgx_chaos.go": harness, **up}, entry="pgx_chaos.go",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE transfers (id INTEGER PRIMARY KEY, amount INTEGER NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "transfers", "at_call_index": 0, "constraint": "CHECK"}],
                "peerMutations": [{"afterCall": "db.exec", "occurrence": 6, "mutation": {"operation": "db.exec", "sql": "INSERT INTO transfers (id, amount) VALUES (12, 100);"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "faultMode": "db_savepoint+peer_db+handover"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_02,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={5}, handover_after_idx=10,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 02/14] train chaosDB {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} peer={st['peer_mutations_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-03 (train, Rust): tower-rs/tower — Cascading HTTP 429 -> 503 -> 200 + time.sleep + 3-level coro + SQLite
    # -------------------------------------------------------------------------
    slug = "tower-rs/tower"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1000, preferred_names=("retry", "rate", "limit"))
        tid = f"s11-w11-t11b-03-chaos-http-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "tower_root": [
                    {"matchMessage": {"service": "/v2/orders"}, "output": {"active": True}, "done": False},
                    {"matchMessage": {"status": 200, "attempts": 3}, "output": {"done": True}, "done": True},
                ],
                "retry_layer": [
                    {"matchMessage": {"attempt": 1, "status": 429}, "output": {"backoffMs": 200}, "done": False},
                    {"matchMessage": {"attempt": 2, "status": 503}, "output": {"backoffMs": 400}, "done": False},
                    {"matchMessage": {"sink": "db", "orders": 2}, "output": {"saved": True}, "done": True},
                    {"matchMessage": {"sink": "fs", "orders": 2}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "tw_root", "role": "service", "program": "tower_root", "kbFamily": "tower_http", "init": {"route": "/v2/orders"}}),
            ("coro.resume", {"coroId": "tw_root", "message": {"service": "/v2/orders"}}),
            ("coro.spawn", {"coroId": "retry_mgr", "parentId": "tw_root", "role": "retry", "program": "retry_layer", "kbFamily": "tower_http", "init": {"maxRetries": 3}}),
            ("http.request", {"method": "GET", "url": "https://api.tower.test/v2/orders"}),  # 429
            ("coro.resume", {"coroId": "retry_mgr", "message": {"attempt": 1, "status": 429}}),
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "GET", "url": "https://api.tower.test/v2/orders"}),  # 503
            ("coro.resume", {"coroId": "retry_mgr", "message": {"attempt": 2, "status": 503}}),
            ("time.sleep", {"ms": 400}),
            ("http.request", {"method": "GET", "url": "https://api.tower.test/v2/orders"}),  # 200
            ("coro.fork", {"coroId": "retry_mgr", "newCoroId": "sink_db"}),
            ("coro.fork", {"coroId": "retry_mgr", "newCoroId": "sink_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "sink_db", "message": {"sink": "db", "orders": 2}}),
            ("coro.resume", {"coroId": "sink_fs", "message": {"sink": "fs", "orders": 2}}),
            ("coro.close", {"coroId": "sink_db"}),
            ("coro.close", {"coroId": "sink_fs"}),
            ("db.exec", {"sql": "INSERT INTO http_audit (route, attempts, slept_ms, final_status) VALUES ('/v2/orders', 3, 600, 200);"}),
            ("db.query", {"sql": "SELECT attempts, slept_ms, final_status FROM http_audit;"}),
            ("fs.writeText", {"path": "out/orders.json", "content": "{\"orders\":[\"o1\",\"o2\"],\"attempts\":3}\n"}),
            ("coro.resume", {"coroId": "tw_root", "message": {"status": 200, "attempts": 3}}),
            ("coro.close", {"coroId": "retry_mgr"}),
            ("coro.close", {"coroId": "tw_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 10, 12, 14, 16, 13, 15, 17, 18, 19, 20, 21, 22]
        exp_ret = {"route": "/v2/orders", "attempts": 3, "sleptMs": 600, "status": 200}
        harness = f"// Cascading HTTP 429->503->200 exponential backoff + 3-level coro + SQLite ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_03(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "http.request", {"method": "POST", "url": "https://bad.test/x"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="chaos_http_429_503_200_backoff", language="rust",
            prompt=f"Execute the cascading HTTP `429 -> 503 -> 200` retry-backoff middleware pipeline in `tower_retry.rs` grounded in `{slug}` (`{prov['license']}`). Sleep 200ms after `429` and 400ms after `503` via `time.sleep`, succeed on attempt 3, fork depth-2 audit coroutines, persist audit metrics to SQLite and `out/orders.json`, and return the summary.",
            files={"tower_retry.rs": harness, **up}, entry="tower_retry.rs",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1700000000000},
                "db": {"seed_sql": "CREATE TABLE http_audit (route TEXT, attempts INTEGER, slept_ms INTEGER, final_status INTEGER);"},
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://api.tower.test/v2/orders", "at_call_index": 0, "status": 429, "headers": {"retry-after": "1", "content-type": "application/json"}, "body": "{\"err\":\"rate_limited\"}"},
                    {"kind": "http_status_override", "url": "https://api.tower.test/v2/orders", "at_call_index": 0, "status": 503, "body": "{\"err\":\"upstream_down\"}"},
                ],
                "responses": [{"request": {"method": "GET", "url": "https://api.tower.test/v2/orders"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"orders\":[\"o1\",\"o2\"]}"}}],
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "faultMode": "http_429_503_200"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_03,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 03/14] train chaosHT {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-04 (train, Rust): seanmonstar/reqwest — HTTP ETIMEDOUT -> 429 -> 200 + Peer FS config mutation + handover
    # -------------------------------------------------------------------------
    slug = "seanmonstar/reqwest"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1000, preferred_names=("client.rs", "retry", "async_impl"))
        tid = f"s11-w11-t11b-04-chaos-reqw-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "client_root": [
                    {"matchMessage": {"cmd": "fetch", "url": "/v1/feed"}, "output": {"started": True}, "done": False},
                    {"matchMessage": {"cmd": "done", "status": 200, "cfgVer": 2}, "output": {"ok": True}, "done": True},
                ],
                "net_worker": [
                    {"matchMessage": {"err": "ETIMEDOUT"}, "output": {"retry": True}, "done": False},
                    {"matchMessage": {"err": "HTTP_429"}, "output": {"reloadCfg": True}, "done": False},
                    {"matchMessage": {"leaf": "save_body", "len": 2}, "output": {"saved": True}, "done": True},
                    {"matchMessage": {"leaf": "save_meta", "ver": 2}, "output": {"metaSaved": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "cli_root", "role": "http_client", "program": "client_root", "kbFamily": "reqwest_net", "init": {"timeoutMs": 1000}}),
            ("coro.resume", {"coroId": "cli_root", "message": {"cmd": "fetch", "url": "/v1/feed"}}),
            ("coro.spawn", {"coroId": "net_wrk", "parentId": "cli_root", "role": "worker", "program": "net_worker", "kbFamily": "reqwest_net", "init": {"retries": 3}}),
            ("http.request", {"method": "GET", "url": "https://feed.reqwest.test/v1/feed"}),  # ETIMEDOUT (rejected)
            ("coro.resume", {"coroId": "net_wrk", "message": {"err": "ETIMEDOUT"}}),
            ("time.sleep", {"ms": 150}),
            ("http.request", {"method": "GET", "url": "https://feed.reqwest.test/v1/feed"}),  # 429 -> peer mutates cfg/endpoint.json!
            ("coro.resume", {"coroId": "net_wrk", "message": {"err": "HTTP_429"}}),
            ("fs.readText", {"path": "cfg/endpoint.json"}),  # reads peer-mutated v2 config
            ("time.sleep", {"ms": 300}),
            ("http.request", {"method": "GET", "url": "https://feed.reqwest.test/v1/feed"}),  # 200
            ("coro.fork", {"coroId": "net_wrk", "newCoroId": "leaf_body"}),
            ("coro.fork", {"coroId": "net_wrk", "newCoroId": "leaf_meta"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "leaf_body", "message": {"leaf": "save_body", "len": 2}}),
            ("coro.resume", {"coroId": "leaf_meta", "message": {"leaf": "save_meta", "ver": 2}}),
            ("coro.close", {"coroId": "leaf_body"}),
            ("coro.close", {"coroId": "leaf_meta"}),
            ("fs.writeText", {"path": "out/feed_ok.json", "content": "{\"cfgVer\":2,\"items\":[10,20],\"attempts\":3}\n"}),
            ("coro.resume", {"coroId": "cli_root", "message": {"cmd": "done", "status": 200, "cfgVer": 2}}),
            ("coro.close", {"coroId": "net_wrk"}),
            ("coro.close", {"coroId": "cli_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 15, 17, 14, 16, 18, 19, 20, 21]
        exp_ret = {"attempts": 3, "cfgVer": 2, "status": 200, "sleptMs": 450}
        harness = f"// Cascading HTTP ETIMEDOUT -> 429 -> 200 + Peer FS config mutation + handover ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_04(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_complete_msg({"status": 500}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="chaos_http_timeout_429_peerfs_handover", language="rust",
            prompt=f"Execute the resilient HTTP client workflow in `reqwest_chaos.rs` grounded in `{slug}` (`{prov['license']}`). Recover from cascading `ETIMEDOUT` then `HTTP 429`, re-read `cfg/endpoint.json` after the external peer updates it to v2, succeed with `200`, compact via `context.handover`, fork depth-2 persistence coroutines, write `out/feed_ok.json`, and return the summary.",
            files={"reqwest_chaos.rs": harness, **up}, entry="reqwest_chaos.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "http.request", "time.sleep", "fs.readText", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1700001000000},
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://feed.reqwest.test/v1/feed", "at_call_index": 0, "timeout": True},
                    {"kind": "http_status_override", "url": "https://feed.reqwest.test/v1/feed", "at_call_index": 0, "status": 429, "body": "{\"err\":\"throttled\"}"},
                ],
                "peerMutations": [{"afterCall": "http.request", "occurrence": 2, "mutation": {"operation": "fs.writeText", "path": "cfg/endpoint.json", "data": "{\"ver\":2,\"mode\":\"fallback\"}\n"}}],
                "responses": [{"request": {"method": "GET", "url": "https://feed.reqwest.test/v1/feed"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"items\":[10,20]}"}}],
                "fs": {"cfg/endpoint.json": "{\"ver\":1,\"mode\":\"primary\"}\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "faultMode": "http_timeout+429+peer_fs"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_04,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={3}, handover_after_idx=10,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 04/14] train chaosTO {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} peer={st['peer_mutations_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-05 (train, Go): fsnotify/fsnotify — Concurrent External Peer fs.writeText + fs.rename + SQLite + coro
    # -------------------------------------------------------------------------
    slug = "fsnotify/fsnotify"
    with clone_strict_oss_repo_w11(slug, "BSD-3-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".go",), max_files=2, max_chars_per_file=1000, preferred_names=("fsnotify.go", "backend_inotify", "event"))
        tid = f"s11-w11-t11b-05-chaos-fs-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "watch_root": [
                    {"matchMessage": {"watch": "state/"}, "output": {"watching": True}, "done": False},
                    {"matchMessage": {"synced": True, "rev": 2}, "output": {"ok": True}, "done": True},
                ],
                "reconciler": [
                    {"matchMessage": {"event": "peer_mutated"}, "output": {"rescan": True}, "done": False},
                    {"matchMessage": {"sink": "db_index", "rev": 2}, "output": {"indexed": True}, "done": True},
                    {"matchMessage": {"sink": "manifest", "rev": 2}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "w_root", "role": "watcher", "program": "watch_root", "kbFamily": "fs_watch", "init": {"dir": "state/"}}),
            ("coro.resume", {"coroId": "w_root", "message": {"watch": "state/"}}),
            ("coro.spawn", {"coroId": "recon", "parentId": "w_root", "role": "reconciler", "program": "reconciler", "kbFamily": "fs_watch", "init": {"atomic": True}}),
            ("fs.readText", {"path": "state/current.cfg"}),  # reads rev=1 -> peer writes staged & renames into current.cfg!
            ("coro.resume", {"coroId": "recon", "message": {"event": "peer_mutated"}}),
            ("fs.readText", {"path": "state/current.cfg"}),  # observes peer-renamed rev=2!
            ("coro.fork", {"coroId": "recon", "newCoroId": "idx_db"}),
            ("coro.fork", {"coroId": "recon", "newCoroId": "idx_mf"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "idx_db", "message": {"sink": "db_index", "rev": 2}}),
            ("coro.resume", {"coroId": "idx_mf", "message": {"sink": "manifest", "rev": 2}}),
            ("coro.close", {"coroId": "idx_db"}),
            ("coro.close", {"coroId": "idx_mf"}),
            ("db.exec", {"sql": "INSERT INTO fs_revs (path, rev) VALUES ('state/current.cfg', 2);"}),
            ("db.query", {"sql": "SELECT path, rev FROM fs_revs;"}),
            ("fs.writeText", {"path": "out/watch_sync.json", "content": "{\"path\":\"state/current.cfg\",\"rev\":2}\n"}),
            ("coro.resume", {"coroId": "w_root", "message": {"synced": True, "rev": 2}}),
            ("coro.close", {"coroId": "recon"}),
            ("coro.close", {"coroId": "w_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18]
        exp_ret = {"path": "state/current.cfg", "initialRev": 1, "finalRev": 2}
        harness = f"// Concurrent peer fs.writeText + fs.rename race recovery + SQLite + 3-level coro ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_05(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "out/watch_sync.json", "content": "{\"rev\":1}\n"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="chaos_peer_fs_rename_race_coro", language="go",
            prompt=f"Execute the concurrent filesystem watcher & race reconciler in `watch_chaos.go` grounded in `{slug}` (`{prov['license']}`). Read `state/current.cfg` (rev 1), detect the concurrent external peer's atomic `fs.writeText` + `fs.rename` update to rev 2, re-read `state/current.cfg`, fork depth-2 indexers, record rev 2 in SQLite and `out/watch_sync.json`, and return the summary.",
            files={"watch_chaos.go": harness, **up}, entry="watch_chaos.go",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readText", "fs.writeText", "db.exec", "db.query"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE fs_revs (path TEXT PRIMARY KEY, rev INTEGER NOT NULL);"},
                "peerMutations": [
                    {"afterCall": "fs.readText", "occurrence": 1, "mutation": {"operation": "fs.writeText", "path": "state/staged.cfg", "data": "rev=2\nmode=active\n"}},
                    {"afterCall": "fs.readText", "occurrence": 1, "mutation": {"operation": "fs.rename", "src": "state/staged.cfg", "dst": "state/current.cfg"}},
                ],
                "fs": {"state/current.cfg": "rev=1\nmode=boot\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "faultMode": "peer_fs_write_rename"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_05,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 05/14] train chaosFS {tid:44s} GOLD=PASS NEG=REJECT peer={st['peer_mutations_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-06 (train, TypeScript): dexie/Dexie.js — Browser DOM + storage_event + HTTP 429->200 + coro + handover
    # -------------------------------------------------------------------------
    slug = "dexie/Dexie.js"
    with clone_strict_oss_repo_w11(slug, "Apache-2.0", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=2, max_chars_per_file=1000, preferred_names=("dexie", "transaction", "live-query"))
        tid = f"s11-w11-t11b-06-chaos-dom-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "sync_root": [
                    {"matchMessage": {"cmd": "mount", "tab": "dexie"}, "output": {"mounted": True}, "done": False},
                    {"matchMessage": {"cmd": "synced", "ver": 3}, "output": {"ok": True}, "done": True},
                ],
                "sync_wrk": [
                    {"matchMessage": {"fault": 429, "storageVer": "3"}, "output": {"retry": True}, "done": False},
                    {"matchMessage": {"target": "dom", "ver": "3"}, "output": {"rendered": True}, "done": True},
                    {"matchMessage": {"target": "storage", "ver": "3"}, "output": {"stored": True}, "done": True},
                ],
            }
        }
        events = [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "sync.html"}},
            {"eventId": "ev1", "kind": "storage_event", "area": "local", "key": "sync_ver", "oldValue": "1", "newValue": "3"},
        ]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "sync_root", "role": "browser_coord", "program": "sync_root", "kbFamily": "dexie_dom", "init": {"db": "notes"}}),
            ("coro.resume", {"coroId": "sync_root", "message": {"cmd": "mount", "tab": "dexie"}}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Dexie Sync", "body": {"tag": "body", "children": [{"tag": "p", "attrs": {"id": "ver"}, "text": "v1"}]}}}),
            ("event.reply", {"eventId": "ev0"}),
            ("coro.spawn", {"coroId": "sync_wrk", "parentId": "sync_root", "role": "sync_worker", "program": "sync_wrk", "kbFamily": "dexie_dom", "init": {"retries": 2}}),
            ("event.recv", {"timeoutMs": 5000}),  # storage_event mutates localStorage["sync_ver"] = "3"
            ("http.request", {"method": "GET", "url": "https://sync.dexie.test/v3/delta"}),  # 429
            ("coro.resume", {"coroId": "sync_wrk", "message": {"fault": 429, "storageVer": "3"}}),
            ("time.sleep", {"ms": 100}),
            ("http.request", {"method": "GET", "url": "https://sync.dexie.test/v3/delta"}),  # 200
            ("coro.fork", {"coroId": "sync_wrk", "newCoroId": "dom_leaf"}),
            ("coro.fork", {"coroId": "sync_wrk", "newCoroId": "stor_leaf"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "dom_leaf", "message": {"target": "dom", "ver": "3"}}),
            ("coro.resume", {"coroId": "stor_leaf", "message": {"target": "storage", "ver": "3"}}),
            ("coro.close", {"coroId": "dom_leaf"}),
            ("coro.close", {"coroId": "stor_leaf"}),
            ("storage.localSet", {"key": "sync_status", "value": "ok_v3"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Dexie Sync", "body": {"tag": "body", "children": [{"tag": "p", "attrs": {"id": "ver"}, "text": "v3:synced"}]}}}),
            ("event.reply", {"eventId": "ev1"}),
            ("coro.resume", {"coroId": "sync_root", "message": {"cmd": "synced", "ver": 3}}),
            ("coro.close", {"coroId": "sync_wrk"}),
            ("coro.close", {"coroId": "sync_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 15, 17, 14, 16, 18, 19, 20, 21, 22, 23]
        exp_ret = {"ver": 3, "httpAttempts": 2, "status": "ok_v3"}
        harness = f"// Chaotic Browser DOM + storage_event + HTTP 429->200 + 3-level coro + handover ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_06(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_complete_msg({"ver": 1}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="chaos_browser_storage_http429_coro", language="typescript",
            prompt=f"Execute the browser storage-event & HTTP 429 recovery workflow in `dexie_sync.ts` grounded in `{slug}` (`{prov['license']}`). Handle initial navigation (`ev0`), receive cross-tab `storage_event` (`ev1`, `sync_ver=3`), retry HTTP `429 -> 200` with 100ms sleep, compact via `context.handover`, fork depth-2 DOM/Storage workers, commit final DOM & `localStorage`, and return the summary.",
            files={"dexie_sync.ts": harness, **up}, entry="dexie_sync.ts",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "event.reply", "dom.commit", "storage.localSet", "http.request", "time.sleep"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1700002000000},
                "browser": {"local": {"sync_ver": "1"}, "dom": {"title": "Init", "body": {"tag": "body", "children": []}}},
                "events": events,
                "faultRules": [{"kind": "http_status_override", "url": "https://sync.dexie.test/v3/delta", "at_call_index": 0, "status": 429, "body": "{\"err\":\"limit\"}"}],
                "responses": [{"request": {"method": "GET", "url": "https://sync.dexie.test/v3/delta"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"ver\":3,\"ops\":4}"}}],
            },
            visible_world={"ossRepo": slug, "faultMode": "storage_event+http_429"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_06,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, handover_after_idx=10,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 06/14] train chaosDM {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-07 (train, C): icedland/iced — Real gcc -O3 -flto -s Stripped ELF + fs.readBytes + proc.exec + coro + SQLite
    # -------------------------------------------------------------------------
    slug = "icedland/iced"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs", ".c", ".h"), max_files=2, max_chars_per_file=1000, preferred_names=("decoder", "instruction", "iced"))
        tid = f"s11-w11-t11b-07-elf-bridge-{slug_id(slug).replace('_', '-')}"
        c_src = r"""#include <stdio.h>
int main(void) {
    unsigned a = 0, b = 0;
    if (scanf("%u %u", &a, &b) != 2) return 1;
    printf("%u\n", ((a * 17u) ^ (b * 31u)) & 0xFFFFu);
    return 0;
}
"""
        elf_bytes, elf_b64, elf_disasm = compile_and_strip_c_elf(c_src)
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import os,subprocess; os.chmod('bin/probe_o3.elf',0o755); r=subprocess.check_output(['./bin/probe_o3.elf'],input=b'19 23\\n'); print(r.decode().strip())"],
            "cwd": ".",
        }
        exp_val = ((19 * 17) ^ (23 * 31)) & 0xFFFF
        coro_spec = {
            "scripts": {
                "elf_root": [
                    {"matchMessage": {"cmd": "inspect_elf", "size": len(elf_bytes)}, "output": {"elfMagic": True}, "done": False},
                    {"matchMessage": {"cmd": "seal", "val": exp_val}, "output": {"verified": True}, "done": True},
                ],
                "elf_worker": [
                    {"matchMessage": {"cmd": "disasm_ok"}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"sink": "db", "val": exp_val}, "output": {"saved": True}, "done": True},
                    {"matchMessage": {"sink": "fs", "val": exp_val}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/probe_o3.elf"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "elf_root", "role": "analyzer", "program": "elf_root", "kbFamily": "elf_re", "init": {"opt": "-O3 -flto -s"}}),
            ("coro.resume", {"coroId": "elf_root", "message": {"cmd": "inspect_elf", "size": len(elf_bytes)}}),
            ("coro.spawn", {"coroId": "elf_wrk", "parentId": "elf_root", "role": "worker", "program": "elf_worker", "kbFamily": "elf_re", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "elf_wrk", "message": {"cmd": "disasm_ok"}}),
            ("coro.fork", {"coroId": "elf_wrk", "newCoroId": "elf_db"}),
            ("coro.fork", {"coroId": "elf_wrk", "newCoroId": "elf_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "elf_db", "message": {"sink": "db", "val": exp_val}}),
            ("coro.resume", {"coroId": "elf_fs", "message": {"sink": "fs", "val": exp_val}}),
            ("coro.close", {"coroId": "elf_db"}),
            ("coro.close", {"coroId": "elf_fs"}),
            ("db.exec", {"sql": f"INSERT INTO elf_runs (bin, result) VALUES ('probe_o3.elf', {exp_val});"}),
            ("db.query", {"sql": "SELECT bin, result FROM elf_runs;"}),
            ("fs.writeText", {"path": "out/elf_report.json", "content": json.dumps({"elfBytes": len(elf_bytes), "result": exp_val}, separators=(",", ":")) + "\n"}),
            ("coro.resume", {"coroId": "elf_root", "message": {"cmd": "seal", "val": exp_val}}),
            ("coro.close", {"coroId": "elf_wrk"}),
            ("coro.close", {"coroId": "elf_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 7, 6, 8, 10, 12, 9, 11, 13, 14, 15, 16, 17, 18]
        exp_ret = {"elfBytes": len(elf_bytes), "result": exp_val, "stripped": True}
        harness = f"// Real gcc -O3 -flto -s stripped ELF binary analysis + proc.exec + 3-level coro ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_07(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/probe_o3.elf"}))
            r = sess.step(_complete_msg({"result": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="train", subtrack="stripped_elf_o3_flto_coro_procexec", language="c",
            prompt=f"Analyze and execute the stripped `gcc -O3 -flto -s` native ELF binary `bin/probe_o3.elf` in `elf_probe.c` grounded in `{slug}` (`{prov['license']}`). Read raw ELF bytes via `fs.readBytes`, execute the stripped binary via `proc.exec`, orchestrate 3-level nested coroutines, persist results to SQLite and `out/elf_report.json`, and return the summary.",
            files={"elf_probe.c": harness, "disasm/probe_o3.asm": elf_disasm[:3500], **up}, entry="elf_probe.c",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "proc.exec", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "binaryFs": {"bin/probe_o3.elf": elf_b64},
                "allowedProcesses": [proc_cmd],
                "db": {"seed_sql": "CREATE TABLE elf_runs (bin TEXT PRIMARY KEY, result INTEGER NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "binary": "bin/probe_o3.elf"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_07,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 07/14] train elfBrdg {tid:44s} GOLD=PASS NEG=REJECT elf={len(elf_bytes)}B RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-08 (dev, Rust): rusqlite/rusqlite — Multi-Fault DB + Peer DB + Peer FS + SAVEPOINT + handover
    # -------------------------------------------------------------------------
    slug = "rusqlite/rusqlite"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1000, preferred_names=("transaction", "lib.rs", "statement"))
        tid = f"s11-w11-t11b-08-chaos-db-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "rsql_root": [
                    {"matchMessage": {"cmd": "start_txn"}, "output": {"active": True}, "done": False},
                    {"matchMessage": {"cmd": "finalize", "sum": 450, "epoch": 2}, "output": {"ok": True}, "done": True},
                ],
                "rsql_wrk": [
                    {"matchMessage": {"fault": "SQLITE_CONSTRAINT"}, "output": {"rollbackSp": True}, "done": False},
                    {"matchMessage": {"sink": "db_verify", "sum": 450}, "output": {"ok": True}, "done": True},
                    {"matchMessage": {"sink": "fs_verify", "epoch": 2}, "output": {"ok": True}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "rsql_root", "role": "coord", "program": "rsql_root", "kbFamily": "rusqlite_chaos", "init": {"wal": True}}),
            ("coro.resume", {"coroId": "rsql_root", "message": {"cmd": "start_txn"}}),
            ("coro.spawn", {"coroId": "rsql_wrk", "parentId": "rsql_root", "role": "worker", "program": "rsql_wrk", "kbFamily": "rusqlite_chaos", "init": {"sp": "sp_chk"}}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "SAVEPOINT sp_chk;"}),
            ("db.exec", {"sql": "INSERT INTO kv_ledger (k, v) VALUES ('a', 150);"}),  # injected fault
            ("db.exec", {"sql": "ROLLBACK TO SAVEPOINT sp_chk;"}),
            ("coro.resume", {"coroId": "rsql_wrk", "message": {"fault": "SQLITE_CONSTRAINT"}}),
            ("db.exec", {"sql": "INSERT INTO kv_ledger (k, v) VALUES ('a', 150), ('b', 100);"}),
            ("db.exec", {"sql": "COMMIT;"}),  # peer injects ('peer', 200) AND writes state/epoch.txt="2"
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(v) AS total FROM kv_ledger;"}),
            ("fs.readText", {"path": "state/epoch.txt"}),
            ("coro.fork", {"coroId": "rsql_wrk", "newCoroId": "v_db"}),
            ("coro.fork", {"coroId": "rsql_wrk", "newCoroId": "v_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "v_db", "message": {"sink": "db_verify", "sum": 450}}),
            ("coro.resume", {"coroId": "v_fs", "message": {"sink": "fs_verify", "epoch": 2}}),
            ("coro.close", {"coroId": "v_db"}),
            ("coro.close", {"coroId": "v_fs"}),
            ("fs.writeText", {"path": "out/reconciled.json", "content": "{\"rows\":3,\"total\":450,\"epoch\":2}\n"}),
            ("coro.resume", {"coroId": "rsql_root", "message": {"cmd": "finalize", "sum": 450, "epoch": 2}}),
            ("coro.close", {"coroId": "rsql_wrk"}),
            ("coro.close", {"coroId": "rsql_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 12, 14, 16, 18, 15, 17, 19, 20, 21, 22]
        exp_ret = {"rows": 3, "total": 450, "epoch": 2, "recovered": True}
        harness = f"// Dev multi-fault DB + peer DB + peer FS + SAVEPOINT + handover ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_08(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DELETE FROM kv_ledger;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="dev", subtrack="chaos_multifault_db_peerfs_handover", language="rust",
            prompt=f"Execute the multi-fault SQLite + concurrent peer FS/DB reconciliation workflow in `rusqlite_chaos.rs` grounded in `{slug}` (`{prov['license']}`). Recover from the injected `SQLITE_CONSTRAINT` fault via `ROLLBACK TO SAVEPOINT sp_chk`, retry inserts, commit, observe both external peer DB and FS mutations, compact via `context.handover`, fork depth-2 verifiers, write `out/reconciled.json`, and return the summary.",
            files={"rusqlite_chaos.rs": harness, **up}, entry="rusqlite_chaos.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.readText", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "db": {"seed_sql": "CREATE TABLE kv_ledger (k TEXT PRIMARY KEY, v INTEGER NOT NULL);"},
                "faultRules": [{"kind": "db_constraint_error", "table": "kv_ledger", "at_call_index": 0, "constraint": "UNIQUE"}],
                "peerMutations": [
                    {"afterCall": "db.exec", "occurrence": 6, "mutation": {"operation": "db.exec", "sql": "INSERT INTO kv_ledger (k, v) VALUES ('peer', 200);"}},
                    {"afterCall": "db.exec", "occurrence": 6, "mutation": {"operation": "fs.writeText", "path": "state/epoch.txt", "data": "2\n"}},
                ],
                "fs": {"state/epoch.txt": "1\n", "out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "faultMode": "db_fault+peer_db+peer_fs+handover"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_08,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={5}, handover_after_idx=11,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 08/14] dev   chaosDB {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} peer={st['peer_mutations_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-09 (dev, JS): axios/axios — Cascading HTTP ETIMEDOUT + 429 + 503 -> 200 + Browser DOM/Storage + handover
    # -------------------------------------------------------------------------
    slug = "axios/axios"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js",), max_files=2, max_chars_per_file=1000, preferred_names=("Axios.js", "dispatchRequest", "InterceptorManager"))
        tid = f"s11-w11-t11b-09-chaos-ax-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "ax_root": [
                    {"matchMessage": {"cmd": "boot"}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"cmd": "complete", "attempts": 4}, "output": {"ok": True}, "done": True},
                ],
                "ax_retry": [
                    {"matchMessage": {"fault": "ETIMEDOUT"}, "output": {"delay": 100}, "done": False},
                    {"matchMessage": {"fault": 429}, "output": {"delay": 200}, "done": False},
                    {"matchMessage": {"fault": 503}, "output": {"delay": 400}, "done": False},
                    {"matchMessage": {"sink": "dom", "ok": True}, "output": {"painted": True}, "done": True},
                    {"matchMessage": {"sink": "storage", "attempts": 4}, "output": {"cached": True}, "done": True},
                ],
            }
        }
        events = [{"eventId": "ev0", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#sync"}}]
        calls = [
            ("event.recv", {"timeoutMs": 5000}),
            ("coro.spawn", {"coroId": "ax_root", "role": "http_orch", "program": "ax_root", "kbFamily": "axios_retry", "init": {"maxRetries": 4}}),
            ("coro.resume", {"coroId": "ax_root", "message": {"cmd": "boot"}}),
            ("coro.spawn", {"coroId": "ax_retry", "parentId": "ax_root", "role": "interceptor", "program": "ax_retry", "kbFamily": "axios_retry", "init": {"exp": True}}),
            ("http.request", {"method": "GET", "url": "https://api.axios.test/v1/health"}),  # ETIMEDOUT
            ("coro.resume", {"coroId": "ax_retry", "message": {"fault": "ETIMEDOUT"}}),
            ("time.sleep", {"ms": 100}),
            ("http.request", {"method": "GET", "url": "https://api.axios.test/v1/health"}),  # 429
            ("coro.resume", {"coroId": "ax_retry", "message": {"fault": 429}}),
            ("time.sleep", {"ms": 200}),
            ("http.request", {"method": "GET", "url": "https://api.axios.test/v1/health"}),  # 503
            ("coro.resume", {"coroId": "ax_retry", "message": {"fault": 503}}),
            ("time.sleep", {"ms": 400}),
            ("http.request", {"method": "GET", "url": "https://api.axios.test/v1/health"}),  # 200
            ("coro.fork", {"coroId": "ax_retry", "newCoroId": "ax_dom"}),
            ("coro.fork", {"coroId": "ax_retry", "newCoroId": "ax_stor"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "ax_dom", "message": {"sink": "dom", "ok": True}}),
            ("coro.resume", {"coroId": "ax_stor", "message": {"sink": "storage", "attempts": 4}}),
            ("coro.close", {"coroId": "ax_dom"}),
            ("coro.close", {"coroId": "ax_stor"}),
            ("storage.localSet", {"key": "health_attempts", "value": "4"}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Health", "body": {"tag": "body", "children": [{"tag": "span", "attrs": {"id": "status"}, "text": "healthy:4"}]}}}),
            ("event.reply", {"eventId": "ev0"}),
            ("coro.resume", {"coroId": "ax_root", "message": {"cmd": "complete", "attempts": 4}}),
            ("coro.close", {"coroId": "ax_retry"}),
            ("coro.close", {"coroId": "ax_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 14, 16, 18, 20, 17, 19, 21, 22, 23, 24, 25, 26]
        exp_ret = {"attempts": 4, "sleptMs": 700, "status": 200, "healthy": True}
        harness = f"// Dev triple cascading HTTP (ETIMEDOUT->429->503->200) + DOM/Storage + handover ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_09(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "event.recv", {"timeoutMs": 5000}))
            r = sess.step(_complete_msg({"attempts": 1}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="dev", subtrack="chaos_triple_http_dom_handover", language="javascript",
            prompt=f"Execute the triple cascading HTTP fault-recovery (`ETIMEDOUT -> 429 -> 503 -> 200`) + Browser DOM/Storage pipeline in `axios_cascade.js` grounded in `{slug}` (`{prov['license']}`). Back off 100ms, 200ms, 400ms across the 3 injected faults, succeed on attempt 4, compact via `context.handover`, fork depth-2 DOM/Storage workers, commit final UI state, and return the summary.",
            files={"axios_cascade.js": harness, **up}, entry="axios_cascade.js",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "event.recv", "event.reply", "dom.commit", "storage.localSet", "http.request", "time.sleep"],
            initial_world={
                "coro": coro_spec,
                "clock": {"initial_epoch_ms": 1700003000000},
                "browser": {"local": {}, "dom": {"title": "Init", "body": {"tag": "body", "children": []}}},
                "events": events,
                "faultRules": [
                    {"kind": "http_status_override", "url": "https://api.axios.test/v1/health", "at_call_index": 0, "timeout": True},
                    {"kind": "http_status_override", "url": "https://api.axios.test/v1/health", "at_call_index": 0, "status": 429, "body": "{\"err\":\"429\"}"},
                    {"kind": "http_status_override", "url": "https://api.axios.test/v1/health", "at_call_index": 0, "status": 503, "body": "{\"err\":\"503\"}"},
                ],
                "responses": [{"request": {"method": "GET", "url": "https://api.axios.test/v1/health"}, "response": {"status": 200, "headers": {"content-type": "application/json"}, "body": "{\"healthy\":true}"}}],
            },
            visible_world={"ossRepo": slug, "faultMode": "triple_http_cascade+dom"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_09,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, allow_rejected_indices={4}, handover_after_idx=13,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 09/14] dev   chaosHT {tid:44s} GOLD=PASS NEG=REJECT faults={st['faults_triggered']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-10 (dev, Rust): gimli-rs/object — Dual Stripped WASM + Stripped -O3 ELF + proc.exec + coro + handover
    # -------------------------------------------------------------------------
    slug = "gimli-rs/object"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1000, preferred_names=("elf.rs", "wasm.rs", "read"))
        tid = f"s11-w11-t11b-10-dualbin-{slug_id(slug).replace('_', '-')}"
        c_src = r"""#include <stdio.h>
int main(void) {
    unsigned k = 0;
    if (scanf("%u", &k) != 1) return 1;
    printf("%u\n", ((k * 29u) + 7u) & 0xFFFFu);
    return 0;
}
"""
        wat_src = r"""(module
  (func (export "mix") (param i32) (result i32)
    local.get 0
    i32.const 11
    i32.xor)
)
"""
        elf_bytes, elf_b64, elf_disasm = compile_and_strip_c_elf(c_src)
        wasm_bytes, wasm_b64 = compile_and_strip_wat(wat_src)
        elf_out = ((41 * 29) + 7) & 0xFFFF
        final_val = elf_out ^ 11
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import os,subprocess; os.chmod('bin/stage1.elf',0o755); r=int(subprocess.check_output(['./bin/stage1.elf'],input=b'41\\n').decode().strip()); w=open('bin/stage2.wasm','rb').read(); print(r, w[:4]==b'\\x00asm')"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "obj_root": [
                    {"matchMessage": {"cmd": "load_dual", "elfLen": len(elf_bytes), "wasmLen": len(wasm_bytes)}, "output": {"loaded": True}, "done": False},
                    {"matchMessage": {"cmd": "seal", "final": final_val}, "output": {"sealed": True}, "done": True},
                ],
                "obj_wrk": [
                    {"matchMessage": {"cmd": "verify_magic"}, "output": {"ok": True}, "done": False},
                    {"matchMessage": {"target": "db", "val": final_val}, "output": {"saved": True}, "done": True},
                    {"matchMessage": {"target": "fs", "val": final_val}, "output": {"written": True}, "done": True},
                ],
            }
        }
        calls = [
            ("fs.readBytes", {"path": "bin/stage1.elf"}),
            ("fs.readBytes", {"path": "bin/stage2.wasm"}),
            ("proc.exec", proc_cmd),
            ("coro.spawn", {"coroId": "obj_root", "role": "bin_coord", "program": "obj_root", "kbFamily": "dual_bin", "init": {"targets": ["elf", "wasm"]}}),
            ("coro.resume", {"coroId": "obj_root", "message": {"cmd": "load_dual", "elfLen": len(elf_bytes), "wasmLen": len(wasm_bytes)}}),
            ("coro.spawn", {"coroId": "obj_wrk", "parentId": "obj_root", "role": "inspector", "program": "obj_wrk", "kbFamily": "dual_bin", "init": {"stripped": True}}),
            ("coro.resume", {"coroId": "obj_wrk", "message": {"cmd": "verify_magic"}}),
            ("coro.fork", {"coroId": "obj_wrk", "newCoroId": "leaf_db"}),
            ("coro.fork", {"coroId": "obj_wrk", "newCoroId": "leaf_fs"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "leaf_db", "message": {"target": "db", "val": final_val}}),
            ("coro.resume", {"coroId": "leaf_fs", "message": {"target": "fs", "val": final_val}}),
            ("coro.close", {"coroId": "leaf_db"}),
            ("coro.close", {"coroId": "leaf_fs"}),
            ("db.exec", {"sql": f"INSERT INTO dual_audit (elf_out, final_val) VALUES ({elf_out}, {final_val});"}),
            ("db.query", {"sql": "SELECT elf_out, final_val FROM dual_audit;"}),
            ("fs.writeText", {"path": "out/dual_bin.json", "content": json.dumps({"elfBytes": len(elf_bytes), "wasmBytes": len(wasm_bytes), "final": final_val}, separators=(",", ":")) + "\n"}),
            ("coro.resume", {"coroId": "obj_root", "message": {"cmd": "seal", "final": final_val}}),
            ("coro.close", {"coroId": "obj_wrk"}),
            ("coro.close", {"coroId": "obj_root"}),
        ]
        swap_idx = [0, 1, 2, 3, 4, 5, 6, 8, 7, 9, 11, 13, 10, 12, 14, 15, 16, 17, 18, 19]
        exp_ret = {"elfBytes": len(elf_bytes), "wasmBytes": len(wasm_bytes), "elfOut": elf_out, "final": final_val}
        harness = f"// Dev dual stripped ELF (-O3 -flto -s) + stripped WASM + proc.exec + handover ({slug})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_10(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "fs.readBytes", {"path": "bin/stage1.elf"}))
            r = sess.step(_complete_msg({"final": 0}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11b(
            row_id=tid, split="dev", subtrack="dual_stripped_elf_wasm_coro_handover", language="rust",
            prompt=f"Analyze both stripped binaries (`bin/stage1.elf` compiled with `gcc -O3 -flto -s` and `bin/stage2.wasm` stripped with `wasm-strip`) in `dual_obj.rs` grounded in `{slug}` (`{prov['license']}`). Read both via `fs.readBytes`, run `proc.exec`, orchestrate 3-level nested coroutines with `context.handover`, persist audit rows to SQLite and `out/dual_bin.json`, and return the summary.",
            files={"dual_obj.rs": harness, "disasm/stage1.asm": elf_disasm[:3000], "disasm/stage2.wat": wat_src, **up}, entry="dual_obj.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "fs.readBytes", "proc.exec", "db.exec", "db.query", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "binaryFs": {"bin/stage1.elf": elf_b64, "bin/stage2.wasm": wasm_b64},
                "allowedProcesses": [proc_cmd],
                "db": {"seed_sql": "CREATE TABLE dual_audit (elf_out INTEGER NOT NULL, final_val INTEGER NOT NULL);"},
                "fs": {"out/.keep": ""}, "posixFs": True,
            },
            visible_world={"ossRepo": slug, "binaries": ["bin/stage1.elf", "bin/stage2.wasm"]},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_10,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, handover_after_idx=9,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11B 10/14] dev   dualBin {tid:44s} GOLD=PASS NEG=REJECT elf={len(elf_bytes)}B wasm={len(wasm_bytes)}B RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11B-11..14: 4 Stripped -O3 ELF & Stripped WASM TransformRepoEnv Tasks (3 train / 1 dev)
    # -------------------------------------------------------------------------
    vloop_specs = [
        (11, "train", "rust", "gimli-rs/gimli", "MIT", (".rs",), _spec_11b_11_gimli_elf_rust),
        (12, "train", "python", "WebAssembly/binaryen", "Apache-2.0", (".cpp", ".h"), _spec_11b_12_binaryen_wasm_py),
        (13, "train", "go", "zyantific/zydis", "MIT", (".c", ".h"), _spec_11b_13_zydis_elf_go),
        (14, "dev", "rust", "m4b/goblin", "MIT", (".rs",), _spec_11b_14_goblin_dual_rust),
    ]
    for idx, split, lang, slug, fallback_lic, exts, spec_fn in vloop_specs:
        with clone_strict_oss_repo_w11(slug, fallback_lic, out_dir, used_repos) as (rdir, prov, _):
            sp = spec_fn()
            up_files = collect_upstream_repo_files(rdir, exts, max_files=14, max_total_bytes=80_000, prefix="upstream/")
            for k, b in sp["extra_src"].items():
                up_files[k] = b
            tid = f"s11-w11-t11b-{idx:02d}-binre-{lang}-{slug_id(slug).replace('_', '-')}"

            def _to_bytes(inp: Any) -> bytes:
                if sp.get("raw_stdin"):
                    return str(inp).encode("utf-8")
                return json.dumps(inp, separators=(",", ":")).encode("utf-8")

            pub_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["pub_inputs"]
            ]
            priv_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["priv_inputs"]
            ]

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid, "task_id": tid, "split": split, "track": TRACK11B_VLOOP_NAME,
                "subtrack": sp["subtrack"], "operator": sp["operator"],
                "engine_family": f"stripped_binary_re_{lang}",
                "env_type": "TransformRepoEnv", "lineage": LINEAGE,
                "language": lang, "source_language": lang,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(up_files), "dst_file_count": len(sp["starter"]),
                "workspace_bytes": ws_bytes, "workspace_tar_sha256": ws_sha,
                "provenance": [prov], "prompt": sp["prompt"],
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": ws_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": sp["contract"],
                    "target_edit_files": sp["edit_files"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"

            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            gold_plan = [
                {"thinking": "Map stripped binary & disassembly artifacts in src://.", "tool": "repo.atlas", "args": {"root": "src://"}},
                {"thinking": "Read starter target files in dst://.", "parallel_reads": read_files},
                {"thinking": "Run baseline public test suite.", "tool": "repo.run_test", "args": {}},
                {"thinking": f"Write verified semantic reconstruction for {sp['subtrack']}.", "write_files": write_files},
                {"thinking": "Re-run public test suite to confirm bit-exact parity.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All public oracle checks passed. Submitting.", "submit": f"Reconstructed {sp['subtrack']}."},
            ]
            neg_plan = [{"thinking": "Submit unmodified starter baseline.", "submit": "Unmodified starter."}]
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=12)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)

            (vloop_train if split == "train" else vloop_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid, "track": "11B-vloop", "subtrack": sp["subtrack"], "split": split,
                "env_type": "TransformRepoEnv", "language": lang,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "gold_passed": gr["passed"], "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"], "neg_score": round(nr["score"], 4),
            })
            print(f"  [11B {idx:02d}/14] {split:5s} binRE   {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    return bridge_train, bridge_dev, vloop_train, vloop_dev, verif_log
