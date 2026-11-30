"""Track 2 — `wasm-dual-format` (20 tasks: 10 flat-wat + 10 compact-ir, 6 causal pairs).

Brand-new WebAssembly modules never seen in Wave 8 / Stage 12 / RealExecBench v1:
  - 2 cross-format equivalence pairs (flat-wat vs lossless compact-ir)
  - Numeric/bitwise/i64-trap/f64-IEEE754 semantics
  - Linear-memory algorithms (ZigZag delta-encode, ring-buffer max, ASCII hex + Fletcher-16)
  - call_indirect funcref tables & mutable globals (including OOB trap)
  - WASI / Host imports (env.env_get, env.kv_get, env.kv_set, env.http_get, env.write_u32, wasi.fd_write)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
from typing import Any

TRACK_NAME = "wasm-dual-format"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _i32_hex(nums: list[int]) -> str:
    return b"".join(struct.pack("<i", n) for n in nums).hex()


def _build_wasm_catalog() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # 1. Cross-format pair 1: 3-round Feistel mixing cipher (flat-wat vs compact-ir)
    wat_feistel = """(module
      (func $round (param $r i32) (param $k i32) (result i32)
        (i32.xor
          (i32.rotl (i32.mul (local.get $r) (i32.const 2654435761)) (i32.const 7))
          (local.get $k)))
      (func (export "feistel_mix") (param $l i32) (param $r i32) (param $k0 i32) (result i32)
        (local $i i32)
        (local $next_r i32)
        (block $done
          (loop $lp
            (br_if $done (i32.ge_u (local.get $i) (i32.const 3)))
            (local.set $next_r
              (i32.xor (local.get $l)
                (call $round (local.get $r) (i32.add (local.get $k0) (i32.mul (local.get $i) (i32.const 19))))))
            (local.set $l (local.get $r))
            (local.set $r (local.get $next_r))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $lp)))
        (i32.xor (i32.shl (local.get $l) (i32.const 3)) (local.get $r))))"""
    specs.extend([
        {
            "id": "peb-wasm-xform-feistel-wat",
            "family": "peb-wasm-feistel-mixer",
            "category": "cross_format_numeric",
            "pair_id": "peb-wasm-pair-xform-feistel",
            "wat": wat_feistel,
            "entry": "feistel_mix",
            "args": [1337, 4209, 77],
            "format": "flat-wat",
        },
        {
            "id": "peb-wasm-xform-feistel-ir",
            "family": "peb-wasm-feistel-mixer",
            "category": "cross_format_numeric",
            "pair_id": "peb-wasm-pair-xform-feistel",
            "wat": wat_feistel,
            "entry": "feistel_mix",
            "args": [1337, 4209, 77],
            "format": "compact-ir",
        },
    ])

    # 2. Cross-format pair 2: Linear-memory RPN stack evaluator (flat-wat vs compact-ir)
    # Opcodes in memory[base..base+len): 1=push next i32, 2=add, 3=sub, 4=mul
    wat_rpn = """(module
      (memory (export "memory") 1)
      (func (export "eval_rpn") (param $code_ptr i32) (param $count i32) (param $stk_ptr i32) (result i32)
        (local $pc i32)
        (local $sp i32)
        (local $op i32)
        (local $a i32)
        (local $b i32)
        (block $exit
          (loop $step
            (br_if $exit (i32.ge_u (local.get $pc) (local.get $count)))
            (local.set $op (i32.load (i32.add (local.get $code_ptr) (i32.shl (local.get $pc) (i32.const 2)))))
            (local.set $pc (i32.add (local.get $pc) (i32.const 1)))
            (if (i32.eq (local.get $op) (i32.const 1))
              (then
                (i32.store (i32.add (local.get $stk_ptr) (i32.shl (local.get $sp) (i32.const 2)))
                  (i32.load (i32.add (local.get $code_ptr) (i32.shl (local.get $pc) (i32.const 2)))))
                (local.set $pc (i32.add (local.get $pc) (i32.const 1)))
                (local.set $sp (i32.add (local.get $sp) (i32.const 1))))
              (else
                (local.set $sp (i32.sub (local.get $sp) (i32.const 1)))
                (local.set $b (i32.load (i32.add (local.get $stk_ptr) (i32.shl (local.get $sp) (i32.const 2)))))
                (local.set $sp (i32.sub (local.get $sp) (i32.const 1)))
                (local.set $a (i32.load (i32.add (local.get $stk_ptr) (i32.shl (local.get $sp) (i32.const 2)))))
                (i32.store (i32.add (local.get $stk_ptr) (i32.shl (local.get $sp) (i32.const 2)))
                  (if (result i32) (i32.eq (local.get $op) (i32.const 2))
                    (then (i32.add (local.get $a) (local.get $b)))
                    (else
                      (if (result i32) (i32.eq (local.get $op) (i32.const 3))
                        (then (i32.sub (local.get $a) (local.get $b)))
                        (else (i32.mul (local.get $a) (local.get $b)))))))
                (local.set $sp (i32.add (local.get $sp) (i32.const 1)))))
            (br $step)))
        (i32.load (local.get $stk_ptr))))"""
    # Program: push 11, push 4, sub (->7), push 6, mul (->42), push 9, add (->51)
    rpn_prog = _i32_hex([1, 11, 1, 4, 3, 1, 6, 4, 1, 9, 2])
    specs.extend([
        {
            "id": "peb-wasm-xform-rpn-wat",
            "family": "peb-wasm-rpn-machine",
            "category": "cross_format_memory",
            "pair_id": "peb-wasm-pair-xform-rpn",
            "wat": wat_rpn,
            "entry": "eval_rpn",
            "args": [256, 11, 512],
            "initialMemory": [{"offset": 256, "hex": rpn_prog}],
            "format": "flat-wat",
        },
        {
            "id": "peb-wasm-xform-rpn-ir",
            "family": "peb-wasm-rpn-machine",
            "category": "cross_format_memory",
            "pair_id": "peb-wasm-pair-xform-rpn",
            "wat": wat_rpn,
            "entry": "eval_rpn",
            "args": [256, 11, 512],
            "initialMemory": [{"offset": 256, "hex": rpn_prog}],
            "format": "compact-ir",
        },
    ])

    # 3. Numeric / Bitwise / Trap Semantics (4 tasks: 1 pair + 2 singletons; 2 flat-wat + 2 compact-ir)
    wat_i64_trap = """(module
      (func (export "checked_quot_rem") (param $a i64) (param $b i64) (result i64)
        (i64.add
          (i64.mul (i64.div_s (local.get $a) (local.get $b)) (i64.const 10))
          (i64.rem_s (local.get $a) (local.get $b)))))"""
    specs.extend([
        {
            "id": "peb-wasm-i64-div-safe",
            "family": "peb-wasm-i64-div-trap",
            "category": "numeric_bitwise_trap",
            "pair_id": "peb-wasm-pair-i64-trap",
            "wat": wat_i64_trap,
            "entry": "checked_quot_rem",
            "args": [{"$js": "bigint", "value": "-9223372036854775808"}, {"$js": "bigint", "value": "7"}],
            "format": "compact-ir",
        },
        {
            "id": "peb-wasm-i64-div-overflow-trap",
            "family": "peb-wasm-i64-div-trap",
            "category": "numeric_bitwise_trap",
            "pair_id": "peb-wasm-pair-i64-trap",
            "wat": wat_i64_trap,
            "entry": "checked_quot_rem",
            "args": [{"$js": "bigint", "value": "-9223372036854775808"}, {"$js": "bigint", "value": "-1"}],
            "format": "compact-ir",
        },
    ])

    wat_pkt_tag = """(module
      (func (export "packet_tag") (param $hdr i32) (param $rot i32) (result i32)
        (local $s8 i32)
        (local $pc i32)
        (local.set $s8 (i32.extend8_s (local.get $hdr)))
        (local.set $pc (i32.popcnt (local.get $hdr)))
        (i32.add
          (i32.rotr (i32.xor (local.get $hdr) (local.get $s8)) (local.get $rot))
          (i32.shl (local.get $pc) (i32.const 4)))))"""
    specs.append({
        "id": "peb-wasm-pkt-tag-wat",
        "family": "peb-wasm-packet-tagger",
        "category": "numeric_bitwise_trap",
        "pair_id": None,
        "wat": wat_pkt_tag,
        "entry": "packet_tag",
        "args": [0x00F1A985, 5],
        "format": "flat-wat",
    })

    wat_f64_ops = """(module
      (func (export "f64_blend") (param $x f64) (param $y f64) (result f64)
        (f64.add
          (f64.copysign (f64.nearest (f64.abs (local.get $x))) (local.get $y))
          (f64.min (local.get $x) (local.get $y)))))"""
    specs.append({
        "id": "peb-wasm-f64-blend-wat",
        "family": "peb-wasm-f64-ieee",
        "category": "numeric_bitwise_trap",
        "pair_id": None,
        "wat": wat_f64_ops,
        "entry": "f64_blend",
        "args": [2.5, {"$js": "-0"}],
        "format": "flat-wat",
    })

    # 4. Linear-Memory Algorithms (4 tasks: 1 pair + 2 singletons; 2 flat-wat + 2 compact-ir)
    wat_delta_zz = """(module
      (memory (export "memory") 1)
      (func (export "delta_zigzag_sum") (param $src i32) (param $n i32) (param $dst i32) (result i32)
        (local $i i32)
        (local $prev i32)
        (local $cur i32)
        (local $d i32)
        (local $zz i32)
        (local $acc i32)
        (block $done
          (loop $lp
            (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
            (local.set $cur (i32.load (i32.add (local.get $src) (i32.shl (local.get $i) (i32.const 2)))))
            (local.set $d (i32.sub (local.get $cur) (local.get $prev)))
            (local.set $prev (local.get $cur))
            (local.set $zz (i32.xor (i32.shl (local.get $d) (i32.const 1)) (i32.shr_s (local.get $d) (i32.const 31))))
            (i32.store (i32.add (local.get $dst) (i32.shl (local.get $i) (i32.const 2))) (local.get $zz))
            (local.set $acc (i32.add (local.get $acc) (local.get $zz)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $lp)))
        (local.get $acc)))"""
    specs.extend([
        {
            "id": "peb-wasm-mem-delta-asc",
            "family": "peb-wasm-delta-zigzag",
            "category": "linear_memory",
            "pair_id": "peb-wasm-pair-mem-delta",
            "wat": wat_delta_zz,
            "entry": "delta_zigzag_sum",
            "args": [256, 5, 512],
            "initialMemory": [{"offset": 256, "hex": _i32_hex([10, 14, 19, 25, 31])}],
            "format": "flat-wat",
        },
        {
            "id": "peb-wasm-mem-delta-osc",
            "family": "peb-wasm-delta-zigzag",
            "category": "linear_memory",
            "pair_id": "peb-wasm-pair-mem-delta",
            "wat": wat_delta_zz,
            "entry": "delta_zigzag_sum",
            "args": [256, 5, 512],
            "initialMemory": [{"offset": 256, "hex": _i32_hex([10, 4, 19, 12, 31])}],
            "format": "flat-wat",
        },
    ])

    wat_ring_max = """(module
      (memory (export "memory") 1)
      (func (export "ring_window_sum") (param $ptr i32) (param $len i32) (param $start i32) (param $steps i32) (result i32)
        (local $i i32)
        (local $idx i32)
        (local $val i32)
        (local $mx i32)
        (local $sum i32)
        (local.set $mx (i32.const -2147483648))
        (block $end
          (loop $lp
            (br_if $end (i32.ge_u (local.get $i) (local.get $steps)))
            (local.set $idx (i32.rem_u (i32.add (local.get $start) (local.get $i)) (local.get $len)))
            (local.set $val (i32.load (i32.add (local.get $ptr) (i32.shl (local.get $idx) (i32.const 2)))))
            (local.set $sum (i32.add (local.get $sum) (local.get $val)))
            (if (i32.gt_s (local.get $val) (local.get $mx))
              (then (local.set $mx (local.get $val))))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $lp)))
        (i32.add (i32.mul (local.get $mx) (i32.const 100)) (local.get $sum))))"""
    specs.append({
        "id": "peb-wasm-mem-ring-ir",
        "family": "peb-wasm-ring-window",
        "category": "linear_memory",
        "pair_id": None,
        "wat": wat_ring_max,
        "entry": "ring_window_sum",
        "args": [256, 4, 2, 6],
        "initialMemory": [{"offset": 256, "hex": _i32_hex([7, -3, 19, 5])}],
        "format": "compact-ir",
    })

    wat_hex_fletcher = """(module
      (memory (export "memory") 1)
      (func $hexnib (param $c i32) (result i32)
        (if (result i32) (i32.le_u (local.get $c) (i32.const 57))
          (then (i32.sub (local.get $c) (i32.const 48)))
          (else (i32.add (i32.sub (i32.or (local.get $c) (i32.const 32)) (i32.const 97)) (i32.const 10)))))
      (func (export "hex_fletcher16") (param $src i32) (param $hex_len i32) (param $dst i32) (result i32)
        (local $i i32)
        (local $o i32)
        (local $b i32)
        (local $s1 i32)
        (local $s2 i32)
        (block $done
          (loop $lp
            (br_if $done (i32.ge_u (local.get $i) (local.get $hex_len)))
            (local.set $b
              (i32.or
                (i32.shl (call $hexnib (i32.load8_u (i32.add (local.get $src) (local.get $i)))) (i32.const 4))
                (call $hexnib (i32.load8_u (i32.add (local.get $src) (i32.add (local.get $i) (i32.const 1)))))))
            (i32.store8 (i32.add (local.get $dst) (local.get $o)) (local.get $b))
            (local.set $s1 (i32.rem_u (i32.add (local.get $s1) (local.get $b)) (i32.const 255)))
            (local.set $s2 (i32.rem_u (i32.add (local.get $s2) (local.get $s1)) (i32.const 255)))
            (local.set $i (i32.add (local.get $i) (i32.const 2)))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $lp)))
        (i32.or (i32.shl (local.get $s2) (i32.const 8)) (local.get $s1))))"""
    specs.append({
        "id": "peb-wasm-mem-fletcher-ir",
        "family": "peb-wasm-hex-fletcher16",
        "category": "linear_memory",
        "pair_id": None,
        "wat": wat_hex_fletcher,
        "entry": "hex_fletcher16",
        "args": [256, 10, 512],
        "initialMemory": [{"offset": 256, "utf8": "4a6f756c65"}],
        "format": "compact-ir",
    })

    # 5. call_indirect / Tables / Globals (4 tasks: 1 pair + 2 singletons; 2 flat-wat + 2 compact-ir)
    wat_filter_table = """(module
      (type $flt (func (param i32) (result i32)))
      (table 4 funcref)
      (elem (i32.const 0) $f_clamp $f_affine $f_mirror $f_xor)
      (func $f_clamp (type $flt) (param $x i32) (result i32)
        (if (result i32) (i32.lt_s (local.get $x) (i32.const 0))
          (then (i32.const 0))
          (else (if (result i32) (i32.gt_s (local.get $x) (i32.const 100))
            (then (i32.const 100))
            (else (local.get $x))))))
      (func $f_affine (type $flt) (param $x i32) (result i32)
        (i32.add (i32.mul (local.get $x) (i32.const 3)) (i32.const 7)))
      (func $f_mirror (type $flt) (param $x i32) (result i32)
        (i32.sub (i32.const 255) (local.get $x)))
      (func $f_xor (type $flt) (param $x i32) (result i32)
        (i32.xor (local.get $x) (i32.const 90)))
      (func (export "apply_pipeline") (param $x i32) (param $s1 i32) (param $s2 i32) (result i32)
        (local $mid i32)
        (local.set $mid (call_indirect (type $flt) (local.get $x) (local.get $s1)))
        (call_indirect (type $flt) (local.get $mid) (local.get $s2))))"""
    specs.extend([
        {
            "id": "peb-wasm-indirect-affine-xor",
            "family": "peb-wasm-signal-vtable",
            "category": "call_indirect_tables",
            "pair_id": "peb-wasm-pair-indirect-dispatch",
            "wat": wat_filter_table,
            "entry": "apply_pipeline",
            "args": [42, 1, 3],
            "format": "compact-ir",
        },
        {
            "id": "peb-wasm-indirect-mirror-affine",
            "family": "peb-wasm-signal-vtable",
            "category": "call_indirect_tables",
            "pair_id": "peb-wasm-pair-indirect-dispatch",
            "wat": wat_filter_table,
            "entry": "apply_pipeline",
            "args": [42, 2, 1],
            "format": "compact-ir",
        },
        # Singleton: call_indirect out-of-bounds trap!
        {
            "id": "peb-wasm-indirect-oob-trap",
            "family": "peb-wasm-signal-vtable",
            "category": "call_indirect_tables",
            "pair_id": None,
            "wat": wat_filter_table,
            "entry": "apply_pipeline",
            "args": [42, 0, 5],
            "format": "flat-wat",
        },
    ])

    wat_global_fsm = """(module
      (type $op (func (param i32) (result i32)))
      (global $acc (mut i32) (i32.const 11))
      (table 3 funcref)
      (elem (i32.const 0) $add_g $mul_g $sub_g)
      (func $add_g (type $op) (param $v i32) (result i32)
        (global.set $acc (i32.add (global.get $acc) (local.get $v)))
        (global.get $acc))
      (func $mul_g (type $op) (param $v i32) (result i32)
        (global.set $acc (i32.mul (global.get $acc) (local.get $v)))
        (global.get $acc))
      (func $sub_g (type $op) (param $v i32) (result i32)
        (global.set $acc (i32.sub (global.get $acc) (local.get $v)))
        (global.get $acc))
      (func (export "run_ops") (param $a i32) (param $b i32) (param $c i32) (result i32)
        (drop (call_indirect (type $op) (local.get $a) (i32.const 0)))
        (drop (call_indirect (type $op) (local.get $b) (i32.const 1)))
        (call_indirect (type $op) (local.get $c) (i32.const 2))))"""
    specs.append({
        "id": "peb-wasm-global-vtable-wat",
        "family": "peb-wasm-global-acc-vtable",
        "category": "call_indirect_tables",
        "pair_id": None,
        "wat": wat_global_fsm,
        "entry": "run_ops",
        "args": [9, 4, 17],
        "format": "flat-wat",
    })

    # 6. WASI / Host Imports (4 tasks: 1 pair + 2 singletons; 2 flat-wat + 2 compact-ir)
    wat_wasi_gate = """(module
      (import "env" "env_get" (func $env_get (param i32 i32 i32 i32) (result i32)))
      (import "env" "kv_get" (func $kv_get (param i32 i32 i32 i32) (result i32)))
      (import "env" "kv_set" (func $kv_set (param i32 i32 i32 i32) (result i32)))
      (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "GATE_ENV")
      (data (i32.const 16) "gate:quota")
      (data (i32.const 32) "gate:state")
      (data (i32.const 48) "OPEN\\0a")
      (data (i32.const 64) "CLOSED\\0a")
      (func (export "evaluate_gate") (result i32)
        (local $le i32)
        (local $lk i32)
        (local $open i32)
        (local.set $le (call $env_get (i32.const 0) (i32.const 8) (i32.const 256) (i32.const 16)))
        (local.set $lk (call $kv_get (i32.const 16) (i32.const 10) (i32.const 320) (i32.const 16)))
        (if (i32.and (i32.gt_s (local.get $le) (i32.const 0)) (i32.gt_s (local.get $lk) (i32.const 0)))
          (then
            (if (i32.and
                  (i32.eq (i32.load8_u (i32.const 256)) (i32.const 108))
                  (i32.ge_u (i32.load8_u (i32.const 320)) (i32.const 53)))
              (then (local.set $open (i32.const 1))))))
        (if (local.get $open)
          (then
            (drop (call $kv_set (i32.const 32) (i32.const 10) (i32.const 48) (i32.const 4)))
            (i32.store (i32.const 512) (i32.const 48))
            (i32.store (i32.const 516) (i32.const 5)))
          (else
            (drop (call $kv_set (i32.const 32) (i32.const 10) (i32.const 64) (i32.const 6)))
            (i32.store (i32.const 512) (i32.const 64))
            (i32.store (i32.const 516) (i32.const 7))))
        (drop (call $fd_write (i32.const 1) (i32.const 512) (i32.const 1) (i32.const 528)))
        (local.get $open)))"""
    specs.extend([
        {
            "id": "peb-wasm-wasi-gate-open",
            "family": "peb-wasm-wasi-policy-gate",
            "category": "wasi_host_imports",
            "pair_id": "peb-wasm-pair-wasi-gate",
            "wat": wat_wasi_gate,
            "entry": "evaluate_gate",
            "args": [],
            "initialWorld": {"env": {"GATE_ENV": "live"}, "kv": {"gate:quota": "7"}},
            "format": "flat-wat",
        },
        {
            "id": "peb-wasm-wasi-gate-closed",
            "family": "peb-wasm-wasi-policy-gate",
            "category": "wasi_host_imports",
            "pair_id": "peb-wasm-pair-wasi-gate",
            "wat": wat_wasi_gate,
            "entry": "evaluate_gate",
            "args": [],
            "initialWorld": {"env": {"GATE_ENV": "live"}, "kv": {"gate:quota": "3"}},
            "format": "flat-wat",
        },
    ])

    wat_wasi_http = """(module
      (import "env" "http_get" (func $http_get (param i32 i32 i32 i32) (result i32)))
      (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "https://mirror1.peb/cfg")
      (data (i32.const 32) "https://mirror2.peb/cfg")
      (func (export "fetch_mirror") (result i32)
        (local $n i32)
        (local.set $n (call $http_get (i32.const 0) (i32.const 23) (i32.const 256) (i32.const 64)))
        (if (i32.lt_s (local.get $n) (i32.const 0))
          (then (local.set $n (call $http_get (i32.const 32) (i32.const 23) (i32.const 256) (i32.const 64)))))
        (if (i32.lt_s (local.get $n) (i32.const 0)) (then (return (i32.const -1))))
        (i32.store (i32.const 512) (i32.const 256))
        (i32.store (i32.const 516) (local.get $n))
        (drop (call $fd_write (i32.const 1) (i32.const 512) (i32.const 1) (i32.const 528)))
        (local.get $n)))"""
    specs.append({
        "id": "peb-wasm-wasi-http-failover-ir",
        "family": "peb-wasm-wasi-http-mirror",
        "category": "wasi_host_imports",
        "pair_id": None,
        "wat": wat_wasi_http,
        "entry": "fetch_mirror",
        "args": [],
        "initialWorld": {"http": {"https://mirror1.peb/cfg": None, "https://mirror2.peb/cfg": "mirror2-ready"}},
        "format": "compact-ir",
    })

    wat_wasi_barrier = """(module
      (import "env" "kv_get" (func $kv_get (param i32 i32 i32 i32) (result i32)))
      (import "env" "kv_set" (func $kv_set (param i32 i32 i32 i32) (result i32)))
      (import "env" "write_u32" (func $write_u32 (param i32 i32) (result i32)))
      (memory (export "memory") 1)
      (data (i32.const 0) "epoch")
      (data (i32.const 16) "e42")
      (func (export "bump_epoch") (result i32)
        (local $a i32)
        (local $b i32)
        (local $res i32)
        (local.set $a (call $kv_get (i32.const 0) (i32.const 5) (i32.const 256) (i32.const 16)))
        (drop (call $kv_set (i32.const 0) (i32.const 5) (i32.const 16) (i32.const 3)))
        (local.set $b (call $kv_get (i32.const 0) (i32.const 5) (i32.const 320) (i32.const 16)))
        (local.set $res (i32.add (i32.mul (local.get $a) (i32.const 100)) (i32.add (local.get $b) (i32.load8_u (i32.const 322)))))
        (drop (call $write_u32 (i32.const 3) (local.get $res)))
        (local.get $res)))"""
    specs.append({
        "id": "peb-wasm-wasi-kv-barrier-ir",
        "family": "peb-wasm-wasi-kv-epoch",
        "category": "wasi_host_imports",
        "pair_id": None,
        "wat": wat_wasi_barrier,
        "entry": "bump_epoch",
        "args": [],
        "initialWorld": {"kv": {"epoch": "e9"}},
        "format": "compact-ir",
    })

    assert len(specs) == 20, f"Expected 20 WASM specs, got {len(specs)}"
    flat_n = sum(1 for s in specs if s["format"] == "flat-wat")
    ir_n = sum(1 for s in specs if s["format"] == "compact-ir")
    assert flat_n == 10 and ir_n == 10, f"Expected 10 flat-wat + 10 compact-ir, got {flat_n}/{ir_n}"
    return specs


_NODE_WASM_EXPORTER = r"""
import {compileAndVerifyWasmFormats, exportWasmExample} from './src/training/tinker-wasm.js';
import {createHash} from 'node:crypto';
import fs from 'node:fs';

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');
const specs = JSON.parse(fs.readFileSync(0, 'utf8'));
const cache = new Map();
const out = [];

function decodeArg(a) {
  if (!a || typeof a !== 'object') return a;
  if (a.$js === 'bigint') return BigInt(a.value);
  if (a.$js === 'NaN') return NaN;
  if (a.$js === '-0') return -0;
  if (a.$js === 'Infinity') return Infinity;
  if (a.$js === '-Infinity') return -Infinity;
  return a;
}

for (const spec of specs) {
  const key = sha256(spec.wat);
  let built = cache.get(key);
  if (!built) {
    built = compileAndVerifyWasmFormats(spec.wat, {
      entry: spec.entry,
      args: (spec.args ?? []).map(decodeArg),
      initialMemory: spec.initialMemory ?? [],
      worldSpec: spec.initialWorld ?? null,
    });
    cache.set(key, built);
  }
  const source = spec.format === 'compact-ir' ? built.compactIr : built.flatWat;
  const exported = await exportWasmExample({
    id: spec.id,
    family: spec.family,
    language: 'wasm',
    format: spec.format,
    wasmBase64: built.wasmBase64,
    source,
    entry: spec.entry,
    args: spec.args ?? [],
    ...(spec.initialMemory?.length ? {initialMemory: spec.initialMemory} : {}),
    ...(spec.initialWorld ? {initialWorld: spec.initialWorld} : {}),
    metadata: {
      track: 'wasm-dual-format',
      benchmark: 'polyglot-bench-v1',
      category: spec.category,
      pair_id: spec.pair_id ?? null,
      tokenComparison: built.tokenStats,
    },
  });
  exported.track = 'wasm-dual-format';
  exported.split = 'test';
  exported.pair_id = spec.pair_id ?? null;
  exported.split_component = sha256(`wasm-dual-format:${spec.family}:${exported.sourceHash}`);
  exported.metadata = {
    ...(exported.metadata ?? {}),
    track: 'wasm-dual-format',
    pair_id: spec.pair_id ?? null,
    benchmark: 'polyglot-bench-v1',
    wasmFormat: spec.format,
    language: 'wasm',
  };
  out.push(exported);
}
process.stdout.write(JSON.stringify(out));
"""


def export_wasm_track(repo_root: Path) -> list[dict[str, Any]]:
    specs = _build_wasm_catalog()
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", _NODE_WASM_EXPORTER],
        cwd=str(repo_root),
        input=json.dumps(specs),
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    rows = json.loads(proc.stdout)
    assert len(rows) == 20, f"Expected 20 exported WASM rows, got {len(rows)}"
    return rows
