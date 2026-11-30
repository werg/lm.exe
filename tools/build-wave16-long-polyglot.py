#!/usr/bin/env python3
"""Wave 16 — Language-Varied 15K-45K Long-Context Multi-File Polyglot Repos Builder.

Builds 56 verified deep multi-file (12-16 files, 16K-35K codebase bytes) tasks across
7 non-JS/TS/Py languages (8 tasks / 2 families / 4 divergent causal pairs each):
  1. Rust         (8 tasks, 2 families, 4 pairs, enableHandover=True)
  2. Java         (8 tasks, 2 families, 4 pairs, enableHandover=True)
  3. C++20        (8 tasks, 2 families, 4 pairs, enableHandover=True)
  4. Zig          (8 tasks, 2 families, 4 pairs, enableHandover=True)
  5. Haskell      (8 tasks, 2 families, 4 pairs, enableHandover=True)
  6. Typed Racket (8 tasks, 2 families, 4 pairs, enableHandover=True)
  7. SQL          (8 tasks, 2 families, 4 pairs, multi-file schema/views/triggers/seed/queries via code.* + db.*)

Combined with `tools/build-wave16-long-wasm.mjs` (8 LLVM-WASM tasks, 2 families, 4 pairs),
Wave 16's Long-Context Polyglot Pack delivers 64 verified tasks across 8 languages,
16 families, 32 causal pairs, and 48 handover-enabled multi-turn trajectories!

Every single task:
  - Compiles & executes natively 2x uninstrumented + 1x instrumented (or live SQLite)
  - Uses `code.list`, `code.search`, `code.load` (`outline` + parallel `file` batches)
  - On all 48 multilang tasks, executes live mid-episode `context.handover` compaction
    through `MultilangExecutionSession` and verifies 100% grade success
  - Stays well within <= 16K prompt tokens & <= 28K total tokens on Inkling!

Strictly sequential (`workers=1`, low RAM).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multilang.execution import (  # noqa: E402
    TINKER_MULTILANG_EXECUTION_SCHEMA,
    create_multilang_session,
    prepare_multilang_task,
)
from tinker_py.codec import encode_readable, realize_graph  # noqa: E402
from tinker_sql.execution import export_sql_example  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot"


def _sha256(val: Any) -> str:
    txt = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _tc_msg(calls: list[tuple[str, str, dict[str, Any]]], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": [
            {
                "id": cid,
                "type": "function",
                "function": {"name": op, "arguments": _json_compact(args)},
            }
            for cid, op, args in calls
        ],
    }


def _complete_msg(completion_obj: dict[str, Any], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking},
            {"type": "text", "text": "```json\n" + _json_compact(completion_obj) + "\n```"},
        ],
    }


def _build_handover_multilang_row(
    spec: dict[str, Any],
    *,
    search_query: str,
    outline_paths: list[str],
    phase1_paths: list[str],
    phase2_paths: list[str],
    phase1_summary: str,
) -> dict[str, Any]:
    """Prepare & verify native 2x + trace parity, then record live handover session trajectory."""
    prepared = prepare_multilang_task(spec, trace_format="compact", verify_native=True)
    session = create_multilang_session(prepared)
    try:
        msgs = copy.deepcopy(session.messages)
        # Turn 1: parallel code.list + code.search
        t1 = _tc_msg(
            [
                ("call_nav_1", "code.list", {"arguments": [{"limit": 40}]}),
                ("call_nav_2", "code.search", {"arguments": [{"query": search_query, "max_results": 10}]}),
            ],
            f"List repository files and search for '{search_query}' to locate Phase 1 and Phase 2 modules.",
        )
        msgs.append(t1)
        r1 = session.step(t1, 10)
        assert not r1.get("done"), f"Unexpected done at turn 1: {r1}"
        msgs.extend(copy.deepcopy(r1["messages"]))

        # Turn 2: parallel code.load outlines
        t2 = _tc_msg(
            [
                (f"call_out_{i+1}", "code.load", {"arguments": [{"path": p, "mode": "outline"}]})
                for i, p in enumerate(outline_paths)
            ],
            f"Inspect structural outlines of {', '.join(outline_paths)} in parallel before loading full files.",
        )
        msgs.append(t2)
        r2 = session.step(t2, 20)
        assert not r2.get("done"), f"Unexpected done at turn 2: {r2}"
        msgs.extend(copy.deepcopy(r2["messages"]))

        # Turn 3: parallel code.load Phase 1 files
        t3 = _tc_msg(
            [
                (f"call_p1_{i+1}", "code.load", {"arguments": [{"path": p, "mode": "file"}]})
                for i, p in enumerate(phase1_paths)
            ],
            f"Load Phase 1 modules ({', '.join(phase1_paths)}) in parallel to trace initial transformations.",
        )
        msgs.append(t3)
        r3 = session.step(t3, 30)
        assert not r3.get("done"), f"Unexpected done at turn 3: {r3}"
        msgs.extend(copy.deepcopy(r3["messages"]))

        # Turn 4: context.handover compacting Phase 1 and preloading Phase 2 files
        ho_state = (
            f"Entry: {prepared['entry']} in {prepared['entryFile']} with args={_json_compact(encode_readable(prepared['args']))}.\n"
            f"Phase 1 loaded ({', '.join(phase1_paths)}): {phase1_summary}\n"
            f"Next: inspect preloaded Phase 2 modules ({', '.join(phase2_paths)}) and compute exact final result."
        )
        ho_payload = {
            "state": ho_state,
            "load": [{"path": p, "mode": "file"} for p in phase2_paths],
            "drop_previous_code": True,
        }
        t4 = _tc_msg(
            [("call_ho_1", "context.handover", {"arguments": [ho_payload]})],
            f"Phase 1 analysis complete. Compact context via context.handover and preload {', '.join(phase2_paths)}.",
        )
        msgs.append(t4)
        r4 = session.step(t4, 40)
        assert not r4.get("done") and r4.get("compacted"), f"Handover did not compact: {r4}"
        msgs.extend(copy.deepcopy(r4["messages"]))
        msgs.append(copy.deepcopy(r4["compactedMessages"][-1]))

        # Turn 5: completion
        if prepared["executionKind"] == "cli":
            ec = prepared["expectedCli"]
            comp_action = {
                "type": "complete",
                "kind": "cli",
                "exitCode": ec["exitCode"],
                "stdout": ec["stdout"],
                "stderr": ec["stderr"],
            }
            think_end = f"Phase 2 modules evaluated. CLI exits {ec['exitCode']} with exact stdout/stderr."
        else:
            roots = realize_graph(prepared["outcome"]["graph"])
            val = roots.pop()
            enc = encode_readable({"arguments": roots, "value": val})
            comp_action = {
                "type": "complete",
                "kind": prepared["outcome"]["kind"],
                "arguments": enc["arguments"],
                "value": enc["value"],
            }
            think_end = f"Phase 2 modules evaluated. Final {prepared['outcome']['kind']} value computed from verified native trace."
        t5 = _complete_msg(comp_action, think_end)
        msgs.append(t5)
        r5 = session.step(t5, 50)
        assert r5.get("done") and (r5.get("grade") or {}).get("success"), f"Final completion failed: {r5}"
    finally:
        session.close()

    codebase_bytes = sum(len(v.encode("utf-8")) for v in prepared["files"].values())
    meta = dict(spec.get("metadata") or {})
    meta.update({
        "language": prepared["language"],
        "sourceVerified": True,
        "native2xVerified": True,
        "traceParityVerified": True,
        "enableHandover": True,
        "handoverCount": 1,
        "codebaseBytes": codebase_bytes,
        "fileCount": len(prepared["files"]),
        "longContextPolyglot": True,
        "features": sorted(set([prepared["language"], "multifile", "handover", "context-handover", "long-context-polyglot", "wave16", *(spec.get("features") or [])])),
        "tier": spec.get("tier", 5),
    })
    return {
        "schema": TINKER_MULTILANG_EXECUTION_SCHEMA,
        "id": prepared["id"],
        "family": prepared["family"],
        "language": prepared["language"],
        "sourceHash": prepared["sourceHash"],
        "task": prepared["task"],
        "messages": msgs,
        "metadata": meta,
        "split": "train",
        "split_component": f"wave16:long-polyglot:{prepared['language']}:{prepared['family']}",
        "taskHash": _sha256(_json_compact(prepared["task"])),
    }


def _gen_domain_aux_modules(lang: str, domain: str, count: int) -> dict[str, str]:
    """Generate realistic domain support modules (100% syntactically valid, realistic repo scale ~1.4-2.0KB each)."""
    files: dict[str, str] = {}
    topics = [
        ("catalog", "Catalog", "product_tier", "base_weight", "catalog_index"),
        ("telemetry", "Telemetry", "sample_rate", "window_ms", "emit_metric"),
        ("audit_log", "AuditLog", "event_code", "severity", "format_audit"),
        ("quota", "Quota", "burst_cap", "refill_rate", "check_quota"),
        ("retry_policy", "RetryPolicy", "max_attempts", "backoff_ms", "next_delay"),
        ("region_map", "RegionMap", "zone_id", "latency_budget", "zone_weight"),
        ("serializer", "Serializer", "wire_version", "checksum_seed", "pack_header"),
        ("diagnostics", "Diagnostics", "health_code", "threshold_pct", "probe_status"),
        ("scheduler", "Scheduler", "slot_count", "epoch_sec", "pick_bucket"),
        ("circuit_breaker", "CircuitBreaker", "trip_limit", "cool_ticks", "breaker_score"),
        ("ledger_cache", "LedgerCache", "ring_size", "ttl_ticks", "cache_slot"),
        ("shard_router", "ShardRouter", "ring_replicas", "hash_salt", "select_shard"),
        ("compliance", "Compliance", "policy_rev", "risk_floor", "audit_grade"),
        ("batch_window", "BatchWindow", "flush_limit", "drain_rate", "window_load"),
    ][:count]

    for idx, (slug, cls_name, f1, f2, fn) in enumerate(topics, start=1):
        seed = 17 + idx * 13
        if lang == "rust":
            files[f"src/{slug}.rs"] = f"""// Domain module: {domain}::{slug}
#[derive(Clone, Debug)]
pub struct {cls_name}Config {{
    pub {f1}: i64,
    pub {f2}: i64,
    pub enabled: bool,
    pub shard_mask: i64,
}}

impl {cls_name}Config {{
    pub fn default_for(region: i64) -> Self {{
        Self {{
            {f1}: {seed} + (region % 5),
            {f2}: {seed * 3} + region * 2,
            enabled: region >= 0,
            shard_mask: 0x0f + (region & 7),
        }}
    }}

    pub fn {fn}(&self, input: i64) -> i64 {{
        if !self.enabled {{
            return 0;
        }}
        let scaled = input * self.{f1} + self.{f2};
        let bucket = (scaled ^ self.shard_mask) & 0xff;
        scaled + bucket
    }}

    pub fn batch_eval(&self, vals: &[i64]) -> i64 {{
        let mut acc: i64 = 0;
        for (i, v) in vals.iter().enumerate() {{
            let w = ((i as i64) + 1) * 3;
            acc += self.{fn}(*v) % (w + 19);
        }}
        acc
    }}

    pub fn normalized_score(&self, raw: i64, cap: i64) -> i64 {{
        let v = self.{fn}(raw);
        if v < 0 {{ 0 }} else if v > cap {{ cap }} else {{ v }}
    }}
}}

pub fn {slug}_checksum(seed_val: i64, count: i64) -> i64 {{
    let cfg = {cls_name}Config::default_for(seed_val);
    let mut h: i64 = seed_val + {seed};
    let mut i: i64 = 0;
    while i < count {{
        h = (h * 31 + cfg.{fn}(i + seed_val)) % 1000003;
        i += 1;
    }}
    h
}}
"""
        elif lang == "java":
            files[f"src/{cls_name}Support.java"] = f"""// Domain module: {domain}.{cls_name}Support
public class {cls_name}Support {{
    public final int {f1};
    public final int {f2};
    public final boolean enabled;
    public final int shardMask;

    public {cls_name}Support(int region) {{
        this.{f1} = {seed} + (region % 5);
        this.{f2} = {seed * 3} + region * 2;
        this.enabled = region >= 0;
        this.shardMask = 15 + (region & 7);
    }}

    public int {fn}(int input) {{
        if (!enabled) {{
            return 0;
        }}
        int scaled = input * {f1} + {f2};
        int bucket = (scaled ^ shardMask) & 255;
        return scaled + bucket;
    }}

    public int batchEval(int[] vals) {{
        int acc = 0;
        for (int i = 0; i < vals.length; i++) {{
            int w = (i + 1) * 3;
            acc += Math.abs({fn}(vals[i])) % (w + 19);
        }}
        return acc;
    }}

    public int normalizedScore(int raw, int cap) {{
        int v = {fn}(raw);
        if (v < 0) return 0;
        return Math.min(v, cap);
    }}

    public static int computeChecksum(int seedVal, int count) {{
        {cls_name}Support cfg = new {cls_name}Support(seedVal);
        int h = seedVal + {seed};
        for (int i = 0; i < count; i++) {{
            h = Math.floorMod(h * 31 + cfg.{fn}(i + seedVal), 1000003);
        }}
        return h;
    }}
}}
"""
        elif lang == "cpp":
            guard = f"W16_{domain.upper()}_{slug.upper()}_HPP"
            files[f"include/{slug}.hpp"] = f"""#ifndef {guard}
#define {guard}
#include <vector>
#include <cstdint>
#include <algorithm>

namespace {domain} {{

struct {cls_name}Config {{
    int64_t {f1};
    int64_t {f2};
    bool enabled;
    int64_t shard_mask;

    static {cls_name}Config default_for(int64_t region) {{
        return {{ {seed} + (region % 5), {seed * 3} + region * 2, region >= 0, 15 + (region & 7) }};
    }}

    int64_t {fn}(int64_t input) const {{
        if (!enabled) return 0;
        int64_t scaled = input * {f1} + {f2};
        int64_t bucket = (scaled ^ shard_mask) & 0xff;
        return scaled + bucket;
    }}

    int64_t batch_eval(const std::vector<int64_t>& vals) const {{
        int64_t acc = 0;
        for (size_t i = 0; i < vals.size(); ++i) {{
            int64_t w = static_cast<int64_t>(i + 1) * 3;
            acc += std::abs({fn}(vals[i])) % (w + 19);
        }}
        return acc;
    }}

    int64_t normalized_score(int64_t raw, int64_t cap) const {{
        int64_t v = {fn}(raw);
        return std::clamp<int64_t>(v, 0, cap);
    }}
}};

inline int64_t {slug}_checksum(int64_t seed_val, int64_t count) {{
    auto cfg = {cls_name}Config::default_for(seed_val);
    int64_t h = seed_val + {seed};
    for (int64_t i = 0; i < count; ++i) {{
        h = (h * 31 + cfg.{fn}(i + seed_val)) % 1000003;
    }}
    return h;
}}

}} // namespace {domain}
#endif
"""
        elif lang == "zig":
            files[f"src/{slug}.zig"] = f"""// Domain module: {domain}.{slug}
pub const {cls_name}Config = struct {{
    {f1}: i64,
    {f2}: i64,
    enabled: bool,
    shard_mask: i64,

    pub fn defaultFor(region: i64) {cls_name}Config {{
        return .{{
            .{f1} = {seed} + @rem(region, 5),
            .{f2} = {seed * 3} + region * 2,
            .enabled = region >= 0,
            .shard_mask = 15 + (region & 7),
        }};
    }}

    pub fn {fn}(self: {cls_name}Config, input: i64) i64 {{
        if (!self.enabled) return 0;
        const scaled = input * self.{f1} + self.{f2};
        const bucket = (scaled ^ self.shard_mask) & 0xff;
        return scaled + bucket;
    }}

    pub fn batchEval(self: {cls_name}Config, vals: []const i64) i64 {{
        var acc: i64 = 0;
        for (vals, 0..) |v, i| {{
            const w: i64 = @intCast((i + 1) * 3);
            acc += @rem(self.{fn}(v), w + 19);
        }}
        return acc;
    }}

    pub fn normalizedScore(self: {cls_name}Config, raw: i64, cap: i64) i64 {{
        const v = self.{fn}(raw);
        if (v < 0) return 0;
        if (v > cap) return cap;
        return v;
    }}
}};

pub fn {slug}Checksum(seed_val: i64, count: i64) i64 {{
    const cfg = {cls_name}Config.defaultFor(seed_val);
    var h: i64 = seed_val + {seed};
    var i: i64 = 0;
    while (i < count) : (i += 1) {{
        h = @rem(h * 31 + cfg.{fn}(i + seed_val), 1000003);
    }}
    return h;
}}
"""
        elif lang == "haskell":
            files[f"src/{cls_name}Support.hs"] = f"""-- Domain module: {domain}.{cls_name}Support
module {cls_name}Support
  ( {cls_name}Config(..)
  , default{cls_name}
  , eval{cls_name}
  , batch{cls_name}
  , norm{cls_name}
  , checksum{cls_name}
  ) where

import Data.Bits (xor, (.&.))
import Data.List (foldl')

data {cls_name}Config = {cls_name}Config
  {{ cfg{cls_name}A :: Int
  , cfg{cls_name}B :: Int
  , cfg{cls_name}Enabled :: Bool
  , cfg{cls_name}Mask :: Int
  }} deriving (Eq, Show)

default{cls_name} :: Int -> {cls_name}Config
default{cls_name} region =
  {cls_name}Config
    {{ cfg{cls_name}A = {seed} + (region `mod` 5)
    , cfg{cls_name}B = {seed * 3} + region * 2
    , cfg{cls_name}Enabled = region >= 0
    , cfg{cls_name}Mask = 15 + (region .&. 7)
    }}

eval{cls_name} :: {cls_name}Config -> Int -> Int
eval{cls_name} cfg inp
  | not (cfg{cls_name}Enabled cfg) = 0
  | otherwise =
      let scaled = inp * cfg{cls_name}A cfg + cfg{cls_name}B cfg
          bucket = (scaled `xor` cfg{cls_name}Mask cfg) .&. 255
      in scaled + bucket

batch{cls_name} :: {cls_name}Config -> [Int] -> Int
batch{cls_name} cfg vals =
  foldl' (\\acc (i, v) -> acc + (eval{cls_name} cfg v `mod` ((i + 1) * 3 + 19))) 0 (zip [0..] vals)

norm{cls_name} :: {cls_name}Config -> Int -> Int -> Int
norm{cls_name} cfg raw cap = max 0 (min cap (eval{cls_name} cfg raw))

checksum{cls_name} :: Int -> Int -> Int
checksum{cls_name} seedVal count =
  let cfg = default{cls_name} seedVal
      step h i = (h * 31 + eval{cls_name} cfg (i + seedVal)) `mod` 1000003
  in foldl' step (seedVal + {seed}) [0 .. count - 1]
"""
        elif lang == "racket":
            rslug = slug.replace("_", "-")
            files[f"src/{rslug}.rkt"] = f"""#lang typed/racket
;; Domain module: {domain}/{rslug}
(provide (struct-out {cls_name}Cfg) make-{rslug}-cfg {rslug}-eval {rslug}-batch {rslug}-norm {rslug}-checksum)

(struct {cls_name}Cfg ([a : Integer] [b : Integer] [enabled : Boolean] [mask : Integer]) #:transparent)

(: make-{rslug}-cfg (-> Integer {cls_name}Cfg))
(define (make-{rslug}-cfg region)
  ({cls_name}Cfg (+ {seed} (modulo region 5))
                 (+ {seed * 3} (* region 2))
                 (>= region 0)
                 (+ 15 (bitwise-and region 7))))

(: {rslug}-eval (-> {cls_name}Cfg Integer Integer))
(define ({rslug}-eval cfg inp)
  (if (not ({cls_name}Cfg-enabled cfg))
      0
      (let* ([scaled (+ (* inp ({cls_name}Cfg-a cfg)) ({cls_name}Cfg-b cfg))]
             [bucket (bitwise-and (bitwise-xor scaled ({cls_name}Cfg-mask cfg)) 255)])
        (+ scaled bucket))))

(: {rslug}-batch (-> {cls_name}Cfg (Listof Integer) Integer))
(define ({rslug}-batch cfg vals)
  (let loop : Integer ([rest : (Listof Integer) vals] [i : Integer 0] [acc : Integer 0])
    (match rest
      ['() acc]
      [(cons v tail)
       (define w (+ (* (+ i 1) 3) 19))
       (loop tail (+ i 1) (+ acc (modulo ({rslug}-eval cfg v) w)))])))

(: {rslug}-norm (-> {cls_name}Cfg Integer Integer Integer))
(define ({rslug}-norm cfg raw cap)
  (max 0 (min cap ({rslug}-eval cfg raw))))

(: {rslug}-checksum (-> Integer Integer Integer))
(define ({rslug}-checksum seed-val count)
  (define cfg (make-{rslug}-cfg seed-val))
  (for/fold ([h : Integer (+ seed-val {seed})]) ([i (in-range count)])
    (modulo (+ (* h 31) ({rslug}-eval cfg (+ i seed-val))) 1000003)))
"""
    return files


# =============================================================================
# 1. RUST Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 14 files each)
# =============================================================================
def build_rust_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Billing & Risk Settlement Engine (14 files, ~20KB)
    aux1 = _gen_domain_aux_modules("rust", "billing", 14)
    f1_models = """#[derive(Clone, Debug)]
pub struct Order {
    pub qty: i64,
    pub unit_cents: i64,
    pub tier: i64,
    pub rush: bool,
}

#[derive(Clone, Debug)]
pub struct Phase1Result {
    pub raw_total: i64,
    pub discounted_total: i64,
    pub qualified_count: i64,
    pub rush_surcharge: i64,
}
"""
    f1_validator = """use crate::models::Order;

pub fn clamp_order(mut o: Order) -> Option<Order> {
    if o.qty <= 0 || o.unit_cents <= 0 {
        return None;
    }
    if o.qty > 500 {
        o.qty = 500;
    }
    Some(o)
}

pub fn is_bulk_eligible(o: &Order, min_qty: i64) -> bool {
    o.qty >= min_qty && o.tier >= 1
}
"""
    f1_phase1 = """use crate::models::{Order, Phase1Result};
use crate::validator::{clamp_order, is_bulk_eligible};

pub fn compute_phase1(raw_orders: &[Order], min_qty: i64, discount_pct: i64) -> Phase1Result {
    let mut raw_total: i64 = 0;
    let mut discounted_total: i64 = 0;
    let mut qualified_count: i64 = 0;
    let mut rush_surcharge: i64 = 0;

    for raw in raw_orders {
        if let Some(o) = clamp_order(raw.clone()) {
            let line = o.qty * o.unit_cents;
            raw_total += line;
            let eff = if is_bulk_eligible(&o, min_qty) {
                qualified_count += 1;
                line - (line * discount_pct) / 100
            } else {
                line
            };
            discounted_total += eff;
            if o.rush {
                rush_surcharge += 150 + o.qty * 10;
            }
        }
    }
    Phase1Result { raw_total, discounted_total, qualified_count, rush_surcharge }
}
"""
    f1_phase2 = """use crate::models::Phase1Result;

pub fn apply_tax_and_cap(p1: &Phase1Result, tax_bps: i64, cap_cents: i64) -> Vec<i64> {
    let pre_tax = p1.discounted_total + p1.rush_surcharge;
    let tax = (pre_tax * tax_bps) / 10000;
    let mut final_total = pre_tax + tax;
    let mut capped = 0;
    if cap_cents > 0 && final_total > cap_cents {
        final_total = cap_cents;
        capped = 1;
    }
    let savings = p1.raw_total - p1.discounted_total;
    vec![final_total, savings, p1.qualified_count, capped]
}
"""
    f1_main = """mod models;
mod validator;
mod phase1;
mod phase2;
mod catalog;
mod telemetry;
mod audit_log;
mod quota;
mod retry_policy;
mod region_map;
mod serializer;
mod diagnostics;
mod scheduler;

use models::Order;

pub fn settle_invoice(flat_rows: Vec<i64>, min_qty: i64, discount_pct: i64, tax_bps: i64, cap_cents: i64) -> Vec<i64> {
    let orders: Vec<Order> = flat_rows
        .chunks_exact(4)
        .map(|r| Order { qty: r[0], unit_cents: r[1], tier: r[2], rush: r[3] != 0 })
        .collect();
    let p1 = phase1::compute_phase1(&orders, min_qty, discount_pct);
    phase2::apply_tax_and_cap(&p1, tax_bps, cap_cents)
}
"""
    files_r1 = {
        **aux1,
        "src/main.rs": f1_main,
        "src/models.rs": f1_models,
        "src/validator.rs": f1_validator,
        "src/phase1.rs": f1_phase1,
        "src/phase2.rs": f1_phase2,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        (
            "discount-cap",
            [[4, 500, 1, 1, 2, 800, 2, 0, 6, 300, 1, 0], 4, 15, 800, 6000],
            [[4, 500, 1, 1, 2, 800, 2, 0, 6, 300, 1, 0], 4, 15, 800, 5000],
        ),
        (
            "bulk-tier",
            [[5, 400, 1, 0, 3, 900, 2, 1, 0, 500, 2, 1], 3, 20, 500, 9000],
            [[5, 400, 0, 0, 3, 900, 2, 1, 0, 500, 2, 1], 3, 20, 500, 9000],
        ),
    ], start=1):
        pair_id = f"wave16-long-rust-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"rust-w16-long-billing-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-rust-billing-engine",
                "language": "rust",
                "entry": "settle_invoice",
                "entryFile": "src/main.rs",
                "files": files_r1,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="compute_phase1",
                outline_paths=["src/models.rs", "src/phase1.rs", "src/phase2.rs"],
                phase1_paths=["src/models.rs", "src/validator.rs", "src/phase1.rs"],
                phase2_paths=["src/phase2.rs"],
                phase1_summary="Validated non-zero orders, applied bulk discount when qty>=min_qty && tier>=1, and accumulated rush surcharges.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    # Family 2: Telemetry Stream Anomaly & Routing Pipeline (14 files, ~20KB)
    aux2 = _gen_domain_aux_modules("rust", "stream", 14)
    f2_types = """#[derive(Clone, Debug)]
pub struct Packet {
    pub sensor_id: i64,
    pub value: i64,
    pub flags: i64,
}

#[derive(Clone, Debug)]
pub struct WindowAgg {
    pub valid_count: i64,
    pub anomaly_count: i64,
    pub weighted_sum: i64,
    pub peak_val: i64,
}
"""
    f2_filter = """use crate::types::Packet;

pub fn decode_packets(raw: &[i64]) -> Vec<Packet> {
    raw.chunks_exact(3)
        .filter(|r| (r[2] & 1) == 0)
        .map(|r| Packet { sensor_id: r[0], value: r[1], flags: r[2] })
        .collect()
}

pub fn is_anomaly(p: &Packet, hi_thresh: i64) -> bool {
    p.value >= hi_thresh || (p.flags & 4) != 0
}
"""
    f2_agg = """use crate::types::{Packet, WindowAgg};
use crate::filter::is_anomaly;

pub fn aggregate_window(pkts: &[Packet], hi_thresh: i64) -> WindowAgg {
    let mut valid_count: i64 = 0;
    let mut anomaly_count: i64 = 0;
    let mut weighted_sum: i64 = 0;
    let mut peak_val: i64 = 0;
    for p in pkts {
        valid_count += 1;
        let w = if (p.flags & 2) != 0 { 2 } else { 1 };
        weighted_sum += p.value * w;
        if p.value > peak_val {
            peak_val = p.value;
        }
        if is_anomaly(p, hi_thresh) {
            anomaly_count += 1;
        }
    }
    WindowAgg { valid_count, anomaly_count, weighted_sum, peak_val }
}
"""
    f2_router = """use crate::types::WindowAgg;

pub fn route_window(agg: &WindowAgg, alert_limit: i64) -> Vec<i64> {
    let route_code = if agg.anomaly_count >= alert_limit {
        3
    } else if agg.peak_val >= 80 {
        2
    } else {
        1
    };
    vec![route_code, agg.valid_count, agg.anomaly_count, agg.weighted_sum]
}
"""
    f2_main = """mod types;
mod filter;
mod agg;
mod router;
mod catalog;
mod telemetry;
mod audit_log;
mod quota;
mod retry_policy;
mod region_map;
mod serializer;
mod diagnostics;
mod scheduler;

pub fn classify_stream(raw: Vec<i64>, hi_thresh: i64, alert_limit: i64) -> Vec<i64> {
    let pkts = filter::decode_packets(&raw);
    let win = agg::aggregate_window(&pkts, hi_thresh);
    router::route_window(&win, alert_limit)
}
"""
    files_r2 = {
        **aux2,
        "src/main.rs": f2_main,
        "src/types.rs": f2_types,
        "src/filter.rs": f2_filter,
        "src/agg.rs": f2_agg,
        "src/router.rs": f2_router,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        (
            "stream-alert",
            [[1, 50, 0, 2, 95, 2, 3, 40, 1, 4, 85, 4], 80, 2],
            [[1, 50, 0, 2, 95, 2, 3, 40, 1, 4, 85, 4], 80, 3],
        ),
        (
            "stream-flags",
            [[1, 70, 2, 2, 60, 0, 3, 82, 0], 85, 2],
            [[1, 70, 2, 2, 60, 4, 3, 82, 4], 85, 2],
        ),
    ], start=3):
        pair_id = f"wave16-long-rust-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"rust-w16-long-stream-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-rust-stream-router",
                "language": "rust",
                "entry": "classify_stream",
                "entryFile": "src/main.rs",
                "files": files_r2,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="aggregate_window",
                outline_paths=["src/types.rs", "src/agg.rs", "src/router.rs"],
                phase1_paths=["src/types.rs", "src/filter.rs", "src/agg.rs"],
                phase2_paths=["src/router.rs"],
                phase1_summary="Filtered out packets with bit 0 set, weighted bit-1 packets 2x, counted anomalies (value>=hi_thresh or bit-2 set).",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    return rows


# =============================================================================
# 2. JAVA Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 14 files each)
# =============================================================================
def build_java_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Credit Underwriting Pipeline
    aux1 = _gen_domain_aux_modules("java", "credit", 14)
    j1_model = """public class Applicant {
    public final int income;
    public final int debt;
    public final int historyMonths;
    public final int delinquencies;

    public Applicant(int income, int debt, int historyMonths, int delinquencies) {
        this.income = income;
        this.debt = debt;
        this.historyMonths = historyMonths;
        this.delinquencies = delinquencies;
    }
}
"""
    j1_risk = """public class RiskScorer {
    public static int computeBaseScore(Applicant a) {
        int dtiPct = a.income <= 0 ? 100 : (a.debt * 100) / a.income;
        int score = 650;
        if (dtiPct <= 25) score += 90;
        else if (dtiPct <= 40) score += 35;
        else score -= 80;
        score += Math.min(80, a.historyMonths * 2);
        score -= a.delinquencies * 55;
        return score;
    }
}
"""
    j1_policy = """public class CreditPolicy {
    public static String decideTier(int score, int minApprove, int maxAprBps) {
        if (score >= minApprove + 80) return "PRIME:" + Math.max(400, maxAprBps - 300);
        if (score >= minApprove) return "STANDARD:" + maxAprBps;
        return "DECLINE:0";
    }
}
"""
    j1_fmt = """public class DecisionSummary {
    public static String build(int score, String tierStr) {
        return score + "|" + tierStr;
    }
}
"""
    j1_main = """public class UnderwriterApp {
    public static String evaluate(int income, int debt, int historyMonths, int delinquencies, int minApprove, int maxAprBps) {
        Applicant a = new Applicant(income, debt, historyMonths, delinquencies);
        int score = RiskScorer.computeBaseScore(a);
        String tier = CreditPolicy.decideTier(score, minApprove, maxAprBps);
        return DecisionSummary.build(score, tier);
    }
}
"""
    files_j1 = {
        **aux1,
        "src/UnderwriterApp.java": j1_main,
        "src/Applicant.java": j1_model,
        "src/RiskScorer.java": j1_risk,
        "src/CreditPolicy.java": j1_policy,
        "src/DecisionSummary.java": j1_fmt,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("credit-dti", [10000, 2200, 36, 0, 700, 950], [10000, 4500, 36, 0, 700, 950]),
        ("credit-delinq", [8000, 2000, 30, 1, 700, 900], [8000, 2000, 30, 3, 700, 900]),
    ], start=1):
        pair_id = f"wave16-long-java-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"java-w16-long-credit-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-java-credit-engine",
                "language": "java",
                "entry": "UnderwriterApp.evaluate",
                "entryFile": "src/UnderwriterApp.java",
                "files": files_j1,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="computeBaseScore",
                outline_paths=["src/Applicant.java", "src/RiskScorer.java", "src/CreditPolicy.java"],
                phase1_paths=["src/Applicant.java", "src/RiskScorer.java"],
                phase2_paths=["src/CreditPolicy.java", "src/DecisionSummary.java"],
                phase1_summary="Constructed Applicant and computed DTI-adjusted base credit score with history bonus and delinquency penalty.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    # Family 2: Shipment Fulfillment & Carrier Selector
    aux2 = _gen_domain_aux_modules("java", "ship", 14)
    j2_pkg = """public class Parcel {
    public final int weightGrams;
    public final int distanceKm;
    public final boolean fragile;

    public Parcel(int weightGrams, int distanceKm, boolean fragile) {
        this.weightGrams = weightGrams;
        this.distanceKm = distanceKm;
        this.fragile = fragile;
    }
}
"""
    j2_rate = """public class RateCard {
    public static int baseCost(Parcel p) {
        int kg = (p.weightGrams + 999) / 1000;
        int distBand = (p.distanceKm + 99) / 100;
        int cost = kg * 180 + distBand * 95;
        if (p.fragile) cost += 450;
        return cost;
    }
}
"""
    j2_carrier = """public class CarrierSelector {
    public static String select(Parcel p, int cost, int budgetCents) {
        if (cost > budgetCents) return "OVER_BUDGET:" + cost;
        if (p.fragile || p.distanceKm > 800) return "EXPRESS:" + (cost + 200);
        return "GROUND:" + cost;
    }
}
"""
    j2_label = """public class ManifestLabel {
    public static String format(String carrierLine, int weightGrams) {
        return carrierLine + "#W" + weightGrams;
    }
}
"""
    j2_main = """public class FulfillmentApp {
    public static String dispatch(int weightGrams, int distanceKm, boolean fragile, int budgetCents) {
        Parcel p = new Parcel(weightGrams, distanceKm, fragile);
        int cost = RateCard.baseCost(p);
        String chosen = CarrierSelector.select(p, cost, budgetCents);
        return ManifestLabel.format(chosen, weightGrams);
    }
}
"""
    files_j2 = {
        **aux2,
        "src/FulfillmentApp.java": j2_main,
        "src/Parcel.java": j2_pkg,
        "src/RateCard.java": j2_rate,
        "src/CarrierSelector.java": j2_carrier,
        "src/ManifestLabel.java": j2_label,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("ship-fragile", [2400, 350, False, 2000], [2400, 350, True, 2000]),
        ("ship-budget", [3200, 950, False, 2500], [3200, 950, False, 1500]),
    ], start=3):
        pair_id = f"wave16-long-java-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"java-w16-long-ship-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-java-fulfillment",
                "language": "java",
                "entry": "FulfillmentApp.dispatch",
                "entryFile": "src/FulfillmentApp.java",
                "files": files_j2,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="baseCost",
                outline_paths=["src/Parcel.java", "src/RateCard.java", "src/CarrierSelector.java"],
                phase1_paths=["src/Parcel.java", "src/RateCard.java"],
                phase2_paths=["src/CarrierSelector.java", "src/ManifestLabel.java"],
                phase1_summary="Computed parcel weight kg ceiling, distance band, and fragile surcharge baseCost.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    return rows


# =============================================================================
# 3. C++20 Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 14 files each)
# =============================================================================
def build_cpp_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Grid Energy Dispatch & Curtailment Engine
    aux1 = _gen_domain_aux_modules("cpp", "grid", 14)
    c1_types = """#ifndef GRID_TYPES_HPP
#define GRID_TYPES_HPP
#include <vector>
#include <cstdint>
struct Plant { int64_t cap_mw; int64_t cost_per_mw; int64_t clean; };
struct DispatchPlan { int64_t supplied_mw; int64_t total_cost; int64_t clean_mw; };
#endif
"""
    c1_p1 = """#ifndef GRID_DISPATCH_HPP
#define GRID_DISPATCH_HPP
#include "include/grid_types.hpp"
#include <algorithm>
inline DispatchPlan dispatch_plants(std::vector<Plant> plants, int64_t demand_mw) {
    std::sort(plants.begin(), plants.end(), [](const Plant& a, const Plant& b) {
        if (a.cost_per_mw != b.cost_per_mw) return a.cost_per_mw < b.cost_per_mw;
        return a.clean > b.clean;
    });
    DispatchPlan plan{0, 0, 0};
    int64_t rem = demand_mw;
    for (const auto& p : plants) {
        if (rem <= 0) break;
        int64_t take = std::min(rem, p.cap_mw);
        plan.supplied_mw += take;
        plan.total_cost += take * p.cost_per_mw;
        if (p.clean != 0) plan.clean_mw += take;
        rem -= take;
    }
    return plan;
}
#endif
"""
    c1_p2 = """#ifndef GRID_SETTLE_HPP
#define GRID_SETTLE_HPP
#include "include/grid_types.hpp"
#include <vector>
inline std::vector<int64_t> settle_grid(const DispatchPlan& plan, int64_t demand_mw, int64_t clean_bonus) {
    int64_t deficit = demand_mw > plan.supplied_mw ? (demand_mw - plan.supplied_mw) : 0;
    int64_t penalty = deficit * 120;
    int64_t bonus = (plan.clean_mw * 100 >= demand_mw * 50) ? clean_bonus : 0;
    int64_t net_cost = plan.total_cost + penalty - bonus;
    return {plan.supplied_mw, deficit, net_cost, plan.clean_mw};
}
#endif
"""
    c1_main = """#include <vector>
#include <cstdint>
#include "include/grid_types.hpp"
#include "include/grid_dispatch.hpp"
#include "include/grid_settle.hpp"
#include "include/catalog.hpp"
#include "include/telemetry.hpp"

std::vector<int64_t> run_grid_dispatch(std::vector<int64_t> raw_plants, int64_t demand_mw, int64_t clean_bonus) {
    std::vector<Plant> plants;
    for (size_t i = 0; i + 2 < raw_plants.size(); i += 3) {
        plants.push_back({raw_plants[i], raw_plants[i + 1], raw_plants[i + 2]});
    }
    auto plan = dispatch_plants(plants, demand_mw);
    return settle_grid(plan, demand_mw, clean_bonus);
}
"""
    files_c1 = {
        **aux1,
        "src/main.cpp": c1_main,
        "include/grid_types.hpp": c1_types,
        "include/grid_dispatch.hpp": c1_p1,
        "include/grid_settle.hpp": c1_p2,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("grid-clean-bonus", [[40, 20, 1, 50, 35, 0, 30, 25, 1], 100, 400], [[40, 20, 1, 50, 15, 0, 30, 25, 1], 100, 400]),
        ("grid-deficit", [[40, 20, 1, 35, 30, 0], 70, 250], [[40, 20, 1, 35, 30, 0], 90, 250]),
    ], start=1):
        pair_id = f"wave16-long-cpp-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"cpp-w16-long-grid-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-cpp-grid-dispatch",
                "language": "cpp",
                "entry": "run_grid_dispatch",
                "entryFile": "src/main.cpp",
                "files": files_c1,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="dispatch_plants",
                outline_paths=["include/grid_types.hpp", "include/grid_dispatch.hpp", "include/grid_settle.hpp"],
                phase1_paths=["include/grid_types.hpp", "include/grid_dispatch.hpp"],
                phase2_paths=["include/grid_settle.hpp"],
                phase1_summary="Sorted plants by ascending cost_per_mw (tie-break clean desc) and greedily dispatched up to demand_mw.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    # Family 2: Cache Eviction & Hit-Rate Simulator
    aux2 = _gen_domain_aux_modules("cpp", "cache", 14)
    c2_types = """#ifndef CACHE_TYPES_HPP
#define CACHE_TYPES_HPP
#include <cstdint>
struct CacheStats { int64_t hits; int64_t misses; int64_t evictions; int64_t last_evicted; };
#endif
"""
    c2_sim = """#ifndef CACHE_SIM_HPP
#define CACHE_SIM_HPP
#include "include/cache_types.hpp"
#include <vector>
#include <algorithm>
inline CacheStats simulate_lru(const std::vector<int64_t>& keys, int64_t cap) {
    std::vector<int64_t> lru;
    CacheStats st{0, 0, 0, -1};
    for (int64_t k : keys) {
        auto it = std::find(lru.begin(), lru.end(), k);
        if (it != lru.end()) {
            st.hits++;
            lru.erase(it);
            lru.push_back(k);
        } else {
            st.misses++;
            if (static_cast<int64_t>(lru.size()) >= cap && cap > 0) {
                st.last_evicted = lru.front();
                lru.erase(lru.begin());
                st.evictions++;
            }
            if (cap > 0) lru.push_back(k);
        }
    }
    return st;
}
#endif
"""
    c2_score = """#ifndef CACHE_SCORE_HPP
#define CACHE_SCORE_HPP
#include "include/cache_types.hpp"
#include <vector>
inline std::vector<int64_t> score_cache(const CacheStats& st, int64_t miss_penalty) {
    int64_t total = st.hits + st.misses;
    int64_t hit_pct = total > 0 ? (st.hits * 100) / total : 0;
    int64_t latency_units = st.hits * 2 + st.misses * miss_penalty;
    return {st.hits, st.misses, st.evictions, st.last_evicted, hit_pct, latency_units};
}
#endif
"""
    c2_main = """#include <vector>
#include <cstdint>
#include "include/cache_types.hpp"
#include "include/cache_sim.hpp"
#include "include/cache_score.hpp"
#include "include/quota.hpp"

std::vector<int64_t> eval_cache_trace(std::vector<int64_t> keys, int64_t cap, int64_t miss_penalty) {
    auto st = simulate_lru(keys, cap);
    return score_cache(st, miss_penalty);
}
"""
    files_c2 = {
        **aux2,
        "src/main.cpp": c2_main,
        "include/cache_types.hpp": c2_types,
        "include/cache_sim.hpp": c2_sim,
        "include/cache_score.hpp": c2_score,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("cache-cap", [[1, 2, 3, 1, 4, 2, 5, 1], 3, 25], [[1, 2, 3, 1, 4, 2, 5, 1], 4, 25]),
        ("cache-pattern", [[7, 8, 7, 9, 8, 10, 7], 2, 20], [[7, 8, 9, 7, 8, 10, 7], 2, 20]),
    ], start=3):
        pair_id = f"wave16-long-cpp-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"cpp-w16-long-cache-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-cpp-cache-sim",
                "language": "cpp",
                "entry": "eval_cache_trace",
                "entryFile": "src/main.cpp",
                "files": files_c2,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="simulate_lru",
                outline_paths=["include/cache_types.hpp", "include/cache_sim.hpp", "include/cache_score.hpp"],
                phase1_paths=["include/cache_types.hpp", "include/cache_sim.hpp"],
                phase2_paths=["include/cache_score.hpp"],
                phase1_summary="Simulated LRU eviction sequence tracking hits, misses, evictions, and last_evicted key.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    return rows


# =============================================================================
# 4. ZIG Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 13 files each)
# =============================================================================
def build_zig_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Rate Limiter Token Bucket Engine
    aux1 = _gen_domain_aux_modules("zig", "limiter", 14)
    z1_types = """pub const BucketState = struct {
    tokens: i64,
    accepted: i64,
    rejected: i64,
    peak_debt: i64,
};
"""
    z1_sim = """const types = @import("types.zig");

pub fn runEvents(costs: []const i64, cap: i64, refill: i64) types.BucketState {
    var st = types.BucketState{ .tokens = cap, .accepted = 0, .rejected = 0, .peak_debt = 0 };
    for (costs) |c| {
        if (c < 0) {
            st.tokens = @min(cap, st.tokens + refill);
            continue;
        }
        if (st.tokens >= c) {
            st.tokens -= c;
            st.accepted += 1;
        } else {
            const debt = c - st.tokens;
            if (debt > st.peak_debt) st.peak_debt = debt;
            st.rejected += 1;
        }
    }
    return st;
}
"""
    z1_report = """const types = @import("types.zig");

pub fn summarize(st: types.BucketState, sla_reject_max: i64) i64 {
    const sla_ok: i64 = if (st.rejected <= sla_reject_max) 1 else 0;
    return st.accepted * 10000 + st.rejected * 1000 + st.tokens * 10 + sla_ok;
}
"""
    z1_main = """const sim = @import("sim.zig");
const report = @import("report.zig");

pub fn evalLimiter(costs: []const i64, cap: i64, refill: i64, sla_reject_max: i64) i64 {
    const st = sim.runEvents(costs, cap, refill);
    return report.summarize(st, sla_reject_max);
}
"""
    files_z1 = {
        **aux1,
        "src/main.zig": z1_main,
        "src/types.zig": z1_types,
        "src/sim.zig": z1_sim,
        "src/report.zig": z1_report,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("zig-bucket-refill", [[4, 5, -1, 6, 3, 4], 10, 5, 1], [[4, 5, -1, 6, 3, 4], 10, 2, 1]),
        ("zig-bucket-sla", [[3, 3, 3, 3, -1, 2], 8, 4, 2], [[3, 3, 3, 3, -1, 2], 8, 4, 0]),
    ], start=1):
        pair_id = f"wave16-long-zig-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"zig-w16-long-limiter-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-zig-rate-limiter",
                "language": "zig",
                "entry": "evalLimiter",
                "entryFile": "src/main.zig",
                "files": files_z1,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="runEvents",
                outline_paths=["src/types.zig", "src/sim.zig", "src/report.zig"],
                phase1_paths=["src/types.zig", "src/sim.zig"],
                phase2_paths=["src/report.zig"],
                phase1_summary="Simulated token bucket refills (cost<0) and admissions/rejections tracking remaining tokens.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    # Family 2: Binary Sensor Framing & Integrity Verifier
    aux2 = _gen_domain_aux_modules("zig", "frame", 14)
    z2_types = """pub const FrameSummary = struct {
    valid_frames: i64,
    bad_frames: i64,
    payload_sum: i64,
};
"""
    z2_parser = """const types = @import("types.zig");

pub fn parseFrames(stream: []const i64, magic: i64) types.FrameSummary {
    var i: usize = 0;
    var res = types.FrameSummary{ .valid_frames = 0, .bad_frames = 0, .payload_sum = 0 };
    while (i + 2 < stream.len) {
        if (stream[i] != magic) {
            res.bad_frames += 1;
            i += 1;
            continue;
        }
        const plen_i64 = stream[i + 1];
        if (plen_i64 <= 0 or i + 2 + @as(usize, @intCast(plen_i64)) >= stream.len) {
            res.bad_frames += 1;
            break;
        }
        const plen: usize = @intCast(plen_i64);
        var sum: i64 = 0;
        var k: usize = 0;
        while (k < plen) : (k += 1) {
            sum += stream[i + 2 + k];
        }
        const expected_csum = @rem(sum, 97);
        const actual_csum = stream[i + 2 + plen];
        if (expected_csum == actual_csum) {
            res.valid_frames += 1;
            res.payload_sum += sum;
        } else {
            res.bad_frames += 1;
        }
        i += 3 + plen;
    }
    return res;
}
"""
    z2_verdict = """const types = @import("types.zig");

pub fn scoreFrames(fs: types.FrameSummary, weight: i64) i64 {
    return fs.payload_sum * weight + fs.valid_frames * 100 - fs.bad_frames * 25;
}
"""
    z2_main = """const parser = @import("parser.zig");
const verdict = @import("verdict.zig");

pub fn verifyStream(stream: []const i64, magic: i64, weight: i64) i64 {
    const fs = parser.parseFrames(stream, magic);
    return verdict.scoreFrames(fs, weight);
}
"""
    files_z2 = {
        **aux2,
        "src/main.zig": z2_main,
        "src/types.zig": z2_types,
        "src/parser.zig": z2_parser,
        "src/verdict.zig": z2_verdict,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("zig-frame-csum", [[99, 3, 10, 20, 30, 60, 99, 2, 50, 55, 8], 99, 2], [[99, 3, 10, 20, 30, 61, 99, 2, 50, 55, 8], 99, 2]),
        ("zig-frame-magic", [[77, 2, 15, 25, 40, 77, 2, 10, 12, 22], 77, 3], [[77, 2, 15, 25, 40, 88, 2, 10, 12, 22], 77, 3]),
    ], start=3):
        pair_id = f"wave16-long-zig-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"zig-w16-long-frame-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-zig-frame-verifier",
                "language": "zig",
                "entry": "verifyStream",
                "entryFile": "src/main.zig",
                "files": files_z2,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="parseFrames",
                outline_paths=["src/types.zig", "src/parser.zig", "src/verdict.zig"],
                phase1_paths=["src/types.zig", "src/parser.zig"],
                phase2_paths=["src/verdict.zig"],
                phase1_summary="Decoded framed records checking magic header and mod-97 payload checksum.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    return rows


# =============================================================================
# 5. HASKELL Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 13 files each)
# =============================================================================
def build_haskell_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Portfolio Rebalancer & Tax-Loss Harvester
    aux1 = _gen_domain_aux_modules("haskell", "portfolio", 14)
    h1_types = """module PortTypes where

data Holding = Holding
  { hSym :: String
  , hQty :: Int
  , hCost :: Int
  , hPrice :: Int
  } deriving (Eq, Show)

data PortAgg = PortAgg
  { paMarketVal :: Int
  , paGain :: Int
  , paLoss :: Int
  } deriving (Eq, Show)
"""
    h1_agg = """module PortAgg where
import Data.List (foldl')
import PortTypes (Holding(..), PortAgg(..))

aggregatePortfolio :: [Holding] -> PortAgg
aggregatePortfolio = foldl' step (PortAgg 0 0 0)
  where
    step acc h =
      let mv = hQty h * hPrice h
          pnl = hQty h * (hPrice h - hCost h)
      in if pnl >= 0
           then acc { paMarketVal = paMarketVal acc + mv, paGain = paGain acc + pnl }
           else acc { paMarketVal = paMarketVal acc + mv, paLoss = paLoss acc + (-pnl) }
"""
    h1_tax = """module PortTax where
import PortTypes (PortAgg(..))

computeTaxReport :: PortAgg -> Int -> (Int, Int, Int)
computeTaxReport agg taxPct =
  let netGain = max 0 (paGain agg - paLoss agg)
      taxDue = (netGain * taxPct) `div` 100
      afterTaxVal = paMarketVal agg - taxDue
  in (afterTaxVal, netGain, taxDue)
"""
    h1_main = """module Solution where
import PortTypes (Holding(..))
import PortAgg (aggregatePortfolio)
import PortTax (computeTaxReport)

rebalanceReport :: [(String, Int, Int, Int)] -> Int -> (Int, Int, Int)
rebalanceReport raw taxPct =
  let hs = [Holding s q c p | (s, q, c, p) <- raw]
      agg = aggregatePortfolio hs
  in computeTaxReport agg taxPct
"""
    # Use 3-tuples or JVal-safe format (String, Int, Int) -> split price list, since FromJson supports 2-tuple & 3-tuple!
    h1_main = """module Solution where
import PortTypes (Holding(..))
import PortAgg (aggregatePortfolio)
import PortTax (computeTaxReport)

rebalanceReport :: [(String, Int, Int)] -> [Int] -> Int -> (Int, Int, Int)
rebalanceReport holdings prices taxPct =
  let hs = [Holding s q c p | ((s, q, c), p) <- zip holdings prices]
      agg = aggregatePortfolio hs
  in computeTaxReport agg taxPct
"""
    files_h1 = {
        **aux1,
        "src/Solution.hs": h1_main,
        "src/PortTypes.hs": h1_types,
        "src/PortAgg.hs": h1_agg,
        "src/PortTax.hs": h1_tax,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("hs-port-harvest", [[["AAPL", 10, 100], ["BOND", 5, 200], ["TECH", 4, 150]], [140, 170, 180], 20], [[["AAPL", 10, 100], ["BOND", 5, 200], ["TECH", 4, 150]], [140, 210, 180], 20]),
        ("hs-port-taxpct", [[["X", 8, 50], ["Y", 6, 90]], [80, 70], 15], [[["X", 8, 50], ["Y", 6, 90]], [80, 70], 30]),
    ], start=1):
        pair_id = f"wave16-long-haskell-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"haskell-w16-long-port-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-haskell-portfolio",
                "language": "haskell",
                "entry": "rebalanceReport",
                "entryFile": "src/Solution.hs",
                "files": files_h1,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="aggregatePortfolio",
                outline_paths=["src/PortTypes.hs", "src/PortAgg.hs", "src/PortTax.hs"],
                phase1_paths=["src/PortTypes.hs", "src/PortAgg.hs"],
                phase2_paths=["src/PortTax.hs"],
                phase1_summary="Zipped holdings with current prices and aggregated total market value, realized gains, and harvestable losses.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    # Family 2: Dependency Graph Release Planner
    aux2 = _gen_domain_aux_modules("haskell", "release", 14)
    h2_graph = """module DepGraph where
import Data.List (foldl')
import qualified Data.Map.Strict as M
import qualified Data.Set as S

type Adj = M.Map String [String]

buildGraph :: [(String, String)] -> Adj
buildGraph = foldl' (\\m (u, v) -> M.insertWith (++) u [v] m) M.empty

reachable :: Adj -> String -> S.Set String
reachable adj start = go [start] (S.singleton start)
  where
    go [] vis = vis
    go (u:q) vis =
      let nbs = [v | v <- M.findWithDefault [] u adj, not (S.member v vis)]
          vis' = foldl' (flip S.insert) vis nbs
      in go (q ++ nbs) vis'
"""
    h2_impact = """module ImpactCalc where
import qualified Data.Map.Strict as M
import qualified Data.Set as S

impactScore :: M.Map String Int -> S.Set String -> (Int, Int, [String])
impactScore weights affected =
  let ordered = S.toAscList affected
      totalW = sum [M.findWithDefault 1 s weights | s <- ordered]
  in (S.size affected, totalW, ordered)
"""
    h2_main = """module Solution where
import qualified Data.Map.Strict as M
import DepGraph (buildGraph, reachable)
import ImpactCalc (impactScore)

planReleaseImpact :: [(String, String)] -> M.Map String Int -> String -> (Int, Int, [String])
planReleaseImpact edges weights rootPkg =
  let adj = buildGraph edges
      aff = reachable adj rootPkg
  in impactScore weights aff
"""
    files_h2 = {
        **aux2,
        "src/Solution.hs": h2_main,
        "src/DepGraph.hs": h2_graph,
        "src/ImpactCalc.hs": h2_impact,
    }
    edges_rel = [["core", "auth"], ["core", "net"], ["auth", "api"], ["net", "api"], ["api", "web"], ["cli", "net"]]
    weights_rel = {"core": 10, "auth": 7, "net": 5, "api": 8, "web": 4, "cli": 3}
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("hs-rel-root", [edges_rel, weights_rel, "auth"], [edges_rel, weights_rel, "cli"]),
        ("hs-rel-edge", [edges_rel, weights_rel, "core"], [[["core", "auth"], ["auth", "api"], ["api", "web"]], weights_rel, "core"]),
    ], start=3):
        pair_id = f"wave16-long-haskell-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"haskell-w16-long-release-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-haskell-release-impact",
                "language": "haskell",
                "entry": "planReleaseImpact",
                "entryFile": "src/Solution.hs",
                "files": files_h2,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="reachable",
                outline_paths=["src/DepGraph.hs", "src/ImpactCalc.hs"],
                phase1_paths=["src/DepGraph.hs"],
                phase2_paths=["src/ImpactCalc.hs"],
                phase1_summary="Built directed dependency adjacency map and computed transitive reachable package set from rootPkg.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    return rows


# =============================================================================
# 6. TYPED RACKET Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 13 files each)
# =============================================================================
def build_racket_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Typed Racket Feature-Flag Rollout Evaluator
    aux1 = _gen_domain_aux_modules("racket", "flags", 14)
    r1_types = """#lang typed/racket
(provide (struct-out UserCtx) (struct-out FlagRule))
(struct UserCtx ([uid : Integer] [plan : String] [beta : Boolean]) #:transparent)
(struct FlagRule ([min-mod : Integer] [plan-req : String] [beta-override : Boolean] [weight : Integer]) #:transparent)
"""
    r1_eval = """#lang typed/racket
(require "flag-types.rkt")
(provide eval-rule)

(: eval-rule (-> UserCtx FlagRule Integer))
(define (eval-rule u rule)
  (define bucket (modulo (UserCtx-uid u) 10))
  (define plan-ok (or (string=? (FlagRule-plan-req rule) "*")
                      (string=? (FlagRule-plan-req rule) (UserCtx-plan u))))
  (define beta-hit (and (FlagRule-beta-override rule) (UserCtx-beta u)))
  (if (or beta-hit (and plan-ok (>= bucket (FlagRule-min-mod rule))))
      (FlagRule-weight rule)
      0))
"""
    r1_agg = """#lang typed/racket
(require "flag-types.rkt" "flag-eval.rkt")
(provide rollup-flags)

(: rollup-flags (-> UserCtx (Listof FlagRule) Integer (Listof Any)))
(define (rollup-flags u rules threshold)
  (define score : Integer
    (for/fold ([acc : Integer 0]) ([r (in-list rules)])
      (+ acc (eval-rule u r))))
  (define tier : String
    (cond
      [(>= score (+ threshold 40)) "FULL"]
      [(>= score threshold) "CANARY"]
      [else "CONTROL"]))
  (list tier score))
"""
    r1_main = """#lang typed/racket
(require "flag-types.rkt" "flag-agg.rkt")
(provide evaluate-rollout)

(: evaluate-rollout (-> Integer String Boolean Integer (Listof Any)))
(define (evaluate-rollout uid plan beta threshold)
  (define u (UserCtx uid plan beta))
  (define rules : (Listof FlagRule)
    (list (FlagRule 4 "pro" #t 50)
          (FlagRule 6 "*" #f 35)
          (FlagRule 2 "enterprise" #t 60)
          (FlagRule 0 "*" #f 15)))
  (rollup-flags u rules threshold))
"""
    files_r1 = {
        **aux1,
        "src/main.rkt": r1_main,
        "src/flag-types.rkt": r1_types,
        "src/flag-eval.rkt": r1_eval,
        "src/flag-agg.rkt": r1_agg,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("rkt-flag-beta", [13, "free", False, 50], [13, "free", True, 50]),
        ("rkt-flag-plan", [27, "pro", False, 70], [27, "enterprise", False, 70]),
    ], start=1):
        pair_id = f"wave16-long-racket-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"racket-w16-long-flags-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-racket-feature-flags",
                "language": "racket",
                "entry": "evaluate-rollout",
                "entryFile": "src/main.rkt",
                "files": files_r1,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="eval-rule",
                outline_paths=["src/flag-types.rkt", "src/flag-eval.rkt", "src/flag-agg.rkt"],
                phase1_paths=["src/flag-types.rkt", "src/flag-eval.rkt"],
                phase2_paths=["src/flag-agg.rkt"],
                phase1_summary="Evaluated each FlagRule against user bucket (uid mod 10), plan requirement, and beta override.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    # Family 2: Typed Racket AST Cost & Optimization Pass
    aux2 = _gen_domain_aux_modules("racket", "compiler", 14)
    r2_ast = """#lang typed/racket
(provide (struct-out Num) (struct-out Var) (struct-out Bin) Expr)
(struct Num ([n : Integer]) #:transparent)
(struct Var ([name : String]) #:transparent)
(struct Bin ([op : String] [l : Expr] [r : Expr]) #:transparent)
(define-type Expr (U Num Var Bin))
"""
    r2_opt = """#lang typed/racket
(require "ast-nodes.rkt")
(provide fold-consts)

(: fold-consts (-> Expr Expr))
(define (fold-consts e)
  (match e
    [(Bin op l r)
     (define fl (fold-consts l))
     (define fr (fold-consts r))
     (match* (op fl fr)
       [("+" (Num a) (Num b)) (Num (+ a b))]
       [("*" (Num a) (Num b)) (Num (* a b))]
       [("*" (Num 0) _) (Num 0)]
       [("*" _ (Num 0)) (Num 0)]
       [("+" (Num 0) x) x]
       [("+" x (Num 0)) x]
       [(_ _ _) (Bin op fl fr)])]
    [_ e]))
"""
    r2_cost = """#lang typed/racket
(require "ast-nodes.rkt")
(provide ast-cost eval-with-x)

(: ast-cost (-> Expr Integer))
(define (ast-cost e)
  (match e
    [(Num _) 1]
    [(Var _) 2]
    [(Bin op l r) (+ (if (string=? op "*") 5 2) (ast-cost l) (ast-cost r))]))

(: eval-with-x (-> Expr Integer Integer))
(define (eval-with-x e xval)
  (match e
    [(Num n) n]
    [(Var _) xval]
    [(Bin op l r)
     (define lv (eval-with-x l xval))
     (define rv (eval-with-x r xval))
     (if (string=? op "*") (* lv rv) (+ lv rv))]))
"""
    r2_main = """#lang typed/racket
(require "ast-nodes.rkt" "const-fold.rkt" "cost-eval.rkt")
(provide compile-and-score)

(: compile-and-score (-> Integer Integer Integer (Listof Integer)))
(define (compile-and-score k1 k2 xval)
  (define raw : Expr
    (Bin "+"
         (Bin "*" (Var "x") (Bin "+" (Num k1) (Num k2)))
         (Bin "*" (Num k1) (Num 4))))
  (define opt (fold-consts raw))
  (list (ast-cost raw) (ast-cost opt) (eval-with-x opt xval)))
"""
    files_r2 = {
        **aux2,
        "src/main.rkt": r2_main,
        "src/ast-nodes.rkt": r2_ast,
        "src/const-fold.rkt": r2_opt,
        "src/cost-eval.rkt": r2_cost,
    }
    for pair_idx, (pid_slug, a_args, b_args) in enumerate([
        ("rkt-ast-zero", [3, -3, 7], [3, 2, 7]),
        ("rkt-ast-xval", [0, 5, 4], [2, 5, 4]),
    ], start=3):
        pair_id = f"wave16-long-racket-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, args in (("base", "a", a_args), ("counterfactual", "b", b_args)):
            spec = {
                "id": f"racket-w16-long-compiler-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-racket-ast-optimizer",
                "language": "racket",
                "entry": "compile-and-score",
                "entryFile": "src/main.rkt",
                "files": files_r2,
                "args": args,
                "enableHandover": True,
                "enableCodeSearch": True,
                "tier": 5,
                "metadata": {"pairId": pair_id, "pairRole": role, "track": "wave16-long-polyglot"},
            }
            row = _build_handover_multilang_row(
                spec,
                search_query="fold-consts",
                outline_paths=["src/ast-nodes.rkt", "src/const-fold.rkt", "src/cost-eval.rkt"],
                phase1_paths=["src/ast-nodes.rkt", "src/const-fold.rkt"],
                phase2_paths=["src/cost-eval.rkt"],
                phase1_summary="Constructed Expr AST and ran recursive constant-folding & zero/identity algebraic simplification.",
            )
            rows.append(row)
            pair_out.append(row)
        assert _json_compact(pair_out[0]["task"]["expectedOutcome"]) != _json_compact(pair_out[1]["task"]["expectedOutcome"])

    return rows


# =============================================================================
# 7. SQL Long-Context Multi-File Repos (8 tasks, 2 families, 4 pairs, 12 files each)
# =============================================================================
def _sql_aux_files(domain: str) -> dict[str, str]:
    files: dict[str, str] = {}
    mods = [
        ("migrations/001_audit_events.sql", "audit_events", "event_id INTEGER PRIMARY KEY, actor TEXT NOT NULL, action TEXT NOT NULL, created_day INTEGER NOT NULL"),
        ("migrations/002_region_tiers.sql", "region_tiers", "region_code TEXT PRIMARY KEY, tier_rank INTEGER NOT NULL, tax_bps INTEGER NOT NULL, sla_hours INTEGER NOT NULL"),
        ("migrations/003_feature_flags.sql", "feature_flags", "flag_key TEXT PRIMARY KEY, rollout_pct INTEGER NOT NULL, owner_team TEXT NOT NULL, active INTEGER NOT NULL"),
        ("migrations/004_alert_rules.sql", "alert_rules", "rule_id INTEGER PRIMARY KEY, metric_name TEXT NOT NULL, warn_limit INTEGER NOT NULL, crit_limit INTEGER NOT NULL"),
        ("migrations/005_archive_runs.sql", "archive_runs", "run_id INTEGER PRIMARY KEY, partition_tag TEXT NOT NULL, row_total INTEGER NOT NULL, status TEXT NOT NULL"),
        ("migrations/006_quota_buckets.sql", "quota_buckets", "bucket_id INTEGER PRIMARY KEY, tenant_key TEXT NOT NULL, limit_cnt INTEGER NOT NULL, used_cnt INTEGER NOT NULL"),
        ("migrations/007_webhook_hooks.sql", "webhook_hooks", "hook_id INTEGER PRIMARY KEY, endpoint_url TEXT NOT NULL, retry_max INTEGER NOT NULL, enabled INTEGER NOT NULL"),
        ("migrations/008_sla_breaches.sql", "sla_breaches", "breach_id INTEGER PRIMARY KEY, service_name TEXT NOT NULL, delay_ms INTEGER NOT NULL, resolved INTEGER NOT NULL"),
        ("migrations/009_rate_cards.sql", "rate_cards", "card_id INTEGER PRIMARY KEY, plan_code TEXT NOT NULL, unit_cents INTEGER NOT NULL, min_units INTEGER NOT NULL"),
        ("migrations/010_job_checkpoints.sql", "job_checkpoints", "job_id INTEGER PRIMARY KEY, cursor_pos INTEGER NOT NULL, updated_day INTEGER NOT NULL, state TEXT NOT NULL"),
        ("views/v_region_summary.sql", "v_region_summary", None),
        ("views/v_flag_rollout.sql", "v_flag_rollout", None),
        ("docs/schema_notes.sql", None, None),
    ]
    for path, name, cols in mods:
        if cols is not None:
            files[path] = (
                f"-- Domain {domain}: migration for {name}\n"
                f"CREATE TABLE {name} (\n  {cols}\n);\n"
                f"CREATE INDEX idx_{name}_main ON {name}({cols.split()[0]});\n"
                f"-- Retention policy: keep 90 logical days in hot partition.\n"
                f"-- Backfill notes: populated via nightly deterministic ETL job for {domain}.\n"
                f"-- Integrity: verified via row-count and monotonic key checks before promotion.\n"
                f"-- Analytical consumers read via read-replica snapshot isolation.\n"
                + "\n".join(f"-- check_{i:02d}: deterministic constraint documentation for {domain}.{name} shard {i}" for i in range(1, 14))
                + "\n"
            )
        elif name == "v_region_summary":
            files[path] = (
                f"-- Analytical view for {domain} regional tier rollups\n"
                "CREATE VIEW v_region_summary AS\n"
                "SELECT region_code, tier_rank, tax_bps, sla_hours,\n"
                "       CASE WHEN tier_rank <= 2 THEN 'priority' ELSE 'standard' END AS sla_class\n"
                "FROM region_tiers;\n"
                + "\n".join(f"-- view_doc_{i:02d}: regional SLA classification notes for {domain}" for i in range(1, 16))
                + "\n"
            )
        elif name == "v_flag_rollout":
            files[path] = (
                f"-- Operational view for {domain} active feature flags\n"
                "CREATE VIEW v_flag_rollout AS\n"
                "SELECT flag_key, owner_team, rollout_pct\n"
                "FROM feature_flags\n"
                "WHERE active = 1 AND rollout_pct > 0;\n"
                + "\n".join(f"-- flag_doc_{i:02d}: rollout governance policy for {domain}" for i in range(1, 16))
                + "\n"
            )
        else:
            files[path] = (
                f"-- Architecture & indexing notes for {domain} SQL repository\n"
                + "\n".join(f"-- note_{i:02d}: use covering indexes and materialized view specs for {domain} queries." for i in range(1, 24))
                + "\n"
            )
    return files


def build_sql_long_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # Family 1: Multi-File SaaS Billing Analytics (12 .sql files, ~18KB)
    aux1 = _sql_aux_files("saas_billing")
    ddl_accounts = (
        "-- Core accounts table\n"
        "CREATE TABLE accounts (\n"
        "  acct_id INTEGER PRIMARY KEY,\n"
        "  org TEXT NOT NULL,\n"
        "  plan TEXT NOT NULL,\n"
        "  active INTEGER NOT NULL\n"
        ");\n"
        "CREATE INDEX idx_accounts_plan ON accounts(plan);\n"
    )
    ddl_invoices = (
        "-- Monthly invoices table\n"
        "CREATE TABLE invoices (\n"
        "  inv_id INTEGER PRIMARY KEY,\n"
        "  acct_id INTEGER NOT NULL REFERENCES accounts(acct_id),\n"
        "  month_num INTEGER NOT NULL,\n"
        "  amount_cents INTEGER NOT NULL,\n"
        "  status TEXT NOT NULL\n"
        ");\n"
        "CREATE INDEX idx_invoices_status ON invoices(status);\n"
        "CREATE INDEX idx_invoices_acct ON invoices(acct_id);\n"
    )
    view_paid = (
        "-- Paid revenue view\n"
        "CREATE VIEW v_paid_invoices AS\n"
        "SELECT i.acct_id, a.org, a.plan, i.month_num, i.amount_cents\n"
        "FROM invoices i\n"
        "JOIN accounts a ON a.acct_id = i.acct_id\n"
        "WHERE i.status = 'paid' AND a.active = 1;\n"
    )
    schema_1 = ddl_accounts + "\n" + ddl_invoices + "\n" + view_paid
    init_tables_1 = {
        "accounts": {
            "columns": ["acct_id", "org", "plan", "active"],
            "rows": [
                [1, "acme", "pro", 1],
                [2, "globex", "enterprise", 1],
                [3, "initech", "pro", 0],
                [4, "umbrella", "enterprise", 1],
                [5, "stark", "starter", 1],
            ],
        },
        "invoices": {
            "columns": ["inv_id", "acct_id", "month_num", "amount_cents", "status"],
            "rows": [
                [101, 1, 1, 5000, "paid"],
                [102, 1, 2, 7000, "paid"],
                [103, 2, 1, 15000, "paid"],
                [104, 2, 2, 18000, "void"],
                [105, 3, 1, 9000, "paid"],
                [106, 4, 1, 12000, "paid"],
                [107, 4, 2, 14000, "paid"],
                [108, 5, 1, 2000, "paid"],
            ],
        },
    }
    for pair_idx, (pid_slug, q_a, q_b) in enumerate([
        (
            "sql-plan-filter",
            "SELECT plan, COUNT(*) AS inv_cnt, SUM(amount_cents) AS rev FROM v_paid_invoices GROUP BY plan HAVING SUM(amount_cents) >= 10000 ORDER BY rev DESC, plan ASC;",
            "SELECT plan, COUNT(*) AS inv_cnt, SUM(amount_cents) AS rev FROM v_paid_invoices WHERE month_num = 1 GROUP BY plan HAVING SUM(amount_cents) >= 5000 ORDER BY rev DESC, plan ASC;",
        ),
        (
            "sql-org-rank",
            "SELECT org, SUM(amount_cents) AS total_rev FROM v_paid_invoices GROUP BY org ORDER BY total_rev DESC, org ASC LIMIT 2;",
            "SELECT org, SUM(amount_cents) AS total_rev FROM v_paid_invoices WHERE plan = 'enterprise' GROUP BY org ORDER BY total_rev DESC, org ASC;",
        ),
    ], start=1):
        pair_id = f"wave16-long-sql-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, query in (("base", "a", q_a), ("counterfactual", "b", q_b)):
            entry_sql = (
                "-- @include schema/accounts.sql\n"
                "-- @include schema/invoices.sql\n"
                "-- @include views/v_paid_invoices.sql\n"
                + query + "\n"
            )
            files_s1 = {
                **aux1,
                "queries/report.sql": entry_sql,
                "schema/accounts.sql": ddl_accounts,
                "schema/invoices.sql": ddl_invoices,
                "views/v_paid_invoices.sql": view_paid,
            }
            spec = {
                "id": f"sql-w16-long-billing-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-sql-billing-repo",
                "language": "sql",
                "sqlMode": "ondemand",
                "worldMode": "readonly",
                "schema": schema_1,
                "initialTables": init_tables_1,
                "query": query,
                "files": files_s1,
                "entryFile": "queries/report.sql",
                "enableCodeSearch": True,
                "teacherToolBatches": [
                    [
                        {"operation": "code.list", "arguments": [{"limit": 40}]},
                        {"operation": "code.search", "arguments": [{"query": "v_paid_invoices", "max_results": 8}]},
                    ],
                    [
                        {"operation": "code.load", "arguments": [{"path": "views/v_paid_invoices.sql", "mode": "file"}]},
                        {"operation": "code.load", "arguments": [{"path": "schema/accounts.sql", "mode": "outline"}]},
                        {"operation": "code.load", "arguments": [{"path": "schema/invoices.sql", "mode": "outline"}]},
                    ],
                    [
                        {"operation": "db.scan_table", "arguments": ["accounts", 0, 20]},
                        {"operation": "db.index_lookup", "arguments": ["invoices", "idx_invoices_status", {"status": "paid"}]},
                    ],
                ],
                "tier": 5,
                "features": ["sql", "multifile", "ondemand", "long-context-polyglot", "wave16"],
                "metadata": {
                    "pairId": pair_id,
                    "pairRole": role,
                    "track": "wave16-long-polyglot",
                    "codebaseBytes": sum(len(v.encode("utf-8")) for v in files_s1.values()),
                    "fileCount": len(files_s1),
                    "longContextPolyglot": True,
                },
            }
            ex = export_sql_example(spec, trace_format="compact", reasoning_channel="thinking")
            ex["split"] = "train"
            ex["split_component"] = f"wave16:long-polyglot:sql:{spec['family']}"
            ex["taskHash"] = _sha256(_json_compact(ex["task"]))
            rows.append(ex)
            pair_out.append(ex)
        assert _json_compact(pair_out[0]["messages"][-1]) != _json_compact(pair_out[1]["messages"][-1])

    # Family 2: Multi-File Supply-Chain Inventory & Warehouse Views (12 .sql files, ~18KB)
    aux2 = _sql_aux_files("supply_chain")
    ddl_wh = (
        "-- Warehouses catalog\n"
        "CREATE TABLE warehouses (\n"
        "  wh_id INTEGER PRIMARY KEY,\n"
        "  region TEXT NOT NULL,\n"
        "  priority INTEGER NOT NULL\n"
        ");\n"
        "CREATE INDEX idx_wh_region ON warehouses(region);\n"
    )
    ddl_stock = (
        "-- SKU stock levels per warehouse\n"
        "CREATE TABLE stock (\n"
        "  stock_id INTEGER PRIMARY KEY,\n"
        "  wh_id INTEGER NOT NULL REFERENCES warehouses(wh_id),\n"
        "  sku TEXT NOT NULL,\n"
        "  on_hand INTEGER NOT NULL,\n"
        "  reserved INTEGER NOT NULL\n"
        ");\n"
        "CREATE INDEX idx_stock_sku ON stock(sku);\n"
        "CREATE INDEX idx_stock_wh ON stock(wh_id);\n"
    )
    view_avail = (
        "-- Net available inventory per warehouse and SKU\n"
        "CREATE VIEW v_net_stock AS\n"
        "SELECT s.sku, w.region, w.priority, (s.on_hand - s.reserved) AS avail\n"
        "FROM stock s\n"
        "JOIN warehouses w ON w.wh_id = s.wh_id\n"
        "WHERE (s.on_hand - s.reserved) > 0;\n"
    )
    schema_2 = ddl_wh + "\n" + ddl_stock + "\n" + view_avail
    init_tables_2 = {
        "warehouses": {
            "columns": ["wh_id", "region", "priority"],
            "rows": [
                [1, "us-east", 1],
                [2, "us-west", 2],
                [3, "eu-central", 1],
                [4, "ap-south", 3],
            ],
        },
        "stock": {
            "columns": ["stock_id", "wh_id", "sku", "on_hand", "reserved"],
            "rows": [
                [1, 1, "GPU-1", 25, 10],
                [2, 2, "GPU-1", 12, 12],
                [3, 3, "GPU-1", 18, 3],
                [4, 1, "SSD-2", 40, 5],
                [5, 3, "SSD-2", 10, 8],
                [6, 4, "SSD-2", 20, 4],
                [7, 2, "NIC-3", 15, 5],
            ],
        },
    }
    for pair_idx, (pid_slug, q_a, q_b) in enumerate([
        (
            "sql-stock-sku",
            "SELECT sku, SUM(avail) AS total_avail, COUNT(*) AS wh_cnt FROM v_net_stock GROUP BY sku ORDER BY total_avail DESC, sku ASC;",
            "SELECT sku, SUM(avail) AS total_avail, COUNT(*) AS wh_cnt FROM v_net_stock WHERE priority <= 2 GROUP BY sku ORDER BY total_avail DESC, sku ASC;",
        ),
        (
            "sql-stock-region",
            "SELECT region, SUM(avail) AS region_avail FROM v_net_stock GROUP BY region HAVING SUM(avail) >= 15 ORDER BY region_avail DESC, region ASC;",
            "SELECT region, SUM(avail) AS region_avail FROM v_net_stock WHERE sku = 'GPU-1' GROUP BY region ORDER BY region_avail DESC, region ASC;",
        ),
    ], start=3):
        pair_id = f"wave16-long-sql-pair:{pid_slug}:{pair_idx:03d}"
        pair_out = []
        for role, suffix, query in (("base", "a", q_a), ("counterfactual", "b", q_b)):
            entry_sql = (
                "-- @include schema/warehouses.sql\n"
                "-- @include schema/stock.sql\n"
                "-- @include views/v_net_stock.sql\n"
                + query + "\n"
            )
            files_s2 = {
                **aux2,
                "queries/inventory_report.sql": entry_sql,
                "schema/warehouses.sql": ddl_wh,
                "schema/stock.sql": ddl_stock,
                "views/v_net_stock.sql": view_avail,
            }
            spec = {
                "id": f"sql-w16-long-inv-{pair_idx:02d}-{suffix}",
                "family": "wave16-long-sql-inventory-repo",
                "language": "sql",
                "sqlMode": "ondemand",
                "worldMode": "readonly",
                "schema": schema_2,
                "initialTables": init_tables_2,
                "query": query,
                "files": files_s2,
                "entryFile": "queries/inventory_report.sql",
                "enableCodeSearch": True,
                "teacherToolBatches": [
                    [
                        {"operation": "code.list", "arguments": [{"limit": 40}]},
                        {"operation": "code.search", "arguments": [{"query": "v_net_stock", "max_results": 8}]},
                    ],
                    [
                        {"operation": "code.load", "arguments": [{"path": "views/v_net_stock.sql", "mode": "file"}]},
                        {"operation": "code.load", "arguments": [{"path": "schema/warehouses.sql", "mode": "outline"}]},
                        {"operation": "code.load", "arguments": [{"path": "schema/stock.sql", "mode": "outline"}]},
                    ],
                    [
                        {"operation": "db.scan_table", "arguments": ["warehouses", 0, 20]},
                        {"operation": "db.scan_table", "arguments": ["stock", 0, 20]},
                    ],
                ],
                "tier": 5,
                "features": ["sql", "multifile", "ondemand", "long-context-polyglot", "wave16"],
                "metadata": {
                    "pairId": pair_id,
                    "pairRole": role,
                    "track": "wave16-long-polyglot",
                    "codebaseBytes": sum(len(v.encode("utf-8")) for v in files_s2.values()),
                    "fileCount": len(files_s2),
                    "longContextPolyglot": True,
                },
            }
            ex = export_sql_example(spec, trace_format="compact", reasoning_channel="thinking")
            ex["split"] = "train"
            ex["split_component"] = f"wave16:long-polyglot:sql:{spec['family']}"
            ex["taskHash"] = _sha256(_json_compact(ex["task"]))
            rows.append(ex)
            pair_out.append(ex)
        assert _json_compact(pair_out[0]["messages"][-1]) != _json_compact(pair_out[1]["messages"][-1])

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "long-polyglot-7lang.jsonl"

    all_rows: list[dict[str, Any]] = []
    for name, fn in [
        ("rust", build_rust_long_rows),
        ("java", build_java_long_rows),
        ("cpp", build_cpp_long_rows),
        ("zig", build_zig_long_rows),
        ("haskell", build_haskell_long_rows),
        ("racket", build_racket_long_rows),
        ("sql", build_sql_long_rows),
    ]:
        part_ckpt = args.out_dir / f".long-{name}.jsonl"
        if part_ckpt.is_file():
            part = [json.loads(ln) for ln in part_ckpt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            part = fn()
            part_ckpt.write_text("\n".join(_json_compact(r) for r in part) + "\n", encoding="utf-8")
        all_rows.extend(part)
        min_b = min((r.get("metadata") or {}).get("codebaseBytes", 0) for r in part)
        max_b = max((r.get("metadata") or {}).get("codebaseBytes", 0) for r in part)
        print(f"[wave16-long-polyglot] {name}: {len(part)} tasks (codebase bytes {min_b}..{max_b})", file=sys.stderr, flush=True)

    with out_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(_json_compact(r) + "\n")
    for name in ("rust", "java", "cpp", "zig", "haskell", "racket", "sql"):
        (args.out_dir / f".long-{name}.jsonl").unlink(missing_ok=True)

    lang_counts = Counter(r["language"] for r in all_rows)
    ho_count = sum(1 for r in all_rows if (r.get("task") or {}).get("enableHandover"))
    summary = {
        "output": str(out_path),
        "totalTasks": len(all_rows),
        "uniqueFamilies": len({r["family"] for r in all_rows}),
        "causalPairs": len({(r.get("metadata") or {}).get("pairId") for r in all_rows}),
        "handoverEnabledTasks": ho_count,
        "byLanguage": dict(sorted(lang_counts.items())),
        "minCodebaseBytes": min((r.get("metadata") or {}).get("codebaseBytes", 0) for r in all_rows),
        "maxCodebaseBytes": max((r.get("metadata") or {}).get("codebaseBytes", 0) for r in all_rows),
        "minFiles": min((r.get("metadata") or {}).get("fileCount", 0) for r in all_rows),
        "maxFiles": max((r.get("metadata") or {}).get("fileCount", 0) for r in all_rows),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
