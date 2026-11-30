#!/usr/bin/env python3
"""Wave 14 — Language #16 (Native Zig 0.14.0) Dataset Builder.

Builds 120 verified Native Zig tasks across 25 families and 60 counterfactual pairs,
covering genuine Zig idioms:
  - comptime generic types, lookup tables, @typeInfo + inline for reflection
  - error unions (!T, try, catch, errdefer), error sets, LIFO defer/errdefer ordering
  - optionals (?T, if (opt) |v|, while (it.next()) |v|, orelse)
  - tagged unions (union(enum) + switch), enums with methods & range prongs
  - std.heap.FixedBufferAllocator, ArrayListUnmanaged, sentinel slices ([:0]const u8)
  - packed structs & bitfields (@bitCast), wrapping (+%/-%/*%) vs saturating (+|/-|/*|)
  - overflow builtins (@addWithOverflow/@mulWithOverflow), @Vector SIMD ops
  - in-place mutable slice algorithms, CLI (argv/stdin/stdout/stderr/exitCode)
  - multi-file @import codebases with parallel code.load + stateful host RPC world

Strictly sequential (`workers=1`, low RAM) with 100% 2x native determinism,
100% untraced-vs-traced semantic parity, and strict counterfactual divergence checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multilang.execution import export_multilang_example  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "wave14-zig-osswasm"


def _sha256(val: Any) -> str:
    txt = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def build_zig_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    pair_seq = 0
    task_seq = 0

    def add_pair(
        family: str,
        pair_kind: str,
        a: dict[str, Any],
        b: dict[str, Any],
        *,
        tier: int = 4,
        features: list[str] | None = None,
    ) -> None:
        nonlocal pair_seq, task_seq
        pair_seq += 1
        pid = f"wave14-zig-pair:{pair_kind}:{pair_seq:03d}"
        base_feats = sorted(set(["zig", "wave14", *(features or [])]))
        for role, item in (("base", a), ("counterfactual", b)):
            task_seq += 1
            slug = family.replace("wave14-zig-", "")
            tid = item.get("id") or f"zig-w14-{slug}-{task_seq:03d}"
            meta = {
                "track": "wave14-zig",
                "language": "zig",
                "pairId": pid,
                "pairRole": role,
                "pairKind": pair_kind,
                "tier": tier,
                "features": base_feats,
                **(item.get("metadata") or {}),
            }
            spec = {
                **item,
                "id": tid,
                "family": family,
                "language": "zig",
                "tier": tier,
                "features": base_feats,
                "metadata": meta,
            }
            specs.append(spec)

    # -------------------------------------------------------------------------
    # 1. Comptime Generic RingBuffer(T, cap) (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_ring = """
const RingErr = error{ Full, Empty };

fn RingBuffer(comptime T: type, comptime cap: usize) type {
    return struct {
        const Self = @This();
        buf: [cap]T = undefined,
        head: usize = 0,
        len: usize = 0,

        pub fn push(self: *Self, val: T) RingErr!void {
            if (self.len == cap) return error.Full;
            const idx = (self.head + self.len) % cap;
            self.buf[idx] = val;
            self.len += 1;
        }

        pub fn pop(self: *Self) RingErr!T {
            if (self.len == 0) return error.Empty;
            const val = self.buf[self.head];
            self.head = (self.head + 1) % cap;
            self.len -= 1;
            return val;
        }
    };
}

pub fn run(ops: []const i64) RingErr!i64 {
    var rb = RingBuffer(i64, 3){};
    var acc: i64 = 0;
    for (ops) |op| {
        if (op >= 0) {
            try rb.push(op);
        } else {
            const v = try rb.pop();
            acc = acc * 10 + v;
        }
    }
    return acc * 100 + @as(i64, @intCast(rb.len));
}
""".strip()
    add_pair(
        "wave14-zig-comptime-generic-ring", "wraparound-vs-overflow",
        {"entry": "run", "args": [[4, 7, -1, 2, 9, -1]], "source": src_ring},
        {"entry": "run", "args": [[4, 7, 2, 9]], "source": src_ring},
        tier=4, features=["comptime", "error-union", "generics"],
    )
    add_pair(
        "wave14-zig-comptime-generic-ring", "pop-valid-vs-empty",
        {"entry": "run", "args": [[5, -1, 3, -1]], "source": src_ring},
        {"entry": "run", "args": [[5, -1, -1]], "source": src_ring},
        tier=4, features=["comptime", "error-union", "generics"],
    )

    # -------------------------------------------------------------------------
    # 2. Comptime Lookup Table + Horner Polynomial (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_poly = """
fn makeWeights(comptime n: usize) [n]i64 {
    var tbl: [n]i64 = undefined;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        tbl[i] = @as(i64, @intCast(i * i + 1));
    }
    return tbl;
}

const WEIGHTS = makeWeights(6);

fn horner(comptime T: type, coeffs: []const T, x: T) T {
    var acc: T = 0;
    for (coeffs) |c| {
        acc = acc * x + c;
    }
    return acc;
}

pub fn run(coeffs: []const i64, x: i64, use_weights: bool) i64 {
    var base = horner(i64, coeffs, x);
    if (use_weights) {
        for (coeffs, 0..) |c, idx| {
            if (idx < WEIGHTS.len) {
                base += c * WEIGHTS[idx];
            }
        }
    }
    return base;
}
""".strip()
    add_pair(
        "wave14-zig-comptime-poly-eval", "weights-toggle",
        {"entry": "run", "args": [[2, -1, 3], 4, False], "source": src_poly},
        {"entry": "run", "args": [[2, -1, 3], 4, True], "source": src_poly},
        tier=4, features=["comptime", "generics"],
    )
    add_pair(
        "wave14-zig-comptime-poly-eval", "x-sign-flip",
        {"entry": "run", "args": [[1, 2, -3, 5], 2, True], "source": src_poly},
        {"entry": "run", "args": [[1, 2, -3, 5], -2, True], "source": src_poly},
        tier=4, features=["comptime", "generics"],
    )

    # -------------------------------------------------------------------------
    # 3. Comptime @typeInfo + inline for Reflection (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_reflect = """
const Metric = struct {
    cpu: i64,
    mem: i64,
    disk: i64,
    active: bool,
};

fn weightedHash(val: anytype, mult: i64) i64 {
    const info = @typeInfo(@TypeOf(val)).@"struct";
    var acc: i64 = 17;
    inline for (info.fields, 0..) |f, idx| {
        const fv = @field(val, f.name);
        const contrib: i64 = if (@TypeOf(fv) == bool)
            (if (fv) @as(i64, 1) else @as(i64, 0))
        else
            fv;
        acc = acc * mult + contrib * @as(i64, @intCast(idx + 1));
    }
    return acc;
}

pub fn run(m: Metric, mult: i64) i64 {
    if (!m.active) {
        return -weightedHash(m, mult);
    }
    return weightedHash(m, mult);
}
""".strip()
    add_pair(
        "wave14-zig-comptime-type-reflect", "active-flag-flip",
        {"entry": "run", "args": [{"cpu": 10, "mem": 20, "disk": 5, "active": True}, 3], "source": src_reflect},
        {"entry": "run", "args": [{"cpu": 10, "mem": 20, "disk": 5, "active": False}, 3], "source": src_reflect},
        tier=5, features=["comptime", "type-reflection"],
    )
    add_pair(
        "wave14-zig-comptime-type-reflect", "mult-change",
        {"entry": "run", "args": [{"cpu": 4, "mem": 8, "disk": 12, "active": True}, 2], "source": src_reflect},
        {"entry": "run", "args": [{"cpu": 4, "mem": 8, "disk": 12, "active": True}, 5], "source": src_reflect},
        tier=5, features=["comptime", "type-reflection"],
    )

    # -------------------------------------------------------------------------
    # 4. Error Union + errdefer Rollback on Mutable Slice (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_errdefer = """
const TxErr = error{ NegativeAmount, LimitExceeded };

fn applyDelta(bal: []i64, idx: usize, delta: i64, max_bal: i64) TxErr!void {
    if (delta < 0) return error.NegativeAmount;
    const prev = bal[idx];
    bal[idx] += delta;
    errdefer bal[idx] = prev;
    if (bal[idx] > max_bal) {
        return error.LimitExceeded;
    }
}

pub fn run(bal: []i64, deltas: []const i64, max_bal: i64) TxErr!i64 {
    var total: i64 = 0;
    for (deltas, 0..) |d, i| {
        const slot = i % bal.len;
        try applyDelta(bal, slot, d, max_bal);
        total += d;
    }
    return total;
}
""".strip()
    add_pair(
        "wave14-zig-error-union-errdefer", "within-limit-vs-rollback",
        {"entry": "run", "args": [[10, 20], [5, 8, 4], 30], "source": src_errdefer},
        {"entry": "run", "args": [[10, 20], [5, 15, 4], 30], "source": src_errdefer},
        tier=5, features=["error-union", "errdefer", "in-place-mutation"],
    )
    add_pair(
        "wave14-zig-error-union-errdefer", "negative-delta-abort",
        {"entry": "run", "args": [[5, 5], [3, 4], 20], "source": src_errdefer},
        {"entry": "run", "args": [[5, 5], [3, -1], 20], "source": src_errdefer},
        tier=5, features=["error-union", "errdefer", "in-place-mutation"],
    )
    add_pair(
        "wave14-zig-error-union-errdefer", "exact-boundary-vs-plus1",
        {"entry": "run", "args": [[10, 10], [10, 10], 20], "source": src_errdefer},
        {"entry": "run", "args": [[10, 10], [10, 11], 20], "source": src_errdefer},
        tier=5, features=["error-union", "errdefer", "in-place-mutation"],
    )

    # -------------------------------------------------------------------------
    # 5. Error Set Merging + catch Fallback vs Propagation (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_errpipe = """
const ParseErr = error{ EmptyInput, BadDigit };
const PolicyErr = error{ TooLarge, ForbiddenZero };
const CombinedErr = ParseErr || PolicyErr;

fn parsePos(s: []const u8) ParseErr!i64 {
    if (s.len == 0) return error.EmptyInput;
    var val: i64 = 0;
    for (s) |ch| {
        if (ch < '0' or ch > '9') return error.BadDigit;
        val = val * 10 + @as(i64, @intCast(ch - '0'));
    }
    return val;
}

fn checkPolicy(v: i64, allow_zero: bool) PolicyErr!i64 {
    if (v == 0 and !allow_zero) return error.ForbiddenZero;
    if (v > 500) return error.TooLarge;
    return v * 2;
}

pub fn run(text: []const u8, allow_zero: bool, fallback_on_parse: bool) CombinedErr!i64 {
    const num = parsePos(text) catch |err| {
        if (fallback_on_parse) {
            return checkPolicy(10, allow_zero);
        } else {
            return err;
        }
    };
    return try checkPolicy(num, allow_zero);
}
""".strip()
    add_pair(
        "wave14-zig-error-union-pipeline", "catch-fallback-vs-propagate",
        {"entry": "run", "args": ["12x", False, True], "source": src_errpipe},
        {"entry": "run", "args": ["12x", False, False], "source": src_errpipe},
        tier=4, features=["error-union", "error-sets"],
    )
    add_pair(
        "wave14-zig-error-union-pipeline", "zero-allowed-vs-forbidden",
        {"entry": "run", "args": ["0", True, False], "source": src_errpipe},
        {"entry": "run", "args": ["0", False, False], "source": src_errpipe},
        tier=4, features=["error-union", "error-sets"],
    )
    add_pair(
        "wave14-zig-error-union-pipeline", "policy-boundary",
        {"entry": "run", "args": ["500", False, False], "source": src_errpipe},
        {"entry": "run", "args": ["501", False, False], "source": src_errpipe},
        tier=4, features=["error-union", "error-sets"],
    )

    # -------------------------------------------------------------------------
    # 6. Optionals (?T, if (opt) |v|, while (it.next()) |v|, orelse) (3 pairs)
    # -------------------------------------------------------------------------
    src_opt = """
const StepIter = struct {
    items: []const i64,
    idx: usize = 0,
    min_val: i64,

    pub fn next(self: *StepIter) ?i64 {
        while (self.idx < self.items.len) {
            const v = self.items[self.idx];
            self.idx += 1;
            if (v >= self.min_val) return v;
        }
        return null;
    }
};

fn firstDivisible(items: []const i64, d: i64) ?i64 {
    if (d == 0) return null;
    for (items) |v| {
        if (@rem(v, d) == 0) return v;
    }
    return null;
}

pub fn run(items: []const i64, min_val: i64, div_opt: ?i64, fallback: i64) i64 {
    var it = StepIter{ .items = items, .min_val = min_val };
    var sum: i64 = 0;
    while (it.next()) |v| {
        sum += v;
    }
    const picked = if (div_opt) |d|
        (firstDivisible(items, d) orelse fallback)
    else
        fallback * 2;
    return sum * 10 + picked;
}
""".strip()
    add_pair(
        "wave14-zig-optionals-orelse", "null-vs-some-divisor",
        {"entry": "run", "args": [[3, 8, 12, 5], 5, 4, -1], "source": src_opt},
        {"entry": "run", "args": [[3, 8, 12, 5], 5, None, -1], "source": src_opt},
        tier=4, features=["optionals", "iterators"],
    )
    add_pair(
        "wave14-zig-optionals-orelse", "match-vs-orelse-fallback",
        {"entry": "run", "args": [[3, 9, 14], 4, 7, 99], "source": src_opt},
        {"entry": "run", "args": [[3, 9, 14], 4, 5, 99], "source": src_opt},
        tier=4, features=["optionals", "iterators"],
    )
    add_pair(
        "wave14-zig-optionals-orelse", "zero-divisor-null-guard",
        {"entry": "run", "args": [[2, 4, 6], 3, 2, 11], "source": src_opt},
        {"entry": "run", "args": [[2, 4, 6], 3, 0, 11], "source": src_opt},
        tier=4, features=["optionals", "iterators"],
    )

    # -------------------------------------------------------------------------
    # 7. Tagged Union union(enum) + switch Evaluator (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_union_ast = """
const EvalErr = error{ DivByZero, StackUnderflow, BadOpcode };

const Instr = union(enum) {
    push: i64,
    add: void,
    sub: void,
    mul: void,
    div: void,
    dup: void,
};

fn decode(op: i64, arg: i64) EvalErr!Instr {
    return switch (op) {
        1 => .{ .push = arg },
        2 => .add,
        3 => .sub,
        4 => .mul,
        5 => .div,
        6 => .dup,
        else => error.BadOpcode,
    };
}

pub fn run(ops: []const i64, args: []const i64) EvalErr!i64 {
    var stack: [32]i64 = undefined;
    var sp: usize = 0;
    for (ops, 0..) |op, i| {
        const arg = if (i < args.len) args[i] else 0;
        const ins = try decode(op, arg);
        switch (ins) {
            .push => |v| {
                stack[sp] = v;
                sp += 1;
            },
            .dup => {
                if (sp < 1) return error.StackUnderflow;
                stack[sp] = stack[sp - 1];
                sp += 1;
            },
            .add => {
                if (sp < 2) return error.StackUnderflow;
                sp -= 1;
                stack[sp - 1] += stack[sp];
            },
            .sub => {
                if (sp < 2) return error.StackUnderflow;
                sp -= 1;
                stack[sp - 1] -= stack[sp];
            },
            .mul => {
                if (sp < 2) return error.StackUnderflow;
                sp -= 1;
                stack[sp - 1] *= stack[sp];
            },
            .div => {
                if (sp < 2) return error.StackUnderflow;
                sp -= 1;
                if (stack[sp] == 0) return error.DivByZero;
                stack[sp - 1] = @divTrunc(stack[sp - 1], stack[sp]);
            },
        }
    }
    if (sp == 0) return error.StackUnderflow;
    return stack[sp - 1];
}
""".strip()
    add_pair(
        "wave14-zig-tagged-union-ast", "div-ok-vs-div-zero",
        {"entry": "run", "args": [[1, 1, 5], [20, 4, 0]], "source": src_union_ast},
        {"entry": "run", "args": [[1, 1, 5], [20, 0, 0]], "source": src_union_ast},
        tier=4, features=["tagged-union", "switch", "error-union"],
    )
    add_pair(
        "wave14-zig-tagged-union-ast", "dup-mul-vs-sub",
        {"entry": "run", "args": [[1, 6, 4, 1, 2], [7, 0, 0, 3, 0]], "source": src_union_ast},
        {"entry": "run", "args": [[1, 6, 4, 1, 3], [7, 0, 0, 3, 0]], "source": src_union_ast},
        tier=4, features=["tagged-union", "switch", "error-union"],
    )
    add_pair(
        "wave14-zig-tagged-union-ast", "valid-vs-underflow",
        {"entry": "run", "args": [[1, 6, 2], [9, 0, 0]], "source": src_union_ast},
        {"entry": "run", "args": [[1, 2], [9, 0]], "source": src_union_ast},
        tier=4, features=["tagged-union", "switch", "error-union"],
    )

    # -------------------------------------------------------------------------
    # 8. Tagged Union Protocol State Machine (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_fsm = """
const State = union(enum) {
    idle: void,
    open: i64,
    throttled: struct { credit: i64, penalty: i64 },
    closed: i64,
};

pub fn run(events: []const i64) State {
    var st: State = .idle;
    for (events) |ev| {
        st = switch (st) {
            .idle => if (ev > 0) .{ .open = ev } else .idle,
            .open => |bal| blk: {
                if (ev == 0) {
                    break :blk .{ .closed = bal };
                } else if (bal + ev < 0) {
                    break :blk .{ .throttled = .{ .credit = 0, .penalty = -(bal + ev) } };
                } else {
                    break :blk .{ .open = bal + ev };
                }
            },
            .throttled => |t| blk: {
                if (ev >= t.penalty) {
                    break :blk .{ .open = ev - t.penalty };
                } else {
                    break :blk .{ .throttled = .{ .credit = t.credit + ev, .penalty = t.penalty } };
                }
            },
            .closed => |final_bal| .{ .closed = final_bal },
        };
    }
    return st;
}
""".strip()
    add_pair(
        "wave14-zig-tagged-union-fsm", "recover-from-throttled-vs-stay",
        {"entry": "run", "args": [[10, -15, 8]], "source": src_fsm},
        {"entry": "run", "args": [[10, -15, 3]], "source": src_fsm},
        tier=5, features=["tagged-union", "state-machine", "switch"],
    )
    add_pair(
        "wave14-zig-tagged-union-fsm", "close-locks-state-vs-open",
        {"entry": "run", "args": [[12, 4, 0, 100]], "source": src_fsm},
        {"entry": "run", "args": [[12, 4, 5, 100]], "source": src_fsm},
        tier=5, features=["tagged-union", "state-machine", "switch"],
    )

    # -------------------------------------------------------------------------
    # 9. std.heap.FixedBufferAllocator + ArrayListUnmanaged (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_fba = """
const std = @import("std");

pub fn run(values: []const i64, stride: usize) !i64 {
    var backing: [64]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&backing);
    const alloc = fba.allocator();

    var list = std.ArrayListUnmanaged(i64){};
    try list.ensureTotalCapacityPrecise(alloc, stride);

    for (values) |v| {
        if (list.items.len < stride) {
            try list.append(alloc, v * 3);
        } else {
            try list.append(alloc, v);
        }
    }

    var total: i64 = 0;
    for (list.items, 0..) |item, idx| {
        total += item + @as(i64, @intCast(idx));
    }
    return total;
}
""".strip()
    add_pair(
        "wave14-zig-fixed-buffer-alloc", "fits-64b-vs-oom",
        {"entry": "run", "args": [[2, 4, 6, 8], 4], "source": src_fba},
        {"entry": "run", "args": [[2, 4, 6, 8, 10, 12, 14, 16, 18], 4], "source": src_fba},
        tier=5, features=["fixed-buffer-allocator", "error-union", "memory"],
    )
    add_pair(
        "wave14-zig-fixed-buffer-alloc", "precise-cap-8-vs-9",
        {"entry": "run", "args": [[1, 2, 3], 8], "source": src_fba},
        {"entry": "run", "args": [[1, 2, 3], 9], "source": src_fba},
        tier=5, features=["fixed-buffer-allocator", "error-union", "memory"],
    )
    add_pair(
        "wave14-zig-fixed-buffer-alloc", "stride-2-vs-4",
        {"entry": "run", "args": [[5, 10, 15], 2], "source": src_fba},
        {"entry": "run", "args": [[5, 10, 15], 4], "source": src_fba},
        tier=5, features=["fixed-buffer-allocator", "memory"],
    )

    # -------------------------------------------------------------------------
    # 10. Sentinel-Terminated Slices [:0]const u8 (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_sentinel = """
const std = @import("std");

fn cstrChecksum(s: [:0]const u8, mask: u8) i64 {
    var acc: i64 = 0;
    for (s, 0..) |b, i| {
        acc += @as(i64, @intCast(b ^ mask)) * @as(i64, @intCast(i + 1));
    }
    return acc;
}

pub fn run(raw: []const u8, stop_byte: u8, mask: u8) i64 {
    var buf: [64:0]u8 = [_:0]u8{0} ** 64;
    var n: usize = 0;
    for (raw) |ch| {
        if (ch == stop_byte or n >= 63) break;
        buf[n] = ch;
        n += 1;
    }
    buf[n] = 0;
    const zslice: [:0]const u8 = buf[0..n :0];
    return cstrChecksum(zslice, mask) + @as(i64, @intCast(std.mem.sliceTo(&buf, 0).len));
}
""".strip()
    add_pair(
        "wave14-zig-sentinel-slices", "stop-byte-early-vs-full",
        {"entry": "run", "args": ["abc:def", 58, 1], "source": src_sentinel},
        {"entry": "run", "args": ["abc:def", 124, 1], "source": src_sentinel},
        tier=4, features=["sentinel-slices", "slices"],
    )
    add_pair(
        "wave14-zig-sentinel-slices", "xor-mask-flip",
        {"entry": "run", "args": ["zig014", 0, 0], "source": src_sentinel},
        {"entry": "run", "args": ["zig014", 0, 3], "source": src_sentinel},
        tier=4, features=["sentinel-slices", "slices"],
    )

    # -------------------------------------------------------------------------
    # 11. Packed Struct (u32) Bitfields & @bitCast (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_packed32 = """
const Header = packed struct(u32) {
    version: u4,
    priority: u4,
    flags: u8,
    payload_len: u16,
};

const Summary = struct {
    version: u8,
    priority: u8,
    urgent: bool,
    payload_len: u16,
    repacked: u32,
};

pub fn run(raw_word: u32, bump_prio: u4, flip_urgent: bool) Summary {
    var hdr: Header = @bitCast(raw_word);
    hdr.priority = hdr.priority +| bump_prio;
    if (flip_urgent) {
        hdr.flags ^= 0x04;
    }
    return .{
        .version = hdr.version,
        .priority = hdr.priority,
        .urgent = (hdr.flags & 0x04) != 0,
        .payload_len = hdr.payload_len,
        .repacked = @bitCast(hdr),
    };
}
""".strip()
    add_pair(
        "wave14-zig-packed-bitfields", "flip-urgent-bit",
        {"entry": "run", "args": [0x0040_01_52, 2, False], "source": src_packed32},
        {"entry": "run", "args": [0x0040_01_52, 2, True], "source": src_packed32},
        tier=5, features=["packed-struct", "bitfields", "bitcast"],
    )
    add_pair(
        "wave14-zig-packed-bitfields", "prio-saturate-u4",
        {"entry": "run", "args": [0x0100_04_C3, 2, False], "source": src_packed32},
        {"entry": "run", "args": [0x0100_04_C3, 6, False], "source": src_packed32},
        tier=5, features=["packed-struct", "bitfields", "saturating-arith"],
    )
    add_pair(
        "wave14-zig-packed-bitfields", "version-nibble-diff",
        {"entry": "run", "args": [0x000A_00_11, 1, True], "source": src_packed32},
        {"entry": "run", "args": [0x000A_00_12, 1, True], "source": src_packed32},
        tier=5, features=["packed-struct", "bitfields"],
    )

    # -------------------------------------------------------------------------
    # 12. Packed Struct (u16) RGB565 Blending (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_rgb = """
const Rgb565 = packed struct(u16) {
    b: u5,
    g: u6,
    r: u5,
};

pub fn run(px_a: u16, px_b: u16, add_mode: bool) u16 {
    const a: Rgb565 = @bitCast(px_a);
    const b: Rgb565 = @bitCast(px_b);
    const out: Rgb565 = if (add_mode)
        .{ .r = a.r +| b.r, .g = a.g +| b.g, .b = a.b +| b.b }
    else
        .{ .r = (a.r + b.r) / 2, .g = (a.g + b.g) / 2, .b = (a.b + b.b) / 2 };
    return @bitCast(out);
}
""".strip()
    add_pair(
        "wave14-zig-packed-u16-rgb565", "saturating-add-vs-average",
        {"entry": "run", "args": [0xF800, 0x07E0, True], "source": src_rgb},
        {"entry": "run", "args": [0xF800, 0x07E0, False], "source": src_rgb},
        tier=4, features=["packed-struct", "bitfields", "bitcast"],
    )
    add_pair(
        "wave14-zig-packed-u16-rgb565", "channel-overflow-clamp",
        {"entry": "run", "args": [0xC618, 0x8410, True], "source": src_rgb},
        {"entry": "run", "args": [0xC618, 0x2104, True], "source": src_rgb},
        tier=4, features=["packed-struct", "bitfields", "saturating-arith"],
    )

    # -------------------------------------------------------------------------
    # 13. Wrapping Arithmetic (+%, -%, *%) on u8/i8/u16 (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_wrap = """
pub fn run(bytes: []const u8, seed: u8, signed_step: i8) i64 {
    var acc: u8 = seed;
    var s_acc: i8 = 0;
    for (bytes) |b| {
        acc = (acc *% 31) +% b;
        s_acc = s_acc +% signed_step;
        if ((acc & 1) == 1) {
            acc = acc -% 7;
        }
    }
    return @as(i64, acc) * 1000 + @as(i64, s_acc);
}
""".strip()
    add_pair(
        "wave14-zig-wrapping-arith", "u8-wrap-seed-flip",
        {"entry": "run", "args": [[200, 150, 90], 10, 50], "source": src_wrap},
        {"entry": "run", "args": [[200, 150, 90], 11, 50], "source": src_wrap},
        tier=4, features=["wrapping-arith", "modular"],
    )
    add_pair(
        "wave14-zig-wrapping-arith", "i8-signed-wrap-boundary",
        {"entry": "run", "args": [[1, 2, 3], 5, 42], "source": src_wrap},
        {"entry": "run", "args": [[1, 2, 3], 5, 43], "source": src_wrap},
        tier=4, features=["wrapping-arith", "signed-overflow"],
    )
    add_pair(
        "wave14-zig-wrapping-arith", "odd-sub-wrap-zero",
        {"entry": "run", "args": [[3, 0, 1], 0, -64], "source": src_wrap},
        {"entry": "run", "args": [[2, 0, 1], 0, -64], "source": src_wrap},
        tier=4, features=["wrapping-arith"],
    )

    # -------------------------------------------------------------------------
    # 14. Saturating Arithmetic (+|, -|, *|, <<|) on i8/u8 (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_sat = """
pub fn run(samples: []i8, gain: i8, bias: i8, shift: u3) i64 {
    var energy: u16 = 0;
    for (samples) |*s| {
        const gained = s.* *| gain;
        const shifted = gained <<| shift;
        s.* = shifted +| bias;
        const mag: u8 = if (s.* < 0) @intCast(-@as(i16, s.*)) else @intCast(s.*);
        energy = energy +| @as(u16, mag);
    }
    return @as(i64, energy);
}
""".strip()
    add_pair(
        "wave14-zig-saturating-arith", "positive-clamp-vs-inrange",
        {"entry": "run", "args": [[10, -20, 40], 4, 15, 0], "source": src_sat},
        {"entry": "run", "args": [[10, -20, 40], 2, 15, 0], "source": src_sat},
        tier=4, features=["saturating-arith", "in-place-mutation"],
    )
    add_pair(
        "wave14-zig-saturating-arith", "shift-saturate-flip",
        {"entry": "run", "args": [[16, -16, 32], 1, -10, 1], "source": src_sat},
        {"entry": "run", "args": [[16, -16, 32], 1, -10, 2], "source": src_sat},
        tier=4, features=["saturating-arith", "in-place-mutation"],
    )
    add_pair(
        "wave14-zig-saturating-arith", "negative-min-i8-clamp",
        {"entry": "run", "args": [[-50, -70, 5], 2, -20, 0], "source": src_sat},
        {"entry": "run", "args": [[-50, -70, 5], 1, -20, 0], "source": src_sat},
        tier=4, features=["saturating-arith", "in-place-mutation"],
    )

    # -------------------------------------------------------------------------
    # 15. @addWithOverflow / @mulWithOverflow Builtins (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_ovf = """
const OvfRes = struct {
    low: u8,
    add_carries: u32,
    mul_overflows: u32,
};

pub fn run(nums: []const u8, factor: u8) OvfRes {
    var acc: u8 = 0;
    var add_c: u32 = 0;
    var mul_o: u32 = 0;
    for (nums) |n| {
        const m = @mulWithOverflow(n, factor);
        if (m[1] != 0) mul_o += 1;
        const a = @addWithOverflow(acc, m[0]);
        if (a[1] != 0) add_c += 1;
        acc = a[0];
    }
    return .{ .low = acc, .add_carries = add_c, .mul_overflows = mul_o };
}
""".strip()
    add_pair(
        "wave14-zig-overflow-builtins", "mul-overflow-trigger",
        {"entry": "run", "args": [[60, 80, 100], 2], "source": src_ovf},
        {"entry": "run", "args": [[60, 80, 100], 3], "source": src_ovf},
        tier=4, features=["overflow-builtins", "tuples"],
    )
    add_pair(
        "wave14-zig-overflow-builtins", "add-carry-boundary",
        {"entry": "run", "args": [[128, 127], 1], "source": src_ovf},
        {"entry": "run", "args": [[128, 128], 1], "source": src_ovf},
        tier=4, features=["overflow-builtins", "tuples"],
    )

    # -------------------------------------------------------------------------
    # 16. In-Place Mutable Slice Sort & Partition (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_sort = """
pub fn run(items: []i64, pivot: i64, descending: bool) i64 {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const key = items[i];
        var j: usize = i;
        while (j > 0) {
            const should_move = if (descending) items[j - 1] < key else items[j - 1] > key;
            if (!should_move) break;
            items[j] = items[j - 1];
            j -= 1;
        }
        items[j] = key;
    }
    var below: i64 = 0;
    for (items) |v| {
        if (v < pivot) below += 1;
    }
    return below;
}
""".strip()
    add_pair(
        "wave14-zig-slice-inplace-sort", "asc-vs-desc",
        {"entry": "run", "args": [[9, 2, 7, 1, 5], 5, False], "source": src_sort},
        {"entry": "run", "args": [[9, 2, 7, 1, 5], 5, True], "source": src_sort},
        tier=3, features=["slices", "in-place-mutation"],
    )
    add_pair(
        "wave14-zig-slice-inplace-sort", "pivot-threshold",
        {"entry": "run", "args": [[4, -2, 8, 4, 0], 4, False], "source": src_sort},
        {"entry": "run", "args": [[4, -2, 8, 4, 0], 5, False], "source": src_sort},
        tier=3, features=["slices", "in-place-mutation"],
    )

    # -------------------------------------------------------------------------
    # 17. LIFO defer + errdefer Execution Order Audit (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_lifo = """
const StepErr = error{ Boom };

fn inner(log: []i64, pos: *usize, fail_step: i64) StepErr!void {
    defer {
        log[pos.*] = 10;
        pos.* += 1;
    }
    errdefer {
        log[pos.*] = 91;
        pos.* += 1;
    }
    log[pos.*] = 1;
    pos.* += 1;
    if (fail_step == 1) return error.Boom;
    defer {
        log[pos.*] = 20;
        pos.* += 1;
    }
    errdefer {
        log[pos.*] = 92;
        pos.* += 1;
    }
    log[pos.*] = 2;
    pos.* += 1;
    if (fail_step == 2) return error.Boom;
}

pub fn run(log: []i64, fail_step: i64) i64 {
    var pos: usize = 0;
    inner(log, &pos, fail_step) catch {
        log[pos] = -1;
        pos += 1;
    };
    return @as(i64, @intCast(pos));
}
""".strip()
    add_pair(
        "wave14-zig-defer-lifo-audit", "no-error-vs-fail-step2",
        {"entry": "run", "args": [[0, 0, 0, 0, 0, 0, 0, 0], 0], "source": src_lifo},
        {"entry": "run", "args": [[0, 0, 0, 0, 0, 0, 0, 0], 2], "source": src_lifo},
        tier=5, features=["defer", "errdefer", "lifo", "in-place-mutation"],
    )
    add_pair(
        "wave14-zig-defer-lifo-audit", "fail-step1-vs-fail-step2",
        {"entry": "run", "args": [[0, 0, 0, 0, 0, 0, 0, 0], 1], "source": src_lifo},
        {"entry": "run", "args": [[0, 0, 0, 0, 0, 0, 0, 0], 2], "source": src_lifo},
        tier=5, features=["defer", "errdefer", "lifo", "in-place-mutation"],
    )

    # -------------------------------------------------------------------------
    # 18. @Vector(4, i32) SIMD Operations & @reduce (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_vec = """
pub fn run(a: [4]i32, b: [4]i32, clamp_max: i32) i64 {
    const va: @Vector(4, i32) = a;
    const vb: @Vector(4, i32) = b;
    const prod = va * vb;
    const cap: @Vector(4, i32) = @splat(clamp_max);
    const clamped = @min(prod, cap);
    const sum = @reduce(.Add, clamped);
    const mx = @reduce(.Max, clamped);
    return @as(i64, sum) * 100 + @as(i64, mx);
}
""".strip()
    add_pair(
        "wave14-zig-comptime-vec-ops", "clamp-ceiling-flip",
        {"entry": "run", "args": [[2, 5, 3, 4], [3, 4, 2, 5], 15], "source": src_vec},
        {"entry": "run", "args": [[2, 5, 3, 4], [3, 4, 2, 5], 100], "source": src_vec},
        tier=4, features=["simd-vector", "builtins"],
    )
    add_pair(
        "wave14-zig-comptime-vec-ops", "negative-lane-impact",
        {"entry": "run", "args": [[4, -3, 2, 1], [2, 5, 6, 3], 20], "source": src_vec},
        {"entry": "run", "args": [[4, 3, 2, 1], [2, 5, 6, 3], 20], "source": src_vec},
        tier=4, features=["simd-vector", "builtins"],
    )

    # -------------------------------------------------------------------------
    # 19. Enum with Methods + Switch Range Prongs (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_enum = """
const Grade = enum(u8) {
    fail = 0,
    pass = 1,
    merit = 2,
    distinction = 3,

    pub fn fromScore(s: i64) Grade {
        return switch (s) {
            0...49 => .fail,
            50...69 => .pass,
            70...89 => .merit,
            90...100 => .distinction,
            else => .fail,
        };
    }

    pub fn points(self: Grade) i64 {
        return switch (self) {
            .fail => 0,
            .pass => 2,
            .merit => 5,
            .distinction => 9,
        };
    }
};

pub fn run(scores: []const i64) i64 {
    var total: i64 = 0;
    for (scores) |s| {
        const g = Grade.fromScore(s);
        total += g.points() + @as(i64, @intFromEnum(g));
    }
    return total;
}
""".strip()
    add_pair(
        "wave14-zig-enum-methods", "range-boundary-69-vs-70",
        {"entry": "run", "args": [[49, 69, 90]], "source": src_enum},
        {"entry": "run", "args": [[49, 70, 90]], "source": src_enum},
        tier=3, features=["enum", "switch-ranges"],
    )
    add_pair(
        "wave14-zig-enum-methods", "out-of-range-fallback",
        {"entry": "run", "args": [[50, 89, 100]], "source": src_enum},
        {"entry": "run", "args": [[50, 89, 101]], "source": src_enum},
        tier=3, features=["enum", "switch-ranges"],
    )

    # -------------------------------------------------------------------------
    # 20. CLI CSV Filter & Threshold Exit Code (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_cli_csv = """
const std = @import("std");

pub fn main() !void {
    var buf: [8192]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const alloc = fba.allocator();
    const argv = try std.process.argsAlloc(alloc);
    if (argv.len < 2) {
        try std.io.getStdErr().writer().print("usage: filter <min_val>\\n", .{});
        std.process.exit(2);
    }
    const min_val = std.fmt.parseInt(i64, argv[1], 10) catch {
        try std.io.getStdErr().writer().print("bad threshold\\n", .{});
        std.process.exit(3);
    };
    const data = try std.io.getStdIn().reader().readAllAlloc(alloc, 4096);
    var it = std.mem.splitScalar(u8, data, '\\n');
    var kept: usize = 0;
    var sum: i64 = 0;
    const out = std.io.getStdOut().writer();
    while (it.next()) |line| {
        if (line.len == 0) continue;
        var cols = std.mem.splitScalar(u8, line, ',');
        const name = cols.next() orelse continue;
        const raw_v = cols.next() orelse continue;
        const v = std.fmt.parseInt(i64, std.mem.trim(u8, raw_v, " \\r"), 10) catch continue;
        if (v >= min_val) {
            kept += 1;
            sum += v;
            try out.print("{s}={d}\\n", .{ name, v });
        }
    }
    try out.print("kept={d} sum={d}\\n", .{ kept, sum });
    if (kept == 0) {
        try std.io.getStdErr().writer().print("no matches\\n", .{});
        std.process.exit(1);
    }
}
""".strip()
    add_pair(
        "wave14-zig-cli-csv-stats", "threshold-matches-vs-empty",
        {"executionKind": "cli", "argv": ["15"], "stdin": "a,10\nb,20\nc,15\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": ["25"], "stdin": "a,10\nb,20\nc,15\n", "source": src_cli_csv},
        tier=4, features=["cli", "stdin-stdout", "exit-code"],
    )
    add_pair(
        "wave14-zig-cli-csv-stats", "valid-arg-vs-bad-arg",
        {"executionKind": "cli", "argv": ["10"], "stdin": "x,12\ny,5\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": ["abc"], "stdin": "x,12\ny,5\n", "source": src_cli_csv},
        tier=4, features=["cli", "stderr", "exit-code"],
    )
    add_pair(
        "wave14-zig-cli-csv-stats", "missing-arg-vs-zero",
        {"executionKind": "cli", "argv": ["0"], "stdin": "k,-3\nm,4\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": [], "stdin": "k,-3\nm,4\n", "source": src_cli_csv},
        tier=4, features=["cli", "stderr", "exit-code"],
    )

    # -------------------------------------------------------------------------
    # 21. CLI Run-Length Encoder / Decoder (3 pairs = 6 tasks)
    # -------------------------------------------------------------------------
    src_cli_rle = """
const std = @import("std");

pub fn main() !void {
    var buf: [8192]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const alloc = fba.allocator();
    const argv = try std.process.argsAlloc(alloc);
    const decode = argv.len >= 2 and std.mem.eql(u8, argv[1], "--decode");
    const raw = try std.io.getStdIn().reader().readAllAlloc(alloc, 4096);
    const trimmed = std.mem.trimRight(u8, raw, "\\r\\n");
    const out = std.io.getStdOut().writer();

    if (!decode) {
        var i: usize = 0;
        while (i < trimmed.len) {
            const ch = trimmed[i];
            var run_len: usize = 1;
            while (i + run_len < trimmed.len and trimmed[i + run_len] == ch) : (run_len += 1) {}
            try out.print("{d}{c}", .{ run_len, ch });
            i += run_len;
        }
        try out.print("\\n", .{});
    } else {
        var i: usize = 0;
        while (i < trimmed.len) {
            var count: usize = 0;
            var has_digit = false;
            while (i < trimmed.len and trimmed[i] >= '0' and trimmed[i] <= '9') : (i += 1) {
                count = count * 10 + (trimmed[i] - '0');
                has_digit = true;
            }
            if (!has_digit or i >= trimmed.len or count == 0) {
                try std.io.getStdErr().writer().print("invalid rle\\n", .{});
                std.process.exit(4);
            }
            const ch = trimmed[i];
            i += 1;
            var k: usize = 0;
            while (k < count) : (k += 1) {
                try out.writeByte(ch);
            }
        }
        try out.print("\\n", .{});
    }
}
""".strip()
    add_pair(
        "wave14-zig-cli-rle-codec", "encode-vs-decode",
        {"executionKind": "cli", "argv": [], "stdin": "aaabbc\n", "source": src_cli_rle},
        {"executionKind": "cli", "argv": ["--decode"], "stdin": "3a2b1c\n", "source": src_cli_rle},
        tier=4, features=["cli", "codec", "stdin-stdout"],
    )
    add_pair(
        "wave14-zig-cli-rle-codec", "decode-valid-vs-malformed",
        {"executionKind": "cli", "argv": ["--decode"], "stdin": "4x2y\n", "source": src_cli_rle},
        {"executionKind": "cli", "argv": ["--decode"], "stdin": "0x2y\n", "source": src_cli_rle},
        tier=4, features=["cli", "stderr", "exit-code"],
    )
    add_pair(
        "wave14-zig-cli-rle-codec", "encode-runs-diff",
        {"executionKind": "cli", "argv": [], "stdin": "zzzz\n", "source": src_cli_rle},
        {"executionKind": "cli", "argv": [], "stdin": "zzaz\n", "source": src_cli_rle},
        tier=4, features=["cli", "codec"],
    )

    # -------------------------------------------------------------------------
    # 22. Multi-file @import Ledger Engine (parallel code.load!) (2 pairs)
    # -------------------------------------------------------------------------
    mf_ledger_files = {
        "main.zig": """
const ledger = @import("lib/ledger.zig");
const rules = @import("lib/rules.zig");

pub fn run(amounts: []const i64, vip: bool) !i64 {
    var acct = ledger.Account{ .balance = 100 };
    for (amounts) |amt| {
        const fee = rules.computeFee(amt, vip);
        try acct.apply(amt, fee);
    }
    return acct.balance * 10 + @as(i64, @intCast(acct.tx_count));
}
""".strip(),
        "lib/ledger.zig": """
pub const LedgerErr = error{ Overdraft };

pub const Account = struct {
    balance: i64,
    tx_count: usize = 0,

    pub fn apply(self: *Account, amt: i64, fee: i64) LedgerErr!void {
        const next = self.balance + amt - fee;
        if (next < 0) return error.Overdraft;
        self.balance = next;
        self.tx_count += 1;
    }
};
""".strip(),
        "lib/rules.zig": """
pub fn computeFee(amt: i64, vip: bool) i64 {
    if (amt >= 0) return 0;
    const abs_amt = -amt;
    if (vip) {
        return if (abs_amt > 50) 2 else 0;
    }
    return if (abs_amt > 50) 5 else 1;
}
""".strip(),
    }
    add_pair(
        "wave14-zig-mf-ledger", "vip-fee-flip",
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_ledger_files,
            "args": [[-60, 20, -30], True],
            "codeLoadPlan": [[{"path": "lib/ledger.zig"}, {"path": "lib/rules.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_ledger_files,
            "args": [[-60, 20, -30], False],
            "codeLoadPlan": [[{"path": "lib/ledger.zig"}, {"path": "lib/rules.zig"}]],
        },
        tier=5, features=["multifile", "code-load", "parallel-code-load", "error-union"],
    )
    add_pair(
        "wave14-zig-mf-ledger", "fee-causes-overdraft",
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_ledger_files,
            "args": [[-98], True],
            "codeLoadPlan": [[{"path": "lib/ledger.zig"}, {"path": "lib/rules.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_ledger_files,
            "args": [[-98], False],
            "codeLoadPlan": [[{"path": "lib/ledger.zig"}, {"path": "lib/rules.zig"}]],
        },
        tier=5, features=["multifile", "code-load", "parallel-code-load", "error-union"],
    )

    # -------------------------------------------------------------------------
    # 23. Multi-file @import Tokenizer + Evaluator (parallel code.load!) (2 pairs)
    # -------------------------------------------------------------------------
    mf_parser_files = {
        "main.zig": """
const lexer = @import("lexer.zig");
const eval = @import("eval.zig");

pub fn run(expr: []const u8, bonus: i64) !i64 {
    var toks: [16]lexer.Tok = undefined;
    const count = try lexer.tokenize(expr, &toks);
    const val = try eval.evaluate(toks[0..count]);
    return val + bonus;
}
""".strip(),
        "lexer.zig": """
pub const LexErr = error{ UnknownChar, TooManyTokens };

pub const Tok = union(enum) {
    num: i64,
    plus: void,
    minus: void,
    star: void,
};

pub fn tokenize(src: []const u8, out: []Tok) LexErr!usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (c == ' ') {
            i += 1;
            continue;
        }
        if (n >= out.len) return error.TooManyTokens;
        if (c >= '0' and c <= '9') {
            var v: i64 = 0;
            while (i < src.len and src[i] >= '0' and src[i] <= '9') : (i += 1) {
                v = v * 10 + @as(i64, @intCast(src[i] - '0'));
            }
            out[n] = .{ .num = v };
            n += 1;
        } else if (c == '+') {
            out[n] = .plus;
            n += 1;
            i += 1;
        } else if (c == '-') {
            out[n] = .minus;
            n += 1;
            i += 1;
        } else if (c == '*') {
            out[n] = .star;
            n += 1;
            i += 1;
        } else {
            return error.UnknownChar;
        }
    }
    return n;
}
""".strip(),
        "eval.zig": """
const lexer = @import("lexer.zig");
pub const EvalErr = error{ BadSyntax };

pub fn evaluate(toks: []const lexer.Tok) EvalErr!i64 {
    if (toks.len == 0) return error.BadSyntax;
    var acc: i64 = switch (toks[0]) {
        .num => |v| v,
        else => return error.BadSyntax,
    };
    var i: usize = 1;
    while (i < toks.len) : (i += 2) {
        if (i + 1 >= toks.len) return error.BadSyntax;
        const rhs: i64 = switch (toks[i + 1]) {
            .num => |v| v,
            else => return error.BadSyntax,
        };
        switch (toks[i]) {
            .plus => acc += rhs,
            .minus => acc -= rhs,
            .star => acc *= rhs,
            else => return error.BadSyntax,
        }
    }
    return acc;
}
""".strip(),
    }
    add_pair(
        "wave14-zig-mf-parser", "left-to-right-op-flip",
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_parser_files,
            "args": ["3 + 4 * 2", 1],
            "codeLoadPlan": [[{"path": "lexer.zig"}, {"path": "eval.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_parser_files,
            "args": ["3 * 4 + 2", 1],
            "codeLoadPlan": [[{"path": "lexer.zig"}, {"path": "eval.zig"}]],
        },
        tier=5, features=["multifile", "code-load", "parallel-code-load", "tagged-union"],
    )
    add_pair(
        "wave14-zig-mf-parser", "valid-vs-lex-error",
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_parser_files,
            "args": ["10 - 3", 0],
            "codeLoadPlan": [[{"path": "lexer.zig"}, {"path": "eval.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_parser_files,
            "args": ["10 / 3", 0],
            "codeLoadPlan": [[{"path": "lexer.zig"}, {"path": "eval.zig"}]],
        },
        tier=5, features=["multifile", "code-load", "parallel-code-load", "error-union"],
    )

    # -------------------------------------------------------------------------
    # 24. Multi-file + Stateful Host World (env/fs/kv + batched reads) (2 pairs)
    # -------------------------------------------------------------------------
    mf_stateful_files = {
        "main.zig": """
const std = @import("std");
const host = @import("host.zig");
const policy = @import("policy.zig");

pub fn run(alloc: std.mem.Allocator, job: []const u8) !i64 {
    const tier = (try host.envGet(alloc, "TIER")) orelse "std";
    const cur = (try host.kvGetInt("counter")) orelse 0;
    const raw = if (try host.fsExists("delta.txt")) try host.fsReadText(alloc, "delta.txt") else "0";
    const delta = try std.fmt.parseInt(i64, std.mem.trim(u8, raw, " \\r\\n"), 10);
    const next_val = policy.advance(cur, delta, tier);
    try host.kvSetInt("counter", next_val);
    const report = try std.fmt.allocPrint(alloc, "{s}:{s}={d}", .{ tier, job, next_val });
    try host.fsWriteText("status.txt", report);
    return next_val;
}
""".strip(),
        "policy.zig": """
const std = @import("std");

pub fn advance(cur: i64, delta: i64, tier: []const u8) i64 {
    if (std.mem.eql(u8, tier, "pro")) {
        return cur + delta * 3;
    }
    return cur + delta;
}
""".strip(),
    }
    add_pair(
        "wave14-zig-stateful-cache", "tier-pro-vs-std",
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_stateful_files,
            "args": ["sync"],
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {"env": {"TIER": "pro"}, "fs": {"delta.txt": "4"}, "kv": {"counter": 10}},
            "codeLoadPlan": [[{"path": "policy.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_stateful_files,
            "args": ["sync"],
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {"env": {"TIER": "std"}, "fs": {"delta.txt": "4"}, "kv": {"counter": 10}},
            "codeLoadPlan": [[{"path": "policy.zig"}]],
        },
        tier=5, features=["multifile", "stateful-world", "host-rpc", "code-load"],
    )
    add_pair(
        "wave14-zig-stateful-cache", "delta-file-present-vs-missing",
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_stateful_files,
            "args": ["tick"],
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {"env": {"TIER": "pro"}, "fs": {"delta.txt": "5"}, "kv": {"counter": 2}},
            "codeLoadPlan": [[{"path": "policy.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": mf_stateful_files,
            "args": ["tick"],
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {"env": {"TIER": "pro"}, "fs": {}, "kv": {"counter": 2}},
            "codeLoadPlan": [[{"path": "policy.zig"}]],
        },
        tier=5, features=["multifile", "stateful-world", "host-rpc", "code-load"],
    )

    # -------------------------------------------------------------------------
    # 25. Stateful World + HTTP Request Fallback Workflow (2 pairs = 4 tasks)
    # -------------------------------------------------------------------------
    src_http_stateful = """
const std = @import("std");
const host = @import("host.zig");

pub fn run(alloc: std.mem.Allocator, endpoint: []const u8) ![]const u8 {
    const resp = try host.httpGet(alloc, endpoint);
    if (resp.status == 200) {
        try host.kvSet("last_status", "ok");
        try host.fsWriteText("cache.txt", resp.body);
        return resp.body;
    }
    try host.kvSet("last_status", "fallback");
    if (try host.fsExists("cache.txt")) {
        return try host.fsReadText(alloc, "cache.txt");
    }
    return "empty";
}
""".strip()
    add_pair(
        "wave14-zig-stateful-http", "http-200-vs-503-cache-hit",
        {
            "entry": "run", "args": ["https://api.local/v1/cfg"], "source": src_http_stateful,
            "worldMode": "stateful",
            "initialWorld": {"fs": {"cache.txt": "cached-v1"}, "kv": {}},
            "fixture": {"calls": [
                {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.local/v1/cfg"}], "status": "fulfilled", "result": {"status": 200, "body": "fresh-v2"}},
            ]},
        },
        {
            "entry": "run", "args": ["https://api.local/v1/cfg"], "source": src_http_stateful,
            "worldMode": "stateful",
            "initialWorld": {"fs": {"cache.txt": "cached-v1"}, "kv": {}},
            "fixture": {"calls": [
                {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.local/v1/cfg"}], "status": "fulfilled", "result": {"status": 503, "body": "down"}},
            ]},
        },
        tier=5, features=["stateful-world", "host-rpc", "http"],
    )
    add_pair(
        "wave14-zig-stateful-http", "http-503-cache-hit-vs-miss",
        {
            "entry": "run", "args": ["https://api.local/v1/cfg"], "source": src_http_stateful,
            "worldMode": "stateful",
            "initialWorld": {"fs": {"cache.txt": "stale-ok"}, "kv": {}},
            "fixture": {"calls": [
                {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.local/v1/cfg"}], "status": "fulfilled", "result": {"status": 503, "body": "err"}},
            ]},
        },
        {
            "entry": "run", "args": ["https://api.local/v1/cfg"], "source": src_http_stateful,
            "worldMode": "stateful",
            "initialWorld": {"fs": {}, "kv": {}},
            "fixture": {"calls": [
                {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.local/v1/cfg"}], "status": "fulfilled", "result": {"status": 503, "body": "err"}},
            ]},
        },
        tier=5, features=["stateful-world", "host-rpc", "http"],
    )

    return specs


def _final_visible_sig(exported: dict[str, Any]) -> str:
    msg = exported["messages"][-1]
    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                return str(part.get("text") or "")
    return str(content or "")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Wave 14 Native Zig dataset (sequential, low RAM).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "zig.jsonl"

    specs = build_zig_specs()
    rows: list[dict[str, Any]] = []
    pair_sigs: dict[str, list[tuple[str, str]]] = {}
    families: set[str] = set()
    exec_kinds: Counter[str] = Counter()

    for idx, spec in enumerate(specs, start=1):
        exported = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        if not exported["metadata"].get("native2xVerified"):
            raise RuntimeError(f"native2xVerified false on {spec['id']}")
        if not exported["metadata"].get("traceParityVerified"):
            raise RuntimeError(f"traceParityVerified false on {spec['id']}")
        if not exported["metadata"].get("traceAudit", {}).get("replayVerified"):
            raise RuntimeError(f"replayVerified false on {spec['id']}")

        pid = exported["metadata"]["pairId"]
        exported["split_component"] = f"{exported['family']}::{pid}"
        exported["taskHash"] = _sha256(_json_compact(exported["task"]))
        rows.append(exported)
        families.add(exported["family"])
        exec_kinds[exported["task"].get("executionKind", "function")] += 1
        pair_sigs.setdefault(pid, []).append((exported["id"], _final_visible_sig(exported)))

        if idx % 20 == 0 or idx == len(specs):
            print(f"[wave14-zig] {idx}/{len(specs)} exported (families={len(families)})", file=sys.stderr, flush=True)

    # Assert strict divergence on every counterfactual pair
    for pid, members in pair_sigs.items():
        if len(members) != 2:
            raise RuntimeError(f"Pair {pid} has {len(members)} members")
        (id_a, sig_a), (id_b, sig_b) = members
        if sig_a == sig_b:
            raise RuntimeError(f"Non-divergent Zig counterfactual pair {pid}: {id_a} vs {id_b}")

    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")

    print(json.dumps({
        "output": str(out_path),
        "tasks": len(rows),
        "families": len(families),
        "pairs": len(pair_sigs),
        "executionKinds": dict(exec_kinds),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
