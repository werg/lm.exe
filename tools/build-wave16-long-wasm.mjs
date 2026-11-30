#!/usr/bin/env node
import { homedir } from 'node:os';
/**
 * Wave 16 — Long-Context Multi-Function LLVM C -> WASM Tasks (8 tasks, 2 families, 4 causal pairs).
 *
 * Compiles rich multi-function pure-C modules (`__attribute__((noinline))` helpers so the
 * resulting LLVM wasm32-freestanding module has 8–10 real functions and ~8K–20K chars in
 * `compact-ir` and `flat-wat` formats, while staying strictly <= 12K prompt tokens & <= 28K total
 * tokens on Inkling!).
 *
 * Verified 100% via `src/training/tinker-wasm.js` (2x Node V8 execution, linear-memory diff,
 * bijective format roundtrip, live replay audit, and strict pair divergence).
 */

import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {
  compileAndVerifyWasmFormats,
  exportWasmExample,
} from '../src/training/tinker-wasm.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const REPO = resolve(__dirname, '..');
const DEFAULT_OUT_DIR = resolve(REPO, 'runs/wave16-typedfp-longpolyglot');
const ZIG_BIN = existsSync(`${homedir()}/.local/bin/zig`) ? `${homedir()}/.local/bin/zig` : 'zig';
const WASM2WAT_BIN = existsSync('/usr/bin/wasm2wat') ? '/usr/bin/wasm2wat' : 'wasm2wat';

const sha256 = v => createHash('sha256').update(typeof v === 'string' ? v : JSON.stringify(v)).digest('hex');

function u32leHex(vals) {
  const buf = Buffer.alloc(vals.length * 4);
  for (let i = 0; i < vals.length; i++) buf.writeInt32LE(vals[i] | 0, i * 4);
  return buf.toString('hex');
}

function u8Hex(vals) {
  return Buffer.from(vals.map(x => x & 0xff)).toString('hex');
}

function compileCToWat(cSource, exportsList) {
  const td = mkdtempSync(join(tmpdir(), 'w16-long-wasm-'));
  try {
    const cPath = join(td, 'mod.c');
    const wasmPath = join(td, 'mod.wasm');
    writeFileSync(cPath, cSource, 'utf8');
    const args = [
      'cc',
      '-target', 'wasm32-freestanding',
      '-O1',
      '-nostdlib',
      '-Wl,--no-entry',
      '-Wl,-z,stack-size=4096',
      '-Wl,--initial-memory=65536',
      '-Wl,--max-memory=65536',
      ...exportsList.map(e => `-Wl,--export=${e}`),
      cPath,
      '-o', wasmPath,
    ];
    execFileSync(ZIG_BIN, args, {stdio: ['ignore', 'pipe', 'pipe'], timeout: 30000});
    const wat = execFileSync(WASM2WAT_BIN, [wasmPath], {
      stdio: ['ignore', 'pipe', 'pipe'],
      timeout: 15000,
      maxBuffer: 16 * 1024 * 1024,
    }).toString('utf8');
    const wasmBytes = new Uint8Array(readFileSync(wasmPath));
    return {wat, wasmBytes};
  } finally {
    rmSync(td, {recursive: true, force: true});
  }
}

// ============================================================================
// Family 1: Multi-Function Orderbook & Risk Settlement Engine (LLVM C -> WASM)
// ============================================================================
const C_LEDGER_ENGINE = `
#include <stdint.h>
#define NOINLINE __attribute__((noinline))

static NOINLINE uint32_t mix_hash32(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    h = (h ^ (h >> 16)) * 0x45d9f3bu;
    return h ^ (h >> 16);
}

static NOINLINE int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static NOINLINE int32_t compute_fee_bps(int32_t notional, int32_t tier, int32_t is_maker) {
    int32_t base = 25;
    if (tier == 1) base = 18;
    else if (tier == 2) base = 12;
    else if (tier >= 3) base = 6;
    if (is_maker) base -= 4;
    if (notional >= 50000) base -= 2;
    if (base < 1) base = 1;
    return (notional * base) / 10000;
}

static NOINLINE int32_t check_risk_budget(int32_t pos, int32_t delta, int32_t max_abs_pos) {
    int32_t next = pos + delta;
    int32_t abs_next = next < 0 ? -next : next;
    if (abs_next > max_abs_pos) return 0;
    return 1;
}

static NOINLINE int32_t match_limit_order(int32_t side, int32_t qty, int32_t px, int32_t ref_px) {
    if (qty <= 0 || px <= 0) return 0;
    if (side == 1) {
        if (px < ref_px) return 0;
        return qty * ref_px;
    } else {
        if (px > ref_px) return 0;
        return qty * ref_px;
    }
}

static NOINLINE int32_t compute_pnl_mark(int32_t pos, int32_t cash, int32_t mark_px) {
    return cash + pos * mark_px;
}

static NOINLINE int32_t apply_rebate_tier(int32_t total_vol, int32_t fees_paid) {
    int32_t pct = 0;
    if (total_vol >= 20000) pct = 15;
    else if (total_vol >= 10000) pct = 10;
    else if (total_vol >= 4000) pct = 5;
    return (fees_paid * pct) / 100;
}

static NOINLINE void write_report_words(int32_t *out, int32_t filled, int32_t rejected,
                                        int32_t pos, int32_t cash, int32_t net_fees,
                                        int32_t equity, uint32_t digest) {
    out[0] = filled;
    out[1] = rejected;
    out[2] = pos;
    out[3] = cash;
    out[4] = net_fees;
    out[5] = equity;
    out[6] = (int32_t)(digest & 0x7fffffffu);
}

/*
 * Input at in_ptr: n_orders records of 5 int32s each: [side(1=buy,-1=sell), qty, limit_px, tier, is_maker]
 * Writes 7 summary int32 words at out_ptr and returns net equity.
 */
int32_t process_order_batch(const int32_t *in_ptr, int32_t n_orders, int32_t ref_px,
                            int32_t max_abs_pos, int32_t *out_ptr) {
    int32_t pos = 0;
    int32_t cash = 100000;
    int32_t fees = 0;
    int32_t total_vol = 0;
    int32_t filled = 0;
    int32_t rejected = 0;
    uint32_t h = 0x811c9dc5u;

    for (int32_t i = 0; i < n_orders; i++) {
        int32_t side = in_ptr[i * 5 + 0];
        int32_t qty = clamp_i32(in_ptr[i * 5 + 1], 0, 500);
        int32_t px = in_ptr[i * 5 + 2];
        int32_t tier = in_ptr[i * 5 + 3];
        int32_t maker = in_ptr[i * 5 + 4];

        int32_t notional = match_limit_order(side, qty, px, ref_px);
        if (notional <= 0) {
            rejected++;
            h = mix_hash32(h, (uint32_t)(i * 17 + 1));
            continue;
        }
        int32_t delta = side == 1 ? qty : -qty;
        if (!check_risk_budget(pos, delta, max_abs_pos)) {
            rejected++;
            h = mix_hash32(h, (uint32_t)(i * 17 + 2));
            continue;
        }
        int32_t fee = compute_fee_bps(notional, tier, maker);
        pos += delta;
        cash += (side == 1 ? -notional : notional) - fee;
        fees += fee;
        total_vol += notional;
        filled++;
        h = mix_hash32(h, (uint32_t)(notional ^ (fee << 8) ^ (pos & 0xff)));
    }

    int32_t rebate = apply_rebate_tier(total_vol, fees);
    int32_t net_fees = fees - rebate;
    cash += rebate;
    int32_t equity = compute_pnl_mark(pos, cash, ref_px);
    write_report_words(out_ptr, filled, rejected, pos, cash, net_fees, equity, h);
    return equity;
}
`;

// ============================================================================
// Family 2: Multi-Function Telemetry Frame Decoder, Delta Codec & Router
// ============================================================================
const C_PACKET_CODEC = `
#include <stdint.h>
#define NOINLINE __attribute__((noinline))

static NOINLINE uint32_t fnv1a_bytes(const uint8_t *buf, int32_t len) {
    uint32_t h = 2166136261u;
    for (int32_t i = 0; i < len; i++) {
        h ^= (uint32_t)buf[i];
        h *= 16777619u;
    }
    return h;
}

static NOINLINE int32_t zigzag_decode(uint32_t u) {
    return (int32_t)((u >> 1) ^ (uint32_t)(-(int32_t)(u & 1u)));
}

static NOINLINE int32_t read_uvarint(const uint8_t *buf, int32_t pos, int32_t end, uint32_t *out_val) {
    uint32_t val = 0;
    int32_t shift = 0;
    while (pos < end && shift < 28) {
        uint8_t b = buf[pos++];
        val |= ((uint32_t)(b & 0x7fu)) << shift;
        if ((b & 0x80u) == 0) {
            *out_val = val;
            return pos;
        }
        shift += 7;
    }
    return -1;
}

static NOINLINE int32_t decode_delta_series(const uint8_t *src, int32_t len, int32_t *dst, int32_t max_out) {
    int32_t pos = 0;
    int32_t count = 0;
    int32_t acc = 0;
    while (pos < len && count < max_out) {
        uint32_t u = 0;
        int32_t next = read_uvarint(src, pos, len, &u);
        if (next < 0) return -1;
        pos = next;
        acc += zigzag_decode(u);
        dst[count++] = acc;
    }
    return count;
}

static NOINLINE int32_t smooth_series(const int32_t *vals, int32_t count, int32_t alpha_num, int32_t *out_vals) {
    if (count <= 0) return 0;
    int32_t ema = vals[0] * 16;
    out_vals[0] = vals[0];
    int32_t peak = vals[0];
    for (int32_t i = 1; i < count; i++) {
        ema = (alpha_num * vals[i] * 16 + (16 - alpha_num) * ema) / 16;
        int32_t cur = ema / 16;
        out_vals[i] = cur;
        if (cur > peak) peak = cur;
    }
    return peak;
}

static NOINLINE int32_t classify_telemetry_route(int32_t flags, int32_t peak, int32_t count) {
    int32_t priority = (flags & 0x03);
    int32_t compress = (flags & 0x04) ? 1 : 0;
    if (peak >= 120 || priority == 3) return 30 + compress;
    if (peak >= 60 && count >= 4) return 20 + priority;
    return 10 + priority + compress;
}

static NOINLINE int32_t compute_series_energy(const int32_t *vals, int32_t count) {
    int32_t sum = 0;
    for (int32_t i = 0; i < count; i++) {
        int32_t v = vals[i];
        sum += v < 0 ? -v : v;
    }
    return sum;
}

/*
 * Frame layout at frame_ptr:
 *   byte 0: magic (must be 0xA5)
 *   byte 1: flags
 *   byte 2: alpha_num (1..15)
 *   byte 3: payload_len
 *   bytes 4..(4+payload_len-1): zigzag varint delta payload
 * Writes decoded & smoothed ints to scratch_ptr, summary 5 words to out_ptr.
 * Returns route code * 1000 + energy (or negative error code).
 */
int32_t decode_telemetry_frame(const uint8_t *frame_ptr, int32_t total_len,
                               int32_t *scratch_ptr, int32_t *out_ptr) {
    if (total_len < 4 || frame_ptr[0] != 0xA5u) {
        out_ptr[0] = -1;
        return -1;
    }
    int32_t flags = (int32_t)frame_ptr[1];
    int32_t alpha = (int32_t)frame_ptr[2];
    if (alpha < 1) alpha = 1;
    if (alpha > 15) alpha = 15;
    int32_t plen = (int32_t)frame_ptr[3];
    if (4 + plen > total_len) {
        out_ptr[0] = -2;
        return -2;
    }
    const uint8_t *payload = frame_ptr + 4;
    uint32_t csum = fnv1a_bytes(payload, plen);
    int32_t *raw_vals = scratch_ptr;
    int32_t *smooth_vals = scratch_ptr + 32;
    int32_t count = decode_delta_series(payload, plen, raw_vals, 32);
    if (count <= 0) {
        out_ptr[0] = -3;
        return -3;
    }
    int32_t peak = smooth_series(raw_vals, count, alpha, smooth_vals);
    int32_t energy = compute_series_energy(smooth_vals, count);
    int32_t route = classify_telemetry_route(flags, peak, count);
    out_ptr[0] = count;
    out_ptr[1] = peak;
    out_ptr[2] = energy;
    out_ptr[3] = route;
    out_ptr[4] = (int32_t)(csum & 0x7fffffffu);
    return route * 1000 + energy;
}
`;

async function main() {
  mkdirSync(DEFAULT_OUT_DIR, {recursive: true});
  const outPath = join(DEFAULT_OUT_DIR, 'long-wasm.jsonl');

  const ledgerComp = compileCToWat(C_LEDGER_ENGINE, ['process_order_batch']);
  const ledgerFmts = compileAndVerifyWasmFormats(ledgerComp.wat);
  const packetComp = compileCToWat(C_PACKET_CODEC, ['decode_telemetry_frame']);
  const packetFmts = compileAndVerifyWasmFormats(packetComp.wat);

  console.error(
    `[wave16-long-wasm] ledger chars: compact-ir=${ledgerFmts.compactIr.length}, flat-wat=${ledgerFmts.flatWat.length}; ` +
    `packet chars: compact-ir=${packetFmts.compactIr.length}, flat-wat=${packetFmts.flatWat.length}`
  );

  const IN_PTR = 49152;
  const SCRATCH_PTR = 49664;
  const OUT_PTR = 50176;

  // ZigZag helper for JS: (n << 1) ^ (n >> 31)
  const zz = n => ((n << 1) ^ (n >> 31)) >>> 0;
  function encodeVarints(deltas) {
    const out = [];
    for (const d of deltas) {
      let u = zz(d);
      while (u >= 0x80) {
        out.push((u & 0x7f) | 0x80);
        u >>>= 7;
      }
      out.push(u & 0x7f);
    }
    return out;
  }

  const ordersA = [
    1, 40, 105, 1, 1,
    1, 35, 102, 2, 0,
    -1, 20, 98, 2, 1,
    1, 60, 99, 1, 0,
    -1, 15, 100, 3, 1,
  ];
  const ordersB = [
    1, 40, 105, 1, 1,
    1, 35, 102, 2, 0,
    -1, 20, 98, 2, 1,
    1, 60, 101, 1, 0,
    -1, 15, 100, 3, 1,
  ];

  const payload1 = encodeVarints([25, 40, -15, 55, 30, -20]);
  const payload2 = encodeVarints([25, 40, -15, 10, -25, 15]);
  const frame1A = [0xA5, 0x05, 8, payload1.length, ...payload1];
  const frame1B = [0xA5, 0x03, 12, payload2.length, ...payload2];
  const frame2A = [0xA5, 0x01, 10, payload2.length, ...payload2];
  const frame2B = [0xA4, 0x01, 10, payload2.length, ...payload2]; // bad magic

  const pairs = [
    // Family 1: ledger-engine (2 pairs = 4 tasks: 2 compact-ir + 2 flat-wat)
    {
      family: 'wave16-long-wasm-ledger-engine',
      pairId: 'wave16-long-wasm-pair:ledger-refpx:001',
      a: {
        id: 'wasm-w16-long-ledger-001',
        format: 'compact-ir',
        wat: ledgerComp.wat,
        entry: 'process_order_batch',
        args: [IN_PTR, 5, 100, 90, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u32leHex(ordersA)}],
      },
      b: {
        id: 'wasm-w16-long-ledger-002',
        format: 'compact-ir',
        wat: ledgerComp.wat,
        entry: 'process_order_batch',
        args: [IN_PTR, 5, 100, 90, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u32leHex(ordersB)}],
      },
    },
    {
      family: 'wave16-long-wasm-ledger-engine',
      pairId: 'wave16-long-wasm-pair:ledger-riskcap:002',
      a: {
        id: 'wasm-w16-long-ledger-003',
        format: 'flat-wat',
        wat: ledgerComp.wat,
        entry: 'process_order_batch',
        args: [IN_PTR, 5, 101, 120, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u32leHex(ordersB)}],
      },
      b: {
        id: 'wasm-w16-long-ledger-004',
        format: 'flat-wat',
        wat: ledgerComp.wat,
        entry: 'process_order_batch',
        args: [IN_PTR, 5, 101, 50, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u32leHex(ordersB)}],
      },
    },
    // Family 2: packet-codec (2 pairs = 4 tasks: 2 compact-ir + 2 flat-wat)
    {
      family: 'wave16-long-wasm-packet-codec',
      pairId: 'wave16-long-wasm-pair:packet-series:003',
      a: {
        id: 'wasm-w16-long-packet-005',
        format: 'compact-ir',
        wat: packetComp.wat,
        entry: 'decode_telemetry_frame',
        args: [IN_PTR, frame1A.length, SCRATCH_PTR, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u8Hex(frame1A)}],
      },
      b: {
        id: 'wasm-w16-long-packet-006',
        format: 'compact-ir',
        wat: packetComp.wat,
        entry: 'decode_telemetry_frame',
        args: [IN_PTR, frame1B.length, SCRATCH_PTR, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u8Hex(frame1B)}],
      },
    },
    {
      family: 'wave16-long-wasm-packet-codec',
      pairId: 'wave16-long-wasm-pair:packet-magic:004',
      a: {
        id: 'wasm-w16-long-packet-007',
        format: 'flat-wat',
        wat: packetComp.wat,
        entry: 'decode_telemetry_frame',
        args: [IN_PTR, frame2A.length, SCRATCH_PTR, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u8Hex(frame2A)}],
      },
      b: {
        id: 'wasm-w16-long-packet-008',
        format: 'flat-wat',
        wat: packetComp.wat,
        entry: 'decode_telemetry_frame',
        args: [IN_PTR, frame2B.length, SCRATCH_PTR, OUT_PTR],
        initialMemory: [{offset: IN_PTR, hex: u8Hex(frame2B)}],
      },
    },
  ];

  const rows = [];
  for (const p of pairs) {
    const pairRows = [];
    for (const [role, item] of [['base', p.a], ['counterfactual', p.b]]) {
      const taskSpec = {
        id: item.id,
        family: p.family,
        language: 'wasm',
        format: item.format,
        wat: item.wat,
        entry: item.entry,
        args: item.args,
        initialMemory: item.initialMemory,
        tier: 5,
        features: ['wasm', 'llvm-wasm', 'long-context-polyglot', item.format, 'wave16'],
        metadata: {
          track: 'wave16-long-polyglot',
          language: 'wasm',
          pairId: p.pairId,
          pairRole: role,
          tier: 5,
          longContextPolyglot: true,
        },
      };
      const exported = await exportWasmExample(taskSpec, {traceFormat: 'compact', reasoningChannel: 'thinking'});
      exported.split = 'train';
      exported.split_component = `wave16:long-polyglot:wasm:${p.family}`;
      exported.taskHash = sha256(JSON.stringify(exported.task));
      rows.push(exported);
      pairRows.push(exported);
    }
    const sigA = JSON.stringify(pairRows[0].messages[pairRows[0].messages.length - 1]);
    const sigB = JSON.stringify(pairRows[1].messages[pairRows[1].messages.length - 1]);
    if (sigA === sigB) {
      throw new Error(`Non-divergent WASM pair: ${p.pairId}`);
    }
  }

  writeFileSync(outPath, rows.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8');
  console.log(JSON.stringify({
    language: 'wasm',
    output: outPath,
    totalTasks: rows.length,
    uniqueFamilies: new Set(rows.map(r => r.family)).size,
    causalPairs: pairs.length,
    formats: rows.reduce((acc, r) => {
      const f = r.task.format;
      acc[f] = (acc[f] || 0) + 1;
      return acc;
    }, {}),
  }, null, 2));
}

await main();
