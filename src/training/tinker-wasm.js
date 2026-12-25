// First-class WebAssembly (WASM) execution, lossless flat-WAT & compact-IR
// renderings, succinct semantic checkpoint tracer, 2x native V8 verification,
// and live Tinker grading session with host/WASI tools & commutative read batching.
import {execFileSync} from 'node:child_process';
import {createHash, randomUUID} from 'node:crypto';
import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {isDeepStrictEqual} from 'node:util';

export const TINKER_WASM_SCHEMA = 'readable-wasm-execution/1';
export const WASM_SOURCE_FORMATS = Object.freeze(['flat-wat', 'compact-ir']);
const WASM_CONTEXT_HANDOVER_OPERATION = 'context.handover';
const WASM_CONTEXT_HANDOVER_TOOL_SPEC = Object.freeze({
  type: 'function',
  function: {
    name: WASM_CONTEXT_HANDOVER_OPERATION,
    description:
      'Compact prior execution history into a structured handover checkpoint so long executions continue in a fresh context window without losing live linear-memory/local state or repeating completed host calls.',
    parameters: {
      type: 'object',
      properties: {
        state: {
          type: 'string',
          description: 'Structured summary of live locals/globals/linear-memory state, completed host calls, and exact next instruction/step.',
        },
        aliases: {
          description: 'Optional notes on live memory regions/mutations.',
        },
        load: {
          type: 'array',
          description: 'Optional empty list or code-slice directives.',
        },
        drop_previous_code: {
          type: 'boolean',
          description: 'Whether to keep the compacted prompt concise (default true).',
        },
      },
      required: ['state'],
    },
  },
});

function isWasmHandoverEnabled(prepared) {
  return Boolean(
    prepared?.enableContextHandover === true ||
    prepared?.task?.enableContextHandover === true ||
    (Number.isSafeInteger(prepared?.handoverPressureTokens) && prepared.handoverPressureTokens > 0) ||
    (Number.isSafeInteger(prepared?.task?.handoverPressureTokens) && prepared.task.handoverPressureTokens > 0) ||
    (Array.isArray(prepared?.declaredTools) && prepared.declaredTools.includes(WASM_CONTEXT_HANDOVER_OPERATION)),
  );
}

const own = Object.hasOwn;
const clone = structuredClone;
const plain = v => v !== null && typeof v === 'object' && !Array.isArray(v) &&
  [Object.prototype, null].includes(Object.getPrototypeOf(v));
const demand = (cond, msg) => { if (!cond) throw new TypeError(msg); };
const sha256 = v => createHash('sha256').update(typeof v === 'string' || Buffer.isBuffer(v) || v instanceof Uint8Array ? v : JSON.stringify(v)).digest('hex');

const MASK32 = 0xffffffffn;
const MASK64 = 0xffffffffffffffffn;
const SIGN64 = 0x8000000000000000n;
const MAX_I64 = 0x7fffffffffffffffn;
const MIN_I64 = -0x8000000000000000n;
const PAGE_SIZE = 65536;

// ==================== WABT Tooling (wat2wasm / wasm2wat) ====================

function withTempDir(fn) {
  const dir = mkdtempSync(join(tmpdir(), 'tinker-wasm-'));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, {recursive: true, force: true});
  }
}

export function watToWasm(watSource, {debugNames = true} = {}) {
  demand(typeof watSource === 'string' && watSource.trim().length > 0, 'WAT source must be a non-empty string');
  return withTempDir(dir => {
    const inPath = join(dir, 'mod.wat');
    const outPath = join(dir, 'mod.wasm');
    writeFileSync(inPath, watSource, 'utf8');
    const args = [inPath, '-o', outPath];
    if (debugNames) args.push('--debug-names');
    execFileSync('wat2wasm', args, {stdio: ['ignore', 'pipe', 'pipe'], timeout: 15000});
    return new Uint8Array(readFileSync(outPath));
  });
}

export function wasmToFlatWat(wasmBytes, {generateNames = false} = {}) {
  const buf = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  return withTempDir(dir => {
    const inPath = join(dir, 'mod.wasm');
    writeFileSync(inPath, buf);
    const args = [inPath];
    if (generateNames) args.push('--generate-names');
    return execFileSync('wasm2wat', args, {stdio: ['ignore', 'pipe', 'pipe'], timeout: 15000, maxBuffer: 16 * 1024 * 1024}).toString('utf8').trim();
  });
}

export function wasmToFoldedWat(wasmBytes, {generateNames = false} = {}) {
  const buf = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  return withTempDir(dir => {
    const inPath = join(dir, 'mod.wasm');
    writeFileSync(inPath, buf);
    const args = ['-f', inPath];
    if (generateNames) args.push('--generate-names');
    return execFileSync('wasm2wat', args, {stdio: ['ignore', 'pipe', 'pipe'], timeout: 15000, maxBuffer: 16 * 1024 * 1024}).toString('utf8').trim();
  });
}

// ==================== Readable WASM Value Codec ====================

export function encodeWasmScalar(value) {
  if (value === undefined || value === null) return null;
  if (typeof value === 'bigint') return {$js: 'bigint', value: value.toString()};
  if (typeof value === 'number') {
    if (Number.isNaN(value)) return {$js: 'NaN'};
    if (Object.is(value, -0)) return {$js: '-0'};
    if (value === Infinity) return {$js: 'Infinity'};
    if (value === -Infinity) return {$js: '-Infinity'};
    return value;
  }
  if (typeof value === 'string' || typeof value === 'boolean') return value;
  if (Array.isArray(value)) return value.map(encodeWasmScalar);
  if (plain(value)) {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = encodeWasmScalar(v);
    return out;
  }
  throw new TypeError(`Unsupported WASM readable scalar: ${typeof value}`);
}

export function decodeWasmScalar(value) {
  if (value === null || value === undefined) return value;
  if (typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean' || typeof value === 'bigint') return value;
  if (Array.isArray(value)) return value.map(decodeWasmScalar);
  if (plain(value) && own(value, '$js')) {
    switch (value.$js) {
      case 'undefined': return undefined;
      case 'NaN': return NaN;
      case '-0': return -0;
      case 'Infinity': return Infinity;
      case '-Infinity': return -Infinity;
      case 'bigint':
        demand(typeof value.value === 'string' && /^-?\d+$/.test(value.value), 'Invalid bigint value');
        return BigInt(value.value);
      default:
        throw new TypeError(`Unsupported $js tag in WASM scalar: ${value.$js}`);
    }
  }
  if (plain(value)) {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = decodeWasmScalar(v);
    return out;
  }
  throw new TypeError('Invalid WASM readable value');
}

export function wasmValuesEqual(a, b) {
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
    return a.every((v, i) => wasmValuesEqual(v, b[i]));
  }
  if (typeof a === 'number' && typeof b === 'number') {
    if (Number.isNaN(a) && Number.isNaN(b)) return true;
    return Object.is(a, b);
  }
  return a === b;
}

export function formatWasmVal(v, type = null) {
  if (v === null || v === undefined) return '()';
  if (typeof v === 'bigint') return v.toString() + 'n';
  if (typeof v === 'number') {
    if (Number.isNaN(v)) return 'NaN';
    if (Object.is(v, -0)) return '-0';
    if (!Number.isFinite(v)) return v > 0 ? 'Infinity' : '-Infinity';
    return String(v);
  }
  if (Array.isArray(v)) return '[' + v.map(x => formatWasmVal(x)).join(', ') + ']';
  return JSON.stringify(v);
}

// ==================== Trap Normalization ====================

export class WasmTrapError extends Error {
  constructor(category, detail = '') {
    super(detail ? `${category}: ${detail}` : category);
    this.name = 'WasmTrapError';
    this.category = category;
  }
}

export function normalizeV8Trap(err) {
  if (err instanceof WasmTrapError) return err.category;
  const msg = String(err?.message ?? err ?? '').toLowerCase();
  if (msg.includes('unreachable')) return 'unreachable';
  if (msg.includes('divide by zero') || msg.includes('remainder by zero')) return 'integer divide by zero';
  if (msg.includes('divide result unrepresentable') || msg.includes('integer overflow')) return 'integer overflow';
  if (msg.includes('float unrepresentable') || msg.includes('invalid conversion')) return 'invalid conversion to integer';
  if (msg.includes('memory access out of bounds') || msg.includes('out of bounds memory')) return 'out of bounds memory access';
  if (msg.includes('table index is out of bounds') || msg.includes('undefined element')) return 'undefined element';
  if (msg.includes('null function') || msg.includes('function signature mismatch') || msg.includes('indirect call type mismatch')) {
    return 'indirect call type mismatch';
  }
  if (msg.includes('call stack') || msg.includes('stack overflow')) return 'call stack exhausted';
  return msg || 'trap';
}

// ==================== WASM Binary Decoder ====================

const VALTYPE_MAP = {0x7f: 'i32', 0x7e: 'i64', 0x7d: 'f32', 0x7c: 'f64', 0x70: 'funcref', 0x6f: 'externref'};

class BinReader {
  constructor(bytes, start = 0, end = bytes.length) {
    this.bytes = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    this.view = new DataView(this.bytes.buffer, this.bytes.byteOffset, this.bytes.byteLength);
    this.pos = start;
    this.end = end;
  }
  eof() { return this.pos >= this.end; }
  u8() {
    if (this.pos >= this.end) throw new RangeError('Unexpected EOF in WASM binary');
    return this.bytes[this.pos++];
  }
  slice(n) {
    if (this.pos + n > this.end) throw new RangeError('Unexpected EOF slicing WASM binary');
    const out = this.bytes.subarray(this.pos, this.pos + n);
    this.pos += n;
    return out;
  }
  u32() {
    let result = 0, shift = 0;
    while (true) {
      const b = this.u8();
      result |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) return result >>> 0;
      shift += 7;
    }
  }
  s32() {
    let result = 0, shift = 0, b;
    do {
      b = this.u8();
      result |= (b & 0x7f) << shift;
      shift += 7;
    } while (b & 0x80);
    if (shift < 32 && (b & 0x40)) result |= (~0 << shift);
    return result | 0;
  }
  s64() {
    let result = 0n, shift = 0n, b;
    do {
      b = this.u8();
      result |= BigInt(b & 0x7f) << shift;
      shift += 7n;
    } while (b & 0x80);
    if (shift < 64n && (b & 0x40)) result |= (~0n << shift);
    return BigInt.asIntN(64, result);
  }
  s33() {
    let result = 0, shift = 0, b;
    do {
      b = this.u8();
      result |= (b & 0x7f) << shift;
      shift += 7;
    } while (b & 0x80);
    if (shift < 32 && (b & 0x40)) result |= (~0 << shift);
    return result;
  }
  f32() {
    const val = this.view.getFloat32(this.pos, true);
    this.pos += 4;
    return val;
  }
  f64() {
    const val = this.view.getFloat64(this.pos, true);
    this.pos += 8;
    return val;
  }
  str() {
    const len = this.u32();
    return Buffer.from(this.slice(len)).toString('utf8');
  }
  valtype() {
    const b = this.u8();
    const t = VALTYPE_MAP[b];
    if (!t) throw new TypeError(`Unsupported WASM value type 0x${b.toString(16)}`);
    return t;
  }
  limits() {
    const flags = this.u8();
    const min = this.u32();
    const max = (flags & 1) ? this.u32() : null;
    return {min, max};
  }
  blocktype() {
    const b = this.bytes[this.pos];
    if (b === 0x40) { this.pos++; return {kind: 'empty', params: [], results: []}; }
    if (VALTYPE_MAP[b]) { this.pos++; return {kind: 'val', params: [], results: [VALTYPE_MAP[b]]}; }
    const typeIdx = this.s33();
    return {kind: 'typeIdx', typeIdx};
  }
}

const SIMPLE_OPCODES = new Map([
  [0x00, 'unreachable'], [0x01, 'nop'], [0x0f, 'return'], [0x1a, 'drop'], [0x1b, 'select'],
  [0x45, 'i32.eqz'], [0x46, 'i32.eq'], [0x47, 'i32.ne'], [0x48, 'i32.lt_s'], [0x49, 'i32.lt_u'],
  [0x4a, 'i32.gt_s'], [0x4b, 'i32.gt_u'], [0x4c, 'i32.le_s'], [0x4d, 'i32.le_u'], [0x4e, 'i32.ge_s'], [0x4f, 'i32.ge_u'],
  [0x50, 'i64.eqz'], [0x51, 'i64.eq'], [0x52, 'i64.ne'], [0x53, 'i64.lt_s'], [0x54, 'i64.lt_u'],
  [0x55, 'i64.gt_s'], [0x56, 'i64.gt_u'], [0x57, 'i64.le_s'], [0x58, 'i64.le_u'], [0x59, 'i64.ge_s'], [0x5a, 'i64.ge_u'],
  [0x5b, 'f32.eq'], [0x5c, 'f32.ne'], [0x5d, 'f32.lt'], [0x5e, 'f32.gt'], [0x5f, 'f32.le'], [0x60, 'f32.ge'],
  [0x61, 'f64.eq'], [0x62, 'f64.ne'], [0x63, 'f64.lt'], [0x64, 'f64.gt'], [0x65, 'f64.le'], [0x66, 'f64.ge'],
  [0x67, 'i32.clz'], [0x68, 'i32.ctz'], [0x69, 'i32.popcnt'],
  [0x6a, 'i32.add'], [0x6b, 'i32.sub'], [0x6c, 'i32.mul'], [0x6d, 'i32.div_s'], [0x6e, 'i32.div_u'],
  [0x6f, 'i32.rem_s'], [0x70, 'i32.rem_u'], [0x71, 'i32.and'], [0x72, 'i32.or'], [0x73, 'i32.xor'],
  [0x74, 'i32.shl'], [0x75, 'i32.shr_s'], [0x76, 'i32.shr_u'], [0x77, 'i32.rotl'], [0x78, 'i32.rotr'],
  [0x79, 'i64.clz'], [0x7a, 'i64.ctz'], [0x7b, 'i64.popcnt'],
  [0x7c, 'i64.add'], [0x7d, 'i64.sub'], [0x7e, 'i64.mul'], [0x7f, 'i64.div_s'], [0x80, 'i64.div_u'],
  [0x81, 'i64.rem_s'], [0x82, 'i64.rem_u'], [0x83, 'i64.and'], [0x84, 'i64.or'], [0x85, 'i64.xor'],
  [0x86, 'i64.shl'], [0x87, 'i64.shr_s'], [0x88, 'i64.shr_u'], [0x89, 'i64.rotl'], [0x8a, 'i64.rotr'],
  [0x8b, 'f32.abs'], [0x8c, 'f32.neg'], [0x8d, 'f32.ceil'], [0x8e, 'f32.floor'], [0x8f, 'f32.trunc'], [0x90, 'f32.nearest'], [0x91, 'f32.sqrt'],
  [0x92, 'f32.add'], [0x93, 'f32.sub'], [0x94, 'f32.mul'], [0x95, 'f32.div'], [0x96, 'f32.min'], [0x97, 'f32.max'], [0x98, 'f32.copysign'],
  [0x99, 'f64.abs'], [0x9a, 'f64.neg'], [0x9b, 'f64.ceil'], [0x9c, 'f64.floor'], [0x9d, 'f64.trunc'], [0x9e, 'f64.nearest'], [0x9f, 'f64.sqrt'],
  [0xa0, 'f64.add'], [0xa1, 'f64.sub'], [0xa2, 'f64.mul'], [0xa3, 'f64.div'], [0xa4, 'f64.min'], [0xa5, 'f64.max'], [0xa6, 'f64.copysign'],
  [0xa7, 'i32.wrap_i64'],
  [0xa8, 'i32.trunc_f32_s'], [0xa9, 'i32.trunc_f32_u'], [0xaa, 'i32.trunc_f64_s'], [0xab, 'i32.trunc_f64_u'],
  [0xac, 'i64.extend_i32_s'], [0xad, 'i64.extend_i32_u'],
  [0xae, 'i64.trunc_f32_s'], [0xaf, 'i64.trunc_f32_u'], [0xb0, 'i64.trunc_f64_s'], [0xb1, 'i64.trunc_f64_u'],
  [0xb2, 'f32.convert_i32_s'], [0xb3, 'f32.convert_i32_u'], [0xb4, 'f32.convert_i64_s'], [0xb5, 'f32.convert_i64_u'], [0xb6, 'f32.demote_f64'],
  [0xb7, 'f64.convert_i32_s'], [0xb8, 'f64.convert_i32_u'], [0xb9, 'f64.convert_i64_s'], [0xba, 'f64.convert_i64_u'], [0xbb, 'f64.promote_f32'],
  [0xbc, 'i32.reinterpret_f32'], [0xbd, 'i64.reinterpret_f64'], [0xbe, 'f32.reinterpret_i32'], [0xbf, 'f64.reinterpret_i64'],
  [0xc0, 'i32.extend8_s'], [0xc1, 'i32.extend16_s'], [0xc2, 'i64.extend8_s'], [0xc3, 'i64.extend16_s'], [0xc4, 'i64.extend32_s'],
]);

const MEM_OPCODES = new Map([
  [0x28, ['i32.load', 4]], [0x29, ['i64.load', 8]], [0x2a, ['f32.load', 4]], [0x2b, ['f64.load', 8]],
  [0x2c, ['i32.load8_s', 1]], [0x2d, ['i32.load8_u', 1]], [0x2e, ['i32.load16_s', 2]], [0x2f, ['i32.load16_u', 2]],
  [0x30, ['i64.load8_s', 1]], [0x31, ['i64.load8_u', 1]], [0x32, ['i64.load16_s', 2]], [0x33, ['i64.load16_u', 2]],
  [0x34, ['i64.load32_s', 4]], [0x35, ['i64.load32_u', 4]],
  [0x36, ['i32.store', 4]], [0x37, ['i64.store', 8]], [0x38, ['f32.store', 4]], [0x39, ['f64.store', 8]],
  [0x3a, ['i32.store8', 1]], [0x3b, ['i32.store16', 2]], [0x3c, ['i64.store8', 1]], [0x3d, ['i64.store16', 2]], [0x3e, ['i64.store32', 4]],
]);

const FC_SAT_OPCODES = new Map([
  [0, 'i32.trunc_sat_f32_s'], [1, 'i32.trunc_sat_f32_u'], [2, 'i32.trunc_sat_f64_s'], [3, 'i32.trunc_sat_f64_u'],
  [4, 'i64.trunc_sat_f32_s'], [5, 'i64.trunc_sat_f32_u'], [6, 'i64.trunc_sat_f64_s'], [7, 'i64.trunc_sat_f64_u'],
]);

function decodeInstructions(reader, types) {
  function resolveBlockType(bt) {
    if (bt.kind === 'typeIdx') {
      const t = types[bt.typeIdx];
      return {params: t.params, results: t.results, typeIdx: bt.typeIdx};
    }
    return {params: bt.params, results: bt.results, typeIdx: null};
  }
  function parseBlock(stopOnElse = false) {
    const body = [];
    while (!reader.eof()) {
      const op = reader.u8();
      if (op === 0x0b) return {body, hitElse: false};
      if (op === 0x05) {
        if (!stopOnElse) throw new TypeError('Unexpected else opcode');
        return {body, hitElse: true};
      }
      if (op === 0x02 || op === 0x03) {
        const bt = resolveBlockType(reader.blocktype());
        const inner = parseBlock(false);
        body.push({op: op === 0x02 ? 'block' : 'loop', blockType: bt, body: inner.body});
      } else if (op === 0x04) {
        const bt = resolveBlockType(reader.blocktype());
        const thenPart = parseBlock(true);
        const elseBody = thenPart.hitElse ? parseBlock(false).body : [];
        body.push({op: 'if', blockType: bt, thenBody: thenPart.body, elseBody});
      } else if (op === 0x0c) {
        body.push({op: 'br', depth: reader.u32()});
      } else if (op === 0x0d) {
        body.push({op: 'br_if', depth: reader.u32()});
      } else if (op === 0x0e) {
        const count = reader.u32();
        const targets = [];
        for (let i = 0; i < count; i++) targets.push(reader.u32());
        const defaultTarget = reader.u32();
        body.push({op: 'br_table', targets, defaultTarget});
      } else if (op === 0x10) {
        body.push({op: 'call', funcIdx: reader.u32()});
      } else if (op === 0x11) {
        const typeIdx = reader.u32();
        const tableIdx = reader.u32();
        body.push({op: 'call_indirect', typeIdx, tableIdx});
      } else if (op === 0x1c) {
        const n = reader.u32();
        const valTypes = [];
        for (let i = 0; i < n; i++) valTypes.push(reader.valtype());
        body.push({op: 'select', valTypes});
      } else if (op >= 0x20 && op <= 0x24) {
        const names = ['local.get', 'local.set', 'local.tee', 'global.get', 'global.set'];
        body.push({op: names[op - 0x20], idx: reader.u32()});
      } else if (MEM_OPCODES.has(op)) {
        const [name, width] = MEM_OPCODES.get(op);
        const align = reader.u32();
        const offset = reader.u32();
        body.push({op: name, align, offset, width});
      } else if (op === 0x3f) {
        const memIdx = reader.u8();
        body.push({op: 'memory.size', memIdx});
      } else if (op === 0x40) {
        const memIdx = reader.u8();
        body.push({op: 'memory.grow', memIdx});
      } else if (op === 0x41) {
        body.push({op: 'i32.const', value: reader.s32()});
      } else if (op === 0x42) {
        body.push({op: 'i64.const', value: reader.s64()});
      } else if (op === 0x43) {
        body.push({op: 'f32.const', value: reader.f32()});
      } else if (op === 0x44) {
        body.push({op: 'f64.const', value: reader.f64()});
      } else if (op === 0xfc) {
        const sub = reader.u32();
        if (FC_SAT_OPCODES.has(sub)) {
          body.push({op: FC_SAT_OPCODES.get(sub)});
        } else if (sub === 10) {
          const dstMem = reader.u8(), srcMem = reader.u8();
          body.push({op: 'memory.copy', dstMem, srcMem});
        } else if (sub === 11) {
          const memIdx = reader.u8();
          body.push({op: 'memory.fill', memIdx});
        } else {
          throw new TypeError(`Unsupported 0xfc sub-opcode ${sub}`);
        }
      } else if (SIMPLE_OPCODES.has(op)) {
        body.push({op: SIMPLE_OPCODES.get(op)});
      } else {
        throw new TypeError(`Unsupported WASM opcode 0x${op.toString(16)}`);
      }
    }
    throw new TypeError('Missing end opcode in WASM function body');
  }
  return parseBlock(false).body;
}

export function parseWasmBinary(wasmBytes) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  const r = new BinReader(bytes);
  const magic = r.slice(4);
  if (magic[0] !== 0x00 || magic[1] !== 0x61 || magic[2] !== 0x73 || magic[3] !== 0x6d) {
    throw new TypeError('Invalid WASM magic header');
  }
  const version = r.slice(4);
  if (version[0] !== 1 || version[1] !== 0 || version[2] !== 0 || version[3] !== 0) {
    throw new TypeError('Unsupported WASM version');
  }
  const mod = {
    types: [],
    imports: [],
    funcTypeIndices: [],
    tables: [],
    memories: [],
    globals: [],
    exports: [],
    start: null,
    elements: [],
    codes: [],
    datas: [],
    funcNames: new Map(),
    localNames: new Map(),
  };

  while (!r.eof()) {
    const secId = r.u8();
    const secLen = r.u32();
    const secEnd = r.pos + secLen;
    const sr = new BinReader(bytes, r.pos, secEnd);
    r.pos = secEnd;

    if (secId === 0) {
      // Custom section (parse "name" section if present)
      const name = sr.str();
      if (name === 'name') {
        try {
          while (!sr.eof()) {
            const subId = sr.u8();
            const subLen = sr.u32();
            const subEnd = sr.pos + subLen;
            const sub = new BinReader(bytes, sr.pos, subEnd);
            sr.pos = subEnd;
            if (subId === 1) {
              const cnt = sub.u32();
              for (let i = 0; i < cnt; i++) {
                const idx = sub.u32();
                mod.funcNames.set(idx, sub.str());
              }
            } else if (subId === 2) {
              const cnt = sub.u32();
              for (let i = 0; i < cnt; i++) {
                const fnIdx = sub.u32();
                const lcnt = sub.u32();
                const map = new Map();
                for (let j = 0; j < lcnt; j++) map.set(sub.u32(), sub.str());
                mod.localNames.set(fnIdx, map);
              }
            }
          }
        } catch { /* ignore malformed debug name section */ }
      }
    } else if (secId === 1) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        demand(sr.u8() === 0x60, 'Expected func type 0x60');
        const pCnt = sr.u32(), params = [];
        for (let j = 0; j < pCnt; j++) params.push(sr.valtype());
        const rCnt = sr.u32(), results = [];
        for (let j = 0; j < rCnt; j++) results.push(sr.valtype());
        mod.types.push({params, results});
      }
    } else if (secId === 2) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        const moduleName = sr.str();
        const fieldName = sr.str();
        const kind = sr.u8();
        if (kind === 0) {
          mod.imports.push({kind: 'func', module: moduleName, name: fieldName, typeIdx: sr.u32()});
        } else if (kind === 1) {
          const elemType = sr.valtype();
          mod.imports.push({kind: 'table', module: moduleName, name: fieldName, elemType, limits: sr.limits()});
        } else if (kind === 2) {
          mod.imports.push({kind: 'memory', module: moduleName, name: fieldName, limits: sr.limits()});
        } else if (kind === 3) {
          const valType = sr.valtype(), mutable = sr.u8() === 1;
          mod.imports.push({kind: 'global', module: moduleName, name: fieldName, valType, mutable});
        } else {
          throw new TypeError(`Unsupported WASM import kind ${kind}`);
        }
      }
    } else if (secId === 3) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) mod.funcTypeIndices.push(sr.u32());
    } else if (secId === 4) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        const elemType = sr.valtype();
        mod.tables.push({elemType, limits: sr.limits()});
      }
    } else if (secId === 5) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) mod.memories.push({limits: sr.limits()});
    } else if (secId === 6) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        const valType = sr.valtype();
        const mutable = sr.u8() === 1;
        const init = decodeInstructions(sr, mod.types);
        mod.globals.push({valType, mutable, init});
      }
    } else if (secId === 7) {
      const cnt = sr.u32();
      const kinds = ['func', 'table', 'memory', 'global'];
      for (let i = 0; i < cnt; i++) {
        const name = sr.str();
        const kind = kinds[sr.u8()];
        const idx = sr.u32();
        mod.exports.push({name, kind, idx});
      }
    } else if (secId === 8) {
      mod.start = sr.u32();
    } else if (secId === 9) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        const flags = sr.u32();
        if (flags === 0) {
          const offsetExpr = decodeInstructions(sr, mod.types);
          const n = sr.u32(), funcIndices = [];
          for (let j = 0; j < n; j++) funcIndices.push(sr.u32());
          mod.elements.push({tableIdx: 0, offsetExpr, funcIndices});
        } else if (flags === 2) {
          const tableIdx = sr.u32();
          const offsetExpr = decodeInstructions(sr, mod.types);
          const elemKind = sr.u8();
          demand(elemKind === 0x00, 'Expected funcref elemkind');
          const n = sr.u32(), funcIndices = [];
          for (let j = 0; j < n; j++) funcIndices.push(sr.u32());
          mod.elements.push({tableIdx, offsetExpr, funcIndices});
        } else {
          throw new TypeError(`Unsupported element segment flags ${flags}`);
        }
      }
    } else if (secId === 10) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        const bodyLen = sr.u32();
        const bodyEnd = sr.pos + bodyLen;
        const br = new BinReader(bytes, sr.pos, bodyEnd);
        sr.pos = bodyEnd;
        const localDeclCnt = br.u32();
        const locals = [];
        for (let j = 0; j < localDeclCnt; j++) {
          const n = br.u32(), t = br.valtype();
          for (let k = 0; k < n; k++) locals.push(t);
        }
        const body = decodeInstructions(br, mod.types);
        mod.codes.push({locals, body});
      }
    } else if (secId === 11) {
      const cnt = sr.u32();
      for (let i = 0; i < cnt; i++) {
        const flags = sr.u32();
        if (flags === 0) {
          const offsetExpr = decodeInstructions(sr, mod.types);
          const len = sr.u32();
          const data = new Uint8Array(sr.slice(len));
          mod.datas.push({memIdx: 0, offsetExpr, data});
        } else if (flags === 2) {
          const memIdx = sr.u32();
          const offsetExpr = decodeInstructions(sr, mod.types);
          const len = sr.u32();
          const data = new Uint8Array(sr.slice(len));
          mod.datas.push({memIdx, offsetExpr, data});
        } else {
          throw new TypeError(`Unsupported data segment flags ${flags}`);
        }
      }
    }
  }

  // Build unified function index table (imports first, then defined functions)
  const importedFuncs = mod.imports.filter(im => im.kind === 'func');
  mod.importedFuncCount = importedFuncs.length;
  mod.functions = [];
  for (let i = 0; i < importedFuncs.length; i++) {
    const im = importedFuncs[i];
    const sig = mod.types[im.typeIdx];
    const rawName = mod.funcNames.get(i) ?? `${im.module}_${im.name}`;
    mod.functions.push({
      idx: i,
      name: sanitizeIdent(rawName, `f${i}`),
      isImport: true,
      module: im.module,
      field: im.name,
      typeIdx: im.typeIdx,
      params: sig.params,
      results: sig.results,
    });
  }
  const exportFuncNames = new Map();
  for (const ex of mod.exports) {
    if (ex.kind === 'func' && !exportFuncNames.has(ex.idx)) exportFuncNames.set(ex.idx, ex.name);
  }
  for (let i = 0; i < mod.funcTypeIndices.length; i++) {
    const fnIdx = importedFuncs.length + i;
    const typeIdx = mod.funcTypeIndices[i];
    const sig = mod.types[typeIdx];
    const rawName = mod.funcNames.get(fnIdx) ?? exportFuncNames.get(fnIdx) ?? `f${fnIdx}`;
    mod.functions.push({
      idx: fnIdx,
      name: sanitizeIdent(rawName, `f${fnIdx}`),
      isImport: false,
      typeIdx,
      params: sig.params,
      results: sig.results,
      locals: mod.codes[i].locals,
      body: mod.codes[i].body,
    });
  }
  // Ensure unique function names
  const usedFnNames = new Set();
  for (const fn of mod.functions) {
    let base = fn.name;
    if (usedFnNames.has(base)) base = `${base}_${fn.idx}`;
    usedFnNames.add(base);
    fn.name = base;
  }
  return mod;
}

function sanitizeIdent(raw, fallback) {
  const cleaned = String(raw ?? '').replace(/[^A-Za-z0-9_]/g, '_');
  if (!cleaned) return fallback;
  return /^[0-9]/.test(cleaned) ? '_' + cleaned : cleaned;
}

// ==================== Lossless Compact-IR Renderer & Bijective Decompiler ====================

const BIN_IR_OPS = {
  'i32.add': '+', 'i32.sub': '-', 'i32.mul': '*',
  'i32.div_s': '/s', 'i32.div_u': '/u', 'i32.rem_s': '%s', 'i32.rem_u': '%u',
  'i32.and': '&', 'i32.or': '|', 'i32.xor': '^',
  'i32.shl': '<<', 'i32.shr_s': '>>s', 'i32.shr_u': '>>u',
  'i32.rotl': 'rotl', 'i32.rotr': 'rotr',
  'i32.eq': '==', 'i32.ne': '!=', 'i32.lt_s': '<s', 'i32.lt_u': '<u',
  'i32.gt_s': '>s', 'i32.gt_u': '>u', 'i32.le_s': '<=s', 'i32.le_u': '<=u',
  'i32.ge_s': '>=s', 'i32.ge_u': '>=u',

  'i64.add': '+64', 'i64.sub': '-64', 'i64.mul': '*64',
  'i64.div_s': '/64s', 'i64.div_u': '/64u', 'i64.rem_s': '%64s', 'i64.rem_u': '%64u',
  'i64.and': '&64', 'i64.or': '|64', 'i64.xor': '^64',
  'i64.shl': '<<64', 'i64.shr_s': '>>64s', 'i64.shr_u': '>>64u',
  'i64.rotl': 'rotl64', 'i64.rotr': 'rotr64',
  'i64.eq': '==64', 'i64.ne': '!=64', 'i64.lt_s': '<64s', 'i64.lt_u': '<64u',
  'i64.gt_s': '>64s', 'i64.gt_u': '>64u', 'i64.le_s': '<=64s', 'i64.le_u': '<=64u',
  'i64.ge_s': '>=64s', 'i64.ge_u': '>=64u',

  'f32.add': '+f32', 'f32.sub': '-f32', 'f32.mul': '*f32', 'f32.div': '/f32',
  'f32.min': 'min32', 'f32.max': 'max32', 'f32.copysign': 'copysign32',
  'f32.eq': '==f32', 'f32.ne': '!=f32', 'f32.lt': '<f32', 'f32.gt': '>f32', 'f32.le': '<=f32', 'f32.ge': '>=f32',

  'f64.add': '+f64', 'f64.sub': '-f64', 'f64.mul': '*f64', 'f64.div': '/f64',
  'f64.min': 'min64', 'f64.max': 'max64', 'f64.copysign': 'copysign64',
  'f64.eq': '==f64', 'f64.ne': '!=f64', 'f64.lt': '<f64', 'f64.gt': '>f64', 'f64.le': '<=f64', 'f64.ge': '>=f64',
};

const BIN_IR_TO_WAT = Object.fromEntries(Object.entries(BIN_IR_OPS).map(([k, v]) => [v, k]));

const UNARY_IR_OPS = {
  'i32.eqz': 'eqz', 'i32.clz': 'clz', 'i32.ctz': 'ctz', 'i32.popcnt': 'popcnt',
  'i32.extend8_s': 'ext8s32', 'i32.extend16_s': 'ext16s32',
  'i64.eqz': 'eqz64', 'i64.clz': 'clz64', 'i64.ctz': 'ctz64', 'i64.popcnt': 'popcnt64',
  'i64.extend8_s': 'ext8s64', 'i64.extend16_s': 'ext16s64', 'i64.extend32_s': 'ext32s64',
  'f32.abs': 'abs32', 'f32.neg': 'neg32', 'f32.ceil': 'ceil32', 'f32.floor': 'floor32', 'f32.trunc': 'trunc32', 'f32.nearest': 'near32', 'f32.sqrt': 'sqrt32',
  'f64.abs': 'abs64', 'f64.neg': 'neg64', 'f64.ceil': 'ceil64', 'f64.floor': 'floor64', 'f64.trunc': 'trunc64', 'f64.nearest': 'near64', 'f64.sqrt': 'sqrt64',
  'i32.wrap_i64': 'wrap32',
  'i32.trunc_f32_s': 't32s_f32', 'i32.trunc_f32_u': 't32u_f32', 'i32.trunc_f64_s': 't32s_f64', 'i32.trunc_f64_u': 't32u_f64',
  'i32.trunc_sat_f32_s': 'tsat32s_f32', 'i32.trunc_sat_f32_u': 'tsat32u_f32', 'i32.trunc_sat_f64_s': 'tsat32s_f64', 'i32.trunc_sat_f64_u': 'tsat32u_f64',
  'i64.extend_i32_s': 'ext64s', 'i64.extend_i32_u': 'ext64u',
  'i64.trunc_f32_s': 't64s_f32', 'i64.trunc_f32_u': 't64u_f32', 'i64.trunc_f64_s': 't64s_f64', 'i64.trunc_f64_u': 't64u_f64',
  'i64.trunc_sat_f32_s': 'tsat64s_f32', 'i64.trunc_sat_f32_u': 'tsat64u_f32', 'i64.trunc_sat_f64_s': 'tsat64s_f64', 'i64.trunc_sat_f64_u': 'tsat64u_f64',
  'f32.convert_i32_s': 'f32_s32', 'f32.convert_i32_u': 'f32_u32', 'f32.convert_i64_s': 'f32_s64', 'f32.convert_i64_u': 'f32_u64', 'f32.demote_f64': 'demote32',
  'f64.convert_i32_s': 'f64_s32', 'f64.convert_i32_u': 'f64_u32', 'f64.convert_i64_s': 'f64_s64', 'f64.convert_i64_u': 'f64_u64', 'f64.promote_f32': 'promote64',
  'i32.reinterpret_f32': 're_i32', 'i64.reinterpret_f64': 're_i64', 'f32.reinterpret_i32': 're_f32', 'f64.reinterpret_i64': 're_f64',
};

const UNARY_IR_TO_WAT = Object.fromEntries(Object.entries(UNARY_IR_OPS).map(([k, v]) => [v, k]));

const LOAD_IR_TAG = {
  'i32.load': 'i32', 'i64.load': 'i64', 'f32.load': 'f32', 'f64.load': 'f64',
  'i32.load8_s': 's8', 'i32.load8_u': 'u8', 'i32.load16_s': 's16', 'i32.load16_u': 'u16',
  'i64.load8_s': 'i64s8', 'i64.load8_u': 'i64u8', 'i64.load16_s': 'i64s16', 'i64.load16_u': 'i64u16',
  'i64.load32_s': 'i64s32', 'i64.load32_u': 'i64u32',
};
const LOAD_TAG_TO_WAT = Object.fromEntries(Object.entries(LOAD_IR_TAG).map(([k, v]) => [v, k]));

const STORE_IR_TAG = {
  'i32.store': 'i32', 'i64.store': 'i64', 'f32.store': 'f32', 'f64.store': 'f64',
  'i32.store8': 'u8', 'i32.store16': 'u16',
  'i64.store8': 'i64u8', 'i64.store16': 'i64u16', 'i64.store32': 'i64u32',
};
const STORE_TAG_TO_WAT = Object.fromEntries(Object.entries(STORE_IR_TAG).map(([k, v]) => [v, k]));

function evalConstInitExpr(expr) {
  demand(expr.length === 1, 'Expected single-instruction constant init expression');
  const ins = expr[0];
  if (ins.op === 'i32.const') return {type: 'i32', value: ins.value};
  if (ins.op === 'i64.const') return {type: 'i64', value: ins.value};
  if (ins.op === 'f32.const') return {type: 'f32', value: ins.value};
  if (ins.op === 'f64.const') return {type: 'f64', value: ins.value};
  throw new TypeError(`Unsupported constant init expr: ${ins.op}`);
}

function formatFloatLit(v, suffix) {
  if (Number.isNaN(v)) return `nan${suffix}`;
  if (Object.is(v, -0)) return `-0.0${suffix}`;
  if (v === Infinity) return `inf${suffix}`;
  if (v === -Infinity) return `-inf${suffix}`;
  const s = String(v);
  return (s.includes('.') || s.includes('e') || s.includes('E') ? s : s + '.0') + suffix;
}

function escapeDataBytes(bytes) {
  let out = '"';
  for (const b of bytes) {
    if (b === 0x22) out += '\\"';
    else if (b === 0x5c) out += '\\\\';
    else if (b >= 0x20 && b <= 0x7e) out += String.fromCharCode(b);
    else out += '\\' + b.toString(16).padStart(2, '0');
  }
  return out + '"';
}

function unescapeDataBytes(quoted) {
  const inner = quoted.slice(1, -1);
  const bytes = [];
  for (let i = 0; i < inner.length; i++) {
    if (inner[i] === '\\') {
      const nxt = inner[i + 1];
      if (nxt === '"') { bytes.push(0x22); i++; }
      else if (nxt === '\\') { bytes.push(0x5c); i++; }
      else {
        const hex = inner.slice(i + 1, i + 3);
        bytes.push(parseInt(hex, 16));
        i += 2;
      }
    } else {
      bytes.push(inner.charCodeAt(i) & 0xff);
    }
  }
  return new Uint8Array(bytes);
}

function formatBlockSig(bt) {
  if (!bt || (!bt.params.length && !bt.results.length)) return '';
  if (!bt.params.length && bt.results.length === 1) return `->${bt.results[0]}`;
  return `(${bt.params.join(',')})->(${bt.results.join(',')})`;
}

/** Losslessly render a decoded WASM module (or raw .wasm bytes) into Compact WASM-IR.
 * Preserves exact evaluation order, signedness, trapping semantics, memory offsets,
 * globals, tables, data segments, and imports while saving ~50-65% tokens vs folded WAT. */
export function wasmToCompactIr(wasmOrMod) {
  const mod = wasmOrMod instanceof Uint8Array || Buffer.isBuffer(wasmOrMod)
    ? parseWasmBinary(wasmOrMod)
    : wasmOrMod;

  const lines = ['mod {'];
  const exportsByKind = {func: new Map(), memory: new Map(), table: new Map(), global: new Map()};
  for (const ex of mod.exports) {
    const map = exportsByKind[ex.kind];
    if (!map.has(ex.idx)) map.set(ex.idx, []);
    map.get(ex.idx).push(ex.name);
  }

  // Emit types only if referenced by call_indirect (or emit all compactly if tables exist)
  const hasCallIndirect = mod.tables.length > 0 || mod.imports.some(im => im.kind === 'table');
  if (hasCallIndirect) {
    for (let i = 0; i < mod.types.length; i++) {
      const t = mod.types[i];
      lines.push(`  type $t${i} (${t.params.join(',')})->(${t.results.join(',')})`);
    }
  }

  // Imports
  let impFuncIdx = 0;
  for (const im of mod.imports) {
    if (im.kind === 'func') {
      const fn = mod.functions[impFuncIdx++];
      const res = fn.results.length === 0 ? 'void' : fn.results.length === 1 ? fn.results[0] : `(${fn.results.join(',')})`;
      lines.push(`  imp "${im.module}"."${im.name}" (${fn.params.join(',')})->${res} as $${fn.name}`);
    } else if (im.kind === 'memory') {
      const lim = im.limits.max !== null ? `${im.limits.min}..${im.limits.max}` : `${im.limits.min}`;
      lines.push(`  imp mem "${im.module}"."${im.name}" ${lim}`);
    } else if (im.kind === 'table') {
      const lim = im.limits.max !== null ? `${im.limits.min}..${im.limits.max}` : `${im.limits.min}`;
      lines.push(`  imp tbl "${im.module}"."${im.name}" ${lim} ${im.elemType}`);
    } else if (im.kind === 'global') {
      lines.push(`  imp glob "${im.module}"."${im.name}" ${im.mutable ? 'mut ' : ''}${im.valType}`);
    }
  }

  // Memories
  for (let i = 0; i < mod.memories.length; i++) {
    const m = mod.memories[i];
    const lim = m.limits.max !== null ? `${m.limits.min}..${m.limits.max}` : `${m.limits.min}`;
    const exps = exportsByKind.memory.get(i);
    const expStr = exps ? ' ' + exps.map(e => `exp "${e}"`).join(' ') : '';
    lines.push(`  mem ${lim}${expStr}`);
  }

  // Tables
  for (let i = 0; i < mod.tables.length; i++) {
    const tbl = mod.tables[i];
    const lim = tbl.limits.max !== null ? `${tbl.limits.min}..${tbl.limits.max}` : `${tbl.limits.min}`;
    const exps = exportsByKind.table.get(i);
    const expStr = exps ? ' ' + exps.map(e => `exp "${e}"`).join(' ') : '';
    lines.push(`  tbl ${lim} ${tbl.elemType}${expStr}`);
  }

  // Elements
  for (const el of mod.elements) {
    const off = evalConstInitExpr(el.offsetExpr).value;
    const fns = el.funcIndices.map(idx => '$' + mod.functions[idx].name).join(',');
    lines.push(`  elem ${off} [${fns}]`);
  }

  // Globals
  for (let i = 0; i < mod.globals.length; i++) {
    const g = mod.globals[i];
    const init = evalConstInitExpr(g.init);
    const initStr = init.type === 'i64' ? `${init.value}L` : init.type === 'f32' ? formatFloatLit(init.value, 'f32') : init.type === 'f64' ? formatFloatLit(init.value, 'f64') : String(init.value);
    const exps = exportsByKind.global.get(i);
    const expStr = exps ? ' ' + exps.map(e => `exp "${e}"`).join(' ') : '';
    lines.push(`  glob $g${i}:${g.mutable ? 'mut ' : ''}${g.valType} = ${initStr}${expStr}`);
  }

  // Data segments
  for (const d of mod.datas) {
    const off = evalConstInitExpr(d.offsetExpr).value;
    lines.push(`  data 0x${(off >>> 0).toString(16)} ${escapeDataBytes(d.data)}`);
  }

  // Start
  if (mod.start !== null) {
    lines.push(`  start $${mod.functions[mod.start].name}`);
  }

  // Functions
  for (const fn of mod.functions) {
    if (fn.isImport) continue;
    const paramCount = fn.params.length;
    const localVar = idx => idx < paramCount ? `p${idx}` : `L${idx}`;
    const paramsStr = fn.params.map((t, i) => `p${i}:${t}`).join(',');
    const resStr = fn.results.length === 0 ? '' : fn.results.length === 1 ? `->${fn.results[0]}` : `->(${fn.results.join(',')})`;
    const exps = exportsByKind.func.get(fn.idx);
    const expStr = exps ? ' ' + exps.map(e => `exp "${e}"`).join(' ') : '';
    lines.push(`  fn $${fn.name}(${paramsStr})${resStr}${expStr} {`);
    if (fn.locals.length) {
      // Group consecutive same-type locals cleanly
      const locParts = [];
      for (let i = 0; i < fn.locals.length; i++) locParts.push(`L${paramCount + i}:${fn.locals[i]}`);
      lines.push(`    loc ${locParts.join(', ')}`);
    }

    let labelCounter = 0;
    const labelStack = [];

    // Emit body using exact stack-to-IR translation.
    // To guarantee 100% bijective roundtrip for ANY instruction sequence, we maintain
    // an expression stack of {code, prec, impure}. Whenever an effectful statement or
    // control transfer occurs, any leftover expressions on the stack that must stay
    // on the WASM operand stack (e.g., block results or multi-value) are emitted as
    // explicit `push <expr>` statements; normal assignments/stores/returns/branches
    // consume expressions cleanly without `push`!
    function renderBody(insts, indent, expectedResults) {
      const out = [];
      const stack = [];
      const pad = '  '.repeat(indent);

      const flushPending = () => {
        if (!stack.length) return;
        for (const item of stack) out.push(`${pad}push ${item.code}`);
        stack.length = 0;
      };
      const wrap = (item, minPrec) => item.prec < minPrec ? `(${item.code})` : item.code;
      const popExpr = () => {
        if (stack.length) return stack.pop();
        return {code: '_', prec: 100, impure: false};
      };

      for (let i = 0; i < insts.length; i++) {
        const ins = insts[i];
        const op = ins.op;

        if (op === 'i32.const') {
          stack.push({code: String(ins.value), prec: 100, impure: false});
        } else if (op === 'i64.const') {
          stack.push({code: `${ins.value}L`, prec: 100, impure: false});
        } else if (op === 'f32.const') {
          stack.push({code: formatFloatLit(ins.value, 'f32'), prec: 100, impure: false});
        } else if (op === 'f64.const') {
          stack.push({code: formatFloatLit(ins.value, 'f64'), prec: 100, impure: false});
        } else if (op === 'local.get') {
          stack.push({code: localVar(ins.idx), prec: 100, impure: false});
        } else if (op === 'global.get') {
          stack.push({code: `$g${ins.idx}`, prec: 100, impure: false});
        } else if (op === 'local.set') {
          const val = popExpr();
          // If anything remains on stack below val, flush it first so set cannot mutate a local read earlier on the stack!
          if (stack.length) flushPending();
          out.push(`${pad}${localVar(ins.idx)} = ${val.code}`);
        } else if (op === 'local.tee') {
          const val = popExpr();
          if (stack.length) flushPending();
          out.push(`${pad}${localVar(ins.idx)} = ${val.code}`);
          stack.push({code: localVar(ins.idx), prec: 100, impure: false});
        } else if (op === 'global.set') {
          const val = popExpr();
          if (stack.length) flushPending();
          out.push(`${pad}$g${ins.idx} = ${val.code}`);
        } else if (own(UNARY_IR_OPS, op)) {
          const a = popExpr();
          const fnName = UNARY_IR_OPS[op];
          const impure = op.includes('trunc_') && !op.includes('trunc_sat');
          stack.push({code: `${fnName}(${a.code})`, prec: 95, impure: a.impure || impure});
        } else if (own(BIN_IR_OPS, op)) {
          const b = popExpr();
          const a = popExpr();
          const sym = BIN_IR_OPS[op];
          const impure = a.impure || b.impure || op.includes('.div_') || op.includes('.rem_');
          if (/^[a-z]/.test(sym)) {
            stack.push({code: `${sym}(${a.code}, ${b.code})`, prec: 95, impure});
          } else {
            // Explicit parentheses for nested binops keep grammar 100% unambiguous & lossless
            const aStr = wrap(a, 90);
            const bStr = wrap(b, 90);
            stack.push({code: `${aStr} ${sym} ${bStr}`, prec: 50, impure});
          }
        } else if (own(LOAD_IR_TAG, op)) {
          const addr = popExpr();
          const tag = LOAD_IR_TAG[op];
          const offPart = ins.offset ? `+${ins.offset}` : '';
          stack.push({code: `m.${tag}[${addr.code}${offPart}]`, prec: 95, impure: true});
        } else if (own(STORE_IR_TAG, op)) {
          const val = popExpr();
          const addr = popExpr();
          if (stack.length) flushPending();
          const tag = STORE_IR_TAG[op];
          const offPart = ins.offset ? `+${ins.offset}` : '';
          out.push(`${pad}m.${tag}[${addr.code}${offPart}] = ${val.code}`);
        } else if (op === 'memory.size') {
          stack.push({code: 'mem.size()', prec: 95, impure: false});
        } else if (op === 'memory.grow') {
          const delta = popExpr();
          if (stack.length) flushPending();
          stack.push({code: `mem.grow(${delta.code})`, prec: 95, impure: true});
        } else if (op === 'memory.copy') {
          const n = popExpr(), src = popExpr(), dst = popExpr();
          if (stack.length) flushPending();
          out.push(`${pad}mem.copy(${dst.code}, ${src.code}, ${n.code})`);
        } else if (op === 'memory.fill') {
          const n = popExpr(), val = popExpr(), dst = popExpr();
          if (stack.length) flushPending();
          out.push(`${pad}mem.fill(${dst.code}, ${val.code}, ${n.code})`);
        } else if (op === 'select') {
          const c = popExpr(), v2 = popExpr(), v1 = popExpr();
          stack.push({code: `sel(${v1.code}, ${v2.code}, ${c.code})`, prec: 95, impure: v1.impure || v2.impure || c.impure});
        } else if (op === 'drop') {
          if (stack.length) {
            const v = stack.pop();
            if (v.impure) out.push(`${pad}drop ${v.code}`);
            else out.push(`${pad}drop ${v.code}`);
          } else {
            out.push(`${pad}drop _`);
          }
        } else if (op === 'nop') {
          out.push(`${pad}nop`);
        } else if (op === 'unreachable') {
          flushPending();
          out.push(`${pad}trap`);
        } else if (op === 'call') {
          const callee = mod.functions[ins.funcIdx];
          const args = [];
          for (let k = 0; k < callee.params.length; k++) args.unshift(popExpr());
          if (stack.length) flushPending();
          const callCode = `$${callee.name}(${args.map(a => a.code).join(', ')})`;
          if (callee.results.length === 0) {
            out.push(`${pad}${callCode}`);
          } else if (callee.results.length === 1) {
            stack.push({code: callCode, prec: 95, impure: true});
          } else {
            out.push(`${pad}push ${callCode}`);
          }
        } else if (op === 'call_indirect') {
          const sig = mod.types[ins.typeIdx];
          const tblIdxExpr = popExpr();
          const args = [];
          for (let k = 0; k < sig.params.length; k++) args.unshift(popExpr());
          if (stack.length) flushPending();
          const callCode = `call_ind $t${ins.typeIdx}[${tblIdxExpr.code}](${args.map(a => a.code).join(', ')})`;
          if (sig.results.length === 0) {
            out.push(`${pad}${callCode}`);
          } else if (sig.results.length === 1) {
            stack.push({code: callCode, prec: 95, impure: true});
          } else {
            out.push(`${pad}push ${callCode}`);
          }
        } else if (op === 'br') {
          flushPending();
          const target = labelStack[labelStack.length - 1 - ins.depth];
          out.push(`${pad}br ${target ? '@' + target : ins.depth}`);
        } else if (op === 'br_if') {
          const cond = popExpr();
          if (stack.length) flushPending();
          const target = labelStack[labelStack.length - 1 - ins.depth];
          out.push(`${pad}br_if ${target ? '@' + target : ins.depth} (${cond.code})`);
        } else if (op === 'br_table') {
          const idxExpr = popExpr();
          if (stack.length) flushPending();
          const fmtTarget = d => {
            const t = labelStack[labelStack.length - 1 - d];
            return t ? '@' + t : String(d);
          };
          out.push(`${pad}br_table (${idxExpr.code}) [${ins.targets.map(fmtTarget).join(',')}] def ${fmtTarget(ins.defaultTarget)}`);
        } else if (op === 'return') {
          if (fn.results.length === 1 && stack.length === 1) {
            const v = stack.pop();
            out.push(`${pad}ret ${v.code}`);
          } else if (fn.results.length === 0 && stack.length === 0) {
            out.push(`${pad}ret`);
          } else {
            flushPending();
            out.push(`${pad}ret`);
          }
        } else if (op === 'block' || op === 'loop') {
          flushPending();
          const lbl = `${op === 'loop' ? 'L' : 'B'}${labelCounter++}`;
          labelStack.push(lbl);
          const sig = formatBlockSig(ins.blockType);
          out.push(`${pad}${op} @${lbl}${sig ? ' ' + sig : ''} {`);
          out.push(...renderBody(ins.body, indent + 1, ins.blockType.results.length));
          out.push(`${pad}}`);
          labelStack.pop();
        } else if (op === 'if') {
          const cond = popExpr();
          if (stack.length) flushPending();
          const lbl = `I${labelCounter++}`;
          labelStack.push(lbl);
          const sig = formatBlockSig(ins.blockType);
          out.push(`${pad}if @${lbl}${sig ? ' ' + sig : ''} (${cond.code}) {`);
          out.push(...renderBody(ins.thenBody, indent + 1, ins.blockType.results.length));
          if (ins.elseBody.length) {
            out.push(`${pad}} else {`);
            out.push(...renderBody(ins.elseBody, indent + 1, ins.blockType.results.length));
          }
          out.push(`${pad}}`);
          labelStack.pop();
        } else {
          throw new TypeError(`Unhandled opcode in compact-ir renderer: ${op}`);
        }
      }

      // At function top level, emit clean `ret <expr>` if single result sits on stack
      if (indent === 2 && expectedResults === 1 && stack.length === 1) {
        out.push(`${pad}ret ${stack.pop().code}`);
      } else {
        flushPending();
      }
      return out;
    }

    lines.push(...renderBody(fn.body, 2, fn.results.length));
    lines.push('  }');
  }

  lines.push('}');
  return lines.join('\n');
}

// ==================== Bijective Compact-IR -> WAT Decompiler ====================

function tokenizeCompactExpr(src) {
  const tokens = [];
  let i = 0;
  while (i < src.length) {
    if (/\s/.test(src[i])) { i++; continue; }
    // Multi-char operators first
    const rest = src.slice(i);
    // Disambiguate unary negative number literal (-64, -123, -0.0f64, -inff64) BEFORE binary operators
    // so `-64` in `p2 + -64` is never mislexed as binary i64.sub (`-64`).
    const prev = tokens[tokens.length - 1];
    const isUnaryPos = !prev || prev.kind === 'op' || prev.kind === '(' || prev.kind === '[' || prev.kind === ',';
    if (isUnaryPos && src[i] === '-') {
      const numMatch = rest.match(/^-(?:inf(?:f32|f64)|nan(?:f32|f64)|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:f32|f64|L)?)/);
      if (numMatch) { tokens.push({kind: 'lit', text: numMatch[0]}); i += numMatch[0].length; continue; }
    }
    // Note: i64 arithmetic operators (+64, -64, *64, &64, |64, ^64) are always followed by whitespace in compact-ir;
    // guarding with `(?!])` avoids mislexing memory offsets like `m.i32[L2+64]` as binary `+64`.
    const opMatch = rest.match(/^(<=64s|<=64u|>=64s|>=64u|>>64s|>>64u|<<64|==64|!=64|<64s|<64u|>64s|>64u|\/64s|\/64u|%64s|%64u|(?:\+64|-64|\*64|&64|\|64|\^64)(?!])|<=f32|>=f32|==f32|!=f32|<f32|>f32|\+f32|-f32|\*f32|\/f32|<=f64|>=f64|==f64|!=f64|<f64|>f64|\+f64|-f64|\*f64|\/f64|<=s|<=u|>=s|>=u|>>s|>>u|<<|==|!=|<s|<u|>s|>u|\/s|\/u|%s|%u)/);
    if (opMatch) {
      tokens.push({kind: 'op', text: opMatch[1]});
      i += opMatch[1].length;
      continue;
    }
    if ('+-*&|^'.includes(src[i])) {
      tokens.push({kind: 'op', text: src[i]});
      i++;
      continue;
    }
    if ('()[],'.includes(src[i])) {
      tokens.push({kind: src[i], text: src[i]});
      i++;
      continue;
    }
    // Number literal (int, i64 L, f32/f64)
    const numMatch = rest.match(/^(?:0x[0-9a-fA-F]+L?|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?:f32|f64|L)?)/);
    if (numMatch) {
      tokens.push({kind: 'lit', text: numMatch[0]});
      i += numMatch[0].length;
      continue;
    }
    // Identifiers ($fn, $g0, m.i32, mem.size, p0, L2, nanf64, inff32, call_ind, _)
    const idMatch = rest.match(/^[A-Za-z_$][A-Za-z0-9_$.]*/);
    if (idMatch) {
      tokens.push({kind: 'id', text: idMatch[0]});
      i += idMatch[0].length;
      continue;
    }
    throw new TypeError(`Unexpected token in compact-ir expr at "${rest.slice(0, 20)}"`);
  }
  return tokens;
}

function compileCompactExprToWat(exprStr, paramCount) {
  const tokens = tokenizeCompactExpr(exprStr.trim());
  let pos = 0;
  const peek = () => tokens[pos];
  const next = () => tokens[pos++];
  const expect = kind => {
    const t = next();
    if (!t || t.kind !== kind) throw new TypeError(`Expected ${kind} in compact-ir expr "${exprStr}", got ${t?.text}`);
    return t;
  };

  function emitLocalIdx(name) {
    if (name.startsWith('p')) return Number(name.slice(1));
    if (name.startsWith('L')) return Number(name.slice(1));
    throw new TypeError(`Invalid local name ${name}`);
  }

  function parsePrimary() {
    const t = peek();
    if (!t) throw new TypeError(`Unexpected end of compact-ir expr: "${exprStr}"`);
    if (t.kind === '(') {
      next();
      const inner = parseExpr();
      expect(')');
      return inner;
    }
    if (t.kind === 'lit') {
      next();
      const s = t.text;
      if (s.endsWith('f32')) return [`f32.const ${s.slice(0, -3)}`];
      if (s.endsWith('f64')) return [`f64.const ${s.slice(0, -3)}`];
      if (s.endsWith('L')) return [`i64.const ${s.slice(0, -1)}`];
      return [`i32.const ${s}`];
    }
    if (t.kind === 'id') {
      next();
      const id = t.text;
      if (id === '_') return []; // value already on WASM stack
      if (id === 'nanf32' || id === 'inff32') return [`f32.const ${id.slice(0, -3)}`];
      if (id === 'nanf64' || id === 'inff64') return [`f64.const ${id.slice(0, -3)}`];
      if (id === 'call_ind') {
        const typeTok = expect('id');
        expect('[');
        const idxWat = parseExpr();
        expect(']');
        expect('(');
        const argWats = [];
        if (peek()?.kind !== ')') {
          argWats.push(parseExpr());
          while (peek()?.kind === ',') { next(); argWats.push(parseExpr()); }
        }
        expect(')');
        return [...argWats.flat(), ...idxWat, `call_indirect (type ${typeTok.text})`];
      }
      if (id.startsWith('m.')) {
        const tag = id.slice(2);
        const watOp = LOAD_TAG_TO_WAT[tag];
        demand(watOp, `Unknown memory load tag m.${tag}`);
        expect('[');
        const {addrWat, offset} = parseMemAddr();
        expect(']');
        return [...addrWat, offset ? `${watOp} offset=${offset}` : watOp];
      }
      if (id === 'mem.size') {
        expect('('); expect(')');
        return ['memory.size'];
      }
      if (id === 'mem.grow') {
        expect('(');
        const d = parseExpr();
        expect(')');
        return [...d, 'memory.grow'];
      }
      if (id === 'sel') {
        expect('(');
        const v1 = parseExpr(); expect(',');
        const v2 = parseExpr(); expect(',');
        const c = parseExpr(); expect(')');
        return [...v1, ...v2, ...c, 'select'];
      }
      if (peek()?.kind === '(') {
        expect('(');
        const argWats = [];
        if (peek()?.kind !== ')') {
          argWats.push(parseExpr());
          while (peek()?.kind === ',') { next(); argWats.push(parseExpr()); }
        }
        expect(')');
        if (id.startsWith('$')) {
          return [...argWats.flat(), `call ${id}`];
        }
        if (own(UNARY_IR_TO_WAT, id)) {
          demand(argWats.length === 1, `Unary op ${id} expects 1 arg`);
          return [...argWats[0], UNARY_IR_TO_WAT[id]];
        }
        if (own(BIN_IR_TO_WAT, id)) {
          demand(argWats.length === 2, `Binary op ${id} expects 2 args`);
          return [...argWats[0], ...argWats[1], BIN_IR_TO_WAT[id]];
        }
        throw new TypeError(`Unknown compact-ir function/op: ${id}`);
      }
      if (id.startsWith('$g')) return [`global.get ${id}`];
      if (/^[pL]\d+$/.test(id)) return [`local.get ${emitLocalIdx(id)}`];
      throw new TypeError(`Unknown compact-ir identifier: ${id}`);
    }
    throw new TypeError(`Unexpected token ${t.text} in compact-ir expr "${exprStr}"`);
  }

  function parseMemAddr() {
    // Parse addr expression, peeling off trailing `+CONST` offset if present at top level of [...]
    const startPos = pos;
    let depth = 0, lastPlusIdx = -1;
    let scan = pos;
    while (scan < tokens.length) {
      const tk = tokens[scan];
      if (tk.kind === '[' || tk.kind === '(') depth++;
      else if (tk.kind === ']' || tk.kind === ')') {
        if (depth === 0) break;
        depth--;
      } else if (depth === 0 && tk.kind === 'op' && tk.text === '+') {
        lastPlusIdx = scan;
      }
      scan++;
    }
    if (lastPlusIdx > startPos && lastPlusIdx === scan - 2 && tokens[scan - 1].kind === 'lit' && /^\d+$/.test(tokens[scan - 1].text)) {
      const offset = Number(tokens[scan - 1].text);
      const subTokens = tokens.slice(startPos, lastPlusIdx);
      const savedPos = pos;
      pos = scan;
      // Compile subTokens via string reconstruction or sub-parser
      const subStr = subTokens.map(t => t.text).join(' ');
      return {addrWat: compileCompactExprToWat(subStr, paramCount), offset};
    }
    return {addrWat: parseExpr(), offset: 0};
  }

  function parseExpr() {
    let left = parsePrimary();
    while (peek()?.kind === 'op') {
      const opTok = next();
      const watOp = BIN_IR_TO_WAT[opTok.text];
      demand(watOp, `Unknown compact-ir binary op "${opTok.text}"`);
      const right = parsePrimary();
      left = [...left, ...right, watOp];
    }
    return left;
  }

  const out = parseExpr();
  demand(pos === tokens.length, `Trailing tokens in compact-ir expr "${exprStr}" at "${tokens[pos]?.text}"`);
  return out;
}

function parseWatBlockSig(sigStr) {
  const s = (sigStr ?? '').trim();
  if (!s) return '';
  const mMulti = s.match(/^\(([^)]*)\)->\(([^)]*)\)$/);
  if (mMulti) {
    const p = mMulti[1].trim() ? mMulti[1].split(',').map(x => `(param ${x.trim()})`).join(' ') : '';
    const r = mMulti[2].trim() ? mMulti[2].split(',').map(x => `(result ${x.trim()})`).join(' ') : '';
    return [p, r].filter(Boolean).join(' ');
  }
  if (s.startsWith('->')) return `(result ${s.slice(2).trim()})`;
  return '';
}

function splitTopLevelArgs(argText) {
  const parts = [];
  let depth = 0, start = 0;
  for (let i = 0; i < argText.length; i++) {
    const ch = argText[i];
    if (ch === '(' || ch === '[') depth++;
    else if (ch === ')' || ch === ']') depth--;
    else if (ch === ',' && depth === 0) {
      parts.push(argText.slice(start, i).trim());
      start = i + 1;
    }
  }
  const tail = argText.slice(start).trim();
  if (tail) parts.push(tail);
  return parts;
}

/** Losslessly compile Compact WASM-IR text back into valid WAT so bijective roundtrip
 * against `wat2wasm` and V8 `WebAssembly.Instance` can be verified on every module! */
export function compactIrToWat(compactIr) {
  const rawLines = compactIr.split('\n').map(l => l.trim()).filter(Boolean);
  demand(rawLines[0] === 'mod {' && rawLines.at(-1) === '}', 'Invalid compact-ir module wrapper');
  const wat = ['(module'];
  let i = 1;
  const end = rawLines.length - 1;

  while (i < end) {
    const line = rawLines[i++];
    let m;
    if ((m = line.match(/^type (\$t\d+) \(([^)]*)\)->\(([^)]*)\)$/))) {
      const p = m[2].trim() ? ' ' + m[2].split(',').map(x => `(param ${x.trim()})`).join(' ') : '';
      const r = m[3].trim() ? ' ' + m[3].split(',').map(x => `(result ${x.trim()})`).join(' ') : '';
      wat.push(`  (type ${m[1]} (func${p}${r}))`);
    } else if ((m = line.match(/^imp "([^"]+)"\."([^"]+)" \(([^)]*)\)->(\S+) as (\$[A-Za-z0-9_]+)$/))) {
      const p = m[3].trim() ? ' ' + m[3].split(',').map(x => `(param ${x.trim()})`).join(' ') : '';
      let r = '';
      if (m[4] !== 'void') {
        if (m[4].startsWith('(')) r = ' ' + m[4].slice(1, -1).split(',').map(x => `(result ${x.trim()})`).join(' ');
        else r = ` (result ${m[4]})`;
      }
      wat.push(`  (import "${m[1]}" "${m[2]}" (func ${m[5]}${p}${r}))`);
    } else if ((m = line.match(/^mem (\d+)(?:\.\.(\d+))?(.*)$/))) {
      const lim = m[2] ? `${m[1]} ${m[2]}` : m[1];
      const exps = [...m[3].matchAll(/exp "([^"]+)"/g)].map(x => `(export "${x[1]}")`).join(' ');
      wat.push(`  (memory ${exps ? exps + ' ' : ''}${lim})`);
    } else if ((m = line.match(/^tbl (\d+)(?:\.\.(\d+))? (\S+)(.*)$/))) {
      const lim = m[2] ? `${m[1]} ${m[2]}` : m[1];
      const exps = [...m[4].matchAll(/exp "([^"]+)"/g)].map(x => `(export "${x[1]}")`).join(' ');
      wat.push(`  (table ${exps ? exps + ' ' : ''}${lim} ${m[3]})`);
    } else if ((m = line.match(/^elem (-?\d+) \[([^\]]*)\]$/))) {
      const fns = m[2].trim() ? m[2].split(',').map(s => s.trim()).join(' ') : '';
      wat.push(`  (elem (i32.const ${m[1]}) func ${fns})`);
    } else if ((m = line.match(/^glob (\$g\d+):(mut )?(\S+) = (\S+)(.*)$/))) {
      const gType = m[2] ? `(mut ${m[3]})` : m[3];
      const initWat = compileCompactExprToWat(m[4], 0)[0];
      const exps = [...m[5].matchAll(/exp "([^"]+)"/g)].map(x => `(export "${x[1]}")`).join(' ');
      wat.push(`  (global ${m[1]} ${exps ? exps + ' ' : ''}${gType} (${initWat}))`);
    } else if ((m = line.match(/^data (0x[0-9a-fA-F]+|\d+) (".*")$/))) {
      const off = m[1].startsWith('0x') ? parseInt(m[1], 16) : Number(m[1]);
      wat.push(`  (data (i32.const ${off}) ${m[2]})`);
    } else if ((m = line.match(/^start (\$[A-Za-z0-9_]+)$/))) {
      wat.push(`  (start ${m[1]})`);
    } else if ((m = line.match(/^fn (\$[A-Za-z0-9_]+)\(([^)]*)\)(?:->(\([^)]+\)|[^\s{]+))?(.*)\{$/))) {
      const fnName = m[1];
      const params = m[2].trim() ? m[2].split(',').map(x => x.trim().split(':')[1]) : [];
      const pWat = params.length ? ' ' + params.map(t => `(param ${t})`).join(' ') : '';
      let rWat = '';
      if (m[3]) {
        if (m[3].startsWith('(')) rWat = ' ' + m[3].slice(1, -1).split(',').map(t => `(result ${t.trim()})`).join(' ');
        else rWat = ` (result ${m[3]})`;
      }
      const exps = [...(m[4] ?? '').matchAll(/exp "([^"]+)"/g)].map(x => `(export "${x[1]}")`).join(' ');
      wat.push(`  (func ${fnName}${exps ? ' ' + exps : ''}${pWat}${rWat}`);
      // Parse function body lines until matching '}'
      let depth = 1;
      const bodyLines = [];
      while (i < end && depth > 0) {
        const bl = rawLines[i++];
        if (bl === '}') {
          depth--;
          if (depth > 0) bodyLines.push(bl);
        } else if (bl === '} else {') {
          bodyLines.push(bl);
        } else {
          if (bl.endsWith('{')) depth++;
          bodyLines.push(bl);
        }
      }
      const labelStack = [];
      const resolveLabel = tok => tok.startsWith('@') ? '$' + tok.slice(1) : tok;
      for (const bl of bodyLines) {
        let bm;
        if ((bm = bl.match(/^loc (.+)$/))) {
          const types = bm[1].split(',').map(s => s.trim().split(':')[1]);
          wat.push(`    ${types.map(t => `(local ${t})`).join(' ')}`);
        } else if ((bm = bl.match(/^(block|loop) @([A-Za-z0-9_]+)(?: ([^ {]+))? \{$/))) {
          const sig = parseWatBlockSig(bm[3]);
          labelStack.push(bm[2]);
          wat.push(`    ${bm[1]} $${bm[2]}${sig ? ' ' + sig : ''}`);
        } else if ((bm = bl.match(/^if @([A-Za-z0-9_]+)(?: ([^ (]+))? \((.+)\) \{$/))) {
          const sig = parseWatBlockSig(bm[2]);
          for (const w of compileCompactExprToWat(bm[3], params.length)) wat.push(`    ${w}`);
          labelStack.push(bm[1]);
          wat.push(`    if $${bm[1]}${sig ? ' ' + sig : ''}`);
        } else if (bl === '} else {') {
          wat.push('    else');
        } else if (bl === '}') {
          labelStack.pop();
          wat.push('    end');
        } else if (bl === 'nop') {
          wat.push('    nop');
        } else if (bl === 'trap') {
          wat.push('    unreachable');
        } else if (bl === 'ret') {
          wat.push('    return');
        } else if ((bm = bl.match(/^ret (.+)$/))) {
          for (const w of compileCompactExprToWat(bm[1], params.length)) wat.push(`    ${w}`);
          wat.push('    return');
        } else if ((bm = bl.match(/^push (.+)$/))) {
          for (const w of compileCompactExprToWat(bm[1], params.length)) wat.push(`    ${w}`);
        } else if ((bm = bl.match(/^drop (.+)$/))) {
          for (const w of compileCompactExprToWat(bm[1], params.length)) wat.push(`    ${w}`);
          wat.push('    drop');
        } else if ((bm = bl.match(/^br (@[A-Za-z0-9_]+|\d+)$/))) {
          wat.push(`    br ${resolveLabel(bm[1])}`);
        } else if ((bm = bl.match(/^br_if (@[A-Za-z0-9_]+|\d+) \((.+)\)$/))) {
          for (const w of compileCompactExprToWat(bm[2], params.length)) wat.push(`    ${w}`);
          wat.push(`    br_if ${resolveLabel(bm[1])}`);
        } else if ((bm = bl.match(/^br_table \((.+)\) \[([^\]]*)\] def (@[A-Za-z0-9_]+|\d+)$/))) {
          for (const w of compileCompactExprToWat(bm[1], params.length)) wat.push(`    ${w}`);
          const targets = bm[2].trim() ? bm[2].split(',').map(t => resolveLabel(t.trim())).join(' ') : '';
          wat.push(`    br_table ${targets}${targets ? ' ' : ''}${resolveLabel(bm[3])}`);
        } else if ((bm = bl.match(/^mem\.(copy|fill)\((.+)\)$/))) {
          const args = splitTopLevelArgs(bm[2]);
          for (const a of args) for (const w of compileCompactExprToWat(a, params.length)) wat.push(`    ${w}`);
          wat.push(`    memory.${bm[1]}`);
        } else if ((bm = bl.match(/^m\.([A-Za-z0-9_]+)\[(.+)\] = (.+)$/))) {
          const watOp = STORE_TAG_TO_WAT[bm[1]];
          demand(watOp, `Unknown store tag m.${bm[1]}`);
          // Extract optional trailing +offset on address
          const addrRaw = bm[2].trim();
          const offMatch = addrRaw.match(/^(.+?)\s*\+\s*(\d+)$/);
          let addrExpr = addrRaw, offset = 0;
          if (offMatch) {
            // Check parens balanced in offMatch[1]
            let d = 0, ok = true;
            for (const ch of offMatch[1]) {
              if (ch === '(' || ch === '[') d++;
              else if (ch === ')' || ch === ']') { d--; if (d < 0) ok = false; }
            }
            if (ok && d === 0) { addrExpr = offMatch[1]; offset = Number(offMatch[2]); }
          }
          for (const w of compileCompactExprToWat(addrExpr, params.length)) wat.push(`    ${w}`);
          for (const w of compileCompactExprToWat(bm[3], params.length)) wat.push(`    ${w}`);
          wat.push(`    ${offset ? `${watOp} offset=${offset}` : watOp}`);
        } else if ((bm = bl.match(/^([pL]\d+) = (.+)$/))) {
          const idx = Number(bm[1].slice(1));
          for (const w of compileCompactExprToWat(bm[2], params.length)) wat.push(`    ${w}`);
          wat.push(`    local.set ${idx}`);
        } else if ((bm = bl.match(/^(\$g\d+) = (.+)$/))) {
          for (const w of compileCompactExprToWat(bm[2], params.length)) wat.push(`    ${w}`);
          wat.push(`    global.set ${bm[1]}`);
        } else if (/^(\$[A-Za-z0-9_]+|call_ind)\b/.test(bl)) {
          for (const w of compileCompactExprToWat(bl, params.length)) wat.push(`    ${w}`);
        } else {
          throw new TypeError(`Unrecognized compact-ir statement: "${bl}"`);
        }
      }
      wat.push('  )');
    } else {
      throw new TypeError(`Unrecognized compact-ir top-level line: "${line}"`);
    }
  }
  wat.push(')');
  return wat.join('\n');
}

// ==================== Memory Diff & Initial Patch Utilities ====================

export function normalizeInitialMemory(patches = []) {
  if (!patches || !patches.length) return [];
  demand(Array.isArray(patches), 'initialMemory must be an array');
  return patches.map(p => {
    demand(plain(p) && Number.isInteger(p.offset) && p.offset >= 0, 'Invalid initialMemory patch offset');
    let bytes;
    if (typeof p.utf8 === 'string') {
      bytes = new Uint8Array(Buffer.from(p.utf8, 'utf8'));
    } else if (typeof p.hex === 'string') {
      demand(/^[0-9a-fA-F]*$/.test(p.hex) && p.hex.length % 2 === 0, 'Invalid initialMemory hex');
      bytes = new Uint8Array(Buffer.from(p.hex, 'hex'));
    } else if (Array.isArray(p.bytes)) {
      bytes = Uint8Array.from(p.bytes.map(b => b & 0xff));
    } else {
      throw new TypeError('initialMemory patch requires utf8, hex, or bytes');
    }
    return {offset: p.offset, bytes, hex: Buffer.from(bytes).toString('hex'), ...(typeof p.utf8 === 'string' ? {utf8: p.utf8} : {})};
  });
}

export function computeMemoryDiffs(before, after) {
  if (!before || !after) return [];
  const len = Math.max(before.length, after.length);
  const diffs = [];
  let start = -1;
  for (let i = 0; i < len; i++) {
    const b0 = i < before.length ? before[i] : 0;
    const b1 = i < after.length ? after[i] : 0;
    if (b0 !== b1) {
      if (start < 0) start = i;
    } else if (start >= 0) {
      diffs.push({offset: start, hex: Buffer.from(after.subarray(start, i)).toString('hex')});
      start = -1;
    }
  }
  if (start >= 0) {
    diffs.push({offset: start, hex: Buffer.from(after.subarray(start, len)).toString('hex')});
  }
  return diffs;
}

export function canonicalizeMemoryDiffs(diffs) {
  if (!diffs || !diffs.length) return [];
  demand(Array.isArray(diffs), 'memoryDiffs must be an array');
  const map = new Map();
  for (const d of diffs) {
    demand(plain(d) && Number.isInteger(d.offset) && d.offset >= 0, 'Invalid memoryDiff offset');
    let bytes;
    if (typeof d.hex === 'string') {
      demand(/^[0-9a-fA-F]*$/.test(d.hex) && d.hex.length % 2 === 0, 'Invalid memoryDiff hex');
      bytes = Buffer.from(d.hex, 'hex');
    } else if (Array.isArray(d.bytes)) {
      bytes = Buffer.from(d.bytes.map(b => b & 0xff));
    } else {
      throw new TypeError('memoryDiff requires hex or bytes');
    }
    for (let i = 0; i < bytes.length; i++) map.set(d.offset + i, bytes[i]);
  }
  const offsets = [...map.keys()].sort((a, b) => a - b);
  const out = [];
  let i = 0;
  while (i < offsets.length) {
    const start = offsets[i];
    const run = [map.get(start)];
    let cur = start;
    i++;
    while (i < offsets.length && offsets[i] === cur + 1) {
      cur = offsets[i];
      run.push(map.get(cur));
      i++;
    }
    out.push({offset: start, hex: Buffer.from(run).toString('hex')});
  }
  return out;
}

function formatBytesPreview(offset, bytes) {
  const end = offset + bytes.length;
  const printable = bytes.length >= 2 && bytes.length <= 64 && bytes.every(b => b >= 0x20 && b <= 0x7e);
  if (printable) return `mem[0x${offset.toString(16)}..0x${end.toString(16)}] = ${JSON.stringify(Buffer.from(bytes).toString('utf8'))}`;
  const hex = Buffer.from(bytes.subarray(0, 32)).toString('hex');
  const suffix = bytes.length > 32 ? `...(${bytes.length}B)` : '';
  return `mem[0x${offset.toString(16)}..0x${end.toString(16)}] = 0x${hex}${suffix}`;
}

// ==================== Host / WASI Tool Specs & Commutative Reads ====================

export const WASM_HOST_TOOLS = Object.freeze({
  'kv.get': {
    commutativeRead: true,
    description: 'Read UTF-8 string value for key from KV store (arguments: [key]). Returns string or null.',
  },
  'kv.set': {
    commutativeRead: false,
    description: 'Set UTF-8 string value for key in KV store (arguments: [key, value]). Returns 0.',
  },
  'kv.has': {
    commutativeRead: true,
    description: 'Check if key exists in KV store (arguments: [key]). Returns 1 if present else 0.',
  },
  'kv.delete': {
    commutativeRead: false,
    description: 'Delete key from KV store (arguments: [key]). Returns 1 if deleted else 0.',
  },
  'env.get': {
    commutativeRead: true,
    description: 'Read environment variable value (arguments: [name]). Returns string or null.',
  },
  'fs.readText': {
    commutativeRead: true,
    description: 'Read UTF-8 file text from sandbox filesystem (arguments: [path]). Returns string or null.',
  },
  'fs.writeText': {
    commutativeRead: false,
    description: 'Write UTF-8 text to sandbox filesystem path (arguments: [path, text]). Returns 0.',
  },
  'fs.exists': {
    commutativeRead: true,
    description: 'Check if path exists in sandbox filesystem (arguments: [path]). Returns 1 if present else 0.',
  },
  'fs.unlink': {
    commutativeRead: false,
    description: 'Delete path from sandbox filesystem (arguments: [path]). Returns 1 if deleted else 0.',
  },
  'http.get': {
    commutativeRead: true,
    description: 'Perform deterministic HTTP GET (arguments: [url]). Returns UTF-8 response string or null on error.',
  },
  'host.read': {
    commutativeRead: true,
    description: 'Read value from host channel (arguments: ["u32", id] or ["buf", channel, offset, len]).',
  },
  'host.write': {
    commutativeRead: false,
    description: 'Write value to host channel (arguments: ["u32", id, val] or ["buf", channel, data]). Returns 0.',
  },
  'wasi.fd_write': {
    commutativeRead: false,
    description: 'Write UTF-8 text to WASI file descriptor (arguments: [fd, text]). Returns bytes written.',
  },
  'wasi.clock_time_get': {
    commutativeRead: false,
    description: 'Read monotonic/realtime WASI clock nanoseconds as uint64 string (arguments: [clockId]).',
  },
});

export function isWasmCommutativeRead(op) {
  return Boolean(WASM_HOST_TOOLS[op]?.commutativeRead);
}

// Map (wasmImportModule, wasmImportName) -> declared tool name
export function wasmImportToToolName(modName, fieldName) {
  const key = `${modName}.${fieldName}`;
  const map = {
    'env.kv_get': 'kv.get',
    'env.kv_set': 'kv.set',
    'env.kv_has': 'kv.has',
    'env.kv_delete': 'kv.delete',
    'env.env_get': 'env.get',
    'env.fs_read': 'fs.readText',
    'env.fs_write': 'fs.writeText',
    'env.fs_exists': 'fs.exists',
    'env.fs_unlink': 'fs.unlink',
    'env.http_get': 'http.get',
    'env.read_u32': 'host.read',
    'env.write_u32': 'host.write',
    'env.host_read': 'host.read',
    'env.host_write': 'host.write',
    'wasi_snapshot_preview1.fd_write': 'wasi.fd_write',
    'wasi_snapshot_preview1.clock_time_get': 'wasi.clock_time_get',
  };
  return map[key] ?? `${modName}.${fieldName}`;
}

export function createWasmWorld(initialWorld = {}) {
  const kv = new Map();
  const env = new Map();
  const fs = new Map();
  const u32Slots = new Map();
  const buffers = new Map();
  const http = new Map();
  const fds = new Map();
  let clockNs = BigInt(initialWorld.clockNs ?? 1700000000000000000n);
  let hasFs = plain(initialWorld.fs);

  if (plain(initialWorld.kv)) for (const [k, v] of Object.entries(initialWorld.kv)) kv.set(String(k), String(v));
  if (plain(initialWorld.env)) for (const [k, v] of Object.entries(initialWorld.env)) env.set(String(k), String(v));
  if (plain(initialWorld.fs)) for (const [k, v] of Object.entries(initialWorld.fs)) fs.set(String(k), String(v));
  if (plain(initialWorld.u32)) for (const [k, v] of Object.entries(initialWorld.u32)) u32Slots.set(Number(k), Number(v) | 0);
  if (plain(initialWorld.buffers)) for (const [k, v] of Object.entries(initialWorld.buffers)) buffers.set(Number(k), String(v));
  if (plain(initialWorld.http)) for (const [k, v] of Object.entries(initialWorld.http)) http.set(String(k), v === null ? null : String(v));

  function invoke(toolOp, args) {
    switch (toolOp) {
      case 'kv.get':
        return kv.has(String(args[0])) ? kv.get(String(args[0])) : null;
      case 'kv.set':
        kv.set(String(args[0]), String(args[1]));
        return 0;
      case 'kv.has':
        return kv.has(String(args[0])) ? 1 : 0;
      case 'kv.delete':
        return kv.delete(String(args[0])) ? 1 : 0;
      case 'env.get':
        return env.has(String(args[0])) ? env.get(String(args[0])) : null;
      case 'fs.readText':
        hasFs = true;
        return fs.has(String(args[0])) ? fs.get(String(args[0])) : null;
      case 'fs.writeText':
        hasFs = true;
        fs.set(String(args[0]), String(args[1]));
        return 0;
      case 'fs.exists':
        hasFs = true;
        return fs.has(String(args[0])) ? 1 : 0;
      case 'fs.unlink':
        hasFs = true;
        return fs.delete(String(args[0])) ? 1 : 0;
      case 'http.get':
        return http.has(String(args[0])) ? http.get(String(args[0])) : null;
      case 'host.read':
        if (args[0] === 'u32') return u32Slots.get(Number(args[1])) ?? 0;
        if (args[0] === 'buf') {
          const raw = buffers.get(Number(args[1])) ?? '';
          return raw.slice(Number(args[2]), Number(args[2]) + Number(args[3]));
        }
        return null;
      case 'host.write':
        if (args[0] === 'u32') { u32Slots.set(Number(args[1]), Number(args[2]) | 0); return 0; }
        if (args[0] === 'buf') {
          const ch = Number(args[1]);
          buffers.set(ch, (buffers.get(ch) ?? '') + String(args[2]));
          return 0;
        }
        return 0;
      case 'wasi.fd_write': {
        const fd = Number(args[0]);
        const text = String(args[1]);
        fds.set(fd, (fds.get(fd) ?? '') + text);
        return Buffer.byteLength(text, 'utf8');
      }
      case 'wasi.clock_time_get': {
        const val = clockNs.toString();
        clockNs += 1000000n;
        return val;
      }
      default:
        throw new TypeError(`Unsupported WASM host tool: ${toolOp}`);
    }
  }

  function snapshot() {
    const out = {
      kv: Object.fromEntries([...kv.entries()].sort((a, b) => a[0].localeCompare(b[0]))),
      u32: Object.fromEntries([...u32Slots.entries()].sort((a, b) => a[0] - b[0])),
      buffers: Object.fromEntries([...buffers.entries()].sort((a, b) => a[0] - b[0])),
      fds: Object.fromEntries([...fds.entries()].sort((a, b) => a[0] - b[0])),
    };
    if (hasFs || fs.size > 0) {
      out.fs = Object.fromEntries([...fs.entries()].sort((a, b) => a[0].localeCompare(b[0])));
    }
    return out;
  }

  return {invoke, snapshot};
}

/** Build deterministic host import handlers shared identically by BOTH the JS
 * semantic tracer AND native V8 WebAssembly.Instance! */
export function createWasmHostBridge(parsedMod, {getMemoryBytes, worldSpec = null, fixtureCalls = null, onCall = null}) {
  const world = worldSpec ? createWasmWorld(worldSpec) : null;
  let fixtureCursor = 0;
  const recordedCalls = [];

  function dispatchTool(toolOp, toolArgs, meta = {}) {
    let result;
    if (world) {
      result = world.invoke(toolOp, toolArgs);
    } else if (Array.isArray(fixtureCalls)) {
      demand(fixtureCursor < fixtureCalls.length, `Unexpected WASM host call ${toolOp}`);
      const expected = fixtureCalls[fixtureCursor++];
      demand(expected.operation === toolOp && isDeepStrictEqual(expected.arguments, toolArgs),
        `WASM fixture mismatch: expected ${expected.operation}(${JSON.stringify(expected.arguments)}), got ${toolOp}(${JSON.stringify(toolArgs)})`);
      result = expected.result;
    } else {
      throw new TypeError(`No host world or fixture configured for ${toolOp}`);
    }
    const rec = {
      operation: toolOp,
      arguments: clone(toolArgs),
      result: clone(result),
      commutativeRead: isWasmCommutativeRead(toolOp),
      ...meta,
    };
    recordedCalls.push(rec);
    if (onCall) onCall(rec);
    return result;
  }

  function readMemUtf8(ptr, len) {
    const mem = getMemoryBytes();
    const uPtr = ptr >>> 0, uLen = len >>> 0;
    if (uPtr + uLen > mem.length) throw new WasmTrapError('out of bounds memory access');
    return Buffer.from(mem.subarray(uPtr, uPtr + uLen)).toString('utf8');
  }

  function writeMemUtf8(outPtr, outCap, text) {
    const mem = getMemoryBytes();
    const uPtr = outPtr >>> 0, uCap = outCap >>> 0;
    const encoded = Buffer.from(text, 'utf8');
    const n = Math.min(encoded.length, uCap);
    if (uPtr + n > mem.length) throw new WasmTrapError('out of bounds memory access');
    mem.set(encoded.subarray(0, n), uPtr);
    return n | 0;
  }

  function makeHandler(modName, fieldName) {
    const key = `${modName}.${fieldName}`;
    switch (key) {
      case 'env.read_u32':
        return keyId => {
          const val = dispatchTool('host.read', ['u32', keyId | 0], {readRange: null, writeRange: null});
          return Number(val) | 0;
        };
      case 'env.write_u32':
        return (keyId, val) => {
          dispatchTool('host.write', ['u32', keyId | 0, val | 0], {readRange: null, writeRange: null});
          return 0;
        };
      case 'env.kv_get':
        return (keyPtr, keyLen, outPtr, outCap) => {
          const k = readMemUtf8(keyPtr, keyLen);
          const v = dispatchTool('kv.get', [k], {
            readRange: [keyPtr >>> 0, (keyPtr >>> 0) + (keyLen >>> 0)],
            writeRange: [outPtr >>> 0, (outPtr >>> 0) + (outCap >>> 0)],
          });
          if (v === null || v === undefined) return -1;
          return writeMemUtf8(outPtr, outCap, String(v));
        };
      case 'env.kv_set':
        return (keyPtr, keyLen, valPtr, valLen) => {
          const k = readMemUtf8(keyPtr, keyLen);
          const v = readMemUtf8(valPtr, valLen);
          dispatchTool('kv.set', [k, v], {readRange: null, writeRange: null});
          return 0;
        };
      case 'env.kv_has':
        return (keyPtr, keyLen) => {
          const k = readMemUtf8(keyPtr, keyLen);
          const v = dispatchTool('kv.has', [k], {
            readRange: [keyPtr >>> 0, (keyPtr >>> 0) + (keyLen >>> 0)],
            writeRange: null,
          });
          return Number(v) ? 1 : 0;
        };
      case 'env.kv_delete':
        return (keyPtr, keyLen) => {
          const k = readMemUtf8(keyPtr, keyLen);
          const v = dispatchTool('kv.delete', [k], {readRange: null, writeRange: null});
          return Number(v) ? 1 : 0;
        };
      case 'env.env_get':
        return (keyPtr, keyLen, outPtr, outCap) => {
          const k = readMemUtf8(keyPtr, keyLen);
          const v = dispatchTool('env.get', [k], {
            readRange: [keyPtr >>> 0, (keyPtr >>> 0) + (keyLen >>> 0)],
            writeRange: [outPtr >>> 0, (outPtr >>> 0) + (outCap >>> 0)],
          });
          if (v === null || v === undefined) return -1;
          return writeMemUtf8(outPtr, outCap, String(v));
        };
      case 'env.fs_read':
        return (pathPtr, pathLen, outPtr, outCap) => {
          const p = readMemUtf8(pathPtr, pathLen);
          const v = dispatchTool('fs.readText', [p], {
            readRange: [pathPtr >>> 0, (pathPtr >>> 0) + (pathLen >>> 0)],
            writeRange: [outPtr >>> 0, (outPtr >>> 0) + (outCap >>> 0)],
          });
          if (v === null || v === undefined) return -1;
          return writeMemUtf8(outPtr, outCap, String(v));
        };
      case 'env.fs_write':
        return (pathPtr, pathLen, valPtr, valLen) => {
          const p = readMemUtf8(pathPtr, pathLen);
          const v = readMemUtf8(valPtr, valLen);
          dispatchTool('fs.writeText', [p, v], {readRange: null, writeRange: null});
          return 0;
        };
      case 'env.fs_exists':
        return (pathPtr, pathLen) => {
          const p = readMemUtf8(pathPtr, pathLen);
          const v = dispatchTool('fs.exists', [p], {
            readRange: [pathPtr >>> 0, (pathPtr >>> 0) + (pathLen >>> 0)],
            writeRange: null,
          });
          return Number(v) ? 1 : 0;
        };
      case 'env.fs_unlink':
        return (pathPtr, pathLen) => {
          const p = readMemUtf8(pathPtr, pathLen);
          const v = dispatchTool('fs.unlink', [p], {readRange: null, writeRange: null});
          return Number(v) ? 1 : 0;
        };
      case 'env.http_get':
        return (urlPtr, urlLen, outPtr, outCap) => {
          const url = readMemUtf8(urlPtr, urlLen);
          const v = dispatchTool('http.get', [url], {
            readRange: [urlPtr >>> 0, (urlPtr >>> 0) + (urlLen >>> 0)],
            writeRange: [outPtr >>> 0, (outPtr >>> 0) + (outCap >>> 0)],
          });
          if (v === null || v === undefined) return -1;
          return writeMemUtf8(outPtr, outCap, String(v));
        };
      case 'env.host_read':
        return (ch, off, len, outPtr) => {
          const v = dispatchTool('host.read', ['buf', ch | 0, off | 0, len | 0], {
            readRange: null,
            writeRange: [outPtr >>> 0, (outPtr >>> 0) + (len >>> 0)],
          });
          if (v === null || v === undefined) return -1;
          return writeMemUtf8(outPtr, len >>> 0, String(v));
        };
      case 'env.host_write':
        return (ch, ptr, len) => {
          const text = readMemUtf8(ptr, len);
          dispatchTool('host.write', ['buf', ch | 0, text], {readRange: null, writeRange: null});
          return 0;
        };
      case 'wasi_snapshot_preview1.fd_write':
        return (fd, iovsPtr, iovsLen, nwrittenPtr) => {
          const mem = getMemoryBytes();
          const view = new DataView(mem.buffer, mem.byteOffset, mem.byteLength);
          const base = iovsPtr >>> 0, count = iovsLen >>> 0;
          if (base + count * 8 > mem.length) throw new WasmTrapError('out of bounds memory access');
          const chunks = [];
          for (let k = 0; k < count; k++) {
            const bufPtr = view.getUint32(base + k * 8, true);
            const bufLen = view.getUint32(base + k * 8 + 4, true);
            if (bufPtr + bufLen > mem.length) throw new WasmTrapError('out of bounds memory access');
            chunks.push(Buffer.from(mem.subarray(bufPtr, bufPtr + bufLen)));
          }
          const fullText = Buffer.concat(chunks).toString('utf8');
          const written = Number(dispatchTool('wasi.fd_write', [fd | 0, fullText], {readRange: null, writeRange: null})) >>> 0;
          const nw = nwrittenPtr >>> 0;
          if (nw + 4 > mem.length) throw new WasmTrapError('out of bounds memory access');
          view.setUint32(nw, written, true);
          return 0;
        };
      case 'wasi_snapshot_preview1.clock_time_get':
        return (clockId, _precision, outPtr) => {
          const mem = getMemoryBytes();
          const view = new DataView(mem.buffer, mem.byteOffset, mem.byteLength);
          const nsStr = dispatchTool('wasi.clock_time_get', [clockId | 0], {readRange: null, writeRange: null});
          const op = outPtr >>> 0;
          if (op + 8 > mem.length) throw new WasmTrapError('out of bounds memory access');
          view.setBigUint64(op, BigInt(nsStr), true);
          return 0;
        };
      default:
        throw new TypeError(`Unsupported WASM host import ${key}`);
    }
  }

  const importObject = {};
  const handlersByFuncIdx = new Map();
  let impIdx = 0;
  for (const im of parsedMod.imports) {
    if (im.kind === 'func') {
      const fn = makeHandler(im.module, im.name);
      if (!importObject[im.module]) importObject[im.module] = {};
      importObject[im.module][im.name] = fn;
      handlersByFuncIdx.set(impIdx++, fn);
    }
  }

  return {importObject, handlersByFuncIdx, recordedCalls, world};
}

// ==================== Exact Numeric Helpers (WASM Spec Parity) ====================

const f32Buf = new ArrayBuffer(8);
const f32View = new DataView(f32Buf);

function i32Clz(x) { return Math.clz32(x | 0); }
function i32Ctz(x) {
  const u = x >>> 0;
  if (u === 0) return 32;
  return 31 - Math.clz32(u & -u);
}
function i32Popcnt(x) {
  let u = x >>> 0, c = 0;
  while (u) { u &= u - 1; c++; }
  return c;
}
function i32Rotl(a, b) {
  const s = b & 31, u = a >>> 0;
  return ((u << s) | (u >>> ((32 - s) & 31))) | 0;
}
function i32Rotr(a, b) {
  const s = b & 31, u = a >>> 0;
  return ((u >>> s) | (u << ((32 - s) & 31))) | 0;
}
function i64Clz(x) {
  let u = BigInt.asUintN(64, x);
  if (u === 0n) return 64n;
  let n = 0n;
  for (let bit = 63n; bit >= 0n; bit--) {
    if ((u >> bit) & 1n) break;
    n++;
  }
  return n;
}
function i64Ctz(x) {
  let u = BigInt.asUintN(64, x);
  if (u === 0n) return 64n;
  let n = 0n;
  while ((u & 1n) === 0n) { u >>= 1n; n++; }
  return n;
}
function i64Popcnt(x) {
  let u = BigInt.asUintN(64, x), c = 0n;
  while (u !== 0n) { u &= u - 1n; c++; }
  return c;
}
function i64Rotl(a, b) {
  const s = BigInt.asUintN(64, b) & 63n;
  const u = BigInt.asUintN(64, a);
  return BigInt.asIntN(64, ((u << s) | (u >> ((64n - s) & 63n))) & MASK64);
}
function i64Rotr(a, b) {
  const s = BigInt.asUintN(64, b) & 63n;
  const u = BigInt.asUintN(64, a);
  return BigInt.asIntN(64, ((u >> s) | (u << ((64n - s) & 63n))) & MASK64);
}
function wasmNearest(x) {
  if (Number.isNaN(x) || !Number.isFinite(x) || x === 0) return x;
  const r = Math.round(x);
  if (Math.abs(x - Math.floor(x)) === 0.5) {
    // Round half to even
    const lo = Math.floor(x), hi = Math.ceil(x);
    return (lo % 2 === 0) ? (lo === 0 && x < 0 ? -0 : lo) : hi;
  }
  return r === 0 && x < 0 ? -0 : r;
}
function wasmMin(a, b) {
  if (Number.isNaN(a) || Number.isNaN(b)) return NaN;
  if (a === 0 && b === 0) return (Object.is(a, -0) || Object.is(b, -0)) ? -0 : 0;
  return a < b ? a : b;
}
function wasmMax(a, b) {
  if (Number.isNaN(a) || Number.isNaN(b)) return NaN;
  if (a === 0 && b === 0) return (Object.is(a, 0) || Object.is(b, 0)) ? 0 : -0;
  return a > b ? a : b;
}
function wasmCopysign(a, b) {
  f32View.setFloat64(0, b, true);
  const negB = (f32View.getUint8(7) & 0x80) !== 0;
  f32View.setFloat64(0, a, true);
  let hi = f32View.getUint8(7) & 0x7f;
  if (negB) hi |= 0x80;
  f32View.setUint8(7, hi);
  return f32View.getFloat64(0, true);
}
function wasmTruncI32S(x) {
  if (Number.isNaN(x)) throw new WasmTrapError('invalid conversion to integer');
  const t = Math.trunc(x);
  if (t < -2147483648 || t > 2147483647) throw new WasmTrapError('invalid conversion to integer');
  return t | 0;
}
function wasmTruncI32U(x) {
  if (Number.isNaN(x)) throw new WasmTrapError('invalid conversion to integer');
  const t = Math.trunc(x);
  if (t < 0 || t > 4294967295) throw new WasmTrapError('invalid conversion to integer');
  return t | 0;
}
function wasmTruncI64S(x) {
  if (Number.isNaN(x)) throw new WasmTrapError('invalid conversion to integer');
  const t = Math.trunc(x);
  if (t < -9223372036854775808 || t >= 9223372036854775808) throw new WasmTrapError('invalid conversion to integer');
  return BigInt(t);
}
function wasmTruncI64U(x) {
  if (Number.isNaN(x)) throw new WasmTrapError('invalid conversion to integer');
  const t = Math.trunc(x);
  if (t < 0 || t >= 18446744073709551616) throw new WasmTrapError('invalid conversion to integer');
  return BigInt.asIntN(64, BigInt(t));
}
function wasmTruncSatI32S(x) {
  if (Number.isNaN(x)) return 0;
  if (x <= -2147483648) return -2147483648;
  if (x >= 2147483647) return 2147483647;
  return Math.trunc(x) | 0;
}
function wasmTruncSatI32U(x) {
  if (Number.isNaN(x) || x <= 0) return 0;
  if (x >= 4294967295) return -1;
  return Math.trunc(x) | 0;
}
function wasmTruncSatI64S(x) {
  if (Number.isNaN(x)) return 0n;
  if (x <= -9223372036854775808) return MIN_I64;
  if (x >= 9223372036854775808) return MAX_I64;
  return BigInt(Math.trunc(x));
}
function wasmTruncSatI64U(x) {
  if (Number.isNaN(x) || x <= 0) return 0n;
  if (x >= 18446744073709551616) return -1n;
  return BigInt.asIntN(64, BigInt(Math.trunc(x)));
}

// ==================== Semantic Checkpoint WASM Interpreter / Tracer ====================

class BranchSignal {
  constructor(depth, values) {
    this.depth = depth;
    this.values = values;
  }
}
class ReturnSignal {
  constructor(values) {
    this.values = values;
  }
}

export function executeWasmTraced(wasmBytes, {
  entry,
  args = [],
  initialMemory = [],
  worldSpec = null,
  fixtureCalls = null,
  maxSteps = 200000,
  maxCallDepth = 64,
} = {}) {
  const mod = parseWasmBinary(wasmBytes);
  const normPatches = normalizeInitialMemory(initialMemory);

  // Initialize memory
  let memory = null;
  let memView = null;
  const setMemory = newBuf => {
    memory = newBuf;
    memView = new DataView(memory.buffer, memory.byteOffset, memory.byteLength);
  };
  if (mod.memories.length > 0) {
    const pages = mod.memories[0].limits.min;
    setMemory(new Uint8Array(pages * PAGE_SIZE));
  }

  // Initialize globals
  const globals = mod.globals.map(g => {
    const init = evalConstInitExpr(g.init);
    return {type: g.valType, mutable: g.mutable, value: init.value};
  });

  // Initialize data segments
  for (const d of mod.datas) {
    const off = evalConstInitExpr(d.offsetExpr).value >>> 0;
    demand(memory && off + d.data.length <= memory.length, 'Data segment out of bounds');
    memory.set(d.data, off);
  }

  // Apply task-specific initial memory patches BEFORE capturing baseline snapshot
  for (const p of normPatches) {
    demand(memory && p.offset + p.bytes.length <= memory.length, 'initialMemory patch out of bounds');
    memory.set(p.bytes, p.offset);
  }
  const initialMemorySnapshot = memory ? new Uint8Array(memory) : null;
  let lastTurnMemorySnapshot = memory ? new Uint8Array(memory) : null;

  // Initialize tables
  const tables = mod.tables.map(t => new Array(t.limits.min).fill(null));
  for (const el of mod.elements) {
    const off = evalConstInitExpr(el.offsetExpr).value >>> 0;
    const tbl = tables[el.tableIdx];
    for (let k = 0; k < el.funcIndices.length; k++) {
      if (off + k < tbl.length) tbl[off + k] = el.funcIndices[k];
    }
  }

  // Checkpoint trace storage segmented by host tool calls
  const turnTraces = [[]];
  let curTrace = turnTraces[0];
  let steps = 0;
  let callDepth = 0;
  let suppressedLoopDepth = 0;

  function emit(line) {
    if (curTrace.length < 180) curTrace.push(line);
  }

  function emitMemoryDiffCheckpoint() {
    if (!memory || !lastTurnMemorySnapshot) return;
    const diffs = computeMemoryDiffs(lastTurnMemorySnapshot, memory);
    for (const d of diffs.slice(0, 8)) {
      emit(formatBytesPreview(d.offset, Buffer.from(d.hex, 'hex')));
    }
    if (diffs.length > 8) emit(`mem: +${diffs.length - 8} more ranges`);
    lastTurnMemorySnapshot = new Uint8Array(memory);
  }

  const hostBridge = createWasmHostBridge(mod, {
    getMemoryBytes: () => {
      if (!memory) throw new WasmTrapError('out of bounds memory access');
      return memory;
    },
    worldSpec,
    fixtureCalls,
    onCall: rec => {
      emitMemoryDiffCheckpoint();
      emit(`host ${rec.operation}(${JSON.stringify(rec.arguments)})`);
      curTrace = [];
      turnTraces.push(curTrace);
    },
  });

  function checkAddr(base, offset, width) {
    if (!memory) throw new WasmTrapError('out of bounds memory access');
    const addr = (base >>> 0) + (offset >>> 0);
    if (addr < 0 || addr + width > memory.length) throw new WasmTrapError('out of bounds memory access');
    return addr;
  }

  function coerceArg(val, type) {
    if (type === 'i32') return Number(val) | 0;
    if (type === 'i64') return BigInt.asIntN(64, typeof val === 'bigint' ? val : BigInt(val));
    if (type === 'f32') return Math.fround(Number(val));
    if (type === 'f64') return Number(val);
    return val;
  }

  function defaultVal(type) {
    if (type === 'i64') return 0n;
    return 0;
  }

  function snapshotLocals(locals) {
    return locals.map(v => v);
  }

  function diffLocalsStr(before, after, paramCount) {
    const parts = [];
    for (let i = 0; i < after.length; i++) {
      if (!wasmValuesEqual(before[i], after[i])) {
        const name = i < paramCount ? `p${i}` : `L${i}`;
        parts.push(`${name}=${formatWasmVal(after[i])}`);
      }
    }
    return parts.join(', ');
  }

  function invokeFunc(funcIdx, callArgs) {
    const fn = mod.functions[funcIdx];
    if (!fn) throw new WasmTrapError('undefined element');
    if (fn.isImport) {
      const handler = hostBridge.handlersByFuncIdx.get(funcIdx);
      const coerced = fn.params.map((t, i) => coerceArg(callArgs[i], t));
      const res = handler(...coerced);
      // Update snapshot after host writes into memory
      if (memory) {
        const postDiffs = computeMemoryDiffs(lastTurnMemorySnapshot, memory);
        if (postDiffs.length) {
          for (const d of postDiffs.slice(0, 4)) emit(`host->${formatBytesPreview(d.offset, Buffer.from(d.hex, 'hex'))}`);
          lastTurnMemorySnapshot = new Uint8Array(memory);
        }
      }
      if (fn.results.length === 0) return [];
      return [coerceArg(res, fn.results[0])];
    }

    if (++callDepth > maxCallDepth) throw new WasmTrapError('call stack exhausted');
    const paramCount = fn.params.length;
    const locals = [
      ...fn.params.map((t, i) => coerceArg(callArgs[i], t)),
      ...fn.locals.map(defaultVal),
    ];

    if (suppressedLoopDepth === 0) {
      const argStr = fn.params.map((_, i) => `p${i}=${formatWasmVal(locals[i])}`).join(', ');
      emit(`call $${fn.name}(${argStr})`);
    }

    let loopCounter = 0;
    const stack = [];

    function execBlock(insts, labelArity, isLoop) {
      const baseHeight = stack.length;
      if (isLoop) {
        const myLoopId = ++loopCounter;
        const startLocals = snapshotLocals(locals);
        let iters = 0;
        const wasSuppressed = suppressedLoopDepth > 0;
        suppressedLoopDepth++;
        try {
          while (true) {
            iters++;
            stack.length = baseHeight;
            try {
              execSeq(insts);
              break;
            } catch (sig) {
              if (sig instanceof BranchSignal) {
                if (sig.depth === 0) {
                  // Continue loop
                  continue;
                }
                sig.depth--;
                throw sig;
              }
              throw sig;
            }
          }
        } finally {
          suppressedLoopDepth--;
          if (!wasSuppressed) {
            const delta = diffLocalsStr(startLocals, locals, paramCount);
            emit(`loop#${myLoopId} x${iters}${delta ? ' -> ' + delta : ''}`);
          }
        }
        return;
      }

      try {
        execSeq(insts);
      } catch (sig) {
        if (sig instanceof BranchSignal) {
          if (sig.depth === 0) {
            stack.length = baseHeight;
            for (const v of sig.values) stack.push(v);
            return;
          }
          sig.depth--;
          throw sig;
        }
        throw sig;
      }
    }

    const activeLabelArities = [fn.results.length];

    function execSeq(insts) {
      for (let ip = 0; ip < insts.length; ip++) {
        if (++steps > maxSteps) throw new WasmTrapError('step limit exceeded');
        const ins = insts[ip];
        const op = ins.op;

        switch (op) {
          case 'nop': break;
          case 'unreachable': throw new WasmTrapError('unreachable');
          case 'drop': stack.pop(); break;
          case 'select': {
            const c = stack.pop();
            const v2 = stack.pop();
            const v1 = stack.pop();
            stack.push((c | 0) !== 0 ? v1 : v2);
            break;
          }
          case 'i32.const': stack.push(ins.value | 0); break;
          case 'i64.const': stack.push(BigInt.asIntN(64, ins.value)); break;
          case 'f32.const': stack.push(Math.fround(ins.value)); break;
          case 'f64.const': stack.push(ins.value); break;

          case 'local.get': stack.push(locals[ins.idx]); break;
          case 'local.set': locals[ins.idx] = stack.pop(); break;
          case 'local.tee': locals[ins.idx] = stack[stack.length - 1]; break;
          case 'global.get': stack.push(globals[ins.idx].value); break;
          case 'global.set': {
            const v = stack.pop();
            globals[ins.idx].value = v;
            if (suppressedLoopDepth === 0) emit(`glob $g${ins.idx} = ${formatWasmVal(v)}`);
            break;
          }

          case 'block': {
            const arity = ins.blockType.results.length;
            activeLabelArities.push(arity);
            try { execBlock(ins.body, arity, false); } finally { activeLabelArities.pop(); }
            break;
          }
          case 'loop': {
            const arity = ins.blockType.params.length;
            activeLabelArities.push(arity);
            try { execBlock(ins.body, arity, true); } finally { activeLabelArities.pop(); }
            break;
          }
          case 'if': {
            const cond = stack.pop() | 0;
            const arity = ins.blockType.results.length;
            if (suppressedLoopDepth === 0) emit(`if -> ${cond !== 0 ? 'then' : (ins.elseBody.length ? 'else' : 'skip')}`);
            activeLabelArities.push(arity);
            try {
              execBlock(cond !== 0 ? ins.thenBody : ins.elseBody, arity, false);
            } finally { activeLabelArities.pop(); }
            break;
          }
          case 'br': {
            const arity = activeLabelArities[activeLabelArities.length - 1 - ins.depth] ?? 0;
            const vals = arity ? stack.splice(stack.length - arity, arity) : [];
            throw new BranchSignal(ins.depth, vals);
          }
          case 'br_if': {
            const cond = stack.pop() | 0;
            if (cond !== 0) {
              if (suppressedLoopDepth === 0) emit(`br_if @${ins.depth} taken`);
              const arity = activeLabelArities[activeLabelArities.length - 1 - ins.depth] ?? 0;
              const vals = arity ? stack.splice(stack.length - arity, arity) : [];
              throw new BranchSignal(ins.depth, vals);
            }
            break;
          }
          case 'br_table': {
            const idx = stack.pop() >>> 0;
            const depth = idx < ins.targets.length ? ins.targets[idx] : ins.defaultTarget;
            if (suppressedLoopDepth === 0) emit(`br_table idx=${idx} -> @${depth}`);
            const arity = activeLabelArities[activeLabelArities.length - 1 - depth] ?? 0;
            const vals = arity ? stack.splice(stack.length - arity, arity) : [];
            throw new BranchSignal(depth, vals);
          }
          case 'return': {
            const arity = fn.results.length;
            const vals = arity ? stack.splice(stack.length - arity, arity) : [];
            throw new ReturnSignal(vals);
          }
          case 'call': {
            const callee = mod.functions[ins.funcIdx];
            const cArgs = callee.params.length ? stack.splice(stack.length - callee.params.length, callee.params.length) : [];
            const res = invokeFunc(ins.funcIdx, cArgs);
            for (const v of res) stack.push(v);
            break;
          }
          case 'call_indirect': {
            const tblIdx = stack.pop() >>> 0;
            const expectedSig = mod.types[ins.typeIdx];
            const cArgs = expectedSig.params.length ? stack.splice(stack.length - expectedSig.params.length, expectedSig.params.length) : [];
            const tbl = tables[ins.tableIdx];
            if (!tbl || tblIdx >= tbl.length) throw new WasmTrapError('undefined element');
            const targetFnIdx = tbl[tblIdx];
            if (targetFnIdx === null || targetFnIdx === undefined) throw new WasmTrapError('indirect call type mismatch');
            const callee = mod.functions[targetFnIdx];
            if (!isDeepStrictEqual(callee.params, expectedSig.params) || !isDeepStrictEqual(callee.results, expectedSig.results)) {
              throw new WasmTrapError('indirect call type mismatch');
            }
            if (suppressedLoopDepth === 0) emit(`call_ind[${tblIdx}] -> $${callee.name}`);
            const res = invokeFunc(targetFnIdx, cArgs);
            for (const v of res) stack.push(v);
            break;
          }

          // Memory operations
          case 'memory.size': stack.push(memory ? (memory.length / PAGE_SIZE) | 0 : 0); break;
          case 'memory.grow': {
            const delta = stack.pop() >>> 0;
            if (!memory) { stack.push(-1); break; }
            const oldPages = memory.length / PAGE_SIZE;
            const maxPages = mod.memories[0]?.limits?.max ?? 65536;
            if (oldPages + delta > maxPages || oldPages + delta > 256) { stack.push(-1); break; }
            const nextBuf = new Uint8Array((oldPages + delta) * PAGE_SIZE);
            nextBuf.set(memory);
            setMemory(nextBuf);
            stack.push(oldPages | 0);
            break;
          }
          case 'memory.copy': {
            const len = stack.pop() >>> 0, src = stack.pop() >>> 0, dst = stack.pop() >>> 0;
            if (!memory || src + len > memory.length || dst + len > memory.length) throw new WasmTrapError('out of bounds memory access');
            memory.copyWithin(dst, src, src + len);
            break;
          }
          case 'memory.fill': {
            const len = stack.pop() >>> 0, val = stack.pop() & 0xff, dst = stack.pop() >>> 0;
            if (!memory || dst + len > memory.length) throw new WasmTrapError('out of bounds memory access');
            memory.fill(val, dst, dst + len);
            break;
          }
          case 'i32.load': { const a = checkAddr(stack.pop(), ins.offset, 4); stack.push(memView.getInt32(a, true)); break; }
          case 'i64.load': { const a = checkAddr(stack.pop(), ins.offset, 8); stack.push(memView.getBigInt64(a, true)); break; }
          case 'f32.load': { const a = checkAddr(stack.pop(), ins.offset, 4); stack.push(memView.getFloat32(a, true)); break; }
          case 'f64.load': { const a = checkAddr(stack.pop(), ins.offset, 8); stack.push(memView.getFloat64(a, true)); break; }
          case 'i32.load8_s': { const a = checkAddr(stack.pop(), ins.offset, 1); stack.push(memView.getInt8(a)); break; }
          case 'i32.load8_u': { const a = checkAddr(stack.pop(), ins.offset, 1); stack.push(memView.getUint8(a)); break; }
          case 'i32.load16_s': { const a = checkAddr(stack.pop(), ins.offset, 2); stack.push(memView.getInt16(a, true)); break; }
          case 'i32.load16_u': { const a = checkAddr(stack.pop(), ins.offset, 2); stack.push(memView.getUint16(a, true)); break; }
          case 'i64.load8_s': { const a = checkAddr(stack.pop(), ins.offset, 1); stack.push(BigInt(memView.getInt8(a))); break; }
          case 'i64.load8_u': { const a = checkAddr(stack.pop(), ins.offset, 1); stack.push(BigInt(memView.getUint8(a))); break; }
          case 'i64.load16_s': { const a = checkAddr(stack.pop(), ins.offset, 2); stack.push(BigInt(memView.getInt16(a, true))); break; }
          case 'i64.load16_u': { const a = checkAddr(stack.pop(), ins.offset, 2); stack.push(BigInt(memView.getUint16(a, true))); break; }
          case 'i64.load32_s': { const a = checkAddr(stack.pop(), ins.offset, 4); stack.push(BigInt(memView.getInt32(a, true))); break; }
          case 'i64.load32_u': { const a = checkAddr(stack.pop(), ins.offset, 4); stack.push(BigInt(memView.getUint32(a, true))); break; }
          case 'i32.store': { const v = stack.pop() | 0, a = checkAddr(stack.pop(), ins.offset, 4); memView.setInt32(a, v, true); break; }
          case 'i64.store': { const v = stack.pop(), a = checkAddr(stack.pop(), ins.offset, 8); memView.setBigInt64(a, BigInt.asIntN(64, v), true); break; }
          case 'f32.store': { const v = stack.pop(), a = checkAddr(stack.pop(), ins.offset, 4); memView.setFloat32(a, v, true); break; }
          case 'f64.store': { const v = stack.pop(), a = checkAddr(stack.pop(), ins.offset, 8); memView.setFloat64(a, v, true); break; }
          case 'i32.store8': { const v = stack.pop() & 0xff, a = checkAddr(stack.pop(), ins.offset, 1); memView.setUint8(a, v); break; }
          case 'i32.store16': { const v = stack.pop() & 0xffff, a = checkAddr(stack.pop(), ins.offset, 2); memView.setUint16(a, v, true); break; }
          case 'i64.store8': { const v = Number(BigInt.asUintN(8, stack.pop())), a = checkAddr(stack.pop(), ins.offset, 1); memView.setUint8(a, v); break; }
          case 'i64.store16': { const v = Number(BigInt.asUintN(16, stack.pop())), a = checkAddr(stack.pop(), ins.offset, 2); memView.setUint16(a, v, true); break; }
          case 'i64.store32': { const v = Number(BigInt.asUintN(32, stack.pop())), a = checkAddr(stack.pop(), ins.offset, 4); memView.setUint32(a, v, true); break; }

          // i32 ops
          case 'i32.eqz': stack.push((stack.pop() | 0) === 0 ? 1 : 0); break;
          case 'i32.eq': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a === b ? 1 : 0); break; }
          case 'i32.ne': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a !== b ? 1 : 0); break; }
          case 'i32.lt_s': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a < b ? 1 : 0); break; }
          case 'i32.lt_u': { const b = stack.pop() >>> 0, a = stack.pop() >>> 0; stack.push(a < b ? 1 : 0); break; }
          case 'i32.gt_s': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a > b ? 1 : 0); break; }
          case 'i32.gt_u': { const b = stack.pop() >>> 0, a = stack.pop() >>> 0; stack.push(a > b ? 1 : 0); break; }
          case 'i32.le_s': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a <= b ? 1 : 0); break; }
          case 'i32.le_u': { const b = stack.pop() >>> 0, a = stack.pop() >>> 0; stack.push(a <= b ? 1 : 0); break; }
          case 'i32.ge_s': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a >= b ? 1 : 0); break; }
          case 'i32.ge_u': { const b = stack.pop() >>> 0, a = stack.pop() >>> 0; stack.push(a >= b ? 1 : 0); break; }
          case 'i32.clz': stack.push(i32Clz(stack.pop())); break;
          case 'i32.ctz': stack.push(i32Ctz(stack.pop())); break;
          case 'i32.popcnt': stack.push(i32Popcnt(stack.pop())); break;
          case 'i32.add': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push((a + b) | 0); break; }
          case 'i32.sub': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push((a - b) | 0); break; }
          case 'i32.mul': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(Math.imul(a, b)); break; }
          case 'i32.div_s': {
            const b = stack.pop() | 0, a = stack.pop() | 0;
            if (b === 0) throw new WasmTrapError('integer divide by zero');
            if (a === -2147483648 && b === -1) throw new WasmTrapError('integer overflow');
            stack.push(Math.trunc(a / b) | 0);
            break;
          }
          case 'i32.div_u': {
            const b = stack.pop() >>> 0, a = stack.pop() >>> 0;
            if (b === 0) throw new WasmTrapError('integer divide by zero');
            stack.push(Math.trunc(a / b) | 0);
            break;
          }
          case 'i32.rem_s': {
            const b = stack.pop() | 0, a = stack.pop() | 0;
            if (b === 0) throw new WasmTrapError('integer divide by zero');
            stack.push(a === -2147483648 && b === -1 ? 0 : (a % b) | 0);
            break;
          }
          case 'i32.rem_u': {
            const b = stack.pop() >>> 0, a = stack.pop() >>> 0;
            if (b === 0) throw new WasmTrapError('integer divide by zero');
            stack.push((a % b) | 0);
            break;
          }
          case 'i32.and': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a & b); break; }
          case 'i32.or': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a | b); break; }
          case 'i32.xor': { const b = stack.pop() | 0, a = stack.pop() | 0; stack.push(a ^ b); break; }
          case 'i32.shl': { const b = stack.pop() & 31, a = stack.pop() | 0; stack.push(a << b); break; }
          case 'i32.shr_s': { const b = stack.pop() & 31, a = stack.pop() | 0; stack.push(a >> b); break; }
          case 'i32.shr_u': { const b = stack.pop() & 31, a = stack.pop() >>> 0; stack.push((a >>> b) | 0); break; }
          case 'i32.rotl': { const b = stack.pop(), a = stack.pop(); stack.push(i32Rotl(a, b)); break; }
          case 'i32.rotr': { const b = stack.pop(), a = stack.pop(); stack.push(i32Rotr(a, b)); break; }
          case 'i32.extend8_s': stack.push((stack.pop() << 24) >> 24); break;
          case 'i32.extend16_s': stack.push((stack.pop() << 16) >> 16); break;

          // i64 ops
          case 'i64.eqz': stack.push(stack.pop() === 0n ? 1 : 0); break;
          case 'i64.eq': { const b = stack.pop(), a = stack.pop(); stack.push(a === b ? 1 : 0); break; }
          case 'i64.ne': { const b = stack.pop(), a = stack.pop(); stack.push(a !== b ? 1 : 0); break; }
          case 'i64.lt_s': { const b = stack.pop(), a = stack.pop(); stack.push(a < b ? 1 : 0); break; }
          case 'i64.lt_u': { const b = BigInt.asUintN(64, stack.pop()), a = BigInt.asUintN(64, stack.pop()); stack.push(a < b ? 1 : 0); break; }
          case 'i64.gt_s': { const b = stack.pop(), a = stack.pop(); stack.push(a > b ? 1 : 0); break; }
          case 'i64.gt_u': { const b = BigInt.asUintN(64, stack.pop()), a = BigInt.asUintN(64, stack.pop()); stack.push(a > b ? 1 : 0); break; }
          case 'i64.le_s': { const b = stack.pop(), a = stack.pop(); stack.push(a <= b ? 1 : 0); break; }
          case 'i64.le_u': { const b = BigInt.asUintN(64, stack.pop()), a = BigInt.asUintN(64, stack.pop()); stack.push(a <= b ? 1 : 0); break; }
          case 'i64.ge_s': { const b = stack.pop(), a = stack.pop(); stack.push(a >= b ? 1 : 0); break; }
          case 'i64.ge_u': { const b = BigInt.asUintN(64, stack.pop()), a = BigInt.asUintN(64, stack.pop()); stack.push(a >= b ? 1 : 0); break; }
          case 'i64.clz': stack.push(i64Clz(stack.pop())); break;
          case 'i64.ctz': stack.push(i64Ctz(stack.pop())); break;
          case 'i64.popcnt': stack.push(i64Popcnt(stack.pop())); break;
          case 'i64.add': { const b = stack.pop(), a = stack.pop(); stack.push(BigInt.asIntN(64, a + b)); break; }
          case 'i64.sub': { const b = stack.pop(), a = stack.pop(); stack.push(BigInt.asIntN(64, a - b)); break; }
          case 'i64.mul': { const b = stack.pop(), a = stack.pop(); stack.push(BigInt.asIntN(64, a * b)); break; }
          case 'i64.div_s': {
            const b = stack.pop(), a = stack.pop();
            if (b === 0n) throw new WasmTrapError('integer divide by zero');
            if (a === MIN_I64 && b === -1n) throw new WasmTrapError('integer overflow');
            stack.push(BigInt.asIntN(64, a / b));
            break;
          }
          case 'i64.div_u': {
            const b = BigInt.asUintN(64, stack.pop()), a = BigInt.asUintN(64, stack.pop());
            if (b === 0n) throw new WasmTrapError('integer divide by zero');
            stack.push(BigInt.asIntN(64, a / b));
            break;
          }
          case 'i64.rem_s': {
            const b = stack.pop(), a = stack.pop();
            if (b === 0n) throw new WasmTrapError('integer divide by zero');
            stack.push(a === MIN_I64 && b === -1n ? 0n : BigInt.asIntN(64, a % b));
            break;
          }
          case 'i64.rem_u': {
            const b = BigInt.asUintN(64, stack.pop()), a = BigInt.asUintN(64, stack.pop());
            if (b === 0n) throw new WasmTrapError('integer divide by zero');
            stack.push(BigInt.asIntN(64, a % b));
            break;
          }
          case 'i64.and': { const b = stack.pop(), a = stack.pop(); stack.push(BigInt.asIntN(64, a & b)); break; }
          case 'i64.or': { const b = stack.pop(), a = stack.pop(); stack.push(BigInt.asIntN(64, a | b)); break; }
          case 'i64.xor': { const b = stack.pop(), a = stack.pop(); stack.push(BigInt.asIntN(64, a ^ b)); break; }
          case 'i64.shl': { const b = BigInt.asUintN(64, stack.pop()) & 63n, a = stack.pop(); stack.push(BigInt.asIntN(64, a << b)); break; }
          case 'i64.shr_s': { const b = BigInt.asUintN(64, stack.pop()) & 63n, a = stack.pop(); stack.push(BigInt.asIntN(64, a >> b)); break; }
          case 'i64.shr_u': { const b = BigInt.asUintN(64, stack.pop()) & 63n, a = BigInt.asUintN(64, stack.pop()); stack.push(BigInt.asIntN(64, a >> b)); break; }
          case 'i64.rotl': { const b = stack.pop(), a = stack.pop(); stack.push(i64Rotl(a, b)); break; }
          case 'i64.rotr': { const b = stack.pop(), a = stack.pop(); stack.push(i64Rotr(a, b)); break; }
          case 'i64.extend8_s': stack.push(BigInt.asIntN(8, stack.pop())); break;
          case 'i64.extend16_s': stack.push(BigInt.asIntN(16, stack.pop())); break;
          case 'i64.extend32_s': stack.push(BigInt.asIntN(32, stack.pop())); break;

          // f32 ops
          case 'f32.eq': { const b = stack.pop(), a = stack.pop(); stack.push(a === b ? 1 : 0); break; }
          case 'f32.ne': { const b = stack.pop(), a = stack.pop(); stack.push(a !== b ? 1 : 0); break; }
          case 'f32.lt': { const b = stack.pop(), a = stack.pop(); stack.push(a < b ? 1 : 0); break; }
          case 'f32.gt': { const b = stack.pop(), a = stack.pop(); stack.push(a > b ? 1 : 0); break; }
          case 'f32.le': { const b = stack.pop(), a = stack.pop(); stack.push(a <= b ? 1 : 0); break; }
          case 'f32.ge': { const b = stack.pop(), a = stack.pop(); stack.push(a >= b ? 1 : 0); break; }
          case 'f32.abs': stack.push(Math.fround(Math.abs(stack.pop()))); break;
          case 'f32.neg': stack.push(Math.fround(-stack.pop())); break;
          case 'f32.ceil': stack.push(Math.fround(Math.ceil(stack.pop()))); break;
          case 'f32.floor': stack.push(Math.fround(Math.floor(stack.pop()))); break;
          case 'f32.trunc': stack.push(Math.fround(Math.trunc(stack.pop()))); break;
          case 'f32.nearest': stack.push(Math.fround(wasmNearest(stack.pop()))); break;
          case 'f32.sqrt': stack.push(Math.fround(Math.sqrt(stack.pop()))); break;
          case 'f32.add': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(a + b)); break; }
          case 'f32.sub': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(a - b)); break; }
          case 'f32.mul': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(a * b)); break; }
          case 'f32.div': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(a / b)); break; }
          case 'f32.min': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(wasmMin(a, b))); break; }
          case 'f32.max': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(wasmMax(a, b))); break; }
          case 'f32.copysign': { const b = stack.pop(), a = stack.pop(); stack.push(Math.fround(wasmCopysign(a, b))); break; }

          // f64 ops
          case 'f64.eq': { const b = stack.pop(), a = stack.pop(); stack.push(a === b ? 1 : 0); break; }
          case 'f64.ne': { const b = stack.pop(), a = stack.pop(); stack.push(a !== b ? 1 : 0); break; }
          case 'f64.lt': { const b = stack.pop(), a = stack.pop(); stack.push(a < b ? 1 : 0); break; }
          case 'f64.gt': { const b = stack.pop(), a = stack.pop(); stack.push(a > b ? 1 : 0); break; }
          case 'f64.le': { const b = stack.pop(), a = stack.pop(); stack.push(a <= b ? 1 : 0); break; }
          case 'f64.ge': { const b = stack.pop(), a = stack.pop(); stack.push(a >= b ? 1 : 0); break; }
          case 'f64.abs': stack.push(Math.abs(stack.pop())); break;
          case 'f64.neg': stack.push(-stack.pop()); break;
          case 'f64.ceil': stack.push(Math.ceil(stack.pop())); break;
          case 'f64.floor': stack.push(Math.floor(stack.pop())); break;
          case 'f64.trunc': stack.push(Math.trunc(stack.pop())); break;
          case 'f64.nearest': stack.push(wasmNearest(stack.pop())); break;
          case 'f64.sqrt': stack.push(Math.sqrt(stack.pop())); break;
          case 'f64.add': { const b = stack.pop(), a = stack.pop(); stack.push(a + b); break; }
          case 'f64.sub': { const b = stack.pop(), a = stack.pop(); stack.push(a - b); break; }
          case 'f64.mul': { const b = stack.pop(), a = stack.pop(); stack.push(a * b); break; }
          case 'f64.div': { const b = stack.pop(), a = stack.pop(); stack.push(a / b); break; }
          case 'f64.min': { const b = stack.pop(), a = stack.pop(); stack.push(wasmMin(a, b)); break; }
          case 'f64.max': { const b = stack.pop(), a = stack.pop(); stack.push(wasmMax(a, b)); break; }
          case 'f64.copysign': { const b = stack.pop(), a = stack.pop(); stack.push(wasmCopysign(a, b)); break; }

          // Conversions & reinterpretations
          case 'i32.wrap_i64': stack.push(Number(BigInt.asIntN(32, stack.pop())) | 0); break;
          case 'i32.trunc_f32_s':
          case 'i32.trunc_f64_s': stack.push(wasmTruncI32S(stack.pop())); break;
          case 'i32.trunc_f32_u':
          case 'i32.trunc_f64_u': stack.push(wasmTruncI32U(stack.pop())); break;
          case 'i32.trunc_sat_f32_s':
          case 'i32.trunc_sat_f64_s': stack.push(wasmTruncSatI32S(stack.pop())); break;
          case 'i32.trunc_sat_f32_u':
          case 'i32.trunc_sat_f64_u': stack.push(wasmTruncSatI32U(stack.pop())); break;
          case 'i64.extend_i32_s': stack.push(BigInt(stack.pop() | 0)); break;
          case 'i64.extend_i32_u': stack.push(BigInt(stack.pop() >>> 0)); break;
          case 'i64.trunc_f32_s':
          case 'i64.trunc_f64_s': stack.push(wasmTruncI64S(stack.pop())); break;
          case 'i64.trunc_f32_u':
          case 'i64.trunc_f64_u': stack.push(wasmTruncI64U(stack.pop())); break;
          case 'i64.trunc_sat_f32_s':
          case 'i64.trunc_sat_f64_s': stack.push(wasmTruncSatI64S(stack.pop())); break;
          case 'i64.trunc_sat_f32_u':
          case 'i64.trunc_sat_f64_u': stack.push(wasmTruncSatI64U(stack.pop())); break;
          case 'f32.convert_i32_s': stack.push(Math.fround(stack.pop() | 0)); break;
          case 'f32.convert_i32_u': stack.push(Math.fround(stack.pop() >>> 0)); break;
          case 'f32.convert_i64_s': stack.push(Math.fround(Number(stack.pop()))); break;
          case 'f32.convert_i64_u': stack.push(Math.fround(Number(BigInt.asUintN(64, stack.pop())))); break;
          case 'f32.demote_f64': stack.push(Math.fround(stack.pop())); break;
          case 'f64.convert_i32_s': stack.push(Number(stack.pop() | 0)); break;
          case 'f64.convert_i32_u': stack.push(Number(stack.pop() >>> 0)); break;
          case 'f64.convert_i64_s': stack.push(Number(stack.pop())); break;
          case 'f64.convert_i64_u': stack.push(Number(BigInt.asUintN(64, stack.pop()))); break;
          case 'f64.promote_f32': stack.push(Number(stack.pop())); break;
          case 'i32.reinterpret_f32': { f32View.setFloat32(0, stack.pop(), true); stack.push(f32View.getInt32(0, true)); break; }
          case 'i64.reinterpret_f64': { f32View.setFloat64(0, stack.pop(), true); stack.push(f32View.getBigInt64(0, true)); break; }
          case 'f32.reinterpret_i32': { f32View.setInt32(0, stack.pop() | 0, true); stack.push(f32View.getFloat32(0, true)); break; }
          case 'f64.reinterpret_i64': { f32View.setBigInt64(0, stack.pop(), true); stack.push(f32View.getFloat64(0, true)); break; }
          default:
            throw new TypeError(`Unimplemented WASM opcode in semantic tracer: ${op}`);
        }
      }
    }

    let resultVals;
    try {
      execBlock(fn.body, fn.results.length, false);
      resultVals = fn.results.length ? stack.splice(stack.length - fn.results.length, fn.results.length) : [];
    } catch (sig) {
      if (sig instanceof ReturnSignal) {
        resultVals = sig.values;
      } else {
        callDepth--;
        throw sig;
      }
    }
    callDepth--;
    if (suppressedLoopDepth === 0) {
      const retStr = resultVals.length === 0 ? '()' : resultVals.length === 1 ? formatWasmVal(resultVals[0]) : formatWasmVal(resultVals);
      emit(`ret $${fn.name} -> ${retStr}`);
    }
    return resultVals;
  }

  // Run start function if present
  if (mod.start !== null) invokeFunc(mod.start, []);

  const exp = mod.exports.find(e => e.kind === 'func' && e.name === entry);
  demand(exp, `Exported WASM function "${entry}" not found`);

  let outcome;
  try {
    const vals = invokeFunc(exp.idx, args);
    emitMemoryDiffCheckpoint();
    const val = vals.length === 0 ? null : vals.length === 1 ? vals[0] : vals;
    outcome = {kind: 'return', value: val};
  } catch (err) {
    emitMemoryDiffCheckpoint();
    const trap = normalizeV8Trap(err);
    emit(`trap: ${trap}`);
    outcome = {kind: 'trap', trap};
  }

  const memoryDiffs = computeMemoryDiffs(initialMemorySnapshot, memory);
  return {
    outcome,
    memoryDiffs,
    calls: hostBridge.recordedCalls,
    turnTraces,
    worldSnapshot: hostBridge.world ? hostBridge.world.snapshot() : null,
    steps,
  };
}

// ==================== Native V8 WebAssembly.Instance Ground-Truth Verifier ====================

export function executeWasmNativeV8(wasmBytes, {
  entry,
  args = [],
  initialMemory = [],
  worldSpec = null,
  fixtureCalls = null,
} = {}) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  const mod = parseWasmBinary(bytes);
  const normPatches = normalizeInitialMemory(initialMemory);
  let instanceRef = null;

  const hostBridge = createWasmHostBridge(mod, {
    getMemoryBytes: () => {
      const mem = instanceRef?.exports?.memory;
      if (!mem) throw new WasmTrapError('out of bounds memory access');
      return new Uint8Array(mem.buffer);
    },
    worldSpec,
    fixtureCalls,
  });

  const compiled = new WebAssembly.Module(bytes);
  const instance = new WebAssembly.Instance(compiled, hostBridge.importObject);
  instanceRef = instance;

  const memExport = instance.exports.memory;
  let initialMemorySnapshot = null;
  if (memExport) {
    const memU8 = new Uint8Array(memExport.buffer);
    for (const p of normPatches) {
      demand(p.offset + p.bytes.length <= memU8.length, 'initialMemory patch out of bounds in V8');
      memU8.set(p.bytes, p.offset);
    }
    initialMemorySnapshot = new Uint8Array(memU8);
  }

  const fnExport = instance.exports[entry];
  demand(typeof fnExport === 'function', `V8 export "${entry}" is not a function`);
  const expMeta = mod.exports.find(e => e.kind === 'func' && e.name === entry);
  const fnMeta = mod.functions[expMeta.idx];
  const coercedArgs = fnMeta.params.map((t, i) => {
    const v = args[i];
    if (t === 'i32') return Number(v) | 0;
    if (t === 'i64') return BigInt.asIntN(64, typeof v === 'bigint' ? v : BigInt(v));
    if (t === 'f32') return Math.fround(Number(v));
    if (t === 'f64') return Number(v);
    return v;
  });

  let outcome;
  try {
    const raw = fnExport(...coercedArgs);
    const value = fnMeta.results.length === 0 ? null : raw;
    outcome = {kind: 'return', value};
  } catch (err) {
    outcome = {kind: 'trap', trap: normalizeV8Trap(err)};
  }

  const finalMem = memExport ? new Uint8Array(memExport.buffer) : null;
  const memoryDiffs = computeMemoryDiffs(initialMemorySnapshot, finalMem);
  return {
    outcome,
    memoryDiffs,
    calls: hostBridge.recordedCalls,
    worldSnapshot: hostBridge.world ? hostBridge.world.snapshot() : null,
  };
}

/** Verify 100% parity between 2 independent native V8 WebAssembly.Instance runs
 * AND our semantic checkpoint tracer (return/trap, memoryDiffs, and host calls). */
export function verifyWasmExecution2x(wasmBytes, spec) {
  const v8Run1 = executeWasmNativeV8(wasmBytes, spec);
  const v8Run2 = executeWasmNativeV8(wasmBytes, spec);

  const sameOutcome = (a, b) => {
    if (a.kind !== b.kind) return false;
    if (a.kind === 'trap') return a.trap === b.trap;
    return wasmValuesEqual(a.value, b.value);
  };
  const cleanCalls = cs => cs.map(c => ({operation: c.operation, arguments: c.arguments, result: c.result}));

  demand(sameOutcome(v8Run1.outcome, v8Run2.outcome), 'V8 2x outcome nondeterminism');
  demand(isDeepStrictEqual(v8Run1.memoryDiffs, v8Run2.memoryDiffs), 'V8 2x memoryDiffs nondeterminism');
  demand(isDeepStrictEqual(cleanCalls(v8Run1.calls), cleanCalls(v8Run2.calls)), 'V8 2x host calls nondeterminism');

  const traced = executeWasmTraced(wasmBytes, spec);
  if (!sameOutcome(traced.outcome, v8Run1.outcome)) {
    throw new Error(`Tracer vs V8 outcome mismatch: tracer=${JSON.stringify(encodeWasmScalar(traced.outcome))} vs v8=${JSON.stringify(encodeWasmScalar(v8Run1.outcome))}`);
  }
  if (!isDeepStrictEqual(traced.memoryDiffs, v8Run1.memoryDiffs)) {
    throw new Error(`Tracer vs V8 memoryDiffs mismatch: tracer=${JSON.stringify(traced.memoryDiffs)} vs v8=${JSON.stringify(v8Run1.memoryDiffs)}`);
  }
  if (!isDeepStrictEqual(cleanCalls(traced.calls), cleanCalls(v8Run1.calls))) {
    throw new Error(`Tracer vs V8 host calls mismatch: tracer=${JSON.stringify(cleanCalls(traced.calls))} vs v8=${JSON.stringify(cleanCalls(v8Run1.calls))}`);
  }

  return {v8Run1, v8Run2, traced};
}

// ==================== Bijective Format Verification & Token Stats ====================

export function approxTokens(text, charsPerToken = 3.5) {
  return Math.ceil(Buffer.byteLength(String(text ?? ''), 'utf8') / charsPerToken);
}

/** Compile WAT -> .wasm, render folded-WAT, flat-WAT, and compact-IR, and verify
 * bijective round-trip compilation + V8 equivalence for BOTH flat-wat and compact-ir. */
export function compileAndVerifyWasmFormats(watOrWasm, probeSpec = null) {
  const wasmBytes = typeof watOrWasm === 'string' ? watToWasm(watOrWasm, {debugNames: true}) : new Uint8Array(watOrWasm);
  const flatWat = wasmToFlatWat(wasmBytes);
  const foldedWat = wasmToFoldedWat(wasmBytes);
  const compactIr = wasmToCompactIr(wasmBytes);

  // Bijective round-trip check 1: flat-wat -> wat2wasm -> wasm2wat
  const flatRoundtripWasm = watToWasm(flatWat, {debugNames: true});
  const flatRoundtripWat = wasmToFlatWat(flatRoundtripWasm);
  demand(flatRoundtripWat === flatWat, 'flat-wat round-trip failed canonical invariance');

  // Bijective round-trip check 2: compact-ir -> WAT -> wat2wasm -> valid WebAssembly.Module
  const irRoundtripWat = compactIrToWat(compactIr);
  const irRoundtripWasm = watToWasm(irRoundtripWat, {debugNames: true});
  new WebAssembly.Module(irRoundtripWasm);

  // If probeSpec provided, assert V8 execution of irRoundtripWasm matches original wasmBytes 100%!
  if (probeSpec) {
    const orig = executeWasmNativeV8(wasmBytes, probeSpec);
    const rt = executeWasmNativeV8(irRoundtripWasm, probeSpec);
    const same = orig.outcome.kind === rt.outcome.kind &&
      (orig.outcome.kind === 'trap' ? orig.outcome.trap === rt.outcome.trap : wasmValuesEqual(orig.outcome.value, rt.outcome.value)) &&
      isDeepStrictEqual(orig.memoryDiffs, rt.memoryDiffs) &&
      isDeepStrictEqual(orig.calls.map(c => [c.operation, c.arguments, c.result]), rt.calls.map(c => [c.operation, c.arguments, c.result]));
    demand(same, `compact-ir bijective V8 execution mismatch on ${probeSpec.entry}`);
  }

  const foldedTokens = approxTokens(foldedWat);
  const flatTokens = approxTokens(flatWat);
  const compactIrTokens = approxTokens(compactIr);

  return {
    wasmBytes,
    wasmBase64: Buffer.from(wasmBytes).toString('base64'),
    foldedWat,
    flatWat,
    compactIr,
    irRoundtripWat,
    tokenStats: {
      foldedChars: foldedWat.length,
      flatChars: flatWat.length,
      compactIrChars: compactIr.length,
      foldedTokens,
      flatTokens,
      compactIrTokens,
      flatSavingsVsFolded: foldedTokens > 0 ? Math.round((1 - flatTokens / foldedTokens) * 1000) / 1000 : 0,
      compactIrSavingsVsFolded: foldedTokens > 0 ? Math.round((1 - compactIrTokens / foldedTokens) * 1000) / 1000 : 0,
      compactIrSavingsVsFlat: flatTokens > 0 ? Math.round((1 - compactIrTokens / flatTokens) * 1000) / 1000 : 0,
    },
  };
}

// ==================== Prompt, Teacher Conversation & Live Session ====================

function buildWasmSystemPrompt(format, operations, hasMemory) {
  const lines = [
    `Execute the supplied WebAssembly (${format === 'compact-ir' ? 'Compact WASM-IR' : 'Flat WAT'}) module directly and accurately.`,
    '- Never invoke undeclared tools or attempt to run the module via an external runtime.',
    '- Follow exact WebAssembly semantics: 32-bit/64-bit two\'s-complement wrapping arithmetic, signed (_s/s) vs unsigned (_u/u) comparisons/shifts/divisions, IEEE-754 f32/f64 rounding, little-endian linear memory, and exact traps.',
  ];
  if (format === 'compact-ir') {
    lines.push('- Compact WASM-IR notation: p0..pN are params, L0..LN are locals, $g0.. are globals, m.i32/m.u8/m.s8/m.u16/m.s16/m.i64/m.f64[addr+off] access little-endian linear memory, + - * /s /u %s %u << >>s >>u are i32 ops (64/f32/f64 suffixes for i64/f32/f64).');
  }
  lines.push('- Reasoning strategy: first lift the relevant WASM functions and data segments into a compact high-level C/pseudocode summary (recognizing string, buffer, parsing, or arithmetic helpers), then execute that lifted logic directly. Do NOT trace loops or string operations one instruction/register at a time.');
  if (operations.length) {
    lines.push('- Invoke declared host/WASI tools with {"arguments":[...]} for every host import call executed by the module. Independent consecutive read-only host calls (kv.get, env.get, http.get, host.read) may be batched in one turn or issued in any order within their read epoch; mutating calls (kv.set, kv.delete, host.write, wasi.fd_write, wasi.clock_time_get) are strict ordering barriers.');
  }
  lines.push('- When execution finishes, end with one JSON completion in a ```json code fence (or bare JSON):');
  if (hasMemory) {
    lines.push('  Normal return: {"type":"complete","kind":"return","value":resultOrNull,"memoryDiffs":[{"offset":256,"hex":"..."}]} (omit "memoryDiffs" or use [] if no linear memory bytes changed).');
    lines.push('  Trap: {"type":"complete","kind":"trap","trap":"unreachable"|"integer divide by zero"|"integer overflow"|"invalid conversion to integer"|"out of bounds memory access"|"indirect call type mismatch"|"undefined element"|"call stack exhausted","memoryDiffs":[...]}.');
  } else {
    lines.push('  Normal return: {"type":"complete","kind":"return","value":resultOrNull}');
    lines.push('  Trap: {"type":"complete","kind":"trap","trap":"unreachable"|"integer divide by zero"|"integer overflow"|"invalid conversion to integer"|"out of bounds memory access"|"indirect call type mismatch"|"undefined element"|"call stack exhausted"}');
  }
  lines.push('- Special values: i64 uses {"$js":"bigint","value":"123"}; special floats use {"$js":"NaN"|"-0"|"Infinity"|"-Infinity"}; void return uses null; multi-value return uses [v0,v1].');
  return lines.join('\n');
}

function wasmToolDeclaration(op) {
  const spec = WASM_HOST_TOOLS[op];
  if (op === WASM_CONTEXT_HANDOVER_OPERATION) return WASM_CONTEXT_HANDOVER_TOOL_SPEC;
  return {
    type: 'function',
    function: {
      name: op,
      description: spec?.description ?? `Invoke WASM host import tool ${op}.`,
      parameters: {
        type: 'object',
        properties: {
          arguments: {
            type: 'array',
            description: `Ordered arguments for ${op}.`,
          },
        },
        required: ['arguments'],
      },
    },
  };
}

export function wasmInitialMessages(prepared) {
  const parsed = prepared.parsedMod;
  const opSet = new Set();
  for (const im of parsed.imports) {
    if (im.kind === 'func') opSet.add(wasmImportToToolName(im.module, im.name));
  }
  if (Array.isArray(prepared.declaredTools)) {
    for (const op of prepared.declaredTools) opSet.add(op);
  }
  if (isWasmHandoverEnabled(prepared)) {
    opSet.add(WASM_CONTEXT_HANDOVER_OPERATION);
  }
  const operations = [...opSet].sort();
  const hasMemory = parsed.memories.length > 0 || parsed.imports.some(im => im.kind === 'memory');
  const system = buildWasmSystemPrompt(prepared.format, operations, hasMemory);

  const fenceLang = prepared.format === 'compact-ir' ? 'wasm-ir' : 'wat';
  const parts = [
    `Execute this WebAssembly module (${prepared.format}):`,
    '```' + fenceLang + '\n' + prepared.source + '\n```',
    `Entry: ${prepared.entry} with arguments ${JSON.stringify(encodeWasmScalar(prepared.args))}`,
  ];
  if (prepared.initialMemory.length) {
    const patchLines = prepared.initialMemory.map(p =>
      p.utf8 !== undefined
        ? `  - offset 0x${p.offset.toString(16)} (${p.offset}): utf8=${JSON.stringify(p.utf8)} (${p.bytes.length} bytes, hex=${p.hex})`
        : `  - offset 0x${p.offset.toString(16)} (${p.offset}): hex=${p.hex} (${p.bytes.length} bytes)`,
    );
    parts.push('Initial linear memory patches:\n' + patchLines.join('\n'));
  }

  const messages = [{role: 'system', content: system}];
  if (operations.length) {
    messages.push({role: 'tool_declare', content: JSON.stringify(operations.map(wasmToolDeclaration))});
  }
  messages.push({role: 'user', content: parts.join('\n')});
  return messages;
}

function rangesOverlap(a, b) {
  if (!a || !b) return false;
  return a[0] < b[1] && b[0] < a[1];
}

/** Group consecutive independent commutative read calls into batched tool-call turns
 * when no call reads from a memory range written by an earlier call in the same batch. */
function groupCallTurns(calls, turnTraces, {batchCommutativeReads = true} = {}) {
  const groups = [];
  let i = 0;
  while (i < calls.length) {
    const first = calls[i];
    if (!batchCommutativeReads || !first.commutativeRead) {
      groups.push({calls: [first], trace: turnTraces[i] ?? []});
      i++;
      continue;
    }
    const batch = [first];
    const writeRanges = first.writeRange ? [first.writeRange] : [];
    const combinedTrace = [...(turnTraces[i] ?? [])];
    i++;
    while (i < calls.length && calls[i].commutativeRead) {
      const nextCall = calls[i];
      // Do not batch if nextCall reads from any buffer written by an earlier call in this batch
      // or if both write to overlapping output buffers.
      const dependsOnPrev = writeRanges.some(wr => rangesOverlap(wr, nextCall.readRange) || rangesOverlap(wr, nextCall.writeRange));
      // Also only batch if intermediate trace has no conditional branches depending on previous result
      const midTrace = turnTraces[i] ?? [];
      const hasBranch = midTrace.some(l => l.startsWith('if ->') || l.startsWith('br_if') || l.startsWith('br_table'));
      if (dependsOnPrev || hasBranch) break;
      batch.push(nextCall);
      if (nextCall.writeRange) writeRanges.push(nextCall.writeRange);
      for (const l of midTrace) {
        if (!l.startsWith('host->')) combinedTrace.push(l);
      }
      i++;
    }
    groups.push({calls: batch, trace: combinedTrace});
  }
  return {groups, finalTrace: turnTraces[calls.length] ?? []};
}

function formatWasmAssistantMessage(action, traceLines, channel) {
  const actionBlock = '```json\n' + JSON.stringify(action) + '\n```';
  if (channel === 'thinking') {
    if (!traceLines.length) return {role: 'assistant', content: actionBlock};
    return {
      role: 'assistant',
      content: [
        {type: 'thinking', thinking: traceLines.join('\n')},
        {type: 'text', text: actionBlock},
      ],
    };
  }
  return {role: 'assistant', content: (traceLines.length ? traceLines.join('\n') + '\n' : '') + actionBlock};
}

function formatWasmToolCallMessage(batchCalls, traceLines, channel, startCallIdx) {
  const tool_calls = batchCalls.map((c, offset) => ({
    type: 'function',
    id: `call_${startCallIdx + offset}`,
    function: {
      name: c.operation,
      arguments: JSON.stringify({arguments: encodeWasmScalar(c.arguments)}),
    },
  }));
  if (channel === 'thinking') {
    if (!traceLines.length) return {role: 'assistant', content: '', tool_calls};
    return {role: 'assistant', content: [{type: 'thinking', thinking: traceLines.join('\n')}], tool_calls};
  }
  return {role: 'assistant', content: traceLines.join('\n'), tool_calls};
}

function formatWasmObservation(operation, result, callId) {
  return {
    role: 'tool',
    tool_call_id: callId,
    name: operation,
    content: JSON.stringify({status: 'fulfilled', value: encodeWasmScalar(result)}),
  };
}

export function wasmCompletionAction(prepared) {
  const base = prepared.outcome.kind === 'trap'
    ? {type: 'complete', kind: 'trap', trap: prepared.outcome.trap}
    : {type: 'complete', kind: 'return', value: encodeWasmScalar(prepared.outcome.value)};
  if (prepared.memoryDiffs.length > 0) base.memoryDiffs = prepared.memoryDiffs;
  return base;
}

export function readableWasmMessages(prepared, options = {}) {
  const format = options.traceFormat ?? 'full';
  const channel = options.reasoningChannel ?? 'thinking';
  const batchCommutativeReads = options.batchCommutativeReads ?? (prepared.task?.batchCommutativeReads ?? true);
  const messages = wasmInitialMessages(prepared);
  const filterTrace = lines => {
    if (format === 'actions-only') return [];
    if (format === 'compact') return lines.filter(l => !l.startsWith('if ->') && !l.startsWith('br_if')).slice(0, 64);
    return lines;
  };

  const {groups, finalTrace} = groupCallTurns(prepared.calls, prepared.turnTraces ?? [], {batchCommutativeReads});
  let nextCallId = 1;
  for (const grp of groups) {
    const startId = nextCallId;
    messages.push(formatWasmToolCallMessage(grp.calls, filterTrace(grp.trace), channel, startId));
    for (let k = 0; k < grp.calls.length; k++) {
      const c = grp.calls[k];
      messages.push(formatWasmObservation(c.operation, c.result, `call_${startId + k}`));
      nextCallId++;
    }
  }
  messages.push(formatWasmAssistantMessage(wasmCompletionAction(prepared), filterTrace(finalTrace), channel));
  return messages;
}

// ==================== Action Parser for WASM Live Sessions ====================

function assistantVisibleText(message) {
  const content = typeof message === 'string' ? message : message?.content ?? '';
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) return content.filter(p => p?.type === 'text').map(p => p.text ?? '').join('');
  return '';
}

function assistantThinkingText(message) {
  const content = message?.content;
  if (!Array.isArray(content)) return '';
  return content.filter(p => p?.type === 'thinking').map(p => p.thinking ?? '').join('\n');
}

function parseWasmToolCall(tc) {
  const fn = tc?.function;
  demand(fn && typeof fn.name === 'string' && fn.name.length > 0, 'Invalid tool call function');
  let rawArgs = fn.arguments;
  if (typeof rawArgs === 'string') {
    const trimmed = rawArgs.trim();
    rawArgs = trimmed ? JSON.parse(trimmed) : {};
  }
  let args;
  if (Array.isArray(rawArgs)) args = rawArgs;
  else if (plain(rawArgs) && Array.isArray(rawArgs.arguments) && Object.keys(rawArgs).length === 1) args = rawArgs.arguments;
  else if (fn.name === WASM_CONTEXT_HANDOVER_OPERATION && plain(rawArgs) && plain(rawArgs.arguments) && Object.keys(rawArgs).length === 1) args = [rawArgs.arguments];
  else if (fn.name === WASM_CONTEXT_HANDOVER_OPERATION && plain(rawArgs) && typeof rawArgs.state === 'string') args = [rawArgs];
  else if (plain(rawArgs) && Object.keys(rawArgs).length === 0) args = [];
  else throw new TypeError('Invalid tool call arguments');
  const toolCallId = typeof tc.id === 'string' && tc.id.length > 0 ? tc.id : null;
  return {type: 'call', operation: fn.name, arguments: args, ...(toolCallId ? {toolCallId} : {})};
}

function validateWasmCompletionAction(obj) {
  demand(plain(obj), 'Expected a JSON action object');
  if (obj.type === 'call') {
    if (obj.operation === WASM_CONTEXT_HANDOVER_OPERATION && plain(obj.arguments)) {
      return {...obj, arguments: [obj.arguments]};
    }
    demand(typeof obj.operation === 'string' && Array.isArray(obj.arguments), 'Invalid call action');
    return obj;
  }
  demand(obj.type === 'complete' || !own(obj, 'type'), 'Invalid WASM completion type');
  demand(obj.kind === 'return' || obj.kind === 'trap', 'WASM completion kind must be return or trap');
  const allowedKeys = obj.kind === 'return'
    ? new Set(['type', 'kind', 'value', 'memoryDiffs'])
    : new Set(['type', 'kind', 'trap', 'memoryDiffs']);
  for (const k of Object.keys(obj)) demand(allowedKeys.has(k), `Unexpected completion field: ${k}`);
  if (obj.kind === 'trap') {
    demand(typeof obj.trap === 'string' && obj.trap.length > 0, 'Trap completion requires trap string');
  } else {
    demand(own(obj, 'value'), 'Return completion requires value');
  }
  const memoryDiffs = obj.memoryDiffs !== undefined ? canonicalizeMemoryDiffs(obj.memoryDiffs) : [];
  return obj.kind === 'trap'
    ? {type: 'complete', kind: 'trap', trap: obj.trap, memoryDiffs}
    : {type: 'complete', kind: 'return', value: decodeWasmScalar(obj.value), memoryDiffs};
}

export function parseWasmStudentAction(input) {
  if (input && typeof input === 'object' && !Array.isArray(input) && Array.isArray(input.tool_calls) && input.tool_calls.length > 0) {
    if (input.tool_calls.length === 1) return parseWasmToolCall(input.tool_calls[0]);
    return {type: 'calls', calls: input.tool_calls.map(parseWasmToolCall)};
  }
  const text = typeof input === 'string' ? input : assistantVisibleText(input);
  demand(typeof text === 'string' && text.length <= 1048576, 'Invalid action text');
  const trimmed = text.trim();
  const fenced = [...trimmed.matchAll(/```(?:json)?[ \t]*\r?\n?([\s\S]*?)```/g)];
  const actionFences = [];
  for (const match of fenced) {
    try {
      const parsed = JSON.parse(match[1].trim());
      if (plain(parsed) && (typeof parsed.type === 'string' || parsed.kind === 'return' || parsed.kind === 'trap')) {
        actionFences.push({match, parsed});
      }
    } catch { /* ignore non-json fences */ }
  }
  if (actionFences.length) {
    demand(actionFences.length === 1, 'Expected exactly one action fence');
    const {match, parsed} = actionFences[0];
    const trailing = trimmed.slice(match.index + match[0].length).trim();
    demand(trailing.length === 0 || /^[.!?]+$/.test(trailing), 'Action fence must end the turn');
    return validateWasmCompletionAction(parsed);
  }
  let parsed;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    const body = trimmed.replace(/[.!?]+$/, '').trimEnd();
    if (body.endsWith('}')) {
      let attempts = 0;
      for (let pos = body.lastIndexOf('{'); pos >= 0 && attempts < 64; pos = pos > 0 ? body.lastIndexOf('{', pos - 1) : -1) {
        attempts++;
        try {
          const cand = JSON.parse(body.slice(pos));
          if (plain(cand) && (typeof cand.type === 'string' || cand.kind === 'return' || cand.kind === 'trap')) {
            parsed = cand;
            break;
          }
        } catch { /* Keep scanning backwards for outer object start. */ }
      }
    }
    if (!parsed) throw new TypeError('Expected one JSON action');
  }
  return validateWasmCompletionAction(parsed);
}

// ==================== Task Preparation, Session & Audit ====================

export async function prepareWasmTask(input, options = {}) {
  demand(plain(input), 'WASM task must be an object');
  demand(input.language === 'wasm', 'Expected language: "wasm"');
  demand(typeof input.id === 'string' && input.id.length > 0, 'WASM task id required');
  demand(typeof input.family === 'string' && input.family.length > 0, 'WASM task family required');
  const format = input.format ?? 'flat-wat';
  demand(WASM_SOURCE_FORMATS.includes(format), `WASM format must be one of ${WASM_SOURCE_FORMATS.join(', ')}`);

  let wasmBytes;
  if (typeof input.wasmBase64 === 'string' && input.wasmBase64.length > 0) {
    wasmBytes = new Uint8Array(Buffer.from(input.wasmBase64, 'base64'));
  } else if (typeof input.wat === 'string' && input.wat.length > 0) {
    wasmBytes = watToWasm(input.wat, {debugNames: true});
  } else if (typeof input.source === 'string' && format === 'flat-wat') {
    wasmBytes = watToWasm(input.source, {debugNames: true});
  } else if (typeof input.source === 'string' && format === 'compact-ir') {
    wasmBytes = watToWasm(compactIrToWat(input.source), {debugNames: true});
  } else {
    throw new TypeError('WASM task requires wasmBase64, wat, or source');
  }

  const parsedMod = parseWasmBinary(wasmBytes);
  const source = typeof input.source === 'string' && input.source.trim().length > 0
    ? input.source.trim()
    : (format === 'compact-ir' ? wasmToCompactIr(parsedMod) : wasmToFlatWat(wasmBytes));

  const entry = input.entry ?? 'run';
  const args = decodeWasmScalar(input.args ?? []);
  demand(Array.isArray(args), 'WASM args must be an array');
  const initialMemory = normalizeInitialMemory(input.initialMemory ?? []);
  const worldSpec = plain(input.initialWorld) ? clone(input.initialWorld) : null;
  const fixtureCalls = Array.isArray(input.fixture?.calls)
    ? input.fixture.calls.map(c => ({
      operation: c.operation,
      arguments: decodeWasmScalar(c.arguments ?? []),
      result: decodeWasmScalar(c.result),
    }))
    : null;

  const {traced} = verifyWasmExecution2x(wasmBytes, {
    entry,
    args,
    initialMemory,
    worldSpec,
    fixtureCalls,
    maxSteps: input.maxSteps ?? 200000,
  });

  const sourceHash = sha256(Buffer.concat([Buffer.from(format + '\0'), Buffer.from(wasmBytes)]));
  const wasmBase64 = Buffer.from(wasmBytes).toString('base64');
  const normalizedFixtureCalls = traced.calls.map(c => ({
    operation: c.operation,
    arguments: encodeWasmScalar(c.arguments),
    status: 'fulfilled',
    result: encodeWasmScalar(c.result),
  }));

  const task = {
    ...clone(input),
    language: 'wasm',
    format,
    wasmBase64,
    source,
    entry,
    args: encodeWasmScalar(args),
    ...(initialMemory.length ? {initialMemory: initialMemory.map(p => ({offset: p.offset, hex: p.hex, ...(p.utf8 !== undefined ? {utf8: p.utf8} : {})}))} : {}),
    ...(worldSpec ? {initialWorld: worldSpec} : {}),
    fixture: {calls: normalizedFixtureCalls, settlementOrder: null},
  };

  return {
    id: input.id,
    family: input.family,
    language: 'wasm',
    format,
    sourceHash,
    source,
    wasmBytes,
    parsedMod,
    entry,
    args,
    initialMemory,
    worldSpec,
    declaredTools: input.declaredTools ?? null,
    outcome: traced.outcome,
    memoryDiffs: traced.memoryDiffs,
    calls: traced.calls,
    turnTraces: traced.turnTraces,
    worldSnapshot: traced.worldSnapshot,
    fixture: {calls: normalizedFixtureCalls, settlementOrder: null},
    bundle: null,
    executionMode: 'wasm-v8-verified',
    task,
  };
}

function formatWasmHandoverContinuationMessage(handoverCount, state, opts = {}) {
  const {aliases = null, completedExternalCalls = 0} = opts;
  const sections = [
    `[Context Handover #${handoverCount}]`,
    'Continue execution from this exact handover checkpoint. All completed external effects remain intact—do NOT repeat already-completed host calls.',
    `Completed runtime summary (harness-verified): external calls=${completedExternalCalls}.`,
    '',
    '### Handover State',
    state.trim(),
  ];
  if (typeof aliases === 'string' && aliases.trim().length > 0) {
    sections.push('', '### Live Mutations & Aliases', aliases.trim());
  } else if (Array.isArray(aliases) && aliases.length > 0) {
    const lines = aliases.map(a => String(a ?? '').trim()).filter(Boolean);
    if (lines.length > 0) {
      sections.push('', '### Live Mutations & Aliases', ...lines.map(l => `- ${l}`));
    }
  }
  return {role: 'user', content: sections.join('\n')};
}

export function createWasmSession(prepared) {
  const expectedCalls = prepared.calls.map(c => ({
    operation: c.operation,
    arguments: decodeWasmScalar(c.arguments),
    result: decodeWasmScalar(c.result),
    isRead: isWasmCommutativeRead(c.operation),
  }));
  const expectedExternalCalls = expectedCalls.length;
  const consumed = new Array(expectedExternalCalls).fill(false);
  const handoverEnabled = isWasmHandoverEnabled(prepared);
  const baseMessages = wasmInitialMessages(prepared);
  let epochStart = 0;
  let done = false, completed = false, success = false, reason = 'incomplete', failureCategory = 'incomplete';
  let generatedTokens = 0, calls = 0, turns = 0, handoverCount = 0;
  const maxTurns = prepared.task?.maxTurns ?? 128;

  const count = total => {
    demand(Number.isSafeInteger(total) && total >= generatedTokens, 'Generated token count must be cumulative and monotonic');
    generatedTokens = total;
  };
  const grade = total => {
    if (total !== undefined) count(total);
    return {
      success: done && success,
      reward: done && success ? 1 / (1 + generatedTokens / 1000) : 0,
      reason,
      failureCategory,
      generatedTokens,
      externalCalls: calls,
      matchedExternalCalls: calls,
      expectedExternalCalls,
      complete: completed,
      ...(handoverEnabled || handoverCount > 0 ? {handoverCount} : {}),
    };
  };
  const reject = (why, category = why) => {
    done = true; success = false; reason = why; failureCategory = category;
    return {messages: [], done, grade: grade()};
  };

  function matchExpectedCall(operation, callArgs) {
    if (epochStart >= expectedExternalCalls) return -1;
    if (expectedCalls[epochStart].isRead) {
      if (!isWasmCommutativeRead(operation)) return -1;
      let epochEnd = epochStart;
      while (epochEnd < expectedExternalCalls && expectedCalls[epochEnd].isRead) epochEnd++;
      for (let idx = epochStart; idx < epochEnd; idx++) {
        if (consumed[idx]) continue;
        const cand = expectedCalls[idx];
        if (cand.operation === operation && isDeepStrictEqual(cand.arguments, callArgs)) return idx;
      }
      return -1;
    }
    const barrier = expectedCalls[epochStart];
    if (barrier.operation === operation && isDeepStrictEqual(barrier.arguments, callArgs)) return epochStart;
    return -1;
  }

  return {
    messages: clone(baseMessages),
    async step(text, total = generatedTokens) {
      count(total);
      if (done) return {messages: [], done, grade: grade()};
      if (++turns > maxTurns) return reject('turn-limit');
      let action;
      try { action = parseWasmStudentAction(text); } catch { return reject('invalid-action', 'malformed-action'); }

      if (action.type === 'complete') {
        if (calls !== expectedExternalCalls || epochStart !== expectedExternalCalls) {
          return reject('incomplete-or-invalid-completion', 'missing-external-effects');
        }
        completed = true;
        done = true;
        const expOut = prepared.outcome;
        const isSpecToExec = prepared.task?.metadata?.taskMode === 'spec_to_exec' || prepared.task?.metadata?.specToExec === true;
        const expDiffs = canonicalizeMemoryDiffs(prepared.memoryDiffs);
        const actDiffs = canonicalizeMemoryDiffs(action.memoryDiffs ?? []);
        if (action.kind !== expOut.kind) {
          success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-completion-kind';
        } else if (expOut.kind === 'trap' && action.trap !== expOut.trap) {
          success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-trap';
        } else if (expOut.kind === 'return' && !wasmValuesEqual(action.value, expOut.value)) {
          success = false; reason = 'outcome-mismatch'; failureCategory = 'wrong-return';
        } else if (!isSpecToExec && !isDeepStrictEqual(actDiffs, expDiffs)) {
          success = false; reason = 'outcome-mismatch'; failureCategory = 'memory-diff-mismatch';
        } else {
          success = true; reason = 'verified-complete-execution'; failureCategory = null;
        }
        return {messages: [], done, grade: grade()};
      }

      try {
        const batch = action.type === 'calls' ? action.calls : [action];
        const observations = [];
        let compacted = false;
        let compactedMessages = null;
        for (const item of batch) {
          if (item.operation === WASM_CONTEXT_HANDOVER_OPERATION) {
            demand(handoverEnabled, 'context.handover is not enabled for this task');
            const rawArgs = decodeWasmScalar(item.arguments);
            const payload = Array.isArray(rawArgs) ? (rawArgs.length === 1 ? rawArgs[0] : null) : rawArgs;
            demand(
              plain(payload) && typeof payload.state === 'string' && payload.state.trim().length > 0 && payload.state.length <= 65536,
              'context.handover requires a non-empty bounded state string',
            );
            const rawAliases = payload.aliases ?? payload.mutations ?? null;
            demand(
              rawAliases === null
              || (typeof rawAliases === 'string' && rawAliases.length <= 8192)
              || (Array.isArray(rawAliases) && rawAliases.length <= 64),
              'context.handover aliases must be a bounded string or array',
            );
            const rawLoad = payload.load ?? [];
            demand(Array.isArray(rawLoad), 'context.handover load must be an array');
            const dropPreviousCode = payload.drop_previous_code ?? payload.dropPreviousCode ?? true;
            demand(typeof dropPreviousCode === 'boolean', 'context.handover drop_previous_code must be a boolean');
            handoverCount++;
            const systemMsg = baseMessages.find(m => m.role === 'system');
            const toolDeclareMsg = baseMessages.find(m => m.role === 'tool_declare');
            const baseUserMsg = baseMessages.find(m => m.role === 'user');
            const continuationMsg = formatWasmHandoverContinuationMessage(handoverCount, payload.state, {
              aliases: rawAliases,
              completedExternalCalls: calls,
            });
            const mergedUserMsg = {
              role: 'user',
              content: `${baseUserMsg.content}\n\n${continuationMsg.content}`,
            };
            compacted = true;
            compactedMessages = [
              clone(systemMsg),
              ...(toolDeclareMsg ? [clone(toolDeclareMsg)] : []),
              mergedUserMsg,
            ];
            const callId = item.toolCallId ?? ('handover_' + handoverCount);
            observations.push({
              role: 'tool',
              tool_call_id: callId,
              name: WASM_CONTEXT_HANDOVER_OPERATION,
              content: JSON.stringify({
                status: 'fulfilled',
                value: {
                  compacted: true,
                  handoverCount,
                  drop_previous_code: dropPreviousCode,
                  loaded: [],
                },
              }),
            });
            continue;
          }
          const callArgs = decodeWasmScalar(item.arguments);
          demand(Array.isArray(callArgs), 'WASM tool call arguments must be an array');
          const matchedIdx = matchExpectedCall(item.operation, callArgs);
          demand(matchedIdx >= 0, 'WASM external request mismatch');
          const expected = expectedCalls[matchedIdx];
          consumed[matchedIdx] = true;
          while (epochStart < expectedExternalCalls && consumed[epochStart]) epochStart++;
          calls++;
          const callId = item.toolCallId ?? `call_${calls}`;
          observations.push(formatWasmObservation(item.operation, expected.result, callId));
        }
        return compacted
          ? {messages: observations, done: false, compacted: true, handoverCount, compactedMessages}
          : {messages: observations, done: false};
      } catch {
        return reject('external-request-mismatch', 'incorrect-external-request');
      }
    },
    grade,
    close() { done = true; },
  };
}

export async function auditWasmConversation(prepared, messages, options = {}) {
  const format = options.traceFormat ?? 'full';
  const channel = options.reasoningChannel ?? 'thinking';
  demand(Array.isArray(messages), 'Teacher conversation must be an array');
  const initial = wasmInitialMessages(prepared);
  demand(isDeepStrictEqual(messages.slice(0, initial.length), initial), 'WASM teacher initial prompt differs from live prompt');
  const session = createWasmSession(prepared);
  let index = initial.length, calls = 0, narrationLines = 0, assistantBytes = 0, observationBytes = 0;
  try {
    while (index < messages.length) {
      const message = messages[index++];
      demand(message.role === 'assistant', 'Expected assistant message in WASM conversation');
      const visible = assistantVisibleText(message);
      const thinking = assistantThinkingText(message);
      const action = parseWasmStudentAction(message);
      const narration = thinking.trim();
      if (narration) narrationLines += narration.split('\n').length;
      assistantBytes += Buffer.byteLength(visible) + Buffer.byteLength(thinking) +
        (message.tool_calls ? Buffer.byteLength(JSON.stringify(message.tool_calls)) : 0);
      const next = await session.step(message, 0);
      demand(!next.done || next.grade.success, `WASM teacher replay failed: ${next.grade?.reason} (${next.grade?.failureCategory})`);
      if (action.type === 'call') calls += 1;
      else if (action.type === 'calls') calls += action.calls.length;
      for (const obs of next.messages) {
        demand(isDeepStrictEqual(messages[index++], obs), 'WASM teacher observation differs from live session');
        observationBytes += Buffer.byteLength(obs.content);
      }
      demand(!next.done || index === messages.length, 'WASM teacher conversation continues after completion');
    }
    demand(session.grade().success, 'WASM teacher conversation never completed');
    return {
      replayVerified: true,
      canonicalCausalNarration: true,
      observationsMatched: true,
      v8Verified2x: true,
      traceFormat: format,
      reasoningChannel: channel,
      messages: messages.length,
      calls,
      narrationLines,
      assistantBytes,
      observationBytes,
    };
  } finally {
    session.close();
  }
}

export async function exportWasmExample(input, options = {}) {
  const format = options.traceFormat ?? 'full';
  const channel = options.reasoningChannel ?? 'thinking';
  const prepared = await prepareWasmTask(input, {traceFormat: format});
  const messages = readableWasmMessages(prepared, {traceFormat: format, reasoningChannel: channel});
  const traceAudit = await auditWasmConversation(prepared, messages, {traceFormat: format, reasoningChannel: channel});
  return {
    schema: TINKER_WASM_SCHEMA,
    id: prepared.id,
    family: prepared.family,
    sourceHash: prepared.sourceHash,
    task: prepared.task,
    messages,
    metadata: {
      ...clone(input.metadata ?? {}),
      language: 'wasm',
      wasmFormat: prepared.format,
      sourceVerified: true,
      v8Verified2x: true,
      teacher: 'wasm-semantic-tracer+v8-2x-reference',
      traceFormat: format,
      reasoningChannel: channel,
      traceAudit,
      traceRenderer: 'wasm-semantic-checkpoint',
      externalObservationsTrainable: false,
      runtimeIdentifiersInTargets: false,
      externalCalls: prepared.calls.length,
      memoryDiffBytes: prepared.memoryDiffs.reduce((s, d) => s + d.hex.length / 2, 0),
      outcomeKind: prepared.outcome.kind,
      optimizerSteps: 0,
    },
  };
}
