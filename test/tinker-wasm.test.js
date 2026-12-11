import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn, spawnSync} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {dirname, resolve} from 'node:path';
import {
  watToWasm,
  wasmToFlatWat,
  wasmToFoldedWat,
  wasmToCompactIr,
  compactIrToWat,
  compileAndVerifyWasmFormats,
  executeWasmTraced,
  executeWasmNativeV8,
  verifyWasmExecution2x,
  prepareWasmTask,
  createWasmSession,
  readableWasmMessages,
  auditWasmConversation,
  exportWasmExample,
} from '../src/training/tinker-wasm.js';
import {
  prepareTinkerTask,
  createTinkerSession,
  exportTinkerExample,
} from '../src/training/tinker-execution.js';

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..');

// The WAT <-> WASM conversions shell out to WABT's wat2wasm/wasm2wat.
const MISSING_WABT = ['wat2wasm', 'wasm2wat'].filter(tool => spawnSync(tool, ['--version']).error);
const NEEDS_WABT = {
  skip: MISSING_WABT.length ? `needs WABT on PATH (missing ${MISSING_WABT.join(', ')})` : false,
};

function spawnBridge() {
  const child = spawn(process.execPath, [resolve(REPO, 'tools/tinker-execution.mjs')], {
    cwd: REPO,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const rl = createInterface({input: child.stdout});
  const pending = new Map();
  let seq = 1;
  rl.on('line', line => {
    if (!line.trim()) return;
    const msg = JSON.parse(line);
    const entry = pending.get(msg.id);
    if (entry) {
      pending.delete(msg.id);
      if (msg.ok) entry.resolve(msg.result);
      else entry.reject(new Error(`${msg.error.name}: ${msg.error.message}`));
    }
  });
  return {
    request(op, payload = {}) {
      const id = seq++;
      return new Promise((res, rej) => {
        pending.set(id, {resolve: res, reject: rej});
        child.stdin.write(JSON.stringify({id, op, ...payload}) + '\n');
      });
    },
    close() {
      child.stdin.end();
      child.kill();
    },
  };
}

test('bijective flat-wat & compact-ir compilation and token compression vs folded WAT', NEEDS_WABT, () => {
  const wat = `(module
    (memory (export "memory") 1)
    (func $sum (export "sum") (param $ptr i32) (param $len i32) (result i32)
      (local $acc i32)
      (local $i i32)
      (block $done
        (loop $lp
          (br_if $done (i32.ge_u (local.get $i) (local.get $len)))
          (local.set $acc (i32.add (local.get $acc)
            (i32.load (i32.add (local.get $ptr) (i32.shl (local.get $i) (i32.const 2))))))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br $lp)))
      (local.get $acc)))`;

  const initMem = [{offset: 256, hex: '0a000000140000001e00000028000000'}]; // [10, 20, 30, 40]
  const res = compileAndVerifyWasmFormats(wat, {entry: 'sum', args: [256, 4], initialMemory: initMem});

  assert.ok(res.flatWat.includes('i32.load'));
  assert.ok(res.compactIr.includes('m.i32['));
  assert.ok(res.compactIr.includes('loop @'));
  assert.ok(res.tokenStats.compactIrTokens < res.tokenStats.flatTokens, 'compact-ir should use fewer tokens than flat-wat');
  assert.ok(res.tokenStats.compactIrTokens < res.tokenStats.foldedTokens, 'compact-ir should use fewer tokens than folded-wat');
  assert.ok(res.tokenStats.compactIrSavingsVsFolded >= 0.35, `expected strong compression, got ${res.tokenStats.compactIrSavingsVsFolded}`);

  const {v8Run1, traced} = verifyWasmExecution2x(res.wasmBytes, {entry: 'sum', args: [256, 4], initialMemory: initMem});
  assert.deepEqual(v8Run1.outcome, {kind: 'return', value: 100});
  assert.deepEqual(traced.outcome, {kind: 'return', value: 100});
  assert.ok(traced.turnTraces[0].some(l => l.startsWith('loop#1 x5')), `expected collapsed loop checkpoint, got ${JSON.stringify(traced.turnTraces[0])}`);
});

test('numeric, bitwise, signed/unsigned, i64, f64, and exact trap parity vs V8', NEEDS_WABT, () => {
  const wat = `(module
    (memory (export "memory") 1)
    (table 3 funcref)
    (elem (i32.const 0) func $add $mul)
    (type $bin (func (param i32 i32) (result i32)))
    (type $un (func (param i32) (result i32)))
    (func $add (param i32 i32) (result i32) local.get 0 local.get 1 i32.add)
    (func $mul (param i32 i32) (result i32) local.get 0 local.get 1 i32.mul)
    (func (export "shr_diff") (param i32 i32) (result i32)
      local.get 0 local.get 1 i32.shr_u
      local.get 0 local.get 1 i32.shr_s
      i32.xor)
    (func (export "bits") (param i32) (result i32)
      local.get 0 i32.clz
      local.get 0 i32.ctz i32.add
      local.get 0 i32.popcnt i32.add
      local.get 0 i32.const 5 i32.rotl i32.xor)
    (func (export "i64_mix") (param i64 i64) (result i64)
      local.get 0 local.get 1 i64.mul
      local.get 0 i64.const 7 i64.rotr i64.xor)
    (func (export "f64_edge") (param f64 f64) (result f64)
      local.get 0 f64.nearest
      local.get 1 f64.min)
    (func (export "div_s") (param i32 i32) (result i32) local.get 0 local.get 1 i32.div_s)
    (func (export "rem_u") (param i32 i32) (result i32) local.get 0 local.get 1 i32.rem_u)
    (func (export "oob") (param i32) (result i32) local.get 0 i32.load)
    (func (export "unreach") unreachable)
    (func (export "dispatch") (param i32 i32 i32) (result i32)
      local.get 0 local.get 1 local.get 2 call_indirect (type $bin))
    (func (export "bad_sig") (param i32) (result i32)
      local.get 0 i32.const 0 call_indirect (type $un)))`;

  const built = compileAndVerifyWasmFormats(wat, {entry: 'dispatch', args: [6, 7, 1]});
  const cases = [
    {entry: 'shr_diff', args: [-16, 2]},
    {entry: 'bits', args: [0x12345678]},
    {entry: 'bits', args: [0]},
    {entry: 'i64_mix', args: [0x123456789abcdef0n, -3n]},
    {entry: 'f64_edge', args: [2.5, -0.0]},
    {entry: 'f64_edge', args: [3.5, NaN]},
    {entry: 'div_s', args: [10, 0], trap: 'integer divide by zero'},
    {entry: 'rem_u', args: [10, 0], trap: 'integer divide by zero'},
    {entry: 'div_s', args: [-2147483648, -1], trap: 'integer overflow'},
    {entry: 'oob', args: [65536], trap: 'out of bounds memory access'},
    {entry: 'unreach', args: [], trap: 'unreachable'},
    {entry: 'dispatch', args: [6, 7, 0]},
    {entry: 'dispatch', args: [6, 7, 1]},
    {entry: 'dispatch', args: [6, 7, 2], trap: 'indirect call type mismatch'},
    {entry: 'dispatch', args: [6, 7, 9], trap: 'undefined element'},
    {entry: 'bad_sig', args: [5], trap: 'indirect call type mismatch'},
  ];

  for (const tc of cases) {
    const {v8Run1, traced} = verifyWasmExecution2x(built.wasmBytes, {entry: tc.entry, args: tc.args});
    if (tc.trap) {
      assert.equal(v8Run1.outcome.kind, 'trap');
      assert.equal(v8Run1.outcome.trap, tc.trap);
      assert.equal(traced.outcome.trap, tc.trap);
    } else {
      assert.equal(v8Run1.outcome.kind, 'return');
    }
  }
});

test('linear memory mutation diffs, globals, and data segments', NEEDS_WABT, async () => {
  const wat = `(module
    (memory (export "memory") 1)
    (data (i32.const 64) "hello")
    (global $count (mut i32) (i32.const 0))
    (func (export "upper") (param $ptr i32) (param $len i32) (result i32)
      (local $i i32)
      (local $ch i32)
      (block $done
        (loop $lp
          (br_if $done (i32.ge_u (local.get $i) (local.get $len)))
          (local.set $ch (i32.load8_u (i32.add (local.get $ptr) (local.get $i))))
          (if (i32.and (i32.ge_u (local.get $ch) (i32.const 97)) (i32.le_u (local.get $ch) (i32.const 122)))
            (then
              (i32.store8 (i32.add (local.get $ptr) (local.get $i)) (i32.sub (local.get $ch) (i32.const 32)))
              (global.set $count (i32.add (global.get $count) (i32.const 1)))))
          (local.set $i (i32.add (local.get $i) (i32.const 1)))
          (br $lp)))
      (global.get $count)))`;

  const built = compileAndVerifyWasmFormats(wat, {entry: 'upper', args: [64, 5]});
  const exported = await exportTinkerExample({
    id: 'test-wasm-upper',
    family: 'test-upper',
    language: 'wasm',
    format: 'compact-ir',
    wasmBase64: built.wasmBase64,
    entry: 'upper',
    args: [64, 5],
  });
  assert.equal(exported.metadata.v8Verified2x, true);
  assert.equal(exported.metadata.traceAudit.replayVerified, true);
  assert.equal(exported.metadata.memoryDiffBytes, 5);

  const prepared = await prepareTinkerTask(exported.task);
  const sess = createTinkerSession(prepared);
  // Wrong memory diff must fail
  const bad = await sess.step('```json\n{"type":"complete","kind":"return","value":5,"memoryDiffs":[{"offset":64,"hex":"68656c6c6f"}]}\n```', 20);
  assert.equal(bad.done, true);
  assert.equal(bad.grade.success, false);
  assert.equal(bad.grade.failureCategory, 'memory-diff-mismatch');
  sess.close();

  // Exact memory diff must pass ("HELLO" = 48454c4c4f)
  const sess2 = createTinkerSession(prepared);
  const ok = await sess2.step('```json\n{"type":"complete","kind":"return","value":5,"memoryDiffs":[{"offset":64,"hex":"48454c4c4f"}]}\n```', 20);
  assert.equal(ok.done, true);
  assert.equal(ok.grade.success, true);
  sess2.close();
});

test('effectful host/WASI imports with batched commutative reads & live bridge roundtrip', NEEDS_WABT, async () => {
  const wat = `(module
    (import "env" "kv_get" (func $kv_get (param i32 i32 i32 i32) (result i32)))
    (import "env" "kv_set" (func $kv_set (param i32 i32 i32 i32) (result i32)))
    (import "wasi_snapshot_preview1" "fd_write" (func $fd_write (param i32 i32 i32 i32) (result i32)))
    (memory (export "memory") 1)
    (data (i32.const 0) "a")
    (data (i32.const 8) "b")
    (data (i32.const 16) "sum")
    (func (export "run") (result i32)
      (local $la i32)
      (local $lb i32)
      (local $tot i32)
      ;; Two independent commutative kv_get reads into disjoint buffers 0x100 and 0x140
      (local.set $la (call $kv_get (i32.const 0) (i32.const 1) (i32.const 256) (i32.const 32)))
      (local.set $lb (call $kv_get (i32.const 8) (i32.const 1) (i32.const 320) (i32.const 32)))
      (local.set $tot (i32.add (local.get $la) (local.get $lb)))
      ;; Store single digit ASCII at 0x180 and write via kv_set + wasi fd_write
      (i32.store8 (i32.const 384) (i32.add (i32.const 48) (local.get $tot)))
      (drop (call $kv_set (i32.const 16) (i32.const 3) (i32.const 384) (i32.const 1)))
      ;; iovec at 0x200: {ptr: 384, len: 1}, nwritten at 0x210
      (i32.store (i32.const 512) (i32.const 384))
      (i32.store (i32.const 516) (i32.const 1))
      (drop (call $fd_write (i32.const 1) (i32.const 512) (i32.const 1) (i32.const 528)))
      (local.get $tot)))`;

  const built = compileAndVerifyWasmFormats(wat, {
    entry: 'run',
    args: [],
    worldSpec: {kv: {a: 'hi', b: 'world'}},
  });

  const task = {
    id: 'test-wasm-wasi-batch',
    family: 'test-wasi-batch',
    language: 'wasm',
    format: 'flat-wat',
    wasmBase64: built.wasmBase64,
    entry: 'run',
    args: [],
    initialWorld: {kv: {a: 'hi', b: 'world'}},
  };

  const exported = await exportWasmExample(task);
  assert.equal(exported.metadata.externalCalls, 4);
  assert.equal(exported.metadata.traceAudit.replayVerified, true);
  // First assistant turn should batch the 2 independent commutative kv.get reads!
  const firstAsst = exported.messages.find(m => m.role === 'assistant');
  assert.equal(firstAsst.tool_calls.length, 2, 'Expected 2 batched commutative kv.get tool calls');

  // Verify commutative out-of-order read grading works in live session
  const prepared = await prepareWasmTask(exported.task);
  const sess = createWasmSession(prepared);
  const s1 = await sess.step({
    role: 'assistant',
    content: '',
    tool_calls: [
      {type: 'function', id: 'c1', function: {name: 'kv.get', arguments: JSON.stringify({arguments: ['b']})}},
      {type: 'function', id: 'c2', function: {name: 'kv.get', arguments: JSON.stringify({arguments: ['a']})}},
    ],
  }, 10);
  assert.equal(s1.done, false);
  assert.equal(s1.messages.length, 2);
  assert.equal(JSON.parse(s1.messages[0].content).value, 'world');
  assert.equal(JSON.parse(s1.messages[1].content).value, 'hi');
  sess.close();

  // Verify full live bridge (tools/tinker-execution.mjs) export + start/step/grade roundtrip
  const bridge = spawnBridge();
  try {
    const bExport = await bridge.request('export', {task});
    assert.equal(bExport.metadata.v8Verified2x, true);
    const started = await bridge.request('start', {task: bExport.task});
    assert.ok(started.sessionId);
    const initialLen = started.messages.length;
    let lastRes = null;
    for (let i = initialLen; i < bExport.messages.length; i++) {
      const m = bExport.messages[i];
      if (m.role !== 'assistant') continue;
      lastRes = await bridge.request('step', {sessionId: started.sessionId, action: m, generatedTokens: (i + 1) * 10});
    }
    assert.equal(lastRes.done, true);
    assert.equal(lastRes.grade.success, true);
    assert.equal(lastRes.grade.matchedExternalCalls, 4);
    await bridge.request('close', {sessionId: started.sessionId});
  } finally {
    bridge.close();
  }
});
