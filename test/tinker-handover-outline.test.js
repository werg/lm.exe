import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import test from 'node:test';
import {
  buildCodeImports,
  buildCodeOutline,
  serveCodeLoad,
} from '../src/training/tinker-codebase.js';
import {
  CONTEXT_HANDOVER_OPERATION,
  createTinkerSession,
  parseStudentAction,
  prepareTinkerTask,
} from '../src/training/tinker-execution.js';

function makeRichTsRepo() {
  const pricingLines = [
    "import {roundCents} from './math.js';",
    "import crypto from 'node:crypto';",
    '',
    'export const DEFAULT_TAX_BPS = 825;',
    'export interface LineItem {',
    '  sku: string;',
    '  qty: number;',
    '  unitCents: number;',
    '}',
    '',
    'export class PricingEngine {',
    '  private taxBps: number;',
    '  constructor(taxBps: number = DEFAULT_TAX_BPS) {',
    '    this.taxBps = taxBps;',
    '  }',
    '  computeSubtotal(items: LineItem[]): number {',
    '    let total = 0;',
    '    for (const item of items) {',
    '      const lineTotal = item.qty * item.unitCents;',
    '      if (lineTotal < 0) throw new Error("negative line");',
    '      // Detailed audit notes padding line 1',
    '      // Detailed audit notes padding line 2',
    '      // Detailed audit notes padding line 3',
    '      // Detailed audit notes padding line 4',
    '      // Detailed audit notes padding line 5',
    '      total += lineTotal;',
    '    }',
    '    return roundCents(total);',
    '  }',
    '  computeTax(subtotal: number): number {',
    '    const raw = (subtotal * this.taxBps) / 10000;',
    '    // Detailed tax compliance commentary line 1',
    '    // Detailed tax compliance commentary line 2',
    '    // Detailed tax compliance commentary line 3',
    '    // Detailed tax compliance commentary line 4',
    '    // Detailed tax compliance commentary line 5',
    '    return roundCents(raw);',
    '  }',
    '  finalizeInvoice(items: LineItem[], discountCents: number): {subtotal: number; tax: number; total: number} {',
    '    const subtotal = this.computeSubtotal(items);',
    '    const discounted = Math.max(0, subtotal - discountCents);',
    '    const tax = this.computeTax(discounted);',
    '    return {subtotal, tax, total: discounted + tax};',
    '  }',
    '}',
    '',
    'export function buildSummaryLabel(id: string, total: number): string {',
    '  const tag = crypto ? id.toUpperCase() : id;',
    '  // Formatting helper padding line 1',
    '  // Formatting helper padding line 2',
    '  // Formatting helper padding line 3',
    '  return `${tag}:${total}`;',
    '}',
  ];
  return {
    'src/math.ts': [
      'export function roundCents(v: number): number {',
      '  return Math.round(v);',
      '}',
    ].join('\n'),
    'src/pricing.ts': pricingLines.join('\n'),
    'src/cjs-helper.js': [
      "const {roundCents} = require('./math.js');",
      'const SCALE = 100;',
      'function formatRate(bps) {',
      '  return roundCents(bps) / SCALE;',
      '}',
      'module.exports = {formatRate, SCALE};',
    ].join('\n'),
    'src/config.json': JSON.stringify({currency: 'USD', version: 2}, null, 2),
  };
}

test('code.load mode=outline returns compact TS/JS/JSON outlines with exact line ranges', () => {
  const files = makeRichTsRepo();
  const [tsOut, jsOut, jsonOut] = serveCodeLoad(files, [
    {path: 'src/pricing.ts', mode: 'outline'},
    {path: 'src/cjs-helper.js', mode: 'outline'},
    {path: 'src/config.json', mode: 'outline'},
  ]);

  assert.equal(tsOut.mode, 'outline');
  assert.equal(tsOut.path, 'src/pricing.ts');
  assert.ok(tsOut.bytes < tsOut.fullBytes * 0.65, `expected compact outline, got ${tsOut.bytes}/${tsOut.fullBytes}`);
  assert.match(tsOut.content, /PricingEngine \[L11-L45\]/);
  assert.match(tsOut.content, /computeSubtotal\(items: LineItem\[\]\): number \[L16-L29\]/);
  assert.match(tsOut.content, /finalizeInvoice\(.*\):.*\[L39-L44\]/);
  assert.match(tsOut.content, /buildSummaryLabel\(id: string, total: number\): string \[L47-L53\]/);
  assert.ok(tsOut.entries.some(e => e.name === 'PricingEngine' && e.kind === 'class' && e.methods.length === 4));

  assert.equal(jsOut.mode, 'outline');
  assert.match(jsOut.content, /function formatRate\(bps\) \[L3-L5\]/);
  assert.match(jsOut.content, /module\.exports/);

  assert.equal(jsonOut.mode, 'outline');
  assert.match(jsonOut.content, /currency/);

  // Invalid mode returns clean structured error without throwing
  const [bad] = serveCodeLoad(files, [{path: 'src/pricing.ts', mode: 'bogus'}]);
  assert.match(bad.error, /Invalid code\.load mode/);

  // Backward compatibility: whole file, symbol, and line range still work identically
  const [whole, range, sym] = serveCodeLoad(files, [
    {path: 'src/math.ts'},
    {path: 'src/pricing.ts', startLine: 11, endLine: 15},
    {path: 'src/pricing.ts', symbol: 'buildSummaryLabel'},
  ]);
  assert.equal(whole.mode, 'file');
  assert.equal(range.mode, 'range');
  assert.equal(range.startLine, 11);
  assert.equal(range.endLine, 15);
  assert.equal(sym.mode, 'symbol');
  assert.match(sym.content, /buildSummaryLabel/);
});

test('code.load mode=imports resolves repo-relative ESM/TS and CJS paths and lists exports', () => {
  const files = makeRichTsRepo();
  const [tsImp, cjsImp] = serveCodeLoad(files, [
    {path: 'src/pricing.ts', mode: 'imports'},
    {path: 'src/cjs-helper.js', mode: 'imports'},
  ]);

  assert.equal(tsImp.mode, 'imports');
  const mathImp = tsImp.imports.find(i => i.specifier === './math.js');
  assert.ok(mathImp);
  assert.equal(mathImp.resolvedPath, 'src/math.ts');
  const cryptoImp = tsImp.imports.find(i => i.specifier === 'node:crypto');
  assert.ok(cryptoImp);
  assert.equal(cryptoImp.resolvedPath, null);
  assert.ok(tsImp.exports.some(e => e.name === 'PricingEngine'));
  assert.ok(tsImp.exports.some(e => e.name === 'buildSummaryLabel'));
  assert.match(tsImp.content, /-> src\/math\.ts/);
  assert.match(tsImp.content, /-> \(external\)/);

  assert.equal(cjsImp.mode, 'imports');
  assert.equal(cjsImp.imports[0].resolvedPath, 'src/math.ts');
  assert.ok(cjsImp.exports.some(e => e.name === 'formatRate'));
  assert.ok(cjsImp.exports.some(e => e.name === 'SCALE'));

  // Direct exported helpers
  const outlineDirect = buildCodeOutline(files['src/pricing.ts'], 'src/pricing.ts');
  assert.equal(outlineDirect.totalLines, 53);
  const impDirect = buildCodeImports(files, files['src/pricing.ts'], 'src/pricing.ts');
  assert.equal(impDirect.imports.length, 2);
});

test('parseStudentAction accepts both object-style and array-style context.handover calls', () => {
  const objCall = parseStudentAction({
    role: 'assistant',
    content: '',
    tool_calls: [{
      id: 'h1',
      type: 'function',
      function: {
        name: CONTEXT_HANDOVER_OPERATION,
        arguments: JSON.stringify({
          state: 'Phase 1 done; total=42; next: call phase2.',
          load: [{path: 'src/phase2.js', mode: 'range', startLine: 1, endLine: 20}],
          drop_previous_code: true,
        }),
      },
    }],
  });
  assert.equal(objCall.type, 'call');
  assert.equal(objCall.operation, CONTEXT_HANDOVER_OPERATION);
  assert.equal(objCall.arguments.length, 1);
  assert.equal(objCall.arguments[0].state, 'Phase 1 done; total=42; next: call phase2.');

  const arrCall = parseStudentAction({
    role: 'assistant',
    content: '',
    tool_calls: [{
      id: 'h2',
      type: 'function',
      function: {
        name: CONTEXT_HANDOVER_OPERATION,
        arguments: JSON.stringify({
          arguments: [{
            state: 'Phase 2 done; next: complete.',
            load: [],
            drop_previous_code: false,
          }],
        }),
      },
    }],
  });
  assert.equal(arrCall.type, 'call');
  assert.equal(arrCall.operation, CONTEXT_HANDOVER_OPERATION);
  assert.equal(arrCall.arguments[0].drop_previous_code, false);
});

test('context.handover compacts conversation while preserving stateful world, external epochs, and chained handovers', async () => {
  const files = {
    'src/main.js': [
      "const {phase1} = require('./phase1.js');",
      "const {phase2} = require('./phase2.js');",
      'function run(state) {',
      '  const cfg = phase1(state);',
      '  return phase2(state, cfg);',
      '}',
      'module.exports = {run};',
    ].join('\n'),
    'src/phase1.js': [
      'function phase1(state) {',
      '  state.log.push("p1");',
      '  return {factor: 3};',
      '}',
      'module.exports = {phase1};',
    ].join('\n'),
    'src/phase2.js': [
      'function phase2(state, cfg) {',
      '  state.log.push("p2");',
      '  return state.base * cfg.factor;',
      '}',
      'module.exports = {phase2};',
    ].join('\n'),
  };

  // 1. Disabled by default: context.handover is NOT declared and rejected if called
  const disabledTask = {
    id: 'handover-disabled-test',
    family: 'handover-unit-test',
    files,
    entryFile: 'src/main.js',
    entry: 'run',
    args: [{base: 7, log: []}],
    fixture: {calls: []},
  };
  const disabledPrepared = await prepareTinkerTask(disabledTask, {traceFormat: 'actions-only'});
  const disabledSession = createTinkerSession(disabledPrepared);
  const tdDisabled = JSON.parse(disabledSession.messages.find(m => m.role === 'tool_declare').content);
  assert.ok(!tdDisabled.some(t => t.function.name === CONTEXT_HANDOVER_OPERATION));
  const rejRes = await disabledSession.step({
    role: 'assistant',
    content: '',
    tool_calls: [{id: 'h_bad', type: 'function', function: {name: CONTEXT_HANDOVER_OPERATION, arguments: JSON.stringify({state: 'x'})}}],
  }, 5);
  assert.equal(rejRes.done, true);
  assert.equal(rejRes.grade.success, false);

  // 2. Enabled with stateful virtual world + scripted external call across 2 chained handovers
  const statefulTask = {
    id: 'handover-stateful-chained-test',
    family: 'handover-unit-test',
    files,
    entryFile: 'src/main.js',
    entry: 'run',
    enableHandover: true,
    worldMode: 'stateful',
    initialWorld: {
      fs: {'/data/in.txt': 'hello'},
      kv: {counter: 1},
      env: {MODE: 'prod'},
    },
    expectedFinalWorld: {
      fs: {'/data/in.txt': 'hello', '/data/out.txt': 'hello:prod:2'},
      kv: {counter: 2},
    },
    declaredTools: ['platform.console.log'],
    args: [{base: 7, log: []}],
    expectedOutcome: {
      kind: 'return',
      arguments: [{base: 7, log: ['p1', 'p2']}],
      value: 21,
    },
    fixture: {
      calls: [
        {operation: 'platform.console.log', arguments: ['phase1', 'ok'], status: 'fulfilled', result: {$js: 'undefined'}},
        {operation: 'platform.console.log', arguments: ['phase2', 'done'], status: 'fulfilled', result: {$js: 'undefined'}},
      ],
    },
  };
  const prepared = await prepareTinkerTask(statefulTask, {traceFormat: 'actions-only'});
  const session = createTinkerSession(prepared);

  // Check tool_declare includes context.handover and updated code.load description
  const td = JSON.parse(session.messages.find(m => m.role === 'tool_declare').content);
  assert.ok(td.some(t => t.function.name === CONTEXT_HANDOVER_OPERATION));
  const codeLoadSpec = td.find(t => t.function.name === 'code.load');
  assert.match(codeLoadSpec.function.description, /"outline"/);
  assert.match(codeLoadSpec.function.description, /"imports"/);

  // Phase 1: mutate stateful world + make scripted external call 1
  let stepRes = await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{id: 'c1', type: 'function', function: {name: 'kv.set', arguments: JSON.stringify({arguments: ['counter', 2]})}}],
  }, 10);
  assert.equal(stepRes.done, false);

  stepRes = await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{id: 'c2', type: 'function', function: {name: 'platform.console.log', arguments: JSON.stringify({arguments: ['phase1', 'ok']})}}],
  }, 20);
  assert.equal(stepRes.done, false);

  // Handover #1 (object-style args) with code.load range + outline directives
  const h1 = await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{
      id: 'h1',
      type: 'function',
      function: {
        name: CONTEXT_HANDOVER_OPERATION,
        arguments: JSON.stringify({
          state: 'Completed phase1 & kv.set(counter, 2) & platform.log(phase1, ok). state.log=["p1"], cfg={factor:3}. Next: read env/fs and run phase2.',
          load: [
            {path: 'src/phase2.js', mode: 'outline'},
            {path: 'src/phase2.js', mode: 'range', startLine: 1, endLine: 5},
          ],
          drop_previous_code: true,
        }),
      },
    }],
  }, 35);
  assert.equal(h1.done, false);
  assert.equal(h1.compacted, true);
  assert.equal(h1.handoverCount, 1);
  assert.ok(Array.isArray(h1.compactedMessages));
  assert.equal(h1.compactedMessages.length, 3);
  assert.equal(h1.compactedMessages[0].role, 'system');
  assert.equal(h1.compactedMessages[1].role, 'tool_declare');
  assert.equal(h1.compactedMessages[2].role, 'user');
  assert.match(h1.compactedMessages[2].content, /compacted window/);
  assert.ok(!h1.compactedMessages[2].content.includes('module.exports = {run};'), 'dropped initial code body');
  assert.match(h1.compactedMessages[2].content, /\[Context Handover #1\]/);
  assert.match(h1.compactedMessages[2].content, /Completed runtime summary \(harness-verified\):/);
  assert.match(h1.compactedMessages[2].content, /function phase2\(state, cfg\)/);

  // Verify stateful world persisted across Handover #1
  stepRes = await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{id: 'c3', type: 'function', function: {name: 'kv.get', arguments: JSON.stringify({arguments: ['counter']})}}],
  }, 45);
  assert.equal(JSON.parse(stepRes.messages[0].content).value, 2);

  // Handover #2 (chained, wrapped array-style args, drop_previous_code: false)
  const h2 = await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{
      id: 'h2',
      type: 'function',
      function: {
        name: CONTEXT_HANDOVER_OPERATION,
        arguments: JSON.stringify({
          arguments: [{
            state: 'Verified counter=2 in KV. Next: write /data/out.txt, log phase2, return 21.',
            load: [],
            drop_previous_code: false,
          }],
        }),
      },
    }],
  }, 55);
  assert.equal(h2.compacted, true);
  assert.equal(h2.handoverCount, 2);
  assert.ok(h2.compactedMessages[2].content.includes('module.exports = {run};'), 'kept initial code when drop_previous_code=false');

  // Phase 3: write fs, emit scripted external call 2, complete
  await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{id: 'c4', type: 'function', function: {name: 'fs.writeText', arguments: JSON.stringify({arguments: ['/data/out.txt', 'hello:prod:2']})}}],
  }, 65);
  await session.step({
    role: 'assistant',
    content: '',
    tool_calls: [{id: 'c5', type: 'function', function: {name: 'platform.console.log', arguments: JSON.stringify({arguments: ['phase2', 'done']})}}],
  }, 75);
  const fin = await session.step('```json\n{"type":"complete","kind":"return","arguments":[{"base":7,"log":["p1","p2"]}],"value":21}\n```', 90);
  assert.equal(fin.done, true);
  assert.equal(fin.grade.success, true);
  assert.equal(fin.grade.handoverCount, 2);
  assert.equal(fin.grade.codeLoadCalls, 1);
  assert.ok(fin.grade.codeLoadBytes > 0);
  assert.equal(fin.grade.externalCalls, 2);
  assert.equal(fin.grade.worldCalls, 3);
});

test('JS live JSONL bridge replays outline, imports, and context.handover end-to-end', async () => {
  const child = spawn(process.execPath, ['tools/tinker-execution.mjs'], {
    cwd: process.cwd(),
    stdio: ['pipe', 'pipe', 'pipe'],
  });
  const rl = createInterface({input: child.stdout});
  const iter = rl[Symbol.asyncIterator]();
  let reqId = 0;
  async function rpc(op, payload = {}) {
    const id = ++reqId;
    child.stdin.write(JSON.stringify({id, op, ...payload}) + '\n');
    const {value} = await iter.next();
    const res = JSON.parse(value);
    assert.equal(res.ok, true, `RPC ${op} failed: ${JSON.stringify(res.error)}`);
    return res.result;
  }

  try {
    const task = {
      id: 'bridge-handover-js-1',
      family: 'bridge-handover-unit',
      enableHandover: true,
      files: {
        'src/app.js': [
          "const {doubleVal} = require('./calc.js');",
          'function run(n) { return doubleVal(n) + 1; }',
          'module.exports = {run};',
        ].join('\n'),
        'src/calc.js': [
          'function doubleVal(x) { return x * 2; }',
          'module.exports = {doubleVal};',
        ].join('\n'),
      },
      entryFile: 'src/app.js',
      entry: 'run',
      args: [10],
      fixture: {calls: []},
    };
    const started = await rpc('start', {task});
    const sid = started.sessionId;
    const step1 = await rpc('step', {
      sessionId: sid,
      action: {
        role: 'assistant',
        content: '',
        tool_calls: [{
          id: 'l1',
          type: 'function',
          function: {
            name: 'code.load',
            arguments: JSON.stringify({arguments: [{path: 'src/app.js', mode: 'imports'}, {path: 'src/calc.js', mode: 'outline'}]}),
          },
        }],
      },
      generatedTokens: 15,
    });
    assert.equal(step1.done, false);
    const loadedItems = JSON.parse(step1.messages[0].content).value;
    assert.equal(loadedItems[0].mode, 'imports');
    assert.equal(loadedItems[0].imports[0].resolvedPath, 'src/calc.js');
    assert.equal(loadedItems[1].mode, 'outline');

    const step2 = await rpc('step', {
      sessionId: sid,
      action: {
        role: 'assistant',
        content: '',
        tool_calls: [{
          id: 'h1',
          type: 'function',
          function: {
            name: 'context.handover',
            arguments: JSON.stringify({
              state: 'Ready to compute doubleVal(10) + 1.',
              load: [{path: 'src/calc.js', mode: 'range', startLine: 1, endLine: 2}],
              drop_previous_code: true,
            }),
          },
        }],
      },
      generatedTokens: 30,
    });
    assert.equal(step2.compacted, true);
    assert.equal(step2.handoverCount, 1);

    const step3 = await rpc('step', {
      sessionId: sid,
      action: '```json\n{"type":"complete","kind":"return","arguments":[10],"value":21}\n```',
      generatedTokens: 45,
    });
    assert.equal(step3.done, true);
    assert.equal(step3.grade.success, true);
    assert.equal(step3.grade.handoverCount, 1);
    await rpc('close', {sessionId: sid});
  } finally {
    child.stdin.end();
    rl.close();
    child.kill();
  }
});
