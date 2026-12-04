import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {compile,instantiate} from './core.mjs';

test('real upstream packages agree with Node after JSON IR round trip',()=>{
  const result=JSON.parse(execFileSync(process.execPath,[new URL('./compare.mjs',import.meta.url).pathname],{encoding:'utf8'}));
  assert.equal(result.passed,result.cases);
  assert.ok(result.specializedNumericRemainders > 0);
});
test('unsupported syntax and missing modules fail explicitly',()=>{
  assert.throws(()=>compile('function* g() {}'),/unsupported FunctionDeclaration/);
  assert.throws(()=>instantiate({},'missing'),/unknown module missing/);
});

test('for-of preserves lexical capture, early iterator close and sparse array holes', () => {
  const lower = source => instantiate({entry: compile(source)}, 'entry').exports;
  const closures = lower('module.exports = function(xs) { const result = []; for (const x of xs) result.push(() => x); return result; }');
  assert.deepEqual(closures([1, 2]).map(fn => fn()), [1, 2]);
  const first = lower('module.exports = function(xs) { for (const x of xs) return String(x); };');
  let closed = false;
  function* values() { try { yield 17; } finally { closed = true; } }
  assert.equal(first(values()), '17');
  assert.equal(closed, true);
  assert.throws(lower('module.exports = function() { const x = [1]; for (const x of x) return x; };'), ReferenceError);
  const sparse = lower('module.exports = [,null];');
  assert.equal(sparse.length, 2);
  assert.equal(0 in sparse, false);
  assert.equal(1 in sparse, true);
});
