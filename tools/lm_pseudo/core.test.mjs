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

test('bitwise, power, instance, void, and strict/sloppy member deletion', () => {
  const lower = source => instantiate({entry: JSON.parse(JSON.stringify(compile(source)))}, 'entry').exports;
  const ops = lower('module.exports = (x, y) => [~x, x & y, x | y, x ^ y, x << y, x >> y, x >>> y, x ** y, [] instanceof Array];');
  assert.deepEqual(ops(-4, 2), [3, 0, -2, -2, -16, -1, 1073741823, 16, true]);
  const erase = lower('module.exports = function(o, key) { return [void (o.touched = true), delete o[key]]; };');
  const obj = Object.defineProperty({x: 1}, 'y', {value: 2});
  assert.deepEqual(erase(obj, 'x'), [undefined, true]);
  assert.deepEqual(erase(obj, 'y'), [undefined, false]);
  assert.equal(obj.touched, true);
  assert.throws(lower('module.exports = () => { "use strict"; return delete "str"[0]; };'), TypeError);
});

test('for-in preserves ordered inherited names, removal, lexical closures, and assignment targets', () => {
  const lower = source => instantiate({entry: JSON.parse(JSON.stringify(compile(source)))}, 'entry').exports;
  const keys = lower('module.exports = function(o) { var result = []; for (const key in o) { result.push(() => key); delete o.remove; } return result; };');
  const object = Object.assign(Object.create({inherited: true}), {2: 'two', 1: 'one', remove: 'omit'});
  assert.deepEqual(keys(object).map(fn => fn()), ['1', '2', 'inherited']);
  const target = lower('module.exports = function(o) { var target = {}; for (target.key in o) return target.key; };');
  assert.equal(target({first: 1}), 'first');
  assert.equal(target(null), undefined);
  const hoisted = lower('module.exports = function(o) { for (var k in o) continue; return k; };');
  assert.equal(hoisted({a: true, b: true}), 'b');
  assert.equal(hoisted({}), undefined);
  assert.throws(lower('module.exports = function() { const n = {}; for (const n in n) break; };'), ReferenceError);
});

test('array spread preserves iterator order, materializes sparse input and leaves elisions absent', () => {
  const source = 'module.exports = function(a,b) { return [, ...a, ...b, , 7]; }';
  const module = compile(source);
  const fn = instantiate({entry: module}, 'entry').exports;
  const sparse = [, 1];
  assert.deepEqual(fn(sparse, '😀a'), [, undefined, 1, '😀', 'a', , 7]);
  assert.throws(() => fn(null, []), TypeError);
});
