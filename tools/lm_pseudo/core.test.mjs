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

test('classic for loops preserve lexical bindings across initializer, body, continue and update', () => {
  const lower = source => instantiate({entry: compile(source)}, 'entry').exports;
  const captures = lower(`module.exports = () => {
    const saved = [];
    for (let i = 0, first = () => i; i < 3; i++) {
      saved.push(first, () => i);
      if (i === 1) continue;
    }
    return saved.map(fn => fn());
  };`);
  assert.deepEqual(captures(), [0, 0, 0, 1, 0, 2]);
  assert.throws(lower('module.exports = () => { const i = 2; for (let i = i;;) return i; };'), ReferenceError);
  assert.throws(lower('module.exports = () => { for (const i = 0; i < 1; i++) continue; };'), TypeError);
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

test('large literal tables remain data with fresh mutable objects and exact JSON values', () => {
  const values = Array.from({length: 36}, (_, i) => ({name: 'id' + i, keys: ['ä', 0, true, null]}));
  const source = 'module.exports = () => ' + JSON.stringify(values);
  const legacy = compile(source);
  const module = compile(source, {compactData: true});
  assert.ok(!JSON.stringify(legacy).includes('"op":"jsonData"'));
  assert.deepEqual(instantiate({entry: legacy}, 'entry').exports(), values);
  assert.ok(JSON.stringify(module).includes('"op":"jsonData"'));
  const load = instantiate({entry: module}, 'entry').exports;
  const first = load();
  first[0].keys[0] = 'changed';
  assert.deepEqual(load(), values);
  const sparse = compile('module.exports = () => [,' + Array(34).fill('1').join(',') + ']', {compactData: true});
  assert.ok(!JSON.stringify(sparse).includes('"op":"jsonData"'));
  assert.ok(!(0 in instantiate({entry:sparse}, 'entry').exports()));
  const computed = compile('module.exports = x => [' + Array(33).fill('1').join(',') + ', x]', {compactData: true});
  assert.equal(instantiate({entry:computed}, 'entry').exports(9).at(-1), 9);
});

test('switch shares clause scope, delays tests, falls through and propagates continue', () => {
  const lower = source => instantiate({entry: compile(source)}, 'entry').exports;
  const dispatch = lower(`module.exports = xs => {
    const found = [];
    for (const x of xs) {
      switch (x) {
        case (found.push('a'), 1): found.push('one'); break;
        default: found.push('default');
        case (found.push('b'), 2): found.push('two'); continue;
      }
      found.push('end');
    }
    return found;
  };`);
  assert.deepEqual(dispatch([1, 2, 0]), ['a','one','end','a','b','two','a','b','default','two']);
  assert.throws(lower('module.exports = () => { const x = 1; switch (1) { case x: break; case 2: let x; } };'), ReferenceError);
  assert.equal(lower('module.exports = () => { switch (0) { case 1: var skipped = 1; } return skipped; };')(), undefined);
});

test('post-test loops and compound assignments preserve evaluation order and skipped RHS effects', () => {
  const source = `module.exports = (n) => {
    let calls = 0, i = 0; const box = {x: 2};
    do { ; if (++i === 2) continue; box[(calls++, 'x')] *= i; } while (i < n);
    box.x ||= ++calls;
    box.absent ??= ++calls;
    return [box.x, box.absent, calls];
  };`;
  const fn = instantiate({entry: compile(source)}, 'entry').exports;
  assert.deepEqual(fn(0), [2, 2, 2]);
  assert.deepEqual(fn(3), [6, 3, 3]);
});
