import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {apply, digest, encode} from './apply.mjs';

for (const [format, name] of [['host-js', 'host.js'], ['lm.pseudo/1', 'pseudocode.js']]) {
  const source = readFileSync(new URL(name, import.meta.url), 'utf8');
  test(`${format} covers precedence, numeric booleans and lazy branches after serialization`, () => {
    const artifact = encode(format, source);
    const reloaded = JSON.parse(JSON.stringify(artifact));
    assert.equal(digest(artifact), digest(reloaded));
    assert.deepEqual(apply(reloaded, [
      {expression: 'n % 10 == 1 && n % 100 != 11 ? 0 : n / 10 == 1 ? 1 : 2', counts: [1, 11, 12, 21], nplurals: 3},
      {expression: 'n && (1 / n > 0) ? 1 : 0', counts: [0, 1, 2], nplurals: 2},
      {expression: '0 ? 1 / 0 : 1 ? 2 : 1 / 0', counts: [0], nplurals: 3},
      {expression: 'n !', counts: [1], nplurals: 2},
    ]), [{indices: [0, 1, 1, 0]}, {indices: [0, 1, 0]}, {indices: [2]}, {error: 'interpreter_failed'}]);
  });
}

test('host interpreter cannot access Node or generate code', () => {
  const probes = [
    'module.exports = () => [process.pid]',
    'module.exports = () => [globalThis.constructor.constructor("return process")().pid]',
  ];
  for (const source of probes) {
    assert.deepEqual(apply(encode('host-js', source), [
      {expression: 'n', nplurals: 2, counts: [0]},
    ]), [{error: 'interpreter_failed'}]);
  }
});
