import {test} from 'node:test';
import assert from 'node:assert/strict';
import {instantiate} from '../lm_pseudo/core.mjs';
import {lowerPlural, emitC} from './plural.mjs';

test('integer predicates preserve gettext truth values and conditional association', () => {
  const predicate = instantiate({entry: lowerPlural('n ? n && 3 : 7 || 4')}, 'entry').exports;
  assert.equal(predicate(0), 1);
  assert.equal(predicate(2), 1);
  const index = instantiate({entry: lowerPlural('n == 0 ? 1 : n == 1 ? 2 : 3')}, 'entry').exports;
  assert.deepEqual([0,1,2].map(n => index(n)), [1,2,3]);
});
test('decline inputs outside the qualified arithmetic and module profile', () => {
  for (const source of ['n / 3', 'n % 0', 'x', 'n % n', 'n + 1']) {
    assert.throws(() => lowerPlural(source));
  }
  const ir = lowerPlural('n');
  ir.body.push(ir.body[0]);
  assert.throws(() => emitC(ir));
  const unknown = lowerPlural('n');
  unknown.body[0].value.value.body.body[0].value.name = 'unrecognized';
  assert.throws(() => emitC(unknown));
});
