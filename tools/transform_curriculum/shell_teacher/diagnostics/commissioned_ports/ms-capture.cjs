const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ms = require('./index.js');
const cases = [];
let suite;
let title;

function record(...args) {
  // JSON encodes non-finite numbers and undefined as null in an array.
  // Keep the original calls for assertions and deduplicate JSON inputs later.
  cases.push({title, suite, args});
  return ms(...args);
}

const expect = value => ({to: {
  be: expected => assert.strictEqual(value, expected),
  throwError: () => assert.throws(value),
  not: {throwError: () => assert.doesNotThrow(value)},
}});
const context = {
  ms: record,
  expect,
  describe(name, fn) {
    suite = name;
    fn();
  },
  it(name, fn) {
    title = name;
    fn();
  },
};
vm.runInNewContext(fs.readFileSync('tests.js', 'utf8'), context, {filename: 'tests.js'});
console.log(JSON.stringify(cases));
