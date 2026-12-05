const Module = require('node:module');
const {isDeepStrictEqual} = require('node:util');
const original = require('./index.js');
const cases = [];
let suites = [];
let origin;
let title;

function record(method, fn) {
  function wrapped(...args) {
    const normalized = args.map(value => {
      if (value && typeof value.getHeader === 'function') {
        return {responseHeader: value.getHeader('content-type') ?? null};
      }
      return value;
    });
    cases.push({origin, title, suites, args: [method, ...normalized]});
    return fn(...args);
  }
  return wrapped;
}

const api = typeof original === 'function'
  ? record('range', original)
  : {parse: record('parse', original.parse), format: record('format', original.format)};
const load = Module._load;
Module._load = function (name, parent, ...args) {
  if (name === '..') return api;
  if (name === 'deep-equal') {
    // The pinned suite's assertions compare plain records, including null-prototype parameter bags.
    return (left, right) => isDeepStrictEqual(JSON.parse(JSON.stringify(left)), right);
  }
  return load.call(this, name, parent, ...args);
};
global.describe = (name, describe) => {
  const parent = suites;
  suites = [...suites, name];
  describe();
  suites = parent;
};
global.it = (name, test) => {
  title = name;
  test();
};

for (const name of process.argv.slice(2)) {
  origin = name;
  require('./' + name);
}
console.log(JSON.stringify(cases));
