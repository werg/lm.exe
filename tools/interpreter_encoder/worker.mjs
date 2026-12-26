import {createContext, runInContext} from 'node:vm';
import {instantiate} from '../lm_pseudo/core.mjs';

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const {artifact, program} = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const generic = program.mode === 'semantic-json';
const {expression, counts, nplurals} = program;
const args = generic ? program.args : [expression, counts, nplurals];
let result;
try {
  let output;
  if (artifact.format === 'host-js') {
    const context = createContext({}, {codeGeneration: {strings: false, wasm: false}});
    const run = source => runInContext(source, context, {timeout: 100});
    run(`'use strict'; const module = {exports: null};\n${artifact.source}`);
    output = JSON.parse(run(`JSON.stringify(module.exports(...${JSON.stringify(args)}))`));
  } else if (artifact.format === 'lm.pseudo/1') {
    const applyPseudo = instantiate({entry: artifact.ir}, 'entry').exports;
    output = applyPseudo(...args);
  } else {
    throw new Error('unknown interpreter format');
  }
  if (generic) {
    result = {value: JSON.parse(JSON.stringify(output))};
  } else {
    if (!Array.isArray(output) || output.length !== counts.length) throw new Error('invalid output size');
    const indices = [];
    for (let i = 0; i < counts.length; i++) {
      const index = output[i];
      if (!Number.isInteger(index) || index < 0 || index >= nplurals) throw new Error('invalid index');
      indices.push(index);
    }
    result = {indices};
  }
} catch (err) {
  result = {error: 'interpreter_failed', detail: String(err?.message || err).slice(0, 240)};
}
process.stdout.write(JSON.stringify(result));
