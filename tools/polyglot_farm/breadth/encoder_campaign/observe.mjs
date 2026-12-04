import {createContext, runInContext} from 'node:vm';
import {instantiate} from '../lm_pseudo/core.mjs';

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const {artifact, programs} = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const results = [];

for (const args of programs) {
  try {
    let output;
    if (artifact.format === 'host-js') {
      const context = createContext({}, {codeGeneration: {strings: false, wasm: false}});
      const run = script => runInContext(script, context, {timeout: 200});
      run(`'use strict'; const module = {exports: null};\n${artifact.source}`);
      output = JSON.parse(run(`JSON.stringify(module.exports(...${JSON.stringify(args)}))`));
    } else {
      const execute = instantiate({entry: artifact.ir}, 'entry').exports;
      output = execute(...args);
    }
    const encoded = JSON.stringify(output);
    if (encoded.length > 24000) results.push({error: 'oversize_observation'});
    else results.push({value: JSON.parse(encoded)});
  } catch {
    results.push({error: 'interpreter_failed'});
  }
}

process.stdout.write(JSON.stringify(results));
