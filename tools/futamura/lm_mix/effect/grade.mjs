import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {isolated} from '../isolate.mjs';

const directory = process.argv[2];
const read = name => JSON.parse(fs.readFileSync(path.join(directory, name + '.json'), 'utf8'));
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const receipt = read('observed');
const output = {};
for (const [name, subject] of Object.entries(receipt.subjects)) {
  const target = read(name + '-f3');
  assert.equal(digest(target), receipt.modules[name + '-f3'].sha256);
  const substituted = structuredClone(target);
  const entry = substituted.body.find(node => node.op === 'define' && node.name === substituted.entry);
  const writes = entry.body.body.filter(node => node.value?.callee?.object?.name === 'effects' &&
                         node.value.callee.property.value === 'write');
  assert.equal(writes.length, 1);
  entry.body.body = entry.body.body.filter(node => node !== writes[0]);
  const worlds = subject.inputs.map(([input]) => ({'stdin.txt': input}));
  function score(artifact) {
    const rows = isolated(artifact, subject.inputs.map(([, tape]) => [tape]), worlds).map((actual, index) => {
      const expected = subject.expected[index];
      const returnMatches = actual.result === expected.result;
      const tapeMatches = JSON.stringify(actual.arguments_after[0]) === JSON.stringify(expected.tape);
      const filesMatch = JSON.stringify(actual.files) === JSON.stringify(expected.files);
      const traceMatches = JSON.stringify(actual.trace) === JSON.stringify([['read', 'stdin.txt'], ['write', 'stdout.txt']]);
      return {pass: returnMatches && tapeMatches && filesMatch && traceMatches,
        return_matches: returnMatches, tape_matches: tapeMatches, files_match: filesMatch,
        trace_matches: traceMatches};
    });
    return {artifact_sha256: digest(artifact), passed: rows.filter(row => row.pass).length, cases: rows};
  }
  output[name] = {reference: score(target), omitted_write: score(substituted)};
  assert.equal(output[name].reference.passed, subject.inputs.length);
  assert.equal(output[name].omitted_write.passed, 0);
  assert.ok(output[name].omitted_write.cases.every(row => row.return_matches && row.tape_matches));
}
process.stdout.write(JSON.stringify(output));
