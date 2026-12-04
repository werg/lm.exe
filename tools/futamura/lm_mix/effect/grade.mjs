import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createHash} from 'node:crypto';
import path from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {isolated} from '../isolate.mjs';

const [directory, guest, candidate] = process.argv.slice(2);
const read = name => JSON.parse(fs.readFileSync(path.join(directory, name + '.json'), 'utf8'));
const digest = value => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const receipt = read('observed');

function score(artifact, subject, first = 0) {
  const definition = artifact.body?.find(node => node.op === 'define' && node.name === artifact.entry);
  assert.deepEqual(definition?.params.map(param => param.name), ['tape']);
  const inputs = subject.inputs.slice(first);
  const worlds = inputs.map(([input]) => ({'stdin.txt': input}));
  const observed = isolated(artifact, inputs.map(([, tape]) => [tape]), worlds);
  const cases = observed.map((actual, index) => {
    const expected = subject.expected[first + index];
    const returnMatches = actual.result === expected.result;
    const tapeMatches = isDeepStrictEqual(actual.arguments_after[0], expected.tape);
    const filesMatch = isDeepStrictEqual(actual.files, expected.files);
    const traceMatches = isDeepStrictEqual(actual.trace, [['read', 'stdin.txt'], ['write', 'stdout.txt']]);
    return {pass: returnMatches && tapeMatches && filesMatch && traceMatches,
      return_matches: returnMatches, tape_matches: tapeMatches, files_match: filesMatch, trace_matches: traceMatches};
  });
  return {artifact_sha256: digest(artifact), passed: cases.filter(row => row.pass).length, cases};
}

function verified(guest) {
  const target = read(guest + '-f3');
  assert.equal(digest(target), receipt.modules[guest + '-f3'].sha256);
  return target;
}

function controls(name, subject) {
  const target = verified(name);
  const substituted = structuredClone(target);
  const entry = substituted.body.find(node => node.op === 'define' && node.name === substituted.entry);
  const writes = entry.body.body.filter(node => node.value?.callee?.object?.name === 'effects' &&
                         node.value.callee.property.value === 'write');
  assert.equal(writes.length, 1);
  entry.body.body = entry.body.body.filter(node => node !== writes[0]);
  const wrongGuest = Object.keys(receipt.subjects).find(other => other !== name);
  const first = subject.teaching_cases;
  const report = {
    reference: score(target, subject),
    omitted_write: score(substituted, subject),
    hidden_reference: score(target, subject, first),
    hidden_wrong_binding: score(verified(wrongGuest), subject, first),
    hidden_omitted_write: score(substituted, subject, first),
  };
  assert.equal(report.reference.passed, subject.inputs.length);
  assert.equal(report.hidden_reference.passed, subject.inputs.length - first);
  assert.equal(report.omitted_write.passed, 0);
  assert.equal(report.hidden_wrong_binding.passed, 0);
  assert.equal(report.hidden_omitted_write.passed, 0);
  assert.ok(report.omitted_write.cases.every(row => row.return_matches && row.tape_matches));
  return report;
}

if (guest || candidate) {
  assert.ok(receipt.subjects[guest] && candidate, 'expected a registered guest and candidate path');
  const actual = JSON.parse(fs.readFileSync(candidate, 'utf8'));
  const subject = receipt.subjects[guest];
  const result = score(actual, subject, subject.teaching_cases);
  process.stdout.write(JSON.stringify(result));
  if (result.passed !== result.cases.length) process.exitCode = 1;
} else {
  const output = {};
  for (const [name, subject] of Object.entries(receipt.subjects)) output[name] = controls(name, subject);
  process.stdout.write(JSON.stringify(output));
}
