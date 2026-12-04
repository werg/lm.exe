import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {isolated} from './isolate.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const FROZEN = 'ee5ef7efcb7419fe3fd131003f8d03801f846ae7ab7a9249fe81a050e3163291';
const TWILIO = 'https://github.com/twilio/twilio-oai';
const CURRENT = '67eef840d6932e4cb5f6f43db59cda2bbfcd82bf';
const PRIOR = '1e8e397de6ca2e7ac3a8340a28bf66e80283c603';
const API = 'spec/json/twilio_api_v2010.json';
const DOCUMENTS = [
  [CURRENT, API, '8f8e40c6f0e3c9bda98cacb0610316ac2f86ceb5ef4cb68486bb2f6c99e37f3b'],
  [PRIOR, API, '2e781b68befdf4b01986dd6ba73243dfcbe017919d7ad0a1e2134b29047e42e0'],
  [CURRENT, 'spec/json/twilio_video_v1.json', '93c3ab1fe4fe3dbdb5152207b0b62be2a0f3163e61378bbd0e303e1de1217fd4'],
];
const REFS = {
  recording: ['#/components/schemas/recording_enum_source', 'api.v2010.account.recording', 'source'],
  message: ['#/components/schemas/message_enum_direction', 'api.v2010.account.message', 'direction'],
};
const sha = body => createHash('sha256').update(body).digest('hex');
const out = path.resolve(process.argv[2] ?? 'runs/lm-mix-pointer');
const cache = path.resolve(process.argv[3] ?? 'tmp/grand-pointer');
fs.mkdirSync(out, {recursive: true});
fs.mkdirSync(cache, {recursive: true});
function command(exe, args, input) {
  const child = spawnSync(exe, args, {input, encoding: 'utf8', timeout: 45_000, maxBuffer: 8 * 1024 * 1024});
  if (child.status !== 0) throw new Error(child.stderr || String(child.error ?? 'subprocess failed'));
  return child.stdout;
}

// Lift only the verified sampled module's three function bindings. The walker
// captures one immutable value and receives that value explicitly after lifting.
const get = name => ({op: 'get', name});
function liftCalls(node) {
  if (node === null || typeof node !== 'object') return node;
  if (Array.isArray(node)) return node.map(liftCalls);
  if (node.op === 'call' && node.callee.op === 'get' && node.callee.name === 'walk') {
    return {...node, args: [get('parts'), ...node.args.map(liftCalls)]};
  }
  return Object.fromEntries(Object.entries(node).map(([key, value]) => [key, liftCalls(value)]));
}
function definition(node, expected) {
  if (node.op !== 'declare' || node.kind !== 'const' || node.bindings.length !== 1 ||
      node.bindings[0].binding.name !== expected || node.bindings[0].value.op !== 'function') {
    throw new Error('unexpected sampled function binder: ' + expected);
  }
  const fn = node.bindings[0].value;
  return {...fn, params: [...fn.params], op: 'define', name: expected};
}
function closureConvert(original) {
  const [decode, resolve, exported] = original.body;
  const entry = definition(resolve, 'resolve');
  const [parts, walk, finish] = entry.body.body;
  if (parts.bindings[0].binding.name !== 'parts' || finish.op !== 'return' ||
      original.body.length !== 3 || entry.body.body.length !== 3 || exported.value.value.name !== 'resolve') {
    throw new Error('unexpected layout of the frozen interpreter');
  }
  const lifted = definition(walk, 'walk');
  lifted.params.unshift({name: 'parts'});
  lifted.body = liftCalls(lifted.body);
  const immutable = {...parts, bindings: [{...parts.bindings[0], binding: {name: 'parts', immutable: true}}]};
  entry.body = {...entry.body, body: [immutable, liftCalls(finish)]};
  return {...original, entry: 'resolve', body: [definition(decode, 'decode'), lifted, entry, exported]};
}

const sampled = fs.readFileSync(path.join(HERE, 'evidence/pointer-sampled.ir.json'), 'utf8');
if (sha(sampled) !== FROZEN) throw new Error('sampled interpreter does not match the recorded encoder artifact');
const original = JSON.parse(sampled);
const normalized = closureConvert(original);
const receipt = JSON.parse(fs.readFileSync(path.join(HERE, 'evidence/observed.json'), 'utf8'));
function restore(name, expected) {
  const raw = command('tar', ['-xOJf', path.join(HERE, 'evidence/artifacts.tar.xz'), name + '.ir.json']).trimEnd();
  if (sha(raw) !== expected) throw new Error('frozen stage hash changed: ' + name);
  return JSON.parse(raw);
}
const mixer = restore('mix', receipt.sources.mix.sha256);
const generator = restore('f3-generator', receipt.stages['f3-generator'].sha256);
const stages = {};
function save(name, module) {
  const text = JSON.stringify(module);
  fs.writeFileSync(path.join(out, name + '.ir.json'), text + '\n');
  stages[name] = {sha256: sha(text), bytes: Buffer.byteLength(text)};
}
function stage(name, executor, args) {
  const [{result, calls}] = isolated(executor, [args]);
  save(name, result);
  stages[name].calls = calls;
  return result;
}
save('pointer-lifted', normalized);
const direct = stage('f2-compiler', mixer, [mixer, {program: normalized}]);
const derived = stage('f3-compiler', generator, [{program: normalized}]);

const report = {source: TWILIO, sampled_ir_sha256: FROZEN, stages, subjects: {},
                frozen_generator_sha256: receipt.stages['f3-generator'].sha256,
                sampler: {model: 'thinkingmachines/Inkling-2-Mini:peft:65536:free',
                          checkpoint: 'tinker://93e45dbb-f195-52d8-81b2-8c05aa1c39b0:train:0/sampler_weights/stage17b-rl-final-000010',
                          prompt_sha256: '2b32c5ce503dd8babaaf888452a2a4a80265bb7c8d6392b8cd6ffcfd74adfea2'},
                documents: DOCUMENTS.map(([revision, path, sha256]) => ({revision, path, sha256})),
                compilers_byte_identical: stages['f2-compiler'].sha256 === stages['f3-compiler'].sha256};
const documentInputs = [];
for (const [revision, source, expected] of DOCUMENTS) {
  const file = path.join(cache, revision + '-' + path.basename(source));
  if (!fs.existsSync(file)) {
    const raw = command('curl', ['-fLsS', '--max-time', '30',
      'https://raw.githubusercontent.com/twilio/twilio-oai/' + revision + '/' + source]);
    if (sha(raw) !== expected) throw new Error('Twilio download digest changed: ' + source);
    fs.writeFileSync(file, raw);
  }
  const raw = fs.readFileSync(file, 'utf8');
  if (sha(raw) !== expected) throw new Error('Twilio cache digest changed: ' + file);
  documentInputs.push(JSON.parse(raw));
}
const observe = record => Object.hasOwn(record, 'result') ? {value: record.result} : {missing: true};
function canonical(value) {
  if (Array.isArray(value)) return value.map(canonical);
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
  }
  return value;
}
const stringify = value => JSON.stringify(canonical(value));
let wrongTarget;

for (const [name, [reference, schema, property]] of Object.entries(REFS)) {
  if (documentInputs[0].components.schemas[schema].properties[property].$ref !== reference) {
    throw new Error('static guest reference differs from upstream schema');
  }
  const bindings = {reference};
  const targets = {
    f1: stage(name + '-f1', mixer, [normalized, bindings]),
    f2: stage(name + '-f2', direct, [bindings]),
    f3: stage(name + '-f3', derived, [bindings]),
  };
  const observations = {};
  const tokens = reference.slice(2).split('/');
  const expected = documentInputs.map(document => JSON.parse(command('jq', ['-c', '--argjson', 'tokens',
    JSON.stringify(tokens), `reduce $tokens[] as $key ({value:.};
      if has("value") and (.value | type) == "object" and (.value | has($key))
      then {value:.value[$key]} else {missing:true} end)`], JSON.stringify(document))));
  const genericArgs = documentInputs.map(document => [reference, document]);
  const rawResults = isolated(original, genericArgs);
  const converted = isolated(normalized, genericArgs);
  for (const [route, actual] of Object.entries({
    original: rawResults, converted,
    ...Object.fromEntries(Object.entries(targets).map(([route, target]) =>
      [route, isolated(target, documentInputs.map(document => [document]))])),
  })) {
    if (stringify(actual.map(observe)) !== stringify(expected)) throw new Error(name + ': native mismatch ' + route);
    observations[route] = {passed: actual.length, calls: actual.map(row => row.calls)};
  }
  for (const target of Object.values(targets)) {
    const exported = target.body.find(node => node.op === 'define' && node.name === target.entry);
    if (JSON.stringify(exported.params.map(param => param.name)) !== '["document"]') {
      throw new Error('target still receives reference');
    }
    const executable = JSON.stringify(target);
    if (executable.includes(reference) || executable.includes('"value":"map"')) {
      throw new Error('target still carries reference parsing or full reference');
    }
  }
  report.subjects[name] = {reference, input_documents: expected.length, observations,
                           targets_byte_identical: new Set(['f1', 'f2', 'f3'].map(route => stages[name + '-' + route].sha256)).size === 1};
  if (name === 'recording') wrongTarget = targets.f3;
  if (name === 'message') {
    const actual = isolated(wrongTarget, documentInputs.map(document => [document])).map(observe);
    const mismatches = actual.filter((value, index) => stringify(value) !== stringify(expected[index])).length;
    if (!mismatches) throw new Error('wrong Twilio reference target was accepted');
    report.wrong_static_reference = {compiled: 'recording', requested: 'message', mismatches, total: actual.length};
  }
}
fs.writeFileSync(path.join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify(report.subjects));
