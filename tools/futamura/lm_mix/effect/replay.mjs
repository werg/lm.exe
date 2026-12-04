import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {compile} from '../../../lm_pseudo/core.mjs';
import {isolated} from '../isolate.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve(process.argv[2] ?? 'runs/lm-mix-effect');
const cache = path.resolve(process.argv[3] ?? 'runs/lm-mix-effect-sources');
const upstream = {
  emctague: {url: 'https://github.com/emctague/brainfuck-code', commit: '908553704f6fef8a23a6f1017005927946d491fe', notice: 'LICENSE'},
  pablojorge: {url: 'https://github.com/pablojorge/brainfuck', commit: '153924714ae5e569ec39dcf0c0a5b5ae33600cc6', notice: 'LICENSE.md'},
};
const sha = data => createHash('sha256').update(data).digest('hex');
fs.mkdirSync(out, {recursive: true});

function command(executable, args, {cwd, input} = {}) {
  const result = spawnSync(executable, args, {cwd, input, encoding: 'utf8', timeout: 45_000});
  if (result.status !== 0) throw new Error(result.stderr || String(result.error));
  return result.stdout;
}

function source(repo, file) {
  const {url, commit} = upstream[repo];
  const checkout = path.join(cache, repo);
  if (!fs.existsSync(path.join(checkout, '.git'))) {
    fs.mkdirSync(checkout, {recursive: true});
    command('git', ['init', '-q', checkout]);
  }
  if (spawnSync('git', ['-C', checkout, 'cat-file', '-e', commit + '^{commit}']).status !== 0) {
    command('git', ['-C', checkout, 'fetch', '-q', '--depth=1', url, commit]);
  }
  return command('git', ['-C', checkout, 'show', commit + ':' + file]);
}

function save(name, value) {
  const bytes = JSON.stringify(value);
  fs.writeFileSync(path.join(out, name + '.json'), bytes + '\n');
  return {bytes: Buffer.byteLength(bytes), sha256: sha(bytes)};
}

const originalSource = source('emctague', 'brainfuck.js');
const interpreterSource = originalSource.slice(0, originalSource.indexOf('\nconsole.log('));
assert.ok(interpreterSource.endsWith('}\n'));
const guestBody = interpreterSource.slice(interpreterSource.indexOf('function brainfuck('));
const port = guestBody
  .replace('function brainfuck(input, stdin)', 'function brainfuck(input, stdin, brackets, tape)')
  .replace(/  const data = new ByteList\(\);[^\n]*\n/, '')
  .replace(/  const brackets = matchBraces\(input, '\[', '\]'\);[^\n]*\n/, '')
  .replaceAll('data.get(', 'readTape(tape, ')
  .replaceAll('data.set(', 'writeTape(tape, ');
assert.ok(port !== guestBody && !/ByteList|matchBraces|data\./.test(port));
const adapter = `
function readTape(tape, index) { return tape[index] || 0; }
function writeTape(tape, index, value) { tape[index] = value % 256; }
${port}
function run(input, brackets, tape) {
  const stdin = effects.read('stdin.txt');
  const output = brainfuck(input, stdin, brackets, tape);
  effects.write('stdout.txt', output);
  return output;
}
module.exports = run;
`;
const interpreter = {...compile(adapter), entry: 'run'};
for (const node of interpreter.body) {
  if (node.op === 'define') {
    for (const param of node.params) if (param.name === 'tape' || param.name === 'stdin') param.dynamic = true;
  }
}
const mix = {...compile(fs.readFileSync(path.join(HERE, '../mix.js'), 'utf8')), entry: 'mix'};
for (const node of mix.body) {
  if (node.op === 'define') {
    for (const param of node.params) if (param.name === 'unfold') param.dynamic = true;
  }
}

const report = {upstream, interpreter: {path: 'brainfuck.js', sha256: sha(originalSource)},
                runtime: process.version, modules: {}, subjects: {}};
function specialize(name, mixer, args) {
  const [{result, elapsed_ms, calls}] = isolated(mixer, [args]);
  report.modules[name] = {...save(name, result), elapsed_ms, calls};
  return result;
}
function entryParams(module) {
  return module.body.find(node => node.op === 'define' && node.name === module.entry).params.map(p => p.name);
}
function native(program, tape, input, instrument) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'lm-mix-brainfuck-'));
  try {
    return JSON.parse(command(process.execPath, [path.join(HERE, 'native.cjs')], {
      cwd: directory, input: JSON.stringify({interpreter: interpreterSource, program, tape, input, instrument}),
    }));
  } finally {
    fs.rmSync(directory, {recursive: true, force: true});
  }
}

for (const [repo, value] of Object.entries(upstream)) {
  fs.writeFileSync(path.join(out, repo + '-LICENSE'), source(repo, value.notice));
}
save('mixer', mix);
save('interpreter', interpreter);
const f2 = specialize('f2-compiler', mix, [mix, {program: interpreter}]);
const generator = specialize('f3-generator', mix, [mix, {program: mix}]);
const f3 = specialize('f3-compiler', generator, [{program: interpreter}]);
assert.deepEqual(entryParams(f2), ['bindings']);
assert.deepEqual(entryParams(f3), ['bindings']);
assert.deepEqual(entryParams(generator), ['bindings']);
report.compilers_byte_identical = JSON.stringify(f2) === JSON.stringify(f3);

const subjects = {
  cat: {repo: 'emctague', guest: 'cat.bf', inputs: [
    ['The initial log entry\n', {}], ['', {}], ['A\u0000B', {7: 42}], ['café\n', {1: 19}],
    ['A second line\nwith tabs\t', {5: 99}], ['Ω\r\n', {0: 2, 4: 31}],
  ]},
  '666': {repo: 'pablojorge', guest: 'programs/666.bf', inputs: [
    ['', {}], ['unused', {1: 1}], ['ignored', {0: 2}], ['\n', {0: 1, 1: 3, 5: 31}],
    ['hidden file', {0: 3, 1: 2, 2: 99}], ['café', {0: 0, 7: 44}],
  ]},
};
for (const [name, {repo, guest, inputs}] of Object.entries(subjects)) {
  const program = source(repo, guest);
  const brackets = native(program, {}, '', false);
  const bindings = {input: program, brackets};
  const bindingArtifact = save(name + '-bindings', bindings);
  const targets = {
    f1: specialize(name + '-f1', mix, [interpreter, bindings]),
    f2: specialize(name + '-f2', f2, [bindings]),
    f3: specialize(name + '-f3', f3, [bindings]),
  };
  assert.throws(() => isolated(mix, [[interpreter, {...bindings, tape: {}}]]), /cannot statically bind runtime parameter/);
  assert.throws(() => isolated(f2, [[{...bindings, tape: {}}]]), /cannot statically bind runtime parameter/);
  assert.throws(() => isolated(f3, [[{...bindings, tape: {}}]]), /cannot statically bind runtime parameter/);
  assert.throws(() => isolated(targets.f1, [[{}]]), /filesystem effect during specialization/);

  const expected = inputs.map(([text, tape]) => native(program, tape, text, true));
  const worlds = inputs.map(([text]) => ({'stdin.txt': text}));
  function verify(module, args, tapeIndex) {
    return isolated(module, args, worlds).map((actual, index) => {
      const {result, elapsed_ms, calls, arguments_after, files, trace} = actual;
      assert.deepEqual({result, files, tape: arguments_after[tapeIndex]}, expected[index]);
      assert.deepEqual(trace, [['read', 'stdin.txt'], ['write', 'stdout.txt']]);
      return {elapsed_ms, calls};
    });
  }
  const generic = verify(interpreter, inputs.map(([, tape]) => [program, brackets, tape]), 2);
  const routes = {};
  for (const [route, target] of Object.entries(targets)) {
    assert.deepEqual(entryParams(target), ['tape']);
    routes[route] = verify(target, inputs.map(([, tape]) => [tape]), 0);
  }
  const wrong = structuredClone(targets.f1);
  const entry = wrong.body.find(node => node.op === 'define' && node.name === wrong.entry);
  const writeIndex = entry.body.body.findIndex(
    statement => statement.value?.callee?.object?.name === 'effects' &&
                 statement.value.callee.property.value === 'write'
  );
  assert.ok(writeIndex >= 0);
  entry.body.body.splice(writeIndex, 1);
  const wrongResults = isolated(wrong, inputs.map(([, tape]) => [tape]), worlds);
  for (const [index, result] of wrongResults.entries()) {
    assert.equal(result.result, expected[index].result);
    assert.deepEqual(result.arguments_after[0], expected[index].tape);
    assert.ok(!Object.hasOwn(result.files, 'stdout.txt'));
  }
  report.subjects[name] = {repo, guest, source_sha256: sha(program), bindings: bindingArtifact, generic, routes, teaching_cases: 4, inputs, expected,
    targets_byte_identical: new Set(Object.values(targets).map(value => JSON.stringify(value))).size === 1,
    omitted_write_rejected: wrongResults.length, early_io_rejected: true, static_tape_rejected_routes: 3};
}
fs.writeFileSync(path.join(out, 'observed.json'), JSON.stringify(report, null, 2) + '\n');
