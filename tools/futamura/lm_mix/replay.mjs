import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {compile} from '../../lm_pseudo/core.mjs';
import {lowerInterpreter} from './scheme.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');
const COGEN = '8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf';
const testSubjects = {factor: 'prime?', power: 'power', kmp: 'search'};
const runDir = path.resolve(process.argv[2] ?? 'runs/lm-mix');
const cogen = path.resolve(process.argv[3] ?? 'runs/transform-sources/cogen');
const sha = body => createHash('sha256').update(body).digest('hex');
fs.mkdirSync(runDir, {recursive: true});

function command(exe, args, input, cwd) {
  const child = spawnSync(exe, args, {input, cwd, encoding: 'utf8', timeout: 45_000, maxBuffer: 8 * 1024 * 1024});
  if (child.status !== 0) throw new Error(child.stderr || String(child.error ?? 'subprocess failed'));
  return child.stdout;
}
if (!fs.existsSync(cogen)) {
  fs.mkdirSync(cogen, {recursive: true});
  command('git', ['init', '-q', cogen]);
}
if (spawnSync('git', ['-C', cogen, 'cat-file', '-e', COGEN + '^{commit}']).status !== 0) {
  command('git', ['-C', cogen, 'fetch', '--depth=1', 'https://github.com/darius/cogen.git', COGEN]);
}
const pinned = name => command('git', ['-C', cogen, 'show', COGEN + ':' + name]);
const read = raw => JSON.parse(command('racket', [path.resolve(HERE, '../cross_ir/read-residual.rkt')], raw));
const record = (file, value) => fs.writeFileSync(path.join(runDir, file), JSON.stringify(value, null, 2) + '\n');

function digestModule(name, module) {
  const raw = JSON.stringify(module);
  fs.writeFileSync(path.join(runDir, name + '.ir.json'), raw + '\n');
  return {bytes: Buffer.byteLength(raw), sha256: sha(raw), definitions: module.body.filter(node => node.op === 'define').length};
}

function exportedParameters(module) {
  const definition = module.body.find(node => node.op === 'define' && node.name === module.entry);
  if (!definition) throw new Error('module does not have the recorded entry: ' + module.entry);
  return definition.params.map(param => param.name);
}

function largestData(node) {
  if (node === null || typeof node !== 'object') return 0;
  if (node.op === 'jsonData') return Buffer.byteLength(node.json);
  return Math.max(0, ...Object.values(node).map(largestData));
}

function isolated(module, cases) {
  const mounts = [
    '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--cap-drop', 'ALL',
    '--ro-bind', fs.realpathSync(process.execPath), '/bin/node', '--dev', '/dev', '--proc', '/proc',
    '--size', '16777216', '--tmpfs', '/tmp', '--setenv', 'TZ', 'UTC', '--setenv', 'LANG', 'C.UTF-8',
  ];
  for (const directory of ['/lib', '/lib64', '/usr/share/nodejs']) {
    if (fs.existsSync(directory)) mounts.push('--ro-bind', directory, directory);
  }
  mounts.push(
    '--ro-bind', path.join(ROOT, 'node_modules/acorn'), '/app/node_modules/acorn',
    '--ro-bind', path.join(ROOT, 'tools/lm_pseudo/core.mjs'), '/app/tools/lm_pseudo/core.mjs',
    '--ro-bind', path.join(HERE, 'stage-worker.mjs'), '/app/tools/futamura/lm_mix/stage-worker.mjs',
  );
  return JSON.parse(command('/usr/bin/bwrap', [...mounts, '--chdir', '/tmp', '--', '/bin/node',
    '--no-global-search-paths', '--max-old-space-size=256', '/app/tools/futamura/lm_mix/stage-worker.mjs'],
    JSON.stringify({module, cases})));
}

function translateArgs(value) {
  if (Array.isArray(value)) return value.map(translateArgs);
  return typeof value === 'string' ? {symbol: value} : value;
}

function scheme(value) {
  if (Array.isArray(value)) return '(' + value.map(scheme).join(' ') + ')';
  if (Number.isSafeInteger(value)) return String(value);
  if (typeof value === 'string' && /^[a-zA-Z0-9?_-]+$/.test(value)) return value;
  throw new Error('value outside the native fixture ABI');
}

function nativeCases(subject, name, source, interpreterSource) {
  const additional = {
    factor: [[1], [49], [97], [121], [223]],
    power: [[-3, 5], [0, 0], [1, 32], [7, 6], [2, 35]],
    kmp: [[['p'], []], [['a', 'a', 'b'], ['a', 'a', 'a', 'b']],
          [['a', 'b', 'a'], ['c', 'a', 'b', 'b']], [['r', 's'], ['q', 'r', 's']],
          [['a', 'b', 'a', 'b'], ['b', 'a', 'b', 'a', 'b']]],
  }[subject];
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'lm-mix-native-'));
  try {
    fs.writeFileSync(path.join(work, 'tests.scm'), pinned('test.scm'));
    fs.writeFileSync(path.join(work, 'terp.scm'), interpreterSource);
    fs.writeFileSync(path.join(work, 'guest.scm'), source);
    const pinnedCases = JSON.parse(command('racket', [
      path.join(HERE, '../cross_cogen/read_cases.rkt'), 'tests.scm', 'programs/' + subject + '.scm',
    ], undefined, work));
    const inputs = [...pinnedCases.map(test => test.args), ...additional];
    const [expected] = read(command('racket', ['-I', 'r5rs', '-f', path.join(HERE, 'native.scm')],
      scheme(name) + '\n' + scheme(inputs) + '\n', work));
    if (expected.length !== inputs.length ||
        pinnedCases.some((test, index) => test.expected !== expected[index])) {
      throw new Error('pinned program disagrees with upstream observations: ' + subject);
    }
    return inputs.map((args, index) => ({args, expected: expected[index]}));
  } finally {
    fs.rmSync(work, {recursive: true, force: true});
  }
}

const interpreterSource = pinned('terp.scm');
const interpreter = lowerInterpreter(read(interpreterSource));
const mix = {...compile(fs.readFileSync(path.join(HERE, 'mix.js'), 'utf8')), entry: 'mix'};
for (const node of mix.body) {
  if (node.op === 'define') {
    for (const param of node.params) {
      if (param.name === 'unfold') param.dynamic = true;
    }
  }
}
const sources = {interpreter: digestModule('interpreter', interpreter), mix: digestModule('mix', mix)};
const report = {upstream: 'https://github.com/darius/cogen', commit: COGEN, sources, stages: {}, subjects: {},
                runtime: process.version, native: command('racket', ['--version']).trim(),
                core_sha256: sha(fs.readFileSync(path.join(ROOT, 'tools/lm_pseudo/core.mjs'))),
                protocol: 'fresh-bwrap-module-and-arguments-only'};
function specialize(name, mixer, args) {
  const [{result, ...timing}] = isolated(mixer, [args]);
  report.stages[name] = {...digestModule(name, result), ...timing,
                         exports: exportedParameters(result), largest_data_literal_bytes: largestData(result)};
  return result;
}

const routes = Object.create(null);
routes.f2 = specialize('f2-compiler', mix, [mix, {program: interpreter}]);
const generator = specialize('f3-generator', mix, [mix, {program: mix}]);
routes.f3 = specialize('f3-compiler', generator, [{program: interpreter}]);
report.compilers_byte_identical = JSON.stringify(routes.f2) === JSON.stringify(routes.f3);
for (const stage of [routes.f2, routes.f3, generator]) {
  if (JSON.stringify(exportedParameters(stage)) !== '["bindings"]') {
    throw new Error('compiler or generator retained the bound program parameter');
  }
}
function verifySubject(subject, name) {
  const source = pinned('programs/' + subject + '.scm');
  const definitions = read(source);
  const bindings = {defs: definitions, name: {symbol: name}};
  const targets = {
    f1: specialize(subject + '-f1', mix, [interpreter, bindings]),
  };
  for (const [route, compiler] of Object.entries(routes)) {
    targets[route] = specialize(subject + '-' + route, compiler, [bindings]);
  }
  const cases = nativeCases(subject, name, source, interpreterSource);
  const inputs = cases.map(test => [translateArgs(test.args)]);
  const baseline = isolated(interpreter, inputs.map(([args]) => [definitions, bindings.name, args])).map((generic, index) => {
    const test = cases[index];
    if (generic.result !== test.expected) throw new Error('interpreter port disagrees with native: ' + subject);
    return generic.calls;
  });
  const result = {status: 'verified', cases: cases.length, genericCalls: baseline, routes: {}, guest_sha256: sha(source),
                  case_receipt_sha256: sha(JSON.stringify(cases)),
                  targets_byte_identical: new Set(Object.values(targets).map(x => JSON.stringify(x))).size === 1};
  for (const [route, target] of Object.entries(targets)) {
    if (JSON.stringify(exportedParameters(target)) !== '["args"]' ||
        largestData(target) >= Buffer.byteLength(source)) {
      throw new Error('target retained a static program binding: ' + subject + ' ' + route);
    }
    const calls = isolated(target, inputs).map((observed, index) => {
      const test = cases[index];
      if (observed.result !== test.expected) throw new Error('residual disagrees with native: ' + subject + ' ' + route);
      return observed.calls;
    });
    result.routes[route] = {passed: cases.length, calls};
  }
  if (subject === 'power') {
    const wrongGuest = specialize('wrong-entry-control', routes.f3, [{defs: definitions, name: {symbol: 'square'}}]);
    const observations = isolated(wrongGuest, inputs);
    const failures = observations.filter((item, index) => item.result !== cases[index].expected).length;
    if (!failures) throw new Error('wrong guest residual was accepted');
    report.wrong_entry = {compiled: 'square', requested: 'power', rejected: failures, total: cases.length};
  }
  return result;
}

for (const [subject, name] of Object.entries(testSubjects)) {
  try {
    report.subjects[subject] = verifySubject(subject, name);
  } catch (error) {
    report.subjects[subject] = {status: 'failed', error: String(error)};
  }
  record('report.json', report);
}
console.log(JSON.stringify(Object.fromEntries(
  Object.entries(report.subjects).map(([name, item]) => [name, item.error ?? item.status]),
)));
if (Object.values(report.subjects).some(item => item.status !== 'verified')) process.exitCode = 1;
