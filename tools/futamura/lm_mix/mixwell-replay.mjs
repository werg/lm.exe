import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {compile} from '../../lm_pseudo/core.mjs';
import {isolated} from './isolate.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PIN = '44ac2d70fbb1367bb6029d1267a7adc282b5415a';
const dir = path.resolve(process.argv[2] ?? 'runs/lm-mix-mixwell');
const sim = path.resolve(process.argv[3] ?? 'runs/futamura-similix-verified/upstream');
const sha = body => createHash('sha256').update(body).digest('hex');
fs.mkdirSync(dir, {recursive: true});

function command(exe, args, input, cwd) {
  const child = spawnSync(exe, args, {input, cwd, encoding: 'utf8', timeout: 45_000, maxBuffer: 8 * 1024 * 1024});
  if (child.status !== 0) throw new Error(child.stderr || String(child.error ?? 'subprocess failed'));
  return child.stdout;
}
if (!fs.existsSync(sim)) {
  fs.mkdirSync(sim, {recursive: true});
  command('git', ['init', '-q', sim]);
}
if (spawnSync('git', ['-C', sim, 'cat-file', '-e', PIN + '^{commit}']).status !== 0) {
  command('git', ['-C', sim, 'fetch', '--depth=1', 'https://github.com/shih-liang/Similix.git', PIN]);
}
const pinned = name => command('git', ['-C', sim, 'show', PIN + ':' + name]);
const read = raw => JSON.parse(command('racket', [path.resolve(HERE, '../cross_ir/read-residual.rkt')], raw));
const receipt = JSON.parse(fs.readFileSync(path.join(HERE, 'evidence/observed.json'), 'utf8'));
const archive = path.join(HERE, 'evidence/artifacts.tar.xz');
function restore(name, expected) {
  const raw = command('tar', ['-xOJf', archive, name + '.ir.json']).trimEnd();
  if (sha(raw) !== expected) throw new Error('frozen stage hash changed: ' + name);
  return JSON.parse(raw);
}
const mix = restore('mix', receipt.sources.mix.sha256);
const generator = restore('f3-generator', receipt.stages['f3-generator'].sha256);
const interpreter = {...compile(fs.readFileSync(path.join(HERE, 'mixwell.js'), 'utf8')), entry: 'runMixwell'};
const stages = {};
function save(name, module) {
  const raw = JSON.stringify(module);
  fs.writeFileSync(path.join(dir, name + '.ir.json'), raw + '\n');
  stages[name] = {sha256: sha(raw), bytes: Buffer.byteLength(raw)};
}
save('mixwell-interpreter', interpreter);
function run(name, module, args) {
  const [{result, calls}] = isolated(module, [args]);
  save(name, result);
  stages[name].calls = calls;
  return result;
}
const independentCompiler = run('mixwell-f2-compiler', mix, [mix, {program: interpreter}]);
const derivedCompiler = run('mixwell-f3-compiler', generator, [{program: interpreter}]);
const guest = pinned('examples/app.mw');
const bindings = {program: read(guest)};
const targets = {
  f1: run('mixwell-f1', mix, [interpreter, bindings]),
  f2: run('mixwell-f2', independentCompiler, [bindings]),
  f3: run('mixwell-f3', derivedCompiler, [bindings]),
};
// The first four are the fixtures from the existing upstream Mixwell witness.
const fixtures = [[[], []], [[], [1, 2]], [['a', 'b'], []], [[1, 2, 3], [4, 5, 6, 7]],
                  [[['x'], []], [[-1, 'y']]], [['a'], ['c', 'a', 'b']], [[0, -1], [1]], [[[], ['q']], []]];
const scheme = value => Array.isArray(value) ? '(' + value.map(scheme).join(' ') + ')' : String(value);
const tagged = value => Array.isArray(value) ? value.map(tagged) : typeof value === 'string' ? {symbol: value} : value;
const work = fs.mkdtempSync(path.join(os.tmpdir(), 'lm-mix-mixwell-'));
let expected;
try {
  const runtime = path.join(work, 'runtime');
  fs.mkdirSync(runtime);
  const files = command('git', ['-C', sim, 'ls-tree', '--name-only', PIN + ':system']).trim().split('\n');
  for (const name of files) {
    if (name !== 'cogen.sim' && name !== 'spec.sim') fs.writeFileSync(path.join(runtime, name), pinned('system/' + name));
  }
  for (const name of ['mw-int.sim', 'mw-int.adt', 'app.mw']) {
    fs.writeFileSync(path.join(work, name), pinned('examples/' + name));
  }
  command('racket', ['-I', 'r5rs', '-f', path.resolve(HERE, '../similix.scm'), '--',
    'runtime/', 'interpret', path.join(HERE, 'native-mixwell.scm')], scheme(fixtures) + '\n', work);
  [expected] = read(fs.readFileSync(path.join(work, 'results.scm'), 'utf8'));
} finally {
  fs.rmSync(work, {recursive: true, force: true});
}

const stats = {};
const originals = isolated(interpreter, fixtures.map(args => [bindings.program, tagged(args)]));
for (const [route, results] of Object.entries({
  interpreted: originals,
  ...Object.fromEntries(Object.entries(targets).map(([name, module]) =>
    [name, isolated(module, fixtures.map(args => [tagged(args)]))])),
})) {
  if (results.length !== fixtures.length ||
      results.some((item, index) => JSON.stringify(item.result) !== JSON.stringify(expected[index]))) {
    throw new Error('Mixwell native mismatch on ' + route);
  }
  stats[route] = {passed: results.length, calls: results.map(item => item.calls)};
}
const report = {upstream: 'https://github.com/shih-liang/Similix', revision: PIN, guest: 'examples/app.mw',
                source_sha256: sha(pinned('examples/mw-int.sim')), guest_sha256: sha(guest),
                frozen_generator_sha256: receipt.stages['f3-generator'].sha256, cases: fixtures.length,
                compilers_byte_identical: stages['mixwell-f2-compiler'].sha256 === stages['mixwell-f3-compiler'].sha256,
                targets_byte_identical: new Set(['f1', 'f2', 'f3'].map(route => stages['mixwell-' + route].sha256)).size === 1,
                stages, stats};
fs.writeFileSync(path.join(dir, 'report.json'), JSON.stringify(report, null, 2) + '\n');
console.log(JSON.stringify({cases: fixtures.length, stats}));
