import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {compile} from '../../../lm_pseudo/core.mjs';
import {isolated} from '../isolate.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const out = path.resolve(process.argv[2] ?? 'runs/futamura-property-projections');
fs.mkdirSync(out, {recursive: true});
const sha = body => createHash('sha256').update(body).digest('hex');
const read = file => fs.readFileSync(file, 'utf8');
const write = (file, value) => fs.writeFileSync(path.join(out, file), JSON.stringify(value) + '\n');
const command = (cmd, args) => execFileSync(cmd, args, {encoding: 'utf8', timeout: 60_000, maxBuffer: 8 << 20});
const projects = {
  expr: ['jquense/expr', 'de7d4aa0bcb98209780e5b6a750820e7352604c6', 'MIT', 'LICENSE.txt'],
  dlv: ['developit/dlv', '3212139c05647ffe3f1b095acd46afa2f5f635dd', 'MIT', 'README.md'],
  semver: ['npm/node-semver', 'b37b033b585ad5e575afeccadb426ea41bc6cea4', 'ISC', 'LICENSE'],
  yup: ['jquense/yup', 'ff31eee8a2b10c938bb3a22544d9e33957a8cf01', 'MIT', 'LICENSE.md'],
  acorn: ['acornjs/acorn', 'c41c3f5a32d474455330d801ff4e1e091f92dd1f', 'MIT', 'acorn/LICENSE'],
};
const provenance = {};
function pinned(key, file) {
  const [repo, revision, license, notice] = projects[key];
  const checkout = path.join(out, 'git-' + key);
  const git = (...args) => command('git', ['-C', checkout, ...args]);
  if (!fs.existsSync(checkout)) {
    fs.mkdirSync(checkout);
    git('init', '-q');
  }
  try { git('rev-parse', '--verify', '--quiet', revision + '^{commit}'); }
  catch { git('fetch', '-q', '--depth=1', 'https://github.com/' + repo, revision); }
  const contents = git('show', revision + ':' + file);
  provenance[key] ??= {repo: 'https://github.com/' + repo, revision, license, notice, files: {}};
  provenance[key].files[file] = sha(contents);
  return contents;
}
const earlier = JSON.parse(read(path.join(here, '../evidence/observed.json')));
function restore(name, digest) {
  const raw = command('tar', ['-xOJf', path.join(here, '../evidence/artifacts.tar.xz'), name + '.ir.json']).trimEnd();
  if (sha(raw) !== digest) throw new Error('frozen artifact digest changed: ' + name);
  return JSON.parse(raw);
}
const generator = restore('f3-generator', earlier.stages['f3-generator'].sha256);
const mixer = restore('mix', earlier.sources.mix.sha256);
const stages = {};
function save(key, module) {
  const body = JSON.stringify(module);
  stages[key] = {sha256: sha(body), bytes: Buffer.byteLength(body)};
  write(key + '.ir.json', module);
  return module;
}
function stage(key, module, args) {
  const {result} = isolated(module, [args])[0];
  if (result?.format !== 'lm.pseudo/1' || !result.body?.some(node => node.op === 'define' && node.name === result.entry)) {
    throw new Error('expected executable stage at ' + key);
  }
  return save(key, result);
}
save('mixer', mixer);
save('generator', generator);
const rebuiltGenerator = stage('rebuilt-generator', mixer, [mixer, {program: mixer}]);
if (!isDeepStrictEqual(rebuiltGenerator, generator)) throw new Error('self-application changed the frozen generator');

// Turn each upstream closed-over cursor into an explicit argument. Native code
// still does property-path parsing and the original entry executes independently.
function lower(key, upstream) {
  if (key === 'expr' && upstream.includes('if (data != null || !safe) data = data[parts[index++]]')) {
    return 'function walk(parts, index, data) {\n' +
      '  if (index >= parts.length) return data;\n' +
      '  if (data != null) return walk(parts, index + 1, data[parts[index]]);\n' +
      '  return undefined;\n}\n';
  }
  if (key === 'dlv' && upstream.includes('obj = obj ? obj[key[p]] : undef;') &&
      upstream.includes('return obj === undef ? def : obj;')) {
    return 'function walk(parts, index, data) {\n' +
      '  if (index >= parts.length) return data;\n' +
      '  return walk(parts, index + 1, data ? data[parts[index]] : undefined);\n}\n';
  }
  throw new Error('unexpected upstream property access implementation');
}
const guests = {
  scriptsTest: {expr: 'scripts.test', dlv: 'scripts.test', split: 'train'},
  scriptsBuild: {expr: '["scripts"]["build"]', dlv: 'scripts.build', split: 'train'},
  filesSecond: {expr: 'files[1]', dlv: 'files.1', split: 'held'},
  nodeEngine: {expr: 'engines.node', dlv: 'engines.node', split: 'held'},
};
function native(lineage, source, selector, documents = []) {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), 'property-oracle-'));
  try {
    fs.writeFileSync(path.join(directory, lineage === 'expr' ? 'expr.cjs' : 'dlv.mjs'), source);
    const files = documents.map((raw, index) => {
      const filename = index + '.json';
      fs.writeFileSync(path.join(directory, filename), raw);
      return '/oracle/' + filename;
    });
    const mounts = ['--unshare-all', '--die-with-parent', '--clearenv', '--cap-drop', 'ALL',
      '--ro-bind', fs.realpathSync(process.execPath), '/bin/node', '--dev', '/dev', '--proc', '/proc',
      '--ro-bind', directory, '/oracle', '--ro-bind', path.join(here, 'native.mjs'), '/native.mjs'];
    for (const lib of ['/lib', '/lib64', '/usr/share/nodejs']) {
      if (fs.existsSync(lib)) mounts.push('--ro-bind', lib, lib);
    }
    return JSON.parse(command('bwrap', [...mounts, '--chdir', '/', '--', '/bin/node',
      '--no-global-search-paths', '--max-old-space-size=96', '/native.mjs', lineage, selector, ...files]));
  } finally {
    fs.rmSync(directory, {recursive: true, force: true});
  }
}
const panel = {};
const failures = {};
const controls = {};
function signature(module, parameter) {
  const formals = module.body.find(node => node.op === 'define' && node.name === module.entry)?.params;
  if (!isDeepStrictEqual(formals?.map(param => param.name), [parameter])) throw new Error('wrong runtime arity');
}
function grade(artifact, cases) {
  signature(artifact, 'data');
  const actual = isolated(artifact, cases.map(row => [row.document]));
  return {matched: actual.filter(({result}, i) => isDeepStrictEqual(result, cases[i].expected)).length,
          total: cases.length};
}
for (const lineage of ['expr', 'dlv']) {
  try {
    const source = pinned(lineage, 'index.js');
    const text = lower(lineage, source) +
      'function lookup(parts, data) { return {value: walk(parts, 0, data)}; }\nmodule.exports = lookup;\n';
    const subject = save(lineage + '-interpreter', {...compile(text), entry: 'lookup'});
    const compilers = {
      f2: stage(lineage + '-f2-compiler', mixer, [mixer, {program: subject}]),
      f3: stage(lineage + '-f3-compiler', generator, [{program: subject}]),
    };
    if (!isDeepStrictEqual(compilers.f2, compilers.f3)) throw new Error('independent compiler routes diverged');
    const residuals = {};
    panel[lineage] = {split: lineage === 'expr' ? 'train' : 'held', subjects: {}};
    for (const [guest, spec] of Object.entries(guests)) {
      const selector = spec[lineage];
      const parts = native(lineage, source, selector);
      const bindings = {parts};
      const artifacts = {f1: stage(`${lineage}-${guest}-f1`, mixer, [subject, bindings])};
      for (const route of ['f2', 'f3']) artifacts[route] = stage(`${lineage}-${guest}-${route}`, compilers[route], [bindings]);
      if (!isDeepStrictEqual(artifacts.f1, artifacts.f2) || !isDeepStrictEqual(artifacts.f1, artifacts.f3)) {
        throw new Error('independent target routes diverged');
      }
      // Pass native dynamic manifests after compilation. Undefined is encoded as
      // an absent value key, preserving its distinction from a returned null.
      const manifestProjects = ['expr', 'semver', 'yup', 'acorn'];
      const documents = manifestProjects.map(project => pinned(project, project === 'acorn' ? 'acorn/package.json' : 'package.json'));
      const expected = native(lineage, source, selector, documents);
      const cases = manifestProjects.map((project, i) => ({
        project, split: i < 2 ? 'public' : 'held', document: JSON.parse(documents[i]), expected: expected[i],
      }));
      const generic = isolated(subject, cases.map(row => [parts, row.document]));
      if (!generic.every(({result}, i) => isDeepStrictEqual(result, cases[i].expected))) {
        throw new Error('first-order lifting disagreed with native interpreter');
      }
      const scores = Object.fromEntries(Object.entries(artifacts).map(([route, target]) => [route, grade(target, cases)]));
      if (Object.values(scores).some(result => result.matched !== result.total)) throw new Error('native dynamic observation mismatch');
      residuals[guest] = artifacts.f3;
      panel[lineage].subjects[guest] = {selector, parts, split: spec.split, scores, cases};
    }
    const cases = panel[lineage].subjects.scriptsTest.cases.filter(row => row.split === 'held');
    const wrongTarget = grade(residuals.scriptsBuild, cases);
    if (wrongTarget.matched === wrongTarget.total) throw new Error('runnable wrong selector passed');
    let wrongStage;
    try {
      const wrongCompiler = stage(lineage + '-wrong-generator-output', compilers.f2, [{program: subject}]);
      const wrongArtifact = stage(lineage + '-wrong-compiler-output', wrongCompiler, [{parts: ['scripts', 'test']}]);
      wrongStage = grade(wrongArtifact, cases);
    } catch (error) {
      wrongStage = {error: error.message.slice(0, 300)};
    }
    if (wrongStage.total > 0 && wrongStage.matched === wrongStage.total) {
      throw new Error('F2 compiler passed as F3 generator');
    }
    controls[lineage] = {runnableWrongSelector: wrongTarget, compilerAsGenerator: wrongStage};
  } catch (error) {
    failures[lineage] = error.message.slice(0, 400);
    console.error(lineage + ': ' + error.message);
  }
}
for (const [key, {notice}] of Object.entries(provenance)) {
  fs.writeFileSync(path.join(out, key + '-notice.txt'), pinned(key, notice));
}
write('report.json', {generator: earlier.stages['f3-generator'].sha256, projects: provenance, stages, panel, controls, failures});
if (Object.keys(failures).length) process.exitCode = 1;
