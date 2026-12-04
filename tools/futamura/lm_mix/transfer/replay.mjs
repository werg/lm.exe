import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {compile} from '../../../lm_pseudo/core.mjs';
import {isolated} from '../isolate.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../../../..');
const out = path.resolve(process.argv[2] ?? path.join(root, 'runs/lm-mix-transfer'));
const cache = path.join(root, 'runs/jsonlogic-paired/cache');
const logic = {repo: 'https://github.com/jwadhams/json-logic-js', revision: 'c5c73601c90b11e98f6846609bac4dec203d1c18', license: 'MIT'};
const corpus = {repo: 'https://github.com/diegoholiveira/jsonlogic', revision: 'ecac6320d634f7f5d6bc0e05542da4a854f13dc2', license: 'MIT'};
const logicPath = 'logic.js';
const testsPath = 'internal/json_logic_tests.json';
const sha = body => createHash('sha256').update(body).digest('hex');
const digest = value => sha(JSON.stringify(value));
fs.mkdirSync(path.join(out, 'notices'), {recursive: true});

function cmd(exe, args, input) {
  const child = spawnSync(exe, args, {cwd: root, encoding: 'utf8', input, timeout: 45_000, maxBuffer: 8 << 20});
  if (child.status !== 0) throw new Error(child.stderr || String(child.error ?? 'subprocess failed'));
  return child.stdout;
}

function blob(key, pin, name) {
  return cmd('git', ['-C', path.join(cache, key), 'show', pin.revision + ':' + name]);
}

const prev = JSON.parse(fs.readFileSync(path.join(here, '../evidence/observed.json'), 'utf8'));
const archive = path.join(here, '../evidence/artifacts.tar.xz');
const archived = (name, sha256) => {
  const raw = cmd('tar', ['-xOJf', archive, name + '.ir.json']).trimEnd();
  if (sha(raw) !== sha256) throw new Error('archive digest changed: ' + name);
  return JSON.parse(raw);
};
const mixer = archived('mix', prev.sources.mix.sha256);
const oldGenerator = archived('f3-generator', prev.stages['f3-generator'].sha256);
const stages = {};
const save = (name, module) => {
  const raw = JSON.stringify(module);
  fs.writeFileSync(path.join(out, name + '.ir.json'), raw + '\n');
  stages[name] = {sha256: sha(raw), bytes: Buffer.byteLength(raw)};
  return module;
};
const project = (module, ...arguments_) => isolated(module, [arguments_])[0].result;

function normalize(rule) {
  if (Array.isArray(rule)) {
    if (rule.length !== 1) throw new Error('only single-item evaluated arrays are selected');
    return ['array', normalize(rule[0])];
  }
  if (rule === null || typeof rule !== 'object') return ['literal', rule];
  const [[op, operands]] = Object.entries(rule);
  if (op === 'var') {
    const args = Array.isArray(operands) ? operands : [operands];
    return ['var', args[0].split('.'), args[1] ?? null];
  }
  const limits = {'if': 3, 'and': 2, '<': 2, '==': 2};
  if (!Object.hasOwn(limits, op) || operands.length !== limits[op]) throw new Error('unsupported authored rule');
  return [op, ...operands.map(normalize)];
}

function nativeJsonLogic(source, pairs) {
  const work = fs.mkdtempSync(path.join(os.tmpdir(), 'logic-transfer-'));
  try {
    fs.writeFileSync(path.join(work, 'logic.js'), source);
    const observer = path.join(root, 'tools/polyglot_farm/breadth/jsonlogic_pair/native.mjs');
    return JSON.parse(cmd('/usr/bin/bwrap', [
      '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--cap-drop', 'ALL',
      '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
      '--ro-bind', work, '/reference', '--ro-bind', observer, '/observe.mjs', '--proc', '/proc', '--dev', '/dev',
      '--size', '16777216', '--tmpfs', '/tmp', '--chdir', '/tmp', '--', '/usr/bin/node', '--max-old-space-size=96',
      '/observe.mjs',
    ], JSON.stringify(pairs)));
  } finally {
    fs.rmSync(work, {recursive: true, force: true});
  }
}

function signature(module, params) {
  const exported = module.body.find(node => node.op === 'define' && node.name === module.entry);
  if (!isDeepStrictEqual(exported?.params.map(param => param.name), params)) throw new Error('unexpected artifact ABI');
}

function checkResults(module, cases) {
  const observed = isolated(module, cases.map(item => item.args));
  return observed.filter((row, i) => cases[i].matches(row.result, cases[i].expected)).length;
}

const jsonSource = blob('reference', logic, logicPath);
const rawTests = blob('corpus', corpus, testsPath);
const authored = JSON.parse(rawTests);
const selected = [200, 215, 216, 222];
const inputs = [200, 215, 216, 222, 223, 226, 227, 258, 259];
const pairs = selected.flatMap(index => inputs.map(input => [authored[index][0], authored[input][1]]));
const native = nativeJsonLogic(jsonSource, pairs);
const jsonCases = selected.map((index, i) => {
  const rules = pairs.slice(i * inputs.length, (i + 1) * inputs.length);
  const responses = native.slice(i * inputs.length, (i + 1) * inputs.length);
  if (responses.some(row => !Object.hasOwn(row, 'value'))) throw new Error('native JSON Logic did not return JSON');
  const same = inputs.indexOf(index);
  if (same >= 0 && !isDeepStrictEqual(responses[same].value, authored[index][2])) throw new Error('authored expectation differed');
  return {key: 'rule-' + index, bindings: {tree: normalize(authored[index][0])},
    guest: authored[index][0], samples: rules.map(([, data], j) => ({args: [data], expected: responses[j].value}))};
});
const gettext = path.join(root, 'runs/lm-mix-gettext');
const jedText = fs.readFileSync(path.join(gettext, 'jed.cjs'), 'utf8');
const jedPrevious = JSON.parse(fs.readFileSync(path.join(gettext, 'report.json'), 'utf8'));
if (sha(jedText) !== jedPrevious.source.sha256) throw new Error('Jed source changed');
const jed = (await import(path.join(gettext, 'jed.cjs'))).default;
const jedLifted = fs.readFileSync(path.join(gettext, 'jed-lifted.ir.json'), 'utf8').trimEnd();
if (sha(jedLifted) !== jedPrevious.stages['jed-lifted'].sha256) throw new Error('Jed lift hash changed');
const catalogRows = JSON.parse(cmd('python3', [path.join(here, '../gettext/oracle.py'), out]));
if (Object.keys(catalogRows.failures).length) throw new Error('native gettext oracle failed');
const jedCases = catalogRows.rows.map(row => {
  const ast = jed.PF.parse('nplurals=' + row.nplurals + '; plural=' + row.expression + ';');
  return {key: row.id, split: row.split, bindings: {ast},
    guest: {expression: row.expression, nplurals: row.nplurals}, provenance: row.provenance,
    samples: row.counts.map((n, i) => ({args: [n], expected: row.expected[i],
      translation: row.expected_translations[i]})), forms: row.forms};
});
const lineages = {
  jsonlogic: {interpreter: {...compile(fs.readFileSync(path.join(here, 'jsonlogic.js'), 'utf8')), entry: 'apply'},
    cases: jsonCases, dynamic: 'scope'},
  jed: {interpreter: JSON.parse(jedLifted), cases: jedCases, dynamic: 'n'},
};

const sourceGenerator = save('generator', project(mixer, mixer, {program: mixer}));
if (digest(sourceGenerator) !== digest(oldGenerator)) throw new Error('F3 self-application diverged from frozen reference');
signature(sourceGenerator, ['bindings']);
save('mixer', mixer);
const receipts = {};
for (const [name, lineage] of Object.entries(lineages)) {
  save(name + '-interpreter', lineage.interpreter);
  const compiler = save(name + '-f2-compiler', project(mixer, mixer, {program: lineage.interpreter}));
  const derived = save(name + '-f3-compiler', project(sourceGenerator, {program: lineage.interpreter}));
  signature(compiler, ['bindings']);
  signature(derived, ['bindings']);
  if (digest(compiler) !== digest(derived)) throw new Error('F2/F3 compiler disagreement: ' + name);
  receipts[name] = {};
  const targets = [];
  for (const [i, subject] of lineage.cases.entries()) {
    const direct = project(mixer, lineage.interpreter, subject.bindings);
    const fromF2 = project(compiler, subject.bindings);
    const fromF3 = project(derived, subject.bindings);
    signature(fromF3, [lineage.dynamic]);
    if (digest(direct) !== digest(fromF2) || digest(fromF2) !== digest(fromF3)) {
      throw new Error('F1/F2/F3 residual disagreement: ' + name + '/' + subject.key);
    }
    const filename = name + '-target-' + i;
    const target = save(filename, fromF3);
    const key = Object.keys(subject.bindings)[0];
    const cases = subject.samples.map(sample => ({...sample,
      matches: (actual, expected) => isDeepStrictEqual(actual, expected) &&
        (name !== 'jed' || subject.forms[actual] === sample.translation)}));
    const baseline = cases.map(test => ({...test, args: [subject.bindings[key], ...test.args]}));
    if (checkResults(lineage.interpreter, baseline) !== cases.length || checkResults(target, cases) !== cases.length) {
      throw new Error('native execution disagreement: ' + name + '/' + subject.key);
    }
    targets.push({filename, target, cases, subject});
    receipts[name][subject.key] = {filename, observations: cases.length, split: subject.split ?? 'train',
      distinct_dynamic_outputs: new Set(cases.map(item => digest(item.expected))).size};
  }
  for (const item of targets) {
    const others = targets.filter(other => other !== item && other.subject.split === item.subject.split);
    const contrasts = others.map(other => ({filename: other.filename,
      failures: item.cases.length - checkResults(other.target, item.cases)}));
    const best = contrasts.sort((a, b) => b.failures - a.failures)[0];
    if (!best?.failures) throw new Error('missing independent wrong binding: ' + item.subject.key);
    receipts[name][item.subject.key].wrong_specialization = best;
  }
}

const selectedCompilers = Object.keys(lineages);
const compilerSwapRejected = [];
for (const name of selectedCompilers) {
  const other = selectedCompilers.find(value => value !== name);
  const compiler = JSON.parse(fs.readFileSync(path.join(out, other + '-f2-compiler.ir.json'), 'utf8'));
  try {
    project(compiler, lineages[name].cases[0].bindings);
  } catch {
    compilerSwapRejected.push({expected: name, supplied: other});
  }
}
if (compilerSwapRejected.length !== selectedCompilers.length) throw new Error('compiler substitution escaped detection');

const notices = [];
for (const [key, pin] of [['reference', logic], ['corpus', corpus]]) {
  const raw = blob(key, pin, 'LICENSE');
  const file = 'notices/' + sha(raw);
  fs.writeFileSync(path.join(out, file), raw);
  notices.push({...pin, path: 'LICENSE', file, sha256: sha(raw)});
}
const jedNotice = jedPrevious.notice;
const rawNotice = fs.readFileSync(path.join(gettext, jedNotice.file));
if (sha(rawNotice) !== jedNotice.sha256) throw new Error('Jed notice changed');
fs.writeFileSync(path.join(out, jedNotice.file), rawNotice);
notices.push({...jedPrevious.source, file: jedNotice.file, sha256: sha(rawNotice)});
const privateCases = JSON.stringify({jsonlogic: jsonCases, jed: jedCases});
const report = {stages, cases: receipts, compilerSwapRejected, notices, private_case_sha256: sha(privateCases),
  jsonlogic: {native: {...logic, path: logicPath, sha256: sha(jsonSource)},
    corpus: {...corpus, path: testsPath, sha256: sha(rawTests)}, selected, inputs},
  jed: jedPrevious.source};
fs.writeFileSync(path.join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n');
fs.writeFileSync(path.join(out, 'cases.private.json'), privateCases + '\n');
console.log(JSON.stringify({cases: Object.fromEntries(Object.entries(receipts).map(([name, cases]) =>
  [name, Object.values(cases).reduce((sum, item) => sum + item.observations, 0)])), compilerSwapRejected}));
