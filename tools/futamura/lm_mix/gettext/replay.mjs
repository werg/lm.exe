import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {parse} from 'acorn';
import {compile} from '../../../lm_pseudo/core.mjs';
import {isolated} from '../isolate.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '../../../..');
const out = path.resolve(process.argv[2] ?? path.join(root, 'runs/lm-mix-gettext'));
const sourcePin = '3016c1f595bf37b4ded95cfe6c1196a4b124bbe5';
const sourceSha = '95fc8c01bd0cdfe47385582bdaa421848416bdf8a4331e5c3e1eeced4fb08d76';
const repo = 'https://github.com/messageformat/Jed';
const sha = body => createHash('sha256').update(body).digest('hex');
fs.mkdirSync(out, {recursive: true});

function command(executable, args) {
  const child = spawnSync(executable, args, {cwd: root, encoding: 'utf8', timeout: 45_000, maxBuffer: 8 << 20});
  if (child.status !== 0) throw new Error(child.stderr || String(child.error ?? 'subprocess failed'));
  return child.stdout;
}

// Lambda-lift the returned (n) closure, lowering the pinned AST type switch
// into the first-order mixer's supported if statements. Preserve each arm.
function lowerInterpreter(source) {
  const interpreter = source.indexOf('Jed.PF.interpreter = ');
  const extraction = source.indexOf('  Jed.PF.extractPluralExpr = ', interpreter);
  const assignment = parse(source.slice(interpreter, extraction), {ecmaVersion: 2020}).body[0].expression;
  const outer = assignment.right;
  const inner = outer.body.body[0].argument;
  const dispatch = inner.body.body[1];
  if (outer.params[0].name !== 'ast' || inner.params[0].name !== 'n' ||
      dispatch.type !== 'SwitchStatement' || dispatch.discriminant.object.name !== 'ast' ||
      dispatch.discriminant.property.name !== 'type') throw new Error('unexpected Jed interpreter structure');
  const fragment = source.slice(interpreter, extraction);
  const branches = dispatch.cases.map(arm => {
    const body = fragment.slice(arm.consequent[0].start, arm.consequent.at(-1).end)
      .replace(/Jed\.PF\.interpreter\( (ast\.\w+) \)\( n \)/g, 'interpret($1, n)');
    if (body.includes('Jed.') || !['ReturnStatement', 'ThrowStatement'].includes(arm.consequent.at(-1).type)) {
      throw new Error('cannot lift Jed case');
    }
    return arm.test === null ? body : 'if (ast.type === ' + JSON.stringify(arm.test.value) + ') { ' + body + ' }';
  });
  const start = source.indexOf('    function imply(');
  const stop = source.indexOf('    var ast = ', start);
  const imply = source.slice(start, stop);
  const text = 'function interpret(ast, n) {\n' + branches.join('\n') + '\n}\n' + imply +
    '\nfunction plural(ast, n) { return imply(interpret(ast, n)); }\nmodule.exports = plural;\n';
  return {...compile(text), entry: 'plural'};
}

const filename = path.join(out, 'jed.cjs');
if (!fs.existsSync(filename)) {
  const raw = command('curl', ['-fsSL', '--max-time', '20',
    'https://raw.githubusercontent.com/messageformat/Jed/' + sourcePin + '/jed.js']);
  if (sha(raw) !== sourceSha) throw new Error('Jed download digest changed');
  fs.writeFileSync(filename, raw);
}
const jedText = fs.readFileSync(filename, 'utf8');
if (sha(jedText) !== sourceSha) throw new Error('Jed cache digest changed');
const notice = path.join(out, 'notices', 'jed-source-header.txt');
fs.mkdirSync(path.dirname(notice), {recursive: true});
fs.writeFileSync(notice, jedText.slice(0, jedText.indexOf('(function')));
const jed = createRequire(import.meta.url)(filename);
const interpreter = lowerInterpreter(jedText);

const earlier = JSON.parse(fs.readFileSync(path.join(here, '../evidence/observed.json'), 'utf8'));
const archive = path.join(here, '../evidence/artifacts.tar.xz');
function restore(name, digest) {
  const raw = command('tar', ['-xOJf', archive, name + '.ir.json']).trimEnd();
  if (sha(raw) !== digest) throw new Error('frozen stage hash changed: ' + name);
  return JSON.parse(raw);
}
const mixer = restore('mix', earlier.sources.mix.sha256);
const generator = restore('f3-generator', earlier.stages['f3-generator'].sha256);
const stages = {};
function save(name, value) {
  const raw = JSON.stringify(value);
  fs.writeFileSync(path.join(out, name + '.ir.json'), raw + '\n');
  stages[name] = {sha256: sha(raw), bytes: Buffer.byteLength(raw)};
}
function stage(name, executable, args) {
  const [{result, calls}] = isolated(executable, [args]);
  save(name, result);
  stages[name].calls = calls;
  return result;
}

save('jed-lifted', interpreter);
const independent = stage('f2-compiler', mixer, [mixer, {program: interpreter}]);
const derived = stage('f3-compiler', generator, [{program: interpreter}]);
const {rows, failures} = JSON.parse(command(process.env.PYTHON || 'python3', [path.join(here, 'oracle.py'), out]));
const cases = {};
const targets = [];
const controls = [];
for (const row of rows) {
  try {
    const catalogPath = row.provenance.path;
    const key = row.provenance.repo.endsWith('/django') ?
      'django-' + catalogPath.split('/').at(-3) : 'git-' + path.basename(catalogPath, '.po');
    const header = 'nplurals=' + row.nplurals + '; plural=' + row.expression + ';';
    const ast = jed.PF.parse(header);
    const bindings = {ast};
    const residuals = {
      f1: stage(key + '-f1', mixer, [interpreter, bindings]),
      f2: stage(key + '-f2', independent, [bindings]),
      f3: stage(key + '-f3', derived, [bindings]),
    };
    // These arguments are supplied only after artifact generation.
    const expected = JSON.stringify(row.expected);
    if (JSON.stringify(row.counts.map(jed.PF.compile(header))) !== expected) {
      throw new Error('upstream Jed does not match the libintl decisions');
    }
    const original = isolated(interpreter, row.counts.map(n => [ast, n]));
    if (JSON.stringify(original.map(x => x.result)) !== expected) throw new Error('lifted Jed changed decisions');
    const results = {};
    for (const [route, residual] of Object.entries(residuals)) {
      const signature = residual.body.find(node => node.op === 'define' && node.name === residual.entry).params;
      const actual = isolated(residual, row.counts.map(n => [n]));
      const digest = JSON.stringify(residual);
      if (JSON.stringify(signature.map(p => p.name)) !== '["n"]' || digest.includes('"value":"TERNARY"') ||
          JSON.stringify(actual.map(x => x.result)) !== expected ||
          JSON.stringify(actual.map(x => row.forms[x.result])) !== JSON.stringify(row.expected_translations)) {
        throw new Error(route + ': residual failed deployment or catalog translation');
      }
      results[route] = {calls: actual.reduce((sum, item) => sum + item.calls, 0), observations: actual.length};
    }
    cases[row.id] = {key, expression: row.expression, nplurals: row.nplurals, split: row.split,
      provenance: row.provenance, notices: row.notices, counts: row.counts, decisions: row.expected,
      message: row.message, translation_sha256: sha(JSON.stringify(row.expected_translations)), results,
      generic_calls: original.reduce((sum, item) => sum + item.calls, 0),
      targets_byte_identical: new Set(['f1', 'f2', 'f3'].map(route => stages[key + '-' + route].sha256)).size === 1};
    targets.push({row, residual: residuals.f3});
    process.stdout.write(row.id + ' verified\n');
  } catch (error) {
    failures[row.id] = error.message.slice(0, 400);
  }
}
for (const {row} of targets) {
  for (const other of targets) {
    if (row.id === other.row.id || row.split !== other.row.split) continue;
    const actual = isolated(other.residual, row.counts.slice(3).map(n => [n]));
    const mismatch = actual.filter((value, index) => value.result !== row.expected[index + 3]).length;
    if (mismatch) {
      controls.push({compiled: other.row.id, requested: row.id, mismatch, total: actual.length});
      break;
    }
  }
}
const report = {source: {repo, revision: sourcePin, path: 'jed.js', sha256: sourceSha, license: 'MIT'},
  notice: {file: 'notices/jed-source-header.txt', sha256: sha(fs.readFileSync(notice))},
  frozen_generator_sha256: earlier.stages['f3-generator'].sha256, cases, failures, stages, controls,
  compilers_byte_identical: stages['f2-compiler'].sha256 === stages['f3-compiler'].sha256};
fs.writeFileSync(path.join(out, 'report.json'), JSON.stringify(report, null, 2) + '\n');
if (Object.keys(failures).length) {
  for (const [catalog, error] of Object.entries(failures)) process.stderr.write(catalog + ': ' + error + '\n');
  process.exitCode = 1;
}
if (!targets.some(item => item.row.split === 'dev') || targets.length < 4 || controls.length < 2) {
  throw new Error('insufficient verified independent catalogs and wrong-specialization controls');
}
