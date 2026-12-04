import {createHash} from 'node:crypto';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {parse} from 'acorn';
import {compile} from '../core.mjs';
import {gradeApply, gradeLower, load, messages, verify} from '../corpus.mjs';

const read = file => readFileSync(new URL('../fixtures/dotenv/' + file, import.meta.url), 'utf8');
const sha = value => createHash('sha256').update(value).digest('hex');
const dotenv = {repository: 'https://github.com/motdotla/dotenv', revision: 'f7f7df4ff2de97f39d22de8170e33666bdb69338', license: 'BSD-2-Clause'};
const expand = {repository: 'https://github.com/motdotla/dotenv-expand', revision: 'ddb73d02322fe8522b4e05b73e1c1ad24ea7c14a', license: 'BSD-2-Clause'};
const vite = {repository: 'https://github.com/vitejs/vite', revision: 'cf50e548d4ae7f6ed9ade507d70acbd39b4e0b93', license: 'MIT'};
const sourceInputs = {
  'tests/.env': {...dotenv, upstreamPath: 'tests/.env'},
  'tests/test-parse.js': {...dotenv, upstreamPath: 'tests/test-parse.js'},
  'tests/test-config-cli.js': {...dotenv, upstreamPath: 'tests/test-config-cli.js'},
  'examples/typescript/.env.example': {...dotenv, upstreamPath: 'examples/typescript/.env.example'},
  'expand/.env': {...expand, upstreamPath: 'test/.env'},
  'test-vite/.env': {...vite, upstreamPath: 'playground/env/.env'},
  'test-vite/.env.production': {...vite, upstreamPath: 'playground/env/.env.production'},
};

const MAIN = 'dotenv/lib/main.js';
const PRELOAD = 'dotenv/config.js';
const files = Object.fromEntries(['config.js', 'lib/main.js', 'lib/env-options.js', 'lib/cli-options.js']
  .map(file => [`dotenv/${file}`, `dotenv/${file}`]));
const call = (method, ...args) => ({method, args});
const env = (...args) => ({observe: 'environment', args});
const delta = () => ({observe: 'environmentDelta', args: []});
const logs = () => ({observe: 'debugLog', args: []});
const file = (path, source) => ({path, text: read(source)});

// Pull literal Buffer arguments directly from exact upstream tests. The test
// program and its dependency loader are not executed to collect these inputs.
function fixtureBuffers() {
  const root = parse(read('tests/test-parse.js'), {ecmaVersion: 2022});
  const payloads = {};
  for (const statement of root.body) {
    for (const declaration of statement.declarations ?? []) {
      const first = declaration.init?.arguments?.[0];
      if (first?.callee?.object?.name !== 'Buffer' || first?.callee?.property?.name !== 'from') continue;
      const literal = first.arguments[0];
      if (literal.type !== 'Literal' || typeof literal.value !== 'string') throw new Error('Unsupported upstream Buffer fixture');
      payloads[declaration.id.name] = {$utf8Buffer: literal.value};
    }
  }
  return payloads;
}

const p = fixtureBuffers();
export const publicCases = [
  {id: 'upstream-quoted-lines', calls: [call('parse', read('tests/.env'))]},
  {id: 'upstream-newline-matrix', calls: [
    call('parse', p.payload), call('parse', p.RPayload), call('parse', p.NPayload), call('parse', p.RNPayload),
  ]},
  {id: 'dotenv-config-retains-existing', files: [file('.env', 'tests/.env')], env: {BASIC: 'retained', EMPTY: ''}, calls: [
    env('BASIC', 'EMPTY', 'EXPAND_NEWLINES'), call('config'), env('BASIC', 'EMPTY', 'EXPAND_NEWLINES'), delta(),
  ]},
  {id: 'dotenv-preload-example', entry: PRELOAD, files: [file('example.env', 'examples/typescript/.env.example')],
    argv: ['dotenv_config_path=example.env'], calls: [env('NODE_ENV', 'SAMPLE_KEY'), delta()]},
];

export const sealedCases = [
  {id: 'vite-parse-buffer', calls: [call('parse', {$utf8Buffer: read('test-vite/.env')})]},
  {id: 'vite-preload-prefers-cli', entry: PRELOAD,
    files: [file('base.env', 'test-vite/.env'), file('prod.env', 'test-vite/.env.production')],
    env: {DOTENV_CONFIG_PATH: 'base.env', DOTENV_CONFIG_DEBUG: 'true'},
    argv: ['dotenv_config_path=prod.env', 'dotenv_config_debug=true'],
    calls: [env('VITE_EFFECTIVE_MODE_FILE_NAME', 'VITE_BOOL'), delta(), logs()]},
  {id: 'vite-preload-env-fallback', entry: PRELOAD,
    files: [file('profile.env', 'test-vite/.env')], env: {DOTENV_CONFIG_PATH: 'profile.env', VITE_BOOL: 'preserved'},
    argv: ['ignored_user_argument'], calls: [env('VITE_BOOL', 'VITE_EFFECTIVE_MODE_FILE_NAME'), delta()]},
  {id: 'dotenv-expand-parse-literal', calls: [call('parse', read('expand/.env'))]},
  {id: 'dotenv-expand-no-overwrite', files: [file('expanded.env', 'expand/.env')], env: {BASIC: '', MACHINE: 'native-machine'}, calls: [
    env('BASIC', 'MACHINE', 'BASIC_EXPAND'), call('config', {path: 'expanded.env', debug: true}),
    env('BASIC', 'MACHINE', 'BASIC_EXPAND'), call('config', {path: 'expanded.env', debug: true}), delta(), logs(),
  ]},
  {id: 'missing-file-typed-error', calls: [
    call('config', {path: 'does-not-exist.env'}), env('VITE_BOOL', 'MACHINE'), delta(),
  ]},
];

export const workload = {id: 'dotenv', split: 'train', entry: MAIN, files, cases: [...publicCases, ...sealedCases]};

function assertDistinctCases() {
  const ids = new Set(workload.cases.map(fixture => fixture.id));
  const keys = new Set(workload.cases.map(({id, ...fixture}) => sha(JSON.stringify(fixture, (_, value) => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return value;
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, value[key]]));
  }))));
  if (ids.size !== workload.cases.length || keys.size !== workload.cases.length) throw new Error('Repeated dotenv scenario ID or input');
}

const additionalRules = (
  'Steps with observe do not call a package function. ' +
  'environment returns the named environment keys and uses the undefined sentinel for unset keys. ' +
  'environmentDelta returns every added, removed, or changed environment value as {before,after} compared with original scenario environment. ' +
  'debugLog returns the sequence of text lines already sent to console.log. ' +
  'argv is the argument suffix following the Node executable and entry filename. ' +
  'The $utf8Buffer argument object means real UTF-8 Buffer input. Returned Error objects preserve type, message and own fields. ' +
  'In the module map the dedicated preload entry runs on initialization. Its effects are visible to later observations.'
);

function datasetRows(split, cases, result) {
  return messages({...workload, split, cases}, {...result, gold: Object.fromEntries(cases.map(item => [item.id, result.gold[item.id]]))})
    .filter(row => split === 'train' || row.task === 'pseudo-apply')
    .map(row => {
      if (row.task === 'pseudo-apply') {
        row.id += `:${split}`;
        row.messages[0].content += '\n\n' + additionalRules;
      }
      return row;
    });
}

function exportRows(output) {
  assertDistinctCases();
  const result = verify(workload);
  if (result.failures.length) throw new Error(JSON.stringify(result.failures));
  if (!Object.keys(result.modules).every(id => Object.values(result.profiles).some(profile => profile.modules.includes(id)))) {
    throw new Error('At least one dotenv code module was never reached');
  }
  const quoted = result.gold['upstream-quoted-lines'].calls[0].return;
  if (quoted.EXPAND_NEWLINES !== 'expand\nnew\nlines' || quoted.DOUBLE_QUOTES_SPACED !== '    double quotes    ' ||
      quoted.EMPTY !== '' || Object.hasOwn(quoted, 'COMMENTS')) throw new Error('Native results disagree with pinned upstream parser assertions');
  const mutatedWorld = structuredClone(result.gold);
  mutatedWorld['dotenv-expand-no-overwrite'].calls[2].return.BASIC = 'would overwrite empty';
  const incompatible = compile('module.exports = function options() { return {}; };');
  const controls = {
    overwritten_empty_environment_key_rejected: !gradeApply(result.gold, mutatedWorld).passed,
    deleted_cli_option_parser_rejected: !gradeLower(workload, 'dotenv/lib/cli-options.js', incompatible, result.gold, result.modules).passed,
  };
  if (Object.values(controls).some(value => !value)) throw new Error('Dotenv negative control unexpectedly qualified');

  mkdirSync(output, {recursive: true});
  const shards = {};
  for (const [split, cases] of Object.entries({train: publicCases, dev: sealedCases})) {
    const rows = datasetRows(split, cases, result);
    const contents = rows.map(row => JSON.stringify(row) + '\n').join('');
    writeFileSync(join(output, split + '.jsonl'), contents);
    shards[split] = {rows: rows.length, sha256: sha(contents), cases: cases.map(item => item.id)};
  }
  const verification = {
    package: dotenv, node: process.version, modules: Object.keys(result.modules),
    fileProvenance: Object.fromEntries(Object.entries(sourceInputs).map(([file, source]) => [file, {...source, sha256: sha(read(file))}])),
    verifiedCases: workload.cases.length, shards, controls, profiles: result.profiles,
    sourceSha256: Object.fromEntries(Object.entries(result.sources).map(([name, text]) => [name, sha(text)])),
  };
  writeFileSync(join(output, 'verification.json'), JSON.stringify(verification, null, 2) + '\n');
  console.log(JSON.stringify({verifiedCases: verification.verifiedCases, shards, controls}, null, 2));
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const [command, output] = process.argv.slice(2);
  if (command === 'export' && output) exportRows(resolve(output));
  else if (command === 'package') {
    const {sources, modules} = load(workload);
    const ordered = [publicCases.at(-1), ...publicCases.slice(0, -1), ...sealedCases];
    const cases = ordered.map(fixture => ({entry: MAIN, ...fixture}));
    console.log(JSON.stringify({
      ...workload, entry: PRELOAD, cases, sources, modules,
      notices: {'dotenv/LICENSE': read('LICENSE'), 'notices/dotenv-expand-LICENSE': read('expand/LICENSE'),
        'notices/vite-LICENSE': read('test-vite/LICENSE')},
      provenance: {dotenv, 'fixture:dotenv-expand': expand, 'fixture:vite': vite},
    }));
  } else if (command === 'grade' && output) {
    const {gold, failures} = verify({...workload, cases: sealedCases}, {baseline: false});
    if (failures.length) throw new Error(JSON.stringify(failures));
    let verdict;
    try {
      verdict = gradeApply(gold, JSON.parse(readFileSync(output, 'utf8')));
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      verdict = {passed: false, error: 'invalid_json'};
    }
    console.log(JSON.stringify(verdict, null, 2));
    if (!verdict.passed) process.exitCode = 1;
  } else throw new Error('Usage: corpus.mjs export OUTPUT | corpus.mjs package | corpus.mjs grade CANDIDATE');
}
