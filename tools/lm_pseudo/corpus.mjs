import {createHash} from 'node:crypto';
import {mkdirSync, readFileSync, renameSync, writeFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {isDeepStrictEqual} from 'node:util';
import {compile} from './core.mjs';
import {runIsolated} from './isolated.mjs';
import {specializeModule} from './specialize.mjs';
import {workloads} from './workloads.mjs';

const dispatchModule = 'mkdirp/lib/use-native.js';
const versionKey = '__TESTING_MKDIRP_NODE_VERSION__';
const staticProfiles = {current: process.version, legacy: 'v10.11.0'};
const directory = fileURLToPath(new URL('.', import.meta.url));
const sha256 = value => createHash('sha256').update(value).digest('hex');
const provenance = JSON.parse(readFileSync(join(directory, 'provenance.json'), 'utf8'));

const schema = `Return one JSON object with format "lm.pseudo/1" and body (array of statements).
Every instruction has op. Expressions and keys:
literal(value); regex(pattern,flags); get(name); member(object,property);
call(callee,args); new(callee,args); function(name,arrow,params,body);
unary(operator,arg); binary(operator,left,right); logical(operator,left,right);
conditional(test,yes,no); assign(operator,target,value,prefix); template(strings,values);
object(properties), where entries are {key: expression, value: expression} or {spread: expression}.
Statements and keys:
expression(value); define(name,arrow,params,body); declare(kind,bindings);
return(value); if(test,yes,no); try(body,handler,finalizer); throw(value); block(body);
for(init,test,update,body); while(test,body); break(); continue().
The define and function body is a block. An arrow expression body is a block with one return statement.
name is null for anonymous functions; arrow and prefix are booleans. Assign value is null for ++ and --.
Declare bindings are {binding, value}. Bindings and parameters are {name}, or {properties: [{key, binding}]}; add default for a default expression.
A try handler is {binding, body}. Absent expressions and statement arms are null. A noncomputed member property is a literal string.
Retain JavaScript evaluation order, short-circuiting, closure and CommonJS behavior. Do not return source or markdown.`;

const observation = `Return a JSON object keyed by scenario ID. Each value has calls in order and world, the final filesystem snapshot.
Each call is {return: value} or {error: {name, message, code?}}. Encode undefined as {"$undefined":true} and nonfinite numbers and -0 as {"$number": spelling}.
method:null invokes the package export directly. callback:true awaits its Node-style callback.
For inputs only, {"$fs":"mkdir"} or another fs function name denotes the corresponding Node fs function.
The worker uses Linux Node ${process.versions.node}, cwd /tmp/world and umask 022. Initial files use mode 0644 and initial directories 0755.
World entries are ordered by name at each level, with each directory before its descendants. Paths are relative to /tmp/world.
Directories are {path,type:"dir",mode}. Files are {path,type:"file",mode,text} for exact UTF-8 bytes and {path,type:"file",mode,base64} otherwise. Modes are decimal integers.
Every scenario starts with a fresh filesystem, module cache and environment. Node native fs, path and util are available.`;

export function load(workload) {
  const sources = Object.fromEntries(Object.entries(workload.files).map(([id, path]) =>
    [id, readFileSync(join(directory, 'fixtures', path), 'utf8')]));
  const modules = Object.fromEntries(Object.entries(sources).map(([id, source]) => [id, compile(source)]));
  return {sources, modules};
}

function execute(workload, fixture, engine, modules, specialize) {
  return runIsolated({engine, modules, fixture, entry: fixture.entry ?? workload.entry, specialize});
}

export function verify(workload, {baseline = true} = {}) {
  const {sources, modules} = load(workload);
  const gold = {};
  const profiles = {};
  const failures = [];
  for (const fixture of workload.cases) {
    try {
      const expected = execute(workload, fixture, 'native', sources).observable;
      const actual = execute(workload, fixture, 'pseudo', modules, true);
      if (!isDeepStrictEqual(expected, actual.observable)) {
        throw new Error(`native and pseudo diverged: ${JSON.stringify({expected, actual: actual.observable})}`);
      }
      if (baseline) {
        const generic = execute(workload, fixture, 'pseudo', modules, false);
        if (!isDeepStrictEqual(expected, generic.observable) || generic.profile.numericRemainder !== 0) {
          throw new Error(`generic and specialized executions diverged: ${JSON.stringify(generic)}`);
        }
      }
      gold[fixture.id] = expected;
      profiles[fixture.id] = actual.profile;
    } catch (error) {
      failures.push({case: fixture.id, message: error.message});
    }
  }
  return {sources, modules, gold, profiles, failures};
}

export function messages(workload, {sources, modules, gold}) {
  const rows = [];
  function row(id, task, prompt, answer, module) {
    const messages = [{role: 'user', content: prompt}];
    if (workload.split === 'train') messages.push({role: 'assistant', content: JSON.stringify(answer)});
    rows.push({id, split: workload.split, task, workload: workload.id, ...(module && {module}), messages});
  }
  for (const [id, source] of Object.entries(sources)) {
    row(`${workload.id}:lower:${id}`, 'source-to-pseudo',
      `${schema}\n\nCommonJS source file ${id}:\n${source}`, modules[id], id);
  }
  row(`${workload.id}:apply`, 'pseudo-apply',
    `${observation}\n\nEntry: ${workload.entry}\nModules: ${JSON.stringify(modules)}\nScenarios: ${JSON.stringify(workload.cases)}`, gold);
  if (workload.id === 'mkdirp') {
    const currentCases = workload.cases.filter(fixture => !fixture.env?.[versionKey]);
    const residual = specializeModule(modules[dispatchModule], {version: staticProfiles.current});
    for (const [variant, graph] of Object.entries({current: modules, specialized: {...modules, [dispatchModule]: residual}})) {
      row(`mkdirp:apply:${variant}`, 'pseudo-apply',
        `${observation}\n\nEntry: ${workload.entry}\nModules: ${JSON.stringify(graph)}\nScenarios: ${JSON.stringify(currentCases)}`,
        undefined);
    }
    for (const [profile, version] of Object.entries(staticProfiles)) {
      row(`mkdirp:specialize:${profile}`, 'pseudo-specialize',
        `Return one lm.pseudo/1 module after specializing the module below for static version ${JSON.stringify(version)}.` +
        '\nKeep all dynamic options and filesystem operations at runtime. Fold the version test and its branch. ' +
        `The result must be strictly smaller in compact JSON, with the same module exports and semantics.\n${JSON.stringify(modules[dispatchModule])}`,
        undefined, dispatchModule);
    }
  }
  return rows;
}

export function gradeApply(gold, candidate) {
  const correct = Object.keys(gold).filter(id => isDeepStrictEqual(gold[id], candidate?.[id]));
  const extras = candidate && typeof candidate === 'object' && !Array.isArray(candidate)
    ? Object.keys(candidate).filter(id => !Object.hasOwn(gold, id)) : ['invalid dictionary'];
  return {passed: correct.length === Object.keys(gold).length && extras.length === 0, correct, extras};
}

export function gradeLower(workload, module, candidate, gold, modules) {
  if (!Object.hasOwn(modules, module)) throw new Error('Unrecognized module');
  if (candidate?.format !== 'lm.pseudo/1' || !Array.isArray(candidate.body)) throw new Error('Expected executable lm.pseudo/1 object');
  const results = [];
  for (const fixture of workload.cases) {
    if (!Object.hasOwn(gold, fixture.id)) continue;
    try {
      const actual = execute(workload, fixture, 'pseudo', {...modules, [module]: candidate}, true);
      if (!actual.profile.modules.includes(module)) {
        results.push({case: fixture.id, reached: false, passed: null});
      } else {
        results.push({case: fixture.id, reached: true, passed: isDeepStrictEqual(gold[fixture.id], actual.observable)});
      }
    } catch (error) {
      results.push({case: fixture.id, reached: null, passed: false, error: error.message});
    }
  }
  const verified = results.filter(result => result.passed === true).length;
  return {passed: verified > 0 && results.every(result => result.passed !== false), verified, results};
}

function gradeResidual(workload, result, profile, candidate) {
  const staticVersion = staticProfiles[profile];
  if (!staticVersion) throw new Error('Unknown specialization profile');
  const matchingCases = workload.cases.filter(fixture =>
    (fixture.env?.[versionKey] ?? process.version) === staticVersion);
  const bytesBefore = Buffer.byteLength(JSON.stringify(result.modules[dispatchModule]));
  const bytesAfter = Buffer.byteLength(JSON.stringify(candidate));
  const semantics = gradeLower({...workload, cases: matchingCases}, dispatchModule, candidate, result.gold, result.modules);
  return {...semantics, bytesBefore, bytesAfter, passed: semantics.passed && bytesAfter < bytesBefore};
}

function verifySpecialization(workload, result) {
  const residuals = Object.fromEntries(Object.entries(staticProfiles).map(([id, version]) =>
    [id, specializeModule(result.modules[dispatchModule], {version})]));
  const profiles = Object.fromEntries(Object.entries(residuals).map(([id, residual]) =>
    [id, gradeResidual(workload, result, id, residual)]));
  const controls = {
    generic_candidate_rejected: !gradeResidual(workload, result, 'legacy', result.modules[dispatchModule]).passed,
    incompatible_profile_rejected: !gradeResidual(workload, result, 'legacy', residuals.current).passed,
  };
  return {profiles, controls, passed: Object.values(profiles).every(profile => profile.passed) && Object.values(controls).every(Boolean)};
}

function controls(workload, result) {
  const {gold, modules, profiles} = result;
  const worldChanged = structuredClone(gold);
  worldChanged['manual-and-normalize'].world.find(entry => entry.type === 'dir').mode = 0;
  const missingError = structuredClone(gold);
  missingError['ordinary-file-blocks'].calls[0] = {return: {$undefined: true}};
  const alwaysManual = compile('module.exports = {useNative: () => false, useNativeSync: () => false};');
  return {
    result_only_mutation_rejected: !gradeApply(gold, missingError).passed,
    filesystem_mode_mutation_rejected: !gradeApply(gold, worldChanged).passed,
    always_manual_mutation_rejected: !gradeLower(workload, dispatchModule, alwaysManual, gold, modules).passed,
    empty_candidate_rejected: !gradeApply(gold, {}).passed,
    all_modules_reached: Object.keys(modules).every(id =>
      Object.values(profiles).some(profile => profile.modules.includes(id))),
  };
}

function atomicWrite(path, contents) {
  const staging = `${path}.${process.pid}.tmp`;
  writeFileSync(staging, contents);
  renameSync(staging, path);
}

function exportCorpus(output) {
  mkdirSync(output, {recursive: true});
  const rows = {train: [], dev: []};
  const manifests = [];
  let failed = false;
  for (const workload of workloads) {
    try {
      const result = verify(workload);
      const {gold, profiles, failures, sources} = result;
      const manifest = {
        workload: workload.id, split: workload.split, cases: workload.cases.length,
        passed: Object.keys(gold).length, failures, profiles,
        sourceBytes: Object.values(sources).reduce((total, source) => total + Buffer.byteLength(source), 0),
        irBytes: Buffer.byteLength(JSON.stringify(result.modules)),
        sourceSha256: Object.fromEntries(Object.entries(sources).map(([id, source]) => [id, sha256(source)])),
      };
      manifests.push(manifest);
      console.log(`${workload.id}: ${manifest.passed}/${manifest.cases}`);
      if (failures.length) {
        failed = true;
        continue;
      }
      if (workload.id === 'mkdirp') {
        manifest.controls = controls(workload, result);
        manifest.specialization = verifySpecialization(workload, result);
        manifest.controls.verified_specialization = manifest.specialization.passed;
      }
      if (workload.id === 'is-odd') manifest.controls = {numeric_remainder_guard_observed: Object.values(profiles).some(p => p.numericRemainder > 0)};
      if (Object.values(manifest.controls ?? {}).includes(false)) {
        failed = true;
        continue;
      }
      rows[workload.split].push(...messages(workload, result));
    } catch (error) {
      failed = true;
      manifests.push({workload: workload.id, split: workload.split, failures: [{message: error.message}]});
      console.error(`${workload.id}: ${error.message}`);
    }
  }
  const files = {};
  for (const [split, data] of Object.entries(rows)) {
    const splitFile = `${split}.jsonl`;
    const contents = data.map(row => JSON.stringify(row) + '\n').join('');
    files[splitFile] = {rows: data.length, sha256: sha256(contents)};
    atomicWrite(join(output, splitFile), contents);
  }
  atomicWrite(join(output, 'verification.json'), JSON.stringify({node: process.version, files, provenance, workloads: manifests}, null, 2) + '\n');
  if (failed) process.exitCode = 1;
}

function gradeCandidate(workload, result, rowId, candidate) {
  const prefix = `${workload.id}:lower:`;
  if (rowId.startsWith(prefix)) return gradeLower(workload, rowId.slice(prefix.length), candidate, result.gold, result.modules);
  if (rowId === `${workload.id}:apply`) return gradeApply(result.gold, candidate);
  if (workload.id === 'mkdirp' && rowId.startsWith('mkdirp:specialize:')) {
    return gradeResidual(workload, result, rowId.split(':').at(-1), candidate);
  }
  if (['mkdirp:apply:current', 'mkdirp:apply:specialized'].includes(rowId)) {
    const gold = Object.fromEntries(workload.cases.filter(fixture => !fixture.env?.[versionKey])
      .map(fixture => [fixture.id, result.gold[fixture.id]]));
    return gradeApply(gold, candidate);
  }
  throw new Error('Unknown row');
}

function batchGrade(raw) {
  const verified = new Map();
  const verdicts = {};
  for (const [id, text] of Object.entries(raw)) {
    const workload = workloads.find(w => w.split === 'dev' && id.startsWith(`${w.id}:`));
    if (!workload) throw new Error('Unknown dev workload');
    let candidate;
    try {
      candidate = JSON.parse(text);
    } catch {
      verdicts[id] = {passed: false, error: 'invalid_json'};
      continue;
    }
    if (!verified.has(workload)) {
      const result = verify(workload, {baseline: false});
      if (result.failures.length) throw new Error(JSON.stringify(result.failures));
      verified.set(workload, result);
    }
    try {
      verdicts[id] = gradeCandidate(workload, verified.get(workload), id, candidate);
    } catch (error) {
      verdicts[id] = {passed: false, error: error.message};
    }
  }
  return verdicts;
}

function cli([command, ...args]) {
  if (command === 'export' && args.length === 1) return exportCorpus(resolve(args[0]));
  if (command === 'grade-batch' && !args.length) {
    console.log(JSON.stringify(batchGrade(JSON.parse(readFileSync(0, 'utf8')))));
    return;
  }
  if (command === 'grade' && args.length === 2) {
    const [rowId, path] = args;
    const workload = workloads.find(w => rowId.startsWith(`${w.id}:`));
    if (!workload) throw new Error('Unknown workload');
    let candidate;
    try {
      candidate = JSON.parse(readFileSync(path, 'utf8'));
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      console.log(JSON.stringify({passed: false, error: 'invalid_json'}, null, 2));
      process.exitCode = 1;
      return;
    }
    const result = verify(workload, {baseline: false});
    if (result.failures.length) throw new Error(JSON.stringify(result.failures));
    const verdict = gradeCandidate(workload, result, rowId, candidate);
    console.log(JSON.stringify(verdict, null, 2));
    if (!verdict.passed) process.exitCode = 1;
    return;
  }
  throw new Error('Usage: corpus.mjs export OUTPUT_DIR | corpus.mjs grade ROW_ID CANDIDATE_JSON');
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) cli(process.argv.slice(2));
