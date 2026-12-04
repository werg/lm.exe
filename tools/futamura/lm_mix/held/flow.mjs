import {createHash} from 'node:crypto';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {compile} from '../../../lm_pseudo/core.mjs';
import {closureConvert} from '../pointer-closure.mjs';
import {isolated} from '../isolate.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const sha = raw => createHash('sha256').update(raw).digest('hex');
const EVIDENCE = path.join(HERE, '../evidence');
const HELD = path.join(HERE, 'evidence');
const [action, output] = process.argv.slice(2);
const work = path.resolve(output);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const stages = {};

function read(file) { return JSON.parse(fs.readFileSync(file, 'utf8')); }
function archived(file, name, expected) {
  const cmd = spawnSync('tar', ['-xOJf', path.join(EVIDENCE, file), name + '.ir.json'], {
    encoding: 'utf8', timeout: 15_000, maxBuffer: 8 * 1024 * 1024,
  });
  const raw = cmd.stdout.trimEnd();
  if (cmd.status !== 0 || sha(raw) !== expected) throw new Error('archive changed: ' + name);
  return JSON.parse(raw);
}
function freeze(name, module) {
  const raw = JSON.stringify(module);
  fs.writeFileSync(path.join(work, name + '.ir.json'), raw + '\n');
  stages[name] = {sha256: sha(raw), bytes: Buffer.byteLength(raw)};
}
function invoke(fn, args) {
  const [record] = isolated(fn, [args]);
  return record.result;
}
function stage(name, fn, args) {
  const result = invoke(fn, args);
  freeze(name, result);
  return result;
}
function reject(body) {
  try {
    body();
  } catch (error) {
    if (!String(error).includes('unexpected static binding')) throw error;
    return 'unexpected static binding';
  }
  throw new Error('wrong stage was accepted');
}

if (action === 'compile') {
  fs.mkdirSync(work, {recursive: true});
  const description = fs.readFileSync(path.join(HELD, 'description.txt'), 'utf8');
  const source = fs.readFileSync(path.join(HELD, 'encoded-interpreter.cjs'), 'utf8');
  const pointer = read(path.join(EVIDENCE, 'pointer-observed.json'));
  if (sha(description) !== pointer.sampler.prompt_sha256) throw new Error('the recorded encoder description changed');
  if (sha(source) !== '608924320d8236bcf0e03ec6819662fa232d4bd2cfd3cb5f352dbe4a39875f1a') {
    throw new Error('the recorded encoder output changed');
  }
  const exact = input.candidate?.stage === 'interpreter'
    ? (typeof input.candidate.artifact === 'string' ? compile(input.candidate.artifact) : input.candidate.artifact)
    : compile(source);
  const referenceRun = input.candidate == null;
  if (referenceRun && sha(JSON.stringify(exact) + '\n') !== pointer.sampled_ir_sha256) {
    throw new Error('the recorded source no longer lowers to the frozen shared IR');
  }
  const normalized = closureConvert(exact);
  freeze('interpreter', exact);
  freeze('lifted', normalized);
  if (referenceRun && stages.lifted.sha256 !== pointer.stages['pointer-lifted'].sha256) {
    throw new Error('lifted interpreter changed');
  }
  const old = read(path.join(EVIDENCE, 'observed.json'));
  const G = input.candidate?.stage === 'generator' ? input.candidate.artifact :
    archived('artifacts.tar.xz', 'f3-generator', old.stages['f3-generator'].sha256);
  const M = archived('artifacts.tar.xz', 'mix', old.sources.mix.sha256);
  const direct = referenceRun ? stage('f2-compiler', M, [M, {program: normalized}]) : null;
  const derived = input.candidate?.stage === 'compiler' ? input.candidate.artifact :
    stage('f3-compiler', G, [{program: normalized}]);
  if (input.candidate?.stage === 'compiler') freeze('f3-compiler', derived);
  if (referenceRun && (stages['f2-compiler'].sha256 !== stages['f3-compiler'].sha256 ||
      stages['f3-compiler'].sha256 !== pointer.stages['f3-compiler'].sha256)) {
    throw new Error('the frozen generator no longer produces the qualified compiler');
  }

  for (const [name, reference] of Object.entries(input.refs)) {
    const bindings = {reference};
    if (referenceRun) {
      stage(name + '-f1', M, [normalized, bindings]);
      stage(name + '-f2', direct, [bindings]);
    }
    const target = input.candidate?.stage === 'target' ? input.candidate.artifact :
      stage(name + '-f3', derived, [bindings]);
    if (input.candidate?.stage === 'target') freeze(name + '-f3', target);
    if (referenceRun && new Set(['f1', 'f2', 'f3'].map(route => stages[name + '-' + route].sha256)).size !== 1) {
      throw new Error('projection paths disagree for ' + name);
    }
    const definition = target.body.find(node => node.op === 'define' && node.name === target.entry);
    if (JSON.stringify(definition?.params.map(param => param.name)) !== '["document"]' ||
        JSON.stringify(target).includes(reference)) {
      throw new Error('compiled target carries its original reference argument or has the wrong interface');
    }
  }
  if (!referenceRun) {
    fs.writeFileSync(path.join(work, 'stages.json'), JSON.stringify({stages}) + '\n');
  } else {
    const mixwell = read(path.join(EVIDENCE, 'mixwell-observed.json'));
    const wrongInterpreter = archived('mixwell-artifacts.tar.xz', 'mixwell-interpreter',
                                      mixwell.stages['mixwell-interpreter'].sha256);
    const wrongCompiler = archived('mixwell-artifacts.tar.xz', 'mixwell-f3-compiler',
                                   mixwell.stages['mixwell-f3-compiler'].sha256);
    const [reference] = Object.values(input.refs);
    const candidate = stage('wrong-interpreter-compiler', G, [{program: wrongInterpreter}]);
    const controls = {
      compiler_used_as_generator: reject(() => invoke(derived, [{program: normalized}])),
      wrong_interpreter_through_generator: reject(() => invoke(candidate, [{reference}])),
      wrong_compiler_artifact: reject(() => invoke(wrongCompiler, [{reference}])),
    };
    fs.writeFileSync(path.join(work, 'stages.json'), JSON.stringify({
      stages, controls, frozen_generator_sha256: old.stages['f3-generator'].sha256,
      description_sha256: sha(description), encoded_source_sha256: sha(source),
    }, null, 2) + '\n');
  }
} else if (action === 'apply') {
  // Compilation completed in a separate invocation, before this worker reads
  // any document. The shared runtime receives one executable module at a time.
  const docs = input.docs.map(file => read(file));
  const report = read(path.join(work, 'stages.json'));
  function load(name) {
    const raw = fs.readFileSync(path.join(work, name + '.ir.json'), 'utf8').trimEnd();
    if (sha(raw) !== report.stages[name].sha256) throw new Error('compiled artifact changed: ' + name);
    return JSON.parse(raw);
  }
  const observe = result => Object.hasOwn(result, 'result') ? {value: result.result} : {missing: true};
  const results = {};
  for (const [name, reference] of Object.entries(input.refs)) {
    results[name] = {
      encoded: isolated(load('interpreter'), docs.map(doc => [reference, doc])).map(observe),
      target: isolated(load(name + '-f3'), docs.map(doc => [doc])).map(observe),
    };
  }
  const control = input.controls ? isolated(load('rate-limit-f3'), docs.map(doc => [doc])).map(observe) : null;
  process.stdout.write(JSON.stringify({results, wrong_target: control}));
} else {
  throw new Error('expected compile or apply');
}
