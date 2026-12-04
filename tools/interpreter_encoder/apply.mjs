#!/usr/bin/env node
import {createHash} from 'node:crypto';
import {existsSync, readFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {compile} from '../lm_pseudo/core.mjs';

const worker = fileURLToPath(new URL('./worker.mjs', import.meta.url));
const core = fileURLToPath(new URL('../lm_pseudo/core.mjs', import.meta.url));
const acorn = fileURLToPath(new URL('../../node_modules/acorn/dist/acorn.mjs', import.meta.url));

export function encode(format, source) {
  if (typeof source !== 'string' || Buffer.byteLength(source) > 16000) throw new Error('invalid source size');
  if (format === 'host-js') return {format, source};
  if (format === 'lm.pseudo/1') return {format, ir: compile(source)};
  throw new Error('unknown interpreter format');
}

export function digest(artifact) {
  return createHash('sha256').update(JSON.stringify(artifact)).digest('hex');
}

export function apply(artifact, programs) {
  // bwrap supplies a new network/PID namespace and an empty filesystem apart
  // from runtime dependencies. The Node permission model further restricts I/O.
  // prlimit protects the caller from unbounded output and excessive CPU use.
  const libraries = ['/lib', '/lib64', '/usr/share/nodejs'].filter(existsSync)
    .flatMap(dir => ['--ro-bind', dir, dir]);
  const command = ['--cpu=2', '--as=1610612736', '--fsize=1048576', '--nofile=64', '--',
    '/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
    ...libraries, '--ro-bind', '/usr/bin/node', '/node',
    '--ro-bind', worker, '/app/interpreter_encoder/worker.mjs',
    '--ro-bind', core, '/app/lm_pseudo/core.mjs',
    '--ro-bind', acorn, '/app/node_modules/acorn/dist/acorn.mjs',
    '--ro-bind', fileURLToPath(new URL('../../node_modules/acorn/package.json', import.meta.url)),
    '/app/node_modules/acorn/package.json',
    '/node', '--max-old-space-size=96', '--permission', '--allow-fs-read=/app',
    '/app/interpreter_encoder/worker.mjs',
  ];
  return programs.map(program => {
    const input = JSON.stringify({artifact, program});
    const result = spawnSync('/usr/bin/prlimit', command,
      {input, encoding: 'utf8', timeout: 2500, maxBuffer: 65536});
    if (result.error || result.status !== 0) return {error: 'isolated_worker_failed'};
    try { return JSON.parse(result.stdout); } catch { return {error: 'invalid_worker_output'}; }
  });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const request = JSON.parse(readFileSync(0, 'utf8'));
  const artifact = request.artifact || encode(request.format, request.source);
  console.log(JSON.stringify({artifact_digest: digest(artifact), results: apply(artifact, request.programs)}));
}
