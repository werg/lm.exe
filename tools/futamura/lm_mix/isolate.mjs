import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

export function isolated(module, cases, worlds) {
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
  const child = spawnSync('/usr/bin/bwrap', [...mounts, '--chdir', '/tmp', '--', '/bin/node',
    '--no-global-search-paths', '--max-old-space-size=256', '/app/tools/futamura/lm_mix/stage-worker.mjs'],
    {input: JSON.stringify({module, cases, worlds}), encoding: 'utf8', timeout: 45_000, maxBuffer: 8 * 1024 * 1024});
  if (child.status !== 0) throw new Error(child.stderr || String(child.error ?? 'isolated stage failed'));
  return JSON.parse(child.stdout);
}
