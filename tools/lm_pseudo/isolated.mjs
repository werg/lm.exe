import {existsSync, realpathSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';

const root = fileURLToPath(new URL('../..', import.meta.url));

export function runIsolated(request) {
  const bwrap = '/usr/bin/bwrap';
  const node = realpathSync(process.execPath);
  const arguments_ = [
    '--unshare-all', '--die-with-parent', '--new-session', '--clearenv', '--cap-drop', 'ALL',
    '--ro-bind', node, '/bin/node',
    '--dev', '/dev', '--proc', '/proc', '--size', '16777216', '--tmpfs', '/tmp',
    '--setenv', 'TZ', 'UTC', '--setenv', 'LANG', 'C.UTF-8',
  ];
  for (const directory of ['/lib', '/lib64', '/usr/share/nodejs']) {
    if (existsSync(directory)) arguments_.push('--ro-bind', directory, directory);
  }
  for (const file of ['core.mjs', 'worker.mjs']) {
    arguments_.push('--ro-bind', `${root}/tools/lm_pseudo/${file}`, `/app/tools/lm_pseudo/${file}`);
  }
  arguments_.push('--ro-bind', `${root}/node_modules/acorn`, '/app/node_modules/acorn');
  arguments_.push('--chdir', '/tmp', '--', '/bin/node', '--jitless', '--no-global-search-paths', '--max-old-space-size=128', '/app/tools/lm_pseudo/worker.mjs');
  const result = spawnSync(bwrap, arguments_, {
    input: JSON.stringify(request), encoding: 'utf8', timeout: 5000, maxBuffer: 1024 * 1024, cwd: '/',
  });
  if (result.error || result.status !== 0) {
    throw new Error(`Isolated ${request.engine} execution failed: ${result.error ?? result.signal ?? result.stderr.trim()}`);
  }
  return JSON.parse(result.stdout);
}
