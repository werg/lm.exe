'use strict';

const fs = require('node:fs');
const path = require('node:path').posix;
const {parsePatch, applyPatch} = require('./lib/index.js');

function relative(name, prefix) {
  const file = name.startsWith(prefix) ? name.slice(prefix.length) : name;
  if (!file || file === '.' || path.isAbsolute(file) ||
      path.normalize(file) !== file || file.split('/').includes('..')) {
    throw new Error('invalid patch path');
  }
  return file;
}

function apply(filename) {
  const changes = parsePatch(fs.readFileSync(filename, 'utf8'));
  if (!changes.length) return false;
  const pending = new Map();
  for (const change of changes) {
    const file = relative(change.oldFileName, 'a/');
    if (relative(change.newFileName, 'b/') !== file || pending.has(file)) return false;
    const applied = applyPatch(fs.readFileSync(file, 'utf8'), change, {fuzzFactor: 0});
    if (applied === false) return false;
    pending.set(file, applied);
  }
  for (const [file, contents] of pending) fs.writeFileSync(file, contents);
  return true;
}

try {
  for (const filename of process.argv.slice(2)) {
    if (!apply(filename)) {
      process.exitCode = 1;
      break;
    }
  }
} catch {
  process.exitCode = 1;
}
