const fs = require('node:fs');
const {cmpfiles, type, join} = require('./comparison.cjs');

const ignored = ['RCS', 'CVS', 'tags', '.git', '.hg', '.bzr', '_darcs', '__pycache__'];

function compareDirectory(left, right, shallow, ignore, hide, depth) {
  const skip = new Set([...(ignore ?? ignored), ...(hide ?? ['.', '..'])]);
  const ls = dir => fs.readdirSync(dir).filter(name => !skip.has(name)).sort(
    (a, b) => Buffer.compare(Buffer.from(a), Buffer.from(b)));
  const left_list = ls(left);
  const right_list = ls(right);
  const leftNames = new Set(left_list);
  const rightNames = new Set(right_list);
  const common = left_list.filter(name => rightNames.has(name));
  const left_only = left_list.filter(name => !rightNames.has(name));
  const right_only = right_list.filter(name => !leftNames.has(name));
  const common_dirs = [];
  const common_files = [];
  const common_funny = [];
  for (const name of common) {
    let kind = common_funny;
    try {
      const a = fs.statSync(join(left, name), {bigint: true});
      const b = fs.statSync(join(right, name), {bigint: true});
      if (type(a) === type(b)) {
        if (a.isFile()) kind = common_files;
        if (a.isDirectory()) kind = common_dirs;
      }
    } catch (error) {
      if (!error.code) throw error;
    }
    kind.push(name);
  }
  const [same_files, diff_files, funny_files] = cmpfiles(left, right, common_files, shallow);
  const subdirs = Object.fromEntries(depth === 0 ? [] : common_dirs.map(name => [
    name, compareDirectory(join(left, name), join(right, name), shallow, ignore, hide, depth - 1),
  ]));
  return {left_list, right_list, left_only, right_only, common, common_dirs, common_files, common_funny,
    same_files, diff_files, funny_files, subdirs};
}

function repr(name) {
  const quote = name.includes("'") && !name.includes('"') ? '"' : "'";
  const escaped = Array.from(name, char => {
    if (char === quote || char === '\\') return '\\' + char;
    if (char === '\t') return '\\t';
    if (char === '\r') return '\\r';
    if (char === '\n') return '\\n';
    if (char !== ' ' && /[\p{C}\p{Z}]/u.test(char)) {
      const n = char.codePointAt(0);
      if (n <= 255) return '\\x' + n.toString(16).padStart(2, '0');
      if (n <= 65535) return '\\u' + n.toString(16).padStart(4, '0');
      return '\\U' + n.toString(16).padStart(8, '0');
    }
    return char;
  }).join('');
  return quote + escaped + quote;
}

function report(left, right, tree) {
  const lines = [`diff ${left} ${right}`];
  for (const [field, label] of [
    ['left_only', `Only in ${left}`], ['right_only', `Only in ${right}`],
    ['same_files', 'Identical files'], ['diff_files', 'Differing files'],
    ['funny_files', 'Trouble with common files'], ['common_dirs', 'Common subdirectories'],
    ['common_funny', 'Common funny cases'],
  ]) {
    if (tree[field].length) lines.push(`${label} : [${tree[field].map(repr).join(', ')}]`);
  }
  for (const name of tree.common_dirs) {
    if (Object.hasOwn(tree.subdirs, name)) {
      lines.push('', report(join(left, name), join(right, name), tree.subdirs[name]).slice(0, -1));
    }
  }
  return lines.join('\n') + '\n';
}

module.exports = {compareDirectory, report};
