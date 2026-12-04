const fs = require('fs');
const util = require('./util.py');
const paths = require('./pathspec.py');
const git = require('./gitignore.py');
function check(syntax, lines, files, options = {}) {
  const backend = options.backend ?? 'simple';
  const inspect = syntax === 'git' ? git.fromLines(lines, backend) : paths.fromLines(lines, syntax, backend);
  return files.map(file => inspect(file, options.separators));
}
function select(syntax, lines, files, options = {}) {
  const checks = check(syntax, lines, files, options);
  return checks.filter(result => Boolean(result.include) !== Boolean(options.negate)).map(result => result.file);
}
function fromFile(syntax, path, files, options = {}) {
  const lines = fs.readFileSync(path, 'utf8').match(/[^\n]*\n|[^\n]+$/g) ?? [];
  return check(syntax, lines, files, options);
}
function checkTree(syntax, path, root, options = {}) {
  return fromFile(syntax, path, util.treeFiles(root), options);
}
module.exports = {check, select, fromFile, checkTree};
