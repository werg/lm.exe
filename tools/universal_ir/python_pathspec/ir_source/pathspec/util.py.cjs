const pattern = require('./pattern.py');
function normalize(file, separators) {
  for (const sep of separators ?? []) file = file.split(sep).join('/');
  file = file.replace(/\/(?:\.\/|\/)+/g, '/');
  while (file.startsWith('./')) file = file.slice(2);
  if (file.startsWith('/')) file = file.slice(1);
  return file;
}
function lastMatch(rules, file) {
  for (const rule of rules) {
    if (pattern.match(rule[1], file)) return [rule[1].include, rule[0]];
  }
  return [null, null];
}
function treeFiles(root) {
  const fs = require('fs');
  const files = [];
  function descend(prefix) {
    for (const entry of fs.readdirSync(root + '/' + prefix, {withFileTypes: true})) {
      const file = prefix + entry.name;
      if (entry.isDirectory()) descend(file + '/');
      else if (entry.isFile()) files.push(file);
    }
  }
  descend('');
  return files.sort();
}
module.exports = {normalize, lastMatch, treeFiles};
