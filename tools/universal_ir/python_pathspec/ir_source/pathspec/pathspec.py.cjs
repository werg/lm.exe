const normalize = require('./util.py').normalize;
const basic = require('./patterns/gitignore/basic.py');
const strict = require('./patterns/gitignore/spec.py');
const backend = require('./_backends/agg.py');

function build(lines, factory, gitSemantics, name) {
  const patterns = lines.filter(line => line !== '').map(line => factory.compile(line));
  const match = backend.select(patterns, gitSemantics, name);
  return function(file, separators) {
    const result = match(normalize(file, separators));
    return {file, include: result[0], index: result[1]};
  };
}

function fromLines(lines, pattern, backendName) {
  if (pattern === 'gitignore') return build(lines, basic, false, backendName);
  if (pattern === 'gitwildmatch') return build(lines, strict, false, backendName);
  const error = Error("'" + pattern + "'");
  error.name = 'KeyError';
  throw error;
}

module.exports = {build, fromLines};
