const spec = require('./patterns/gitignore/spec.py');
const pathspec = require('./pathspec.py');
function fromLines(lines, backend) {
  return pathspec.build(lines, spec, true, backend);
}
module.exports = {fromLines};
