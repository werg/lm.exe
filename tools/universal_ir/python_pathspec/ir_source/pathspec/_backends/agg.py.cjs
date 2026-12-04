const basic = require('./simple/pathspec.py');
const git = require('./simple/gitignore.py');
function select(patterns, gitSemantics, backend) {
  if (backend !== 'simple' && backend !== 'best') {
    const error = Error("Backend name='" + backend + "' is invalid.");
    error.name = 'ValueError';
    throw error;
  }
  return gitSemantics ? git.create(patterns) : basic.create(patterns);
}
module.exports = {select};
