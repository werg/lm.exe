const regex = require('../../pattern.py');
const spec = require('../../patterns/gitignore/spec.py');
const helpers = require('../_utils.py');
function create(patterns) {
  const rules = helpers.enumerate(patterns);
  function match(file, ancestors) {
    let dir = null;
    let dirIndex = null;
    let include = null;
    let index = null;
    for (const rule of rules) {
      const p = rule[1];
      const result = regex.match(p, file);
      if (!result) continue;
      if (result.groups && result.groups.ps_d) {
        const positions = regex.directoryMatches(p, file, result, spec.marker);
        if (positions[0] && dir === null) {
          dir = p.include;
          dirIndex = rule[0];
        }
        if (positions[1] && include === null) {
          include = p.include;
          index = rule[0];
        }
      } else if (include === null) {
        include = p.include;
        index = rule[0];
      }
    }
    if (ancestors && (dir !== null || include !== null)) {
      let i = file.indexOf('/');
      while (i !== -1 && i + 1 < file.length) {
        const parent = match(file.slice(0, i + 1), false);
        if (parent[0]) return [true, parent[1]];
        i = file.indexOf('/', i + 1);
      }
    }
    if (include !== null) return [include, index];
    return dir ? [null, null] : [dir, dirIndex];
  }
  return function(file) { return match(file, true); };
}
module.exports = {create};
