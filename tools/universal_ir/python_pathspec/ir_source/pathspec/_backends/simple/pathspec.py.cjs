const util = require('../../util.py');
const helpers = require('../_utils.py');
function create(patterns) {
  const rules = helpers.enumerate(patterns);
  return function(file) { return util.lastMatch(rules, file); };
}
module.exports = {create};
