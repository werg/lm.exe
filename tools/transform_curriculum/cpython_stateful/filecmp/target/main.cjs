const fs = require('node:fs');
const {cmp, cmpfiles, cacheSize} = require('./comparison.cjs');
const {compareDirectory, report} = require('./directory.cjs');

function execute(request) {
  for (const [file, time] of Object.entries(request.mtimes ?? {})) {
    fs.utimesSync(file, time, time);
  }
  const {op, left, right, shallow = true} = request;
  switch (op) {
    case 'cmp':
      return cmp(left, right, shallow);
    case 'cmpfiles':
      return cmpfiles(left, right, request.names, shallow);
    case 'cache':
      return cacheSize(request.clear);
    default: {
      const depth = op === 'report' ? 0 : op === 'partial' ? 1 : Infinity;
      const tree = compareDirectory(left, right, shallow, request.ignore, request.hide, depth);
      return op === 'tree' ? tree : report(left, right, tree);
    }
  }
}

console.log(JSON.stringify(JSON.parse(fs.readFileSync(0, 'utf8')).map(execute)));
