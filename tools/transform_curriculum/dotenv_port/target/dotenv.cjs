const fs = require('node:fs');
const {parse} = require('./parser.cjs');

function bindings(text) {
  const rows = parse(text);
  for (const row of rows) {
    if (row[4]) console.error('python-dotenv could not parse statement starting at line ' + row[3]);
  }
  return rows;
}
function values(text, env, interpolate, override = true) {
  const result = Object.create(null);
  for (const [key, val] of bindings(text)) {
    if (key === null) continue;
    const scope = override ? {...env, ...result} : {...result, ...env};
    result[key] = val === null || !interpolate ? val : val.replace(
      /\$\{([^}:]*)(?::-([^}]*))?\}/g,
      (_, name, fallback) => Object.hasOwn(scope, name) ? (scope[name] ?? '') : (fallback ?? ''));
  }
  return result;
}
function execute(req) {
  const {op, key, value, path, text} = req;
  const env = process.env;
  const encoding = req.encoding === 'latin-1' ? 'latin1' : 'utf8';
  if (op === 'parse') return parse(text);
  if (op === 'values') return values(text, env, req.interpolate);
  const exists = fs.existsSync(path);
  const body = exists ? fs.readFileSync(path, encoding).replace(/\r\n|\r/g, '\n') : '';
  if (op === 'load') {
    const data = values(body, env, true, req.override);
    for (const [name, val] of Object.entries(data)) {
      if (val !== null && (req.override || !Object.hasOwn(process.env, name))) process.env[name] = val;
    }
    return [Object.keys(data).length > 0, {...process.env}];
  }
  if (op === 'get') {
    const data = values(body, env, true);
    if (!Object.hasOwn(data, key)) console.error('Key ' + key + ' not found in ' + path + '.');
    return data[key] ?? null;
  }
  if (op === 'unset' && !exists) {
    console.error("Can't delete from " + path + " - it doesn't exist.");
    return [null, key];
  }
  if (op !== 'set' && op !== 'unset') throw new Error('unknown operation');
  let replacement = '';
  if (op === 'set') {
    const mode = req.quote ?? 'always';
    const quote = mode === 'always' || (mode === 'auto' && !/^[\p{L}\p{N}]+$/u.test(value));
    const encoded = quote ? "'" + value.replaceAll("'", "\\'") + "'" : value;
    replacement = (req.export ? 'export ' : '') + key + '=' + encoded + '\n';
  }
  let output = '', found = false;
  for (const row of bindings(body)) {
    if (row[0] === key) { output += replacement; found = true; }
    else output += row[2];
  }
  if (op === 'set' && !found) output += (output && !output.endsWith('\n') ? '\n' : '') + replacement;
  const dir = fs.mkdtempSync(require('node:path').join(require('node:path').dirname(path), '.dotenv-'));
  const temp = dir + '/replacement';
  try {
    fs.writeFileSync(temp, output, {encoding, mode:0o600});
    fs.renameSync(temp, path);
  } finally { fs.rmSync(dir, {recursive:true, force:true}); }
  if (op === 'unset' && !found) console.error("Key " + key + " not removed from " + path + " - key doesn't exist.");
  return op === 'set' ? [true, key, value] : [found || null, key];
}
module.exports = {execute};
