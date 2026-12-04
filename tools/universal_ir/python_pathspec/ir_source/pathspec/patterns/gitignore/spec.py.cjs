const base = require('./base.py');
function compile(line) {
  let text = base.trim(line);
  if (text.startsWith('#')) return null;
  const include = !text.startsWith('!');
  if (!include) text = text.slice(1);
  if (!text || text === '/') return null;
  const original = base.segments(text);
  const end = original.length - 1;
  const dir = original[end] === '';
  if (original[0] === '\\' || (dir && base.endingEscape(original[end - 1]))) return null;
  const descendant = dir && end > 1 && original[end - 1] === '**' &&
    original.slice(0, -2).some(part => part !== '' && part !== '**');
  const parts = base.normalization(original);
  const path = parts.join('/');
  let regex;
  if (dir && (path === '**' || (path === '**/*/**' && !descendant))) regex = base.marker;
  else if (path === '**' || path === '**/*') regex = base.prefix + '[^/]+(?:' + base.marker + '|' + base.strictEnd + ')';
  else regex = base.translate(parts, dir, descendant, true);
  return regex === null ? null : {include, regex};
}
module.exports = {compile, marker: base.marker};
