const base = require('./base.py');
function compile(line) {
  let text = base.trim(line);
  if (text.startsWith('#')) return null;
  const include = !text.startsWith('!');
  if (!include) text = text.slice(1);
  if (!text) return null;
  const original = base.segments(text);
  const dir = text !== '/' && original[original.length - 1] === '';
  const parts = base.normalization(original);
  let regex;
  if (parts.length === 1 && parts[0] === '**') regex = dir ? '/' : '[\\s\\S]';
  else if (parts.join('/') === '**/*') regex = '[\\s\\S]';
  else if (parts.join('/') === '**/*/**') regex = '/';
  else regex = base.translate(parts, dir, false, false);
  return regex === null ? null : {include, regex};
}
module.exports = {compile};
