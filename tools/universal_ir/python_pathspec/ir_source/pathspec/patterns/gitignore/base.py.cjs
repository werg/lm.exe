const classes = {
  alnum:'0-9A-Za-z', alpha:'A-Za-z', blank:'\\t ', cntrl:'\\x00-\\x1f\\x7f',
  digit:'0-9', graph:'\\x21-\\x2e\\x30-\\x7e', lower:'a-z', print:'\\x20-\\x2e\\x30-\\x7e',
  punct:'!-.:-@\\[-`{-~', space:'\\t\\n\\r ', upper:'A-Z', xdigit:'0-9A-Fa-f',
};

function escape(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function endingEscape(text) {
  const match = text.match(/\\+$/);
  return match !== null && match[0].length % 2 === 1;
}

function trim(text) {
  text = text.replace(/\n$/, '').replace(/\r$/, '');
  const match = text.match(/ +$/);
  if (!match) return text;
  const prefix = text.slice(0, -match[0].length);
  return endingEscape(prefix) ? prefix + ' ' : prefix;
}

function bracketEnd(text, start) {
  let i = start + 1;
  if (text[i] === '!' || text[i] === '^') i++;
  if (text[i] === ']') i++;
  while (i < text.length) {
    if (text[i] === ']') return i;
    if (text[i] === '\\') i += 2;
    else if (text.slice(i, i + 2) === '[:') {
      const close = text.indexOf(':]', i + 2);
      if (close < 0) return -1;
      i = close + 2;
    } else i++;
  }
  return -1;
}

function segments(text) {
  const parts = [];
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '\\' && i + 1 < text.length && text[i + 1] !== '/') i++;
    else if (text[i] === '[') {
      const end = bracketEnd(text, i);
      if (end >= 0) i = end;
    } else if (text[i] === '/') {
      parts.push(text.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(text.slice(start));
  if (parts[0].includes('/') && (parts.length === 1 || (parts.length === 2 && parts[1] === ''))) parts.unshift('');
  return parts.map(part => part.replace(/\*{3,}/g, '**'));
}

function bracket(text) {
  let negate = text[0] === '!' || text[0] === '^';
  if (negate) text = text.slice(1);
  let body = '';
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (text.slice(i, i + 2) === '[:') {
      const close = text.indexOf(':]', i + 2);
      const name = text.slice(i + 2, close);
      if (!Object.hasOwn(classes, name)) return null;
      body += classes[name];
      i = close + 1;
    } else if (char === '\\' && i + 1 < text.length) {
      i++;
      if (text[i] !== '/') body += escape(text[i]).replace('-', '\\-');
    } else if (char !== '/') {
      body += char === ']' || char === '[' || char === '^' ? '\\' + char : char;
    }
  }
  if (!negate && !body) return false;
  const result = '(?!/)[' + (negate ? '^' + body : body) + ']';
  try {
    ''.match(result);
    return result;
  } catch (error) {
    return null;
  }
}

function segmentGlob(text, literal) {
  let result = '';
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char === '\\') {
      if (++i === text.length) return null;
      result += escape(text[i]);
    } else if (char === '*') result += '[^/]*';
    else if (char === '?') result += '(?:[\\uD800-\\uDBFF][\\uDC00-\\uDFFF]|[^/\\uD800-\\uDFFF])';
    else if (char === '[') {
      const end = bracketEnd(text, i);
      if (end === -1) {
        if (!literal) return null;
        result += '\\[';
      } else {
        const expression = bracket(text.slice(i + 1, end));
        if (expression === false || (expression === null && !literal)) return null;
        result += expression === null ? escape(text.slice(i, end + 1)) : expression;
        i = end;
      }
    } else result += escape(char);
  }
  return result;
}

function normalization(parts) {
  if (parts[0] === '') parts.shift();
  else if (parts.length === 1 || (parts.length === 2 && parts[1] === '')) {
    if (parts[0] !== '**') parts.unshift('**');
  }
  if (parts[parts.length - 1] === '') parts[parts.length - 1] = '**';
  return parts.filter((part, i) => part !== '**' || i === 0 || parts[i - 1] !== '**');
}

const prefix = '^(?:[\\s\\S]+/)?';
const strictEnd = '(?![\\s\\S])';
const marker = '(?<ps_d>/)';

function translate(parts, directory, descendant, strict) {
  let source = '';
  let slash = false;
  const end = parts.length - 1;
  for (let i = 0; i <= end; i++) {
    let part = parts[i];
    if (i < end && endingEscape(part) && !(strict && part === '**\\')) part = part.slice(0, -1);
    if (part === '**') {
      if (i === 0) source += prefix;
      else if (i < end) {
        source += '(?:/[\\s\\S]+)?';
        slash = true;
      } else if (!directory) source += '/[^/]';
      else if (!strict) source += '/';
      else source += (descendant ? '/[\\s\\S]+' : '') + marker;
    } else {
      if (i === 0) source += '^';
      if (slash) source += '/';
      const regex = part === '*' ? '[^/]+' :
        strict && part === '**\\' && i < end ? '[\\s\\S]+' : segmentGlob(part, !strict);
      if (regex === null) return null;
      source += regex;
      if (i === end) {
        if (strict) source += '(?:' + marker + '|' + strictEnd + ')';
        else if (part === '*') source += '/?' + strictEnd;
        else source += '(?:/|' + strictEnd + ')';
      }
      slash = true;
    }
  }
  return source;
}

module.exports = {trim, segments, endingEscape, normalization, translate, prefix, strictEnd, marker};
