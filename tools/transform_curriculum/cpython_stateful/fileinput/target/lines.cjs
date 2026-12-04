const { TextDecoder } = require('node:util');

function decode(bytes, encoding, errors) {
  switch (encoding) {
    case 'ascii':
      if (errors !== 'replace' && bytes.some(byte => byte > 127)) {
        throw new Error('Invalid ASCII input');
      }
      return Array.from(bytes, byte => byte > 127 ? '\uFFFD' : String.fromCharCode(byte)).join('');
    case 'latin-1':
      return bytes.toString('latin1');
    default:
      throw new Error(`Unsupported encoding ${encoding}`);
  }
}

function* lines(bytes, binary, encoding, errors, normalizeNewlines) {
  if (binary) {
    for (let start = 0; start < bytes.length;) {
      const index = bytes.indexOf(10, start);
      const end = index === -1 ? bytes.length : index + 1;
      yield bytes.subarray(start, end);
      start = end;
    }
    return;
  }
  const utf8 = encoding === 'utf-8' && new TextDecoder('utf-8', {
    fatal: errors !== 'replace', ignoreBOM: true,
  });
  let pending = '';
  for (let start = 0; start < bytes.length; start += 8192) {
    const chunk = bytes.subarray(start, start + 8192);
    const more = start + chunk.length < bytes.length;
    pending += utf8 ? utf8.decode(chunk, {stream: more}) : decode(chunk, encoding, errors);
    let next;
    while ((next = pending.search(normalizeNewlines ? /[\r\n]/ : /\n/)) !== -1) {
      const cr = pending[next] === '\r';
      if (cr && next + 1 === pending.length && more) break;
      yield pending.slice(0, next) + '\n';
      pending = pending.slice(next + (cr && pending[next + 1] === '\n' ? 2 : 1));
    }
  }
  if (pending) yield pending;
}

function encode(text, encoding, errors) {
  if (encoding === 'utf-8') return Buffer.from(text);
  const ceiling = encoding === 'ascii' ? 127 : 255;
  return Buffer.from(Array.from(text, character => {
    const code = character.codePointAt(0);
    if (code <= ceiling) return code;
    if (errors === 'replace') return 63;
    throw new Error(`Character cannot be encoded as ${encoding}`);
  }));
}

module.exports = { lines, encode };
