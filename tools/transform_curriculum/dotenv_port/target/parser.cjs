const escapes = {'\\':'\\', "'":"'", '"':'"', a:'\x07', b:'\b', f:'\f', n:'\n', r:'\r', t:'\t', v:'\v'};

function parse(text) {
  const bindings = [];
  let pos = 0, line = 1;
  function read(pattern) {
    pattern.lastIndex = pos;
    const match = pattern.exec(text);
    if (!match) throw new SyntaxError('invalid binding');
    pos = pattern.lastIndex;
    line += (match[0].match(/\r\n|\n|\r/g) || []).length;
    return match[1];
  }
  while (pos < text.length) {
    const start = pos, startLine = line;
    let key = null, value = null, error = false;
    try {
      read(/\s*/uy);
      if (pos < text.length) {
        read(/(?:export[^\S\r\n]+)?/uy);
        if (text[pos] === "'") key = read(/'([^']+)'/uy);
        else if (text[pos] !== '#') key = read(/([^=#\s]+)/uy);
        read(/[^\S\r\n]*/uy);
        if (text[pos] === '=') {
          read(/=[^\S\r\n]*/uy);
          if (text[pos] === "'") {
            value = read(/'((?:\\'|[^'])*)'/uy).replace(/\\([\\'])/g, (_, c) => escapes[c]);
          } else if (text[pos] === '"') {
            value = read(/"((?:\\"|[^"])*)"/uy).replace(/\\([\\'"abfnrtv])/g, (_, c) => escapes[c]);
          } else {
            value = read(/([^\r\n]*)/uy).replace(/\s+#.*/u, '').trimEnd();
          }
        }
        read(/(?:[^\S\r\n]*#[^\r\n]*)?/uy);
        read(/[^\S\r\n]*(?:\r\n|\n|\r|$)/uy);
      }
    } catch (e) {
      if (!(e instanceof SyntaxError)) throw e;
      read(/[^\r\n]*(?:\r|\n|\r\n)?/uy);
      error = true;
      key = value = null;
    }
    bindings.push([key, value, text.slice(start, pos), startLine, error]);
  }
  return bindings;
}
module.exports = {parse};
