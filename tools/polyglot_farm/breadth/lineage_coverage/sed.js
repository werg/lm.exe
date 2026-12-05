module.exports = function (program, input) {
  function substitute(line, pattern, replacement, flags) {
    const source = flags.includes('I') ? line.toLowerCase() : line;
    const search = flags.includes('I') ? pattern.toLowerCase() : pattern;
    function match(pos, token) {
      if (token === search.length) return pos;
      const symbol = search[token];
      if (symbol === '^' && token === 0) return pos === 0 ? match(pos, token + 1) : -1;
      if (symbol === '$' && token + 1 === search.length) return pos === source.length ? pos : -1;
      if (search[token + 1] === '*') {
        let end = pos;
        while (end < source.length && (symbol === '.' || source[end] === symbol)) end++;
        while (end >= pos) {
          const result = match(end--, token + 2);
          if (result >= 0) return result;
        }
        return -1;
      }
      return pos < source.length && (symbol === '.' || source[pos] === symbol) ? match(pos + 1, token + 1) : -1;
    }
    let result = '';
    let start = 0;
    let previousEnd = -1;
    let hit = false;
    for (let pos = 0; pos <= source.length; pos++) {
      const end = match(pos, 0);
      if (end < 0 || (end === pos && pos === previousEnd)) continue;
      hit = true;
      result += line.slice(start, pos) + replacement;
      start = end;
      previousEnd = end;
      if (!flags.includes('g')) break;
      if (end > pos) pos = end - 1;
    }
    return [result + line.slice(start), hit];
  }
  let output = '';
  let hold = '';
  const lines = input.stdin.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i];
    const end = i + 1 < lines.length || input.stdin.endsWith('\n') ? '\n' : '';
    let deleted = false;
    for (const raw of program.split('\n')) {
      const part = raw.trim();
      const address = part.match(/^(\d+|\$)?\s*(.*)$/);
      if (address[1] && (address[1] === '$' ? i !== lines.length - 1 : i + 1 !== Number(address[1]))) continue;
      const cmd = address[2];
      if (cmd === '') continue;
      if (cmd === 'd') { deleted = true; break; }
      if (cmd === 'p') output += line + end;
      else if (cmd === 'h') hold = line;
      else if (cmd === 'H') hold += '\n' + line;
      else if (cmd === 'g') line = hold;
      else if (cmd === 'G') line += '\n' + hold;
      else if (cmd === 'x') { const swap = line; line = hold; hold = swap; }
      else if (cmd[0] === 's') {
        const fields = cmd.slice(2).split(cmd[1]);
        const changed = substitute(line, fields[0], fields[1], fields[2]);
        line = changed[0];
        if (changed[1] && fields[2].includes('p')) output += line + end;
      } else throw Error('command');
    }
    if (!deleted && !input.quiet) output += line + end;
  }
  return output;
};
