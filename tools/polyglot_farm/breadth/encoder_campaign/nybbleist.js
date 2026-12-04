module.exports = function (program, input) {
  const code = program.replace(/\s+/g, '');
  const labels = {};
  const glyphs = '0123456789ABCDEFXY';
  const registers = {X: 0, Y: 0};
  const get = function (token) {
    return token === 'X' || token === 'Y' ? registers[token] : parseInt(token, 16);
  };
  const emit = [];
  let incoming = 0;
  let steps = 0;
  const highFirst = true;
  for (let i = 0; i < code.length; i++) {
    if (code[i] === ':') labels[code[++i]] = i + 1;
  }
  let ip = 0;
  let status = 'completed';
  while (ip < code.length && steps < input.max_steps) {
    steps++;
    const command = code[ip++];
    if (command === '@') break;
    if (command === ':') {
      ip++;
    } else if (command === '#') {
      const name = get(code[ip++]).toString(16).toUpperCase();
      if (!Object.hasOwn(labels, name)) return {status: 'bad_program', output: ''};
      ip = labels[name];
    } else if (command === '?') {
      const byte = input.stdin.charCodeAt(Math.floor(incoming / 2));
      if (incoming >= input.stdin.length * 2) {
        status = 'input_exhausted';
        break;
      }
      registers[code[ip++]] = incoming++ % 2 === 0 ? byte >> 4 : byte & 15;
    } else if (command === '!') {
      while (ip < code.length && glyphs.includes(code[ip])) emit.push(get(code[ip++]));
    } else if (command === '-') {
      const name = code[ip++];
      registers[name] = (registers[name] - get(code[ip++])) & 15;
    } else {
      return {status: 'bad_program', output: ''};
    }
  }
  let output = '';
  for (let n = 0; n < emit.length; n += 2) {
    const first = emit[n];
    const second = emit[n + 1] || 0;
    output += String.fromCharCode(highFirst ? first * 16 + second : second * 16 + first);
  }
  return {status: steps === input.max_steps ? 'step_limit' : status, output: output};
};
