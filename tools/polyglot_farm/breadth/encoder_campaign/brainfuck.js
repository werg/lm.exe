module.exports = function (program, input) {
  const code = program.split('').filter(function (command) { return '<>+-,.[]'.includes(command); });
  const jumps = {};
  const nesting = [];
  for (let i = 0; i < code.length; i++) {
    if (code[i] === '[') nesting.push(i);
    if (code[i] === ']') {
      if (!nesting.length) return {status: 'bad_program', output: ''};
      const start = nesting.pop();
      jumps[start] = i;
      jumps[i] = start;
    }
  }
  if (nesting.length) return {status: 'bad_program', output: ''};
  const cells = {};
  const modulus = 256;
  let pointer = 0;
  let offset = 0;
  let output = '';
  let i = 0;
  let steps = 0;
  while (i < code.length && steps < input.max_steps) {
    const command = code[i];
    const value = cells[pointer] || 0;
    steps++;
    if (command === '>') pointer++;
    if (command === '<') pointer--;
    if (command === '+') cells[pointer] = (value + 1) % modulus;
    if (command === '-') cells[pointer] = (value + modulus - 1) % modulus;
    if (command === '.') output += String.fromCharCode(value % 256);
    if (command === ',') {
      if (offset >= input.stdin.length) return {status: 'input_exhausted', output: output};
      cells[pointer] = input.stdin.charCodeAt(offset++);
    }
    if (command === '[' && value === 0 || command === ']' && value !== 0) i = jumps[i];
    i++;
  }
  return {status: i === code.length ? 'completed' : 'step_limit', output: output};
};
