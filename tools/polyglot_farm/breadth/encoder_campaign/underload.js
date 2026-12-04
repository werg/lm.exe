module.exports = function (program, input) {
  const stack = [];
  let output = '';
  let ip = 0;
  let steps = 0;
  while (ip < program.length && steps < input.max_steps) {
    steps++;
    const command = program[ip++];
    if (command === '(') {
      let depth = 1;
      const start = ip;
      while (depth > 0 && ip < program.length) {
        const next = program[ip++];
        if (next === '(') depth++;
        if (next === ')') depth--;
      }
      if (depth !== 0) return {status: 'bad_program', output: output};
      stack.push(program.slice(start, ip - 1));
    } else if (command === ':' && stack.length > 0) {
      stack.push(stack[stack.length - 1]);
    } else if (command === '~' && stack.length > 1) {
      const first = stack.pop();
      const second = stack.pop();
      stack.push(first, second);
    } else if (command === '*' && stack.length > 1) {
      const right = stack.pop();
      const left = stack.pop();
      stack.push(left + right);
    } else if ((command === '!' || command === 'a' || command === '^' || command === 'S') && stack.length > 0) {
      const top = stack.pop();
      if (command === 'a') stack.push('(' + top + ')');
      if (command === 'S') output += top;
      if (command === '^') {
        program = top + program.slice(ip);
        ip = 0;
      }
    } else if (':~*!a^S'.includes(command)) {
      return {status: 'bad_program', output: output};
    }
    if (program.length > 100000 || output.length > 16000) return {status: 'step_limit', output: output};
  }
  return {status: ip === program.length ? 'completed' : 'step_limit', output: output};
};
