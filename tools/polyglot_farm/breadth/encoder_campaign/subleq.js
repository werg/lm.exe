module.exports = function (program, input) {
  const tokens = program.trim().split(/\s+/);
  const memory = tokens.map(function (token) { return Number(token); });
  let counter = 0;
  let offset = 0;
  let output = '';
  for (let step = 0; step < input.max_steps; step++) {
    if (counter < 0 || counter >= memory.length) return {status: 'completed', output: output};
    if (counter + 2 >= memory.length) return {status: 'bad_program', output: output};
    const a = memory[counter];
    const b = memory[counter + 1];
    const c = memory[counter + 2];
    if (a === -1) {
      if (offset >= input.stdin.length) return {status: 'input_exhausted', output: output};
      memory[b] = input.stdin.charCodeAt(offset++);
      counter += 3;
    } else if (b === -1) {
      output += String.fromCharCode((memory[a] || 0) & 255);
      counter += 3;
    } else {
      const result = (memory[b] || 0) - (memory[a] || 0);
      memory[b] = result;
      counter = result <= 0 ? c : counter + 3;
    }
  }
  return {status: 'step_limit', output: output};
};
