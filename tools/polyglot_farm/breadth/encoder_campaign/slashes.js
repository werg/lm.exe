module.exports = function (program, input) {
  let output = '';
  let steps = 0;
  let index = 0;
  const firstMatch = true;
  const field = function () {
    let text = '';
    while (index < program.length) {
      let token = program[index++];
      if (token === '/') return text;
      if (token === '\\') {
        if (index >= program.length) return null;
        token = program[index++];
      }
      text += token;
    }
    return null;
  };
  while (index < program.length && steps < input.max_steps) {
    steps++;
    const token = program[index++];
    if (token === '\\') {
      if (index < program.length) output += program[index++];
    } else if (token !== '/') {
      output += token;
    } else {
      const match = field();
      const replacement = field();
      if (match === null || replacement === null) break;
      if (match === '') return {status: 'step_limit', output: output};
      let changed = program.slice(index);
      let at = changed.indexOf(match);
      while (at >= 0 && steps < input.max_steps) {
        changed = changed.slice(0, at) + replacement + changed.slice(at + match.length);
        if (changed.length > 200000) return {status: 'step_limit', output: output};
        steps++;
        if (!firstMatch) break;
        at = changed.indexOf(match);
      }
      if (steps >= input.max_steps) return {status: 'step_limit', output: output};
      steps++;
      program = changed;
      index = 0;
    }
    if (output.length > 20000) return {status: 'step_limit', output: output};
  }
  return {status: index >= program.length ? 'completed' : 'step_limit', output: output};
};
