module.exports = function (program, input) {
  const board = {};
  const lines = program.split('\n');
  for (let y = 0; y < Math.min(lines.length, 25); y++) {
    for (let x = 0; x < Math.min(lines[y].length, 80); x++) board[y * 80 + x] = lines[y].charCodeAt(x);
  }
  const stack = [];
  const pop = function () { return stack.length ? stack.pop() : 0; };
  const cell = function (x, y) {
    const index = y * 80 + x;
    return Object.hasOwn(board, index) ? board[index] : 32;
  };
  let x = 0;
  let y = 0;
  let dx = 1;
  let dy = 0;
  let quoting = false;
  let offset = 0;
  let output = '';
  const bridgeDistance = 2;
  for (let step = 0; step < input.max_steps; step++) {
    const value = cell(x, y);
    const command = String.fromCharCode(value);
    let distance = 1;
    if (command === '"') {
      quoting = !quoting;
    } else if (quoting) {
      stack.push(value);
    } else if (value >= 48 && value <= 57) {
      stack.push(value - 48);
    } else if ('+-*/%`'.includes(command)) {
      const right = pop();
      const left = pop();
      if (command === '+') stack.push(left + right);
      if (command === '-') stack.push(left - right);
      if (command === '*') stack.push(left * right);
      if (command === '/') stack.push(right ? Math.trunc(left / right) : 0);
      if (command === '%') stack.push(right ? left % right : 0);
      if (command === '`') stack.push(left > right ? 1 : 0);
    } else if (command === '@') {
      return {status: 'completed', output: output};
    } else if (command === '>') {
      dx = 1; dy = 0;
    } else if (command === '<') {
      dx = -1; dy = 0;
    } else if (command === '^') {
      dx = 0; dy = -1;
    } else if (command === 'v') {
      dx = 0; dy = 1;
    } else if (command === '_') {
      dx = pop() ? -1 : 1; dy = 0;
    } else if (command === '|') {
      dx = 0; dy = pop() ? -1 : 1;
    } else if (command === '#') {
      distance = bridgeDistance;
    } else if (command === ':') {
      const top = pop(); stack.push(top, top);
    } else if (command === '\\') {
      const top = pop(); const below = pop();
      stack.push(top, below);
    } else if (command === '$') {
      pop();
    } else if (command === '!') {
      stack.push(pop() ? 0 : 1);
    } else if (command === ',') {
      output += String.fromCharCode((pop() % 256 + 256) % 256);
    } else if (command === '.') {
      output += String(pop()) + ' ';
    } else if (command === '~' || command === '&') {
      if (offset >= input.stdin.length) return {status: 'input_exhausted', output: output};
      if (command === '~') stack.push(input.stdin.charCodeAt(offset++));
      else {
        const match = input.stdin.slice(offset).match(/^\s*[-+]?\d+/);
        if (!match) return {status: 'input_exhausted', output: output};
        offset += match[0].length;
        stack.push(Number(match[0]));
      }
    } else if (command === 'g' || command === 'p') {
      const row = pop();
      const col = pop();
      const inside = row >= 0 && row < 25 && col >= 0 && col < 80;
      if (command === 'g') stack.push(inside ? cell(col, row) : 0);
      else {
        const item = pop();
        if (inside) board[row * 80 + col] = (item % 256 + 256) % 256;
      }
    } else if (command === '?') {
      return {status: 'unsupported', output: output};
    }
    x = (x + dx * distance + 80) % 80;
    y = (y + dy * distance + 25) % 25;
  }
  return {status: 'step_limit', output: output};
};
