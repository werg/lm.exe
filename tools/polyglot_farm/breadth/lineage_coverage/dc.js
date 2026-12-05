module.exports = function (program, input) {
  const stack = [];
  const registers = {};
  let output = '';
  let steps = 0;
  function execute(program) {
    for (let i = 0; i < program.length; i++) {
      if (++steps > 20000) throw Error('step limit');
      const cmd = program[i];
      if (/\s/.test(cmd)) continue;
      if (cmd === '#') { while (i + 1 < program.length && program[i + 1] !== '\n') i++; continue; }
      if (cmd === '[') {
        let nesting = 1;
        const start = i + 1;
        while (++i < program.length) {
          if (program[i] === '[') nesting++;
          if (program[i] === ']' && --nesting === 0) break;
        }
        stack.push(program.slice(start, i));
        continue;
      }
      if (cmd === 'x') { execute(stack.pop()); continue; }
      if (cmd === '<' || cmd === '>' || cmd === '=') {
        const first = stack.pop();
        const second = stack.pop();
        const reg = program[++i];
        if (cmd === '<' ? first < second : cmd === '>' ? first > second : first === second) execute(registers[reg]);
        continue;
      }
      if (/[0-9_]/.test(cmd)) {
        let n = cmd === '_' ? '-' : cmd;
        while (i + 1 < program.length && /[0-9]/.test(program[i + 1])) n += program[++i];
        stack.push(Number(n));
      } else if (cmd === 's') registers[program[++i]] = stack.pop();
      else if (cmd === 'l') stack.push(registers[program[++i]] || 0);
      else if (cmd === 'p') output += String(stack[stack.length - 1]) + '\n';
      else if (cmd === 'n') output += String(stack.pop());
      else if (cmd === 'R') stack.pop();
      else if (cmd === 'c') stack.length = 0;
      else if (cmd === 'd') stack.push(stack[stack.length - 1]);
      else if (cmd === 'z') stack.push(stack.length);
      else if (cmd === 'f') {
        for (let j = stack.length - 1; j >= 0; j--) output += String(stack[j]) + '\n';
      } else {
        const b = stack.pop();
        const a = stack.pop();
        if (cmd === '+') stack.push(a + b);
        else if (cmd === '-') stack.push(a - b);
        else if (cmd === '*') stack.push(a * b);
        else if (cmd === '/') stack.push(Math.trunc(a / b));
        else if (cmd === '%') stack.push(a % b);
        else if (cmd === '^') stack.push(Math.trunc(Math.pow(a, b)));
        else if (cmd === 'r') { stack.push(b); stack.push(a); }
        else throw Error('command');
      }
    }
  }
  execute(program);
  return output;
};
