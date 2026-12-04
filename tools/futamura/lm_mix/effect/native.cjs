const fs = require('node:fs');
const {input, program, tape: initial, interpreter, instrument} = JSON.parse(fs.readFileSync(0, 'utf8'));
const parse = new Function(interpreter + '\nreturn {brainfuck, matchBraces};');
const original = parse();
if (!instrument) {
  process.stdout.write(JSON.stringify(original.matchBraces(program, '[', ']')));
} else {
  fs.writeFileSync('stdin.txt', input);
  const observedSource = interpreter
    .replace('function brainfuck(input, stdin)', 'function brainfuck(input, stdin, initial)')
    .replace('new ByteList()', 'Object.assign(new ByteList(), initial)')
    .replace('return output;', 'return {output, tape: data};');
  const observed = new Function(observedSource + '\nreturn brainfuck;')();
  const stdin = fs.readFileSync('stdin.txt', 'utf8');
  const {output, tape} = observed(program, stdin, initial);
  if (!Object.keys(initial).length && original.brainfuck(program, stdin) !== output) {
    throw new Error('instrumenting the native interpreter changed its output');
  }
  fs.writeFileSync('stdout.txt', output);
  process.stdout.write(JSON.stringify({result: output, tape, files: Object.fromEntries(
    fs.readdirSync('.').sort().map(name => [name, fs.readFileSync(name).toString('base64')])
  )}));
}
