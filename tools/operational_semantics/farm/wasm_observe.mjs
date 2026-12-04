// Trusted observer for the pinned WABT demo and the spec's i32 memory assertions.
import fs from 'node:fs';

const [mode, file] = process.argv.slice(2);
if (mode === 'rot13') {
  const request = JSON.parse(fs.readFileSync(0, 'utf8'));
  const values = Array.isArray(request) ? request : request.values;
  const memory = new WebAssembly.Memory({initial: 1, maximum: 1});
  const bytes = new Uint8Array(memory.buffer);
  if (!Array.isArray(request)) bytes.fill(request.fill);
  const responses = [];
  let input;
  const {instance} = await WebAssembly.instantiate(fs.readFileSync(file), {
    host: {
      mem: memory,
      fill_buf(offset, limit) {
        const accepted = input.subarray(0, limit);
        bytes.set(accepted, offset);
        responses.push({operation: 'fill_buf', offset, limit, bytes: accepted.length});
        return accepted.length;
      },
      buf_done(offset, size) {
        responses.push({operation: 'buf_done', offset, size, bytes_hex: Buffer.from(bytes.slice(offset, offset + size)).toString('hex')});
      },
    },
  });
  for (const string of values) {
    input = Buffer.from(string);
    instance.exports.rot13();
  }
  console.log(JSON.stringify(Array.isArray(request) ? responses : {calls: responses, next_byte: bytes[input.length]}));
} else if (mode === 'spec') {
  const {commands} = JSON.parse(fs.readFileSync(file, 'utf8'));
  const output = [];
  let instance;
  for (const command of commands) {
    if (command.type === 'module') {
      ({instance} = await WebAssembly.instantiate(fs.readFileSync(command.filename)));
      continue;
    }
    const {field, args} = command.action;
    if (args.some(arg => arg.type !== 'i32')) throw new Error('Unsupported assertion value');
    const invoked = args.map(arg => Number(arg.value) | 0);
    try {
      const result = instance.exports[field](...invoked);
      output.push({line:command.line, invoked, field, result:result === undefined ? [] : [result]});
    } catch (error) {
      if (!(error instanceof WebAssembly.RuntimeError)) throw error;
      output.push({line:command.line, invoked, field, trap:error.message});
    }
  }
  console.log(JSON.stringify(output));
} else {
  throw new Error('Unknown observer mode');
}
