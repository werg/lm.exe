const fs = require('node:fs');
const FileInput = require('./fileinput.cjs');

const request = JSON.parse(fs.readFileSync(0, 'utf8'));
for (const [path, mode] of Object.entries(request.modes ?? {})) {
  fs.chmodSync(path, mode);
}
const stream = new FileInput(request);
const result = [];
const row = line => [stream.binary ? line.toString('base64') : line, stream.status()];
try {
  for (const command of request.commands) {
    switch (command.op) {
      case 'skip':
        stream.nextFile();
        break;
      case 'status':
        result.push(stream.status());
        break;
      case 'read':
        result.push([row(stream.readLine())]);
        break;
      case 'all':
      case 'uppercase': {
        const rows = [];
        for (let line = stream.readLine(); line.length; line = stream.readLine()) {
          rows.push(row(line));
          if (command.op === 'uppercase') stream.write(line.slice(0, -1).toUpperCase() + '\n');
        }
        result.push(rows);
        break;
      }
      case 'write':
        stream.write(stream.binary ? Buffer.from(command.bytes, 'base64') : command.text);
        break;
    }
  }
} finally {
  stream.nextFile();
}
console.log(JSON.stringify(result));
