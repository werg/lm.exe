const fs = require('node:fs');
const { lines, encode } = require('./lines.cjs');

class FileInput {
  constructor(request) {
    const files = typeof request.files === 'string' ? [request.files] : request.files;
    this.pending = files.length ? files.slice() : ['-'];
    this.binary = request.mode === 'rb';
    this.inplace = request.inplace ?? false;
    this.backup = request.backup ?? '';
    this.encoding = request.encoding ?? 'utf-8';
    this.errors = request.errors ?? 'strict';
    this.stdin = this.binary
      ? Buffer.from(request.input_bytes ?? '', 'base64')
      : Buffer.from(request.input ?? '');
    this.filename = null;
    this.lineNo = 0;
    this.fileLine = 0;
    this.isStdin = false;
    this.current = null;
    this.output = null;
    this.backupPath = null;
  }

  status() {
    return [this.filename, this.lineNo, this.fileLine, this.fileLine === 1, this.isStdin];
  }

  nextFile() {
    if (this.output !== null) fs.closeSync(this.output);
    if (this.backupPath !== null && !this.backup) {
      try {
        fs.unlinkSync(this.backupPath);
      } catch (error) {
        if (!error.code) throw error;
      }
    }
    this.current = null;
    this.output = null;
    this.backupPath = null;
    this.isStdin = false;
  }

  open(filename) {
    this.fileLine = 0;
    this.isStdin = filename === '-';
    this.filename = this.isStdin ? '<stdin>' : filename;
    let bytes;
    if (this.isStdin) {
      bytes = this.stdin;
      this.stdin = Buffer.alloc(0);
    } else if (this.inplace) {
      this.backupPath = filename + (this.backup || '.bak');
      try {
        fs.unlinkSync(this.backupPath);
      } catch (error) {
        if (!error.code) throw error;
      }
      fs.renameSync(filename, this.backupPath);
      bytes = fs.readFileSync(this.backupPath);
      const mode = fs.statSync(this.backupPath).mode & 0o7777;
      this.output = fs.openSync(filename, 'w', mode);
      fs.fchmodSync(this.output, mode);
    } else {
      bytes = fs.readFileSync(filename);
    }
    this.current = lines(bytes, this.binary, this.isStdin ? 'utf-8' : this.encoding, this.errors, !this.isStdin);
  }

  readLine() {
    for (;;) {
      if (this.current !== null) {
        const next = this.current.next();
        if (!next.done) {
          this.fileLine++;
          this.lineNo++;
          return next.value;
        }
      }
      this.nextFile();
      if (!this.pending.length) return this.binary ? Buffer.alloc(0) : '';
      this.open(this.pending.shift());
    }
  }

  write(value) {
    const bytes = this.binary ? value : encode(value, this.encoding, this.errors);
    fs.writeFileSync(this.output ?? 1, bytes);
  }
}

module.exports = FileInput;
