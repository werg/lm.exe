// Parse the supplied source and virtual path index. Guest modules are never imported.
import {readFileSync} from 'node:fs';
import {serveCodeLoad} from '../src/training/tinker-codebase.js';

const {files, request, maxResponseBytes} = JSON.parse(readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(serveCodeLoad(files, request, {maxResponseBytes})[0]));
