import {readFileSync} from 'node:fs';
import {compile} from '../../lm_pseudo/core.mjs';

const sources = JSON.parse(readFileSync(0, 'utf8'));
const modules = Object.fromEntries(Object.entries(sources).map(([name, text]) => [name, compile(text)]));
process.stdout.write(JSON.stringify(modules));
