import {readFileSync} from 'node:fs';
import strip from './index.js';

const {input} = JSON.parse(readFileSync(0, 'utf8'));
const jobs = JSON.parse(readFileSync(input, 'utf8'));
console.log(JSON.stringify(jobs.map(([value, options]) =>
    typeof value === 'string' ? strip(value, options) : null,
)));
