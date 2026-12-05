const {readFileSync} = require('node:fs');
const ini = require('./lib/ini.js');
const {input} = JSON.parse(readFileSync(0, 'utf8'));
const jobs = JSON.parse(readFileSync(input, 'utf8'));
console.log(JSON.stringify(jobs.map(([method, ...args]) => ini[method](...args))));
