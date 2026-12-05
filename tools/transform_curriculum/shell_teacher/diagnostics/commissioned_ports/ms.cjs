const {readFileSync} = require('node:fs');
const ms = require('./index.js');
const {input} = JSON.parse(readFileSync(0, 'utf8'));
const jobs = JSON.parse(readFileSync(input, 'utf8'));
console.log(JSON.stringify(jobs.map(args => {
  try {
    return ms(...args);
  } catch {
    return null;
  }
})));
