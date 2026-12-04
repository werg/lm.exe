const fs = require('node:fs');
const {execute} = require('./dotenv.cjs');
const results = [];
for (const key of Object.keys(process.env)) delete process.env[key];
for (const request of JSON.parse(fs.readFileSync(0, 'utf8'))) {
  if (request.env) {
    for (const key of Object.keys(process.env)) delete process.env[key];
    Object.assign(process.env, request.env);
  }
  results.push(execute(request));
}
console.log(JSON.stringify(results));
