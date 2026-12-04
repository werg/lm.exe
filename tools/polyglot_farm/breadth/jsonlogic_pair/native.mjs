import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
const interpreter = require('/reference/logic.js');
const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const cases = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const values = cases.map(([rule, data]) => {
  try {
    const value = interpreter.apply(rule, data);
    return value === undefined ? {error: 'undefined'} : {value};
  } catch (error) {
    return {error: error.name};
  }
});
process.stdout.write(JSON.stringify(values));
