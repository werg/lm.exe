const fs = require('node:fs');
const variants = {
  draft7: require('ajv'),
  '2019-09': require('ajv/dist/2019').default,
  '2020-12': require('ajv/dist/2020').default,
};
const validators = Object.fromEntries(Object.entries(variants).map(([draft, Validator]) =>
  [draft, new Validator({strict: false, validateFormats: false, ownProperties: true, addUsedSchema: false, logger: false})]));
const checks = JSON.parse(fs.readFileSync(0, 'utf8'));
const answers = checks.map(({draft, schema, data}) => validators[draft].compile(schema)(data));
process.stdout.write(JSON.stringify({version: require('ajv/package.json').version, answers}));
