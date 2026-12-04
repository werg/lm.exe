// Feed original schemas to the pinned upstream compiler, including imported types.
const fs = require('node:fs');
const {entry, schemas} = JSON.parse(fs.readFileSync(0, 'utf8'));
const compiler = require(process.argv[2]);
const importer = {importYaml(name) {
  const key = name.split('/').at(-1);
  if (!Object.hasOwn(schemas, key)) throw new Error('Unresolved import ' + name);
  return Promise.resolve(schemas[key]);
}};
compiler.compile('python', schemas[entry], importer, false)
  .then(files => process.stdout.write(JSON.stringify(files)))
  .catch(error => { console.error(String(error)); process.exitCode = 1; });
