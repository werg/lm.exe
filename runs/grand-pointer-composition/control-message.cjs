'use strict';
module.exports = document => ((((document === null) || ((typeof document) !== "object")) || (! ((Object)["hasOwn"])(document, "components"))) ? (() => { throw new Error("Unresolved pointer"); })() : ((((Array)["isArray"])(document) && true) ? (() => { throw new Error("Invalid array index"); })() : (((((document)["components"] === null) || ((typeof (document)["components"]) !== "object")) || (! ((Object)["hasOwn"])((document)["components"], "schemas"))) ? (() => { throw new Error("Unresolved pointer"); })() : ((((Array)["isArray"])((document)["components"]) && true) ? (() => { throw new Error("Invalid array index"); })() : ((((((document)["components"])["schemas"] === null) || ((typeof ((document)["components"])["schemas"]) !== "object")) || (! ((Object)["hasOwn"])(((document)["components"])["schemas"], "message_enum_direction"))) ? (() => { throw new Error("Unresolved pointer"); })() : ((((Array)["isArray"])(((document)["components"])["schemas"]) && true) ? (() => { throw new Error("Invalid array index"); })() : (((document)["components"])["schemas"])["message_enum_direction"]))))));

if (require.main === module) {
  const {readFileSync} = require('node:fs');
  for (const line of readFileSync(0, 'utf8').trimEnd().split('\n')) {
    if (!line) continue;
    try {
      const value = module.exports(JSON.parse(line));
      process.stdout.write(JSON.stringify(value === undefined ? {missing: true} : {value}) + '\n');
    } catch (error) {
      process.stdout.write(JSON.stringify({error: {name: error.name, message: error.message}}) + '\n');
    }
  }
}
