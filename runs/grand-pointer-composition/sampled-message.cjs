'use strict';
module.exports = document => (((Array)["isArray"])(document) ? undefined : (((document !== null) && ((typeof document) === "object")) ? (((((Object)["prototype"])["hasOwnProperty"])["call"])(document, "components") ? (((Array)["isArray"])((document)["components"]) ? undefined : ((((document)["components"] !== null) && ((typeof (document)["components"]) === "object")) ? (((((Object)["prototype"])["hasOwnProperty"])["call"])((document)["components"], "schemas") ? (((Array)["isArray"])(((document)["components"])["schemas"]) ? undefined : (((((document)["components"])["schemas"] !== null) && ((typeof ((document)["components"])["schemas"]) === "object")) ? (((((Object)["prototype"])["hasOwnProperty"])["call"])(((document)["components"])["schemas"], "message_enum_direction") ? (((document)["components"])["schemas"])["message_enum_direction"] : undefined) : undefined)) : undefined) : undefined)) : undefined) : undefined));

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
