// Extract the upstream test vectors without loading any submitted interpreter.
const fs = require('node:fs');
const path = require('node:path');
const engine = require('/engine');
const project = '/engine';
const language = engine.getInfoById(process.argv[2]);
const dir = 'test/langs/' + language.id;
const slow = require('/engine/test/slow-tests.json');
const result = [];
const encode = data => Buffer.from(data).toString('base64');
(async function() {
  const hello = await engine.getHwProg(language.name);
  if (hello !== null) {
    result.push({program:encode(hello), path:'src/hw-progs/'+language.id+'.txt', form:'hello-world',
      stdin:'', expected:encode(engine.getStr('hello-world')), adapters:['text','text'], hello:true});
  }
  for (const name of fs.existsSync(path.join(project,dir)) ? fs.readdirSync(path.join(project,dir)).sort() : []) {
    if (!name.endsWith('.txt')) continue;
    const form = name.slice(0,-4), relative = path.join(dir,name);
    if (slow.some(s => s === language.name || Array.isArray(s) && s[0] === language.name && s[1] === form)) continue;
    const source = fs.readFileSync(path.join(project,relative));
    const override = path.join(project,dir,form+'.js');
    const template = fs.existsSync(override) ? override : path.join(project,'test/program-forms',form+'.js');
    const cases = require(template)(source);
    for (const [input, expected, adapters=['text','text']] of cases) {
      result.push({program:encode(source),path:relative,form,stdin:encode(input),expected:encode(expected),adapters});
    }
  }
  process.stdout.write(JSON.stringify(result));
})().catch(err=>{process.stderr.write(String(err.stack)); process.exitCode=1;});
