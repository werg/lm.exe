// The candidate's multi-file language package is the only language mounted at /engine/src/langs.
const fs = require('node:fs');
const engine = require('/engine');
const from64 = x => Buffer.from(x,'base64');
(async function() {
  const {language, cases} = JSON.parse(fs.readFileSync(0,'utf8'));
  const output = [];
  for (const c of cases) {
    try {
      const [inputAdapter, outputAdapter] = c.adapters;
      const bytes = await engine.run(language,from64(c.program),from64(c.stdin),{inputAdapter,outputAdapter});
      output.push({stdout:bytes.toString('base64')});
    } catch (e) { output.push({error:String(e.message || e).slice(0,200)}); }
  }
  process.stdout.write(JSON.stringify(output));
})().catch(err=>{process.stderr.write(String(err.stack));process.exitCode=1;});
