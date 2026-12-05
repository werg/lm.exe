// Exercise the pinned send server on its authors' original request profiles.
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const vm = require('node:vm');
const {execFileSync} = require('node:child_process');
const {createRequire, Module} = require('node:module');

async function observe() {
  const [sendDir, msDir, goBinary, mode] = process.argv.slice(2);
  const local = createRequire(path.join(sendDir, 'index.js'));
  const fixtures = path.join(sendDir, 'test/fixtures');
  const source = fs.readFileSync(path.join(sendDir, 'test/send.js'), 'utf8');
  const constructor = source.slice(source.indexOf('function createServer ('), source.indexOf('function shouldNotHaveBody ('));
  const original = require(msDir);
  const args = [];
  const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'send-ms-'));
  const filename = path.join(scratch, 'args.json');
  function duration(value, options) {
    args.push(value);
    if (mode === 'upstream') return original(value, options);
    if (mode === 'zero') return 0;
    fs.writeFileSync(filename, JSON.stringify([[value, options]]));
    const raw = execFileSync(goBinary, [], {input: JSON.stringify({input: filename}), timeout: 5000});
    return JSON.parse(raw)[0];
  }
  const load = Module._load;
  Module._load = function(module, parent, ...rest) {
    if (module === 'ms' && parent.filename === path.join(sendDir, 'index.js')) return duration;
    return load.call(this, module, parent, ...rest);
  };
  let send;
  try { send = local('./index.js'); } finally { Module._load = load; }
  const createServer = vm.runInNewContext('(' + constructor.trim() + ')', {send, http});
  const section = source.slice(source.indexOf("  describe('immutable'"), source.indexOf("  describe(", source.indexOf("  describe('maxAge'") + 12));
  const tests = /it\('([^']+)'.*?request\(createServer\(\{ ([^{}]+) \}\)\)\s*\.get\('([^']+)'\)\s*\.expect\('Cache-Control', '([^']+)'/gs;
  const results = [];
  try {
    for (const [,name,fields,url,expected] of section.matchAll(tests)) {
      const options = {root: fixtures};
      for (const match of fields.matchAll(/(immutable|maxAge): (true|\d+|'[^']+')/g)) {
        const val = match[2];
        options[match[1]] = val === 'true' ? true : val[0] === "'" ? val.slice(1,-1) : Number(val);
      }
      const server = createServer(options);
      // Disable the runtime-generated Date header before send writes headers.
      server.prependListener('request', (_,res) => { res.sendDate = false; });
      const offset = args.length;
      await new Promise((ok,fail) => server.once('error',fail).listen(0,'127.0.0.1',ok));
      try {
        const received = await new Promise((ok,fail) => {
          http.get({host:'127.0.0.1',port:server.address().port,path:url,agent:false}, res => {
            const chunks = [];
            res.on('data', chunk => chunks.push(chunk));
            res.on('error',fail);
            res.on('end',()=>ok({status:res.statusCode,headers:res.headers,body:Buffer.concat(chunks).toString('base64')}));
          }).on('error',fail);
        });
        results.push({name, url, expected, duration_calls:args.slice(offset), received});
      } finally { await new Promise(ok => server.close(ok)); }
    }
  } finally { fs.rmSync(scratch,{recursive:true}); }
  process.stdout.write(JSON.stringify(results));
}
observe().catch(error => { console.error(error); process.exitCode = 1; });
