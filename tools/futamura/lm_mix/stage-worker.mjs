import {mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {instantiate} from '../../lm_pseudo/core.mjs';

const {module, cases, worlds} = JSON.parse(readFileSync(0, 'utf8'));
const observations = cases.map((args, index) => {
  const fixtures = worlds?.[index];
  const directory = fixtures ? mkdtempSync('/tmp/lm-mix-world-') : null;
  const trace = [];
  function file(name) {
    if (!/^[a-z][a-z0-9._-]*$/i.test(name)) throw new Error('invalid world file name');
    return directory + '/' + name;
  }
  const effects = {
    read(name) {
      if (!fixtures) throw new Error('filesystem effect during specialization');
      trace.push(['read', name]);
      return readFileSync(file(name), 'utf8');
    },
    write(name, text) {
      if (!fixtures) throw new Error('filesystem effect during specialization');
      trace.push(['write', name]);
      writeFileSync(file(name), text, 'utf8');
    },
  };
  try {
    for (const [name, text] of Object.entries(fixtures ?? {})) {
      writeFileSync(file(name), text, 'utf8');
    }
    const loaded = instantiate({entry: module}, 'entry', {specialize: false, globals: {effects}});
    const started = performance.now();
    const result = loaded.exports(...args);
    const receipt = {result, elapsed_ms: performance.now() - started, calls: loaded.stats.calls};
    if (fixtures) {
      receipt.arguments_after = args;
      receipt.files = Object.fromEntries(readdirSync(directory).sort().map(
        name => [name, readFileSync(file(name)).toString('base64')]
      ));
      receipt.trace = trace;
    }
    return receipt;
  } finally {
    if (directory) rmSync(directory, {recursive: true, force: true});
  }
});
process.stdout.write(JSON.stringify(observations));
