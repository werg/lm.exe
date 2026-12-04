import {readFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {instantiate} from '../../lm_pseudo/core.mjs';

const {module, cases} = JSON.parse(readFileSync(0, 'utf8'));
const observations = cases.map(args => {
  const loaded = instantiate({entry: module}, 'entry', {specialize: false});
  const started = performance.now();
  const result = loaded.exports(...args);
  return {result, elapsed_ms: performance.now() - started, calls: loaded.stats.calls};
});
process.stdout.write(JSON.stringify(observations));
