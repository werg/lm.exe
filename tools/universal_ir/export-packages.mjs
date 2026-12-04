import {readFileSync} from 'node:fs';
import {load} from '../lm_pseudo/corpus.mjs';
import {workloads} from '../lm_pseudo/workloads.mjs';
const pins = JSON.parse(readFileSync(new URL('../lm_pseudo/provenance.json', import.meta.url), 'utf8'));
const packages = workloads.map(workload => {
  const {sources, modules} = load(workload);
  const notices = {};
  const provenance = {};
  for (const pkg of new Set(Object.keys(workload.files).map(id => id.split('/')[0]))) {
    notices[pkg + '/LICENSE'] = readFileSync(new URL('../lm_pseudo/fixtures/'+pkg+'/LICENSE',import.meta.url),'utf8');
    provenance[pkg] = pins[pkg];
  }
  return {...workload,sources,modules,notices,provenance};
});
process.stdout.write(JSON.stringify(packages));
