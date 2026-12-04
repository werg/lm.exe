import {readFileSync} from 'node:fs';
import {isDeepStrictEqual} from 'node:util';
import {runIsolated} from '../../lm_pseudo/isolated.mjs';

const value = JSON.parse(readFileSync(0, 'utf8'));
const qualified = [];
const missing = Object.fromEntries(Object.keys(value.modules).map(name => [name, false]));
let alteredCallRejected = false;
let slotChangeRejected = false;
for (const fixture of value.cases) {
  const request = {entry: value.entry, fixture, specialize: false};
  const expected = runIsolated({...request, engine: 'native', modules: value.sources}).observable;
  const compiled = {...request, engine: 'pseudo', modules: value.modules};
  const actual = runIsolated(compiled);
  if (!isDeepStrictEqual(actual.observable, expected)) {
    const index = expected.calls.findIndex((call, i) => !isDeepStrictEqual(call, actual.observable.calls[i]));
    throw new Error(`${fixture.id} differs at call ${index}: ${JSON.stringify(expected.calls[index] ?? expected.world).slice(0, 330)} vs ${JSON.stringify(actual.observable.calls[index] ?? actual.observable.world).slice(0, 330)}`);
  }
  for (const [module, rejected] of Object.entries(missing)) {
    if (rejected || !actual.profile.modules.includes(module)) continue;
    const reduced = {...value.modules};
    delete reduced[module];
    try {
      const wrong = runIsolated({...compiled, modules: reduced});
      missing[module] = !isDeepStrictEqual(wrong.observable, expected);
    } catch {
      missing[module] = true;
    }
  }
  if (!alteredCallRejected) {
    // Drop a genuine API invocation, retaining valid request syntax and source.
    const calls = fixture.calls.slice(0, -1);
    const wrong = runIsolated({...compiled, fixture: {...fixture, calls}});
    alteredCallRejected = !isDeepStrictEqual(wrong.observable, expected);
  }
  if (!slotChangeRejected && fixture.calls.filter(step => step.saveAs).length >= 2) {
    const slots = fixture.calls.filter(step => step.saveAs).map(step => step.saveAs);
    const calls = fixture.calls.map(step => step.receiver === slots[0] ? {...step, receiver: slots[1]} : step);
    const wrong = runIsolated({...compiled, fixture: {...fixture, calls}});
    slotChangeRejected = !isDeepStrictEqual(wrong.observable, expected);
  }
  const initial = new Set([...(fixture.dirs ?? []), ...(fixture.files ?? []).map(file => file.path)]);
  qualified.push({id: fixture.id, calls: fixture.calls.length, oracle_errors: expected.calls.filter(call => call.error).length,
    world_created_nodes: expected.world.filter(node => !initial.has(node.path)).map(node => node.path),
    fixture_bytes: Buffer.byteLength(JSON.stringify(fixture)), profile: actual.profile});
}
if (!Object.values(missing).every(Boolean) || !alteredCallRejected) {
  throw new Error('An unreachable module or insensitive call sequence prevents package qualification');
}
const modules = [...new Set(qualified.flatMap(row => row.profile.modules))].sort();
process.stdout.write(JSON.stringify({
  qualified, modules,
  controls: {removed_module_rejected: missing, truncated_call_sequence_rejected: alteredCallRejected,
    ...(value.cases.some(fixture => fixture.calls.filter(step => step.saveAs).length >= 2) &&
      {wrong_receiver_rejected: slotChangeRejected})},
}));
