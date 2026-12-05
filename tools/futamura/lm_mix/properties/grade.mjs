import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {isDeepStrictEqual} from 'node:util';
import {isolated} from '../isolate.mjs';

const folder = process.argv[2];
const read = file => fs.readFileSync(path.join(folder, file), 'utf8').trimEnd();
const receipt = JSON.parse(read('report.json'));
const requests = JSON.parse(fs.readFileSync(0, 'utf8'));
function archived(name) {
  const body = read(name + '.ir.json');
  if (createHash('sha256').update(body).digest('hex') !== receipt.stages[name].sha256) {
    throw new Error('qualification artifact digest changed');
  }
  return JSON.parse(body);
}
function signature(module, parameter) {
  if (module?.format !== 'lm.pseudo/1' || !Array.isArray(module.body)) throw new Error('invalid stage artifact');
  const entry = module.body.find(node => node.op === 'define' && node.name === module.entry);
  if (!isDeepStrictEqual(entry?.params.map(item => item.name), [parameter])) throw new Error('wrong stage arity');
}
function generate(module, bindings) {
  signature(module, 'bindings');
  return isolated(module, [[bindings]])[0].result;
}
function grade({stage, lineage, subject, artifact}) {
  const interpreters = stage === 'generator' ? ['dlv'] : [lineage];
  let matched = 0;
  let total = 0;
  for (const name of interpreters) {
    const compiler = stage === 'generator' ? generate(artifact, {program: archived(name + '-interpreter')}) : artifact;
    for (const [guest, fixture] of Object.entries(receipt.panel[name].subjects)) {
      if (stage === 'target' ? subject !== guest : fixture.split !== 'held') continue;
      const target = stage === 'target' ? artifact : generate(compiler, {parts: fixture.parts});
      signature(target, 'data');
      const observations = fixture.cases.filter(probe => probe.split === 'held');
      const actual = isolated(target, observations.map(probe => [probe.document]));
      matched += actual.filter(({result}, index) => isDeepStrictEqual(result, observations[index].expected)).length;
      total += observations.length;
    }
  }
  return {passed: total > 0 && matched === total, matched, total};
}
process.stdout.write(JSON.stringify(requests.map(request => {
  try { return grade(request); }
  catch (error) { return {passed: false, error: error.message.trim().slice(0, 260)}; }
})));
