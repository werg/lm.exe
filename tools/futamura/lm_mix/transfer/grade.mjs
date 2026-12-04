import {createHash} from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {isDeepStrictEqual} from 'node:util';
import {isolated} from '../isolate.mjs';

const directory = path.resolve(process.argv[2]);
const read = name => fs.readFileSync(path.join(directory, name), 'utf8').trimEnd();
const sha = body => createHash('sha256').update(body).digest('hex');
const receipt = JSON.parse(read('report.json'));
const privateData = read('cases.private.json');
if (sha(privateData) !== receipt.private_case_sha256) throw new Error('native case file changed');
const cases = JSON.parse(privateData);
const requests = JSON.parse(fs.readFileSync(0, 'utf8'));

function archived(name) {
  const raw = read(name + '.ir.json');
  if (sha(raw) !== receipt.stages[name].sha256) throw new Error('interpreter changed');
  return JSON.parse(raw);
}

function signature(module, parameter) {
  if (module.format !== 'lm.pseudo/1' || !Array.isArray(module.body)) throw new Error('invalid module');
  const definition = module.body.find(node => node.op === 'define' && node.name === module.entry);
  if (!isDeepStrictEqual(definition?.params.map(item => item.name), [parameter])) throw new Error('unexpected ABI');
}

function specialize(artifact, bindings) {
  signature(artifact, 'bindings');
  return isolated(artifact, [[bindings]])[0].result;
}

function apply(artifact, lineage, subject) {
  signature(artifact, lineage === 'jed' ? 'n' : 'scope');
  const results = isolated(artifact, subject.samples.map(sample => sample.args));
  if (results.length !== subject.samples.length) throw new Error('observation count changed');
  return results.filter(({result}, i) => isDeepStrictEqual(result, subject.samples[i].expected) &&
    (lineage !== 'jed' || subject.forms[result] === subject.samples[i].translation)).length;
}

function grade({stage, lineage, subject, artifact}) {
  if (stage === 'target') {
    const row = cases[lineage].find(item => item.key === subject);
    return {matched: apply(artifact, lineage, row), total: row.samples.length};
  }
  if (stage !== 'compiler' && stage !== 'generator') throw new Error('unknown stage');
  const names = stage === 'generator' ? Object.keys(cases) : [lineage];
  let matched = 0;
  let total = 0;
  for (const name of names) {
    const compiler = stage === 'compiler' ? artifact :
      specialize(artifact, {program: archived(name + '-interpreter')});
    for (const row of cases[name]) {
      matched += apply(specialize(compiler, row.bindings), name, row);
      total += row.samples.length;
    }
  }
  return {matched, total};
}

const grades = requests.map(request => {
  try {
    const {matched, total} = grade(request);
    return {passed: matched === total, matched, total};
  } catch (error) {
    return {passed: false, reason: error.message.slice(0, 300)};
  }
});
process.stdout.write(JSON.stringify(grades));
