#!/usr/bin/env node
import {verify} from './corpus.mjs';
import {workloads} from './workloads.mjs';

const workload = workloads.find(({id}) => id === 'is-odd');
const {sources, gold, profiles, failures} = verify(workload, {baseline: false});
const result = {
  modules: Object.keys(sources),
  cases: workload.cases.length,
  passed: Object.keys(gold).length,
  mismatches: failures,
  specializedNumericRemainders: Object.values(profiles).reduce((total, profile) => total + profile.numericRemainder, 0),
};
console.log(JSON.stringify(result, null, 2));
if (failures.length || !result.specializedNumericRemainders) process.exitCode = 1;
