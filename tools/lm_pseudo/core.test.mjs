import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {compile,instantiate} from './core.mjs';

test('real upstream packages agree with Node after JSON IR round trip',()=>{
  const result=JSON.parse(execFileSync(process.execPath,[new URL('./compare.mjs',import.meta.url).pathname],{encoding:'utf8'}));
  assert.equal(result.passed,result.cases);
  assert.ok(result.specializedNumericRemainders > 0);
});
test('unsupported syntax and missing modules fail explicitly',()=>{
  assert.throws(()=>compile('function* g() {}'),/unsupported FunctionDeclaration/);
  assert.throws(()=>instantiate({},'missing'),/unknown module missing/);
});
