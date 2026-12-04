import fs from 'node:fs';
import vm from 'node:vm';
import {compile} from '/app/core.mjs';
const request = JSON.parse(fs.readFileSync(0,'utf8'));
const observer = fs.readFileSync('/app/observer.js','utf8');
const harness = ['sta','assert'].map(n=>fs.readFileSync('/fixtures/'+n+'.js','utf8')).join('\n');
const spy = `
for (const name of ['sameValue','notSameValue','compareArray']) {
  const prior = assert[name];
  assert[name] = function(actual,expected,message) {
    const result = prior(actual,expected,message); __recordValue(actual); return result;
  };
}
const __originalThrows = assert.throws;
assert.throws = function(type,f,message) {
  return __originalThrows(type,()=>{try { return f(); } catch (e) {__recordValue(e.name); throw e;}},message);
};`;
const out=[];
for (const item of request) {
  try {
    const context=vm.createContext({}, {codeGeneration:{strings:false,wasm:false}});
    vm.runInContext(observer+'\n'+harness+'\n'+spy,context,{timeout:150});
    vm.runInContext(item.original,context,{timeout:250});
    const upstream=vm.runInContext('JSON.stringify(__records)',context,{timeout:100});
    const another=vm.createContext({}, {codeGeneration:{strings:false,wasm:false}});
    vm.runInContext(observer,another,{timeout:100});
    vm.runInContext(item.program,another,{timeout:250});
    const projected=vm.runInContext('JSON.stringify(__records)',another,{timeout:100});
    if (upstream!==projected || upstream==='[]' || upstream.length>8192) throw Error('upstream or bounds');
    let ir;
    try { ir=compile(item.program); } catch { /* Native-only language features. */ }
    out.push({file:item.file,output:upstream,ir});
  } catch(e) { out.push({file:item.file,error:String(e.name).slice(0,40)}); }
}
process.stdout.write(JSON.stringify(out));
