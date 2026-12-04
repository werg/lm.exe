#!/usr/bin/env node
import {readFileSync, mkdtempSync, mkdirSync, writeFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join, dirname} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {isDeepStrictEqual} from 'node:util';
import {compile, instantiate} from './core.mjs';
const dir=dirname(fileURLToPath(import.meta.url));
const sources=Object.fromEntries(['is-odd','is-number'].map(n=>[n,readFileSync(join(dir,'fixtures',n,'index.cjs'),'utf8')]));
const modules=Object.fromEntries(Object.entries(sources).map(([name,source])=>[name,compile(source)]));
// Round-trip the executable representation, rather than evaluating source in the IR runtime.
const pseudo=instantiate(JSON.parse(JSON.stringify(modules)),'is-odd');
const temp=mkdtempSync(join(tmpdir(),'lm-pseudo-'));
try {
  for(const [name,source] of Object.entries(sources)) { const path=join(temp,'node_modules',name); mkdirSync(path,{recursive:true}); writeFileSync(join(path,'index.js'),source); }
  const native=createRequire(join(temp,'entry.cjs'))('is-odd');
  const inputs=[0,1,2,-3,3.5,NaN,Infinity,-Infinity,Number.MAX_SAFE_INTEGER,Number.MAX_SAFE_INTEGER+1,'3',' 2 ','foo','',null,undefined,true,false,{},[],[3]];
  function outcome(fn,input) { try { return {return:fn(input)}; } catch(e) { return {error:{name:e.name,message:e.message}}; } }
  const mismatches=[];
  for(const input of inputs) { const expected=outcome(native,input), actual=outcome(pseudo.exports,input); if(!isDeepStrictEqual(actual,expected)) mismatches.push({input:String(input),expected,actual}); }
  const result={modules:Object.keys(modules),cases:inputs.length,passed:inputs.length-mismatches.length,mismatches,specializedNumericRemainders:pseudo.stats.numericRemainder};
  console.log(JSON.stringify(result,null,2));
  if(mismatches.length || !pseudo.stats.numericRemainder) process.exitCode=1;
} finally { rmSync(temp,{recursive:true,force:true}); }
