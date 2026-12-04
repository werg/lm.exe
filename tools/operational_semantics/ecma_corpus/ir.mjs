import fs from 'node:fs';
import vm from 'node:vm';
import {posix} from 'node:path';
// Reuse the production instruction evaluator in one fresh realm per program.
// No extra lowering or dispatch rules are added here. The two imports are used by
// the parser and multi-file loader. These cases arrive compiled and have one file.
let core=fs.readFileSync('/app/core.mjs','utf8');
if (!core.includes("import {parse} from 'acorn';") || !core.includes("import {posix} from 'node:path';"))
  throw Error('shared IR runtime imports changed');
core = core.replace("import {parse} from 'acorn';",'').replace("import {posix} from 'node:path';",'')
           .replaceAll('export function ', 'function ');
const observer=fs.readFileSync('/app/observer.js','utf8');
const run=new vm.Script(core+'\n'+observer+`
const ir=JSON.parse(moduleJSON);
instantiate({'entry.js':ir},'entry.js',{globals:{__recordValue,__recordThrow,Map,Set,WeakMap,WeakSet,Date,
  RangeError,ReferenceError,SyntaxError,URIError,EvalError,RegExp,Reflect,Symbol,BigInt,isNaN,parseFloat,
  decodeURI,decodeURIComponent,encodeURI,encodeURIComponent}});
JSON.stringify(__records);`);
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
const out=rows.map(({file,ir})=>{
  try {
    const realm=vm.createContext({moduleJSON:JSON.stringify(ir),posix,Buffer:undefined},{codeGeneration:{strings:false,wasm:false}});
    return {file,output:run.runInContext(realm,{timeout:250})};
  } catch(e) { return {file,error:String(e.name).slice(0,40)}; }
});
process.stdout.write(JSON.stringify(out));
