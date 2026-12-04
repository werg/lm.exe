const fs=require('node:fs'),vm=require('node:vm');
const jobs=JSON.parse(fs.readFileSync(0,'utf8'));
const out=[];
for(const e of jobs){
  try{
    const context=vm.createContext({module:{exports:{}}},{codeGeneration:{strings:false,wasm:false}});
    new vm.Script(e.code).runInContext(context,{timeout:300});
    const result=[];
    for(const obj of e.inputs){
      context.inputJSON=JSON.stringify(obj);
      result.push(vm.runInContext('module.exports(JSON.parse(inputJSON))',context,{timeout:150}));
    }
    out.push({id:e.id,answers:result});
  }catch(err){out.push({id:e.id,error:err.name+':'+String(err.message).slice(0,100)});}
}
process.stdout.write(JSON.stringify(out));
