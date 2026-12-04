const fs=require('node:fs'),vm=require('node:vm'),acorn=require('acorn');
if(require('ajv/package.json').version!=='8.17.1')throw Error('Ajv version mismatch');
const standalone=require('ajv/dist/standalone').default;
const compilers={'draft7':require('ajv'),'2019-09':require('ajv/dist/2019').default,'2020-12':require('ajv/dist/2020').default};
const jobs=JSON.parse(fs.readFileSync(0,'utf8'));
function clean(code){
  const tree=acorn.parse(code,{ecmaVersion:2022}),refs={};
  function scan(n){
    if (!n || typeof n!=='object')return;
    if(n.type==='Identifier')refs[n.name]=(refs[n.name]||0)+1;
    for(const v of Object.values(n))if(typeof v==='object')scan(v);
  } scan(tree);
  let stripped=code;
  for(const n of [...tree.body].reverse()){
    if(n.type==='VariableDeclaration' && n.declarations.length===1 && /^schema\d+$/.test(n.declarations[0].id.name) &&
      refs[n.declarations[0].id.name]===1 && ['ObjectExpression','ArrayExpression','Literal'].includes(n.declarations[0].init.type))
      stripped=stripped.slice(0,n.start)+stripped.slice(n.end);
  }
  // These are pure standalone runtime helpers. Never ship the validator/compiler.
  stripped=stripped.replace(/require\("ajv\/dist\/runtime\/ucs2length"\)\.default/g,'((s)=>Array.from(s).length)');
  stripped=stripped.replace(/require\("ajv\/dist\/runtime\/equal"\)\.default/g,()=>{
    const helper=fs.readFileSync(require.resolve('fast-deep-equal'),'utf8');
    return '(()=>{const module={exports:{}};'+helper+';return module.exports;})()';
  });
  if(/\brequire\s*\(|\bFunction\s*\(|\beval\s*\(/.test(stripped))throw Error('unclosed runtime dependency');
  if(Buffer.byteLength(stripped)>150000)throw Error('residual size bound');
  return stripped;
}
const entries=[];
for(const item of jobs){
  try{
    const ajv=new compilers[item.draft]({strict:false,validateFormats:false,addUsedSchema:false,logger:false,code:{source:true}});
    const begin=process.hrtime.bigint(), fn=ajv.compile(item.schema), code=clean(standalone(ajv,fn));
    const build_ns=Number(process.hrtime.bigint()-begin);
    const generated=new vm.Script(code),ctx=vm.createContext({module:{exports:{}}},{codeGeneration:{strings:false,wasm:false}});
    generated.runInContext(ctx,{timeout:300});
    const residual=ctx.module.exports;
    const obs=item.inputs.map(x=>fn(x));
    if(JSON.stringify(obs)!==JSON.stringify(item.expected))throw Error('upstream or independent oracle disagrees');
    if(JSON.stringify(item.inputs.map(x=>residual(x)))!==JSON.stringify(obs))throw Error('compiled program mismatch');
    let checksum=0;const work=fn=>{const t=process.hrtime.bigint();for(let i=0;i<8;i++)for(const x of item.inputs)checksum+=Number(fn(x));return Number(process.hrtime.bigint()-t);};
    // The original uses the normal cached AJV path, including schema dispatch.
    const original=x=>ajv.validate(item.schema,x);
    work(original);work(residual);
    const timings=[];
    for(let i=0;i<8;i++){
      if((i+parseInt(item.id.slice(-2),16))%2){const a=work(original);timings.push([a,work(residual)]);}
      else{const b=work(residual);timings.push([work(original),b]);}
    }
    entries.push({id:item.id,code,build_ns,timings,checksum});
  }catch(e){entries.push({id:item.id,error:String(e.message).slice(0,160)});}
}
process.stdout.write(JSON.stringify(entries));
