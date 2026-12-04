// Fresh read-only worker. Each residual is executed over the entire valid glyph-ID domain.
import fs from 'node:fs';
import vm from 'node:vm';
import {compile,instantiate} from '/app/core.mjs';
import {createHash} from 'node:crypto';
const input=JSON.parse(fs.readFileSync(0,'utf8'));
const context=vm.createContext({module:{exports:null},require:()=>input.program});
vm.runInContext(fs.readFileSync('/app/kernel.js','utf8'),context,{timeout:100});
const original=context.module.exports;
const clock=()=>process.hrtime.bigint();
const hash=v=>createHash('sha256').update(JSON.stringify(v)).digest('hex');
const rows=[];
for(const e of input.instances) {
  try {
    const ids=Array.from({length:e.native.length},(_,i)=>i);
    if(hash(original(e.norm,ids))!==hash(e.native))throw Error('static projection disagrees with HarfBuzz');
    const start=clock();
    const widths=original(e.norm,ids);
    // Every possible glyph remains a dynamic input after the axis locations are eliminated.
    const distinct=[...new Set(widths)];
    const declaration=distinct.length===1 ? '' : 'const w='+JSON.stringify(widths)+';';
    const lookup=distinct.length===1 ? String(distinct[0]) : 'w[id]';
    const ir=compile(declaration+'module.exports=function(ids){return ids.map(function(id){return '+lookup+';});};');
    const specialization_ns=Number(clock()-start);
    const apply=instantiate({entry:ir},'entry').exports;
    if(hash(apply(ids))!==hash(e.native)) throw Error('residual exhaustive mismatch');
    for(const obs of e.public)if(hash(apply(obs.ids))!==hash(obs.expected))throw Error('real text inputs differ');
    const dynamic=e.public.map(o=>o.ids);
    let work=0;
    const time=fn=>{const t=clock();for(let j=0;j<4;j++)for(const g of dynamic)work+=fn(g)[0];return Number(clock()-t)};
    const normal=g=>original(e.norm,g);
    time(normal);time(apply);
    const timings=[];
    const seed=parseInt(e.digest.slice(0,8),16);
    for(let b=0;b<8;b++){
      const before=(b+(seed&1))%2===0;
      if(before){const original_ns=time(normal);timings.push({original_ns,residual_ns:time(apply)});}
      else{const residual_ns=time(apply);timings.push({original_ns:time(normal),residual_ns});}
    }
    rows.push({digest:e.digest,ir,specialization_ns,timings,work});
  }catch(err){rows.push({digest:e.digest,error:String(err.message).slice(0,120)});}
}
process.stdout.write(JSON.stringify(rows));
