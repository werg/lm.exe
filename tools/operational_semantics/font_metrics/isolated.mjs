import fs from 'node:fs';
import {instantiate} from '/app/core.mjs';
import {createHash} from 'node:crypto';
const rows=JSON.parse(fs.readFileSync(0,'utf8'));
const outputs=rows.map(({ir,n})=>{
  const advance=instantiate({entry:ir},'entry').exports;
  const result=advance(Array.from({length:n},(_,i)=>i));
  return createHash('sha256').update(JSON.stringify(result)).digest('hex');
});
process.stdout.write(JSON.stringify(outputs));
