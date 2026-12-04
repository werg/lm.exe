// Rebuild the closed finite-domain residual from the admitted source archive and static coordinates.
import fs from 'node:fs';
import vm from 'node:vm';
import {compile} from '../../lm_pseudo/core.mjs';
const request = JSON.parse(fs.readFileSync(0, 'utf8'));
const context = vm.createContext({module: {exports: null}, require: () => request.program});
vm.runInContext(fs.readFileSync(new URL('./kernel.js', import.meta.url), 'utf8'), context);
const ids = request.program.glyphRecords.map((_, i) => i);
const widths = context.module.exports(request.coordinates, ids);
const constant = widths.every(width => width === widths[0]);
const declaration = constant ? '' : 'const w='+JSON.stringify(widths)+';';
const expression = constant ? String(widths[0]) : 'w[id]';
const ir = compile(declaration+'module.exports=function(ids){return ids.map(function(id){return '+expression+';});};');
process.stdout.write(JSON.stringify(ir));
