// Retain scalar semantics lost by ordinary JSON serialization. Used in fresh guest realms only.
var __records = [];
function __wire(x,depth) {
  if (depth>4) throw Error('value depth');
  if (x===null) return ['null'];
  switch(typeof x) {
    case 'undefined': return ['undefined'];
    case 'boolean': return ['boolean',x];
    case 'number': return ['number',Object.is(x,-0)?'-0':String(x)];
    case 'bigint': return ['bigint',String(x)];
    case 'string':
      if (x.length>512) throw Error('value size');
      return ['string',x];
    case 'object':
      if (Array.isArray(x) && x.length<=24) {
        const a = [];
        for(let i=0;i<x.length;i++) a.push(Object.hasOwn(x,i)?__wire(x[i],depth+1):['hole']);
        return ['array',a];
      }
  }
  throw Error('outside return ABI');
}
function __recordValue(x) {
  if (__records.length>=96) throw Error('trace size');
  __records.push(__wire(x,0));
}
function __recordThrow(f) {
  try { f(); } catch (e) { __recordValue(e.name); return; }
  throw Error('no exception');
}
