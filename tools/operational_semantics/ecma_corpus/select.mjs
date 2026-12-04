// Extract ordinary synchronous conformance examples from the pinned Test262 tree.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import {parse} from 'acorn';
const [root, dest] = process.argv.slice(2);
const groups = {
  'built-ins': 'Array ArrayBuffer BigInt Boolean Date Error EvalError Function JSON Map Math Number Object RangeError ReferenceError RegExp Reflect Set String Symbol SyntaxError TypeError URIError WeakMap WeakSet decodeURI decodeURIComponent encodeURI encodeURIComponent isFinite isNaN parseFloat parseInt'.split(' '),
  language: 'asi block-scope comments computed-property-names destructuring expressions function-code global-code identifiers lexical-environment literals punctuators reserved-words statements types white-space'.split(' '),
};
const denied = /(?:prototype-pollution|regress|backtrack|catastrophic|stress|timeout|resource-exhaust|overflow|out-of-bounds|attack|detached|resizable|race-condition)/i;
const sha = s => crypto.createHash('sha256').update(s).digest('hex');
const tally = new Map(), seen = new Set(), fd = fs.openSync(dest, 'w');
function exclude(reason) { tally.set(reason, (tally.get(reason) ?? 0) + 1); }
function* files(dir) {
  if (!fs.existsSync(dir)) return;
  for (const e of fs.readdirSync(dir, {withFileTypes: true}).sort((a,b)=>a.name.localeCompare(b.name,'en'))) {
    const p = path.join(dir,e.name);
    if (e.isDirectory()) yield* files(p);
    else if (e.isFile() && p.endsWith('.js')) yield p;
  }
}
function inspect(file, group) {
  const relative = path.relative(root,file);
  if (denied.test(relative)) return exclude('excluded workload');
  const bytes = fs.readFileSync(file), raw = bytes.toString();
  const header = /\/\*---([\s\S]*?)---\*\//.exec(raw);
  if (!header || bytes.length > 20000 || !/(?:BSD|governed by the license found in the LICENSE file|See LICENSE for details)/i.test(raw.slice(0,header.index))) return exclude('notice or bounds');
  if (/(?:negative:|\b(?:module|async|raw|CanBlockIsTrue|CanBlockIsFalse)\b)/.test(header[1])) return exclude('unsupported mode');
  const includes = /includes:\s*\[([^\]]*)\]/.exec(header[1])?.[1].split(',').map(s=>s.trim()).filter(Boolean) || [];
  if (includes.some(n=>!['compareArray.js','assert.js','sta.js'].includes(n))) return exclude('additional harness');
  const text = raw.slice(header.index+header[0].length);
  // Admit CPU-only isolated language computations. Dynamically loading code and system interfaces are outside this task.
  if (/\b(?:eval|Function\s*\(|require|import|process|fetch|WebAssembly|Worker|Atomics|SharedArrayBuffer|WeakRef|gc|Proxy|setTimeout|Date\.now|Math\.random)\b|\$262|\$DONE|\$DONOTEVALUATE/.test(text)) return exclude('outside pure profile');
  const comments = [];
  let ast;
  try { ast = parse(text,{ecmaVersion:'latest',onComment:comments}); }
  catch { return exclude('parser'); }
  const chars = text.split('');
  for (const c of comments) for (let i=c.start;i<c.end;i++) if (!/[\n\r]/.test(chars[i])) chars[i]=' ';
  const code = chars.join('');
  const replacements = [];
  let unsupported = false;
  function walk(v, parent) {
    if (!v || typeof v !== 'object') return;
    if (Array.isArray(v)) { for (const c of v) walk(c,parent); return; }
    if (v.type==='Identifier' && ['__recordValue','__recordThrow','__records'].includes(v.name)) unsupported=true;
    if (v.type==='Identifier' && v.name==='assert' && !(parent?.type==='MemberExpression' && parent.object===v)) unsupported=true;
    if (v.type==='MemberExpression' && v.object?.name==='assert') {
      const kind = v.property?.name;
      if (parent?.type!=='CallExpression' || parent.callee!==v || v.computed ||
          !['sameValue','notSameValue','throws','compareArray'].includes(kind)) { unsupported=true; return; }
      const args=parent.arguments;
      if (args.length<2 || args.some(a=>a.type==='SpreadElement')) { unsupported=true; return; }
      const expr=kind==='throws'?args[1]:args[0];
      replacements.push([parent.start,parent.end,(kind==='throws'?'__recordThrow':'__recordValue')+'(('+code.slice(expr.start,expr.end)+'))']);
    }
    for (const child of Object.values(v)) if (typeof child==='object') walk(child,v);
  }
  walk(ast,null);
  if (unsupported || !replacements.length || replacements.length>96) return exclude('assertion interface');
  replacements.sort((a,b)=>b[0]-a[0]);
  let cursor=code.length, transformed=code;
  for (const [a,b,replacement] of replacements) {
    if (b>cursor) return exclude('nested assertion');
    transformed=transformed.slice(0,a)+replacement+transformed.slice(b);cursor=a;
  }
  const strict = !header[1].includes('noStrict');
  transformed=(strict?'"use strict";\n':'')+transformed.trim();
  const digest=sha(transformed);
  if (seen.has(digest)) return exclude('duplicate program bytes');
  seen.add(digest);
  fs.writeSync(fd,JSON.stringify({file:relative,group,sha256:sha(bytes),notice:raw.slice(0,header.index).trim(),strict,includes,program:transformed, original:(strict?'"use strict";\n':'')+code.trim()})+'\n');
}
for (const [section,groupsList] of Object.entries(groups)) for (const name of groupsList) {
  for (const file of files(path.join(root,'test',section,name))) inspect(file,section+'/'+name);
}
fs.closeSync(fd);
console.log(JSON.stringify({retained:seen.size,excluded:Object.fromEntries(tally)}));
