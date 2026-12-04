// A deliberately small executable IR for synchronous CommonJS numeric modules.
// This is an interpreter, not a sandbox for untrusted input.
import {parse} from 'acorn';

const exprTypes = new Set(['Literal', 'Identifier', 'MemberExpression', 'CallExpression', 'FunctionExpression', 'UnaryExpression', 'BinaryExpression', 'LogicalExpression', 'ConditionalExpression', 'AssignmentExpression', 'NewExpression']);
const stmtTypes = new Set(['ExpressionStatement', 'VariableDeclaration', 'ReturnStatement', 'IfStatement', 'ThrowStatement', 'BlockStatement']);
const binaryOps = new Set(['+', '-', '*', '/', '%', '===', '!==', '<', '>', '<=', '>=']);
const unaryOps = new Set(['!', '+', '-', 'typeof']);

function lower(node) {
  if (!node) return null;
  if (!exprTypes.has(node.type) && !stmtTypes.has(node.type)) throw new SyntaxError(`unsupported ${node.type} at ${node.start}`);
  const L = lower;
  switch (node.type) {
    case 'Literal': if (node.regex || typeof node.value === 'bigint') throw new SyntaxError('unsupported literal'); return {op:'literal', value:node.value};
    case 'Identifier': return {op:'get', name:node.name};
    case 'MemberExpression': if (node.optional) throw new SyntaxError('optional member'); return {op:'member', object:L(node.object), property:node.computed ? L(node.property) : {op:'literal',value:node.property.name}};
    case 'CallExpression': case 'NewExpression': if (node.optional || node.arguments.some(x => x.type === 'SpreadElement')) throw new SyntaxError('optional/spread call'); return {op:node.type === 'CallExpression' ? 'call':'new', callee:L(node.callee), args:node.arguments.map(L)};
    case 'FunctionExpression': if (node.async || node.generator || node.params.some(x => x.type !== 'Identifier')) throw new SyntaxError('unsupported function'); return {op:'function', name:node.id?.name ?? null, params:node.params.map(x=>x.name), body:L(node.body)};
    case 'UnaryExpression': if (!unaryOps.has(node.operator)) throw new SyntaxError(`unsupported unary ${node.operator}`); return {op:'unary', operator:node.operator, arg:L(node.argument)};
    case 'BinaryExpression': if (!binaryOps.has(node.operator)) throw new SyntaxError(`unsupported binary ${node.operator}`); return {op:'binary', operator:node.operator, left:L(node.left), right:L(node.right)};
    case 'LogicalExpression': if (!['&&','||'].includes(node.operator)) throw new SyntaxError(`unsupported logical ${node.operator}`); return {op:'logical', operator:node.operator, left:L(node.left), right:L(node.right)};
    case 'ConditionalExpression': return {op:'conditional', test:L(node.test), yes:L(node.consequent), no:L(node.alternate)};
    case 'AssignmentExpression': if (node.operator !== '=' || node.left.type !== 'MemberExpression') throw new SyntaxError('unsupported assignment'); return {op:'assign', target:L(node.left), value:L(node.right)};
    case 'ExpressionStatement': return {op:'expression', value:L(node.expression)};
    case 'VariableDeclaration': if (node.declarations.some(d=>d.id.type !== 'Identifier' || !d.init)) throw new SyntaxError('unsupported declaration'); return {op:'declare', bindings:node.declarations.map(d=>({name:d.id.name, value:L(d.init)}))};
    case 'ReturnStatement': return {op:'return', value:L(node.argument)};
    case 'IfStatement': return {op:'if', test:L(node.test), yes:L(node.consequent), no:L(node.alternate)};
    case 'ThrowStatement': return {op:'throw', value:L(node.argument)};
    case 'BlockStatement': return {op:'block', body:node.body.map(L)};
  }
}
export function compile(source) {
  const ast = parse(source, {ecmaVersion:2022, sourceType:'script'});
  return {format:'lm.pseudo/1', body:ast.body.map(lower)};
}

class Env {
  constructor(parent=null) { this.parent=parent; this.values=new Map(); }
  get(name) { if (this.values.has(name)) return this.values.get(name); if (this.parent) return this.parent.get(name); throw new ReferenceError(`${name} is not defined`); }
  set(name,value) { this.values.set(name,value); }
}
function binary(op,a,b,stats) {
  // Guarded specialization: number remainder; retain JavaScript coercion otherwise.
  if (op === '%' && typeof a === 'number' && typeof b === 'number') { stats.numericRemainder++; return a % b; }
  switch(op) {
    case '+': return a+b; case '-': return a-b; case '*': return a*b; case '/': return a/b; case '%': return a%b;
    case '===': return a===b; case '!==': return a!==b; case '<': return a<b; case '>': return a>b; case '<=': return a<=b; case '>=': return a>=b;
    default: throw new Error(`unknown operator ${op}`);
  }
}
function member(node,env,stats) { const object=evaluate(node.object,env,stats); const key=evaluate(node.property,env,stats); return [object,key]; }
function evaluate(n,e,s) {
  if (!n) return undefined;
  switch(n.op) {
    case 'literal': return n.value;
    case 'get': return e.get(n.name);
    case 'member': { const [o,k]=member(n,e,s); return o[k]; }
    case 'function': { const f=function(...args) { const inner=new Env(e); if(n.name) inner.set(n.name,f); n.params.forEach((p,i)=>inner.set(p,args[i])); const r=execute(n.body,inner,s); return r?.value; }; return f; }
    case 'call': case 'new': { let fn, receiver; if(n.callee.op === 'member') { const [o,k]=member(n.callee,e,s); receiver=o; fn=o[k]; } else fn=evaluate(n.callee,e,s); const args=n.args.map(x=>evaluate(x,e,s)); return n.op === 'new' ? Reflect.construct(fn,args) : Reflect.apply(fn,receiver,args); }
    case 'unary': { const a=evaluate(n.arg,e,s); switch(n.operator) { case '!':return !a; case '+':return +a; case '-':return -a; case 'typeof':return typeof a; } break; }
    case 'binary': return binary(n.operator,evaluate(n.left,e,s),evaluate(n.right,e,s),s);
    case 'logical': { const a=evaluate(n.left,e,s); return n.operator==='&&' ? a && evaluate(n.right,e,s) : a || evaluate(n.right,e,s); }
    case 'conditional': return evaluate(n.test,e,s) ? evaluate(n.yes,e,s) : evaluate(n.no,e,s);
    case 'assign': { const [o,k]=member(n.target,e,s); return o[k]=evaluate(n.value,e,s); }
  }
  throw new Error(`unknown expression ${n.op}`);
}
function execute(n,e,s) {
  if (!n) return;
  switch(n.op) {
    case 'block': for(const stmt of n.body) { const r=execute(stmt,e,s); if(r) return r; } return;
    case 'expression': evaluate(n.value,e,s); return;
    case 'declare': for(const b of n.bindings) e.set(b.name,evaluate(b.value,e,s)); return;
    case 'return': return {value:evaluate(n.value,e,s)};
    case 'if': return execute(evaluate(n.test,e,s) ? n.yes : n.no,e,s);
    case 'throw': throw evaluate(n.value,e,s);
    default: throw new Error(`unknown statement ${n.op}`);
  }
}
export function instantiate(modules, entry) {
  const cache=new Map(), stats={numericRemainder:0};
  function requireModule(name) {
    if(cache.has(name)) return cache.get(name).exports;
    if(!Object.hasOwn(modules,name)) throw new Error(`unknown module ${name}`);
    const ir=modules[name]; if(ir.format !== 'lm.pseudo/1' || !Array.isArray(ir.body)) throw new Error('invalid lm.pseudo module');
    const module={exports:{}}; cache.set(name,module);
    const e=new Env(); for (const [k,v] of Object.entries({module, exports:module.exports, require:requireModule, Math, Number, isFinite, Error, TypeError})) e.set(k,v);
    try { execute({op:'block',body:ir.body},e,stats); } catch(error) { cache.delete(name); throw error; }
    return module.exports;
  }
  return {exports:requireModule(entry), stats};
}
