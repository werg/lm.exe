// Specialize the pure, recursive CommonJS subset of a sampled interpreter.
// The driver runs this tool in the same kind of isolated process as Apply.
import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';
import {compile, instantiate} from '../lm_pseudo/core.mjs';

const literal = value => ({op: 'literal', value});
const get = name => ({op: 'get', name});
const member = (object, property) => ({op: 'member', object, property});
const block = body => ({op: 'block', body});
const fn = (params, body) => ({op: 'function', name: null, arrow: true, params: params.map(name => ({name})), body: block(body)});
const returnExpr = value => ({op: 'return', value});
const call = (callee, args) => ({op: 'call', callee, args});
const unary = (operator, arg) => ({op: 'unary', operator, arg});
const dynamic = node => ({kind: 'dynamic', node});
const closure = (node, env) => ({kind: 'closure', node, env});
const intrinsic = (...path) => ({kind: 'intrinsic', path});
const isDynamic = value => value?.kind === 'dynamic';
const bin = new Map([
  ['+', (a, b) => a + b], ['>=', (a, b) => a >= b], ['<', (a, b) => a < b],
  ['===', (a, b) => a === b], ['!==', (a, b) => a !== b],
]);
const intrinsicArity = new Map([['Array.isArray', 1], ['Number', 1], ['Object.hasOwn', 2], ['Object.prototype.hasOwnProperty.call', 2]]);
const builtinPaths = new Set([
  ...intrinsicArity.keys(), 'Array', 'Object', 'Object.prototype', 'Object.prototype.hasOwnProperty', 'Error',
]);
const primitive = value => value === undefined || value === null ||
  typeof value === 'string' || typeof value === 'boolean' || (Number.isFinite(value) && !Object.is(value, -0));

function unsupported(detail) {
  throw new Error(`Unsupported specialization: ${detail}`);
}

function asIR(value) {
  if (isDynamic(value)) return value.node;
  if (value === undefined) return get('undefined');
  if (primitive(value)) return literal(value);
  unsupported('cannot residualize a closure, regex, intrinsic, or static array as a JSON value');
}

function builtinIR(path) {
  return path.slice(1).reduce((node, property) => member(node, literal(property)), get(path[0]));
}

function scopedBlock(node) {
  if (!node) return [];
  return node.op === 'block' ? node.body : [node];
}

export function specializePointer(ir, reference) {
  if (ir.format !== 'lm.pseudo/1' || !Array.isArray(ir.body)) unsupported('module ABI');
  // The sampled interpreter's input convention is a local, unescaped URI fragment.
  if (typeof reference !== 'string' || !reference.startsWith('#/') ||
      reference.length > 512 || reference.includes('%') || /~(?:[^01]|$)/.test(reference)) {
    unsupported('reference must be a local #/ fragment with RFC 6901 tilde escapes');
  }

  let fuel = 50_000;
  const stats = {staticCalls: 0, staticBranches: 0, residualBranches: 0};
  function step() {
    if (--fuel < 0) unsupported('specialization fuel exhausted');
  }
  function lookup(name, env) {
    if (!env.has(name)) unsupported(`unbound name ${name}`);
    return env.get(name);
  }
  function read(object, key) {
    if (isDynamic(key)) unsupported('runtime-computed lookup key');
    if (!primitive(key) || key === undefined) unsupported('nonprimitive lookup key');
    if (isDynamic(object)) return dynamic(member(object.node, asIR(key)));
    if (object?.kind === 'intrinsic') {
      const path = [...object.path, key];
      if (!builtinPaths.has(path.join('.'))) unsupported(`intrinsic member ${path.join('.')}`);
      return intrinsic(...path);
    }
    if ((Array.isArray(object) || typeof object === 'string') && (key === 'length' || Number.isInteger(key))) return object[key];
    unsupported(`static member ${key}`);
  }
  function invoke(callee, args, depth) {
    if (depth > 48) unsupported('interpreter recursion depth');
    if (callee?.kind === 'intrinsic') {
      const name = callee.path.join('.');
      if (args.length !== intrinsicArity.get(name)) unsupported(`intrinsic call ${name}`);
      if (args.some(isDynamic)) return dynamic(call(builtinIR(callee.path), args.map(asIR)));
      if (name === 'Number' && primitive(args[0])) return Number(args[0]);
      if (name === 'Array.isArray') return Array.isArray(args[0]);
      unsupported(`static intrinsic call ${name}`);
    }
    if (callee?.kind !== 'closure') unsupported('non-closure call');
    const {node, env} = callee;
    const frame = new Map(env);
    if (node.name) frame.set(node.name, callee);
    if (!node.params.every(param => param.name && !param.default)) unsupported('binding patterns in calls');
    node.params.forEach((param, index) => frame.set(param.name, args[index]));
    stats.staticCalls++;
    return execute(node.body.body, frame, depth, () => undefined);
  }
  function staticMethod(receiver, method, args, depth) {
    if (typeof receiver === 'string') {
      if (method === 'slice' && args.length <= 2 && args.every(Number.isInteger)) return receiver.slice(...args);
      if (method === 'split' && args.length === 1 && typeof args[0] === 'string') return receiver.split(args[0]);
      if (method === 'replace' && args.length === 2 &&
          (typeof args[0] === 'string' || args[0] instanceof RegExp) && typeof args[1] === 'string') return receiver.replace(...args);
      if (method === 'match' && args.length === 1 && typeof args[0] === 'string') return receiver.match(args[0]);
      if (method === 'startsWith' && args.length === 1 && typeof args[0] === 'string') return receiver.startsWith(args[0]);
    }
    if (Array.isArray(receiver)) {
      if (method === 'map' && args.length === 1 && args[0]?.kind === 'closure') {
        return receiver.map((item, index) => invoke(args[0], [item, index, receiver], depth + 1));
      }
      if (method === 'join' && args.length === 1 && typeof args[0] === 'string' && receiver.every(primitive)) return receiver.join(args[0]);
    }
    if (receiver instanceof RegExp && method === 'test' && args.length === 1 && typeof args[0] === 'string') return receiver.test(args[0]);
    return invoke(read(receiver, method), args, depth + 1);
  }
  function evaluate(node, env, depth) {
    step();
    if (!node) return undefined;
    switch (node.op) {
      case 'literal':
        if (!primitive(node.value)) unsupported('nonprimitive literal');
        return node.value;
      case 'regex':
        if (typeof node.pattern !== 'string' || node.pattern.length > 64 || !/^g?$/.test(node.flags)) unsupported('static regex');
        return new RegExp(node.pattern, node.flags);
      case 'get': return lookup(node.name, env);
      case 'function': return closure(node, env);
      case 'member': return read(evaluate(node.object, env, depth), evaluate(node.property, env, depth));
      case 'call': {
        const args = node.args.map(arg => evaluate(arg, env, depth));
        if (node.callee.op === 'member') {
          return staticMethod(evaluate(node.callee.object, env, depth), evaluate(node.callee.property, env, depth), args, depth);
        }
        return invoke(evaluate(node.callee, env, depth), args, depth + 1);
      }
      case 'unary': {
        const value = evaluate(node.arg, env, depth);
        if (!['!', 'typeof'].includes(node.operator)) unsupported(`unary operator ${node.operator}`);
        if (isDynamic(value)) return dynamic(unary(node.operator, value.node));
        if (node.operator === '!') return !value;
        if (value?.kind === 'closure') return 'function';
        if (value?.kind === 'intrinsic') unsupported('typeof on a static intrinsic');
        return typeof value;
      }
      case 'binary': {
        const apply = bin.get(node.operator);
        if (!apply) unsupported(`binary operator ${node.operator}`);
        const left = evaluate(node.left, env, depth), right = evaluate(node.right, env, depth);
        if (isDynamic(left) || isDynamic(right)) return dynamic({op: 'binary', operator: node.operator, left: asIR(left), right: asIR(right)});
        if (!primitive(left) || !primitive(right)) unsupported('nonprimitive static binary operands');
        return apply(left, right);
      }
      case 'logical': {
        const left = evaluate(node.left, env, depth);
        if (!['&&', '||'].includes(node.operator)) unsupported(`logical operator ${node.operator}`);
        if (isDynamic(left)) return dynamic({op: 'logical', operator: node.operator, left: left.node, right: asIR(evaluate(node.right, env, depth))});
        return node.operator === '&&' ? left && evaluate(node.right, env, depth) : left || evaluate(node.right, env, depth);
      }
      default: return unsupported(`expression ${node.op}`);
    }
  }
  function declare(statement, env, depth) {
    if (statement.kind !== 'const') unsupported('mutable local declaration');
    for (const {binding, value} of statement.bindings) {
      if (!binding.name || !value) unsupported('destructured or uninitialized declaration');
      env.set(binding.name, evaluate(value, env, depth));
    }
  }
  function execute(statements, env, depth, fallthrough) {
    step();
    if (!statements.length) return fallthrough();
    const [head, ...tail] = statements;
    const next = () => execute(tail, env, depth, fallthrough);
    switch (head.op) {
      case 'return': return evaluate(head.value, env, depth);
      case 'declare': declare(head, env, depth); return next();
      case 'if': {
        const condition = evaluate(head.test, env, depth);
        const choose = node => execute(scopedBlock(node), new Map(env), depth, next);
        if (!isDynamic(condition)) {
          stats.staticBranches++;
          return choose(condition ? head.yes : head.no);
        }
        stats.residualBranches++;
        // Each continuation needs its own environment because declarations in
        // the tail may capture it while this branch is being specialized.
        const branch = node => execute(scopedBlock(node), new Map(env), depth,
          () => execute(tail, new Map(env), depth, fallthrough));
        const yes = asIR(branch(head.yes)), no = asIR(branch(head.no));
        return dynamic({op: 'conditional', test: condition.node, yes, no});
      }
      case 'throw': {
        const error = head.value;
        if (error.op !== 'new' || error.callee.op !== 'get' || error.callee.name !== 'Error' ||
            lookup('Error', env)?.kind !== 'intrinsic' || error.args.length !== 1) unsupported('thrown expression');
        const args = error.args.map(arg => asIR(evaluate(arg, env, depth)));
        return dynamic(call(fn([], [{op: 'throw', value: {op: 'new', callee: get('Error'), args}}]), []));
      }
      default: return unsupported(`statement ${head.op}`);
    }
  }

  const env = new Map([
    ['Array', intrinsic('Array')], ['Object', intrinsic('Object')], ['Number', intrinsic('Number')],
    ['Error', intrinsic('Error')], ['undefined', undefined],
  ]);
  let exported = null;
  const target = member(get('module'), literal('exports'));
  for (const statement of ir.body) {
    if (statement.op === 'define') env.set(statement.name, closure(statement, env));
  }
  for (const statement of ir.body) {
    if (statement.op === 'define') continue;
    if (statement.op === 'declare') declare(statement, env, 0);
    else if (!exported && statement.op === 'expression' && statement.value.op === 'assign' &&
        statement.value.operator === '=' && JSON.stringify(statement.value.target) === JSON.stringify(target)) {
      exported = evaluate(statement.value.value, env, 0);
    } else unsupported(`module statement ${statement.op}`);
  }
  if (exported?.kind !== 'closure' || exported.node.params.length !== 2) unsupported('expected exported interpreter(reference, document)');
  const residual = asIR(invoke(exported, [reference, dynamic(get('document'))], 0));
  return {ir: {format: 'lm.pseudo/1', body: [{
    op: 'expression', value: {op: 'assign', operator: '=', target, prefix: false, value: fn(['document'], [returnExpr(residual)])},
  }]}, stats};
}

function emitExpression(node) {
  const emit = emitExpression;
  switch (node.op) {
    case 'literal':
      if (node.value !== undefined && primitive(node.value)) return JSON.stringify(node.value);
      break;
    case 'get':
      if (['Array', 'Object', 'Number', 'Error', 'document', 'undefined'].includes(node.name)) return node.name;
      break;
    case 'member':
      if (node.property.op === 'literal' && primitive(node.property.value) && node.property.value !== undefined) {
        return `(${emit(node.object)})[${emit(node.property)}]`;
      }
      break;
    case 'call':
      if (node.callee.op === 'member' || node.callee.op === 'get' || node.callee.op === 'function') {
        return `(${emit(node.callee)})(${node.args.map(emit).join(', ')})`;
      }
      break;
    case 'new':
      if (node.callee.op === 'get' && node.callee.name === 'Error' && node.args.length === 1) return `new Error(${emit(node.args[0])})`;
      break;
    case 'function': {
      const [statement] = node.body.body;
      if (node.params.length === 0 && node.body.body.length === 1 && statement.op === 'throw') {
        return `() => { throw ${emit(statement.value)}; }`;
      }
      break;
    }
    case 'unary':
      if (['typeof', '!'].includes(node.operator)) return `(${node.operator} ${emit(node.arg)})`;
      break;
    case 'binary':
    case 'logical':
      if (bin.has(node.operator) || ['&&', '||'].includes(node.operator)) return `(${emit(node.left)} ${node.operator} ${emit(node.right)})`;
      break;
    case 'conditional':
      return `(${emit(node.test)} ? ${emit(node.yes)} : ${emit(node.no)})`;
  }
  throw new Error(`Unsupported emitter operation: ${node.op}`);
}

export function emitPointer(ir) {
  const assignment = ir.body?.[0]?.value;
  const exported = assignment?.value;
  const statement = exported?.body?.body?.[0];
  if (ir.format !== 'lm.pseudo/1' || ir.body?.length !== 1 || ir.body[0].op !== 'expression' ||
      assignment?.op !== 'assign' || assignment.operator !== '=' ||
      JSON.stringify(assignment.target) !== JSON.stringify(member(get('module'), literal('exports'))) ||
      exported?.op !== 'function' || exported.params?.length !== 1 || exported.params[0].name !== 'document' ||
      exported.body.body.length !== 1 || statement?.op !== 'return') throw new Error('Unsupported unary residual ABI');

  return `'use strict';
module.exports = document => ${emitExpression(statement.value)};

if (require.main === module) {
  const {readFileSync} = require('node:fs');
  for (const line of readFileSync(0, 'utf8').trimEnd().split('\\n')) {
    if (!line) continue;
    try {
      const value = module.exports(JSON.parse(line));
      process.stdout.write(JSON.stringify(value === undefined ? {missing: true} : {value}) + '\\n');
    } catch (error) {
      process.stdout.write(JSON.stringify({error: {name: error.name, message: error.message}}) + '\\n');
    }
  }
}
`;
}

function observe(callable, args) {
  try {
    const value = callable(...args);
    return value === undefined ? {missing: true} : {value};
  } catch (error) {
    return {error: {name: error.name, message: error.message}};
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const request = JSON.parse(readFileSync(0, 'utf8'));
  let response;
  switch (request.action) {
    case 'lower': response = compile(request.source); break;
    case 'specialize': response = specializePointer(request.ir, request.reference); break;
    case 'emit': response = emitPointer(request.ir); break;
    case 'apply': {
      const callable = instantiate({entry: request.ir}, 'entry').exports;
      response = request.args.map(args => observe(callable, args));
      break;
    }
    default: throw new Error('Unknown pointer composition stage');
  }
  console.log(JSON.stringify(response));
}
