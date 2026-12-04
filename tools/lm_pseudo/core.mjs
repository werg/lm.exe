// Executable subset of CommonJS. Run guest IR only inside OS isolation.
import {parse} from 'acorn';
import {posix} from 'node:path';

const binaryOps = new Set(['+', '-', '*', '/', '%', '===', '!==', '==', '!=', '<', '>', '<=', '>=', 'in', 'instanceof', '**', '&', '|', '^', '<<', '>>', '>>>']);
const unaryOps = new Set(['!', '+', '-', 'typeof', '~', 'void', 'delete']);
const compoundOps = new Set(['+=', '-=', '*=', '/=', '%=', '**=', '<<=', '>>=', '>>>=', '&=', '|=', '^=']);

function unsupported(node) {
  throw new SyntaxError(`unsupported ${node.type} at ${node.start}`);
}

function binding(node) {
  if (node.type === 'Identifier') return {name: node.name};
  if (node.type === 'AssignmentPattern') return {...binding(node.left), default: lower(node.right)};
  if (node.type === 'ObjectPattern') return {properties: node.properties.map(property => {
    if (property.type !== 'Property' || property.computed) unsupported(property);
    return {key: property.key.name ?? property.key.value, binding: binding(property.value)};
  })};
  return unsupported(node);
}

// A closed JSON literal can travel as data. Each evaluation must still allocate fresh guest objects.
const parseStaticData = JSON.parse.bind(JSON);
function literalData(node) {
  if (node?.type === 'Literal' && !node.regex && !node.bigint) {
    const value = node.value;
    if (value === null || typeof value === 'string' || typeof value === 'boolean' ||
        (typeof value === 'number' && Number.isFinite(value) && !Object.is(value, -0))) return value;
  }
  if (node?.type === 'ArrayExpression') {
    const items = [];
    for (const element of node.elements) {
      const value = literalData(element);
      if (value === undefined) return undefined;
      items.push(value);
    }
    return items;
  }
  if (node?.type === 'ObjectExpression') {
    const data = Object.create(null);
    for (const p of node.properties) {
      if (p.type !== 'Property' || p.kind !== 'init' || p.method || p.computed || p.shorthand) return undefined;
      const key = p.key.name ?? p.key.value;
      if (key === '__proto__') return undefined;
      const value = literalData(p.value);
      if (value === undefined) return undefined;
      data[key] = value;
    }
    return data;
  }
  return undefined;
}

const compactDataNodes = new WeakSet();

function lower(node) {
  if (!node) return null;
  if (compactDataNodes.has(node) &&
      ((node.type === 'ArrayExpression' && node.elements.length >= 32) ||
       (node.type === 'ObjectExpression' && node.properties.length >= 32))) {
    const data = literalData(node);
    if (data !== undefined) return {op: 'jsonData', json: JSON.stringify(data)};
  }
  switch (node.type) {
    case 'Literal':
      if (node.regex) return {op: 'regex', ...node.regex};
      if (typeof node.value === 'bigint' || (typeof node.value === 'number' && !Number.isFinite(node.value))) unsupported(node);
      return {op: 'literal', value: node.value};
    case 'Identifier': return {op: 'get', name: node.name};
    case 'ThisExpression': return {op: 'get', name: 'this'};
    case 'MemberExpression':
      if (node.optional) unsupported(node);
      return {op: 'member', object: lower(node.object), property: node.computed ? lower(node.property) : {op: 'literal', value: node.property.name}};
    case 'CallExpression':
    case 'NewExpression':
      if (node.optional || node.arguments.some(arg => arg.type === 'SpreadElement')) unsupported(node);
      return {op: node.type === 'CallExpression' ? 'call' : 'new', callee: lower(node.callee), args: node.arguments.map(lower)};
    case 'ArrowFunctionExpression':
    case 'FunctionExpression':
    case 'FunctionDeclaration':
      if (node.async || node.generator) unsupported(node);
      return {
        op: node.type === 'FunctionDeclaration' ? 'define' : 'function',
        name: node.id?.name ?? null,
        arrow: node.type === 'ArrowFunctionExpression',
        params: node.params.map(binding),
        body: node.expression ? {op: 'block', body: [{op: 'return', value: lower(node.body)}]} : lower(node.body),
      };
    case 'UnaryExpression':
      if (!unaryOps.has(node.operator) ||
          (node.operator === 'delete' && node.argument.type !== 'MemberExpression')) unsupported(node);
      return {op: 'unary', operator: node.operator, arg: lower(node.argument),
        ...(node.operator === 'delete' && {strict: node.strictDelete})};
    case 'BinaryExpression':
      if (!binaryOps.has(node.operator)) unsupported(node);
      return {op: 'binary', operator: node.operator, left: lower(node.left), right: lower(node.right)};
    case 'LogicalExpression':
      if (!['&&', '||', '??'].includes(node.operator)) unsupported(node);
      return {op: 'logical', operator: node.operator, left: lower(node.left), right: lower(node.right)};
    case 'ConditionalExpression': return {op: 'conditional', test: lower(node.test), yes: lower(node.consequent), no: lower(node.alternate)};
    case 'SequenceExpression': return {op: 'sequence', values: node.expressions.map(lower)};
    case 'AssignmentExpression':
    case 'UpdateExpression': {
      const target = node.left ?? node.argument;
      if (!['Identifier', 'MemberExpression'].includes(target.type) ||
          (!['=', '++', '--', '&&=', '||=', '??='].includes(node.operator) && !compoundOps.has(node.operator))) unsupported(node);
      return {op: 'assign', operator: node.operator, target: lower(target), value: lower(node.right), prefix: node.prefix ?? false};
    }
    case 'TemplateLiteral':
      return {op: 'template', strings: node.quasis.map(part => part.value.cooked), values: node.expressions.map(lower)};
    case 'ArrayExpression':
      return {op: 'array', elements: node.elements.map(element =>
        element?.type === 'SpreadElement' ? {spread: lower(element.argument)} : lower(element))};
    case 'ObjectExpression':
      return {op: 'object', properties: node.properties.map(property => {
        if (property.type === 'SpreadElement') return {spread: lower(property.argument)};
        if (property.kind !== 'init' || property.method || (!property.computed && (property.key.name ?? property.key.value) === '__proto__')) unsupported(property);
        return {key: property.computed ? lower(property.key) : {op: 'literal', value: property.key.name ?? property.key.value}, value: lower(property.value)};
      })};
    case 'ExpressionStatement': return {op: 'expression', value: lower(node.expression)};
    case 'EmptyStatement': return {op: 'expression', value: null};
    case 'VariableDeclaration':
      return {op: 'declare', kind: node.kind, bindings: node.declarations.map(declaration => ({binding: binding(declaration.id), value: lower(declaration.init)}))};
    case 'ReturnStatement': return {op: 'return', value: lower(node.argument)};
    case 'IfStatement': return {op: 'if', test: lower(node.test), yes: lower(node.consequent), no: lower(node.alternate)};
    case 'SwitchStatement':
      return {op: 'switch', discriminant: lower(node.discriminant),
        cases: node.cases.map(item => ({test: lower(item.test), body: item.consequent.map(lower)}))};
    case 'TryStatement':
      return {op: 'try', body: lower(node.block), handler: node.handler && {binding: node.handler.param && binding(node.handler.param), body: lower(node.handler.body)}, finalizer: lower(node.finalizer)};
    case 'ThrowStatement': return {op: 'throw', value: lower(node.argument)};
    case 'BlockStatement': return {op: 'block', body: node.body.map(lower)};
    case 'ForStatement':
      return {op: 'for', init: node.init?.type === 'VariableDeclaration' ? lower(node.init) : {op: 'expression', value: lower(node.init)}, test: lower(node.test), update: lower(node.update), body: lower(node.body)};
    case 'ForInStatement':
    case 'ForOfStatement': {
      const declaration = node.left;
      const forIn = node.type === 'ForInStatement';
      if (forIn && (declaration.type === 'Identifier' || declaration.type === 'MemberExpression')) {
        return {op: 'forIn', target: lower(declaration), iterable: lower(node.right), body: lower(node.body)};
      }
      if (node.await || declaration.type !== 'VariableDeclaration' || declaration.declarations.length !== 1 ||
          declaration.declarations[0].init) unsupported(node);
      return {op: forIn ? 'forIn' : 'forOf', kind: declaration.kind, binding: binding(declaration.declarations[0].id),
        iterable: lower(node.right), body: lower(node.body)};
    }
    case 'WhileStatement': return {op: 'while', test: lower(node.test), body: lower(node.body)};
    case 'DoWhileStatement': return {op: 'doWhile', test: lower(node.test), body: lower(node.body)};
    case 'ContinueStatement':
    case 'BreakStatement':
      if (node.label) unsupported(node);
      return {op: node.type === 'ContinueStatement' ? 'continue' : 'break'};
    default: return unsupported(node);
  }
}

function markLoweringOptions(node, strict, compactData) {
  if (!node || typeof node.type !== 'string') return;
  if (compactData && (node.type === 'ArrayExpression' || node.type === 'ObjectExpression')) {
    compactDataNodes.add(node);
  }
  const statements = node.type === 'Program' ? node.body :
    (node.type === 'FunctionDeclaration' || node.type === 'FunctionExpression' || node.type === 'ArrowFunctionExpression')
      ? node.body?.body : undefined;
  strict ||= Array.isArray(statements) && statements.some(statement => statement.directive === 'use strict');
  if (node.type === 'UnaryExpression' && node.operator === 'delete') node.strictDelete = strict;
  for (const child of Object.values(node)) {
    if (Array.isArray(child)) child.forEach(item => markLoweringOptions(item, strict, compactData));
    else markLoweringOptions(child, strict, compactData);
  }
}

export function compile(source, {compactData = false} = {}) {
  const ast = parse(source, {ecmaVersion: 2022, sourceType: 'script'});
  markLoweringOptions(ast, false, compactData === true);
  return {format: 'lm.pseudo/1', body: ast.body.map(lower)};
}

const uninitialized = Symbol('uninitialized binding');

class Env {
  constructor(parent = null) {
    this.parent = parent;
    this.values = new Map();
    this.functionScope = parent?.functionScope ?? this;
  }

  resolve(name) {
    return this.values.has(name) ? this : this.parent?.resolve(name);
  }

  get(name) {
    const owner = this.resolve(name);
    if (!owner) throw new ReferenceError(`${name} is not defined`);
    const value = owner.values.get(name);
    if (value === uninitialized) throw new ReferenceError(`Cannot access '${name}' before initialization`);
    return value;
  }

  assign(name, value) {
    const owner = this.resolve(name);
    this.get(name);
    if (owner.constants?.has(name)) throw new TypeError('Assignment to constant variable.');
    owner.values.set(name, value);
  }
}

function names(pattern) {
  return pattern.name === undefined ? pattern.properties.flatMap(property => names(property.binding)) : [pattern.name];
}

function reserveVars(node, env) {
  if (!node) return;
  if (node.op === 'declare' && node.kind === 'var') {
    for (const {binding} of node.bindings) {
      for (const name of names(binding)) if (!env.values.has(name)) env.values.set(name, undefined);
    }
    return;
  }
  if (node.op === 'block') node.body.forEach(child => reserveVars(child, env));
  else if (node.op === 'if') {
    reserveVars(node.yes, env);
    reserveVars(node.no, env);
  } else if (node.op === 'for') {
    reserveVars(node.init, env);
    reserveVars(node.body, env);
  } else if (node.op === 'forOf' || node.op === 'forIn') {
    if (node.kind === 'var') {
      for (const name of names(node.binding)) if (!env.values.has(name)) env.values.set(name, undefined);
    }
    reserveVars(node.body, env);
  } else if (node.op === 'while' || node.op === 'doWhile') reserveVars(node.body, env);
  else if (node.op === 'switch') {
    for (const clause of node.cases) for (const statement of clause.body) reserveVars(statement, env);
  }
  else if (node.op === 'try') {
    reserveVars(node.body, env);
    reserveVars(node.handler?.body, env);
    reserveVars(node.finalizer, env);
  }
}

function bind(pattern, value, target, env, state) {
  if (value === undefined && pattern.default) value = evaluate(pattern.default, env, state);
  if (pattern.name !== undefined) target.values.set(pattern.name, value);
  else {
    if (value === null || value === undefined) throw new TypeError('Cannot destructure null or undefined');
    for (const {key, binding} of pattern.properties) bind(binding, value[key], target, env, state);
  }
}

function binary(op, a, b, state) {
  if (op === '%' && state.specialize && typeof a === 'number' && typeof b === 'number') {
    state.stats.numericRemainder++;
    return a % b;
  }
  switch (op) {
    case '+': return a + b;
    case '-': return a - b;
    case '*': return a * b;
    case '/': return a / b;
    case '%': return a % b;
    case '===': return a === b;
    case '!==': return a !== b;
    case '==': return a == b;
    case '!=': return a != b;
    case '<': return a < b;
    case '>': return a > b;
    case '<=': return a <= b;
    case '>=': return a >= b;
    case 'in': return a in b;
    case 'instanceof': return a instanceof b;
    case '**': return a ** b;
    case '&': return a & b;
    case '|': return a | b;
    case '^': return a ^ b;
    case '<<': return a << b;
    case '>>': return a >> b;
    case '>>>': return a >>> b;
    default: throw new Error(`unknown operator ${op}`);
  }
}

function member(node, env, state) {
  const object = evaluate(node.object, env, state);
  const key = evaluate(node.property, env, state);
  return [object, key];
}

function makeFunction(node, env, state) {
  const closure = node.name && node.op === 'function' ? new Env(env) : env;
  function invoke(receiver, args) {
    state.calledModules?.add(state.moduleId);
    const local = new Env(closure);
    local.functionScope = local;
    if (!node.arrow) {
      local.values.set('this', receiver);
      local.values.set('arguments', args);
    }
    for (const pattern of node.params) for (const name of names(pattern)) local.values.set(name, uninitialized);
    node.params.forEach((pattern, index) => bind(pattern, args[index], local, local, state));
    reserveVars(node.body, local);
    state.stats.calls++;
    return executeBlock(node.body.body, local, state)?.value;
  }
  const fn = node.arrow ? (...args) => invoke(undefined, args) : function () {
    return invoke(this, arguments);
  };
  Object.defineProperty(fn, 'name', {value: node.name ?? ''});
  const firstDefault = node.params.findIndex(parameter => parameter.default);
  Object.defineProperty(fn, 'length', {value: firstDefault === -1 ? node.params.length : firstDefault});
  if (closure !== env) closure.values.set(node.name, fn);
  return fn;
}

function condition(node, env, state) {
  const value = Boolean(evaluate(node, env, state));
  state.stats.branches[value ? 'taken' : 'skipped']++;
  return value;
}

function evaluate(node, env, state) {
  if (!node) return undefined;
  switch (node.op) {
    case 'jsonData': return parseStaticData(node.json);
    case 'literal': return node.value;
    case 'regex': return new RegExp(node.pattern, node.flags);
    case 'get': return env.get(node.name);
    case 'member': {
      const [object, key] = member(node, env, state);
      return object[key];
    }
    case 'function': return makeFunction(node, env, state);
    case 'call':
    case 'new': {
      const [receiver, key] = node.callee.op === 'member' ? member(node.callee, env, state) : [];
      const fn = node.callee.op === 'member' ? receiver[key] : evaluate(node.callee, env, state);
      const args = node.args.map(arg => evaluate(arg, env, state));
      return node.op === 'new' ? Reflect.construct(fn, args) : Reflect.apply(fn, receiver, args);
    }
    case 'unary': {
      if (node.operator === 'typeof' && node.arg.op === 'get' && !env.resolve(node.arg.name)) return 'undefined';
      if (node.operator === 'delete') {
        if (node.arg.op !== 'member') throw new Error('delete requires a member operand');
        const [object, key] = member(node.arg, env, state);
        if (node.strict || object === null || object === undefined) return delete object[key];
        return Reflect.deleteProperty(Object(object), key);
      }
      const value = evaluate(node.arg, env, state);
      switch (node.operator) {
        case '!': return !value;
        case '+': return +value;
        case '-': return -value;
        case 'typeof': return typeof value;
        case '~': return ~value;
        case 'void': return undefined;
        default: throw new Error(`unknown unary operator ${node.operator}`);
      }
    }
    case 'binary': return binary(node.operator, evaluate(node.left, env, state), evaluate(node.right, env, state), state);
    case 'logical': {
      const left = evaluate(node.left, env, state);
      switch (node.operator) {
        case '&&': return left && evaluate(node.right, env, state);
        case '||': return left || evaluate(node.right, env, state);
        case '??': return left ?? evaluate(node.right, env, state);
        default: throw new Error(`unknown logical operator ${node.operator}`);
      }
    }
    case 'conditional': return evaluate(condition(node.test, env, state) ? node.yes : node.no, env, state);
    case 'sequence': {
      let value;
      for (const item of node.values) value = evaluate(item, env, state);
      return value;
    }
    case 'template': return node.values.reduce((text, value, index) =>
      `${text}${evaluate(value, env, state)}${node.strings[index + 1]}`, node.strings[0]);
    case 'array': {
      const result = [];
      const append = value => Object.defineProperty(result, result.length, {
        value, configurable: true, enumerable: true, writable: true,
      });
      for (const element of node.elements) {
        if (element === null) result.length++;
        else if (element.spread) {
          for (const value of evaluate(element.spread, env, state)) append(value);
        } else append(evaluate(element, env, state));
      }
      return result;
    }
    case 'object': {
      const object = {};
      for (const entry of node.properties) {
        if (entry.spread) {
          Object.defineProperties(object, Object.getOwnPropertyDescriptors({...evaluate(entry.spread, env, state)}));
        } else {
          const key = evaluate(entry.key, env, state);
          Object.defineProperty(object, key, {
            value: evaluate(entry.value, env, state), enumerable: true, configurable: true, writable: true,
          });
        }
      }
      return object;
    }
    case 'assign': {
      const target = node.target;
      const isMember = target.op === 'member';
      const [object, key] = isMember ? member(target, env, state) : [undefined, target.name];
      let previous;
      if (node.operator !== '=') previous = isMember ? object[key] : env.get(key);
      if ((node.operator === '&&=' && !previous) || (node.operator === '||=' && previous) ||
          (node.operator === '??=' && previous != null)) return previous;
      if (node.operator === '++' || node.operator === '--') previous = +previous;
      let value;
      switch (node.operator) {
        case '=': case '&&=': case '||=': case '??=': value = evaluate(node.value, env, state); break;
        case '++': value = previous + 1; break;
        case '--': value = previous - 1; break;
        default:
          if (!compoundOps.has(node.operator)) throw new Error(`unknown assignment operator ${node.operator}`);
          value = binary(node.operator.slice(0, -1), previous, evaluate(node.value, env, state), state);
      }
      if (isMember) object[key] = value;
      else env.assign(key, value);
      return (node.operator === '++' || node.operator === '--') && !node.prefix ? previous : value;
    }
    default: throw new Error(`unknown expression ${node.op}`);
  }
}

function prepareBlock(body, env, state) {
  for (const statement of body) {
    if (statement.op === 'declare' && statement.kind !== 'var') {
      for (const {binding} of statement.bindings) for (const name of names(binding)) {
        env.values.set(name, uninitialized);
        if (statement.kind === 'const') (env.constants ??= new Set()).add(name);
      }
    } else if (statement.op === 'define') {
      env.values.set(statement.name, makeFunction(statement, env, state));
    }
  }
}

function executeBlock(body, env, state) {
  prepareBlock(body, env, state);
  for (const statement of body) {
    const result = execute(statement, env, state);
    if (result) return result;
  }
}

function execute(node, env, state) {
  if (!node) return;
  switch (node.op) {
    case 'block': return executeBlock(node.body, new Env(env), state);
    case 'define': return;
    case 'expression': evaluate(node.value, env, state); return;
    case 'declare':
      for (const entry of node.bindings) {
        if (node.kind === 'var' && !entry.value) continue;
        bind(entry.binding, evaluate(entry.value, env, state), node.kind === 'var' ? env.functionScope : env, env, state);
      }
      return;
    case 'return': return {op: 'return', value: evaluate(node.value, env, state)};
    case 'if': return execute(condition(node.test, env, state) ? node.yes : node.no, env, state);
    case 'switch': {
      const input = evaluate(node.discriminant, env, state);
      const scope = new Env(env);
      for (const clause of node.cases) prepareBlock(clause.body, scope, state);
      let fallback = -1;
      let start = node.cases.findIndex(({test}, index) => {
        if (test === null) {
          fallback = index;
          return false;
        }
        return evaluate(test, scope, state) === input;
      });
      if (start < 0) start = fallback;
      for (let i = start; i >= 0 && i < node.cases.length; i++) {
        for (const statement of node.cases[i].body) {
          const result = execute(statement, scope, state);
          if (result?.op === 'break') return;
          if (result) return result;
        }
      }
      return;
    }
    case 'throw': throw evaluate(node.value, env, state);
    case 'break':
    case 'continue': return {op: node.op};
    case 'doWhile':
      do {
        const result = execute(node.body, env, state);
        if (result?.op === 'break') return;
        if (result?.op === 'return') return result;
      } while (condition(node.test, env, state));
      return;
    case 'forOf':
    case 'forIn': {
      // The lexical loop binding remains uninitialized during RHS evaluation.
      const lexical = node.kind === 'const' || node.kind === 'let';
      const head = lexical ? new Env(env) : env;
      const bound = node.binding ? names(node.binding) : [];
      if (lexical) for (const name of bound) head.values.set(name, uninitialized);
      const source = evaluate(node.iterable, head, state);
      function iteration(item) {
        const scope = lexical ? new Env(env) : env;
        if (lexical) for (const name of bound) scope.values.set(name, uninitialized);
        if (node.kind === 'const') scope.constants = new Set(bound);
        if (node.target?.op === 'member') {
          const [object, key] = member(node.target, scope, state);
          object[key] = item;
        } else if (node.target?.op === 'get') {
          scope.assign(node.target.name, item);
        } else {
          bind(node.binding, item, lexical ? scope : env.functionScope, scope, state);
        }
        return execute(node.body, scope, state);
      }
      if (node.op === 'forIn') {
        for (const key in source) {
          const result = iteration(key);
          if (result?.op === 'break') return;
          if (result?.op === 'return') return result;
        }
      } else {
        for (const item of source) {
          const result = iteration(item);
          if (result?.op === 'break') return;
          if (result?.op === 'return') return result;
        }
      }
      return;
    }
    case 'for':
    case 'while': {
      const init = node.init;
      const lexical = init?.op === 'declare' && init.kind !== 'var';
      let scope = lexical ? new Env(env) : env;
      if (lexical) {
        const bound = init.bindings.flatMap(({binding}) => names(binding));
        for (const name of bound) scope.values.set(name, uninitialized);
        if (init.kind === 'const') scope.constants = new Set(bound);
      }
      execute(init, scope, state);
      // Initializer closures retain the first environment. Test, body and
      // update closures retain the iteration in which they were created.
      function nextIteration() {
        if (!lexical || init.kind !== 'let') return;
        const previous = scope;
        scope = new Env(env);
        scope.values = new Map(previous.values);
      }
      nextIteration();
      while (!node.test || condition(node.test, scope, state)) {
        const result = execute(node.body, scope, state);
        if (result?.op === 'break') return;
        if (result?.op === 'return') return result;
        nextIteration();
        evaluate(node.update, scope, state);
      }
      return;
    }
    case 'try': {
      let result;
      let final;
      try {
        try {
          result = execute(node.body, env, state);
        } catch (error) {
          if (!node.handler) throw error;
          state.stats.caught++;
          const scope = new Env(env);
          if (node.handler.binding) bind(node.handler.binding, error, scope, scope, state);
          result = execute(node.handler.body, scope, state);
        }
      } finally {
        final = execute(node.finalizer, env, state);
        if (final) return final;
      }
      return result;
    }
    default: throw new Error(`unknown statement ${node.op}`);
  }
}

export function instantiate(modules, entry, {imports = {}, globals = {}, specialize = true, calledModules} = {}) {
  const cache = new Map();
  const stats = {numericRemainder: 0, calls: 0, branches: {taken: 0, skipped: 0}, caught: 0, modules: []};

  function requireModule(name, from) {
    const key = name.startsWith('.') ? posix.normalize(posix.join(posix.dirname(from), name)) : name;
    if (Object.hasOwn(imports, key)) return imports[key];
    const id = [key, `${key}.js`, `${key}/index.js`].find(candidate => Object.hasOwn(modules, candidate));
    if (!id) throw new Error(`unknown module ${name}`);
    if (cache.has(id)) return cache.get(id).exports;
    const ir = modules[id];
    if (ir.format !== 'lm.pseudo/1' || !Array.isArray(ir.body)) throw new Error('invalid lm.pseudo module');
    const module = {exports: {}};
    cache.set(id, module);
    stats.modules.push(id);
    const env = new Env();
    for (const [key, value] of Object.entries({
      Math, Number, String, Boolean, isFinite, isNaN, Error, TypeError, Object, Array, JSON, Promise, Buffer,
      parseInt, Date, Set, Symbol,
      undefined, NaN, Infinity, ...globals,
      module, exports: module.exports, require: request => requireModule(request, id), this: module.exports,
    })) env.values.set(key, value);
    try {
      reserveVars({op: 'block', body: ir.body}, env);
      executeBlock(ir.body, env, {specialize, stats, calledModules, moduleId: id});
    } catch (error) {
      cache.delete(id);
      throw error;
    }
    return module.exports;
  }
  return {exports: requireModule(entry, ''), stats};
}
