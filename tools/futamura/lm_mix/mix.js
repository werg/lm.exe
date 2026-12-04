// Source notation for the lm.pseudo mixer. Replay compiles this file to IR
// and only invokes the resulting module using the shared IR evaluator.

function own(object, key) { return Object.hasOwn(object, key); }
function get(name) { return {op: 'get', name}; }
function constant(value) {
  return typeof value === 'object' && value !== null
    ? {op: 'jsonData', json: JSON.stringify(value)}
    : {op: 'literal', value};
}
function known(expr) { return expr.op === 'literal' || expr.op === 'jsonData'; }
function value(expr) { return expr.op === 'jsonData' ? JSON.parse(expr.json) : expr.value; }
function makeCall(callee, args) { return {op: 'call', callee, args}; }
function block(body) { return {op: 'block', body}; }
function budget(ctx) {
  ctx.fuel--;
  if (ctx.fuel < 0) throw 'lm.mix specialization budget exhausted';
}

function nameTable(body, index) {
  return index === body.length ? {} :
    body[index].op === 'define'
      ? {[body[index].name]: body[index], ...nameTable(body, index + 1)}
      : nameTable(body, index + 1);
}

function closedArguments(args, params) {
  for (let i = 0; i < args.length; i++) {
    if (!known(args[i]) || (i < params.length && params[i].dynamic === true)) return false;
  }
  return true;
}

function argumentEnvironment(params, given) {
  const env = {};
  for (let i = 0; i < params.length; i++) {
    env[params[i].name] = given[i];
  }
  return env;
}

function binaryValue(operator, left, right) {
  const identity = typeof left === 'object' && left !== null && typeof right === 'object' && right !== null;
  if (operator === '===') return identity ? undefined : left === right;
  if (operator === '!==') return identity ? undefined : left !== right;
  if (operator === '+') return left + right;
  if (operator === '-') return left - right;
  if (operator === '*') return left * right;
  if (operator === '/') return left / right;
  if (operator === '%') return left % right;
  if (operator === '**') return left ** right;
  if (operator === '<') return left < right;
  if (operator === '<=') return left <= right;
  if (operator === '>') return left > right;
  if (operator === '>=') return left >= right;
  return undefined;
}

function unaryValue(operator, arg) {
  if (operator === '!') return !arg;
  if (operator === '-') return -arg;
  if (operator === '+') return +arg;
  if (operator === 'typeof') return typeof arg;
  return undefined;
}

function admissible(value) {
  return value !== undefined && (typeof value !== 'number' || (Number.isFinite(value) && !Object.is(value, -0)));
}

function project(ctx, expr, env, unfold) {
  budget(ctx);
  if (expr === null) return null;
  if (known(expr) || expr.op === 'regex') return expr;
  if (expr.op === 'get') return own(env, expr.name) ? env[expr.name] : expr;
  if (expr.op === 'member') {
    const object = project(ctx, expr.object, env, unfold);
    const property = project(ctx, expr.property, env, unfold);
    if (known(object) && known(property)) {
      const data = value(object);
      const key = value(property);
      if (data !== null && own(data, key)) return constant(data[key]);
    }
    return {op: 'member', object, property};
  }
  if (expr.op === 'conditional') {
    const test = project(ctx, expr.test, env, unfold);
    if (known(test)) return project(ctx, value(test) ? expr.yes : expr.no, env, unfold);
    return {op: 'conditional', test, yes: project(ctx, expr.yes, env, unfold),
            no: project(ctx, expr.no, env, unfold)};
  }
  if (expr.op === 'logical') {
    const left = project(ctx, expr.left, env, unfold);
    if (known(left)) {
      const lhs = value(left);
      const keep = expr.operator === '&&' ? !lhs : expr.operator === '||' ? lhs : lhs !== null;
      return keep ? left : project(ctx, expr.right, env, unfold);
    }
    return {op: 'logical', operator: expr.operator, left, right: project(ctx, expr.right, env, unfold)};
  }
  if (expr.op === 'unary') {
    const arg = project(ctx, expr.arg, env, unfold);
    const answer = known(arg) ? unaryValue(expr.operator, value(arg)) : undefined;
    return admissible(answer) ? constant(answer) : {op: 'unary', operator: expr.operator, arg};
  }
  if (expr.op === 'binary') {
    const left = project(ctx, expr.left, env, unfold);
    const right = project(ctx, expr.right, env, unfold);
    const answer = known(left) && known(right) ? binaryValue(expr.operator, value(left), value(right)) : undefined;
    return admissible(answer) ? constant(answer) : {op: 'binary', operator: expr.operator, left, right};
  }
  if (expr.op === 'call') {
    const args = [];
    for (const arg of expr.args) args.push(project(ctx, arg, env, unfold));
    const callee = project(ctx, expr.callee, env, unfold);
    if (callee.op === 'get' && own(ctx.functions, callee.name)) {
      const fn = ctx.functions[callee.name];
      if (args.length !== fn.params.length) throw 'unsupported procedure arity: ' + callee.name;
      if (unfold > 0 && closedArguments(args, fn.params) && fn.body.body.length === 1 && fn.body.body[0].op === 'return') {
        const folded = project(ctx, fn.body.body[0].value, argumentEnvironment(fn.params, args), unfold - 1);
        if (known(folded)) return folded;
      }
      const variant = build(ctx, fn, args);
      return makeCall(get(variant.name), variant.args);
    }
    if (callee.op === 'member' && known(callee.object) && known(callee.property)) {
      const receiver = value(callee.object);
      const method = value(callee.property);
      if (typeof receiver === 'string') {
        if (method === 'slice' && args.length === 1 && known(args[0])) {
          return constant(receiver.slice(value(args[0])));
        }
        if (method === 'split' && args.length === 1 && known(args[0]) && typeof value(args[0]) === 'string') {
          return constant(receiver.split(value(args[0])));
        }
        if (method === 'replace' && args.length === 2 && args[0].op === 'regex' &&
            args[0].flags === 'g' && (args[0].pattern === '~0' || args[0].pattern === '~1') &&
            known(args[1]) && (value(args[1]) === '~' || value(args[1]) === '/')) {
          return constant(receiver.split(args[0].pattern).join(value(args[1])));
        }
      }
      if (Array.isArray(receiver) && method === 'map' && args.length === 1 &&
          args[0].op === 'get' && own(ctx.functions, args[0].name) &&
          ctx.functions[args[0].name].params.length === 1) {
        const values = [];
        for (const element of receiver) {
          const item = project(ctx, makeCall(args[0], [constant(element)]), env, unfold);
          if (!known(item)) return makeCall(callee, args);
          values.push(value(item));
        }
        return constant(values);
      }
    }
    if (closedArguments(args, []) && callee.op === 'member' && known(callee.property)) {
      const name = value(callee.property);
      const receiver = callee.object;
      if (receiver.op === 'get' && receiver.name === 'Array' && name === 'isArray') {
        return constant(Array.isArray(value(args[0])));
      }
      if (receiver.op === 'get' && receiver.name === 'Number' && name === 'isInteger') {
        return constant(Number.isInteger(value(args[0])));
      }
      if (receiver.op === 'get' && receiver.name === 'Object' && name === 'hasOwn') {
        return constant(own(value(args[0]), value(args[1])));
      }
      if (known(receiver) && Array.isArray(value(receiver))) {
        const array = value(receiver);
        if (name === 'slice') return constant(array.slice(value(args[0])));
        if (name === 'concat' && args.length === 1) return constant(array.concat(value(args[0])));
      }
      if (receiver.op === 'regex' && receiver.pattern === '^(0|[1-9][0-9]*)$' &&
          receiver.flags === '' && name === 'test' && args.length === 1 && typeof value(args[0]) === 'string') {
        return constant(/^(0|[1-9][0-9]*)$/.test(value(args[0])));
      }
    }
    return makeCall(callee, args);
  }
  if (expr.op === 'array') {
    const elements = [];
    const items = [];
    let complete = true;
    for (const element of expr.elements) {
      const item = project(ctx, element.spread ?? element, env, unfold);
      const isSpread = own(element, 'spread');
      elements.push(isSpread ? {spread: item} : item);
      if (known(item)) {
        if (isSpread) {
          for (const entry of value(item)) items.push(entry);
        } else items.push(value(item));
      } else complete = false;
    }
    return complete ? constant(items) : {op: 'array', elements};
  }
  if (expr.op === 'object') {
    const properties = [];
    const data = {};
    let complete = true;
    for (const p of expr.properties) {
      if (own(p, 'spread')) {
        const spread = project(ctx, p.spread, env, unfold);
        properties.push({spread});
        if (known(spread)) {
          for (const key of Object.keys(value(spread))) data[key] = value(spread)[key];
        } else complete = false;
      } else {
        const key = project(ctx, p.key, env, unfold);
        const item = project(ctx, p.value, env, unfold);
        properties.push({key, value: item});
        if (known(key) && known(item) && value(key) !== '__proto__') data[value(key)] = value(item);
        else complete = false;
      }
    }
    return complete ? constant(data) : {op: 'object', properties};
  }
  if (expr.op === 'assign') {
    // Assignment left references remain l-values. Locals named here are mutable.
    const target = expr.target.op === 'member' ? {
      op: 'member', object: project(ctx, expr.target.object, env, unfold),
      property: project(ctx, expr.target.property, env, unfold),
    } : expr.target;
    return {...expr, target, value: project(ctx, expr.value, env, unfold)};
  }
  throw 'unsupported lm.mix expression: ' + expr.op;
}

function alwaysStops(node) {
  if (node === null) return false;
  if (node.op === 'return' || node.op === 'throw') return true;
  if (node.op === 'block' && node.body.length > 0) return alwaysStops(node.body[node.body.length - 1]);
  return node.op === 'if' && alwaysStops(node.yes) && alwaysStops(node.no);
}

function statement(ctx, node, env) {
  budget(ctx);
  if (node === null) return null;
  if (node.op === 'return' || node.op === 'expression' || node.op === 'throw') {
    return {...node, value: project(ctx, node.value, env, 200)};
  }
  if (node.op === 'block') {
    const scope = {...env};
    const body = [];
    for (const child of node.body) {
      const next = statement(ctx, child, scope);
      if (next !== null) body.push(next);
      if (alwaysStops(next)) break;
    }
    return block(body);
  }
  if (node.op === 'if') {
    const test = project(ctx, node.test, env, 200);
    if (known(test)) return statement(ctx, value(test) ? node.yes : node.no, {...env});
    return {...node, test, yes: statement(ctx, node.yes, {...env}), no: statement(ctx, node.no, {...env})};
  }
  if (node.op === 'declare') {
    const bindings = [];
    for (const decl of node.bindings) {
      const next = project(ctx, decl.value, env, 200);
      const symbol = decl.binding.name;
      if (node.kind === 'const' && next !== null && known(next) &&
          // Keep mutable objects/arrays and their allocation identity.
          (next.op === 'literal' || decl.binding.immutable === true)) {
        env[symbol] = next;
      } else {
        env[symbol] = get(symbol);
        bindings.push({...decl, value: next});
      }
    }
    return bindings.length ? {...node, bindings} : null;
  }
  if (node.op === 'switch') {
    const next = {...env};
    const discriminant = project(ctx, node.discriminant, env, 200);
    const cases = [];
    for (const clause of node.cases) {
      const test = project(ctx, clause.test, next, 200);
      const body = [];
      for (const child of clause.body) {
        if (child.op === 'declare') throw 'unsupported declaration directly inside switch clause';
        const residual = statement(ctx, child, next);
        if (residual !== null) body.push(residual);
      }
      cases.push({test, body});
    }
    return {...node, discriminant, cases};
  }
  if (node.op === 'for') {
    const next = {...env};
    const init = statement(ctx, node.init, next);
    return {...node, init, test: project(ctx, node.test, next, 200),
            update: project(ctx, node.update, next, 200), body: statement(ctx, node.body, next)};
  }
  if (node.op === 'forOf') {
    const next = {...env, [node.binding.name]: get(node.binding.name)};
    return {...node, iterable: project(ctx, node.iterable, next, 200), body: statement(ctx, node.body, next)};
  }
  if (node.op === 'continue' || node.op === 'break') return node;
  throw 'unsupported lm.mix statement: ' + node.op;
}

function build(ctx, fn, values) {
  // Dynamic expressions are evaluated by the caller in their original order.
  const keyParts = [];
  const params = [];
  const passed = [];
  const env = {};
  for (let i = 0; i < fn.params.length; i++) {
    const p = fn.params[i];
    const actual = values[i];
    if (known(actual) && p.dynamic !== true) {
      keyParts.push(actual);
      env[p.name] = actual;
    } else {
      keyParts.push(null);
      params.push(p);
      passed.push(actual);
      env[p.name] = get(p.name);
    }
  }
  const key = JSON.stringify([fn.name, keyParts]);
  if (own(ctx.variants, key)) return {name: ctx.variants[key], args: passed};
  const name = 'mix_' + ctx.definitions.length;
  ctx.variants[key] = name;
  const slot = ctx.definitions.length;
  ctx.definitions.push(null);
  ctx.definitions[slot] = {
    ...fn, name, params, body: statement(ctx, fn.body, env),
  };
  return {name, args: passed};
}

function fromBindings(params, bindings) {
  const args = [];
  let bound = 0;
  for (const param of params) {
    if (own(bindings, param.name)) {
      if (param.dynamic === true) throw 'cannot statically bind runtime parameter: ' + param.name;
      args.push(constant(bindings[param.name]));
      bound++;
    } else args.push(get(param.name));
  }
  if (bound !== Object.keys(bindings).length) throw 'unexpected static binding';
  return args;
}

function mix(program, bindings) {
  const functions = nameTable(program.body, 0);
  const entry = functions[program.entry];
  const ctx = {functions, definitions: [], variants: {}, fuel: 2000000};
  const result = build(ctx, entry, fromBindings(entry.params, bindings));
  const closure = {
    op: 'expression', value: {
      op: 'assign', operator: '=', target: {op: 'member', object: get('module'), property: constant('exports')},
      value: get(result.name), prefix: false,
    },
  };
  return {format: 'lm.pseudo/1', entry: result.name, body: ctx.definitions.concat([closure])};
}

module.exports = mix;
