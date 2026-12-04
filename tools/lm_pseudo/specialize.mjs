// Specialize an immutable module initializer under explicit static bindings.
// The pass visits IR only and never instantiates the module or its imports.
const unknown = Symbol('dynamic');
const literal = value => ({op: 'literal', value});

function known(node, bindings) {
  switch (node.op) {
    case 'literal': return node.value;
    case 'get': return bindings.has(node.name) ? bindings.get(node.name) : unknown;
    case 'unary': {
      const arg = known(node.arg, bindings);
      if (arg === unknown) return unknown;
      if (node.operator === '!') return !arg;
      if (node.operator === '+' && ['number', 'string'].includes(typeof arg)) return +arg;
      return unknown;
    }
    case 'member': {
      const object = known(node.object, bindings), property = known(node.property, bindings);
      return Array.isArray(object) && Number.isInteger(property) ? object[property] : unknown;
    }
    case 'binary': {
      const left = known(node.left, bindings), right = known(node.right, bindings);
      if (left === unknown || right === unknown) return unknown;
      switch (node.operator) {
        case '===': return left === right;
        case '>': return left > right;
        case '>=': return left >= right;
        default: return unknown;
      }
    }
    case 'call': {
      if (node.callee.op !== 'member') return unknown;
      const receiver = known(node.callee.object, bindings);
      const method = known(node.callee.property, bindings);
      if (typeof receiver !== 'string') return unknown;
      if (method === 'split' && node.args.length === 1 && typeof known(node.args[0], bindings) === 'string') {
        return receiver.split(known(node.args[0], bindings));
      }
      // Only the exact literal anchored prefix used in a Node version is folded.
      if (method === 'replace' && node.args.length === 2 &&
          node.args[0].op === 'regex' && node.args[0].pattern === '^v' && !node.args[0].flags &&
          known(node.args[1], bindings) === '') return receiver.startsWith('v') ? receiver.slice(1) : receiver;
      return unknown;
    }
    case 'logical': {
      const left = known(node.left, bindings);
      if (left === unknown) return unknown;
      if (node.operator === '&&') return left ? known(node.right, bindings) : left;
      if (node.operator === '||') return left ? left : known(node.right, bindings);
      return unknown;
    }
    default: return unknown;
  }
}

function fold(node, bindings) {
  if (!node) return node;
  if (node.op === 'conditional') {
    const test = known(node.test, bindings);
    return test === unknown ? node : fold(test ? node.yes : node.no, bindings);
  }
  const value = known(node, bindings);
  return value !== unknown && (value === null || typeof value === 'string' ||
    typeof value === 'boolean' || (Number.isFinite(value) && !Object.is(value, -0))) ? literal(value) : node;
}

export function specializeModule(module, facts) {
  const bindings = new Map();
  const remaining = new Set(Object.keys(facts));
  const body = module.body.map(statement => {
    if (statement.op !== 'declare' || statement.kind !== 'const') return statement;
    const entries = statement.bindings.map(entry => {
      const name = entry.binding.name;
      if (!name || !entry.value) return entry;
      const provided = remaining.delete(name);
      const value = provided ? literal(facts[name]) : fold(entry.value, bindings);
      if (provided && !['string', 'boolean'].includes(typeof facts[name]) && !Number.isFinite(facts[name])) {
        throw new TypeError(`Static binding ${name} must be a scalar literal`);
      }
      const result = known(value, bindings);
      if (result !== unknown) bindings.set(name, result);
      return {...entry, value};
    });
    return {...statement, bindings: entries};
  });
  if (remaining.size) throw new Error(`Static bindings must be immutable module declarations: ${[...remaining].join(', ')}`);
  return {...module, body};
}
