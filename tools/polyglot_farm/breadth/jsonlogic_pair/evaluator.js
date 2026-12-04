module.exports = function (rule, data) {
  const cert = false;
  const truth = function (x) {
    if (Array.isArray(x)) return x.length !== 0;
    if (cert && x !== null && typeof x === 'object') return Object.keys(x).length !== 0;
    return !!x;
  };
  const decimal = function (x) {
    const prefix = String(x).trimStart().match(/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/);
    return prefix === null ? NaN : Number(prefix[0]);
  };
  const lookup = function (context, path, fallback) {
    if (path === '' || path === null || path === undefined) return context;
    let value = context;
    for (const name of String(path).split('.')) {
      if (value === null || value === undefined || !Object.hasOwn(value, name)) return fallback;
      value = value[name];
    }
    return value;
  };
  const equal = function equal(left, right) {
    if (left === right) return true;
    if (Array.isArray(left) !== Array.isArray(right)) return false;
    if (left === null || right === null || typeof left !== 'object' || typeof right !== 'object') return false;
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length && keys.every(function (key) {
      return Object.hasOwn(right, key) && equal(left[key], right[key]);
    });
  };
  const evaluate = function evaluate(node, scope) {
    if (Array.isArray(node)) return node.map(function (item) { return evaluate(item, scope); });
    if (node === null || typeof node !== 'object') return node;
    const keys = Object.keys(node);
    if (keys.length !== 1) return node;
    const op = keys[0];
    const raw = node[op];
    const args = Array.isArray(raw) ? raw : [raw];

    if (op === 'if' || op === '?:') {
      if (cert) {
        if (args.length === 0) return null;
        const chosen = truth(evaluate(args[0], scope)) ? 1 : 2;
        return args.length > chosen ? evaluate(args[chosen], scope) : null;
      }
      let index = 0;
      for (; index + 1 < args.length; index += 2) {
        if (truth(evaluate(args[index], scope))) return evaluate(args[index + 1], scope);
      }
      return index < args.length ? evaluate(args[index], scope) : null;
    }
    if (op === 'and' || op === 'or') {
      let result = null;
      for (const item of args) {
        result = evaluate(item, scope);
        if (truth(result) === (op === 'or')) return result;
      }
      return result;
    }
    if (['all', 'some', 'none', 'map', 'filter', 'reduce'].includes(op)) {
      const value = evaluate(args[0], scope);
      const items = Array.isArray(value) ? value : [];
      const projection = args[1];
      if (op === 'map') return items.map(function (item) { return evaluate(projection, item); });
      if (op === 'filter') return items.filter(function (item) { return truth(evaluate(projection, item)); });
      if (op === 'none') return !items.some(function (item) { return truth(evaluate(projection, item)); });
      if (op === 'some') return items.some(function (item) { return truth(evaluate(projection, item)); });
      if (op === 'all') return items.length > 0 && items.every(function (item) {
        return truth(evaluate(projection, item));
      });
      const initial = args.length > 2 ? (cert ? args[2] : evaluate(args[2], scope)) : null;
      return items.reduce(function (accumulator, item) {
        const child = {current: item, accumulator: accumulator};
        if (cert) child.data = scope;
        return evaluate(projection, child);
      }, initial);
    }
    const values = args.map(function (item) { return evaluate(item, scope); });
    const first = values[0];
    const second = values[1];
    if (op === 'var') return lookup(scope, first, values.length > 1 ? second : null);
    if (op === '!') return !truth(first);
    if (op === '!!') return truth(first);
    if (op === '===') return cert ? equal(first, second) : first === second;
    if (op === '!==') return first !== second;
    if (op === '==') return first == second;
    if (op === '!=') return first != second;
    if (op === '>') return first > second;
    if (op === '>=') return first >= second;
    if (op === '<') return first < second && (values.length < 3 || second < values[2]);
    if (op === '<=') return first <= second && (values.length < 3 || second <= values[2]);
    if (op === '+') {
      if (cert) return Number(first) + Number(second);
      return values.reduce(function (sum, item) { return sum + decimal(item); }, 0);
    }
    if (op === '-') return values.length === 1 ? -first : first - second;
    if (op === '*') return values.reduce(function (product, item) { return product * decimal(item); }, 1);
    if (op === '/') return first / second;
    if (op === '%') return first % second;
    if (op === 'max') return Math.max.apply(null, values);
    if (op === 'min') return Math.min.apply(null, values);
    if (op === 'cat') return values.join('');
    if (op === 'substr') {
      const text = String(first);
      const start = Number(second);
      if (values.length < 3) return text.substr(start);
      const count = values[2];
      if (count < 0) return text.substr(start).slice(0, count);
      return text.substr(start, count);
    }
    if (op === 'in') {
      if (Array.isArray(second)) return second.some(function (item) {
        return cert ? equal(item, first) : item === first;
      });
      return typeof second === 'string' && second.includes(String(first));
    }
    if (op === 'merge') return [].concat.apply([], values);
    if (op === 'missing' || op === 'missing_some') {
      const names = op === 'missing_some' ? second : (Array.isArray(first) ? first : values);
      const absent = names.filter(function (name) {
        const value = lookup(scope, name, null);
        return value === null || value === '';
      });
      if (op === 'missing_some' && names.length - absent.length >= first) return [];
      return absent;
    }
    throw new Error('Unsupported operator');
  };
  return evaluate(rule, data);
};
