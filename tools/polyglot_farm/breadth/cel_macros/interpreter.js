module.exports = function (program, input) {
  const tokens = program.match(/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[0-9]+|[A-Za-z_][A-Za-z_0-9]*|&&|\|\||==|!=|<=|>=|[^\s]/g) || [];
  const levels = {'||':1, '&&':2, '==':3, '!=':3, '<':4, '<=':4, '>':4, '>=':4, 'in':4,
                  '+':5, '-':5, '*':6, '/':6, '%':6};
  let pos = 0;

  function expect(token) {
    if (tokens[pos++] !== token) throw Error('expected ' + token);
  }
  function more(end) {
    if (tokens[pos] === end) return false;
    expect(',');
    return tokens[pos] !== end;
  }
  function args(end) {
    const values = [];
    if (tokens[pos] !== end) {
      do { values.push(parse(0)); } while (more(end));
    }
    expect(end);
    return values;
  }
  function atom() {
    const token = tokens[pos++];
    if (token === '[') return ['list', args(']')];
    if (token === '{') {
      const pairs = [];
      if (tokens[pos] !== '}') {
        do {
          const key = parse(0);
          expect(':');
          pairs.push([key, parse(0)]);
        } while (more('}'));
      }
      expect('}');
      return ['map', pairs];
    }
    if (token === '(') {
      const node = parse(0);
      expect(')');
      return node;
    }
    if (token === 'true' || token === 'false') return ['literal', token === 'true'];
    if (token === 'null') return ['literal', null];
    if (/^[0-9]+$/.test(token)) return ['literal', Number(token)];
    if (token && token[0] === '"') return ['literal', JSON.parse(token)];
    if (token && token[0] === "'") {
      const body = token.slice(1, -1).replace(/\\'|"|\\./g, part => {
        if (part === "\\'") return "'";
        if (part === '"') return '\\"';
        return part;
      });
      return ['literal', JSON.parse('"' + body + '"')];
    }
    if (/^[A-Za-z_][A-Za-z_0-9]*$/.test(token)) return ['variable', token];
    throw Error('unsupported operand');
  }
  function parse(minimum) {
    let left;
    if (tokens[pos] === '!' || tokens[pos] === '-') {
      const operator = tokens[pos++];
      left = ['unary', operator, parse(7)];
    } else {
      left = atom();
    }
    while (true) {
      const token = tokens[pos];
      if (token === '.') {
        pos++;
        const member = tokens[pos++];
        if (tokens[pos] === '(') {
          pos++;
          left = ['method', left, member, args(')')];
        } else {
          left = ['member', left, ['literal', member]];
        }
      } else if (token === '[') {
        pos++;
        left = ['member', left, parse(0)];
        expect(']');
      } else if (token === '(') {
        pos++;
        left = ['call', left, args(')')];
      } else if (levels[token] && levels[token] >= minimum) {
        pos++;
        left = ['binary', token, left, parse(levels[token] + 1)];
      } else if (minimum === 0 && token === '?') {
        pos++;
        const yes = parse(0);
        expect(':');
        left = ['condition', left, yes, parse(0)];
      } else break;
    }
    return left;
  }
  function owns(value, key) {
    return value !== null && value !== undefined && Object.hasOwn(value, key);
  }
  function access(value, key) {
    if (!owns(value, key)) throw Error('missing member');
    return value[key];
  }
  function equal(left, right) {
    if (left === right) return true;
    if (left === null || right === null || typeof left !== 'object' || typeof right !== 'object'
        || Array.isArray(left) !== Array.isArray(right)) return false;
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length && keys.every(key => owns(right, key) && equal(left[key], right[key]));
  }
  function truth(value) {
    if (typeof value !== 'boolean') throw Error('expected boolean');
    return value;
  }
  function size(value) {
    if (typeof value === 'string') return Array.from(value).length;
    if (Array.isArray(value)) return value.length;
    return Object.keys(value).length;
  }
  function logical(op, left, right, vars) {
    const stop = op === '||';
    let a;
    let error = null;
    try { a = truth(evaluate(left, vars)); } catch (issue) { error = issue; }
    if (a === stop) return stop;
    const b = truth(evaluate(right, vars));
    if (b === stop) return stop;
    if (error) throw error;
    return !stop;
  }
  function binary(op, a, b) {
    if (op === '==') return equal(a, b);
    if (op === '!=') return !equal(a, b);
    if (op === 'in') return Array.isArray(b) ? b.some(item => equal(a, item)) : owns(b, a);
    if (typeof a !== typeof b) throw Error('different operand types');
    if (op === '<') return a < b;
    if (op === '<=') return a <= b;
    if (op === '>') return a > b;
    if (op === '>=') return a >= b;
    if (op === '+' && typeof a === 'string') return a + b;
    if (op === '+' && Array.isArray(a) && Array.isArray(b)) return a.concat(b);
    if (typeof a !== 'number') throw Error('expected integer operands');
    if (op === '+') return a + b;
    if (op === '-') return a - b;
    if (op === '*') return a * b;
    if (b === 0) throw Error('divide by zero');
    if (op === '/') return Math.trunc(a / b);
    return a % b;
  }
  function macro(method, receiver, nodes, vars) {
    const binder = nodes[0];
    if (binder[0] !== 'variable') throw Error('expected macro binder');
    const items = Array.isArray(receiver) ? receiver : Object.keys(receiver);
    const output = [];
    const nested = {...vars};
    let count = 0;
    let deferred = null;
    for (const item of items) {
      nested[binder[1]] = item;
      if (method === 'map') {
        if (nodes.length === 2 || truth(evaluate(nodes[1], nested))) {
          output.push(evaluate(nodes[nodes.length - 1], nested));
        }
      } else {
        let matches;
        try { matches = truth(evaluate(nodes[1], nested)); }
        catch (error) {
          if (method !== 'all' && method !== 'exists') throw error;
          deferred = error;
          continue;
        }
        if (method === 'exists' && matches) return true;
        if (method === 'all' && !matches) return false;
        if (matches) {
          count++;
          if (method === 'filter') output.push(item);
        }
      }
    }
    if (deferred) throw deferred;
    if (method === 'exists') return false;
    if (method === 'all') return true;
    if (method === 'exists_one') return count === 1;
    return output;
  }
  function evaluate(node, vars) {
    const type = node[0];
    if (type === 'literal') return node[1];
    if (type === 'variable') return access(vars, node[1]);
    if (type === 'condition') return evaluate(truth(evaluate(node[1], vars)) ? node[2] : node[3], vars);
    if (type === 'unary') {
      const value = evaluate(node[2], vars);
      return node[1] === '!' ? !truth(value) : -value;
    }
    if (type === 'binary') {
      const op = node[1];
      if (op === '&&' || op === '||') return logical(op, node[2], node[3], vars);
      return binary(op, evaluate(node[2], vars), evaluate(node[3], vars));
    }
    if (type === 'list') return node[1].map(item => evaluate(item, vars));
    if (type === 'map') {
      const result = Object.create(null);
      for (const pair of node[1]) {
        const key = evaluate(pair[0], vars);
        if (typeof key !== 'string') throw Error('only string map keys');
        result[key] = evaluate(pair[1], vars);
      }
      return result;
    }
    if (type === 'member') return access(evaluate(node[1], vars), evaluate(node[2], vars));
    if (type === 'call' && node[1][1] === 'size') return size(evaluate(node[2][0], vars));
    if (type === 'method') {
      const receiver = evaluate(node[1], vars);
      const name = node[2];
      if (['all','exists','exists_one','map','filter'].includes(name)) return macro(name, receiver, node[3], vars);
      if (name === 'size') return size(receiver);
      const arg = evaluate(node[3][0], vars);
      if (name === 'startsWith') return receiver.startsWith(arg);
      if (name === 'endsWith') return receiver.endsWith(arg);
      if (name === 'contains') return receiver.includes(arg);
    }
    throw Error('unsupported operation');
  }

  const tree = parse(0);
  if (pos !== tokens.length) throw Error('unconsumed tokens');
  return evaluate(tree, input);
};
