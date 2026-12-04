module.exports = function (source, input) {
  const tokens = (source.match(/\/\/[^\n]*|"[^"]*"|[0-9]+(?:\.[0-9]+)?|[A-Za-z_][A-Za-z0-9_]*|==|!=|<=|>=|[^\s]/g) || [])
    .filter(function (token) { return !token.startsWith('//'); });
  const precedence = ['or', 'and', '== !=', '< <= > >=', '+ -', '* /'];
  let position = 0;
  let stdout = '';
  const bindings = Object.create(null);

  const take = function () { return tokens[position++]; };
  const requireToken = function (token) {
    if (take() !== token) throw new Error('syntax');
  };

  const atom = function atom() {
    const token = take();
    if (token === '(') {
      const expression = parse(0);
      requireToken(')');
      return expression;
    }
    if (token === '-' || token === '!') return ['unary', token, atom()];
    if (token === 'nil') return ['literal', null];
    if (token === 'true' || token === 'false') return ['literal', token === 'true'];
    if (token && token.startsWith('"') && token.length > 1) return ['literal', token.slice(1, -1)];
    if (token && token.match('^[0-9]')) return ['literal', Number(token)];
    if (token && token.match('^[A-Za-z_]')) return ['variable', token];
    throw new Error('syntax');
  };

  const parse = function parse(level) {
    if (level === precedence.length) return atom();
    let left = parse(level + 1);
    const operators = precedence[level].split(' ');
    while (operators.includes(tokens[position])) {
      const operator = take();
      left = ['binary', operator, left, parse(level + 1)];
    }
    return left;
  };

  const truth = function (value) { return value !== false && value !== null; };
  const equal = function (left, right) { return left === right; };
  const numeric = function (value) {
    if (typeof value !== 'number') throw new Error('runtime');
    return value;
  };

  const evaluate = function evaluate(expression) {
    if (expression[0] === 'literal') return expression[1];
    if (expression[0] === 'variable') {
      if (!Object.hasOwn(bindings, expression[1])) throw new Error('runtime');
      return bindings[expression[1]];
    }
    const operator = expression[1];
    const left = evaluate(expression[2]);
    if (expression[0] === 'unary') {
      if (operator === '!') return !truth(left);
      return -numeric(left);
    }
    if (operator === 'or') return truth(left) ? left : evaluate(expression[3]);
    if (operator === 'and') return truth(left) ? evaluate(expression[3]) : left;
    const right = evaluate(expression[3]);
    if (operator === '==') return equal(left, right);
    if (operator === '!=') return !equal(left, right);
    if (operator === '+') {
      if (typeof left === 'string' && typeof right === 'string') return left + right;
      return numeric(left) + numeric(right);
    }
    const a = numeric(left);
    const b = numeric(right);
    if (operator === '-') return a - b;
    if (operator === '*') return a * b;
    if (operator === '/') return a / b;
    if (operator === '<') return a < b;
    if (operator === '<=') return a <= b;
    if (operator === '>') return a > b;
    return a >= b;
  };

  const statements = [];
  try {
    while (position < tokens.length) {
      const statement = tokens[position];
      if (statement === 'print') {
        take();
        statements.push(['print', parse(0)]);
      } else if (statement === 'var') {
        take();
        const name = take();
        if (!name || !name.match('^[A-Za-z_]')) throw new Error('syntax');
        requireToken('=');
        statements.push(['var', name, parse(0)]);
      } else {
        statements.push(['expression', parse(0)]);
      }
      requireToken(';');
    }
  } catch (error) {
    return {status: 65, stdout: '', world_delta: {}};
  }
  try {
    for (const statement of statements) {
      if (statement[0] === 'var') {
        bindings[statement[1]] = evaluate(statement[2]);
      } else {
        const value = evaluate(statement[1]);
        if (statement[0] === 'print') stdout += (value === null ? 'nil' : String(value)) + '\n';
      }
    }
    return {status: 0, stdout: stdout, world_delta: {}};
  } catch (error) {
    return {status: 70, stdout: stdout, world_delta: {}};
  }
};
