module.exports = function apply(expression, counts, nplurals) {
  const tokens = expression.match(/\d+|n|\|\||&&|==|!=|<=|>=|[^\s]/g) || [];
  const order = new Map([
    ['||', 1], ['&&', 2], ['==', 3], ['!=', 3],
    ['<', 4], ['<=', 4], ['>', 4], ['>=', 4],
    ['+', 5], ['-', 5], ['*', 6], ['/', 6], ['%', 6],
  ]);
  let position = 0;
  function expect(token) {
    if (tokens[position++] !== token) throw new SyntaxError('unexpected token');
  }
  function parse(minimum = 0) {
    const token = tokens[position++];
    let left;
    if (token === '(') {
      left = parse();
      expect(')');
    } else if (token === '!') {
      const arg = parse(7);
      left = n => Number(!arg(n));
    } else if (token === 'n') {
      left = n => n;
    } else if (/^\d+$/.test(token ?? '')) {
      left = () => Number(token);
    } else {
      throw new SyntaxError('expected operand');
    }
    while ((order.get(tokens[position]) ?? -1) >= minimum) {
      const op = tokens[position++];
      const right = parse(order.get(op) + 1);
      const previous = left;
      left = n => binary(op, previous, right, n);
    }
    if (!minimum && tokens[position] === '?') {
      position++;
      const yes = parse();
      expect(':');
      const no = parse();
      const test = left;
      left = n => test(n) ? yes(n) : no(n);
    }
    return left;
  }
  function binary(op, left, right, n) {
    const a = left(n);
    if (op === '||') return Number(Boolean(a || right(n)));
    if (op === '&&') return Number(Boolean(a && right(n)));
    const b = right(n);
    switch (op) {
      case '==': return Number(a === b);
      case '!=': return Number(a !== b);
      case '<': return Number(a < b);
      case '<=': return Number(a <= b);
      case '>': return Number(a > b);
      case '>=': return Number(a >= b);
      case '+': return a + b;
      case '-': return a - b;
      case '*': return a * b;
      case '/': return Math.trunc(a / b);
      case '%': return a % b;
    }
  }
  const evaluate = parse();
  if (position !== tokens.length) throw new SyntaxError('trailing tokens');
  return counts.map(n => {
    const index = evaluate(n);
    if (!Number.isInteger(index) || index < 0 || index >= nplurals) throw new RangeError('plural index');
    return index;
  });
};
