module.exports = function (program, input) {
  const language = 'CEL';
  const tokens = program.match(/\d+(?:\.\d+)?|[A-Za-z]+|&&|\|\||\/\/|==|!=|<=|>=|[^\s]/g) || [];
  const levels = {'or': 1, '||': 1, 'and': 2, '&&': 2, '==': 3, '!=': 3,
                  '<': 3, '>': 3, '<=': 3, '>=': 3, '+': 4, '-': 4,
                  '*': 5, '/': 5, '//': 5, '%': 5};
  let pos = 0;
  function parse(minimum) {
    const t = tokens[pos++];
    let left;
    if (t === '(') {
      left = parse(1);
      if (tokens[pos++] !== ')') throw Error('parenthesis');
    } else if (t === '-' || t === '+' || t === '!' || t === 'not') {
      left = [t, parse(t === 'not' ? 3 : 6)];
    } else if (t === 'true' || t === 'True') left = true;
    else if (t === 'false' || t === 'False') left = false;
    else if (typeof t === 'string' && /^\d+(\.\d+)?$/.test(t)) left = Number(t);
    else throw Error('operand');
    while ((levels[tokens[pos]] || 0) >= minimum) {
      const op = tokens[pos++];
      left = [op, left, parse(levels[op] + 1)];
    }
    return left;
  }
  function evaluate(node) {
    if (!Array.isArray(node)) return node;
    const op = node[0];
    const a = evaluate(node[1]);
    if (node.length === 2) {
      if (op === '-') return -a;
      if (op === '+') return +a;
      return !a;
    }
    if (op === 'and' || op === '&&') return a && evaluate(node[2]);
    if (op === 'or' || op === '||') return a || evaluate(node[2]);
    const b = evaluate(node[2]);
    if (op === '+') return a + b;
    if (op === '-') return a - b;
    if (op === '*') return a * b;
    if (op === '/') return language === 'CEL' ? Math.trunc(a / b) : a / b;
    if (op === '//') return Math.floor(a / b);
    if (op === '%') return language === 'CEL' ? a % b : a - b * Math.floor(a / b);
    if (op === '==') return a === b;
    if (op === '!=') return a !== b;
    if (op === '<') return a < b;
    if (op === '>') return a > b;
    if (op === '<=') return a <= b;
    return a >= b;
  }
  const tree = parse(1);
  if (pos !== tokens.length) throw Error('unsupported');
  return evaluate(tree);
};
