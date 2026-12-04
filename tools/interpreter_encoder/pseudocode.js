module.exports = function (source, counts, nplurals) {
  const state = source.split();
  const next = function () {
    const remainder = state[0].trim();
    if (!remainder) return '';
    const match = remainder.match('^(\\d+|n|\\|\\||&&|==|!=|<=|>=|.)');
    return match[0];
  };
  const take = function () {
    const token = next();
    state[0] = state[0].trim().slice(token.length);
    return token;
  };
  const expect = function (token) {
    if (take() !== token) throw new Error('unexpected token');
    return token;
  };
  const levels = '||,&&,== !=,< <= > >=,+ -,* / %'.split(',');
  const operands = function (op, left, right) {
    return function (n) {
      const a = left(n);
      if (op === '||') return +(a ? true : !!right(n));
      if (op === '&&') return +(a ? !!right(n) : false);
      const b = right(n);
      if (op === '==') return +(a === b);
      if (op === '!=') return +(a !== b);
      if (op === '<') return +(a < b);
      if (op === '>') return +(a > b);
      if (op === '<=') return +(a <= b);
      if (op === '>=') return +(a >= b);
      if (op === '+') return a + b;
      if (op === '-') return a - b;
      if (op === '*') return a * b;
      if (op === '/') return Math.trunc(a / b);
      return a % b;
    };
  };
  const atom = function atom() {
    const token = take();
    if (token === '(') {
      const inside = conditional();
      expect(')');
      return inside;
    }
    if (token === '!') {
      const inner = atom();
      return function (n) { return +!inner(n); };
    }
    if (token === 'n') return function (n) { return n; };
    if (!token.match('^\\d+$')) throw new Error('expected operand');
    return function () { return +token; };
  };
  const chain = function chain(level, left) {
    const op = next();
    if (!levels[level].split(' ').includes(op)) return left;
    take();
    return chain(level, operands(op, left, expression(level + 1)));
  };
  const expression = function expression(level) {
    if (level === levels.length) return atom();
    return chain(level, expression(level + 1));
  };
  const conditional = function conditional() {
    const test = expression(0);
    if (next() !== '?') return test;
    take();
    const yes = conditional();
    expect(':');
    const no = conditional();
    return function (n) { return test(n) ? yes(n) : no(n); };
  };
  const evaluate = conditional();
  if (next()) throw new Error('trailing tokens');
  return counts.map(function (n) {
    const index = evaluate(n);
    if (!Number.isInteger(index) || index < 0 || index >= nplurals) throw new Error('plural index');
    return index;
  });
};
