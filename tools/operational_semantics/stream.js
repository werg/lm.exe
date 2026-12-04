// Reference interpreter for the declared jq stream fragment. Program and inputs are dynamic.
module.exports = function apply(program, inputs) {
  const tokens = program.match(/"(?:\\.|[^"\\])*"|\/\/|[.\[\](),|?]|-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z_0-9]*/g) || [];
  let pos = 0;
  function take(symbol) {
    if (tokens[pos] !== symbol) return false;
    pos++;
    return true;
  }
  function expect(symbol) {
    if (!take(symbol)) throw new Error('expected ' + symbol);
  }
  function read(object, index) {
    if (object === null) return null;
    if (Array.isArray(object) && typeof index === 'number') {
      const i = index < 0 ? object.length + index : index;
      return i >= 0 && i < object.length ? object[i] : null;
    }
    if (!Array.isArray(object) && typeof object === 'object' && typeof index === 'string') {
      return Object.prototype.hasOwnProperty.call(object, index) ? object[index] : null;
    }
    throw new Error('index type mismatch');
  }
  const id = x => [x];
  function field(prev, index) {
    return x => prev(x).map(value => read(value, index));
  }
  function suffix(prev) {
    if (take('[')) {
      if (take(']')) return suffix(x => prev(x).flatMap(value => {
        if (value === null || typeof value !== 'object') throw new Error('iterator type mismatch');
        return Object.values(value);
      }));
      const indices = pipe();
      expect(']');
      return suffix(x => prev(x).flatMap(value => indices(x).map(index => read(value, index))));
    }
    if (take('.')) return suffix(field(prev,tokens[pos++]));
    if (take('?')) return suffix(x => {
      try { return prev(x); } catch (error) { return []; }
    });
    return prev;
  }
  function term() {
    if (take('.')) {
      const next = tokens[pos] || '';
      if (/^[A-Za-z_]/.test(next)) return suffix(field(id,tokens[pos++]));
      return suffix(id);
    }
    if (take('[')) {
      if (take(']')) return suffix(x => [[]]);
      const value = pipe();
      expect(']');
      return suffix(x => [value(x)]);
    }
    if (take('(')) {
      const child = pipe();
      expect(')');
      return suffix(child);
    }
    if (take('empty')) return x => [];
    const literal = JSON.parse(tokens[pos++]);
    return x => [literal];
  }
  function alternative() {
    const lhs = term();
    if (!take('//')) return lhs;
    const rhs = alternative();
    return x => {
      const values = lhs(x).filter(v => v !== null && v !== false);
      return values.length ? values : rhs(x);
    };
  }
  function comma() {
    const lhs = alternative();
    if (!take(',')) return lhs;
    const rhs = comma();
    return x => lhs(x).concat(rhs(x));
  }
  function pipe() {
    const lhs = comma();
    if (!take('|')) return lhs;
    const rhs = pipe();
    return x => lhs(x).flatMap(rhs);
  }
  const run = pipe();
  if (pos !== tokens.length) throw new Error('unsupported filter');
  return inputs.flatMap(run);
};
