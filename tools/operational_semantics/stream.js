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
    if (Array.isArray(object) && Array.isArray(index)) {
      const starts = [];
      let i = 0;
      while (index.length && i + index.length <= object.length) {
        if (index.every((v, j) => equal(v, object[i + j]))) starts.push(i);
        i++;
      }
      return starts;
    }
    if (Array.isArray(object) && typeof index === 'number') {
      const i = index < 0 ? object.length + index : index;
      return i >= 0 && i < object.length ? object[i] : null;
    }
    if (!Array.isArray(object) && typeof object === 'object' && typeof index === 'string') {
      return Object.prototype.hasOwnProperty.call(object, index) ? object[index] : null;
    }
    throw new Error('index type mismatch');
  }
  function equal(left, right) {
    if (left === right) return true;
    if (left === null || right === null || typeof left !== 'object' || typeof right !== 'object') return false;
    if (Array.isArray(left) !== Array.isArray(right)) return false;
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length && keys.every(k => Object.prototype.hasOwnProperty.call(right, k) && equal(left[k], right[k]));
  }
  const id = x => [x];
  function field(prev, index) {
    const optional = take('?');
    return x => prev(x).flatMap(value => {
      try { return [read(value, index)]; } catch (error) { if (optional) return []; throw error; }
    });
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
  // The parser calls this operation for each input with two executable child filters.
  const combine = /*SEMANTICS*/ function(op, left, right, input) {
    if (op === '|') return left(input).flatMap(right);
    if (op === ',') return left(input).concat(right(input));
    if (op === '//') {
      const kept = left(input).filter(value => value !== null && value !== false);
      return kept.length ? kept : right(input);
    }
    throw new Error('unknown stream operator');
  } /*END_SEMANTICS*/;
  function alternative() {
    const lhs = term();
    if (!take('//')) return lhs;
    const rhs = alternative();
    return x => combine('//', lhs, rhs, x);
  }
  function comma() {
    const lhs = alternative();
    if (!take(',')) return lhs;
    const rhs = comma();
    return x => combine(',', lhs, rhs, x);
  }
  function pipe() {
    const lhs = comma();
    if (!take('|')) return lhs;
    const rhs = pipe();
    return x => combine('|', lhs, rhs, x);
  }
  const run = pipe();
  if (pos !== tokens.length) throw new Error('unsupported filter');
  return inputs.flatMap(run);
};
