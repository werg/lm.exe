// First-order evaluator for the selected JSON Logic forms. The host normalizes
// the authored objects to opcode arrays before calling this entry point.
function lookup(scope, keys, index, fallback) {
  if (index === keys.length) return scope;
  if (scope === null || scope === undefined || !Object.hasOwn(scope, keys[index])) return fallback;
  return lookup(scope[keys[index]], keys, index + 1, fallback);
}

function truth(value) {
  return Array.isArray(value) ? value.length !== 0 : !!value;
}

function apply(tree, scope) {
  if (tree[0] === 'literal') return tree[1];
  if (tree[0] === 'var') return lookup(scope, tree[1], 0, tree[2]);
  if (tree[0] === 'array') return [apply(tree[1], scope)];
  if (tree[0] === 'if') return truth(apply(tree[1], scope)) ? apply(tree[2], scope) : apply(tree[3], scope);
  if (tree[0] === 'and') {
    const first = apply(tree[1], scope);
    return truth(first) ? apply(tree[2], scope) : first;
  }
  if (tree[0] === '<') return apply(tree[1], scope) < apply(tree[2], scope);
  if (tree[0] === '==') return apply(tree[1], scope) == apply(tree[2], scope);
  throw 'unsupported selected JSON Logic form';
}

module.exports = apply;
