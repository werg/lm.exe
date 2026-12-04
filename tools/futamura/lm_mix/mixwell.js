// Port of Anders Bondorf's pinned examples/mw-int.sim, for proper-list inputs.
// See the upstream Similix copyright and GPL notice archived with the replay.

function symbol(item) {
  return item !== null && typeof item === 'object' && !Array.isArray(item) && Object.hasOwn(item, 'symbol');
}
function atom(a, b) { return symbol(a) && symbol(b) ? a.symbol === b.symbol : a === b; }
function equal(a, b) {
  return Array.isArray(a) && Array.isArray(b)
    ? a.length === b.length && (a.length === 0 || equal(a[0], b[0]) && equal(a.slice(1), b.slice(1)))
    : atom(a, b);
}
function reject(message) { throw message; }
function lookupEnv(name, bindings) {
  return bindings.length === 0 ? reject('Mixwell variable is unbound') :
    atom(bindings[0][0], name) ? bindings[0][1] : lookupEnv(name, bindings.slice(1));
}
function lookupFunction(name, program) {
  return program.length === 0 ? reject('Mixwell function is undefined') :
    atom(program[0][0], name) ? program[0] : lookupFunction(name, program.slice(1));
}
function bindValues(vars, vals, i) {
  return i === vars.length ? [] : [[vars[i], vals[i]], ...bindValues(vars, vals, i + 1)];
}
function bindExpressions(vars, exprs, env, program) {
  return vars.length === 0 ? [] :
    [[vars[0], evaluate(exprs[0], env, program)], ...bindExpressions(vars.slice(1), exprs.slice(1), env, program)];
}
function callDefinition(def, exprs, env, program) {
  return evaluate(def[3], bindExpressions(def[1], exprs, env, program), program);
}
function evaluate(expr, env, program) {
  return symbol(expr) ? lookupEnv(expr, env) :
    expr[0].symbol === 'quote' ? expr[1] :
    expr[0].symbol === 'car' ? evaluate(expr[1], env, program)[0] :
    expr[0].symbol === 'cdr' ? evaluate(expr[1], env, program).slice(1) :
    expr[0].symbol === 'atom' ? !Array.isArray(evaluate(expr[1], env, program)) ||
      evaluate(expr[1], env, program).length === 0 :
    expr[0].symbol === 'cons' ? [evaluate(expr[1], env, program), ...evaluate(expr[2], env, program)] :
    expr[0].symbol === 'equal' ? equal(evaluate(expr[1], env, program), evaluate(expr[2], env, program)) :
    expr[0].symbol === 'if' ? (evaluate(expr[1], env, program) !== false
      ? evaluate(expr[2], env, program) : evaluate(expr[3], env, program)) :
    expr[0].symbol === 'call' ? callDefinition(lookupFunction(expr[1], program), expr.slice(2), env, program) :
    reject('illegal Mixwell expression');
}
function runMixwell(program, vals) {
  return evaluate(program[0][3], bindValues(program[0][1], vals, 0), program);
}

module.exports = runMixwell;
