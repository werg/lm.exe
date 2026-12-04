// Lift only the verified sampled module's three function bindings. The walker
// captures one immutable value and receives that value explicitly after lifting.
const get = name => ({op: 'get', name});
function liftCalls(node) {
  if (node === null || typeof node !== 'object') return node;
  if (Array.isArray(node)) return node.map(liftCalls);
  if (node.op === 'call' && node.callee.op === 'get' && node.callee.name === 'walk') {
    return {...node, args: [get('parts'), ...node.args.map(liftCalls)]};
  }
  return Object.fromEntries(Object.entries(node).map(([key, value]) => [key, liftCalls(value)]));
}
function definition(node, expected) {
  if (node.op !== 'declare' || node.kind !== 'const' || node.bindings.length !== 1 ||
      node.bindings[0].binding.name !== expected || node.bindings[0].value.op !== 'function') {
    throw new Error('unexpected sampled function binder: ' + expected);
  }
  const fn = node.bindings[0].value;
  return {...fn, params: [...fn.params], op: 'define', name: expected};
}
export function closureConvert(original) {
  const [decode, resolve, exported] = original.body;
  const entry = definition(resolve, 'resolve');
  const [parts, walk, finish] = entry.body.body;
  if (parts.bindings[0].binding.name !== 'parts' || finish.op !== 'return' ||
      original.body.length !== 3 || entry.body.body.length !== 3 || exported.value.value.name !== 'resolve') {
    throw new Error('unexpected layout of the frozen interpreter');
  }
  const lifted = definition(walk, 'walk');
  lifted.params.unshift({name: 'parts'});
  lifted.body = liftCalls(lifted.body);
  const immutable = {...parts, bindings: [{...parts.bindings[0], binding: {name: 'parts', immutable: true}}]};
  entry.body = {...entry.body, body: [immutable, liftCalls(finish)]};
  return {...original, entry: 'resolve', body: [definition(decode, 'decode'), lifted, entry, exported]};
}
