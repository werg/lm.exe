module.exports = function resolveReference(reference, document) {
  if (!reference.startsWith('#/')) throw new Error('Expected a local pointer');
  const tokens = reference.slice(2).split('/');
  let node = document;
  for (const token of tokens) {
    if (/~(?:[^01]|$)/.test(token)) throw new Error('Invalid escape');
    const key = token.replace(/~1/g, '/').replace(/~0/g, '~');
    if (node === null || typeof node !== 'object' || !Object.hasOwn(node, key) ||
        (Array.isArray(node) && !/^(?:0|[1-9][0-9]*)$/.test(key))) {
      throw new Error('Unresolved pointer');
    }
    node = node[key];
  }
  return node;
};
