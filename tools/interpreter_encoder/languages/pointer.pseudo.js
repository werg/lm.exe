module.exports = function (reference, document) {
  if (reference.slice(0, 2) !== '#/') throw new Error('Expected a local pointer');
  const tokens = reference.slice(2).split('/');
  const visit = function visit(node, position) {
    if (position === tokens.length) return node;
    const token = tokens[position];
    if (token.match('~(?:[^01]|$)')) throw new Error('Invalid escape');
    const key = token.split('~1').join('/').split('~0').join('~');
    if (node === null || typeof node !== 'object' || !Object.hasOwn(node, key))
      throw new Error('Unresolved pointer');
    if (Array.isArray(node) && !key.match('^(?:0|[1-9][0-9]*)$'))
      throw new Error('Invalid array index');
    return visit(node[key], position + 1);
  };
  return visit(document, 0);
};
