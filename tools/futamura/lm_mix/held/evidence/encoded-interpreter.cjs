const decode = function(s) {
  return s.replace(/~1/g, '/').replace(/~0/g, '~');
};

const resolve = function(reference, document) {
  const parts = reference.slice(2).split('/').map(decode);
  const walk = function(node, index) {
    if (index >= parts.length) {
      return node;
    }
    const part = parts[index];
    if (Array.isArray(node)) {
      if (/^(0|[1-9][0-9]*)$/.test(part)) {
        const i = Number(part);
        if (i < node.length) {
          return walk(node[i], index + 1);
        }
      }
      return undefined;
    }
    if (node !== null && typeof node === 'object') {
      if (Object.prototype.hasOwnProperty.call(node, part)) {
        return walk(node[part], index + 1);
      }
    }
    return undefined;
  };
  return walk(document, 0);
};

module.exports = resolve;