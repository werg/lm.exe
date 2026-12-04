module.exports = function (pattern, paths) {
  const relative = pattern[0] === '/' ? pattern.slice(1) : pattern;
  const tail = function tail(index) {
    if (relative[index] !== '*') return index;
    return tail(index + 1);
  };
  const lower = function lower(index) {
    if (index === relative.length) return '$';
    const character = relative[index];
    const segmentStart = index === 0 || relative[index - 1] === '/';
    if (character === '*') {
      if (segmentStart && relative.slice(index, index + 3) === '**/')
        return '(?:[^/]+/)*' + lower(index + 3);
      if (segmentStart && index > 0 && relative.slice(index) === '**')
        return '.*$';
      return '[^/]*' + lower(tail(index));
    }
    if (character === '?') return '[^/]' + lower(index + 1);
    if (character === '[') {
      const end = relative.indexOf(']', index + 1);
      return '(?!/)[' + relative.slice(index + 1, end) + ']' + lower(end + 1);
    }
    const literal = '.^$+(){}|\\'.includes(character) ? '\\' + character : character;
    return literal + lower(index + 1);
  };
  const expression = (pattern.includes('/') ? '^' : '(?:^|/)') + lower(0);
  return paths.map(function (path) {
    return path.match(expression) !== null;
  });
};
