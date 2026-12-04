module.exports = function matchTrackedPaths(pattern, paths) {
  const relative = pattern[0] === '/' ? pattern.slice(1) : pattern;
  const start = pattern.includes('/') ? '^' : '(?:^|/)';
  let expression = start;
  for (let i = 0; i < relative.length; i++) {
    const character = relative[i];
    if (character === '*') {
      if ((i === 0 || relative[i - 1] === '/') && relative.slice(i, i + 3) === '**/') {
        expression += '(?:[^/]+/)*';
        i += 2;
      } else if (i > 0 && relative[i - 1] === '/' && relative.slice(i) === '**') {
        expression += '.*';
        i++;
      } else {
        expression += '[^/]*';
        while (relative[i + 1] === '*') i++;
      }
    } else if (character === '?') {
      expression += '[^/]';
    } else if (character === '[') {
      const end = relative.indexOf(']', i + 1);
      const members = relative.slice(i + 1, end);
      expression += '(?!/)[' + members + ']';
      i = end;
    } else {
      expression += '.^$+(){}|\\'.includes(character) ? '\\' + character : character;
    }
  }
  const matcher = new RegExp(expression + '$');
  return paths.map(path => matcher.test(path));
};
