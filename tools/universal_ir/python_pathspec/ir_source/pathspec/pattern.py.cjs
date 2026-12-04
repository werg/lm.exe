function match(pattern, path) {
  return path.match(pattern.regex);
}
function directoryMatches(pattern, path, matched, marker) {
  if (pattern.regex === marker) return [path.indexOf('/') < path.length - 1, path.endsWith('/')];
  const self = matched.index + matched[0].length === path.length;
  return [!self, self];
}
module.exports = {match, directoryMatches};
