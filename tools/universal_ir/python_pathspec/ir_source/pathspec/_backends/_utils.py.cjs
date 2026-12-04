function enumerate(patterns) {
  const result = [];
  for (let index = patterns.length - 1; index >= 0; index--) {
    if (patterns[index] !== null) result.push([index, patterns[index]]);
  }
  return result;
}
module.exports = {enumerate};
