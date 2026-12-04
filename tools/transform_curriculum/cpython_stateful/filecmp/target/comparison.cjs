const fs = require('node:fs');
const cache = new Map();

function type(stat) {
  return stat.mode & 0o170000n;
}

function cmp(left, right, shallow) {
  const a = fs.statSync(left, {bigint: true});
  const b = fs.statSync(right, {bigint: true});
  if (!a.isFile() || !b.isFile() || a.size !== b.size) return false;
  const stamp = stat => Number(stat.mtimeNs) / 1e9;
  if (shallow && stamp(a) === stamp(b)) return true;

  const key = JSON.stringify([left, right, String(a.size), stamp(a), stamp(b)]);
  if (cache.has(key)) return cache.get(key);
  const same = fs.readFileSync(left).equals(fs.readFileSync(right));
  if (cache.size > 100) cache.clear();
  cache.set(key, same);
  return same;
}

function join(root, name) {
  if (name.startsWith('/') || !root) return name;
  return root.endsWith('/') ? root + name : root + '/' + name;
}

function cmpfiles(left, right, names, shallow) {
  const results = [[], [], []];
  for (const name of names) {
    let index;
    try {
      index = cmp(join(left, name), join(right, name), shallow) ? 0 : 1;
    } catch (error) {
      if (!error.code) throw error;
      index = 2;
    }
    results[index].push(name);
  }
  return results;
}

function cacheSize(clear) {
  if (clear) cache.clear();
  return cache.size;
}

module.exports = {type, cmp, cmpfiles, cacheSize, join};
