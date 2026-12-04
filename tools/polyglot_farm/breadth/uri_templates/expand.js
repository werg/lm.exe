module.exports = function expand(template, env) {
  function octet(value) {
    return '%' + value.toString(16).toUpperCase().padStart(2, '0');
  }
  function encode(value, reserved) {
    const chars = Array.from(String(value));
    let out = '';
    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      if (/^[A-Za-z0-9._~-]$/.test(ch) || (reserved && ":/?#[]@!$&'()*+,;=".includes(ch))) {
        out += ch;
      } else if (reserved && ch === '%' && i + 2 < chars.length && /^[a-f0-9]{2}$/i.test(chars[i+1] + chars[i+2])) {
        out += '%' + chars[i+1] + chars[i+2];
        i += 2;
      } else {
        const n = ch.codePointAt(0);
        if (n < 128) out += octet(n);
        else if (n < 2048) out += octet(192 | n >> 6) + octet(128 | n & 63);
        else if (n < 65536) out += octet(224 | n >> 12) + octet(128 | n >> 6 & 63) + octet(128 | n & 63);
        else out += octet(240 | n >> 18) + octet(128 | n >> 12 & 63) + octet(128 | n >> 6 & 63) + octet(128 | n & 63);
      }
    }
    return out;
  }
  function byCodePoint(left, right) {
    const a = Array.from(left);
    const b = Array.from(right);
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      const diff = a[i].codePointAt(0) - b[i].codePointAt(0);
      if (diff) return diff;
    }
    return a.length - b.length;
  }
  let out = '';
  for (let i = 0; i < template.length;) {
    if (template[i] !== '{') {
      if (template[i] === '}') return false;
      const ch = String.fromCodePoint(template.codePointAt(i));
      out += ch.codePointAt(0) <= 127 ? ch : encode(ch, false);
      i += ch.length;
      continue;
    }
    const end = template.indexOf('}', i + 1);
    if (end < 0) return false;
    let expr = template.slice(i + 1, end);
    const op = expr && '+#./;?&'.includes(expr[0]) ? expr[0] : '';
    if (op) expr = expr.slice(1);
    const named = op === ';' || op === '?' || op === '&';
    const prefix = op === '+' ? '' : op;
    const separator = op === '?' || op === '&' ? '&' : op === '.' || op === '/' || op === ';' ? op : ',';
    const reserved = op === '+' || op === '#';
    const parts = [];
    for (const spec of expr.split(',')) {
      const match = spec.match(/^((?:[a-zA-Z0-9_]|%[a-fA-F0-9]{2})+(?:\.(?:[a-zA-Z0-9_]|%[a-fA-F0-9]{2})+)*)(\*|:[1-9][0-9]{0,3})?$/);
      if (!match) return false;
      const name = match[1];
      if (!Object.hasOwn(env, name) || env[name] === null) continue;
      const value = env[name];
      const explode = match[2] === '*';
      const limit = match[2] && match[2][0] === ':' ? Number(match[2].slice(1)) : 0;
      const scalar = function (x) {
        const raw = String(x);
        return encode(limit ? Array.from(raw).slice(0, limit).join('') : raw, reserved);
      };
      const pair = function (key, val) {
        return key + (op === ';' && val === '' ? '' : '=' + val);
      };
      let fields = [];
      if (Array.isArray(value)) {
        const entries = value.filter(function (x) { return x !== null; });
        if (entries.some(function (x) { return typeof x === 'object'; })) return false;
        fields = entries.map(scalar);
        if (explode && named) fields = fields.map(function (s) { return pair(name, s); });
      } else if (typeof value === 'object') {
        if (limit) return false;
        for (const key of Object.keys(value).sort(byCodePoint)) {
          if (value[key] === null) continue;
          if (typeof value[key] === 'object') return false;
          const val = scalar(value[key]);
          const k = encode(key, reserved);
          fields.push(explode ? pair(k, val) : k + ',' + val);
        }
      } else {
        const s = scalar(value);
        parts.push(named ? pair(name, s) : s);
        continue;
      }
      if (!fields.length) continue;
      if (explode) {
        for (const f of fields) parts.push(f);
      } else {
        const s = fields.join(',');
        parts.push(named ? pair(name, fields[0]) + (fields.length > 1 ? ',' + fields.slice(1).join(',') : '') : s);
      }
    }
    if (parts.length) out += prefix + parts.join(separator);
    i = end + 1;
  }
  return out;
};
