"""Checked structural port of the JSON-data portion of Tomli-W 1.0.0."""

from hashlib import sha256

from tinker_multimodal.pseudo_runner import run


MODULES = {
    "__init__.py": 'module.exports = require("./_writer.py");',
    "_writer.py": r'''
const fs = require("fs");
const compact = {"\b": "\\b", "\n": "\\n", "\f": "\\f", "\r": "\\r", '"': '\\"', "\\": "\\\\"};
function formatString(text, multiline) {
  const block = multiline && text.includes("\n");
  let result = block ? '"""\n' : '"';
  if (block) text = text.replace(/\r\n/g, "\n");
  for (const c of text) {
    const code = c.codePointAt(0);
    if (block && c === "\n") result += c;
    else if (Object.hasOwn(compact, c)) result += compact[c];
    else if (code !== 9 && (code < 32 || code === 127)) result += "\\u" + code.toString(16).padStart(4, "0");
    else result += c;
  }
  return result + (block ? '"""' : '"');
}
function key(text) { return /^[A-Za-z0-9_-]+$/.test(text) ? text : formatString(text, false); }
function mapping(value) { return value !== null && typeof value === "object" && Object.hasOwn(value, "$table"); }
function inlineTable(value, multiline) {
  const parts = [];
  for (const entry of value.$table) parts.push(key(entry[0]) + " = " + literal(entry[1], multiline));
  return parts.length ? "{ " + parts.join(", ") + " }" : "{}";
}
function literal(value, multiline, level = 0) {
  if (typeof value === "boolean" || Number.isSafeInteger(value)) return String(value);
  if (typeof value === "string") return formatString(value, multiline);
  if (mapping(value)) return inlineTable(value, multiline);
  if (Array.isArray(value)) {
    if (!value.length) return "[]";
    const parts = [];
    const indent = "    ".repeat(level + 1);
    for (const item of value) parts.push(indent + literal(item, multiline, level + 1));
    return "[\n" + parts.join(",\n") + ",\n" + "    ".repeat(level) + "]";
  }
  throw new TypeError("Unsupported TOML value");
}
function tableItems(value) {
  if (!Array.isArray(value) || !value.length) return false;
  for (const item of value) if (!mapping(item)) return false;
  return true;
}
function inlineSuitable(value, multiline) {
  for (const item of value) {
    const rendered = inlineTable(item, multiline);
    if (Array.from(rendered).length + 5 > 100 || rendered.includes("\n")) return false;
  }
  return true;
}
function emit(value, multiline, name, aot, write) {
  const tables = [];
  const values = [];
  let yielded = false;
  for (const entry of value.$table) {
    const k = entry[0];
    const item = entry[1];
    if (mapping(item)) tables.push([k, item, false]);
    else if (tableItems(item) && !inlineSuitable(item, multiline)) {
      for (const entry of item) tables.push([k, entry, true]);
    } else values.push([k, item]);
  }
  if (aot || name && (values.length || !tables.length)) {
    write(aot ? "[[" + name + "]]\n" : "[" + name + "]\n");
    yielded = true;
  }
  for (const entry of values) {
    write(key(entry[0]) + " = " + literal(entry[1], multiline) + "\n");
    yielded = true;
  }
  for (const entry of tables) {
    if (yielded) write("\n");
    yielded = true;
    const label = key(entry[0]);
    emit(entry[1], multiline, name ? name + "." + label : label, entry[2], write);
  }
}
function dumps(value, multiline = false) {
  const columns = [];
  emit(value, multiline, "", false, function (chunk) { columns.push(chunk); });
  return columns.join("");
}
function dump(path, value, multiline = false) {
  const fd = fs.openSync(path, "w");
  try {
    emit(value, multiline, "", false, function (chunk) { fs.writeSync(fd, chunk); });
  } finally { fs.closeSync(fd); }
  return null;
}
module.exports = {dumps, dump};
''',
}

EXPECTED = {
    "__init__.py": "c3cdef9f865651a478788c5258258e5643d8f2a18943ebae5699c8b5dce69245",
    "_writer.py": "9ffe972f0c70ca65c7c5e2695163fed5ff71d04c45ec4170fa64ffb21ce61a0b",
}


def lower(sources):
    if {path.rsplit("/", 1)[-1]: sha256(text.encode()).hexdigest()
        for path, text in sources.items()} != EXPECTED:
        raise ValueError("the checked Tomli-W port requires the exact pinned modules")
    return {path: run("compile", source=MODULES[path.rsplit("/", 1)[-1]], compactData=True)
            for path in sources}
