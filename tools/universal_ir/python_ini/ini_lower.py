"""Checked structural port of iniconfig 2.0.0 to the shared VM."""

import hashlib

from tinker_multimodal.pseudo_runner import run


# Keep the three upstream module boundaries. The compiler emits opcode trees.
# String conversions here implement Python text rules at the IR boundary.
MODULES = {
    "exceptions.py": r"""
function fail(path, line, msg) {
  const err = new Error(path + ":" + (line + 1) + ": " + msg);
  err.name = "ParseError";
  throw err;
}
function repr(value) {
  const quote = value.includes("'") && !value.includes('"') ? '"' : "'";
  let out = quote;
  for (const c of value) {
    if (c === quote || c === "\\") out += "\\" + c;
    else if (c === "\n") out += "\\n";
    else if (c === "\r") out += "\\r";
    else if (c === "\t") out += "\\t";
    else if (c !== " " && /[\p{C}\p{Z}]/u.test(c)) {
      const code = c.codePointAt(0);
      if (code < 256) out += "\\x" + code.toString(16).padStart(2, "0");
      else if (code < 65536) out += "\\u" + code.toString(16).padStart(4, "0");
      else out += "\\U" + code.toString(16).padStart(8, "0");
    } else out += c;
  }
  return out + quote;
}
module.exports = {fail, repr};
""",
    "_parse.py": r"""
const errors = require("./exceptions.py");
const COMMENTCHARS = "#;";
const left = /^[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+/;
const right = /[\u0009-\u000d\u001c-\u0020\u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]+$/;
function strip(text) { return text.replace(left, "").replace(right, ""); }
function iscommentline(line) { return COMMENTCHARS.includes(line.replace(left, "").slice(0, 1)); }
function parseLine(path, line, lineno) {
  if (iscommentline(line)) return [null, null];
  line = line.replace(right, "");
  if (!line) return [null, null];
  if (line[0] === "[") {
    const original = line;
    for (const c of COMMENTCHARS) line = line.split(c)[0].replace(right, "");
    if (line.endsWith("]")) return [line.slice(1, -1), null];
    return [null, strip(original)];
  }
  if (left.test(line)) return [null, strip(line)];
  let sep = line.indexOf("=");
  if (sep < 0 || line.slice(0, sep).includes(":")) sep = line.indexOf(":");
  if (sep < 0) errors.fail(path, lineno, "unexpected line: " + errors.repr(line));
  return [strip(line.slice(0, sep)), strip(line.slice(sep + 1))];
}
function parseLines(path, data) {
  const lines = data.split(/\r\n|[\n\r\u000b\u000c\u001c-\u001e\u0085\u2028\u2029]/);
  const result = [];
  let section = null;
  for (let lineno = 0; lineno < lines.length; lineno++) {
    const parsed = parseLine(path, lines[lineno], lineno);
    const name = parsed[0];
    const value = parsed[1];
    if (name !== null && value !== null) {
      result.push([lineno, section, name, value]);
    } else if (name !== null) {
      if (!name) errors.fail(path, lineno, "empty section name");
      section = name;
      result.push([lineno, section, null, null]);
    } else if (value !== null) {
      const last = result[result.length - 1];
      if (!last || last[2] === null) errors.fail(path, lineno, "unexpected value continuation");
      last[3] = last[3] ? last[3] + "\n" + value : value;
    }
  }
  return result;
}
module.exports = {COMMENTCHARS, iscommentline, parseLines};
""",
    "__init__.py": r"""
const parser = require("./_parse.py");
const errors = require("./exceptions.py");
const fs = require("fs");
function load(path, data = null) {
  if (data === null) {
    try {
      data = fs.readFileSync(path, "utf8");
    } catch (original) {
      if (original.code !== "ENOENT") throw original;
      const err = new Error("[Errno 2] No such file or directory: " + errors.repr(path));
      err.name = "FileNotFoundError";
      throw err;
    }
  }
  const tokens = parser.parseLines(path, data);
  const sections = Object.create(null);
  const order = [];
  for (const token of tokens) {
    const line = token[0];
    const section = token[1];
    const name = token[2];
    if (section === null) errors.fail(path, line, "no section header defined");
    if (name === null) {
      if (Object.hasOwn(sections, section)) errors.fail(path, line, "duplicate section " + errors.repr(section));
      sections[section] = {name: section, line: line + 1, items: []};
      order.push(sections[section]);
    } else {
      const selected = sections[section];
      for (const item of selected.items) {
        if (item.name === name) errors.fail(path, line, "duplicate name " + errors.repr(name));
      }
      selected.items.push({name, value: token[3], line: line + 1});
    }
  }
  return order;
}
function lookup(path, data, section, name, fallback = null) {
  for (const block of load(path, data)) {
    if (block.name !== section) continue;
    for (const item of block.items) if (item.name === name) return item.value;
  }
  return fallback;
}
module.exports = {load, lookup, tokenize: parser.parseLines, iscommentline: parser.iscommentline};
""",
}

EXPECTED = {
    "__init__.py": "00b25235e9c08130fb44d8fcdb436080442ec9a669d90b1e4c24e11893dabe4d",
    "_parse.py": "39618b6e613c1a3c5ca0c593be719b724d51a0db139b96ede5f89c21166a589f",
    "exceptions.py": "dd5d894b9ae7770898521f383cd612ff5cddf07f0807e45aafcd4044003b13db",
}


def lower(sources):
    if {path.rsplit("/", 1)[-1]: hashlib.sha256(text.encode()).hexdigest()
        for path, text in sources.items()} != EXPECTED:
        raise ValueError("the checked iniconfig port requires the exact pinned modules")
    return {path: run("compile", source=MODULES[path.rsplit("/", 1)[-1]], compactData=True)
            for path in sources}
