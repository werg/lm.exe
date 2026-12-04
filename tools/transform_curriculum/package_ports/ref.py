"""Thin native reference adapters for the published package profiles."""

PYTHON = """import json, sys
from pathlib import Path
BACKEND
jobs = json.load(sys.stdin)
for job in jobs:
    operations = json.loads(Path(job["input"]).read_bytes())
    values = []
    for operation in operations:
        try:
            values.append(run(*operation))
        except (ValueError, TypeError, UnicodeError):
            values.append(None)
    target = Path(job["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(values, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
"""

PY_SEMVER = """from semantic_version import Version, NpmSpec
def run(op, a, b=""):
    version = Version(a)
    if op == "parse":
        return [version.major, version.minor, version.patch, list(version.prerelease), list(version.build)]
    if op == "range":
        try:
            return NpmSpec(b).match(version)
        except AttributeError:
            return None
    other = Version(b)
    return int(version > other) - int(version < other)
"""

PY_BASE58 = """import base58
def run(op, a, b=""):
    alphabet = b.encode("ascii")
    if op == "encode":
        return base58.b58encode(bytes.fromhex(a), alphabet=alphabet).decode("ascii")
    return base58.b58decode(a, alphabet=alphabet).hex()
"""

JAVASCRIPT = """const fs = require('node:fs');
const path = require('node:path');
BACKEND
for (const job of JSON.parse(fs.readFileSync(0, 'utf8'))) {
  const values = JSON.parse(fs.readFileSync(job.input, 'utf8')).map(operation => {
    try { return run(...operation); } catch { return null; }
  });
  fs.mkdirSync(path.dirname(job.output), {recursive: true});
  fs.writeFileSync(job.output, JSON.stringify(values));
}
"""

JS_SEMVER = """const semver = require('./index');
function run(op, a, b) {
  const v = new semver.SemVer(a);
  if (op === 'parse') return [v.major, v.minor, v.patch, v.prerelease.map(String), v.build];
  if (op === 'range') return new semver.Range(b).test(v);
  return v.compare(new semver.SemVer(b));
}"""

JS_BASE58 = """const base = require('./src/cjs/index.cjs').default;
function run(op, a, b) {
  const codec = base(b);
  return op === 'encode' ? codec.encode(Buffer.from(a, 'hex')) : Buffer.from(codec.decode(a)).toString('hex');
}"""

GO = """package main

import (
  "encoding/json"
  "os"
  "path/filepath"
  BACKEND_IMPORT
)

BACKEND

func check(err error) {
  if err != nil { panic(err) }
}

func main() {
  var jobs []struct{ Input, Output string }
  check(json.NewDecoder(os.Stdin).Decode(&jobs))
  for _, job := range jobs {
    input, err := os.ReadFile(job.Input)
    check(err)
    var operations [][]string
    check(json.Unmarshal(input, &operations))
    results := make([]any, 0, len(operations))
    for _, operation := range operations {
      results = append(results, run(operation))
    }
    output, err := json.Marshal(results)
    check(err)
    check(os.MkdirAll(filepath.Dir(job.Output), 0777))
    check(os.WriteFile(job.Output, output, 0666))
  }
}
"""

GO_SEMVER_IMPORT = 'semver "./upstream"\n "strings"'
GO_SEMVER = """func components(text string) []string {
  if text == "" { return []string{} }
  return strings.Split(text, ".")
}
func run(a []string) any {
  v, err := semver.StrictNewVersion(a[1])
  if err != nil { return nil }
  switch a[0] {
    case "parse": return []any{v.Major(), v.Minor(), v.Patch(), components(v.Prerelease()), components(v.Metadata())}
    case "range":
      r, err := semver.NewConstraint(a[2])
      if err != nil { return nil }
      return r.Check(v)
    default:
      other, err := semver.StrictNewVersion(a[2])
      if err != nil { return nil }
      return v.Compare(other)
  }
}"""

GO_BASE58_IMPORT = '"./upstream"\n "encoding/hex"'
GO_BASE58 = """func run(a []string) any {
  alphabet := base58.NewAlphabet(a[2])
  if a[0] == "encode" {
    b, err := hex.DecodeString(a[1])
    if err != nil { return nil }
    return base58.FastBase58EncodingAlphabet(b, alphabet)
  }
  b, err := base58.FastBase58DecodingAlphabet(a[1], alphabet)
  if err != nil { return nil }
  return hex.EncodeToString(b)
}"""
