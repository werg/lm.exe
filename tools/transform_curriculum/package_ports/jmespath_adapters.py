"""Filesystem/JSON interfaces over the unmodified native JMESPath packages."""

JAVASCRIPT = """const fs = require('node:fs');
const { search } = require('./jmespath');
const jobs = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = jobs.flatMap(path =>
  JSON.parse(fs.readFileSync(path, 'utf8')).map(([expression, input]) => {
    try { return {value: search(input, expression) ?? null}; }
    catch { return {error: true}; }
  })
);
fs.mkdirSync('generated', {recursive: true});
fs.writeFileSync('generated/processed.txt', results.map(row => row.error ? 'error\\n' : 'ok\\n').join(''));
process.stdout.write(JSON.stringify(results));
"""

PYTHON = """import json
import sys
from pathlib import Path
import jmespath

results = []
for path in json.load(sys.stdin):
    for expression, input_data in json.loads(Path(path).read_bytes()):
        try:
            results.append({"value": jmespath.search(expression, input_data)})
        except (jmespath.exceptions.JMESPathError, ValueError):
            results.append({"error": True})
Path("generated").mkdir(exist_ok=True)
Path("generated/processed.txt").write_text("".join("error\\n" if row.get("error") else "ok\\n" for row in results))
json.dump(results, sys.stdout, ensure_ascii=False, allow_nan=False)
"""

RUBY = """require 'json'
$LOAD_PATH.unshift(File.expand_path('lib', __dir__))
require 'jmespath'

results = JSON.parse(STDIN.read).flat_map do |path|
  JSON.parse(File.read(path, encoding: 'UTF-8')).map do |expression, input|
    begin
      {value: JMESPath.search(expression, input)}
    rescue JMESPath::Errors::Error
      {error: true}
    end
  end
end
Dir.mkdir('generated') unless Dir.exist?('generated')
File.write('generated/processed.txt', results.map { |r| r[:error] ? "error\\n" : "ok\\n" }.join)
STDOUT.write(JSON.generate(results))
"""

GO = """package main

import (
  "encoding/json"
  "os"
  "./upstream"
)

func check(err error) {
  if err != nil { panic(err) }
}

func main() {
  var paths []string
  check(json.NewDecoder(os.Stdin).Decode(&paths))
  results := make([]map[string]any, 0)
  journal := make([]byte, 0)
  for _, path := range paths {
    raw, err := os.ReadFile(path)
    check(err)
    var entries [][]json.RawMessage
    check(json.Unmarshal(raw, &entries))
    for _, entry := range entries {
      var expression string
      var input any
      check(json.Unmarshal(entry[0], &expression))
      check(json.Unmarshal(entry[1], &input))
      value, err := jmespath.Search(expression, input)
      if err != nil {
        results = append(results, map[string]any{"error": true})
        journal = append(journal, "error\\n"...)
      } else {
        results = append(results, map[string]any{"value": value})
        journal = append(journal, "ok\\n"...)
      }
    }
  }
  check(os.MkdirAll("generated", 0777))
  check(os.WriteFile("generated/processed.txt", journal, 0666))
  check(json.NewEncoder(os.Stdout).Encode(results))
}
"""
