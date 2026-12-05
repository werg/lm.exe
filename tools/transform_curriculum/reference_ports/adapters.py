"""Thin offline CLI adapters around the pinned upstream implementations."""

JAVASCRIPT = """import fs from 'node:fs';
IMPORTS
const filenames = JSON.parse(fs.readFileSync(0, 'utf8'));
const rows = filenames.flatMap(file => JSON.parse(fs.readFileSync(file, 'utf8')));
const results = rows.map(row => {
    try {
        return {value: apply(row)};
    } catch (error) {
        if (!(ERRORS)) throw error;
        return {error: true};
    }
});
fs.mkdirSync('generated', {recursive: true});
fs.chmodSync('generated', 0o755);
fs.writeFileSync('generated/processed.txt',
    results.map(result => result.error ? 'error\\n' : 'ok\\n').join(''));
fs.chmodSync('generated/processed.txt', 0o644);
process.stdout.write(JSON.stringify(results));
"""

PYTHON = """import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'upstream'))
IMPORTS
results = []
for name in json.load(sys.stdin):
    for row in json.loads(Path(name).read_text(encoding='utf-8')):
        try:
            results.append({'value': apply(row)})
        except ERRORS:
            results.append({'error': True})
Path('generated').mkdir(exist_ok=True)
Path('generated').chmod(0o755)
Path('generated/processed.txt').write_text(
    ''.join('error\\n' if 'error' in result else 'ok\\n' for result in results),
    encoding='ascii',
)
Path('generated/processed.txt').chmod(0o644)
json.dump(results, sys.stdout, ensure_ascii=True, allow_nan=False)
"""

RUBY = """require 'json'
require 'fileutils'
$LOAD_PATH.unshift(File.join(__dir__, 'upstream/lib'))
IMPORTS

results = JSON.parse(STDIN.read).flat_map do |path|
  JSON.parse(File.read(path, encoding: 'UTF-8')).map do |row|
    apply(row)
  end
end
FileUtils.mkdir_p('generated')
File.write('generated/processed.txt', results.map { |item| item[:error] ? "error\\n" : "ok\\n" }.join)
File.chmod(0o755, 'generated')
File.chmod(0o644, 'generated/processed.txt')
STDOUT.write(JSON.generate(results))
"""

GO = """package main

import (
    "encoding/json"
    "io"
    "os"
    "strings"

    "./upstream"
)

func check(err error) {
    if err != nil {
        panic(err)
    }
}

func main() {
    stdin, err := io.ReadAll(os.Stdin)
    check(err)
    var files []string
    check(json.Unmarshal(stdin, &files))
    results := make([]map[string]int, 0)
    for _, name := range files {
        data, err := os.ReadFile(name)
        check(err)
        var rows [][2]string
        check(json.Unmarshal(data, &rows))
        for _, row := range rows {
            results = append(results, map[string]int{"value": levenshtein.ComputeDistance(row[0], row[1])})
        }
    }
    check(os.MkdirAll("generated", 0755))
    check(os.WriteFile("generated/processed.txt", []byte(strings.Repeat("ok\\n", len(results))), 0644))
    check(os.Chmod("generated", 0755))
    check(os.Chmod("generated/processed.txt", 0644))
    check(json.NewEncoder(os.Stdout).Encode(results))
}
"""

JS_JSON5 = """import JSON5 from './upstream/lib/index.js';
function represent(value) {
    if (typeof value === 'number' && !Number.isFinite(value)) return ['nonfinite', String(value)];
    if (Array.isArray(value)) return ['array', value.map(represent)];
    if (value !== null && typeof value === 'object') {
        return ['object', Object.fromEntries(Object.entries(value).map(([key, member]) => [key, represent(member)]))];
    }
    return ['scalar', value];
}
const apply = ([text]) => represent(JSON5.parse(text));"""

PY_JSON5 = """import math
import json5

def represent(value):
    if isinstance(value, float) and not math.isfinite(value):
        return ['nonfinite', 'NaN' if math.isnan(value) else '-Infinity' if value < 0 else 'Infinity']
    if isinstance(value, list):
        return ['array', [represent(member) for member in value]]
    if isinstance(value, dict):
        return ['object', {key: represent(member) for key, member in value.items()}]
    return ['scalar', value]

def apply(row):
    return represent(json5.loads(row[0]))"""

RUBY_IMPORTS = {
    "simpleidn": """require 'simpleidn'
def apply(row)
  method, input = row
  value = case method
          when 'encode' then SimpleIDN::Punycode.encode(input)
          when 'decode' then SimpleIDN::Punycode.decode(input)
          else raise ArgumentError, "unknown method"
          end
  { value: value }
rescue SimpleIDN::ConversionError
  { error: true }
end""",
    "html-ruby": """require 'htmlentities'
def apply(row)
  { value: HTMLEntities.new.decode(row.fetch(0)) }
rescue RangeError
  { error: true }
end""",
}

JAVASCRIPT_IMPORTS = {
    "json5js": (JS_JSON5, "error instanceof SyntaxError"),
    "punycode-js": ("""import punycode from './upstream/punycode.js';
const apply = ([method, input]) => punycode[method](input);""", "error instanceof RangeError"),
    "leven-js": ("""import leven from './upstream/index.js';
const apply = ([first, second]) => leven(first, second);""", "false"),
    "negotiator": ("""import Negotiator from './upstream/index.js';
const apply = ([types, accept]) => new Negotiator({headers: {accept}}).mediaType(types) ?? null;""", "false"),
    "he-js": ("""import he from './upstream/he.js';
const apply = ([text]) => he.decode(text);""", "false"),
    "ip-js": ("""import { parse } from './upstream/lib/ipaddr.js';
const apply = ([text]) => parse(text).toByteArray();""", "error.message.startsWith('ipaddr:')"),
    "lz-js": ("""import lz from './upstream/libs/lz-string.js';
const apply = ([method, text]) => method === 'encode' ? lz.compressToBase64(text) : lz.decompressFromBase64(text);""", "false"),
    "pep440": ("""import { clean } from './upstream/index.js';
const apply = ([text]) => clean(text);""", "false"),
}

PYTHON_IMPORTS = {
    "pyjson5": (PY_JSON5, "ValueError"),
    "falcon-mimeparse": ("""import mimeparse

def apply(row):
    types, accept = row
    return mimeparse.best_match(types, accept) or None""", "ValueError"),
    "ip-py": ("""from ipaddress import ip_address

def apply(row):
    return list(ip_address(row[0]).packed)""", "ValueError"),
    "lz-modern": ("""from lzstring import compress_to_base64, decompress_from_base64

def apply(row):
    method, text = row
    return compress_to_base64(text) if method == 'encode' else decompress_from_base64(text)""", "ValueError"),
    "packaging-py": ("""from packaging.version import Version, InvalidVersion

def apply(row):
    try:
        return str(Version(row[0]))
    except InvalidVersion:
        return None""", "ValueError"),
}


def program(name, language):
    if language == "javascript":
        imports, errors = JAVASCRIPT_IMPORTS[name]
        return JAVASCRIPT.replace("IMPORTS", imports).replace("ERRORS", errors)
    if language == "python":
        imports, errors = PYTHON_IMPORTS[name]
        return PYTHON.replace("IMPORTS", imports).replace("ERRORS", errors)
    if language == "ruby":
        return RUBY.replace("IMPORTS", RUBY_IMPORTS[name])
    return GO


def stateful_program(name, language):
    if name == "crc-js":
        return JAVASCRIPT.replace("ERRORS", "false").replace("IMPORTS", """import CRC32 from './upstream/crc32.js';
function apply([path, chunkSize]) {
    const file = fs.openSync(path, 'r');
    const buffer = Buffer.alloc(chunkSize);
    const checkpoints = [];
    let sum = 0;
    try {
        let n;
        while ((n = fs.readSync(file, buffer, 0, chunkSize, null)) > 0) {
            sum = CRC32.buf(buffer.subarray(0, n), sum);
            checkpoints.push(sum >>> 0);
        }
    } finally {
        fs.closeSync(file);
    }
    return checkpoints;
}""")
    if name == "crc-ruby":
        return RUBY.replace("IMPORTS", """require 'digest/crc32'

def apply(row)
  path, chunk_size = row
  crc = Digest::CRC32.new
  checkpoints = []
  File.open(path, 'rb') do |file|
    while (chunk = file.read(chunk_size))
      crc.update(chunk)
      checkpoints << crc.checksum
    end
  end
  { value: checkpoints }
end""")
    if name == "crockford-py":
        return PYTHON.replace("ERRORS", "ValueError").replace("IMPORTS", """import base32_crockford as codec

def apply(row):
    method, value, options = row
    if method == 'encode':
        return codec.encode(int(value), **options)
    if method == 'decode':
        return str(codec.decode(value, **options))
    return codec.normalize(value, **options)""")
    if name == "crockford-ruby":
        return RUBY.replace("IMPORTS", """require 'crockford'

def apply(row)
  method, input, options = row
  value = case method
          when 'encode' then Crockford.encode_number(Integer(input, 10), **options.transform_keys(&:to_sym))
          when 'decode' then Crockford.decode_number(input)&.to_s
          else Crockford.normalize(input)
          end
  value.nil? ? { error: true } : { value: value }
rescue ArgumentError
  { error: true }
end""")
    if name == "dbf-py":
        return PYTHON.replace("ERRORS", "ValueError").replace("IMPORTS", """from itertools import islice
from dbfread import DBF

def apply(row):
    filename, offset, limit = row
    table = DBF(filename, encoding='latin1', ignore_missing_memofile=True)
    fields = [field.name for field in table.fields if field.type in 'CNF']
    return [{key: item[key] for key in fields} for item in islice(table.records, offset, offset + limit)]""")
    if name == "node-dbf":
        return JAVASCRIPT.replace("ERRORS", "error instanceof Error").replace("IMPORTS", """import packageParser from './upstream/lib/parser.js';
const Parser = packageParser.default;
function apply([filename, offset, limit]) {
    const parser = new Parser(filename, {encoding: 'latin1'});
    return new Promise((resolve, reject) => {
        let fields = [];
        let seen = 0;
        const records = [];
        parser.on('header', header => {
            fields = header.fields.filter(field => ['C', 'N', 'F'].includes(field.type)).map(field => field.name);
        });
        parser.on('record', record => {
            if (record['@deleted']) return;
            if (seen >= offset && records.length < limit) {
                records.push(Object.fromEntries(fields.map(key => [key, record[key]])));
            }
            seen++;
        });
        parser.on('error', reject);
        parser.on('end', () => resolve(records));
        parser.parse();
    });
}""").replace(
            "const results = rows.map(row => {", "const results = await Promise.all(rows.map(async row => {"
        ).replace(
            "return {value: apply(row)}", "return {value: await apply(row)}"
        ).replace(
            "});\nfs.mkdirSync", "}));\nfs.mkdirSync"
        )
    if name == "shellquote-js":
        return JAVASCRIPT.replace("ERRORS", "error instanceof Error").replace("IMPORTS", """import shellQuote from './upstream/index.js';
const apply = ([text]) => shellQuote.parse(text);""")
    if name == "shellquote-go":
        return GO.replace(
            'make([]map[string]int, 0)', 'make([]map[string]any, 0)'
        ).replace(
            'var rows [][2]string', 'var rows [][1]string'
        ).replace(
            'results = append(results, map[string]int{"value": levenshtein.ComputeDistance(row[0], row[1])})',
            '''words, parseErr := shellquote.Split(row[0])
            if parseErr != nil {
                results = append(results, map[string]any{"error": true})
                continue
            }
            if words == nil {
                words = []string{}
            }
            results = append(results, map[string]any{"value": words})'''
        ).replace(
            'check(os.WriteFile("generated/processed.txt", []byte(strings.Repeat("ok\\n", len(results))), 0644))',
            '''var journal strings.Builder
    for _, result := range results {
        if result["error"] == true {
            journal.WriteString("error\\n")
        } else {
            journal.WriteString("ok\\n")
        }
    }
    check(os.WriteFile("generated/processed.txt", []byte(journal.String()), 0644))'''
        )
    raise ValueError(f"{name}: no native adapter for {language}")
