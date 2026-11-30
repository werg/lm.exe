"""Wave 23 Part 3: 100% Semantically Verified Code Un-Minification (JS + HTML/CSS).

Strictly repo-disjoint Train vs Held-Out Eval (`WebVisionBench v1`):
  Train JS repos (19 real MIT OSS repos, 29 standalone modules):
    lukeed/clsx, lukeed/dset, lukeed/dequal, lukeed/mri, lukeed/flru, lukeed/qss,
    lukeed/templite, lukeed/tinydate, lukeed/uid, developit/dlv,
    sindresorhus/escape-string-regexp, sindresorhus/parse-ms, sindresorhus/split-on-first,
    sindresorhus/strip-indent, sindresorhus/titleize, sindresorhus/pretty-bytes,
    sindresorhus/indent-string, sindresorhus/fnv1a, sindresorhus/to-milliseconds,
    jonschlinkert/is-number, jonschlinkert/is-plain-object, jonschlinkert/repeat-string,
    jonschlinkert/to-regex-range, jonschlinkert/kind-of, jonschlinkert/normalize-path
  Eval JS repos (10 strictly disjoint real MIT OSS repos, 13 standalone modules):
    lukeed/klona, developit/snarkdown, sindresorhus/camelcase, sindresorhus/decamelize,
    lukeed/regexparam, sindresorhus/strip-bom, sindresorhus/escape-goat,
    sindresorhus/change-file-extension, sindresorhus/is-plain-obj, sindresorhus/mimic-function
  Plus HTML/CSS un-minification from the strictly disjoint HTML/CSS repos.

Every JS file is minified with `/usr/bin/terser --compress --mangle`, and BOTH the minified
input AND the un-minified ground truth are verified by an executable Node.js behavioral oracle
suite + Acorn AST validation + readability checks.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave23_web_vision_lib as lib  # noqa: E402
import wave23_image_to_html as h2i  # noqa: E402

SYSTEM_UNMINIFY_JS = (
    "You are an expert JavaScript reverse-engineering and refactoring specialist. "
    "Given terser-minified JavaScript source code and its module contract, produce clean, "
    "idiomatic, properly indented, readable un-minified JavaScript with meaningful variable names "
    "that preserves 100% exact runtime semantics and exports. Return only the JavaScript source code."
)

SYSTEM_UNMINIFY_HTML = (
    "You are an expert front-end engineer. Given a minified single-line HTML+CSS document "
    "(and its rendered 512x384 screenshot), un-minify and format it into clean, readable, properly "
    "indented multi-line HTML5 and CSS with 100% identical visual rendering and DOM content. "
    "Return only the formatted HTML document."
)


# ---------------------------------------------------------------------------
# Real OSS JS modules + executable Node.js behavioral oracle suites
# ---------------------------------------------------------------------------

JS_SPECS: list[dict[str, Any]] = [
    # ======================== TRAIN (29 modules) ========================
    {
        "split": "train", "repo": "lukeed/clsx", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `clsx` (named & default): constructs className strings conditionally from strings, numbers, arrays, and objects.",
        "oracle_js": """
const fn = __cand_ns.clsx || __cand_default;
assert.equal(fn('a', 'b'), 'a b');
assert.equal(fn('a', false, null, undefined, 0, 'b'), 'a b');
assert.equal(fn({ foo: true, bar: false, baz: 1 }), 'foo baz');
assert.equal(fn(['a', ['b', { c: true, d: false }]]), 'a b c');
assert.equal(fn('x', 123, { y: true }), 'x 123 y');
assert.equal(fn(), '');
""",
    },
    {
        "split": "train", "repo": "lukeed/clsx", "license": "MIT", "file": "src/lite.js", "is_esm": True,
        "hint": "Exports `clsx` (named & default): lightweight string-only className joiner.",
        "oracle_js": """
const fn = __cand_ns.clsx || __cand_default;
assert.equal(fn('a', 'b', 'c'), 'a b c');
assert.equal(fn('a', '', null, undefined, false, 'd'), 'a d');
assert.equal(fn(123, 'ok'), 'ok');
assert.equal(fn(), '');
assert.equal(fn('only'), 'only');
""",
    },
    {
        "split": "train", "repo": "lukeed/dset", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `dset(obj, keys, val)`: deeply sets a nested property via dot-path or key array while guarding against prototype pollution.",
        "oracle_js": """
const { dset } = __cand_ns;
const o1 = {}; dset(o1, 'a.b.c', 42); assert.deepEqual(o1, { a: { b: { c: 42 } } });
const o2 = {}; dset(o2, ['x', '0', 'y'], 'hi'); assert.equal(Array.isArray(o2.x), true); assert.equal(o2.x[0].y, 'hi');
const o3 = {}; dset(o3, '__proto__.polluted', true); assert.equal(({}).polluted, undefined);
const o4 = { a: { b: 1 } }; dset(o4, 'a.c', 2); assert.deepEqual(o4, { a: { b: 1, c: 2 } });
const o5 = {}; dset(o5, 'k', null); assert.deepEqual(o5, { k: null });
""",
    },
    {
        "split": "train", "repo": "lukeed/dset", "license": "MIT", "file": "src/merge.js", "is_esm": True,
        "hint": "Exports `dset(obj, keys, val)` and `merge(a, b)`: deeply sets & merges nested objects safely.",
        "oracle_js": """
const { dset } = __cand_ns;
const o1 = { a: { b: 1 } }; dset(o1, 'a', { c: 2 }); assert.deepEqual(o1, { a: { b: 1, c: 2 } });
const o2 = {}; dset(o2, 'x.y', { z: 3 }); assert.deepEqual(o2, { x: { y: { z: 3 } } });
const o3 = { list: [1, 2] }; dset(o3, 'list', [3]); assert.deepEqual(o3.list, [3, 2]);
const o4 = {}; dset(o4, '__proto__.bad', 1); assert.equal(({}).bad, undefined);
const o5 = { a: { b: { c: 1 } } }; dset(o5, 'a.b', { d: 2 }); assert.deepEqual(o5, { a: { b: { c: 1, d: 2 } } });
""",
    },
    {
        "split": "train", "repo": "lukeed/dequal", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `dequal(foo, bar)`: deep equality for primitives, arrays, objects, Dates, RegExps, Maps, Sets, and TypedArrays.",
        "oracle_js": """
const { dequal } = __cand_ns;
assert.equal(dequal(1, 1), true);
assert.equal(dequal(NaN, NaN), true);
assert.equal(dequal({ a: [1, { b: 2 }] }, { a: [1, { b: 2 }] }), true);
assert.equal(dequal({ a: 1 }, { a: 2 }), false);
assert.equal(dequal(new Date(1000), new Date(1000)), true);
assert.equal(dequal(/abc/gi, /abc/gi), true);
assert.equal(dequal(new Set([1, 2]), new Set([1, 2])), true);
assert.equal(dequal(new Map([['a', 1]]), new Map([['a', 2]])), false);
""",
    },
    {
        "split": "train", "repo": "lukeed/dequal", "license": "MIT", "file": "src/lite.js", "is_esm": True,
        "hint": "Exports `dequal(foo, bar)`: lightweight deep equality for JSON-like objects, arrays, Dates, and RegExps.",
        "oracle_js": """
const { dequal } = __cand_ns;
assert.equal(dequal(1, 1), true);
assert.equal(dequal(NaN, NaN), true);
assert.equal(dequal([1, 2, { a: 'x' }], [1, 2, { a: 'x' }]), true);
assert.equal(dequal([1, 2], [1, 3]), false);
assert.equal(dequal(new Date(500), new Date(500)), true);
assert.equal(dequal(/foo/i, /foo/g), false);
assert.equal(dequal(null, {}), false);
""",
    },
    {
        "split": "train", "repo": "lukeed/mri", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Default export `mri(args, opts)`: fast CLI argument parser supporting flags, aliases, defaults, booleans, and `--`.",
        "oracle_js": """
const mri = __cand_default;
assert.deepEqual(mri(['-a', '1', '--foo=bar', 'pos']), { _: ['pos'], a: 1, foo: 'bar' });
assert.deepEqual(mri(['--no-color', '-v']), { _: [], color: false, v: true });
assert.deepEqual(mri(['-p', '8080'], { alias: { p: 'port' } }), { _: [], p: 8080, port: 8080 });
assert.deepEqual(mri([], { default: { host: 'localhost' } }), { _: [], host: 'localhost' });
assert.deepEqual(mri(['--a', '1', '--a', '2']), { _: [], a: [1, 2] });
assert.deepEqual(mri(['a', '--', '--b']), { _: ['a', '--b'] });
""",
    },
    {
        "split": "train", "repo": "lukeed/flru", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Default export `flru(max)`: fast LRU cache with `get`, `set`, `has`, `clear`, and `remove`.",
        "oracle_js": """
const flru = __cand_default;
const c = flru(2);
c.set('a', 1); c.set('b', 2);
assert.equal(c.get('a'), 1);
assert.equal(c.has('b'), true);
c.set('c', 3); c.set('d', 4); c.set('e', 5);
assert.equal(c.get('e'), 5);
assert.equal(c.get('b'), undefined);
c.clear();
assert.equal(c.get('e'), undefined);
""",
    },
    {
        "split": "train", "repo": "lukeed/qss", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `encode(obj, pfx)` and `decode(str)`: URL query string encoder and decoder.",
        "oracle_js": """
const { encode, decode } = __cand_ns;
assert.equal(encode({ a: 1, b: 'hi there' }), 'a=1&b=hi%20there');
assert.equal(encode({ a: [1, 2] }, '?'), '?a=1&a=2');
assert.deepEqual(decode('a=1&b=true&c=false&d=hello'), { a: 1, b: true, c: false, d: 'hello' });
assert.deepEqual(decode('k=x&k=y'), { k: ['x', 'y'] });
assert.deepEqual(decode('flag'), { flag: '' });
assert.deepEqual(decode(''), {});
""",
    },
    {
        "split": "train", "repo": "lukeed/templite", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Default export `templite(str, mix)`: lightweight `{{key.path}}` string template interpolator.",
        "oracle_js": """
const templite = __cand_default;
assert.equal(templite('Hello {{name}}!', { name: 'Ada' }), 'Hello Ada!');
assert.equal(templite('{{a.b.c}}', { a: { b: { c: 42 } } }), '42');
assert.equal(templite('{{0}}-{{1}}', ['foo', 'bar']), 'foo-bar');
assert.equal(templite('missing:{{nope}}', {}), 'missing:');
assert.equal(templite('no tokens', { a: 1 }), 'no tokens');
""",
    },
    {
        "split": "train", "repo": "lukeed/tinydate", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Default export `tinydate(pattern, custom)`: compiles a date formatting pattern like `{YYYY}-{MM}-{DD}` into a reusable formatter function.",
        "oracle_js": """
const tinydate = __cand_default;
const d = new Date(2025, 2, 7, 9, 5, 3, 42);
assert.equal(tinydate('{YYYY}-{MM}-{DD}')(d), '2025-03-07');
assert.equal(tinydate('{HH}:{mm}:{ss}.{fff}')(d), '09:05:03.042');
assert.equal(tinydate('{YY}/{MM}/{DD}')(d), '25/03/07');
assert.equal(tinydate('static text')(d), 'static text');
assert.equal(tinydate('{X}', { X: x => String(x.getFullYear() + 1) })(d), '2026');
""",
    },
    {
        "split": "train", "repo": "lukeed/uid", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `uid(len)`: fast random alphanumeric ID generator.",
        "oracle_js": """
const { uid } = __cand_ns;
const a = uid(); const b = uid();
assert.equal(typeof a, 'string');
assert.equal(a.length, 11);
assert.notEqual(a, b);
assert.equal(uid(16).length, 16);
assert.equal(uid(5).length, 5);
assert.match(uid(24), /^[0-9a-z]+$/);
""",
    },
    {
        "split": "train", "repo": "lukeed/uid", "license": "MIT", "file": "src/single.js", "is_esm": True,
        "hint": "Exports `uid(len)`: ultra-compact single-pass alphanumeric ID generator.",
        "oracle_js": """
const { uid } = __cand_ns;
const a = uid(); const b = uid();
assert.equal(typeof a, 'string');
assert.equal(a.length, 11);
assert.notEqual(a, b);
assert.equal(uid(20).length, 20);
assert.equal(uid(4).length, 4);
""",
    },
    {
        "split": "train", "repo": "developit/dlv", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `dlv(obj, key, def)`: safely reads deeply nested object properties via dot-path or array with optional default.",
        "oracle_js": """
const dlv = __cand_default;
const obj = { a: { b: { c: 1, d: undefined, e: null, f: 0 } } };
assert.equal(dlv(obj, 'a.b.c'), 1);
assert.equal(dlv(obj, ['a', 'b', 'c']), 1);
assert.equal(dlv(obj, 'a.b.missing', 'fallback'), 'fallback');
assert.equal(dlv(obj, 'a.b.d', 'def'), 'def');
assert.equal(dlv(obj, 'a.b.e', 'def'), null);
assert.equal(dlv(obj, 'a.b.f', 9), 0);
assert.equal(dlv(null, 'a.b', 'x'), 'x');
""",
    },
    {
        "split": "train", "repo": "sindresorhus/escape-string-regexp", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `escapeStringRegexp(string)`: escapes RegExp special characters.",
        "oracle_js": """
const escapeRe = __cand_default;
assert.equal(escapeRe('how much $ for a unicorn?'), 'how much \\\\$ for a unicorn\\\\?');
assert.equal(escapeRe('a.b*c+d^e(f)[g]{h}|i'), 'a\\\\.b\\\\*c\\\\+d\\\\^e\\\\(f\\\\)\\\\[g\\\\]\\\\{h\\\\}\\\\|i');
assert.equal(escapeRe('foo-bar'), 'foo\\\\x2dbar');
assert.equal(new RegExp(escapeRe('a+b*c?')).test('a+b*c?'), true);
assert.throws(() => escapeRe(123), TypeError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/parse-ms", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `parseMilliseconds(ms)`: decomposes milliseconds into days, hours, minutes, seconds, milliseconds, microseconds, nanoseconds.",
        "oracle_js": """
const parseMs = __cand_default;
assert.deepEqual(parseMs(1337000001), { days: 15, hours: 11, minutes: 23, seconds: 20, milliseconds: 1, microseconds: 0, nanoseconds: 0 });
assert.deepEqual(parseMs(0), { days: 0, hours: 0, minutes: 0, seconds: 0, milliseconds: 0, microseconds: 0, nanoseconds: 0 });
const neg = parseMs(-1500);
assert.equal(neg.seconds, -1);
assert.equal(neg.milliseconds, -500);
assert.equal(parseMs(60000).minutes, 1);
assert.throws(() => parseMs('100'), TypeError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/split-on-first", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `splitOnFirst(string, separator)`: splits a string on the first occurrence of separator only.",
        "oracle_js": """
const splitOnFirst = __cand_default;
assert.deepEqual(splitOnFirst('a-b-c', '-'), ['a', 'b-c']);
assert.deepEqual(splitOnFirst('key:value:extra', ':'), ['key', 'value:extra']);
assert.deepEqual(splitOnFirst('abc', '-'), []);
assert.deepEqual(splitOnFirst('abc', ''), []);
assert.deepEqual(splitOnFirst('', '-'), []);
assert.throws(() => splitOnFirst(123, '-'), TypeError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/strip-indent", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `stripIndent(string)`: strips leading common indentation from multiline strings.",
        "oracle_js": """
const stripIndent = __cand_default;
assert.equal(stripIndent('  foo\\n    bar\\n  baz'), 'foo\\n  bar\\nbaz');
assert.equal(stripIndent('\\t\\ta\\n\\t\\t\\tb'), 'a\\n\\tb');
assert.equal(stripIndent('no indent\\n  child'), 'no indent\\n  child');
assert.equal(stripIndent(''), '');
assert.equal(stripIndent('   \\n  line1\\n  line2'), ' \\nline1\\nline2');
""",
    },
    {
        "split": "train", "repo": "sindresorhus/titleize", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `titleize(string)`: capitalizes the first letter of every word.",
        "oracle_js": """
const titleize = __cand_default;
assert.equal(titleize('hello world'), 'Hello World');
assert.equal(titleize('FOO BAR BAZ'), 'Foo Bar Baz');
assert.equal(titleize('unicorns and rainbows'), 'Unicorns And Rainbows');
assert.equal(titleize(''), '');
assert.throws(() => titleize(42), TypeError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/pretty-bytes", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `prettyBytes(number, options)`: formats byte counts into human-readable strings (SI/IEC/bits/signed).",
        "oracle_js": """
const prettyBytes = __cand_default;
assert.equal(prettyBytes(0), '0 B');
assert.equal(prettyBytes(1337), '1.34 kB');
assert.equal(prettyBytes(1000000), '1 MB');
assert.equal(prettyBytes(-1000), '-1 kB');
assert.equal(prettyBytes(1024, { binary: true }), '1 KiB');
assert.equal(prettyBytes(100, { signed: true }), '+100 B');
assert.throws(() => prettyBytes(NaN), TypeError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/indent-string", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `indentString(string, count, options)`: indents each line in a string.",
        "oracle_js": """
const indentString = __cand_default;
assert.equal(indentString('a\\nb', 2), '  a\\n  b');
assert.equal(indentString('a\\n\\nb', 2), '  a\\n\\n  b');
assert.equal(indentString('a\\n\\nb', 2, { includeEmptyLines: true }), '  a\\n  \\n  b');
assert.equal(indentString('a\\nb', 1, { indent: '>' }), '>a\\n>b');
assert.equal(indentString('abc', 0), 'abc');
assert.throws(() => indentString(123), TypeError);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/fnv1a", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `fnv1a(value, options)`: computes 32/64/128-bit FNV-1a non-cryptographic hashes as BigInt.",
        "oracle_js": """
const fnv1a = __cand_default;
assert.equal(fnv1a(''), 2166136261n);
assert.equal(fnv1a('a'), 3826002220n);
assert.equal(fnv1a('foobar'), 3214735720n);
assert.equal(typeof fnv1a('hello', { size: 64 }), 'bigint');
assert.notEqual(fnv1a('abc'), fnv1a('abd'));
assert.equal(fnv1a(new Uint8Array([97])), 3826002220n);
""",
    },
    {
        "split": "train", "repo": "sindresorhus/to-milliseconds", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `toMilliseconds(timeDescriptor)`: converts a `{days, hours, minutes, seconds, ...}` object into total milliseconds.",
        "oracle_js": """
const toMs = __cand_default;
assert.equal(toMs({ seconds: 2 }), 2000);
assert.equal(toMs({ minutes: 1, seconds: 30 }), 90000);
assert.equal(toMs({ hours: 1 }), 3600000);
assert.equal(toMs({ days: 1, milliseconds: 5 }), 86400005);
assert.equal(toMs({}), 0);
assert.throws(() => toMs({ unknownUnit: 1 }), Error);
""",
    },
    {
        "split": "train", "repo": "jonschlinkert/is-number", "license": "MIT", "file": "index.js", "is_esm": False,
        "hint": "CommonJS `module.exports = function(num)`: returns true if value is a finite number or numeric string.",
        "oracle_js": """
const isNum = __cand_default;
assert.equal(isNum(0), true);
assert.equal(isNum(-42.5), true);
assert.equal(isNum('123'), true);
assert.equal(isNum('  3.14 '), true);
assert.equal(isNum(''), false);
assert.equal(isNum(NaN), false);
assert.equal(isNum(Infinity), false);
assert.equal(isNum(null), false);
assert.equal(isNum({}), false);
""",
    },
    {
        "split": "train", "repo": "jonschlinkert/is-plain-object", "license": "MIT", "file": "is-plain-object.js", "is_esm": True,
        "hint": "Exports `isPlainObject(o)`: returns true if value was created by `{}` or `Object.create(null)`.",
        "oracle_js": """
const { isPlainObject } = __cand_ns;
assert.equal(isPlainObject({}), true);
assert.equal(isPlainObject({ a: 1 }), true);
assert.equal(isPlainObject(Object.create(null)), true);
assert.equal(isPlainObject([]), false);
assert.equal(isPlainObject(null), false);
assert.equal(isPlainObject(new Date()), false);
assert.equal(isPlainObject(/a/), false);
class Foo {}
assert.equal(isPlainObject(new Foo()), false);
""",
    },
    {
        "split": "train", "repo": "jonschlinkert/repeat-string", "license": "MIT", "file": "index.js", "is_esm": False,
        "hint": "CommonJS `module.exports = repeat`: repeats a string `num` times using doubling.",
        "oracle_js": """
const repeat = __cand_default;
assert.equal(repeat('a', 5), 'aaaaa');
assert.equal(repeat('ab', 3), 'ababab');
assert.equal(repeat('x', 0), '');
assert.equal(repeat('x', 1), 'x');
assert.equal(repeat('', 10), '');
assert.throws(() => repeat(123, 2), TypeError);
""",
    },
    {
        "split": "train", "repo": "jonschlinkert/to-regex-range", "license": "MIT", "file": "index.js", "is_esm": False,
        "hint": "CommonJS `module.exports = toRegexRange`: creates a regex source string matching integer ranges.",
        "oracle_js": """
const toRegexRange = __cand_default;
const re1 = new RegExp('^(' + toRegexRange(1, 15) + ')$');
for (let i = 0; i <= 20; i++) assert.equal(re1.test(String(i)), i >= 1 && i <= 15);
const re2 = new RegExp('^(' + toRegexRange(-5, 5) + ')$');
for (let i = -8; i <= 8; i++) assert.equal(re2.test(String(i)), i >= -5 && i <= 5);
assert.equal(toRegexRange(5, 5), '5');
""",
    },
    {
        "split": "train", "repo": "jonschlinkert/kind-of", "license": "MIT", "file": "index.js", "is_esm": False,
        "hint": "CommonJS `module.exports = function kindOf(val)`: returns the precise native JS type name of any value.",
        "oracle_js": """
const kindOf = __cand_default;
assert.equal(kindOf(undefined), 'undefined');
assert.equal(kindOf(null), 'null');
assert.equal(kindOf(true), 'boolean');
assert.equal(kindOf(42), 'number');
assert.equal(kindOf('hi'), 'string');
assert.equal(kindOf([1, 2]), 'array');
assert.equal(kindOf({ a: 1 }), 'object');
assert.equal(kindOf(new Date()), 'date');
assert.equal(kindOf(/abc/), 'regexp');
assert.equal(kindOf(new Map()), 'map');
assert.equal(kindOf(new Set()), 'set');
""",
    },
    {
        "split": "train", "repo": "jonschlinkert/normalize-path", "license": "MIT", "file": "index.js", "is_esm": False,
        "hint": "CommonJS `module.exports = function(path, stripTrailing)`: normalizes Windows backslashes to POSIX forward slashes.",
        "oracle_js": """
const norm = __cand_default;
assert.equal(norm('\\\\foo\\\\bar\\\\baz\\\\'), '/foo/bar/baz');
assert.equal(norm('a\\\\b\\\\c/'), 'a/b/c');
assert.equal(norm('a\\\\b\\\\c/', false), 'a/b/c/');
assert.equal(norm('/'), '/');
assert.equal(norm('C:\\\\Users\\\\dev\\\\'), 'C:/Users/dev');
assert.throws(() => norm(123), TypeError);
""",
    },
    # ======================== EVAL (13 modules, 100% disjoint repos!) ========================
    {
        "split": "eval", "repo": "lukeed/klona", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `klona(x)`: deep clones JS objects, arrays, Dates, RegExps, Maps, Sets, and TypedArrays.",
        "oracle_js": """
const { klona } = __cand_ns;
const src = { a: [1, { b: 2 }], d: new Date(1000), r: /abc/gi, s: new Set([1, 2]), m: new Map([['k', { v: 3 }]]) };
const out = klona(src);
assert.deepEqual(out, src);
assert.notEqual(out, src);
assert.notEqual(out.a[1], src.a[1]);
assert.notEqual(out.d, src.d);
assert.notEqual(out.m.get('k'), src.m.get('k'));
""",
    },
    {
        "split": "eval", "repo": "lukeed/klona", "license": "MIT", "file": "src/lite.js", "is_esm": True,
        "hint": "Exports `klona(x)`: lightweight deep clone for objects, arrays, Dates, and RegExps.",
        "oracle_js": """
const { klona } = __cand_ns;
const src = { a: [1, { b: 2 }], d: new Date(2000), r: /xyz/i };
const out = klona(src);
assert.deepEqual(out, src);
assert.notEqual(out, src);
assert.notEqual(out.a, src.a);
assert.notEqual(out.d, src.d);
assert.equal(klona(null), null);
assert.equal(klona(42), 42);
""",
    },
    {
        "split": "eval", "repo": "lukeed/klona", "license": "MIT", "file": "src/json.js", "is_esm": True,
        "hint": "Exports `klona(val)`: deep clone for JSON-compatible data structures (primitives, arrays, plain objects).",
        "oracle_js": """
const { klona } = __cand_ns;
const src = { a: 1, b: [true, null, 'hi', { nested: [3, 4] }] };
const out = klona(src);
assert.deepEqual(out, src);
assert.notEqual(out, src);
assert.notEqual(out.b[3], src.b[3]);
assert.equal(klona('str'), 'str');
assert.equal(klona(null), null);
""",
    },
    {
        "split": "eval", "repo": "lukeed/klona", "license": "MIT", "file": "src/full.js", "is_esm": True,
        "hint": "Exports `klona(x)`: full deep clone including symbols, non-enumerable descriptors, Maps, Sets, and class instances.",
        "oracle_js": """
const { klona } = __cand_ns;
const sym = Symbol('tag');
const src = { [sym]: 99, a: [1, 2], s: new Set([3]), m: new Map([['x', 1]]) };
Object.defineProperty(src, 'hidden', { value: 'secret', enumerable: false });
const out = klona(src);
assert.equal(out[sym], 99);
assert.equal(out.hidden, 'secret');
assert.deepEqual(out.a, [1, 2]);
assert.notEqual(out.a, src.a);
assert.deepEqual([...out.s], [3]);
""",
    },
    {
        "split": "eval", "repo": "developit/snarkdown", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Default export `parse(md)`: compact Markdown-to-HTML parser supporting headings, bold/italic, code, lists, links, blockquotes.",
        "oracle_js": """
const md = __cand_default;
assert.equal(md('# Hello'), '<h1>Hello</h1>');
assert.equal(md('**bold** and *italic*'), '<strong>bold</strong> and <em>italic</em>');
assert.equal(md('[link](https://example.com)'), '<a href="https://example.com">link</a>');
assert.equal(md('`code`'), '<code>code</code>');
assert.equal(md('> quote').includes('<blockquote>'), true);
assert.equal(md('- item 1\\n- item 2').includes('<ul>'), true);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/camelcase", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `camelCase(input, options)`: converts dash/dot/underscore/space strings to camelCase or PascalCase.",
        "oracle_js": """
const camelCase = __cand_default;
assert.equal(camelCase('foo-bar'), 'fooBar');
assert.equal(camelCase('foo_bar_baz'), 'fooBarBaz');
assert.equal(camelCase('Foo-Bar'), 'fooBar');
assert.equal(camelCase('foo-bar', { pascalCase: true }), 'FooBar');
assert.equal(camelCase(['foo', 'bar']), 'fooBar');
assert.equal(camelCase(''), '');
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/decamelize", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `decamelize(text, options)`: converts camelCase strings into separated lowercase words.",
        "oracle_js": """
const decamelize = __cand_default;
assert.equal(decamelize('unicornRainbow'), 'unicorn_rainbow');
assert.equal(decamelize('unicornRainbow', { separator: '-' }), 'unicorn-rainbow');
assert.equal(decamelize('fooBarBaz'), 'foo_bar_baz');
assert.equal(decamelize('XMLHttpRequest'), 'xml_http_request');
assert.equal(decamelize(''), '');
assert.throws(() => decamelize(123), TypeError);
""",
    },
    {
        "split": "eval", "repo": "lukeed/regexparam", "license": "MIT", "file": "src/index.js", "is_esm": True,
        "hint": "Exports `parse(input, loose)` and `inject(route, values)`: converts Express-style route patterns into RegExp + keys and injects route params.",
        "oracle_js": """
const { parse, inject } = __cand_ns;
const r1 = parse('/users/:id/posts/:slug?');
assert.deepEqual(r1.keys, ['id', 'slug']);
assert.equal(r1.pattern.test('/users/42/posts/hello'), true);
assert.equal(r1.pattern.test('/users/42/posts'), true);
assert.equal(r1.pattern.test('/other'), false);
assert.equal(inject('/users/:id/posts/:slug', { id: 7, slug: 'intro' }), '/users/7/posts/intro');
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/strip-bom", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `stripBom(string)`: strips leading UTF-8 BOM (\\uFEFF) from a string.",
        "oracle_js": """
const stripBom = __cand_default;
assert.equal(stripBom('\\uFEFFhello'), 'hello');
assert.equal(stripBom('hello'), 'hello');
assert.equal(stripBom('hello\\uFEFFworld'), 'hello\\uFEFFworld');
assert.equal(stripBom(''), '');
assert.throws(() => stripBom(123), TypeError);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/escape-goat", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Exports `htmlEscape` and `htmlUnescape` (usable both as functions and tagged template literals).",
        "oracle_js": """
const { htmlEscape, htmlUnescape } = __cand_ns;
assert.equal(htmlEscape('<script>"a" & \\'b\\'</script>'), '&lt;script&gt;&quot;a&quot; &amp; &#39;b&#39;&lt;/script&gt;');
assert.equal(htmlUnescape('&lt;div&gt;a &amp; b&lt;/div&gt;'), '<div>a & b</div>');
assert.equal(htmlUnescape(htmlEscape('<b>"x" & \\'y\\'</b>')), '<b>"x" & \\'y\\'</b>');
assert.equal(htmlEscape`<b>${'<x>'}</b>`, '<b>&lt;x&gt;</b>');
assert.equal(htmlEscape('plain'), 'plain');
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/change-file-extension", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `changeFileExtension(filePath, extension)`: replaces or removes a file path's extension using `node:path`.",
        "oracle_js": """
const changeExt = __cand_default;
assert.equal(changeExt('foo/bar.txt', 'md'), 'foo/bar.md');
assert.equal(changeExt('foo/bar.txt', '.json'), 'foo/bar.json');
assert.equal(changeExt('archive.tar.gz', 'bz2'), 'archive.tar.bz2');
assert.equal(changeExt('README', 'md'), 'README.md');
assert.equal(changeExt('foo/bar.txt', ''), 'foo/bar');
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/is-plain-obj", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `isPlainObject(value)`: returns true only for plain JS objects.",
        "oracle_js": """
const isPlainObj = __cand_default;
assert.equal(isPlainObj({}), true);
assert.equal(isPlainObj({ a: 1 }), true);
assert.equal(isPlainObj(Object.create(null)), true);
assert.equal(isPlainObj([]), false);
assert.equal(isPlainObj(null), false);
assert.equal(isPlainObj(new Date()), false);
assert.equal(isPlainObj(() => {}), false);
""",
    },
    {
        "split": "eval", "repo": "sindresorhus/mimic-function", "license": "MIT", "file": "index.js", "is_esm": True,
        "hint": "Default export `mimicFunction(to, from, options)`: copies name, length, properties, prototype, and toString from `from` onto `to`.",
        "oracle_js": """
const mimic = __cand_default;
function sourceFn(a, b) { return a + b; }
sourceFn.customMeta = 'ok';
const wrapper = (...args) => sourceFn(...args);
const res = mimic(wrapper, sourceFn);
assert.equal(res, wrapper);
assert.equal(wrapper.name, 'sourceFn');
assert.equal(wrapper.customMeta, 'ok');
assert.equal(wrapper(2, 3), 5);
""",
    },
]


def _build_one_js_unminify(spec: dict[str, Any]) -> dict[str, Any] | None:
    repo = spec["repo"]
    rel = spec["file"]
    split = spec["split"]
    is_esm = bool(spec["is_esm"])
    try:
        repo_dir, commit = lib.ensure_oss_repo(repo)
        src_path = repo_dir / rel
        if not src_path.is_file():
            return None
        original_code = src_path.read_text(encoding="utf-8", errors="ignore").strip() + "\n"
        minified_code = lib.minify_js_with_terser(original_code, is_esm=is_esm)
        # Verify BOTH minified and original pass the exact same Node.js semantic oracle!
        min_check = lib.run_js_oracle_suite(minified_code, spec["oracle_js"], is_esm=is_esm)
        if not min_check.get("passed"):
            print(f"[warn] minified oracle failed for {repo}/{rel}: {min_check}", file=sys.stderr)
            return None
        orig_check = lib.run_js_oracle_suite(original_code, spec["oracle_js"], is_esm=is_esm)
        if not orig_check.get("passed"):
            print(f"[warn] original oracle failed for {repo}/{rel}: {orig_check}", file=sys.stderr)
            return None
    except Exception as exc:
        print(f"[warn] js unminify failed {repo}/{rel}: {exc}", file=sys.stderr)
        return None

    slug = re.sub(r"[^a-z0-9]+", "_", f"{repo.split('/')[-1]}_{Path(rel).stem}").strip("_")
    fmt_label = "ES module (`export`)" if is_esm else "CommonJS module (`module.exports`)"
    user_text = (
        f"Un-minify the following terser-minified {fmt_label} into clean, readable, properly indented JavaScript "
        f"with descriptive identifier names while preserving 100% identical runtime behavior.\n\n"
        f"Module contract: {spec['hint']}\n\n"
        f"```js\n{minified_code}\n```"
    )
    verifier = {
        "kind": "js_unminify_oracle",
        "is_esm": is_esm,
        "min_lines": min(6, max(4, len(original_code.splitlines()) // 2)),
        "oracle_js": spec["oracle_js"].strip(),
        "minified_oracle_passed": True,
        "minified_bytes": len(minified_code),
        "original_bytes": len(original_code),
    }
    return lib.make_multimodal_row(
        row_id=f"w23_unminify_js_{split}_{slug}",
        split=split,
        family="unminify",
        track="unminify-js",
        task_type="js_unminify",
        oss_repo=repo,
        oss_license=spec["license"],
        oss_file=rel,
        oss_commit=commit,
        image_paths=[],
        system_prompt=SYSTEM_UNMINIFY_JS,
        user_text=user_text,
        assistant_output=original_code,
        verifier=verifier,
        extra_meta={"compression_ratio": round(len(minified_code) / max(len(original_code), 1), 3)},
    )


# ---------------------------------------------------------------------------
# HTML + CSS Un-Minification (from strictly disjoint Train vs Eval HTML repos)
# ---------------------------------------------------------------------------

def minify_html_css(html: str) -> str:
    """Deterministically minify an HTML+CSS document to a single compact line without altering DOM or CSS semantics."""
    s = re.sub(r"<!--.*?-->", "", html, flags=re.S)
    # Minify inside <style>...</style>
    def _min_style(m: re.Match[str]) -> str:
        css = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
        css = re.sub(r"\s+", " ", css)
        css = re.sub(r"\s*([{}:;,>~])\s*", r"\1", css)
        css = css.replace(";}", "}")
        return f"<style>{css.strip()}</style>"

    s = re.sub(r"<style\b[^>]*>(.*?)</style>", _min_style, s, flags=re.S | re.I)
    # Collapse inter-tag whitespace (keeping single spaces around inline text)
    s = re.sub(r">\s+<", "><", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _build_one_html_unminify(comp: dict[str, Any]) -> dict[str, Any] | None:
    split = comp["split"]
    full_html = comp["full_html"]
    minified = minify_html_css(full_html)
    if len(minified.splitlines()) > 2 or len(full_html.splitlines()) < 10:
        return None
    ref_png = lib.assets_dir_for(split, "html") / f"{comp['comp_id']}.png"
    if not ref_png.is_file():
        try:
            lib.render_html_to_png(full_html, ref_png, width=512, height=384)
        except Exception:
            return None
    # Verify minified HTML renders visually identically (SSIM >= 0.995) to full_html
    min_png = lib.assets_dir_for(split, "unminify_tmp") / f"{comp['comp_id']}_min.png"
    try:
        lib.render_html_to_png(minified, min_png, width=512, height=384)
        min_ssim = lib.compute_ssim(min_png, ref_png)
        min_png.unlink(missing_ok=True)
        if min_ssim < 0.995:
            return None
    except Exception:
        return None

    rel_png = lib.repo_rel(ref_png)
    user_text = (
        "Un-minify and cleanly format the following single-line HTML+CSS document into readable, "
        "properly indented multi-line HTML5 and CSS with identical visual rendering (shown in the screenshot).\n\n"
        f"```html\n{minified}\n```"
    )
    verifier = {
        "kind": "html_css_unminify",
        "ref_png": rel_png,
        "width": 512,
        "height": 384,
        "ref_visible_text": comp["visible_text"],
        "min_lines": 10,
        "minified_vs_ref_ssim": round(min_ssim, 6),
    }
    return lib.make_multimodal_row(
        row_id=f"w23_unminify_html_{split}_{comp['comp_id']}",
        split=split,
        family="unminify",
        track="unminify-html-css",
        task_type="html_css_unminify",
        oss_repo=comp["repo"],
        oss_license=comp["license"],
        oss_file=comp["oss_file"],
        oss_commit=comp["commit"],
        image_paths=[rel_png],
        system_prompt=SYSTEM_UNMINIFY_HTML,
        user_text=user_text,
        assistant_output=full_html,
        verifier=verifier,
        extra_meta={"minified_bytes": len(minified), "formatted_bytes": len(full_html)},
    )


def build_unminify(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    js_results = lib.run_parallel(_build_one_js_unminify, JS_SPECS, max_workers=max_workers)
    train_rows = [r for r in js_results if r is not None and r["split"] == "train"]
    eval_rows = [r for r in js_results if r is not None and r["split"] == "eval"]

    train_comps, eval_comps = h2i.harvest_oss_html_components()
    html_train = h2i._balanced_take(
        lib.run_parallel(_build_one_html_unminify, train_comps, max_workers=max_workers), 16
    )
    html_eval = h2i._balanced_take(
        lib.run_parallel(_build_one_html_unminify, eval_comps, max_workers=max_workers), 6
    )
    # Remove empty temporary scratch folder if present
    for sp in ("train", "eval"):
        tmp_d = lib.assets_dir_for(sp, "unminify_tmp")
        if tmp_d.is_dir() and not any(tmp_d.iterdir()):
            tmp_d.rmdir()

    train_rows.extend(html_train)
    eval_rows.extend(html_eval)
    train_rows = lib.self_verify_rows(train_rows, max_workers=max_workers)
    eval_rows = lib.self_verify_rows(eval_rows, max_workers=max_workers)
    return train_rows, eval_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wave 23 Part 3: Semantically Verified Un-Minification.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    train_rows, eval_rows = build_unminify(max_workers=args.workers)
    lib.save_jsonl(lib.TRAIN_OUT_DIR / "part3_unminify.jsonl", train_rows)
    lib.save_jsonl(lib.EVAL_OUT_DIR / "part3_unminify.jsonl", eval_rows)
    from collections import Counter
    tc = Counter(r["track"] for r in train_rows)
    ec = Counter(r["track"] for r in eval_rows)
    tp = sum(1 for r in train_rows if r["verifier"]["self_check_passed"])
    ep = sum(1 for r in eval_rows if r["verifier"]["self_check_passed"])
    print(f"[part3 unminify] train={len(train_rows)} (pass={tp}/{len(train_rows)}) {dict(tc)}")
    print(f"[part3 unminify] eval={len(eval_rows)} (pass={ep}/{len(eval_rows)}) {dict(ec)}")


if __name__ == "__main__":
    main()
