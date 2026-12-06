"""Track 1 (Part A): hard_multifile_vm_interp — Train tasks 1–6.

1. norvig/pytudes lis.py (Python -> multi-file JS Scheme interpreter with closures & recursion)
2. maryrosecook/littlelisp (JS -> multi-file Python Lisp interpreter with lexical scopes & lambdas)
3. kokke/tiny-regex-c (C -> multi-file Go regex bytecode compiler & VM)
4. fabianishere/brainfuck (C -> multi-file Go Brainfuck IR compiler & VM)
5. eliben/code-for-blog 2018/unif (Python -> multi-file JS first-order unification engine)
6. eliben/code-for-blog 2018/type-inference (Python -> multi-file JS Hindley-Milner type inference engine)
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .common import ensure_oss_repo, find_license_file, make_json_cli_case


def _task_norvig_lispy_py_to_js() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("norvig-pytudes", "https://github.com/norvig/pytudes.git")
    _, lic_text = find_license_file(repo_dir)
    lis_py = (repo_dir / "py/lis.py").read_text(encoding="utf-8")

    # Run untouched upstream norvig/lis.py as native oracle
    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
import json, sys
sys.path.insert(0, {str(repo_dir / 'py')!r})
import lis
req = json.loads(sys.stdin.read())
env = lis.standard_env()
out = []
for expr in req["expressions"]:
    try:
        v = lis.eval(lis.parse(expr), env)
        if v is None:
            out.append({{"ok": True, "value": None}})
        elif isinstance(v, (bool, int, float, str, list)):
            out.append({{"ok": True, "value": v}})
        else:
            out.append({{"ok": True, "value": lis.schemestr(v)}})
    except Exception as e:
        out.append({{"ok": False, "error": type(e).__name__}})
print(json.dumps({{"results": out}}))
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["python3", "-BS", "-c", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"expressions": [
            "(define r 10)",
            "(* 3 (* r r))",
            "(define make-adder (lambda (x) (lambda (y) (+ x y))))",
            "(define add5 (make-adder 5))",
            "(add5 37)",
            "(define fact (lambda (n) (if (<= n 1) 1 (* n (fact (- n 1))))))",
            "(fact 6)",
        ]},
        {"expressions": [
            "(define lst (list 1 2 3 4))",
            "(car (cdr lst))",
            "(cons 0 lst)",
            "(length lst)",
            "(map (lambda (x) (* x x)) lst)",
            "(begin (define a 4) (define b (+ a 6)) (* a b))",
        ]},
    ]
    priv_payloads = [
        {"expressions": [
            "(define fib (lambda (n) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2))))))",
            "(fib 10)",
            "(define compose (lambda (f g) (lambda (x) (f (g x)))))",
            "(define inc (lambda (x) (+ x 1)))",
            "(define dbl (lambda (x) (* x 2)))",
            "((compose inc dbl) 9)",
            "((compose dbl inc) 9)",
            "(quote (a b (c 1 2)))",
        ]},
        {"expressions": [
            "(define make-linear (lambda (m b) (lambda (x) (+ (* m x) b))))",
            "(define f1 (make-linear 3 7))",
            "(f1 5)",
            "(map f1 (list 0 1 2 3))",
            "(apply + (list 10 20))",
            "(equal? (list 1 2) (cons 1 (list 2)))",
            "(not (= 3 4))",
            "(null? (quote ()))",
            "(number? 42)",
            "(symbol? (quote foo))",
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_js = """'use strict';
function tokenize(s) {
  return s.replace(/\\(/g, ' ( ').replace(/\\)/g, ' ) ').trim().split(/\\s+/).filter(Boolean);
}
module.exports = { tokenize };
"""
    parser_js = """'use strict';
const { tokenize } = require('./lexer.js');

function atom(token) {
  if (/^[+-]?\\d+$/.test(token)) return parseInt(token, 10);
  if (/^[+-]?(?:\\d+\\.\\d*|\\.\\d+)(?:[eE][+-]?\\d+)?$/.test(token)) return parseFloat(token);
  return { sym: token };
}

function readFromTokens(tokens) {
  if (tokens.length === 0) throw new SyntaxError('unexpected EOF');
  const token = tokens.shift();
  if (token === '(') {
    const L = [];
    while (tokens.length > 0 && tokens[0] !== ')') {
      L.push(readFromTokens(tokens));
    }
    if (tokens.length === 0) throw new SyntaxError('unexpected EOF');
    tokens.shift();
    return L;
  } else if (token === ')') {
    throw new SyntaxError('unexpected )');
  } else {
    return atom(token);
  }
}

function parse(program) {
  return readFromTokens(tokenize(program));
}

module.exports = { parse };
"""
    env_js = """'use strict';

class Env {
  constructor(parms = [], args = [], outer = null) {
    this.map = Object.create(null);
    this.outer = outer;
    for (let i = 0; i < parms.length; i++) {
      this.map[parms[i]] = args[i];
    }
  }
  find(name) {
    if (Object.prototype.hasOwnProperty.call(this.map, name)) return this;
    if (this.outer) return this.outer.find(name);
    throw new ReferenceError(`Unbound symbol: ${name}`);
  }
  get(name) {
    return this.find(name).map[name];
  }
  define(name, val) {
    this.map[name] = val;
  }
  set(name, val) {
    this.find(name).map[name] = val;
  }
}

function deepEqual(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((v, i) => deepEqual(v, b[i]));
  }
  if (a && b && typeof a === 'object' && typeof b === 'object' && 'sym' in a && 'sym' in b) {
    return a.sym === b.sym;
  }
  return false;
}

function standardEnv() {
  const e = new Env();
  const defs = {
    '+': (a, b) => a + b,
    '-': (a, b) => a - b,
    '*': (a, b) => a * b,
    '/': (a, b) => a / b,
    '>': (a, b) => a > b,
    '<': (a, b) => a < b,
    '>=': (a, b) => a >= b,
    '<=': (a, b) => a <= b,
    '=': (a, b) => a === b,
    'abs': Math.abs,
    'append': (a, b) => a.concat(b),
    'apply': (proc, args) => proc(...args),
    'begin': (...x) => x[x.length - 1],
    'car': (x) => x[0],
    'cdr': (x) => x.slice(1),
    'cons': (x, y) => [x].concat(y),
    'eq?': (a, b) => a === b,
    'equal?': deepEqual,
    'length': (x) => x.length,
    'list': (...x) => x,
    'list?': (x) => Array.isArray(x),
    'map': (fn, arr) => arr.map((v) => fn(v)),
    'max': Math.max,
    'min': Math.min,
    'not': (x) => !x,
    'null?': (x) => Array.isArray(x) && x.length === 0,
    'number?': (x) => typeof x === 'number',
    'procedure?': (x) => typeof x === 'function',
    'round': Math.round,
    'symbol?': (x) => Boolean(x && typeof x === 'object' && 'sym' in x),
    'sqrt': Math.sqrt,
    'pi': Math.PI,
  };
  for (const [k, v] of Object.entries(defs)) e.define(k, v);
  return e;
}

module.exports = { Env, standardEnv };
"""
    eval_js = """'use strict';
const { Env } = require('./env.js');

function isSym(x, name) {
  return Boolean(x && typeof x === 'object' && 'sym' in x && (name === undefined || x.sym === name));
}

function evalExpr(x, env) {
  if (isSym(x)) {
    return env.get(x.sym);
  }
  if (!Array.isArray(x)) {
    return x;
  }
  const op = x[0];
  if (isSym(op, 'quote')) {
    return x[1];
  }
  if (isSym(op, 'if')) {
    const [, test, conseq, alt] = x;
    const cond = evalExpr(test, env);
    const truthy = Array.isArray(cond) ? cond.length > 0 : Boolean(cond);
    return evalExpr(truthy ? conseq : alt, env);
  }
  if (isSym(op, 'define')) {
    const [, sym, exp] = x;
    env.define(sym.sym, evalExpr(exp, env));
    return null;
  }
  if (isSym(op, 'set!')) {
    const [, sym, exp] = x;
    env.set(sym.sym, evalExpr(exp, env));
    return null;
  }
  if (isSym(op, 'lambda')) {
    const [, parms, body] = x;
    const parmNames = parms.map((p) => p.sym);
    return function (...args) {
      return evalExpr(body, new Env(parmNames, args, env));
    };
  }
  const proc = evalExpr(op, env);
  const args = x.slice(1).map((a) => evalExpr(a, env));
  return proc(...args);
}

function toJsonVal(v) {
  if (v === undefined || v === null) return null;
  if (Array.isArray(v)) return v.map(toJsonVal);
  if (typeof v === 'object' && 'sym' in v) return v.sym;
  return v;
}

module.exports = { evalExpr, toJsonVal };
"""
    cli_js = """'use strict';
const fs = require('node:fs');
const { parse } = require('./parser.js');
const { standardEnv } = require('./env.js');
const { evalExpr, toJsonVal } = require('./eval.js');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const env = standardEnv();
const results = req.expressions.map((src) => {
  try {
    const v = evalExpr(parse(src), env);
    return { ok: true, value: toJsonVal(v) };
  } catch (e) {
    return { ok: false, error: e.name || 'Error' };
  }
});
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""

    task_id = "stage6/vm-interp/norvig-lispy-py-to-js"
    workspace_files = {"lis.py": lis_py, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-py-to-js",
        "lineage": "norvig-lispy",
        "source_language": "python",
        "language": "javascript",
        "source_entry": "lis.py",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port Peter Norvig's real-OSS Python Scheme interpreter (`src://lis.py`) into a clean "
            "5-file CommonJS JavaScript implementation in dst:// (`lexer.js`, `parser.js`, `env.js`, "
            "`eval.js`, `cli.js`), preserving lexical closures (`lambda`), mutable lexical environments "
            "(`define`, `set!`), recursion, `quote`, `if`, `begin`, `apply`, `map`, list primitives, "
            "and standard numeric/boolean predicates.\n"
            "CLI contract: read JSON `{\"expressions\":[\"...\",...]}` from stdin, evaluate each expression "
            "sequentially in one shared standard environment, and emit JSON "
            "`{\"results\":[{\"ok\":true,\"value\":...},...]}` on stdout (`define`/`set!` return `null`; "
            "quoted symbols serialize as strings). Copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "cli.js", "env.js", "eval.js", "lexer.js", "parser.js"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "javascript",
                "entry": "cli.js",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("lexer.js", lexer_js), ("parser.js", parser_js), ("env.js", env_js), ("eval.js", eval_js), ("cli.js", cli_js)],
        "edit_thinking": "Port Norvig's lis.py Scheme interpreter into modular CommonJS files (lexer, parser, lexical Env with set!/define, evalExpr, cli) and copy src://LICENSE.",
        "submit_text": "Submit the verified 5-file JavaScript port of Norvig's Scheme interpreter.",
        "mechanistic_trace": "Ported norvig/pytudes lis.py to 5-file CommonJS Scheme interpreter verified against native Python oracle across closures, recursion, and mutable environments.",
    }
    neg_spec = {
        "edits": [("lexer.js", lexer_js), ("parser.js", parser_js), ("env.js", env_js), ("eval.js", "module.exports = { evalExpr: () => 0, toJsonVal: (v) => v };\n"), ("cli.js", cli_js)],
        "submit_text": "Submit negative control (stubbed evaluator).",
    }
    return row, ref_spec, neg_spec


def _task_littlelisp_js_to_py() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("littlelisp", "https://github.com/maryrosecook/littlelisp.git")
    _, lic_text = find_license_file(repo_dir)
    ll_js = (repo_dir / "littlelisp.js").read_text(encoding="utf-8")

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const ll = require({str(repo_dir / 'littlelisp.js')!r}).littleLisp;
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.expressions.map(src => ll.interpret(ll.parse(src)));
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"expressions": [
            "1",
            '"hello"',
            "(1 2 3)",
            "(first (10 20 30))",
            "(rest (10 20 30))",
            "(let ((x 1) (y 2)) (x y))",
            "((lambda (x) x) 42)",
        ]},
    ]
    priv_payloads = [
        {"expressions": [
            "(let ((x 5)) (let ((y 10)) (x y)))",
            "(let ((a 1)) ((lambda (b) (a b)) 2))",
            "(((lambda (x) (lambda (y) (x y))) 7) 8)",
            "(first (rest (rest (1 2 3 4))))",
            '(if 1 "yes" "no")',
            '(if 0 "yes" "no")',
            '(let ((pick (lambda (xs) (first (rest xs))))) (pick ("a" "b" "c")))',
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    parser_py = r'''import re

def tokenize(text):
    parts = text.split('"')
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 0:
            s = part.replace("(", " ( ").replace(")", " ) ")
            out.extend(tok for tok in s.split() if tok)
        else:
            out.append('"' + part + '"')
    return out

def categorize(tok):
    if tok.startswith('"') and tok.endswith('"'):
        return {"type": "literal", "value": tok[1:-1]}
    try:
        if "." in tok:
            return {"type": "literal", "value": float(tok)}
        return {"type": "literal", "value": int(tok)}
    except ValueError:
        return {"type": "identifier", "value": tok}

def parenthesize(tokens, lst=None):
    if lst is None:
        return parenthesize(tokens, [])
    if not tokens:
        return lst.pop()
    tok = tokens.pop(0)
    if tok == "(":
        lst.append(parenthesize(tokens, []))
        return parenthesize(tokens, lst)
    if tok == ")":
        return lst
    lst.append(categorize(tok))
    return parenthesize(tokens, lst)

def parse(text):
    return parenthesize(tokenize(text))
'''
    env_py = r'''class Context:
    def __init__(self, scope, parent=None):
        self.scope = dict(scope)
        self.parent = parent

    def get(self, identifier):
        if identifier in self.scope:
            return self.scope[identifier]
        if self.parent is not None:
            return self.parent.get(identifier)
        return None

LIBRARY = {
    "first": lambda x: x[0],
    "rest": lambda x: x[1:],
    "print": lambda x: x,
}
'''
    eval_py = r'''from env import Context, LIBRARY

def interpret_list(expr, context):
    if len(expr) > 0 and isinstance(expr[0], dict) and expr[0].get("value") in SPECIAL:
        return SPECIAL[expr[0]["value"]](expr, context)
    items = [interpret(x, context) for x in expr]
    if items and callable(items[0]):
        return items[0](*items[1:])
    return items

def _sp_let(expr, context):
    scope = {}
    for binding in expr[1]:
        scope[binding[0]["value"]] = interpret(binding[1], context)
    return interpret(expr[2], Context(scope, context))

def _sp_lambda(expr, context):
    params = [p["value"] for p in expr[1]]
    body = expr[2]
    def _fn(*args):
        scope = {p: (args[i] if i < len(args) else None) for i, p in enumerate(params)}
        return interpret(body, Context(scope, context))
    return _fn

def _sp_if(expr, context):
    return interpret(expr[2], context) if interpret(expr[1], context) else interpret(expr[3], context)

SPECIAL = {"let": _sp_let, "lambda": _sp_lambda, "if": _sp_if}

def interpret(expr, context=None):
    if context is None:
        return interpret(expr, Context(LIBRARY))
    if isinstance(expr, list):
        return interpret_list(expr, context)
    if expr["type"] == "identifier":
        return context.get(expr["value"])
    return expr["value"]
'''
    cli_py = r'''import json, sys
from parser import parse
from eval import interpret

req = json.loads(sys.stdin.read())
results = [interpret(parse(src)) for src in req["expressions"]]
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''

    task_id = "stage6/vm-interp/littlelisp-js-to-py"
    workspace_files = {"littlelisp.js": ll_js, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-js-to-py",
        "lineage": "littlelisp",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "littlelisp.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port Mary Rose Cook's real-OSS JavaScript `littlelisp` interpreter (`src://littlelisp.js`) "
            "into a 4-file Python implementation in dst:// (`parser.py`, `env.py`, `eval.py`, `cli.py`), "
            "preserving string/number/identifier parsing, lexical `Context` chains, `let`, `lambda` closures, "
            "`if`, and list/library evaluation.\n"
            "CLI contract: read JSON `{\"expressions\":[\"...\",...]}` from stdin and emit JSON "
            "`{\"results\":[...]}` on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE` via `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "cli.py", "env.py", "eval.py", "parser.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "cli.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("parser.py", parser_py), ("env.py", env_py), ("eval.py", eval_py), ("cli.py", cli_py)],
        "edit_thinking": "Port littlelisp.js into modular Python (parser.py, env.py, eval.py, cli.py) preserving lexical Context closures and special forms, and copy src://LICENSE.",
        "submit_text": "Submit the verified 4-file Python port of littlelisp.",
        "mechanistic_trace": "Ported maryrosecook/littlelisp from JS to 4-file Python interpreter verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("parser.py", parser_py), ("env.py", env_py), ("eval.py", "def interpret(expr, context=None): return None\n"), ("cli.py", cli_py)],
        "submit_text": "Submit negative control (broken evaluator).",
    }
    return row, ref_spec, neg_spec


def _task_tiny_regex_c_to_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("tiny-regex-c", "https://github.com/kokke/tiny-regex-c.git")
    _, lic_text = find_license_file(repo_dir)
    re_h = (repo_dir / "re.h").read_text(encoding="utf-8")
    re_c = (repo_dir / "re.c").read_text(encoding="utf-8")

    # Build native C oracle from untouched re.c + thin JSON driver
    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        driver_c = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "re.h"

int main(void) {
    char pat[1024], text[4096];
    int first = 1;
    printf("{\"results\":[");
    while (fgets(pat, sizeof(pat), stdin) && fgets(text, sizeof(text), stdin)) {
        size_t lp = strlen(pat); if (lp && pat[lp-1] == '\n') pat[lp-1] = '\0';
        size_t lt = strlen(text); if (lt && text[lt-1] == '\n') text[lt-1] = '\0';
        int mlen = 0;
        re_t prog = re_compile(pat);
        int idx = re_matchp(prog, text, &mlen);
        if (!first) printf(",");
        first = 0;
        printf("{\"index\":%d,\"length\":%d}", idx, idx >= 0 ? mlen : -1);
    }
    printf("]}\n");
    return 0;
}
'''
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_re_c_") as td:
            drv = Path(td) / "drv.c"
            exe = Path(td) / "drv"
            drv.write_text(driver_c, encoding="utf-8")
            subprocess.run(["gcc", "-O2", str(drv), str(repo_dir / "re.c"), "-I", str(repo_dir), "-o", str(exe)], check=True)
            for p in payloads:
                lines = "".join(f"{c['pattern']}\n{c['text']}\n" for c in p["cases"])
                r = subprocess.run([str(exe)], input=lines, text=True, capture_output=True, check=True)
                outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"cases": [
            {"pattern": "^hello\\s+\\w+$", "text": "hello   world42"},
            {"pattern": "^hello\\s+\\w+$", "text": "hi world"},
            {"pattern": "\\d+\\.\\d+", "text": "pi is 3.14159 approx"},
            {"pattern": "[a-f0-9]+", "text": "xyz 0deadbeef!"},
        ]},
    ]
    priv_payloads = [
        {"cases": [
            {"pattern": "a.*b", "text": "xx a123b456b yy"},
            {"pattern": "a[0-9]+b", "text": "xx a123b456b yy"},
            {"pattern": "colou?r", "text": "british colour"},
            {"pattern": "colou?r", "text": "american color"},
            {"pattern": "[A-Z][a-z]+", "text": "123 Hello World"},
            {"pattern": "\\D+\\d+", "text": "abc99"},
            {"pattern": "^\\S+$", "text": "no_spaces"},
            {"pattern": "^\\S+$", "text": "has space"},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    go_mod = "module tinyregex\n\ngo 1.22\n"
    bytecode_go = r'''package main

type Op uint8

const (
	OpUnused Op = iota
	OpDot
	OpBegin
	OpEnd
	OpQuestion
	OpStar
	OpPlus
	OpChar
	OpCharClass
	OpInvCharClass
	OpDigit
	OpNotDigit
	OpAlpha
	OpNotAlpha
	OpWhitespace
	OpNotWhitespace
	OpLazyStar
	OpLazyPlus
)

type Instr struct {
	Op   Op
	Ch   byte
	Ccl  []byte
}
'''
    compiler_go = r'''package main

func compileRegex(pattern string) []Instr {
	var code []Instr
	n := len(pattern)
	for i := 0; i < n; i++ {
		c := pattern[i]
		switch c {
		case '^':
			code = append(code, Instr{Op: OpBegin})
		case '$':
			code = append(code, Instr{Op: OpEnd})
		case '.':
			code = append(code, Instr{Op: OpDot})
		case '*':
			if i+1 < n && pattern[i+1] == '?' {
				code = append(code, Instr{Op: OpLazyStar})
				i++
			} else {
				code = append(code, Instr{Op: OpStar})
			}
		case '+':
			if i+1 < n && pattern[i+1] == '?' {
				code = append(code, Instr{Op: OpLazyPlus})
				i++
			} else {
				code = append(code, Instr{Op: OpPlus})
			}
		case '?':
			code = append(code, Instr{Op: OpQuestion})
		case '\\':
			if i+1 < n {
				i++
				switch pattern[i] {
				case 'd':
					code = append(code, Instr{Op: OpDigit})
				case 'D':
					code = append(code, Instr{Op: OpNotDigit})
				case 'w':
					code = append(code, Instr{Op: OpAlpha})
				case 'W':
					code = append(code, Instr{Op: OpNotAlpha})
				case 's':
					code = append(code, Instr{Op: OpWhitespace})
				case 'S':
					code = append(code, Instr{Op: OpNotWhitespace})
				default:
					code = append(code, Instr{Op: OpChar, Ch: pattern[i]})
				}
			}
		case '[':
			inv := false
			if i+1 < n && pattern[i+1] == '^' {
				inv = true
				i++
			}
			var buf []byte
			for i+1 < n && pattern[i+1] != ']' {
				i++
				buf = append(buf, pattern[i])
			}
			if i+1 < n && pattern[i+1] == ']' {
				i++
			}
			op := OpCharClass
			if inv {
				op = OpInvCharClass
			}
			code = append(code, Instr{Op: op, Ccl: buf})
		default:
			code = append(code, Instr{Op: OpChar, Ch: c})
		}
	}
	code = append(code, Instr{Op: OpUnused})
	return code
}
'''
    vm_go = r'''package main

func isDigit(c byte) bool { return c >= '0' && c <= '9' }
func isAlphaNum(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || isDigit(c) || c == '_'
}
func isSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'
}

func matchCharClass(c byte, ccl []byte) bool {
	for i := 0; i < len(ccl); i++ {
		if ccl[i] == '\\' && i+1 < len(ccl) {
			i++
			switch ccl[i] {
			case 'd':
				if isDigit(c) { return true }
			case 'D':
				if !isDigit(c) { return true }
			case 'w':
				if isAlphaNum(c) { return true }
			case 'W':
				if !isAlphaNum(c) { return true }
			case 's':
				if isSpace(c) { return true }
			case 'S':
				if !isSpace(c) { return true }
			default:
				if c == ccl[i] { return true }
			}
		} else if i+2 < len(ccl) && ccl[i+1] == '-' {
			if c >= ccl[i] && c <= ccl[i+2] {
				return true
			}
			i += 2
		} else if c == ccl[i] {
			return true
		}
	}
	return false
}

func matchOne(ins Instr, c byte) bool {
	switch ins.Op {
	case OpDot:
		return true
	case OpCharClass:
		return matchCharClass(c, ins.Ccl)
	case OpInvCharClass:
		return !matchCharClass(c, ins.Ccl)
	case OpDigit:
		return isDigit(c)
	case OpNotDigit:
		return !isDigit(c)
	case OpAlpha:
		return isAlphaNum(c)
	case OpNotAlpha:
		return !isAlphaNum(c)
	case OpWhitespace:
		return isSpace(c)
	case OpNotWhitespace:
		return !isSpace(c)
	default:
		return ins.Ch == c
	}
}

func matchPattern(code []Instr, pi int, text string, ti int) (int, bool) {
	for {
		op := code[pi].Op
		if op == OpUnused {
			return ti, true
		}
		if op == OpEnd && code[pi+1].Op == OpUnused {
			return ti, ti == len(text)
		}
		nextOp := code[pi+1].Op
		switch nextOp {
		case OpQuestion:
			if ti < len(text) && matchOne(code[pi], text[ti]) {
				if end, ok := matchPattern(code, pi+2, text, ti+1); ok {
					return end, true
				}
			}
			pi += 2
			continue
		case OpStar:
			return matchStar(code[pi], code, pi+2, text, ti, false)
		case OpLazyStar:
			return matchStar(code[pi], code, pi+2, text, ti, true)
		case OpPlus:
			if ti < len(text) && matchOne(code[pi], text[ti]) {
				return matchStar(code[pi], code, pi+2, text, ti+1, false)
			}
			return 0, false
		case OpLazyPlus:
			if ti < len(text) && matchOne(code[pi], text[ti]) {
				return matchStar(code[pi], code, pi+2, text, ti+1, true)
			}
			return 0, false
		}
		if ti < len(text) && matchOne(code[pi], text[ti]) {
			pi++
			ti++
			continue
		}
		return 0, false
	}
}

func matchStar(p Instr, code []Instr, nextPi int, text string, ti int, lazy bool) (int, bool) {
	if lazy {
		for {
			if end, ok := matchPattern(code, nextPi, text, ti); ok {
				return end, true
			}
			if ti >= len(text) || !matchOne(p, text[ti]) {
				return 0, false
			}
			ti++
		}
	}
	maxTi := ti
	for maxTi < len(text) && matchOne(p, text[maxTi]) {
		maxTi++
	}
	for cur := maxTi; cur >= ti; cur-- {
		if end, ok := matchPattern(code, nextPi, text, cur); ok {
			return end, true
		}
	}
	return 0, false
}

func runVM(code []Instr, text string) (int, int) {
	if len(code) > 0 && code[0].Op == OpBegin {
		if end, ok := matchPattern(code, 1, text, 0); ok {
			return 0, end
		}
		return -1, -1
	}
	for pos := 0; pos <= len(text); pos++ {
		if end, ok := matchPattern(code, 0, text, pos); ok {
			return pos, end - pos
		}
	}
	return -1, -1
}
'''
    main_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
)

type Case struct {
	Pattern string `json:"pattern"`
	Text    string `json:"text"`
}
type Req struct {
	Cases []Case `json:"cases"`
}
type Res struct {
	Index  int `json:"index"`
	Length int `json:"length"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	out := make([]Res, 0, len(req.Cases))
	for _, c := range req.Cases {
		code := compileRegex(c.Pattern)
		idx, mlen := runVM(code, c.Text)
		out = append(out, Res{Index: idx, Length: mlen})
	}
	enc := json.NewEncoder(os.Stdout)
	_ = enc.Encode(map[string]any{"results": out})
}
'''

    task_id = "stage6/vm-interp/tiny-regex-c-to-go"
    workspace_files = {"re.h": re_h, "re.c": re_c, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-c-to-go",
        "lineage": "tiny-regex-c",
        "source_language": "c",
        "language": "go",
        "source_entry": "re.c",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `kokke/tiny-regex-c` (`src://re.h`, `src://re.c`) — a real-OSS C regex bytecode "
            "compiler and backtracking VM — into a statically compiled 4-file Go implementation in dst:// "
            "(`go.mod`, `bytecode.go`, `compiler.go`, `vm.go`, `main.go`) without using Go's `regexp` stdlib.\n"
            "CLI contract: read JSON `{\"cases\":[{\"pattern\":\"...\",\"text\":\"...\"},...]}` from stdin "
            "and emit JSON `{\"results\":[{\"index\":i,\"length\":n},...]}` on stdout (where no-match returns "
            "`{\"index\":-1,\"length\":-1}`). Copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "bytecode.go", "compiler.go", "go.mod", "main.go", "vm.go"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "go",
                "entry": "main.go",
                "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("go.mod", go_mod), ("bytecode.go", bytecode_go), ("compiler.go", compiler_go), ("vm.go", vm_go), ("main.go", main_go)],
        "edit_thinking": "Port kokke/tiny-regex-c's regex bytecode compiler and backtracking VM into modular Go (bytecode.go, compiler.go, vm.go, main.go) and copy src://LICENSE.",
        "submit_text": "Submit the verified multi-file Go regex bytecode compiler and VM.",
        "mechanistic_trace": "Ported kokke/tiny-regex-c from C to 4-file Go bytecode VM verified against native C oracle.",
    }
    neg_spec = {
        "edits": [("go.mod", go_mod), ("bytecode.go", bytecode_go), ("compiler.go", compiler_go), ("vm.go", "package main\nfunc runVM(code []Instr, text string) (int, int) { return -1, -1 }\n"), ("main.go", main_go)],
        "submit_text": "Submit negative control (broken regex VM).",
    }
    return row, ref_spec, neg_spec


def _task_bf_ir_vm_c_to_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("bf-compiler-c", "https://github.com/fabianishere/brainfuck.git")
    _, lic_text = find_license_file(repo_dir)
    bf_h = (repo_dir / "include/brainfuck.h").read_text(encoding="utf-8")
    bf_c = (repo_dir / "src/brainfuck.c").read_text(encoding="utf-8")

    # Execute untouched upstream C Brainfuck IR VM as native oracle
    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        driver_c = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "brainfuck.h"

static char out_buf[65536];
static size_t out_len = 0;
static const char *in_ptr = NULL;

static char my_getc(void) {
    if (!in_ptr || *in_ptr == '\0') return 0;
    return *in_ptr++;
}
static int my_putc(int c) {
    if (out_len + 1 < sizeof(out_buf)) out_buf[out_len++] = (char)c;
    return c;
}

int main(void) {
    char prog[16384], inp[4096];
    int first = 1;
    printf("{\"results\":[");
    while (fgets(prog, sizeof(prog), stdin) && fgets(inp, sizeof(inp), stdin)) {
        size_t lp = strlen(prog); if (lp && prog[lp-1] == '\n') prog[lp-1] = '\0';
        size_t li = strlen(inp); if (li && inp[li-1] == '\n') inp[li-1] = '\0';
        out_len = 0;
        in_ptr = inp;
        BrainfuckState *state = brainfuck_state();
        BrainfuckExecutionContext *ctx = brainfuck_context(BRAINFUCK_TAPE_SIZE);
        ctx->input_handler = my_getc;
        ctx->output_handler = my_putc;
        BrainfuckInstruction *inst = brainfuck_parse_string(prog);
        brainfuck_add(state, inst);
        brainfuck_execute(state->root, ctx);
        brainfuck_destroy_context(ctx);
        brainfuck_destroy_state(state);
        if (!first) printf(",");
        first = 0;
        printf("\"");
        for (size_t i = 0; i < out_len; i++) {
            unsigned char ch = (unsigned char)out_buf[i];
            if (ch == '"' || ch == '\\') printf("\\%c", ch);
            else if (ch == '\n') printf("\\n");
            else if (ch >= 32 && ch < 127) putchar(ch);
            else printf("\\u%04x", ch);
        }
        printf("\"");
    }
    printf("]}\n");
    return 0;
}
'''
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_bf_c_") as td:
            drv = Path(td) / "drv.c"
            exe = Path(td) / "drv"
            drv.write_text(driver_c, encoding="utf-8")
            subprocess.run(["gcc", "-O2", str(drv), str(repo_dir / "src/brainfuck.c"), "-I", str(repo_dir / "include"), "-o", str(exe)], check=True)
            for p in payloads:
                lines = "".join(f"{c['code']}\n{c['input']}\n" for c in p["cases"])
                r = subprocess.run([str(exe)], input=lines, text=True, capture_output=True, check=True)
                outs.append(json.loads(r.stdout))
        return outs

    # Classic real BF programs: Hello World, Echo/Cat, Add two single digits, Multiply 6*7='*'
    hello_bf = "++++++++[>++++[>++>+++>+++>+<<<<-]>+>+>->>+[<]<-]>>.>---.+++++++..+++.>>.<-.<.+++.------.--------.>>+.>++."
    rot1_bf = ",[+.>,]"
    rev_bf = ">+[>,]<-[.<]"
    add_bf = ",>,[<+>-]<------------------------------------------------."
    mul_bf = "++++++[>+++++++<-]>."  # 6*7 = 42 = '*'
    pub_payloads = [
        {"cases": [
            {"code": hello_bf, "input": ""},
            {"code": rot1_bf, "input": "HAL"},
        ]},
    ]
    priv_payloads = [
        {"cases": [
            {"code": rev_bf, "input": "stressed"},
            {"code": add_bf, "input": "35"},
            {"code": mul_bf, "input": ""},
            {"code": "++++++++++[>+++++++>++++++++++>+++>+<<<<-]>++.>+.+++++++..+++.>++.<<+++++++++++++++.>.+++.------.--------.>+.>.", "input": ""},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    go_mod = "module bfirvm\n\ngo 1.22\n"
    ir_go = r'''package main

type Op uint8

const (
	OpAdd Op = iota
	OpMove
	OpOut
	OpIn
	OpJz
	OpJnz
)

type Inst struct {
	Op  Op
	Arg int
}
'''
    compiler_go = r'''package main

func compileBF(src string) []Inst {
	var code []Inst
	var stack []int
	for i := 0; i < len(src); i++ {
		switch src[i] {
		case '+', '-':
			delta := 1
			if src[i] == '-' {
				delta = -1
			}
			if len(code) > 0 && code[len(code)-1].Op == OpAdd {
				code[len(code)-1].Arg += delta
			} else {
				code = append(code, Inst{Op: OpAdd, Arg: delta})
			}
		case '>', '<':
			delta := 1
			if src[i] == '<' {
				delta = -1
			}
			if len(code) > 0 && code[len(code)-1].Op == OpMove {
				code[len(code)-1].Arg += delta
			} else {
				code = append(code, Inst{Op: OpMove, Arg: delta})
			}
		case '.':
			code = append(code, Inst{Op: OpOut})
		case ',':
			code = append(code, Inst{Op: OpIn})
		case '[':
			stack = append(stack, len(code))
			code = append(code, Inst{Op: OpJz})
		case ']':
			if len(stack) > 0 {
				openIdx := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				closeIdx := len(code)
				code[openIdx].Arg = closeIdx
				code = append(code, Inst{Op: OpJnz, Arg: openIdx})
			}
		}
	}
	return code
}
'''
    vm_go = r'''package main

import "strings"

func executeBF(code []Inst, input string) string {
	tape := make([]byte, 30000)
	dp := 0
	ip := 0
	inPos := 0
	var out strings.Builder
	for ip < len(code) {
		ins := code[ip]
		switch ins.Op {
		case OpAdd:
			tape[dp] = byte(int(tape[dp]) + ins.Arg)
		case OpMove:
			dp += ins.Arg
			if dp < 0 {
				dp = 0
			} else if dp >= len(tape) {
				dp = len(tape) - 1
			}
		case OpOut:
			out.WriteByte(tape[dp])
		case OpIn:
			if inPos < len(input) {
				tape[dp] = input[inPos]
				inPos++
			} else {
				tape[dp] = 0
			}
		case OpJz:
			if tape[dp] == 0 {
				ip = ins.Arg
			}
		case OpJnz:
			if tape[dp] != 0 {
				ip = ins.Arg
			}
		}
		ip++
	}
	return out.String()
}
'''
    main_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
)

type Case struct {
	Code  string `json:"code"`
	Input string `json:"input"`
}
type Req struct {
	Cases []Case `json:"cases"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	results := make([]string, 0, len(req.Cases))
	for _, c := range req.Cases {
		results = append(results, executeBF(compileBF(c.Code), c.Input))
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(map[string]any{"results": results})
}
'''

    task_id = "stage6/vm-interp/bf-ir-vm-c-to-go"
    workspace_files = {"include/brainfuck.h": bf_h, "src/brainfuck.c": bf_c, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-c-to-go",
        "lineage": "fabianishere-brainfuck",
        "source_language": "c",
        "language": "go",
        "source_entry": "src/brainfuck.c",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `fabianishere/brainfuck` (`src://include/brainfuck.h`, `src://src/brainfuck.c`) — "
            "a real-OSS C Brainfuck IR compiler and VM — into a statically compiled 4-file Go IR VM "
            "in dst:// (`go.mod`, `ir.go`, `compiler.go`, `vm.go`, `main.go`) with run-length folding "
            "and pre-linked loop jump targets.\n"
            "CLI contract: read JSON `{\"cases\":[{\"code\":\"...\",\"input\":\"...\"},...]}` from stdin "
            "and emit JSON `{\"results\":[\"...\",...]}` on stdout (EOF reads as 0). Copy `src://LICENSE` "
            "verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "compiler.go", "go.mod", "ir.go", "main.go", "vm.go"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "go",
                "entry": "main.go",
                "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("go.mod", go_mod), ("ir.go", ir_go), ("compiler.go", compiler_go), ("vm.go", vm_go), ("main.go", main_go)],
        "edit_thinking": "Port fabianishere/brainfuck's IR compiler and tape VM into modular Go (ir.go, compiler.go, vm.go, main.go) and copy src://LICENSE.",
        "submit_text": "Submit the verified multi-file Go Brainfuck IR compiler and VM.",
        "mechanistic_trace": "Ported fabianishere/brainfuck C IR VM to Go verified against native C oracle.",
    }
    neg_spec = {
        "edits": [("go.mod", go_mod), ("ir.go", ir_go), ("compiler.go", compiler_go), ("vm.go", "package main\nfunc executeBF(code []Inst, input string) string { return \"\" }\n"), ("main.go", main_go)],
        "submit_text": "Submit negative control (broken BF VM).",
    }
    return row, ref_spec, neg_spec


def _task_eliben_unif_py_to_js() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("eliben-py-vm", "https://github.com/eliben/code-for-blog.git")
    _, lic_text = find_license_file(repo_dir)
    unif_dir = repo_dir / "2018/unif"
    lexer_py = (unif_dir / "lexer.py").read_text(encoding="utf-8")
    unifier_py = (unif_dir / "unifier.py").read_text(encoding="utf-8")

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
import json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {str(unif_dir)!r})
import unifier
req = json.loads(sys.stdin.read())
out = []
for pair in req["pairs"]:
    t1 = unifier.parse_term(pair[0])
    t2 = unifier.parse_term(pair[1])
    subst = unifier.unify(t1, t2, {{}})
    if subst is None:
        out.append({{"unifiable": False, "subst": None}})
    else:
        resolved = {{k: str(unifier.apply_unifier(v, subst)) for k, v in sorted(subst.items())}}
        out.append({{"unifiable": True, "subst": resolved}})
print(json.dumps({{"results": out}}))
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["python3", "-BS", "-c", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"pairs": [
            ["f(X, g(Y))", "f(a, g(b))"],
            ["f(X, X)", "f(a, b)"],
            ["p(X, f(Y))", "p(g(Z), f(Z))"],
        ]},
    ]
    priv_payloads = [
        {"pairs": [
            ["X", "f(X)"],
            ["f(X, g(X))", "f(h(Y), g(h(a)))"],
            ["f(a, b)", "f(a, b)"],
            ["f(X, Y, Z)", "f(g(Y), h(Z), c)"],
            ["f(a, b)", "g(a, b)"],
            ["f(X, g(Y))", "f(Y, g(a))"],
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_js = """'use strict';
function tokenize(s) {
  const tokens = [];
  let i = 0;
  while (i < s.length) {
    if (/\\s/.test(s[i])) { i++; continue; }
    if ('(),'.includes(s[i])) { tokens.push({ type: s[i], val: s[i] }); i++; continue; }
    if (/[a-zA-Z_0-9]/.test(s[i])) {
      let j = i;
      while (j < s.length && /[a-zA-Z_0-9]/.test(s[j])) j++;
      tokens.push({ type: 'ID', val: s.slice(i, j) });
      i = j;
      continue;
    }
    throw new Error('Unexpected char: ' + s[i]);
  }
  return tokens;
}
module.exports = { tokenize };
"""
    ast_js = """'use strict';
const { tokenize } = require('./lexer.js');

function isVarName(name) {
  return /[A-Z]/.test(name) && name === name.toUpperCase();
}

function parseTerm(src) {
  const toks = tokenize(src);
  let pos = 0;
  function parseOne() {
    const t = toks[pos++];
    if (!t || t.type !== 'ID') throw new Error('Expected ID');
    if (pos < toks.length && toks[pos].type === '(') {
      pos++; // '('
      const args = [];
      if (pos < toks.length && toks[pos].type !== ')') {
        args.push(parseOne());
        while (pos < toks.length && toks[pos].type === ',') {
          pos++;
          args.push(parseOne());
        }
      }
      if (!toks[pos] || toks[pos].type !== ')') throw new Error('Expected )');
      pos++;
      return { kind: 'app', fname: t.val, args };
    }
    if (isVarName(t.val)) return { kind: 'var', name: t.val };
    return { kind: 'const', value: t.val };
  }
  return parseOne();
}

function termToString(t) {
  if (t.kind === 'var') return t.name;
  if (t.kind === 'const') return t.value;
  return `${t.fname}(${t.args.map(termToString).join(',')})`;
}

module.exports = { parseTerm, termToString };
"""
    unifier_js = """'use strict';

function occursCheck(v, term, subst) {
  if (term.kind === 'var') {
    if (term.name === v.name) return true;
    if (Object.prototype.hasOwnProperty.call(subst, term.name)) {
      return occursCheck(v, subst[term.name], subst);
    }
    return false;
  }
  if (term.kind === 'app') {
    return term.args.some((a) => occursCheck(v, a, subst));
  }
  return false;
}

function unifyVar(v, x, subst) {
  if (Object.prototype.hasOwnProperty.call(subst, v.name)) {
    return unify(subst[v.name], x, subst);
  }
  if (x.kind === 'var' && Object.prototype.hasOwnProperty.call(subst, x.name)) {
    return unify(v, subst[x.name], subst);
  }
  if (occursCheck(v, x, subst)) return null;
  return { ...subst, [v.name]: x };
}

function unify(x, y, subst) {
  if (subst === null) return null;
  if (x.kind === y.kind) {
    if (x.kind === 'var' && x.name === y.name) return subst;
    if (x.kind === 'const' && x.value === y.value) return subst;
  }
  if (x.kind === 'var') return unifyVar(x, y, subst);
  if (y.kind === 'var') return unifyVar(y, x, subst);
  if (x.kind === 'app' && y.kind === 'app') {
    if (x.fname !== y.fname || x.args.length !== y.args.length) return null;
    let cur = subst;
    for (let i = 0; i < x.args.length; i++) {
      cur = unify(x.args[i], y.args[i], cur);
      if (cur === null) return null;
    }
    return cur;
  }
  return null;
}

function applyUnifier(term, subst) {
  if (term.kind === 'var') {
    if (Object.prototype.hasOwnProperty.call(subst, term.name)) {
      return applyUnifier(subst[term.name], subst);
    }
    return term;
  }
  if (term.kind === 'app') {
    return { kind: 'app', fname: term.fname, args: term.args.map((a) => applyUnifier(a, subst)) };
  }
  return term;
}

module.exports = { unify, applyUnifier };
"""
    cli_js = """'use strict';
const fs = require('node:fs');
const { parseTerm, termToString } = require('./ast.js');
const { unify, applyUnifier } = require('./unifier.js');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.pairs.map(([a, b]) => {
  const subst = unify(parseTerm(a), parseTerm(b), {});
  if (subst === null) return { unifiable: false, subst: null };
  const resolved = {};
  for (const k of Object.keys(subst).sort()) {
    resolved[k] = termToString(applyUnifier(subst[k], subst));
  }
  return { unifiable: true, subst: resolved };
});
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""

    task_id = "stage6/vm-interp/eliben-unif-py-to-js"
    workspace_files = {"lexer.py": lexer_py, "unifier.py": unifier_py, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-py-to-js",
        "lineage": "eliben-unif",
        "source_language": "python",
        "language": "javascript",
        "source_entry": "unifier.py",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port Eli Bendersky's real-OSS Python first-order term unification engine "
            "(`src://lexer.py`, `src://unifier.py`) into a 4-file CommonJS JavaScript implementation "
            "in dst:// (`lexer.js`, `ast.js`, `unifier.js`, `cli.js`), preserving term parsing, "
            "Robinson unification, occurs-check failure detection, and transitive substitution resolution.\n"
            "CLI contract: read JSON `{\"pairs\":[[t1,t2],...]}` from stdin and emit JSON "
            "`{\"results\":[{\"unifiable\":bool,\"subst\":{...}|null},...]}` on stdout. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE` using `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "ast.js", "cli.js", "lexer.js", "unifier.js"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "javascript",
                "entry": "cli.js",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("lexer.js", lexer_js), ("ast.js", ast_js), ("unifier.js", unifier_js), ("cli.js", cli_js)],
        "edit_thinking": "Port eliben/unif into modular JS (lexer.js, ast.js, unifier.js with occurs-check and transitive substitution, cli.js) and copy src://LICENSE.",
        "submit_text": "Submit the verified 4-file JS first-order unification engine.",
        "mechanistic_trace": "Ported eliben/code-for-blog 2018/unif to 4-file JS verified against native Python oracle.",
    }
    neg_spec = {
        "edits": [("lexer.js", lexer_js), ("ast.js", ast_js), ("unifier.js", "module.exports = { unify: () => null, applyUnifier: (t) => t };\n"), ("cli.js", cli_js)],
        "submit_text": "Submit negative control (broken unifier).",
    }
    return row, ref_spec, neg_spec


def _task_eliben_hm_typing_py_to_js() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("eliben-py-vm", "https://github.com/eliben/code-for-blog.git")
    _, lic_text = find_license_file(repo_dir)
    hm_dir = repo_dir / "2018/type-inference"
    files = {f: (hm_dir / f).read_text(encoding="utf-8") for f in ("lexer.py", "ast.py", "parser.py", "typing.py")}

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
import json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, {str(hm_dir)!r})
import parser, typing as hm
req = json.loads(sys.stdin.read())
out = []
for decl in req["decls"]:
    try:
        p = parser.Parser()
        d = p.parse_decl(decl)
        hm.reset_type_counter()
        hm.assign_typenames(d.expr)
        eqs = []
        hm.generate_equations(d.expr, eqs)
        u = hm.unify_all_equations(eqs)
        if u is None:
            out.append({{"ok": False, "type": None}})
        else:
            out.append({{"ok": True, "type": str(hm.get_expression_type(d.expr, u, rename_types=True))}})
    except Exception:
        out.append({{"ok": False, "type": None}})
print(json.dumps({{"results": out}}))
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["python3", "-BS", "-c", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"decls": [
            "id x = x",
            "const x y = x",
            "add1 x = x + 1",
            "foo f g x = if f(x == 1) then g(x) else 20",
        ]},
    ]
    priv_payloads = [
        {"decls": [
            "compose f g x = f(g(x))",
            "apply2 f x = f(f(x))",
            "choose c a b = if c then a else b",
            "pair_app f g x y = if f(x) == g(y) then x + 1 else y",
            "bad x = if x + 1 then 2 else 3",
            "selfapp f = f(f)",
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_js = """'use strict';
const KEYWORDS = new Set(['if', 'then', 'else', 'true', 'false', 'lambda']);
const OPS = ['==', '!=', '<=', '>=', '->', '+', '-', '*', '/', '<', '>', '=', '(', ')', ','];

function tokenize(src) {
  const toks = [];
  let i = 0;
  while (i < src.length) {
    if (/\\s/.test(src[i])) { i++; continue; }
    let matched = false;
    for (const op of OPS) {
      if (src.startsWith(op, i)) {
        toks.push({ type: op, val: op });
        i += op.length;
        matched = true;
        break;
      }
    }
    if (matched) continue;
    if (/\\d/.test(src[i])) {
      let j = i;
      while (j < src.length && /\\d/.test(src[j])) j++;
      toks.push({ type: 'INT', val: parseInt(src.slice(i, j), 10) });
      i = j;
      continue;
    }
    if (/[a-zA-Z_]/.test(src[i])) {
      let j = i;
      while (j < src.length && /[a-zA-Z_0-9]/.test(src[j])) j++;
      const w = src.slice(i, j);
      toks.push({ type: KEYWORDS.has(w) ? w : 'ID', val: w });
      i = j;
      continue;
    }
    throw new Error('Unexpected character: ' + src[i]);
  }
  toks.push({ type: 'EOF', val: '' });
  return toks;
}
module.exports = { tokenize };
"""
    ast_js = """'use strict';
function IntConstant(value) { return { kind: 'IntConstant', value, _type: null }; }
function BoolConstant(value) { return { kind: 'BoolConstant', value, _type: null }; }
function Identifier(name) { return { kind: 'Identifier', name, _type: null }; }
function Op(op, args) { return { kind: 'Op', op, args, _type: null }; }
function IfExpr(ifexpr, thenexpr, elseexpr) { return { kind: 'IfExpr', ifexpr, thenexpr, elseexpr, _type: null }; }
function LambdaExpr(argnames, expr) { return { kind: 'LambdaExpr', argnames, expr, _type: null, _argtypes: {} }; }
function AppExpr(func, args) { return { kind: 'AppExpr', func, args, _type: null }; }
module.exports = { IntConstant, BoolConstant, Identifier, Op, IfExpr, LambdaExpr, AppExpr };
"""
    parser_js = """'use strict';
const { tokenize } = require('./lexer.js');
const A = require('./ast.js');

function parseDecl(src) {
  const toks = tokenize(src);
  let pos = 0;
  const peek = () => toks[pos];
  const eat = (t) => {
    if (t && toks[pos].type !== t) throw new Error(`Expected ${t}, got ${toks[pos].type}`);
    return toks[pos++];
  };

  function parsePrimary() {
    const t = peek();
    if (t.type === 'INT') { eat(); return A.IntConstant(t.val); }
    if (t.type === 'true') { eat(); return A.BoolConstant(true); }
    if (t.type === 'false') { eat(); return A.BoolConstant(false); }
    if (t.type === 'ID') {
      eat();
      let node = A.Identifier(t.val);
      while (peek().type === '(') {
        eat('(');
        const args = [];
        if (peek().type !== ')') {
          args.push(parseExpr());
          while (peek().type === ',') { eat(','); args.push(parseExpr()); }
        }
        eat(')');
        node = A.AppExpr(node, args);
      }
      return node;
    }
    if (t.type === '(') {
      eat('(');
      const e = parseExpr();
      eat(')');
      return e;
    }
    throw new Error('Unexpected token in primary: ' + t.type);
  }

  function parseMul() {
    let left = parsePrimary();
    while (peek().type === '*' || peek().type === '/') {
      const op = eat().val;
      left = A.Op(op, [left, parsePrimary()]);
    }
    return left;
  }

  function parseAdd() {
    let left = parseMul();
    while (peek().type === '+' || peek().type === '-') {
      const op = eat().val;
      left = A.Op(op, [left, parseMul()]);
    }
    return left;
  }

  function parseCmp() {
    let left = parseAdd();
    while (['==', '!=', '<', '<=', '>', '>='].includes(peek().type)) {
      const op = eat().val;
      left = A.Op(op, [left, parseAdd()]);
    }
    return left;
  }

  function parseExpr() {
    if (peek().type === 'if') {
      eat('if');
      const cond = parseExpr();
      eat('then');
      const th = parseExpr();
      eat('else');
      const el = parseExpr();
      return A.IfExpr(cond, th, el);
    }
    if (peek().type === 'lambda') {
      eat('lambda');
      const args = [];
      while (peek().type === 'ID') args.push(eat('ID').val);
      eat('->');
      return A.LambdaExpr(args, parseExpr());
    }
    return parseCmp();
  }

  const name = eat('ID').val;
  const params = [];
  while (peek().type === 'ID') params.push(eat('ID').val);
  eat('=');
  const body = parseExpr();
  const expr = params.length > 0 ? A.LambdaExpr(params, body) : body;
  return { name, expr };
}

module.exports = { parseDecl };
"""
    typing_js = """'use strict';

let counter = 0;
function resetCounter() { counter = 0; }
function freshTypeVar() { return { kind: 'Var', name: 't' + (counter++) }; }
const INT_T = { kind: 'Int' };
const BOOL_T = { kind: 'Bool' };
function FuncType(argtypes, rettype) { return { kind: 'Func', argtypes, rettype }; }

function assignTypenames(node, symtab = {}) {
  switch (node.kind) {
    case 'Identifier':
      if (Object.prototype.hasOwnProperty.call(symtab, node.name)) {
        node._type = symtab[node.name];
      } else {
        throw new Error('Unbound identifier: ' + node.name);
      }
      return;
    case 'IntConstant':
      node._type = INT_T;
      return;
    case 'BoolConstant':
      node._type = BOOL_T;
      return;
    case 'Op':
      node._type = freshTypeVar();
      for (const a of node.args) assignTypenames(a, symtab);
      return;
    case 'IfExpr':
      node._type = freshTypeVar();
      assignTypenames(node.ifexpr, symtab);
      assignTypenames(node.thenexpr, symtab);
      assignTypenames(node.elseexpr, symtab);
      return;
    case 'LambdaExpr': {
      node._type = freshTypeVar();
      const local = { ...symtab };
      node._argtypes = {};
      for (const name of node.argnames) {
        const tv = freshTypeVar();
        local[name] = tv;
        node._argtypes[name] = tv;
      }
      assignTypenames(node.expr, local);
      return;
    }
    case 'AppExpr':
      node._type = freshTypeVar();
      assignTypenames(node.func, symtab);
      for (const a of node.args) assignTypenames(a, symtab);
      return;
  }
}

function generateEquations(node, eqs) {
  switch (node.kind) {
    case 'Op':
      for (const a of node.args) generateEquations(a, eqs);
      eqs.push([node.args[0]._type, INT_T]);
      eqs.push([node.args[1]._type, INT_T]);
      if (['+', '-', '*', '/'].includes(node.op)) {
        eqs.push([node._type, INT_T]);
      } else {
        eqs.push([node._type, BOOL_T]);
      }
      return;
    case 'IfExpr':
      generateEquations(node.ifexpr, eqs);
      generateEquations(node.thenexpr, eqs);
      generateEquations(node.elseexpr, eqs);
      eqs.push([node.ifexpr._type, BOOL_T]);
      eqs.push([node._type, node.thenexpr._type]);
      eqs.push([node._type, node.elseexpr._type]);
      return;
    case 'LambdaExpr': {
      generateEquations(node.expr, eqs);
      const argtypes = node.argnames.map((n) => node._argtypes[n]);
      eqs.push([node._type, FuncType(argtypes, node.expr._type)]);
      return;
    }
    case 'AppExpr':
      generateEquations(node.func, eqs);
      for (const a of node.args) generateEquations(a, eqs);
      eqs.push([node.func._type, FuncType(node.args.map((a) => a._type), node._type)]);
      return;
  }
}

function occurs(vname, t, subst) {
  if (t.kind === 'Var') {
    if (t.name === vname) return true;
    if (Object.prototype.hasOwnProperty.call(subst, t.name)) return occurs(vname, subst[t.name], subst);
    return false;
  }
  if (t.kind === 'Func') {
    return t.argtypes.some((a) => occurs(vname, a, subst)) || occurs(vname, t.rettype, subst);
  }
  return false;
}

function unifyVar(v, x, subst) {
  if (Object.prototype.hasOwnProperty.call(subst, v.name)) return unify(subst[v.name], x, subst);
  if (x.kind === 'Var' && Object.prototype.hasOwnProperty.call(subst, x.name)) return unify(v, subst[x.name], subst);
  if (occurs(v.name, x, subst)) return null;
  return { ...subst, [v.name]: x };
}

function unify(x, y, subst) {
  if (subst === null) return null;
  if (x.kind === y.kind) {
    if (x.kind === 'Int' || x.kind === 'Bool') return subst;
    if (x.kind === 'Var' && x.name === y.name) return subst;
  }
  if (x.kind === 'Var') return unifyVar(x, y, subst);
  if (y.kind === 'Var') return unifyVar(y, x, subst);
  if (x.kind === 'Func' && y.kind === 'Func') {
    if (x.argtypes.length !== y.argtypes.length) return null;
    let cur = subst;
    for (let i = 0; i < x.argtypes.length; i++) {
      cur = unify(x.argtypes[i], y.argtypes[i], cur);
      if (cur === null) return null;
    }
    return unify(x.rettype, y.rettype, cur);
  }
  return null;
}

function applyUnifier(t, subst) {
  if (t.kind === 'Var') {
    if (Object.prototype.hasOwnProperty.call(subst, t.name)) return applyUnifier(subst[t.name], subst);
    return t;
  }
  if (t.kind === 'Func') {
    return FuncType(t.argtypes.map((a) => applyUnifier(a, subst)), applyUnifier(t.rettype, subst));
  }
  return t;
}

function renameTypes(t) {
  const names = 'abcdefghijklmnopqrstuvwxyz';
  const map = {};
  let idx = 0;
  function walk(node) {
    if (node.kind === 'Var') {
      if (!Object.prototype.hasOwnProperty.call(map, node.name)) {
        map[node.name] = names[idx++];
      }
      return { kind: 'Var', name: map[node.name] };
    }
    if (node.kind === 'Func') {
      const ret = walk(node.rettype);
      const args = node.argtypes.map(walk);
      return FuncType(args, ret);
    }
    return node;
  }
  return walk(t);
}

function formatType(t) {
  if (t.kind === 'Int') return 'Int';
  if (t.kind === 'Bool') return 'Bool';
  if (t.kind === 'Var') return t.name;
  if (t.argtypes.length === 1) {
    return `(${formatType(t.argtypes[0])} -> ${formatType(t.rettype)})`;
  }
  return `((${t.argtypes.map(formatType).join(', ')}) -> ${formatType(t.rettype)})`;
}

function inferDeclType(declExpr) {
  resetCounter();
  assignTypenames(declExpr);
  const eqs = [];
  generateEquations(declExpr, eqs);
  let subst = {};
  for (const [l, r] of eqs) {
    subst = unify(l, r, subst);
    if (subst === null) return null;
  }
  const resolved = renameTypes(applyUnifier(declExpr._type, subst));
  return formatType(resolved);
}

module.exports = { inferDeclType };
"""
    cli_js = """'use strict';
const fs = require('node:fs');
const { parseDecl } = require('./parser.js');
const { inferDeclType } = require('./typing.js');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.decls.map((src) => {
  try {
    const d = parseDecl(src);
    const ty = inferDeclType(d.expr);
    if (ty === null) return { ok: false, type: null };
    return { ok: true, type: ty };
  } catch (e) {
    return { ok: false, type: null };
  }
});
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""

    task_id = "stage6/vm-interp/eliben-hm-typing-py-to-js"
    workspace_files = {**files, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-py-to-js",
        "lineage": "eliben-type-inference",
        "source_language": "python",
        "language": "javascript",
        "source_entry": "typing.py",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port Eli Bendersky's 4-file Python Hindley-Milner type inference engine "
            "(`src://lexer.py`, `src://ast.py`, `src://parser.py`, `src://typing.py`) into a 5-file "
            "CommonJS JavaScript implementation in dst:// (`lexer.js`, `ast.js`, `parser.js`, `typing.js`, `cli.js`), "
            "preserving symbolic type variable assignment, constraint generation, unification with occurs check, "
            "and canonical alphabetic type variable renaming (`a, b, c, ...`).\n"
            "CLI contract: read JSON `{\"decls\":[\"...\",...]}` from stdin and emit JSON "
            "`{\"results\":[{\"ok\":bool,\"type\":str|null},...]}` on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE` via `copy_from`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "ast.js", "cli.js", "lexer.js", "parser.js", "typing.js"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "javascript",
                "entry": "cli.js",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("lexer.js", lexer_js), ("ast.js", ast_js), ("parser.js", parser_js), ("typing.js", typing_js), ("cli.js", cli_js)],
        "edit_thinking": "Port eliben/type-inference's 4-file Hindley-Milner type checker into modular JS (lexer, ast, parser, typing with unification and canonical renaming, cli) and copy src://LICENSE.",
        "submit_text": "Submit the verified 5-file JS Hindley-Milner type inference engine.",
        "mechanistic_trace": "Ported eliben/code-for-blog 2018/type-inference to 5-file JS verified against native Python oracle.",
    }
    neg_spec = {
        "edits": [("lexer.js", lexer_js), ("ast.js", ast_js), ("parser.js", parser_js), ("typing.js", "module.exports = { inferDeclType: () => 'Int' };\n"), ("cli.js", cli_js)],
        "submit_text": "Submit negative control (constant type inference).",
    }
    return row, ref_spec, neg_spec


def build_track1_part_a() -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    return [
        _task_norvig_lispy_py_to_js(),
        _task_littlelisp_js_to_py(),
        _task_tiny_regex_c_to_go(),
        _task_bf_ir_vm_c_to_go(),
        _task_eliben_unif_py_to_js(),
        _task_eliben_hm_typing_py_to_js(),
    ]
