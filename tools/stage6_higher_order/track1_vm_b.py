"""Track 1 (Part B): hard_multifile_vm_interp — Train tasks 7–10 & Dev tasks 1–3.

Train:
  7. maja42/goval (Go -> multi-file JS expression evaluator)
  8. silentmatt/expr-eval (JS -> multi-file Python expression bytecode compiler & stack VM)
  9. rxi/fe (C -> multi-file Python embeddable Lisp interpreter with closures, let, fn, while)
 10. eliben/code-for-blog 2009/py_rd_parser_example (Python -> multi-file Go recursive-descent evaluator)

Dev (wholly held-out real-OSS repositories!):
  1. skx/monkey (Go -> multi-file JS Monkey interpreter: closures, arrays, hashes, recursion)
  2. TomFrost/Jexl (JS -> multi-file Python JEXL expression/filter/transform evaluator)
  3. Robert-van-Engelen/tinylisp (C -> multi-file JS lexical-closure Lisp VM)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .common import ensure_oss_repo, find_license_file, make_json_cli_case


def _go_bin() -> str:
    for cand in (os.path.expanduser("~/.local/bin/go"), "/usr/local/go/bin/go", "go"):
        if cand == "go" or Path(cand).is_file():
            return cand
    return "go"


# ---------------------------------------------------------------------------
# Train 7: maja42/goval (Go -> multi-file JS)
# ---------------------------------------------------------------------------

def _task_maja42_goval_go_to_js() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("maja42-goval", "https://github.com/maja42/goval.git")
    _, lic_text = find_license_file(repo_dir)
    src_files = {
        "evaluator.go": (repo_dir / "evaluator.go").read_text(encoding="utf-8"),
        "internal/lexer.go": (repo_dir / "internal/lexer.go").read_text(encoding="utf-8"),
        "internal/parser.go": (repo_dir / "internal/parser.go").read_text(encoding="utf-8"),
        "internal/evaluate.go": (repo_dir / "internal/evaluate.go").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        driver_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
	"github.com/maja42/goval"
)

type Case struct {
	Expr string         `json:"expr"`
	Vars map[string]any `json:"vars"`
}
type Req struct {
	Cases []Case `json:"cases"`
}

func normalizeNums(v any) any {
	switch x := v.(type) {
	case float64:
		if float64(int(x)) == x {
			return int(x)
		}
		return x
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = normalizeNums(val)
		}
		return out
	default:
		return v
	}
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	ev := goval.NewEvaluator()
	out := make([]any, 0, len(req.Cases))
	for _, c := range req.Cases {
		vars := map[string]any{}
		for k, v := range c.Vars {
			vars[k] = normalizeNums(v)
		}
		res, err := ev.Evaluate(c.Expr, vars, nil)
		if err != nil {
			out = append(out, map[string]any{"ok": false, "value": nil})
		} else {
			out = append(out, map[string]any{"ok": true, "value": res})
		}
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(map[string]any{"results": out})
}
'''
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_goval_") as td:
            drv_dir = Path(td) / "drv"
            drv_dir.mkdir()
            (drv_dir / "main.go").write_text(driver_go, encoding="utf-8")
            (drv_dir / "go.mod").write_text(
                f"module govaldrv\ngo 1.22\nrequire github.com/maja42/goval v0.0.0\nreplace github.com/maja42/goval => {repo_dir}\n",
                encoding="utf-8",
            )
            exe = Path(td) / "drvbin"
            subprocess.run([_go_bin(), "build", "-o", str(exe), "."], cwd=str(drv_dir), check=True)
            for p in payloads:
                r = subprocess.run([str(exe)], input=json.dumps(p), text=True, capture_output=True, check=True)
                outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"cases": [
            {"expr": "a + b * 2", "vars": {"a": 3, "b": 4}},
            {"expr": '(x > 10) ? "high" : "low"', "vars": {"x": 15}},
            {"expr": '(x > 10) ? "high" : "low"', "vars": {"x": 5}},
            {"expr": "flag && (count >= 3)", "vars": {"flag": True, "count": 4}},
            {"expr": 'name + "_" + suffix', "vars": {"name": "alpha", "suffix": "v2"}},
        ]},
    ]
    priv_payloads = [
        {"cases": [
            {"expr": "2 ** 10 - 24", "vars": {}},
            {"expr": "(a << 2) | b", "vars": {"a": 5, "b": 3}},
            {"expr": "!(x == y) || (z % 5 == 0)", "vars": {"x": 4, "y": 4, "z": 25}},
            {"expr": 'a > b ? (b > c ? "desc" : "peak") : "asc"', "vars": {"a": 9, "b": 5, "c": 7}},
            {"expr": "missing_var + 1", "vars": {"x": 1}},
            {"expr": "10 / 0", "vars": {}},
            {"expr": "x != 0 && (100 / x > 5)", "vars": {"x": 0}},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_js = """'use strict';
const MULTI_OPS = ['**', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||'];
const SINGLE_OPS = new Set(['+', '-', '*', '/', '%', '&', '|', '^', '~', '!', '<', '>', '?', ':', '(', ')']);

function tokenize(src) {
  const toks = [];
  let i = 0;
  while (i < src.length) {
    if (/\\s/.test(src[i])) { i++; continue; }
    if (src[i] === "'" || src[i] === '"') {
      const q = src[i++];
      let s = '';
      while (i < src.length && src[i] !== q) {
        if (src[i] === '\\\\' && i + 1 < src.length) { i++; s += src[i++]; }
        else s += src[i++];
      }
      if (i >= src.length) throw new Error('unterminated string');
      i++;
      toks.push({ type: 'STR', val: s });
      continue;
    }
    if (/\\d/.test(src[i])) {
      let j = i;
      while (j < src.length && /[\\d.]/.test(src[j])) j++;
      const raw = src.slice(i, j);
      toks.push({ type: 'NUM', val: raw.includes('.') ? parseFloat(raw) : parseInt(raw, 10) });
      i = j;
      continue;
    }
    let matched = false;
    for (const op of MULTI_OPS) {
      if (src.startsWith(op, i)) { toks.push({ type: op, val: op }); i += op.length; matched = true; break; }
    }
    if (matched) continue;
    if (SINGLE_OPS.has(src[i])) { toks.push({ type: src[i], val: src[i] }); i++; continue; }
    if (/[a-zA-Z_]/.test(src[i])) {
      let j = i;
      while (j < src.length && /[a-zA-Z_0-9]/.test(src[j])) j++;
      const w = src.slice(i, j);
      if (w === 'true' || w === 'false') toks.push({ type: 'BOOL', val: w === 'true' });
      else if (w === 'nil') toks.push({ type: 'NIL', val: null });
      else toks.push({ type: 'ID', val: w });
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
    parser_js = """'use strict';
const { tokenize } = require('./lexer.js');

function parse(src) {
  const toks = tokenize(src);
  let pos = 0;
  const peek = () => toks[pos];
  const eat = (t) => {
    if (t && toks[pos].type !== t) throw new Error(`Expected ${t}, got ${toks[pos].type}`);
    return toks[pos++];
  };

  function parseTernary() {
    const cond = parseOr();
    if (peek().type === '?') {
      eat('?');
      const t = parseTernary();
      eat(':');
      const f = parseTernary();
      return { op: '?:', cond, t, f };
    }
    return cond;
  }
  function parseOr() {
    let left = parseAnd();
    while (peek().type === '||') { eat(); left = { op: '||', left, right: parseAnd() }; }
    return left;
  }
  function parseAnd() {
    let left = parseBitOr();
    while (peek().type === '&&') { eat(); left = { op: '&&', left, right: parseBitOr() }; }
    return left;
  }
  function parseBitOr() {
    let left = parseBitXor();
    while (peek().type === '|') { eat(); left = { op: '|', left, right: parseBitXor() }; }
    return left;
  }
  function parseBitXor() {
    let left = parseBitAnd();
    while (peek().type === '^') { eat(); left = { op: '^', left, right: parseBitAnd() }; }
    return left;
  }
  function parseBitAnd() {
    let left = parseEq();
    while (peek().type === '&') { eat(); left = { op: '&', left, right: parseEq() }; }
    return left;
  }
  function parseEq() {
    let left = parseRel();
    while (peek().type === '==' || peek().type === '!=') { const op = eat().val; left = { op, left, right: parseRel() }; }
    return left;
  }
  function parseRel() {
    let left = parseShift();
    while (['<', '<=', '>', '>='].includes(peek().type)) { const op = eat().val; left = { op, left, right: parseShift() }; }
    return left;
  }
  function parseShift() {
    let left = parseAdd();
    while (peek().type === '<<' || peek().type === '>>') { const op = eat().val; left = { op, left, right: parseAdd() }; }
    return left;
  }
  function parseAdd() {
    let left = parseMul();
    while (peek().type === '+' || peek().type === '-') { const op = eat().val; left = { op, left, right: parseMul() }; }
    return left;
  }
  function parseMul() {
    let left = parsePow();
    while (peek().type === '*' || peek().type === '/' || peek().type === '%') { const op = eat().val; left = { op, left, right: parsePow() }; }
    return left;
  }
  function parsePow() {
    const left = parseUnary();
    if (peek().type === '**') { eat(); return { op: '**', left, right: parsePow() }; }
    return left;
  }
  function parseUnary() {
    if (['-', '+', '!', '~'].includes(peek().type)) {
      const op = eat().val;
      return { op: 'u' + op, arg: parseUnary() };
    }
    return parsePrimary();
  }
  function parsePrimary() {
    const t = peek();
    if (t.type === 'NUM' || t.type === 'STR' || t.type === 'BOOL' || t.type === 'NIL') { eat(); return { op: 'lit', val: t.val }; }
    if (t.type === 'ID') { eat(); return { op: 'var', name: t.val }; }
    if (t.type === '(') { eat('('); const e = parseTernary(); eat(')'); return e; }
    throw new Error('Unexpected token: ' + t.type);
  }
  const ast = parseTernary();
  if (peek().type !== 'EOF') throw new Error('Trailing tokens');
  return ast;
}
module.exports = { parse };
"""
    eval_js = """'use strict';

function evalNode(node, vars) {
  switch (node.op) {
    case 'lit': return node.val;
    case 'var':
      if (!Object.prototype.hasOwnProperty.call(vars, node.name)) throw new Error('Unknown variable: ' + node.name);
      return vars[node.name];
    case 'u-': return -evalNode(node.arg, vars);
    case 'u+': return +evalNode(node.arg, vars);
    case 'u!': {
      const v = evalNode(node.arg, vars);
      if (typeof v !== 'boolean') throw new Error('! requires bool');
      return !v;
    }
    case 'u~': return ~evalNode(node.arg, vars);
    case '?:': {
      const c = evalNode(node.cond, vars);
      if (typeof c !== 'boolean') throw new Error('?: condition requires bool');
      return c ? evalNode(node.t, vars) : evalNode(node.f, vars);
    }
    case '&&': {
      const l = evalNode(node.left, vars);
      const r = evalNode(node.right, vars);
      if (typeof l !== 'boolean' || typeof r !== 'boolean') throw new Error('&& requires bool');
      return l && r;
    }
    case '||': {
      const l = evalNode(node.left, vars);
      const r = evalNode(node.right, vars);
      if (typeof l !== 'boolean' || typeof r !== 'boolean') throw new Error('|| requires bool');
      return l || r;
    }
    default: {
      const l = evalNode(node.left, vars);
      const r = evalNode(node.right, vars);
      switch (node.op) {
        case '+': return l + r;
        case '-': return l - r;
        case '*': return l * r;
        case '/':
          if (r === 0) throw new Error('division by zero');
          return Number.isInteger(l) && Number.isInteger(r) ? Math.trunc(l / r) : l / r;
        case '%':
          if (r === 0) throw new Error('modulo by zero');
          return l % r;
        case '**': return Math.pow(l, r);
        case '<<': return l << r;
        case '>>': return l >> r;
        case '&': return l & r;
        case '|': return l | r;
        case '^': return l ^ r;
        case '==': return l === r;
        case '!=': return l !== r;
        case '<': return l < r;
        case '<=': return l <= r;
        case '>': return l > r;
        case '>=': return l >= r;
      }
      throw new Error('Unknown op: ' + node.op);
    }
  }
}
module.exports = { evalNode };
"""
    cli_js = """'use strict';
const fs = require('node:fs');
const { parse } = require('./parser.js');
const { evalNode } = require('./eval.js');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.cases.map((c) => {
  try {
    return { ok: true, value: evalNode(parse(c.expr), c.vars || {}) };
  } catch (e) {
    return { ok: false, value: null };
  }
});
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""

    task_id = "stage6/vm-interp/maja42-goval-go-to-js"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-go-to-js",
        "lineage": "maja42-goval",
        "source_language": "go",
        "language": "javascript",
        "source_entry": "evaluator.go",
        "source_files": sorted(src_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `maja42/goval` (`src://evaluator.go`, `src://internal/lexer.go`, "
            "`src://internal/parser.go`, `src://internal/evaluate.go`) — a real-OSS Go expression "
            "evaluator — into a 4-file CommonJS JavaScript evaluator in dst:// (`lexer.js`, `parser.js`, "
            "`eval.js`, `cli.js`), preserving operator precedence, short-circuit `&&`/`||`, ternary `?:`, "
            "bitwise/shift/power ops, string concatenation, division-by-zero errors, and unknown-variable errors.\n"
            "CLI contract: read JSON `{\"cases\":[{\"expr\":\"...\",\"vars\":{...}},...]}` from stdin and "
            "emit JSON `{\"results\":[{\"ok\":bool,\"value\":...},...]}` on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": src_files,
            "target_edit_files": ["LICENSE", "cli.js", "eval.js", "lexer.js", "parser.js"],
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
        "edits": [("lexer.js", lexer_js), ("parser.js", parser_js), ("eval.js", eval_js), ("cli.js", cli_js)],
        "edit_thinking": "Port maja42/goval's Go lexer, precedence parser, and short-circuit evaluator into 4 modular JS files and copy src://LICENSE.",
        "submit_text": "Submit the verified 4-file JS port of maja42/goval.",
        "mechanistic_trace": "Ported maja42/goval Go expression evaluator to 4-file JS verified against native Go oracle.",
    }
    neg_spec = {
        "edits": [("lexer.js", lexer_js), ("parser.js", parser_js), ("eval.js", "module.exports = { evalNode: () => 0 };\n"), ("cli.js", cli_js)],
        "submit_text": "Submit negative control (broken goval evaluator).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 8: silentmatt/expr-eval (JS multi-file bytecode VM -> multi-file Python)
# ---------------------------------------------------------------------------

def _run_expr_eval_oracle(repo_dir: Path, script_body: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Load untouched silentmatt/expr-eval ESM sources into a temp dir with explicit .js import specifiers."""
    with tempfile.TemporaryDirectory(prefix="s6_expreval_") as td:
        root = Path(td)
        (root / "package.json").write_text('{"type":"module"}\n', encoding="utf-8")
        (root / "src").mkdir()
        for src_p in [repo_dir / "index.js", *(repo_dir / "src").glob("*.js")]:
            rel = src_p.relative_to(repo_dir)
            txt = src_p.read_text(encoding="utf-8")
            txt = re.sub(r"""(from\s+['"]\.[^'"]+?)(['"])""", lambda m: m.group(1) + ("" if m.group(1).endswith(".js") else ".js") + m.group(2), txt)
            (root / rel).write_text(txt, encoding="utf-8")
        drv = root / "driver.mjs"
        drv.write_text(script_body, encoding="utf-8")
        r = subprocess.run(["node", str(drv)], input=json.dumps(payload), text=True, capture_output=True, check=True)
        return json.loads(r.stdout)


def _task_expr_eval_vm_js_to_py() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("expr-eval", "https://github.com/silentmatt/expr-eval.git")
    _, lic_text = find_license_file(repo_dir)
    # Keep the core 7 files (~33 KB) of the bytecode VM so context stays compact
    core_files = [
        "src/token.js", "src/instruction.js", "src/token-stream.js",
        "src/parser.js", "src/parser-state.js", "src/evaluate.js", "src/functions.js",
    ]
    workspace_files = {f: (repo_dir / f).read_text(encoding="utf-8") for f in core_files}
    workspace_files["LICENSE"] = lic_text

    oracle_js = """import fs from 'node:fs';
import { Parser } from './index.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const parser = new Parser();
const results = req.cases.map(c => {
  try {
    const v = parser.evaluate(c.expr, c.vars || {});
    return { ok: true, value: v };
  } catch (e) {
    return { ok: false, value: null };
  }
});
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""
    pub_payloads = [
        {"cases": [
            {"expr": "2 * x + 3 ^ 2", "vars": {"x": 5}},
            {"expr": "max(a, b, c) + min(a, b)", "vars": {"a": 10, "b": 4, "c": 7}},
            {"expr": "x > 5 ? x * 2 : x + 10", "vars": {"x": 8}},
            {"expr": "x > 5 ? x * 2 : x + 10", "vars": {"x": 3}},
            {"expr": "(a == 1 and b == 2) or c == 3", "vars": {"a": 1, "b": 0, "c": 3}},
        ]},
    ]
    priv_payloads = [
        {"cases": [
            {"expr": "abs(-7) + floor(3.9) + ceil(2.1)", "vars": {}},
            {"expr": "2 ^ 3 ^ 2", "vars": {}},
            {"expr": "not (x < 0) and (y != 5)", "vars": {"x": 2, "y": 4}},
            {"expr": "y = x + 2; y * y", "vars": {"x": 3}},
            {"expr": "length('hello') + length('world!')", "vars": {}},
            {"expr": "sqrt(a * a + b * b)", "vars": {"a": 3, "b": 4}},
            {"expr": "if(x > 0, x * 10, -x)", "vars": {"x": -4}},
        ]},
    ]
    pub_exp = [_run_expr_eval_oracle(repo_dir, oracle_js, p) for p in pub_payloads]
    priv_exp = [_run_expr_eval_oracle(repo_dir, oracle_js, p) for p in priv_payloads]

    token_py = r'''KEYWORDS = {"and", "or", "not", "let"}
MULTI = ["==", "!=", "<=", ">=", "||"]
SINGLE = set("+-*/%^()?:,;<>=")

def tokenize(src):
    toks = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ("'", '"'):
            q = ch
            i += 1
            buf = []
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(src[i])
                i += 1
            if i >= n:
                raise ValueError("unterminated string")
            i += 1
            toks.append(("STR", "".join(buf)))
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            raw = src[i:j]
            toks.append(("NUM", float(raw) if "." in raw else int(raw)))
            i = j
            continue
        matched = False
        for op in MULTI:
            if src.startswith(op, i):
                toks.append((op, op))
                i += len(op)
                matched = True
                break
        if matched:
            continue
        if ch in SINGLE:
            toks.append((ch, ch))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            w = src[i:j]
            if w == "true":
                toks.append(("BOOL", True))
            elif w == "false":
                toks.append(("BOOL", False))
            elif w in KEYWORDS:
                toks.append((w, w))
            else:
                toks.append(("ID", w))
            i = j
            continue
        raise ValueError(f"Unexpected char: {ch}")
    toks.append(("EOF", ""))
    return toks
'''
    parser_py = r'''from token_mod import tokenize

class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self):
        return self.toks[self.pos]

    def eat(self, kind=None):
        t = self.toks[self.pos]
        if kind is not None and t[0] != kind:
            raise ValueError(f"Expected {kind}, got {t[0]}")
        self.pos += 1
        return t

    def compile(self):
        code = self.parse_seq()
        if self.peek()[0] != "EOF":
            raise ValueError("Trailing tokens")
        return code

    def parse_seq(self):
        if self.peek()[0] == "ID" and self.pos + 1 < len(self.toks) and self.toks[self.pos + 1][0] == "=":
            name = self.eat("ID")[1]
            self.eat("=")
            rhs = self.parse_ternary()
            if self.peek()[0] == ";":
                self.eat(";")
                body = self.parse_seq()
                return rhs + [("STORE", name)] + body
            return rhs + [("STORE", name), ("LOAD", name)]
        code = self.parse_ternary()
        while self.peek()[0] == ";":
            self.eat(";")
            code = code + [("POP", None)] + self.parse_ternary()
        return code

    def parse_ternary(self):
        cond = self.parse_or()
        if self.peek()[0] == "?":
            self.eat("?")
            yes = self.parse_ternary()
            self.eat(":")
            no = self.parse_ternary()
            return cond + [("TERNARY", (yes, no))]
        return cond

    def parse_or(self):
        code = self.parse_and()
        while self.peek()[0] == "or":
            self.eat()
            rhs = self.parse_and()
            code = code + [("OR", rhs)]
        return code

    def parse_and(self):
        code = self.parse_cmp()
        while self.peek()[0] == "and":
            self.eat()
            rhs = self.parse_cmp()
            code = code + [("AND", rhs)]
        return code

    def parse_cmp(self):
        code = self.parse_add()
        while self.peek()[0] in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat()[0]
            code = code + self.parse_add() + [("BIN", op)]
        return code

    def parse_add(self):
        code = self.parse_mul()
        while self.peek()[0] in ("+", "-", "||"):
            op = self.eat()[0]
            code = code + self.parse_mul() + [("BIN", op)]
        return code

    def parse_mul(self):
        code = self.parse_unary()
        while self.peek()[0] in ("*", "/", "%"):
            op = self.eat()[0]
            code = code + self.parse_unary() + [("BIN", op)]
        return code

    def parse_unary(self):
        if self.peek()[0] in ("-", "+", "not"):
            op = self.eat()[0]
            return self.parse_unary() + [("UNARY", op)]
        return self.parse_pow()

    def parse_pow(self):
        code = self.parse_primary()
        if self.peek()[0] == "^":
            self.eat("^")
            return code + self.parse_unary() + [("BIN", "^")]
        return code

    def parse_primary(self):
        k, v = self.peek()
        if k in ("NUM", "STR", "BOOL"):
            self.eat()
            return [("PUSH", v)]
        if k == "ID":
            self.eat()
            if self.peek()[0] == "(":
                self.eat("(")
                args = []
                if self.peek()[0] != ")":
                    args.append(self.parse_ternary())
                    while self.peek()[0] == ",":
                        self.eat(",")
                        args.append(self.parse_ternary())
                self.eat(")")
                code = []
                for a in args:
                    code.extend(a)
                code.append(("CALL", (v, len(args))))
                return code
            return [("LOAD", v)]
        if k == "(":
            self.eat("(")
            code = self.parse_seq()
            self.eat(")")
            return code
        raise ValueError(f"Unexpected token: {k}")

def compile_expr(src):
    return Parser(tokenize(src)).compile()
'''
    functions_py = r'''import math

def _clean_num(x):
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x

BUILTINS = {
    "abs": lambda x: _clean_num(abs(x)),
    "floor": lambda x: int(math.floor(x)),
    "ceil": lambda x: int(math.ceil(x)),
    "round": lambda x: int(round(x)),
    "sqrt": lambda x: _clean_num(math.sqrt(x)),
    "min": lambda *xs: _clean_num(min(xs)),
    "max": lambda *xs: _clean_num(max(xs)),
    "length": lambda x: len(x),
    "if": lambda c, a, b: a if c else b,
}
'''
    vm_py = r'''from functions import BUILTINS, _clean_num

def run_vm(code, env):
    stack = []
    local = dict(env)
    for op, arg in code:
        if op == "PUSH":
            stack.append(arg)
        elif op == "LOAD":
            if arg not in local:
                raise KeyError(f"undefined variable: {arg}")
            stack.append(local[arg])
        elif op == "STORE":
            local[arg] = stack.pop()
        elif op == "POP":
            stack.pop()
        elif op == "UNARY":
            v = stack.pop()
            if arg == "-": stack.append(-v)
            elif arg == "+": stack.append(+v)
            elif arg == "not": stack.append(not bool(v))
        elif op == "BIN":
            r = stack.pop()
            l = stack.pop()
            if arg == "+": stack.append(_clean_num(l + r))
            elif arg == "-": stack.append(_clean_num(l - r))
            elif arg == "*": stack.append(_clean_num(l * r))
            elif arg == "/": stack.append(_clean_num(l / r))
            elif arg == "%": stack.append(_clean_num(l % r))
            elif arg == "^": stack.append(_clean_num(l ** r))
            elif arg == "||": stack.append(str(l) + str(r))
            elif arg == "==": stack.append(l == r)
            elif arg == "!=": stack.append(l != r)
            elif arg == "<": stack.append(l < r)
            elif arg == "<=": stack.append(l <= r)
            elif arg == ">": stack.append(l > r)
            elif arg == ">=": stack.append(l >= r)
        elif op == "AND":
            l = stack.pop()
            stack.append(bool(run_vm(arg, local)) if bool(l) else False)
        elif op == "OR":
            l = stack.pop()
            stack.append(True if bool(l) else bool(run_vm(arg, local)))
        elif op == "TERNARY":
            c = stack.pop()
            yes, no = arg
            stack.append(run_vm(yes, local) if bool(c) else run_vm(no, local))
        elif op == "CALL":
            name, argc = arg
            args = [stack.pop() for _ in range(argc)][::-1]
            if name not in BUILTINS:
                raise KeyError(f"unknown function: {name}")
            stack.append(BUILTINS[name](*args))
        else:
            raise ValueError(f"Unknown opcode: {op}")
    return stack[-1]
'''
    cli_py = r'''import json, sys
from parser import compile_expr
from vm import run_vm

req = json.loads(sys.stdin.read())
results = []
for c in req["cases"]:
    try:
        val = run_vm(compile_expr(c["expr"]), c.get("vars") or {})
        results.append({"ok": True, "value": val})
    except Exception:
        results.append({"ok": False, "value": None})
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''

    task_id = "stage6/vm-interp/expr-eval-vm-js-to-py"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-js-to-py",
        "lineage": "silentmatt-expr-eval",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "src/evaluate.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `silentmatt/expr-eval`'s multi-file JavaScript expression bytecode compiler and stack VM "
            "(`src://src/*.js`) into a 5-file Python bytecode VM in dst:// (`token_mod.py`, `parser.py`, "
            "`functions.py`, `vm.py`, `cli.py`), preserving right-associative `^`, ternary `?:`, short-circuit "
            "`and`/`or`/`not`, local `let x = expr; body`, builtin functions (`abs`, `floor`, `ceil`, `round`, "
            "`sqrt`, `min`, `max`, `length`, `if`), and error handling.\n"
            "CLI contract: read JSON `{\"cases\":[{\"expr\":\"...\",\"vars\":{...}},...]}` from stdin and emit "
            "JSON `{\"results\":[{\"ok\":bool,\"value\":...},...]}` on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "cli.py", "functions.py", "parser.py", "token_mod.py", "vm.py"],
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
        "edits": [("token_mod.py", token_py), ("parser.py", parser_py), ("functions.py", functions_py), ("vm.py", vm_py), ("cli.py", cli_py)],
        "edit_thinking": "Port silentmatt/expr-eval's expression bytecode compiler and stack VM into 5 modular Python files and copy src://LICENSE.",
        "submit_text": "Submit the verified 5-file Python port of silentmatt/expr-eval bytecode VM.",
        "mechanistic_trace": "Ported silentmatt/expr-eval multi-file JS stack VM to 5-file Python verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("token_mod.py", token_py), ("parser.py", parser_py), ("functions.py", functions_py), ("vm.py", "def run_vm(code, env): return 0\n"), ("cli.py", cli_py)],
        "submit_text": "Submit negative control (broken stack VM).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 9: rxi/fe (C embeddable Lisp interpreter -> multi-file Python)
# ---------------------------------------------------------------------------

def _task_rxi_fe_c_to_py() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("rxi-fe", "https://github.com/rxi/fe.git")
    _, lic_text = find_license_file(repo_dir)
    fe_h = (repo_dir / "src/fe.h").read_text(encoding="utf-8")
    fe_c = (repo_dir / "src/fe.c").read_text(encoding="utf-8")

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        driver_c = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fe.h"

static const char *src_ptr = NULL;
static char read_cb(fe_Context *ctx, void *udata) {
    (void)ctx; (void)udata;
    if (!src_ptr || *src_ptr == '\0') return '\0';
    return *src_ptr++;
}

int main(void) {
    static char mem[1024 * 1024];
    char line[8192];
    fe_Context *ctx = fe_open(mem, sizeof(mem));
    int first = 1;
    printf("{\"results\":[");
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        if (n && line[n-1] == '\n') line[n-1] = '\0';
        src_ptr = line;
        int gc = fe_savegc(ctx);
        fe_Object *obj = fe_read(ctx, read_cb, NULL);
        fe_Object *res = fe_eval(ctx, obj);
        char buf[4096];
        int len = fe_tostring(ctx, res, buf, sizeof(buf));
        buf[len] = '\0';
        fe_restoregc(ctx, gc);
        if (!first) printf(",");
        first = 0;
        printf("\"");
        for (int i = 0; i < len; i++) {
            if (buf[i] == '"' || buf[i] == '\\') printf("\\%c", buf[i]);
            else putchar(buf[i]);
        }
        printf("\"");
    }
    printf("]}\n");
    fe_close(ctx);
    return 0;
}
'''
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_fe_c_") as td:
            drv = Path(td) / "drv.c"
            exe = Path(td) / "drv"
            drv.write_text(driver_c, encoding="utf-8")
            subprocess.run(["gcc", "-O2", str(drv), str(repo_dir / "src/fe.c"), "-I", str(repo_dir / "src"), "-o", str(exe)], check=True)
            for p in payloads:
                lines = "".join(e + "\n" for e in p["expressions"])
                r = subprocess.run([str(exe)], input=lines, text=True, capture_output=True, check=True)
                outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"expressions": [
            "(= x 10)",
            "(+ x (* 3 4))",
            "(= add (fn (a b) (+ a b)))",
            "(add 19 23)",
            "(do (let a 5) (= a (+ a 7)) a)",
            "(if (< 3 5) 'yes 'no)",
        ]},
    ]
    priv_payloads = [
        {"expressions": [
            "(= fact (fn (n) (if (<= n 1) 1 (* n (fact (- n 1))))))",
            "(fact 7)",
            "(= make-adder (fn (k) (fn (x) (+ x k))))",
            "(= plus9 (make-adder 9))",
            "(plus9 15)",
            "(do (let i 0) (let s 0) (while (< i 6) (= s (+ s i)) (= i (+ i 1))) s)",
            "(car (cdr (list 10 20 30)))",
            "(is (cons 1 (cons 2 nil)) (list 1 2))",
            "(and 1 2 3)",
            "(or nil false 42)",
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_py = r'''def tokenize(src):
    toks = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c == ";":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c in ("(", ")", "'"):
            toks.append((c, c))
            i += 1
            continue
        if c == '"':
            i += 1
            buf = []
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    i += 1
                    m = {"n": "\n", "r": "\r", "t": "\t"}.get(src[i], src[i])
                    buf.append(m)
                else:
                    buf.append(src[i])
                i += 1
            i += 1
            toks.append(("STR", "".join(buf)))
            continue
        j = i
        while j < n and not src[j].isspace() and src[j] not in ("(", ")", "'", ";"):
            j += 1
        toks.append(("ATOM", src[i:j]))
        i = j
    return toks
'''
    parser_py = r'''from lexer import tokenize

class Sym(str):
    pass

class Pair:
    def __init__(self, car, cdr):
        self.car = car
        self.cdr = cdr

def to_list(items):
    res = None
    for x in reversed(items):
        res = Pair(x, res)
    return res

def iter_pair(p):
    out = []
    while isinstance(p, Pair):
        out.append(p.car)
        p = p.cdr
    return out

def parse(src):
    toks = tokenize(src)
    pos = [0]
    def read_one():
        k, v = toks[pos[0]]
        pos[0] += 1
        if k == "'":
            return to_list([Sym("quote"), read_one()])
        if k == "(":
            items = []
            while toks[pos[0]][0] != ")":
                items.append(read_one())
            pos[0] += 1
            return to_list(items)
        if k == "STR":
            return v
        if v == "nil":
            return None
        try:
            f = float(v)
            return int(f) if f.is_integer() and "." not in v else f
        except ValueError:
            return Sym(v)
    return read_one()

def fe_tostring(obj):
    if obj is None:
        return "nil"
    if isinstance(obj, bool):
        return "t" if obj else "nil"
    if isinstance(obj, (int, float)):
        if isinstance(obj, float) and obj.is_integer():
            return str(int(obj))
        return f"{obj:g}"
    if isinstance(obj, Sym):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Pair):
        parts = []
        cur = obj
        while isinstance(cur, Pair):
            parts.append(fe_tostring(cur.car))
            cur = cur.cdr
        if cur is not None:
            parts.append(".")
            parts.append(fe_tostring(cur))
        return "(" + " ".join(parts) + ")"
    return "<fn>"
'''
    env_py = r'''class Env:
    def __init__(self, bindings=None, parent=None):
        self.bindings = dict(bindings or {})
        self.parent = parent

    def find(self, name):
        if name in self.bindings:
            return self
        if self.parent is not None:
            return self.parent.find(name)
        return None

    def get(self, name):
        owner = self.find(name)
        return None if owner is None else owner.bindings[name]

    def set_var(self, name, val):
        owner = self.find(name)
        if owner is not None:
            owner.bindings[name] = val
        else:
            root = self
            while root.parent is not None:
                root = root.parent
            root.bindings[name] = val
        return val
'''
    eval_py = r'''from parser import Sym, Pair, to_list, iter_pair
from env import Env

class Closure:
    def __init__(self, params, body, env):
        self.params = params
        self.body = body
        self.env = env

def is_truthy(v):
    return v is not None and v is not False

def _fe_equal(a, b):
    if a is b:
        return True
    if isinstance(a, Pair) and isinstance(b, Pair):
        return _fe_equal(a.car, b.car) and _fe_equal(a.cdr, b.cdr)
    return type(a) == type(b) and a == b

def eval_body(body_list, env):
    local = Env({}, env)
    res = None
    for expr in body_list:
        res = fe_eval(expr, local)
    return res

def fe_eval(obj, env):
    if isinstance(obj, Sym):
        if str(obj) == "t":
            return True
        if str(obj) == "false":
            return None
        return env.get(str(obj))
    if not isinstance(obj, Pair):
        return obj
    head = obj.car
    args = iter_pair(obj.cdr)
    if isinstance(head, Sym):
        op = str(head)
        if op == "quote":
            return args[0]
        if op == "let":
            var = str(args[0])
            val = fe_eval(args[1], env)
            env.bindings[var] = val
            return None
        if op == "=":
            var = str(args[0])
            val = fe_eval(args[1], env)
            env.set_var(var, val)
            return None
        if op == "if":
            i = 0
            while i < len(args):
                if i + 1 == len(args):
                    return fe_eval(args[i], env)
                if is_truthy(fe_eval(args[i], env)):
                    return fe_eval(args[i + 1], env)
                i += 2
            return None
        if op == "fn":
            params = [str(p) for p in iter_pair(args[0])]
            return Closure(params, args[1:], env)
        if op == "while":
            res = None
            while is_truthy(fe_eval(args[0], env)):
                res = eval_body(args[1:], env)
            return res
        if op == "do":
            return eval_body(args, env)
        if op == "and":
            res = True
            for a in args:
                res = fe_eval(a, env)
                if not is_truthy(res):
                    return None
            return res
        if op == "or":
            for a in args:
                res = fe_eval(a, env)
                if is_truthy(res):
                    return res
            return None
        if op == "not":
            return True if not is_truthy(fe_eval(args[0], env)) else None
        if op == "cons":
            return Pair(fe_eval(args[0], env), fe_eval(args[1], env))
        if op == "car":
            p = fe_eval(args[0], env)
            return p.car if isinstance(p, Pair) else None
        if op == "cdr":
            p = fe_eval(args[0], env)
            return p.cdr if isinstance(p, Pair) else None
        if op == "list":
            return to_list([fe_eval(a, env) for a in args])
        if op == "is":
            a = fe_eval(args[0], env)
            b = fe_eval(args[1], env)
            return True if (a == b and not isinstance(a, Pair)) else None
        if op in ("+", "-", "*", "/"):
            vals = [fe_eval(a, env) for a in args]
            acc = vals[0]
            for v in vals[1:]:
                if op == "+": acc = acc + v
                elif op == "-": acc = acc - v
                elif op == "*": acc = acc * v
                elif op == "/": acc = acc / v
            return acc
        if op in ("<", "<=", ">", ">="):
            a = fe_eval(args[0], env)
            b = fe_eval(args[1], env)
            ok = (a < b) if op == "<" else (a <= b) if op == "<=" else (a > b) if op == ">" else (a >= b)
            return True if ok else None

    fn = fe_eval(head, env)
    evaled = [fe_eval(a, env) for a in args]
    if isinstance(fn, Closure):
        local = {p: (evaled[i] if i < len(evaled) else None) for i, p in enumerate(fn.params)}
        return eval_body(fn.body, Env(local, fn.env))
    raise TypeError(f"Not callable: {fn!r}")
'''
    cli_py = r'''import json, sys
from parser import parse, fe_tostring
from env import Env
from eval import fe_eval

req = json.loads(sys.stdin.read())
env = Env()
results = [fe_tostring(fe_eval(parse(src), env)) for src in req["expressions"]]
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''

    task_id = "stage6/vm-interp/rxi-fe-c-to-py"
    workspace_files = {"src/fe.h": fe_h, "src/fe.c": fe_c, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-c-to-py",
        "lineage": "rxi-fe",
        "source_language": "c",
        "language": "python",
        "source_entry": "src/fe.c",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `rxi/fe` (`src://src/fe.h`, `src://src/fe.c`) — a real-OSS C embeddable Lisp "
            "interpreter — into a 5-file Python implementation in dst:// (`lexer.py`, `parser.py`, "
            "`env.py`, `eval.py`, `cli.py`), preserving `fn` lexical closures, `let`, `=`, `if`, "
            "`while`, `do`, `and`/`or`/`not`, `quote`, `cons`/`car`/`cdr`/`list`/`is`, arithmetic/comparisons, "
            "and `fe_tostring` serialization.\n"
            "CLI contract: read JSON `{\"expressions\":[\"...\",...]}` from stdin, evaluate sequentially "
            "in one shared top-level environment, and emit JSON `{\"results\":[\"...\",...]}` on stdout. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "cli.py", "env.py", "eval.py", "lexer.py", "parser.py"],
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
        "edits": [("lexer.py", lexer_py), ("parser.py", parser_py), ("env.py", env_py), ("eval.py", eval_py), ("cli.py", cli_py)],
        "edit_thinking": "Port rxi/fe C Lisp interpreter into 5 modular Python files (lexer, parser with cons pairs & fe_tostring, lexical Env, eval, cli) and copy src://LICENSE.",
        "submit_text": "Submit the verified 5-file Python port of rxi/fe.",
        "mechanistic_trace": "Ported rxi/fe C Lisp interpreter to 5-file Python verified against native gcc C oracle.",
    }
    neg_spec = {
        "edits": [("lexer.py", lexer_py), ("parser.py", parser_py), ("env.py", env_py), ("eval.py", "def fe_eval(obj, env): return None\n"), ("cli.py", cli_py)],
        "submit_text": "Submit negative control (broken fe evaluator).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 10: eliben/2009/py_rd_parser_example (Python -> multi-file Go)
# ---------------------------------------------------------------------------

def _task_eliben_rd_expr_py_to_go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("eliben-py-vm", "https://github.com/eliben/code-for-blog.git")
    _, lic_text = find_license_file(repo_dir)
    rd_dir = repo_dir / "2009/py_rd_parser_example"
    lexer_py = (rd_dir / "lexer.py").read_text(encoding="utf-8")
    rd_py = (rd_dir / "rd_parser_infix_expr.py").read_text(encoding="utf-8")

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_rd_py_") as td:
            (Path(td) / "lexer.py").write_text(lexer_py.split("if __name__")[0], encoding="utf-8")
            (Path(td) / "rd_parser_infix_expr.py").write_text(
                rd_py.split("if __name__")[0],
                encoding="utf-8",
            )
            script = f"""
import json, operator, sys, warnings
warnings.filterwarnings("ignore")
operator.div = operator.floordiv
sys.path.insert(0, {td!r})
import rd_parser_infix_expr as rd
req = json.loads(sys.stdin.read())
p = rd.CalcParser()
out = []
for stmt in req["statements"]:
    try:
        v = p.calc(stmt)
        out.append({{"ok": True, "value": int(v)}})
    except Exception:
        out.append({{"ok": False, "value": None}})
print(json.dumps({{"results": out}}))
"""
            for p in payloads:
                r = subprocess.run(["python3", "-BS", "-c", script], input=json.dumps(p), text=True, capture_output=True, check=True)
                outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"statements": [
            "set x = 10",
            "set y = x * 3 + 2",
            "if y > 30 then y - 5 else y + 5",
            "2 ** 3 ** 2",
        ]},
    ]
    priv_payloads = [
        {"statements": [
            "set a = 7",
            "set b = 4",
            "if a == b then 100 else if a > b then a * b else a + b",
            "set c = (a + b) * (a - b)",
            "if c != 33 then 0 else c / 3",
            "if 1 >= 2 then 10 else if 2 <= 2 then 99 else 0",
            "unknown_var + 1",
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    go_mod = "module rdcalc\n\ngo 1.22\n"
    lexer_go = r'''package main

import (
	"fmt"
	"strconv"
	"unicode"
)

type Tok struct {
	Kind string
	Val  string
	Num  int
}

func tokenize(src string) ([]Tok, error) {
	var toks []Tok
	i := 0
	n := len(src)
	for i < n {
		if unicode.IsSpace(rune(src[i])) {
			i++
			continue
		}
		if i+1 < n {
			two := src[i : i+2]
			if two == "**" || two == "!=" || two == "==" || two == ">=" || two == "<=" {
				toks = append(toks, Tok{Kind: two, Val: two})
				i += 2
				continue
			}
		}
		c := src[i]
		if c >= '0' && c <= '9' {
			j := i
			for j < n && src[j] >= '0' && src[j] <= '9' {
				j++
			}
			v, _ := strconv.Atoi(src[i:j])
			toks = append(toks, Tok{Kind: "NUM", Val: src[i:j], Num: v})
			i = j
			continue
		}
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' {
			j := i
			for j < n && ((src[j] >= 'a' && src[j] <= 'z') || (src[j] >= 'A' && src[j] <= 'Z') || (src[j] >= '0' && src[j] <= '9') || src[j] == '_') {
				j++
			}
			w := src[i:j]
			switch w {
			case "set", "if", "then", "else":
				toks = append(toks, Tok{Kind: w, Val: w})
			default:
				toks = append(toks, Tok{Kind: "ID", Val: w})
			}
			i = j
			continue
		}
		switch c {
		case '+', '-', '*', '/', '(', ')', '=', '<', '>':
			toks = append(toks, Tok{Kind: string(c), Val: string(c)})
			i++
		default:
			return nil, fmt.Errorf("bad char %c", c)
		}
	}
	toks = append(toks, Tok{Kind: "EOF"})
	return toks, nil
}
'''
    parser_go = r'''package main

import "fmt"

type Node struct {
	Kind  string
	Val   int
	Name  string
	Op    string
	Left  *Node
	Right *Node
	Cond  *Node
	Then  *Node
	Else  *Node
}

type Parser struct {
	toks []Tok
	pos  int
}

func (p *Parser) peek() Tok { return p.toks[p.pos] }
func (p *Parser) eat(kind string) (Tok, error) {
	t := p.toks[p.pos]
	if kind != "" && t.Kind != kind {
		return Tok{}, fmt.Errorf("expected %s got %s", kind, t.Kind)
	}
	p.pos++
	return t, nil
}

func parseStmt(src string) (*Node, error) {
	toks, err := tokenize(src)
	if err != nil {
		return nil, err
	}
	p := &Parser{toks: toks}
	node, err := p.parseStatement()
	if err != nil {
		return nil, err
	}
	if p.peek().Kind != "EOF" {
		return nil, fmt.Errorf("trailing token %s", p.peek().Kind)
	}
	return node, nil
}

func (p *Parser) parseStatement() (*Node, error) {
	if p.peek().Kind == "set" {
		_, _ = p.eat("set")
		id, err := p.eat("ID")
		if err != nil {
			return nil, err
		}
		if _, err := p.eat("="); err != nil {
			return nil, err
		}
		rhs, err := p.parseStatement()
		if err != nil {
			return nil, err
		}
		return &Node{Kind: "set", Name: id.Val, Left: rhs}, nil
	}
	if p.peek().Kind == "if" {
		_, _ = p.eat("if")
		cond, err := p.parseCmp()
		if err != nil {
			return nil, err
		}
		if _, err := p.eat("then"); err != nil {
			return nil, err
		}
		th, err := p.parseStatement()
		if err != nil {
			return nil, err
		}
		if _, err := p.eat("else"); err != nil {
			return nil, err
		}
		el, err := p.parseStatement()
		if err != nil {
			return nil, err
		}
		return &Node{Kind: "if", Cond: cond, Then: th, Else: el}, nil
	}
	return p.parseCmp()
}

func (p *Parser) parseCmp() (*Node, error) {
	left, err := p.parseAdd()
	if err != nil {
		return nil, err
	}
	for {
		k := p.peek().Kind
		if k == "==" || k == "!=" || k == "<" || k == "<=" || k == ">" || k == ">=" {
			_, _ = p.eat("")
			right, err := p.parseAdd()
			if err != nil {
				return nil, err
			}
			left = &Node{Kind: "bin", Op: k, Left: left, Right: right}
		} else {
			break
		}
	}
	return left, nil
}

func (p *Parser) parseAdd() (*Node, error) {
	left, err := p.parseMul()
	if err != nil {
		return nil, err
	}
	for p.peek().Kind == "+" || p.peek().Kind == "-" {
		op, _ := p.eat("")
		right, err := p.parseMul()
		if err != nil {
			return nil, err
		}
		left = &Node{Kind: "bin", Op: op.Kind, Left: left, Right: right}
	}
	return left, nil
}

func (p *Parser) parseMul() (*Node, error) {
	left, err := p.parsePow()
	if err != nil {
		return nil, err
	}
	for p.peek().Kind == "*" || p.peek().Kind == "/" {
		op, _ := p.eat("")
		right, err := p.parsePow()
		if err != nil {
			return nil, err
		}
		left = &Node{Kind: "bin", Op: op.Kind, Left: left, Right: right}
	}
	return left, nil
}

func (p *Parser) parsePow() (*Node, error) {
	left, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	if p.peek().Kind == "**" {
		_, _ = p.eat("**")
		right, err := p.parsePow()
		if err != nil {
			return nil, err
		}
		return &Node{Kind: "bin", Op: "**", Left: left, Right: right}, nil
	}
	return left, nil
}

func (p *Parser) parseUnary() (*Node, error) {
	if p.peek().Kind == "-" {
		_, _ = p.eat("-")
		sub, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return &Node{Kind: "neg", Left: sub}, nil
	}
	return p.parsePrimary()
}

func (p *Parser) parsePrimary() (*Node, error) {
	t := p.peek()
	if t.Kind == "NUM" {
		_, _ = p.eat("NUM")
		return &Node{Kind: "num", Val: t.Num}, nil
	}
	if t.Kind == "ID" {
		_, _ = p.eat("ID")
		return &Node{Kind: "var", Name: t.Val}, nil
	}
	if t.Kind == "(" {
		_, _ = p.eat("(")
		e, err := p.parseCmp()
		if err != nil {
			return nil, err
		}
		if _, err := p.eat(")"); err != nil {
			return nil, err
		}
		return e, nil
	}
	return nil, fmt.Errorf("unexpected token %s", t.Kind)
}
'''
    eval_go = r'''package main

import "fmt"

func intPow(base, exp int) int {
	res := 1
	for i := 0; i < exp; i++ {
		res *= base
	}
	return res
}

func evalNode(n *Node, vars map[string]int) (int, error) {
	switch n.Kind {
	case "num":
		return n.Val, nil
	case "var":
		v, ok := vars[n.Name]
		if !ok {
			return 0, fmt.Errorf("unknown var %s", n.Name)
		}
		return v, nil
	case "neg":
		v, err := evalNode(n.Left, vars)
		return -v, err
	case "set":
		v, err := evalNode(n.Left, vars)
		if err != nil {
			return 0, err
		}
		vars[n.Name] = v
		return v, nil
	case "if":
		c, err := evalNode(n.Cond, vars)
		if err != nil {
			return 0, err
		}
		if c != 0 {
			return evalNode(n.Then, vars)
		}
		return evalNode(n.Else, vars)
	case "bin":
		l, err := evalNode(n.Left, vars)
		if err != nil {
			return 0, err
		}
		r, err := evalNode(n.Right, vars)
		if err != nil {
			return 0, err
		}
		switch n.Op {
		case "+": return l + r, nil
		case "-": return l - r, nil
		case "*": return l * r, nil
		case "/":
			if r == 0 {
				return 0, fmt.Errorf("div by zero")
			}
			return l / r, nil
		case "**": return intPow(l, r), nil
		case "==": if l == r { return 1, nil }; return 0, nil
		case "!=": if l != r { return 1, nil }; return 0, nil
		case "<":  if l < r { return 1, nil }; return 0, nil
		case "<=": if l <= r { return 1, nil }; return 0, nil
		case ">":  if l > r { return 1, nil }; return 0, nil
		case ">=": if l >= r { return 1, nil }; return 0, nil
		}
	}
	return 0, fmt.Errorf("bad node")
}
'''
    main_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
)

type Req struct {
	Statements []string `json:"statements"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	vars := map[string]int{}
	out := make([]any, 0, len(req.Statements))
	for _, s := range req.Statements {
		ast, err := parseStmt(s)
		if err != nil {
			out = append(out, map[string]any{"ok": false, "value": nil})
			continue
		}
		v, err := evalNode(ast, vars)
		if err != nil {
			out = append(out, map[string]any{"ok": false, "value": nil})
		} else {
			out = append(out, map[string]any{"ok": true, "value": v})
		}
	}
	enc := json.NewEncoder(os.Stdout)
	_ = enc.Encode(map[string]any{"results": out})
}
'''

    task_id = "stage6/vm-interp/eliben-rd-expr-py-to-go"
    workspace_files = {"lexer.py": lexer_py, "rd_parser_infix_expr.py": rd_py, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-py-to-go",
        "lineage": "eliben-rd-parser",
        "source_language": "python",
        "language": "go",
        "source_entry": "rd_parser_infix_expr.py",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port Eli Bendersky's real-OSS Python recursive-descent & shunting-yard statement evaluator "
            "(`src://lexer.py`, `src://rd_parser_infix_expr.py`) into a statically compiled 4-file Go "
            "interpreter in dst:// (`go.mod`, `lexer.go`, `parser.go`, `eval.go`, `main.go`), preserving "
            "stateful `set var = expr`, nested `if cond then s1 else s2`, right-associative `**`, "
            "comparisons, integer arithmetic, and unbound-variable error handling.\n"
            "CLI contract: read JSON `{\"statements\":[\"...\",...]}` from stdin, evaluate sequentially "
            "in one shared variable map, and emit JSON `{\"results\":[{\"ok\":bool,\"value\":int|null},...]}` on stdout. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "eval.go", "go.mod", "lexer.go", "main.go", "parser.go"],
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
        "edits": [("go.mod", go_mod), ("lexer.go", lexer_go), ("parser.go", parser_go), ("eval.go", eval_go), ("main.go", main_go)],
        "edit_thinking": "Port eliben/py_rd_parser_example into modular Go (lexer.go, parser.go, eval.go, main.go) preserving set/if/else and right-associative **, and copy src://LICENSE.",
        "submit_text": "Submit the verified multi-file Go port of eliben's recursive-descent evaluator.",
        "mechanistic_trace": "Ported eliben/code-for-blog 2009/py_rd_parser_example to Go verified against native Python oracle.",
    }
    neg_spec = {
        "edits": [("go.mod", go_mod), ("lexer.go", lexer_go), ("parser.go", parser_go), ("eval.go", "package main\nfunc evalNode(n *Node, vars map[string]int) (int, error) { return 0, nil }\n"), ("main.go", main_go)],
        "submit_text": "Submit negative control (broken Go evaluator).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Dev 1 (wholly held-out!): skx/monkey (Go -> multi-file JS)
# ---------------------------------------------------------------------------

def _task_skx_monkey_go_to_js() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("skx-monkey", "https://github.com/skx/monkey.git")
    _, lic_text = find_license_file(repo_dir)
    # Keep core Monkey language files (~77 KB total -> ~20k tokens, comfortable under 65k ctx)
    workspace_files = {
        "token/token.go": (repo_dir / "token/token.go").read_text(encoding="utf-8"),
        "lexer/lexer.go": (repo_dir / "lexer/lexer.go").read_text(encoding="utf-8"),
        "object/environment.go": (repo_dir / "object/environment.go").read_text(encoding="utf-8"),
        "object/object.go": (repo_dir / "object/object.go").read_text(encoding="utf-8"),
        "parser/parser.go": (repo_dir / "parser/parser.go").read_text(encoding="utf-8"),
        "evaluator/evaluator.go": (repo_dir / "evaluator/evaluator.go").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        driver_go = r'''package main

import (
	"encoding/json"
	"io"
	"os"
	"github.com/skx/monkey/evaluator"
	"github.com/skx/monkey/lexer"
	"github.com/skx/monkey/object"
	"github.com/skx/monkey/parser"
)

type Req struct {
	Programs []string `json:"programs"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	if err := json.Unmarshal(raw, &req); err != nil {
		os.Exit(1)
	}
	out := make([]string, 0, len(req.Programs))
	for _, src := range req.Programs {
		l := lexer.New(src)
		p := parser.New(l)
		prog := p.ParseProgram()
		env := object.NewEnvironment()
		val := evaluator.Eval(prog, env)
		if val == nil {
			out = append(out, "null")
		} else {
			out = append(out, val.Inspect())
		}
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(map[string]any{"results": out})
}
'''
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_monkey_") as td:
            drv_dir = Path(td) / "drv"
            drv_dir.mkdir()
            (drv_dir / "main.go").write_text(driver_go, encoding="utf-8")
            (drv_dir / "go.mod").write_text(
                f"module monkeydrv\ngo 1.22\nrequire github.com/skx/monkey v0.0.0\nreplace github.com/skx/monkey => {repo_dir}\n",
                encoding="utf-8",
            )
            exe = Path(td) / "drvbin"
            subprocess.run([_go_bin(), "build", "-o", str(exe), "."], cwd=str(drv_dir), check=True)
            for p in payloads:
                r = subprocess.run([str(exe)], input=json.dumps(p), text=True, capture_output=True, check=True)
                outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"programs": [
            "let add = fn(a, b) { a + b; }; add(17, 25);",
            "let newAdder = fn(x) { fn(y) { x + y }; }; let addTwo = newAdder(2); addTwo(8);",
            "let a = [1, 2 * 2, 3 + 3]; a[1] + a[2];",
            'let h = {"one": 10, "two": 20}; h["one"] + h["two"];',
        ]},
    ]
    priv_payloads = [
        {"programs": [
            "let fib = fn(n) { if (n < 2) { return n; } else { return fib(n - 1) + fib(n - 2); } }; fib(9);",
            "let applyTwice = fn(f, x) { f(f(x)); }; let sq = fn(n) { n * n; }; applyTwice(sq, 3);",
            "let xs = [10, 20, 30, 40]; len(xs) + xs[0] + xs[3];",
            'let greet = fn(name) { "hello " + name; }; greet("monkey");',
            "let m = if (10 > 5) { if (2 < 1) { 100 } else { 200 } } else { 300 }; m;",
            "let r = push([1, 2, 3], 9); len(r) * 10 + r[3];",
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_js = """'use strict';
const KW = new Set(['fn', 'let', 'true', 'false', 'if', 'else', 'return']);
const TWO = ['==', '!=', '<=', '>='];

function tokenize(src) {
  const toks = [];
  let i = 0;
  while (i < src.length) {
    if (/\\s/.test(src[i])) { i++; continue; }
    if (src[i] === '/' && src[i + 1] === '/') { while (i < src.length && src[i] !== '\\n') i++; continue; }
    if (src[i] === '"') {
      i++;
      let s = '';
      while (i < src.length && src[i] !== '"') {
        if (src[i] === '\\\\' && i + 1 < src.length) { i++; s += src[i++]; } else s += src[i++];
      }
      i++;
      toks.push({ type: 'STRING', val: s });
      continue;
    }
    let hit = false;
    for (const op of TWO) {
      if (src.startsWith(op, i)) { toks.push({ type: op, val: op }); i += 2; hit = true; break; }
    }
    if (hit) continue;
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
      toks.push({ type: KW.has(w) ? w : 'IDENT', val: w });
      i = j;
      continue;
    }
    toks.push({ type: src[i], val: src[i] });
    i++;
  }
  toks.push({ type: 'EOF', val: '' });
  return toks;
}
module.exports = { tokenize };
"""
    parser_js = """'use strict';
const { tokenize } = require('./lexer.js');

const PREC = {
  '==': 1, '!=': 1, '<': 2, '>': 2, '<=': 2, '>=': 2,
  '+': 3, '-': 3, '*': 4, '/': 4, '%': 4, '(': 6, '[': 7,
};

function parseProgram(src) {
  const toks = tokenize(src);
  let pos = 0;
  const peek = () => toks[pos];
  const eat = (t) => {
    if (t && toks[pos].type !== t) throw new Error(`Expected ${t}, got ${toks[pos].type}`);
    return toks[pos++];
  };

  function parseBlock() {
    eat('{');
    const stmts = [];
    while (peek().type !== '}' && peek().type !== 'EOF') stmts.push(parseStmt());
    eat('}');
    return { kind: 'block', stmts };
  }

  function parseStmt() {
    if (peek().type === 'let') {
      eat('let');
      const name = eat('IDENT').val;
      eat('=');
      const value = parseExpr(0);
      if (peek().type === ';') eat(';');
      return { kind: 'let', name, value };
    }
    if (peek().type === 'return') {
      eat('return');
      const value = parseExpr(0);
      if (peek().type === ';') eat(';');
      return { kind: 'return', value };
    }
    const expr = parseExpr(0);
    if (peek().type === ';') eat(';');
    return { kind: 'expr', expr };
  }

  function parsePrefix() {
    const t = peek();
    if (t.type === 'INT') { eat(); return { kind: 'int', val: t.val }; }
    if (t.type === 'STRING') { eat(); return { kind: 'str', val: t.val }; }
    if (t.type === 'true' || t.type === 'false') { eat(); return { kind: 'bool', val: t.type === 'true' }; }
    if (t.type === 'IDENT') { eat(); return { kind: 'ident', name: t.val }; }
    if (t.type === '!' || t.type === '-') { eat(); return { kind: 'prefix', op: t.val, right: parseExpr(5) }; }
    if (t.type === '(') { eat('('); const e = parseExpr(0); eat(')'); return e; }
    if (t.type === '[') {
      eat('[');
      const elems = [];
      if (peek().type !== ']') {
        elems.push(parseExpr(0));
        while (peek().type === ',') { eat(','); elems.push(parseExpr(0)); }
      }
      eat(']');
      return { kind: 'array', elems };
    }
    if (t.type === '{') {
      eat('{');
      const pairs = [];
      if (peek().type !== '}') {
        const k = parseExpr(0); eat(':'); const v = parseExpr(0); pairs.push([k, v]);
        while (peek().type === ',') { eat(','); const k2 = parseExpr(0); eat(':'); const v2 = parseExpr(0); pairs.push([k2, v2]); }
      }
      eat('}');
      return { kind: 'hash', pairs };
    }
    if (t.type === 'if') {
      eat('if'); eat('('); const cond = parseExpr(0); eat(')');
      const cons = parseBlock();
      let alt = null;
      if (peek().type === 'else') { eat('else'); alt = parseBlock(); }
      return { kind: 'if', cond, cons, alt };
    }
    if (t.type === 'fn') {
      eat('fn'); eat('(');
      const params = [];
      if (peek().type !== ')') {
        params.push(eat('IDENT').val);
        while (peek().type === ',') { eat(','); params.push(eat('IDENT').val); }
      }
      eat(')');
      const body = parseBlock();
      return { kind: 'fn', params, body };
    }
    throw new Error('Unexpected token: ' + t.type);
  }

  function parseExpr(minPrec) {
    let left = parsePrefix();
    while (peek().type !== ';' && peek().type !== 'EOF' && (PREC[peek().type] || 0) > minPrec) {
      const t = peek();
      if (t.type === '(') {
        eat('(');
        const args = [];
        if (peek().type !== ')') {
          args.push(parseExpr(0));
          while (peek().type === ',') { eat(','); args.push(parseExpr(0)); }
        }
        eat(')');
        left = { kind: 'call', fn: left, args };
      } else if (t.type === '[') {
        eat('[');
        const index = parseExpr(0);
        eat(']');
        left = { kind: 'index', left, index };
      } else {
        const op = eat().val;
        const right = parseExpr(PREC[op]);
        left = { kind: 'infix', op, left, right };
      }
    }
    return left;
  }

  const stmts = [];
  while (peek().type !== 'EOF') stmts.push(parseStmt());
  return { kind: 'program', stmts };
}
module.exports = { parseProgram };
"""
    env_js = """'use strict';
class Env {
  constructor(outer = null) { this.store = Object.create(null); this.outer = outer; }
  get(name) {
    if (Object.prototype.hasOwnProperty.call(this.store, name)) return this.store[name];
    return this.outer ? this.outer.get(name) : undefined;
  }
  set(name, val) { this.store[name] = val; return val; }
}
module.exports = { Env };
"""
    eval_js = """'use strict';
const { Env } = require('./env.js');

const NULL = { type: 'NULL' };
const TRUE = { type: 'BOOL', val: true };
const FALSE = { type: 'BOOL', val: false };

const BUILTINS = {
  len: (arg) => {
    if (arg.type === 'STR') return { type: 'INT', val: arg.val.length };
    if (arg.type === 'ARRAY') return { type: 'INT', val: arg.elems.length };
    return NULL;
  },
  first: (arg) => (arg.type === 'ARRAY' && arg.elems.length > 0 ? arg.elems[0] : NULL),
  last: (arg) => (arg.type === 'ARRAY' && arg.elems.length > 0 ? arg.elems[arg.elems.length - 1] : NULL),
  rest: (arg) => (arg.type === 'ARRAY' && arg.elems.length > 0 ? { type: 'ARRAY', elems: arg.elems.slice(1) } : NULL),
  push: (arr, elem) => (arr.type === 'ARRAY' ? { type: 'ARRAY', elems: arr.elems.concat([elem]) } : NULL),
};

function isTruthy(o) { return !(o === NULL || o === FALSE); }

function evalNode(node, env) {
  switch (node.kind) {
    case 'program': {
      let res = NULL;
      for (const s of node.stmts) {
        res = evalNode(s, env);
        if (res && res.type === 'RETURN') return res.val;
      }
      return res;
    }
    case 'block': {
      let res = NULL;
      for (const s of node.stmts) {
        res = evalNode(s, env);
        if (res && res.type === 'RETURN') return res;
      }
      return res;
    }
    case 'expr': return evalNode(node.expr, env);
    case 'let': {
      const v = evalNode(node.value, env);
      env.set(node.name, v);
      return v;
    }
    case 'return': return { type: 'RETURN', val: evalNode(node.value, env) };
    case 'int': return { type: 'INT', val: node.val };
    case 'str': return { type: 'STR', val: node.val };
    case 'bool': return node.val ? TRUE : FALSE;
    case 'ident': {
      const v = env.get(node.name);
      if (v !== undefined) return v;
      if (Object.prototype.hasOwnProperty.call(BUILTINS, node.name)) return { type: 'BUILTIN', fn: BUILTINS[node.name] };
      return NULL;
    }
    case 'prefix': {
      const r = evalNode(node.right, env);
      if (node.op === '!') return isTruthy(r) ? FALSE : TRUE;
      if (node.op === '-') return { type: 'INT', val: -r.val };
      return NULL;
    }
    case 'infix': {
      const l = evalNode(node.left, env);
      const r = evalNode(node.right, env);
      if (l.type === 'INT' && r.type === 'INT') {
        switch (node.op) {
          case '+': return { type: 'INT', val: l.val + r.val };
          case '-': return { type: 'INT', val: l.val - r.val };
          case '*': return { type: 'INT', val: l.val * r.val };
          case '/': return { type: 'INT', val: Math.trunc(l.val / r.val) };
          case '%': return { type: 'INT', val: l.val % r.val };
          case '<': return l.val < r.val ? TRUE : FALSE;
          case '>': return l.val > r.val ? TRUE : FALSE;
          case '<=': return l.val <= r.val ? TRUE : FALSE;
          case '>=': return l.val >= r.val ? TRUE : FALSE;
          case '==': return l.val === r.val ? TRUE : FALSE;
          case '!=': return l.val !== r.val ? TRUE : FALSE;
        }
      }
      if (l.type === 'STR' && r.type === 'STR' && node.op === '+') return { type: 'STR', val: l.val + r.val };
      if (node.op === '==') return l === r ? TRUE : FALSE;
      if (node.op === '!=') return l !== r ? TRUE : FALSE;
      return NULL;
    }
    case 'if': {
      const c = evalNode(node.cond, env);
      if (isTruthy(c)) return evalNode(node.cons, env);
      return node.alt ? evalNode(node.alt, env) : NULL;
    }
    case 'fn': return { type: 'FN', params: node.params, body: node.body, env };
    case 'call': {
      const fn = evalNode(node.fn, env);
      const args = node.args.map((a) => evalNode(a, env));
      if (fn.type === 'BUILTIN') return fn.fn(...args);
      if (fn.type === 'FN') {
        const ext = new Env(fn.env);
        fn.params.forEach((p, idx) => ext.set(p, args[idx] ?? NULL));
        const out = evalNode(fn.body, ext);
        return out && out.type === 'RETURN' ? out.val : out;
      }
      return NULL;
    }
    case 'array': return { type: 'ARRAY', elems: node.elems.map((e) => evalNode(e, env)) };
    case 'hash': {
      const map = new Map();
      for (const [k, v] of node.pairs) {
        const kv = evalNode(k, env);
        map.set(kv.type + ':' + kv.val, evalNode(v, env));
      }
      return { type: 'HASH', map };
    }
    case 'index': {
      const left = evalNode(node.left, env);
      const idx = evalNode(node.index, env);
      if (left.type === 'ARRAY' && idx.type === 'INT') return left.elems[idx.val] ?? NULL;
      if (left.type === 'HASH') return left.map.get(idx.type + ':' + idx.val) ?? NULL;
      return NULL;
    }
  }
  return NULL;
}

function inspectObj(o) {
  if (!o || o.type === 'NULL') return 'null';
  if (o.type === 'INT') return String(o.val);
  if (o.type === 'BOOL') return String(o.val);
  if (o.type === 'STR') return o.val;
  if (o.type === 'ARRAY') return '[' + o.elems.map(inspectObj).join(', ') + ']';
  return 'null';
}

module.exports = { evalNode, inspectObj };
"""
    cli_js = """'use strict';
const fs = require('node:fs');
const { parseProgram } = require('./parser.js');
const { Env } = require('./env.js');
const { evalNode, inspectObj } = require('./eval.js');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.programs.map((src) => inspectObj(evalNode(parseProgram(src), new Env())));
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""

    task_id = "stage6/vm-interp/skx-monkey-go-to-js"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "dev",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-go-to-js",
        "lineage": "skx-monkey",
        "source_language": "go",
        "language": "javascript",
        "source_entry": "evaluator/evaluator.go",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `skx/monkey` (Go multi-file Monkey interpreter in `src://token/`, `src://lexer/`, "
            "`src://object/`, `src://parser/`, `src://evaluator/`) into a 5-file CommonJS JavaScript "
            "interpreter in dst:// (`lexer.js`, `parser.js`, `env.js`, `eval.js`, `cli.js`), preserving "
            "`let`, `fn(...) { ... }` lexical closures, `return`, `if/else`, arrays, hashes, indexing, "
            "recursion, and core builtins (`len`, `first`, `last`, `rest`, `push`).\n"
            "CLI contract: read JSON `{\"programs\":[\"...\",...]}` from stdin and emit JSON "
            "`{\"results\":[\"...\",...]}` of `Inspect()` strings on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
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
        "edit_thinking": "Port skx/monkey's Go Pratt parser, lexical Environment, and AST evaluator into 5 modular JS files and copy src://LICENSE.",
        "submit_text": "Submit the verified 5-file JS port of skx/monkey.",
        "mechanistic_trace": "Ported held-out skx/monkey Go interpreter to 5-file JS verified against native Go oracle.",
    }
    neg_spec = {
        "edits": [("lexer.js", lexer_js), ("parser.js", parser_js), ("env.js", env_js), ("eval.js", "module.exports = { evalNode: () => ({type:'NULL'}), inspectObj: () => 'null' };\n"), ("cli.js", cli_js)],
        "submit_text": "Submit negative control (broken Monkey evaluator).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Dev 2 (wholly held-out!): TomFrost/Jexl (JS -> multi-file Python)
# ---------------------------------------------------------------------------

def _task_tomfrost_jexl_js_to_py() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("jexl", "https://github.com/TomFrost/Jexl.git")
    _, lic_text = find_license_file(repo_dir)
    lib_files = {
        str(p.relative_to(repo_dir)): p.read_text(encoding="utf-8")
        for p in sorted((repo_dir / "lib").rglob("*.js"))
    }
    workspace_files = {**lib_files, "LICENSE": lic_text}

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const {{ Jexl }} = require({str(repo_dir / 'lib/Jexl.js')!r});
const jexl = new Jexl();
jexl.addTransform('upper', (s) => String(s).toUpperCase());
jexl.addTransform('len', (v) => v.length);
jexl.addTransform('split', (s, sep) => String(s).split(sep));
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.cases.map(c => jexl.evalSync(c.expr, c.context || {{}}));
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"cases": [
            {"expr": "name.first + ' ' + name.last | upper", "context": {"name": {"first": "Ada", "last": "Lovelace"}}},
            {"expr": "items[.price > 10][0].name", "context": {"items": [{"name": "pen", "price": 3}, {"name": "book", "price": 25}, {"name": "bag", "price": 40}]}},
            {"expr": "score >= 90 ? 'A' : (score >= 80 ? 'B' : 'C')", "context": {"score": 85}},
        ]},
    ]
    priv_payloads = [
        {"cases": [
            {"expr": "'admin' in roles && active == true", "context": {"roles": ["user", "admin"], "active": True}},
            {"expr": "users[.age >= 21 && .active == true] | len", "context": {"users": [{"age": 19, "active": True}, {"age": 25, "active": True}, {"age": 30, "active": False}, {"age": 28, "active": True}]}},
            {"expr": "'a,b,c' | split(',') | len", "context": {}},
            {"expr": "10 // 3 + 2 ^ 4", "context": {}},
            {"expr": "fallback ?: 'default'", "context": {"fallback": ""}},
            {"expr": "fallback ?: 'default'", "context": {"fallback": "present"}},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    lexer_py = r'''MULTI = ["==", "!=", "<=", ">=", "&&", "||", "//", "?:"]
SINGLE = set("+-*/%^()[]?:.|!,<>")

def tokenize(src):
    toks = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
            continue
        if c in ("'", '"'):
            q = c
            i += 1
            buf = []
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(src[i])
                i += 1
            i += 1
            toks.append(("STR", "".join(buf)))
            continue
        matched = False
        for op in MULTI:
            if src.startswith(op, i):
                toks.append((op, op))
                i += len(op)
                matched = True
                break
        if matched:
            continue
        if c.isdigit():
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            raw = src[i:j]
            toks.append(("NUM", float(raw) if "." in raw else int(raw)))
            i = j
            continue
        if c in SINGLE:
            toks.append((c, c))
            i += 1
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            w = src[i:j]
            if w == "true": toks.append(("BOOL", True))
            elif w == "false": toks.append(("BOOL", False))
            elif w == "in": toks.append(("in", "in"))
            else: toks.append(("ID", w))
            i = j
            continue
        raise ValueError(f"Bad char: {c}")
    toks.append(("EOF", ""))
    return toks
'''
    parser_py = r'''from lexer import tokenize

class Parser:
    def __init__(self, toks):
        self.toks = toks
        self.pos = 0

    def peek(self): return self.toks[self.pos]
    def eat(self, k=None):
        t = self.toks[self.pos]
        if k is not None and t[0] != k:
            raise ValueError(f"Expected {k}, got {t[0]}")
        self.pos += 1
        return t

    def parse(self):
        return self.parse_ternary()

    def parse_ternary(self):
        c = self.parse_or()
        if self.peek()[0] == "?:":
            self.eat("?:")
            return ("elvis", c, self.parse_ternary())
        if self.peek()[0] == "?":
            self.eat("?")
            yes = self.parse_ternary()
            self.eat(":")
            no = self.parse_ternary()
            return ("ternary", c, yes, no)
        return c

    def parse_or(self):
        l = self.parse_and()
        while self.peek()[0] == "||":
            self.eat()
            l = ("bin", "||", l, self.parse_and())
        return l

    def parse_and(self):
        l = self.parse_in()
        while self.peek()[0] == "&&":
            self.eat()
            l = ("bin", "&&", l, self.parse_in())
        return l

    def parse_in(self):
        l = self.parse_cmp()
        while self.peek()[0] == "in":
            self.eat()
            l = ("bin", "in", l, self.parse_cmp())
        return l

    def parse_cmp(self):
        l = self.parse_add()
        while self.peek()[0] in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat()[0]
            l = ("bin", op, l, self.parse_add())
        return l

    def parse_add(self):
        l = self.parse_mul()
        while self.peek()[0] in ("+", "-"):
            op = self.eat()[0]
            l = ("bin", op, l, self.parse_mul())
        return l

    def parse_mul(self):
        l = self.parse_pow()
        while self.peek()[0] in ("*", "/", "//", "%"):
            op = self.eat()[0]
            l = ("bin", op, l, self.parse_pow())
        return l

    def parse_pow(self):
        l = self.parse_unary()
        while self.peek()[0] == "^":
            self.eat()
            l = ("bin", "^", l, self.parse_unary())
        return l

    def parse_unary(self):
        if self.peek()[0] in ("!", "-"):
            op = self.eat()[0]
            return ("unary", op, self.parse_unary())
        return self.parse_transform()

    def parse_transform(self):
        l = self.parse_postfix()
        while self.peek()[0] == "|":
            self.eat("|")
            name = self.eat("ID")[1]
            args = []
            if self.peek()[0] == "(":
                self.eat("(")
                if self.peek()[0] != ")":
                    args.append(self.parse_ternary())
                    while self.peek()[0] == ",":
                        self.eat(",")
                        args.append(self.parse_ternary())
                self.eat(")")
            l = ("transform", name, l, args)
        return l

    def parse_postfix(self):
        node = self.parse_primary()
        while self.peek()[0] in (".", "["):
            if self.peek()[0] == ".":
                self.eat(".")
                prop = self.eat("ID")[1]
                node = ("prop", node, prop)
            else:
                self.eat("[")
                expr = self.parse_ternary()
                self.eat("]")
                node = ("filter_or_idx", node, expr)
        return node

    def parse_primary(self):
        k, v = self.peek()
        if k in ("NUM", "STR", "BOOL"):
            self.eat()
            return ("lit", v)
        if k == ".":
            self.eat(".")
            return ("rel", self.eat("ID")[1])
        if k == "ID":
            self.eat()
            return ("id", v)
        if k == "(":
            self.eat("(")
            e = self.parse_ternary()
            self.eat(")")
            return e
        if k == "[":
            self.eat("[")
            items = []
            if self.peek()[0] != "]":
                items.append(self.parse_ternary())
                while self.peek()[0] == ",":
                    self.eat(",")
                    items.append(self.parse_ternary())
            self.eat("]")
            return ("array", items)
        raise ValueError(f"Unexpected token: {k}")

def parse_jexl(src):
    return Parser(tokenize(src)).parse()
'''
    evaluator_py = r'''TRANSFORMS = {
    "upper": lambda s: str(s).upper(),
    "len": lambda v: len(v),
    "split": lambda s, sep: str(s).split(sep),
}

def _contains_rel(node):
    if not isinstance(node, tuple):
        return False
    if node[0] == "rel":
        return True
    return any(_contains_rel(x) for x in node[1:])

def evaluate(node, ctx, rel=None):
    kind = node[0]
    if kind == "lit": return node[1]
    if kind == "id": return ctx.get(node[1])
    if kind == "rel": return rel.get(node[1]) if isinstance(rel, dict) else None
    if kind == "array": return [evaluate(x, ctx, rel) for x in node[1]]
    if kind == "prop":
        base = evaluate(node[1], ctx, rel)
        return base.get(node[2]) if isinstance(base, dict) else None
    if kind == "filter_or_idx":
        base = evaluate(node[1], ctx, rel)
        if _contains_rel(node[2]):
            if not isinstance(base, list):
                return []
            return [item for item in base if bool(evaluate(node[2], ctx, item))]
        idx = evaluate(node[2], ctx, rel)
        if isinstance(base, list) and isinstance(idx, int):
            return base[idx]
        if isinstance(base, dict):
            return base.get(idx)
        return None
    if kind == "transform":
        val = evaluate(node[2], ctx, rel)
        args = [evaluate(a, ctx, rel) for a in node[3]]
        return TRANSFORMS[node[1]](val, *args)
    if kind == "unary":
        v = evaluate(node[2], ctx, rel)
        return (not bool(v)) if node[1] == "!" else -v
    if kind == "elvis":
        v = evaluate(node[1], ctx, rel)
        return v if bool(v) else evaluate(node[2], ctx, rel)
    if kind == "ternary":
        return evaluate(node[2], ctx, rel) if bool(evaluate(node[1], ctx, rel)) else evaluate(node[3], ctx, rel)
    if kind == "bin":
        op = node[1]
        if op == "&&":
            l = evaluate(node[2], ctx, rel)
            return evaluate(node[3], ctx, rel) if bool(l) else l
        if op == "||":
            l = evaluate(node[2], ctx, rel)
            return l if bool(l) else evaluate(node[3], ctx, rel)
        l = evaluate(node[2], ctx, rel)
        r = evaluate(node[3], ctx, rel)
        if op == "+": return l + r
        if op == "-": return l - r
        if op == "*": return l * r
        if op == "/": return l / r
        if op == "//": return l // r
        if op == "%": return l % r
        if op == "^": return l ** r
        if op == "in": return l in r
        if op == "==": return l == r
        if op == "!=": return l != r
        if op == "<": return l < r
        if op == "<=": return l <= r
        if op == ">": return l > r
        if op == ">=": return l >= r
    raise ValueError(f"Unknown node {kind}")
'''
    cli_py = r'''import json, sys
from parser import parse_jexl
from evaluator import evaluate

req = json.loads(sys.stdin.read())
results = [evaluate(parse_jexl(c["expr"]), c.get("context") or {}) for c in req["cases"]]
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''

    task_id = "stage6/vm-interp/tomfrost-jexl-js-to-py"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "dev",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-js-to-py",
        "lineage": "tomfrost-jexl",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "lib/Jexl.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port `TomFrost/Jexl` (`src://lib/*.js`) — a real-OSS JavaScript expression, array-filter, "
            "and transform pipeline language — into a 4-file Python implementation in dst:// (`lexer.py`, "
            "`parser.py`, `evaluator.py`, `cli.py`), preserving property paths, relative array filters "
            "(`items[.price > 10]`), transforms (`| upper`, `| len`, `| split(sep)`), `in`, ternary `?:` "
            "and Elvis `?:`, floor division `//`, power `^`, and logical/comparison operators.\n"
            "CLI contract: read JSON `{\"cases\":[{\"expr\":\"...\",\"context\":{...}},...]}` from stdin "
            "and emit JSON `{\"results\":[...]}` on stdout. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "cli.py", "evaluator.py", "lexer.py", "parser.py"],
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
        "edits": [("lexer.py", lexer_py), ("parser.py", parser_py), ("evaluator.py", evaluator_py), ("cli.py", cli_py)],
        "edit_thinking": "Port TomFrost/Jexl's multi-file JS expression/filter/transform engine into 4 modular Python files and copy src://LICENSE.",
        "submit_text": "Submit the verified 4-file Python port of TomFrost/Jexl.",
        "mechanistic_trace": "Ported held-out TomFrost/Jexl JS interpreter to 4-file Python verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("lexer.py", lexer_py), ("parser.py", parser_py), ("evaluator.py", "def evaluate(node, ctx, rel=None): return None\n"), ("cli.py", cli_py)],
        "submit_text": "Submit negative control (broken JEXL evaluator).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Dev 3 (wholly held-out!): Robert-van-Engelen/tinylisp (C -> multi-file JS)
# ---------------------------------------------------------------------------

def _task_tinylisp_c_to_js() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("tinylisp", "https://github.com/Robert-van-Engelen/tinylisp.git")
    _, lic_text = find_license_file(repo_dir)
    tl_c = (repo_dir / "src/tinylisp-commented.c").read_text(encoding="utf-8")

    # Run untouched upstream tinylisp-commented.c via gcc as native oracle!
    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        outs = []
        with tempfile.TemporaryDirectory(prefix="s6_tinylisp_") as td:
            exe = Path(td) / "tinylisp"
            subprocess.run(["gcc", "-O2", str(repo_dir / "src/tinylisp-commented.c"), "-o", str(exe)], check=True)
            for p in payloads:
                stdin_lines = "\n".join(p["expressions"]) + "\n"
                r = subprocess.run([str(exe)], input=stdin_lines, text=True, capture_output=True, check=True)
                # tinylisp prints `<free>>` prompts before each result line
                raw_lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
                cleaned = [re.sub(r"^\d+>", "", ln).strip() for ln in raw_lines]
                # Filter out trailing empty prompt line if any
                cleaned = [c for c in cleaned if c and c != "tinylisp"]
                if len(cleaned) != len(p["expressions"]):
                    raise RuntimeError(f"tinylisp oracle count mismatch: got {cleaned} for {p['expressions']}")
                outs.append({"results": cleaned})
        return outs

    pub_payloads = [
        {"expressions": [
            "(+ 1 2 3 4)",
            "(define sq (lambda (x) (* x x)))",
            "(sq 9)",
            "(define make-adder (lambda (a) (lambda (b) (+ a b))))",
            "((make-adder 10) 32)",
        ]},
    ]
    priv_payloads = [
        {"expressions": [
            "(define fact (lambda (n) (cond ((< n 2) 1) (#t (* n (fact (- n 1)))))))",
            "(fact 6)",
            "(let* (x 3) (y (+ x 4)) (* x y))",
            "(car (cdr (quote (10 20 30))))",
            "(cons 1 (cons 2 ()))",
            "(eq? (quote foo) (quote foo))",
            "(not ())",
            "(or () () 7)",
            "(and 1 2 3)",
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    reader_js = """'use strict';

function tokenize(src) {
  return src.replace(/\\(/g, ' ( ').replace(/\\)/g, ' ) ').trim().split(/\\s+/).filter(Boolean);
}

function parse(src) {
  const toks = tokenize(src);
  let pos = 0;
  function readOne() {
    const t = toks[pos++];
    if (t === '(') {
      const items = [];
      while (toks[pos] !== ')') items.push(readOne());
      pos++;
      return { kind: 'list', items };
    }
    if (/^[+-]?\\d+(?:\\.\\d+)?$/.test(t)) return { kind: 'num', val: Number(t) };
    return { kind: 'atom', name: t };
  }
  return readOne();
}

function formatVal(v) {
  if (v.kind === 'nil') return '()';
  if (v.kind === 'num') return String(v.val);
  if (v.kind === 'atom') return v.name;
  if (v.kind === 'clos') return `{${v.id}}`;
  if (v.kind === 'pair') {
    const parts = [];
    let cur = v;
    while (cur.kind === 'pair') {
      parts.push(formatVal(cur.car));
      cur = cur.cdr;
    }
    if (cur.kind !== 'nil') return '(' + parts.join(' ') + ' . ' + formatVal(cur) + ')';
    return '(' + parts.join(' ') + ')';
  }
  return 'ERR';
}

module.exports = { parse, formatVal };
"""
    env_js = """'use strict';
const NIL = { kind: 'nil' };
const TRU = { kind: 'atom', name: '#t' };

class Env {
  constructor(outer = null) {
    this.map = Object.create(null);
    this.outer = outer;
  }
  get(name) {
    if (Object.prototype.hasOwnProperty.call(this.map, name)) return this.map[name];
    if (this.outer) return this.outer.get(name);
    return { kind: 'atom', name: 'ERR' };
  }
  define(name, val) {
    this.map[name] = val;
    return val;
  }
}

function toPairs(items) {
  let acc = NIL;
  for (let i = items.length - 1; i >= 0; i--) acc = { kind: 'pair', car: items[i], cdr: acc };
  return acc;
}

module.exports = { Env, NIL, TRU, toPairs };
"""
    eval_js = """'use strict';
const { Env, NIL, TRU, toPairs } = require('./env.js');

function toRuntime(ast) {
  if (ast.kind === 'num') return ast;
  if (ast.kind === 'atom') return ast;
  if (ast.kind === 'list') {
    if (ast.items.length === 0) return NIL;
    return toPairs(ast.items.map(toRuntime));
  }
  return NIL;
}

function pairToArray(p) {
  const out = [];
  while (p.kind === 'pair') { out.push(p.car); p = p.cdr; }
  return out;
}

function isTruthy(v) { return v.kind !== 'nil'; }

function evalExpr(expr, env) {
  if (expr.kind === 'num' || expr.kind === 'nil') return expr;
  if (expr.kind === 'atom') {
    if (expr.name === '#t') return TRU;
    return env.get(expr.name);
  }
  if (expr.kind !== 'pair') return expr;
  const head = expr.car;
  const args = pairToArray(expr.cdr);
  if (head.kind === 'atom') {
    switch (head.name) {
      case 'quote': return args[0] || NIL;
      case 'define': {
        const name = args[0].name;
        const val = evalExpr(args[1], env);
        env.define(name, val);
        return { kind: 'atom', name };
      }
      case 'lambda': {
        const params = pairToArray(args[0]).map((p) => p.name);
        return { kind: 'clos', params, body: args[1], env };
      }
      case 'cond': {
        for (const clause of args) {
          const parts = pairToArray(clause);
          if (isTruthy(evalExpr(parts[0], env))) return evalExpr(parts[1], env);
        }
        return NIL;
      }
      case 'let*': {
        let local = new Env(env);
        for (let i = 0; i < args.length - 1; i++) {
          const pair = pairToArray(args[i]);
          const val = evalExpr(pair[1], local);
          local = new Env(local);
          local.define(pair[0].name, val);
        }
        return evalExpr(args[args.length - 1], local);
      }
      case 'and': {
        let res = TRU;
        for (const a of args) {
          res = evalExpr(a, env);
          if (!isTruthy(res)) return NIL;
        }
        return res;
      }
      case 'or': {
        for (const a of args) {
          const res = evalExpr(a, env);
          if (isTruthy(res)) return res;
        }
        return NIL;
      }
      case 'not': return isTruthy(evalExpr(args[0], env)) ? NIL : TRU;
      case 'cons': return { kind: 'pair', car: evalExpr(args[0], env), cdr: evalExpr(args[1], env) };
      case 'car': { const p = evalExpr(args[0], env); return p.kind === 'pair' ? p.car : NIL; }
      case 'cdr': { const p = evalExpr(args[0], env); return p.kind === 'pair' ? p.cdr : NIL; }
      case 'eq?': {
        const a = evalExpr(args[0], env);
        const b = evalExpr(args[1], env);
        if (a.kind !== b.kind) return NIL;
        if (a.kind === 'nil') return TRU;
        if (a.kind === 'num') return a.val === b.val ? TRU : NIL;
        if (a.kind === 'atom') return a.name === b.name ? TRU : NIL;
        return a === b ? TRU : NIL;
      }
      case '+': return { kind: 'num', val: args.map((a) => evalExpr(a, env).val).reduce((x, y) => x + y, 0) };
      case '*': return { kind: 'num', val: args.map((a) => evalExpr(a, env).val).reduce((x, y) => x * y, 1) };
      case '-': {
        const vs = args.map((a) => evalExpr(a, env).val);
        return { kind: 'num', val: vs.length === 1 ? -vs[0] : vs.slice(1).reduce((x, y) => x - y, vs[0]) };
      }
      case '/': {
        const vs = args.map((a) => evalExpr(a, env).val);
        return { kind: 'num', val: vs.slice(1).reduce((x, y) => x / y, vs[0]) };
      }
      case '<': return evalExpr(args[0], env).val < evalExpr(args[1], env).val ? TRU : NIL;
    }
  }
  const fn = evalExpr(head, env);
  const evaled = args.map((a) => evalExpr(a, env));
  if (fn.kind === 'clos') {
    const child = new Env(fn.env);
    fn.params.forEach((p, idx) => child.define(p, evaled[idx] || NIL));
    return evalExpr(fn.body, child);
  }
  return { kind: 'atom', name: 'ERR' };
}

module.exports = { toRuntime, evalExpr };
"""
    cli_js = """'use strict';
const fs = require('node:fs');
const { parse, formatVal } = require('./reader.js');
const { Env } = require('./env.js');
const { toRuntime, evalExpr } = require('./eval.js');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const env = new Env();
const results = req.expressions.map((src) => formatVal(evalExpr(toRuntime(parse(src)), env)));
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""

    task_id = "stage6/vm-interp/tinylisp-c-to-js"
    workspace_files = {"src/tinylisp-commented.c": tl_c, "LICENSE": lic_text}
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "dev",
        "track": "hard_multifile_vm_interp",
        "operator": "interpreter",
        "engine_family": "vm-interp-c-to-js",
        "lineage": "robert-van-engelen-tinylisp",
        "source_language": "c",
        "language": "javascript",
        "source_entry": "src/tinylisp-commented.c",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Port Robert van Engelen's real-OSS C Lisp interpreter (`src://src/tinylisp-commented.c`) "
            "into a 4-file CommonJS JavaScript implementation in dst:// (`reader.js`, `env.js`, `eval.js`, "
            "`cli.js`), preserving `define` (returning the defined symbol name), `lambda` lexical closures, "
            "`cond`, sequential `let*`, `quote`, `cons`/`car`/`cdr`/`eq?`, `and`/`or`/`not`, variadic "
            "arithmetic `+`, `-`, `*`, `/`, `<`, and Lisp S-expression formatting (`()`, `#t`, lists).\n"
            "CLI contract: read JSON `{\"expressions\":[\"...\",...]}` from stdin, evaluate sequentially "
            "in one shared global environment, and emit JSON `{\"results\":[\"...\",...]}` on stdout. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_edit_files": ["LICENSE", "cli.js", "env.js", "eval.js", "reader.js"],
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
        "edits": [("reader.js", reader_js), ("env.js", env_js), ("eval.js", eval_js), ("cli.js", cli_js)],
        "edit_thinking": "Port tinylisp's C S-expression reader, lexical environment, closure evaluator, and printer into 4 modular JS files and copy src://LICENSE.",
        "submit_text": "Submit the verified 4-file JS port of tinylisp.",
        "mechanistic_trace": "Ported held-out Robert-van-Engelen/tinylisp C Lisp VM to 4-file JS verified against native gcc C oracle.",
    }
    neg_spec = {
        "edits": [("reader.js", reader_js), ("env.js", env_js), ("eval.js", "module.exports = { toRuntime: (x) => x, evalExpr: () => ({kind:'nil'}) };\n"), ("cli.js", cli_js)],
        "submit_text": "Submit negative control (broken tinylisp evaluator).",
    }
    return row, ref_spec, neg_spec


def build_track1_part_b() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train = [
        _task_maja42_goval_go_to_js(),
        _task_expr_eval_vm_js_to_py(),
        _task_rxi_fe_c_to_py(),
        _task_eliben_rd_expr_py_to_go(),
    ]
    dev = [
        _task_skx_monkey_go_to_js(),
        _task_tomfrost_jexl_js_to_py(),
        _task_tinylisp_c_to_js(),
    ]
    return train, dev
