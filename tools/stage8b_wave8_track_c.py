"""Track 8C — 8 Multi-File Futamura F2/F3 Specialization & Disjoint Polyglot Transpilation Tasks (6 train / 2 dev).

Runtime: `TransformRepoEnv` (`vloop_train.jsonl`: +6 -> 12, `vloop_dev.jsonl`: +2 -> 6).
Composition:
  - 4 Multi-File Futamura F2/F3 Specialization tasks (3 train / 1 dev):
      8C-01 (train, Python): `tidwall/expr` — F2 Expression Rule-Engine Compiler Generator
      8C-02 (train, JS):     `pugjs/pug` — F2 DOM Template AST Specializer
      8C-03 (train, Go):     `munificent/wren` — F2/F3 Closure & Branch Bytecode Specializer
      8C-04 (dev,   Rust):   `peggyjs/peggy` — F2/F3 PEG Grammar Parser-Generator Specializer
  - 4 Disjoint Polyglot Transpilation tasks (3 train / 1 dev):
      8C-05 (train, JS -> Python):     `semver/semver` — SemVer 2.0.0 Parser & Range Evaluator
      8C-06 (train, Python -> JS):     `python-jsonschema/jsonschema` — JSON Schema Draft-7 Validator
      8C-07 (train, JS -> Go):         `dcodeIO/protobuf.js` — Protobuf Binary Wire Codec (LEB128/ZigZag/Frames)
      8C-08 (dev,   TS -> Rust):       `meriyah/meriyah` — JS Expression Lexer, Pratt Parser & Constant Folder

Every task is 100% live-verified via Bubblewrap `observe_cli_case_live` + `TransformRepoEnv`:
  - 8/8 GOLD PASS + 8/8 unmodified starter NEG REJECT!
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage8b_wave8_common import (
    LINEAGE,
    TRACK8C_NAME,
    clone_strict_oss_repo,
    collect_upstream_repo_files,
    contract_go,
    contract_js,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 8C-01 (train, Python): tidwall/expr — Futamura F2 Expression Rule Compiler-Generator
# =============================================================================

def _spec_8c_01_f2_expr_py() -> dict[str, Any]:
    s_ir = '''"""Residual bytecode IR for Futamura F2 expression rule compiler."""
SCHEMA = "expr.f2.vm/1"
'''
    s_cogen = '''"""Futamura F2 compiler generator: specialize rule AST against static_env into residual bytecode."""
from ir import SCHEMA

def compile_rule(ast: dict, static_env: dict) -> dict:
    return {"schema": SCHEMA, "ops": [{"op": "PUSH", "val": 0}]}
'''
    s_vm = '''"""Execute residual bytecode against dynamic environment."""

def run_vm(program: dict, dyn_env: dict) -> int:
    return 0
'''
    s_main = '''import json
import sys
from cogen import compile_rule
from vm import run_vm

def main() -> None:
    req = json.loads(sys.stdin.read())
    prog = compile_rule(req["ast"], req.get("static_env", {}))
    out = [run_vm(prog, env) for env in req.get("dyn_envs", [])]
    print(json.dumps({"program": prog, "outputs": out}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_cogen = '''"""Futamura F2 compiler generator: specialize rule AST against static_env into residual bytecode."""
from ir import SCHEMA

def _eval_bin(op: str, a: int, b: int) -> int:
    if op == "ADD": return a + b
    if op == "SUB": return a - b
    if op == "MUL": return a * b
    if op == "EQ":  return 1 if a == b else 0
    if op == "LT":  return 1 if a < b else 0
    if op == "AND": return 1 if (a != 0 and b != 0) else 0
    if op == "OR":  return 1 if (a != 0 or b != 0) else 0
    raise ValueError(f"bad op {op}")

def _fold(node: dict, senv: dict) -> dict:
    k = node["kind"]
    if k == "CONST":
        return {"kind": "CONST", "val": int(node["val"])}
    if k == "VAR":
        if node["name"] in senv:
            return {"kind": "CONST", "val": int(senv[node["name"]])}
        return {"kind": "VAR", "name": node["name"]}
    if k == "BIN":
        op = node["op"]
        a = _fold(node["a"], senv)
        b = _fold(node["b"], senv)
        if a["kind"] == "CONST" and b["kind"] == "CONST":
            return {"kind": "CONST", "val": _eval_bin(op, a["val"], b["val"])}
        if op == "ADD":
            if b["kind"] == "CONST" and b["val"] == 0: return a
            if a["kind"] == "CONST" and a["val"] == 0: return b
        if op == "MUL":
            if (a["kind"] == "CONST" and a["val"] == 0) or (b["kind"] == "CONST" and b["val"] == 0):
                return {"kind": "CONST", "val": 0}
            if b["kind"] == "CONST" and b["val"] == 1: return a
            if a["kind"] == "CONST" and a["val"] == 1: return b
        if op == "AND":
            if (a["kind"] == "CONST" and a["val"] == 0) or (b["kind"] == "CONST" and b["val"] == 0):
                return {"kind": "CONST", "val": 0}
            if a["kind"] == "CONST" and a["val"] != 0: return b
            if b["kind"] == "CONST" and b["val"] != 0: return a
        if op == "OR":
            if (a["kind"] == "CONST" and a["val"] != 0) or (b["kind"] == "CONST" and b["val"] != 0):
                return {"kind": "CONST", "val": 1}
            if a["kind"] == "CONST" and a["val"] == 0: return b
            if b["kind"] == "CONST" and b["val"] == 0: return a
        return {"kind": "BIN", "op": op, "a": a, "b": b}
    if k == "IF":
        c = _fold(node["cond"], senv)
        if c["kind"] == "CONST":
            return _fold(node["then"] if c["val"] != 0 else node["else"], senv)
        return {"kind": "IF", "cond": c, "then": _fold(node["then"], senv), "else": _fold(node["else"], senv)}
    raise ValueError(f"unknown kind {k}")

def _emit(node: dict, ops: list[dict]) -> None:
    k = node["kind"]
    if k == "CONST":
        ops.append({"op": "PUSH", "val": node["val"]})
    elif k == "VAR":
        ops.append({"op": "LOAD", "name": node["name"]})
    elif k == "BIN":
        _emit(node["a"], ops)
        _emit(node["b"], ops)
        ops.append({"op": node["op"]})
    elif k == "IF":
        _emit(node["cond"], ops)
        jz_idx = len(ops)
        ops.append({"op": "JZ", "dest": 0})
        _emit(node["then"], ops)
        jmp_idx = len(ops)
        ops.append({"op": "JMP", "dest": 0})
        ops[jz_idx]["dest"] = len(ops)
        _emit(node["else"], ops)
        ops[jmp_idx]["dest"] = len(ops)

def compile_rule(ast: dict, static_env: dict) -> dict:
    folded = _fold(ast, static_env)
    ops: list[dict] = []
    _emit(folded, ops)
    return {"schema": SCHEMA, "ops": ops}
'''
    g_vm = '''"""Execute residual bytecode against dynamic environment."""

def run_vm(program: dict, dyn_env: dict) -> int:
    ops = program["ops"]
    st: list[int] = []
    pc = 0
    while pc < len(ops):
        ins = ops[pc]
        op = ins["op"]
        if op == "PUSH":
            st.append(int(ins["val"])); pc += 1
        elif op == "LOAD":
            st.append(int(dyn_env.get(ins["name"], 0))); pc += 1
        elif op in ("ADD", "SUB", "MUL", "EQ", "LT", "AND", "OR"):
            b = st.pop(); a = st.pop()
            if op == "ADD": v = a + b
            elif op == "SUB": v = a - b
            elif op == "MUL": v = a * b
            elif op == "EQ": v = 1 if a == b else 0
            elif op == "LT": v = 1 if a < b else 0
            elif op == "AND": v = 1 if (a != 0 and b != 0) else 0
            else: v = 1 if (a != 0 or b != 0) else 0
            st.append(v); pc += 1
        elif op == "JZ":
            c = st.pop()
            pc = int(ins["dest"]) if c == 0 else (pc + 1)
        elif op == "JMP":
            pc = int(ins["dest"])
        else:
            raise ValueError(f"unknown op {op}")
    return st[-1] if st else 0
'''
    pub = [
        {
            "ast": {
                "kind": "IF",
                "cond": {"kind": "BIN", "op": "AND", "a": {"kind": "BIN", "op": "EQ", "a": {"kind": "VAR", "name": "mode"}, "b": {"kind": "CONST", "val": 1}}, "b": {"kind": "BIN", "op": "LT", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "cap"}}},
                "then": {"kind": "BIN", "op": "ADD", "a": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "rate"}}, "b": {"kind": "CONST", "val": 0}},
                "else": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "CONST", "val": 1}},
            },
            "static_env": {"mode": 1, "cap": 10, "rate": 3},
            "dyn_envs": [{"x": 4}, {"x": 12}],
        },
        {
            "ast": {"kind": "BIN", "op": "OR", "a": {"kind": "BIN", "op": "EQ", "a": {"kind": "VAR", "name": "admin"}, "b": {"kind": "CONST", "val": 1}}, "b": {"kind": "BIN", "op": "LT", "a": {"kind": "VAR", "name": "age"}, "b": {"kind": "CONST", "val": 18}}},
            "static_env": {"admin": 1},
            "dyn_envs": [{"age": 30}, {"age": 12}],
        },
    ]
    priv = [
        {
            "ast": {"kind": "BIN", "op": "ADD", "a": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "z"}, "b": {"kind": "VAR", "name": "zero"}}, "b": {"kind": "BIN", "op": "SUB", "a": {"kind": "VAR", "name": "a"}, "b": {"kind": "VAR", "name": "b"}}},
            "static_env": {"zero": 0, "b": 7},
            "dyn_envs": [{"a": 20, "z": 999}, {"a": 5, "z": 12}],
        },
        {
            "ast": {"kind": "IF", "cond": {"kind": "BIN", "op": "LT", "a": {"kind": "VAR", "name": "v"}, "b": {"kind": "CONST", "val": 0}}, "then": {"kind": "CONST", "val": 0}, "else": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "v"}, "b": {"kind": "VAR", "name": "k"}}},
            "static_env": {"k": 5},
            "dyn_envs": [{"v": -3}, {"v": 6}],
        },
    ]
    return {
        "idx": 1, "split": "train", "slug": "tidwall/expr", "lic": "MIT",
        "lang": "python", "subtrack": "futamura_f2_expr_cogen", "exts": (".go",),
        "contract": contract_py("main.py"),
        "starter": {"ir.py": s_ir, "cogen.py": s_cogen, "vm.py": s_vm, "main.py": s_main},
        "gold": {"ir.py": s_ir, "cogen.py": g_cogen, "vm.py": g_vm, "main.py": s_main},
        "edit_files": ["cogen.py", "vm.py"],
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": (
            "Implement a multi-file Futamura F2 expression compiler-generator and stack VM in `dst://cogen.py` and `dst://vm.py` "
            "(grounded alongside real-OSS `tidwall/expr` in `src://upstream/`).\n"
            "Requirements:\n"
            "- `compile_rule(ast, static_env)` partially evaluates `CONST`, `VAR`, `BIN` (`ADD`/`SUB`/`MUL`/`EQ`/`LT`/`AND`/`OR`), and `IF` "
            "against `static_env`: fold constant subtrees, simplify identities (`x+0`, `0+x`, `x*1`, `1*x`, `x*0`, `0*x`, boolean short-circuits for `AND`/`OR`), "
            "prune static `IF` branches, and emit canonical residual bytecode under schema `expr.f2.vm/1` (`PUSH`, `LOAD`, binary ops, `JZ`, `JMP`).\n"
            "- `run_vm(program, dyn_env)` executes the compiled residual bytecode on dynamic inputs."
        ),
    }


# =============================================================================
# 8C-02 (train, JS): pugjs/pug — Futamura F2 DOM Template Specializer
# =============================================================================

def _spec_8c_02_f2_pug_js() -> dict[str, Any]:
    s_ir = '''"use strict";
module.exports = { SCHEMA: "pug.f2.residual/1" };
'''
    s_spec = '''"use strict";
const { SCHEMA } = require("./ir");

function specializeAst(nodes, staticLocals) {
  return { schema: SCHEMA, ops: [] };
}

function renderResidual(prog, dynLocals) {
  return "";
}

module.exports = { specializeAst, renderResidual };
'''
    s_main = '''"use strict";
const fs = require("fs");
const { specializeAst, renderResidual } = require("./specialize");

const req = JSON.parse(fs.readFileSync(0, "utf8"));
const prog = specializeAst(req.nodes || [], req.static_locals || {});
const rendered = (req.dyn_locals || []).map((d) => renderResidual(prog, d));
process.stdout.write(JSON.stringify({ program: prog, rendered }) + "\\n");
'''
    g_spec = '''"use strict";
const { SCHEMA } = require("./ir");

function escHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function emitHtml(ops, text) {
  if (!text) return;
  if (ops.length > 0 && ops[ops.length - 1].op === "HTML") {
    ops[ops.length - 1].val += text;
  } else {
    ops.push({ op: "HTML", val: text });
  }
}

function appendOps(dst, src) {
  for (const op of src) {
    if (op.op === "HTML") emitHtml(dst, op.val);
    else dst.push(op);
  }
}

function specNodes(nodes, senv) {
  const ops = [];
  for (const n of nodes) {
    if (n.type === "text") {
      emitHtml(ops, escHtml(n.val));
    } else if (n.type === "var") {
      if (Object.prototype.hasOwnProperty.call(senv, n.name)) {
        emitHtml(ops, escHtml(senv[n.name]));
      } else {
        ops.push({ op: "ESC", name: n.name });
      }
    } else if (n.type === "tag") {
      emitHtml(ops, "<" + n.name);
      const attrs = n.attrs || {};
      for (const k of Object.keys(attrs).sort()) {
        const av = attrs[k];
        if (av && typeof av === "object" && av.var) {
          if (Object.prototype.hasOwnProperty.call(senv, av.var)) {
            emitHtml(ops, ` ${k}="${escHtml(senv[av.var])}"`);
          } else {
            emitHtml(ops, ` ${k}="`);
            ops.push({ op: "ESC", name: av.var });
            emitHtml(ops, '"');
          }
        } else {
          emitHtml(ops, ` ${k}="${escHtml(av)}"`);
        }
      }
      emitHtml(ops, ">");
      appendOps(ops, specNodes(n.children || [], senv));
      emitHtml(ops, `</${n.name}>`);
    } else if (n.type === "if") {
      if (Object.prototype.hasOwnProperty.call(senv, n.test)) {
        const branch = senv[n.test] ? (n.then || []) : (n.else || []);
        appendOps(ops, specNodes(branch, senv));
      } else {
        ops.push({
          op: "IF",
          test: n.test,
          then: specNodes(n.then || [], senv),
          else: specNodes(n.else || [], senv),
        });
      }
    } else if (n.type === "each") {
      if (Object.prototype.hasOwnProperty.call(senv, n.list) && Array.isArray(senv[n.list])) {
        for (const item of senv[n.list]) {
          const childEnv = Object.assign({}, senv, { [n.item]: item });
          appendOps(ops, specNodes(n.body || [], childEnv));
        }
      } else {
        ops.push({
          op: "EACH",
          list: n.list,
          item: n.item,
          body: specNodes(n.body || [], senv),
        });
      }
    }
  }
  return ops;
}

function specializeAst(nodes, staticLocals) {
  return { schema: SCHEMA, ops: specNodes(nodes, staticLocals || {}) };
}

function renderOps(ops, denv) {
  let out = "";
  for (const op of ops) {
    if (op.op === "HTML") out += op.val;
    else if (op.op === "ESC") out += escHtml(denv[op.name] !== undefined ? denv[op.name] : "");
    else if (op.op === "IF") out += renderOps(denv[op.test] ? op.then : op.else, denv);
    else if (op.op === "EACH") {
      const arr = Array.isArray(denv[op.list]) ? denv[op.list] : [];
      for (const it of arr) {
        out += renderOps(op.body, Object.assign({}, denv, { [op.item]: it }));
      }
    }
  }
  return out;
}

function renderResidual(prog, dynLocals) {
  return renderOps(prog.ops || [], dynLocals || {});
}

module.exports = { specializeAst, renderResidual };
'''
    pub = [
        {
            "nodes": [
                {"type": "tag", "name": "div", "attrs": {"class": {"var": "theme"}, "id": "card"}, "children": [
                    {"type": "tag", "name": "h1", "children": [{"type": "var", "name": "title"}]},
                    {"type": "if", "test": "beta", "then": [{"type": "text", "val": "[BETA]"}], "else": [{"type": "text", "val": "[STABLE]"}]},
                    {"type": "tag", "name": "span", "children": [{"type": "var", "name": "user"}]},
                ]}
            ],
            "static_locals": {"theme": "dark", "title": "A & B", "beta": False},
            "dyn_locals": [{"user": "Ada"}, {"user": "<Bob>"}],
        },
        {
            "nodes": [
                {"type": "tag", "name": "ul", "children": [
                    {"type": "each", "list": "nav", "item": "x", "body": [
                        {"type": "tag", "name": "li", "children": [{"type": "var", "name": "x"}]}
                    ]}
                ]}
            ],
            "static_locals": {"nav": ["Home", "Docs"]},
            "dyn_locals": [{}],
        },
    ]
    priv = [
        {
            "nodes": [
                {"type": "if", "test": "loggedIn", "then": [
                    {"type": "tag", "name": "p", "children": [{"type": "text", "val": "Hi "}, {"type": "var", "name": "who"}]}
                ], "else": [
                    {"type": "tag", "name": "p", "children": [{"type": "var", "name": "guestMsg"}]}
                ]}
            ],
            "static_locals": {"guestMsg": "Sign in"},
            "dyn_locals": [{"loggedIn": True, "who": "Linus"}, {"loggedIn": False, "who": "ignored"}],
        },
        {
            "nodes": [
                {"type": "each", "list": "tags", "item": "t", "body": [
                    {"type": "tag", "name": "b", "attrs": {"data-ns": {"var": "ns"}}, "children": [{"type": "var", "name": "t"}]}
                ]}
            ],
            "static_locals": {"ns": "v2"},
            "dyn_locals": [{"tags": ["a", "b&c"]}, {"tags": []}],
        },
    ]
    return {
        "idx": 2, "split": "train", "slug": "pugjs/pug", "lic": "MIT",
        "lang": "javascript", "subtrack": "futamura_f2_pug_dom_spec", "exts": (".js",),
        "contract": contract_js("main.js"),
        "starter": {"ir.js": s_ir, "specialize.js": s_spec, "main.js": s_main},
        "gold": {"ir.js": s_ir, "specialize.js": g_spec, "main.js": s_main},
        "edit_files": ["specialize.js"],
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": (
            "Implement a multi-file Futamura F2 DOM template specializer in `dst://specialize.js` "
            "(grounded alongside real-OSS `pugjs/pug` in `src://upstream/`).\n"
            "Requirements:\n"
            "- Specialize `text`, `var`, `tag` (sorted attribute keys, static or `{var}` dynamic attrs), `if`, and `each` nodes against `staticLocals`.\n"
            "- HTML-escape `&`, `<`, `>`, `\"`, unroll static `each` arrays, prune static `if` branches, and fuse consecutive `HTML` ops into one `{op: \"HTML\", val: ...}` under schema `pug.f2.residual/1`.\n"
            "- Implement `renderResidual(prog, dynLocals)` to execute residual `HTML`/`ESC`/`IF`/`EACH` ops."
        ),
    }


# =============================================================================
# 8C-03 (train, Go): munificent/wren — Futamura F2/F3 Function-Inlining VM Specializer
# =============================================================================

def _spec_8c_03_f2_wren_go() -> dict[str, Any]:
    go_mod = "module wrenspec\n\ngo 1.22\n"
    s_ir = r"""package main

type Node struct {
	Kind string  `json:"kind"`
	Val  int64   `json:"val,omitempty"`
	Name string  `json:"name,omitempty"`
	Op   string  `json:"op,omitempty"`
	Fn   string  `json:"fn,omitempty"`
	Args []*Node `json:"args,omitempty"`
	A    *Node   `json:"a,omitempty"`
	B    *Node   `json:"b,omitempty"`
	Cond *Node   `json:"cond,omitempty"`
	Then *Node   `json:"then,omitempty"`
	Else *Node   `json:"else,omitempty"`
}

type FuncDef struct {
	Params []string `json:"params"`
	Body   *Node    `json:"body"`
}

type Op struct {
	Op   string `json:"op"`
	Val  int64  `json:"val,omitempty"`
	Name string `json:"name,omitempty"`
	Dest int    `json:"dest,omitempty"`
}

type ResidualProg struct {
	Schema string `json:"schema"`
	Ops    []Op   `json:"ops"`
}
"""
    s_mix = r"""package main

func MixProgram(funcs map[string]FuncDef, entry string, staticArgs map[string]int64) ResidualProg {
	return ResidualProg{Schema: "wren.f2.vm/1", Ops: []Op{{Op: "PUSH", Val: 0}}}
}
"""
    s_vm = r"""package main

func ExecBytecode(prog ResidualProg, dynArgs map[string]int64) int64 {
	return 0
}
"""
    s_main = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Funcs      map[string]FuncDef `json:"funcs"`
	Entry      string             `json:"entry"`
	StaticArgs map[string]int64   `json:"static_args"`
	DynArgs    []map[string]int64 `json:"dyn_args"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	prog := MixProgram(req.Funcs, req.Entry, req.StaticArgs)
	res := make([]int64, len(req.DynArgs))
	for i, d := range req.DynArgs {
		res[i] = ExecBytecode(prog, d)
	}
	b, _ := json.Marshal(map[string]any{"program": prog, "results": res})
	fmt.Println(string(b))
}
"""
    g_mix = r"""package main

func evalOp(op string, a, b int64) int64 {
	switch op {
	case "ADD":
		return a + b
	case "SUB":
		return a - b
	case "MUL":
		return a * b
	case "GT":
		if a > b {
			return 1
		}
		return 0
	case "EQ":
		if a == b {
			return 1
		}
		return 0
	default:
		return 0
	}
}

func specNode(n *Node, funcs map[string]FuncDef, env map[string]*Node, depth int) *Node {
	if n == nil || depth > 12 {
		return &Node{Kind: "CONST", Val: 0}
	}
	switch n.Kind {
	case "CONST":
		return &Node{Kind: "CONST", Val: n.Val}
	case "VAR":
		if bound, ok := env[n.Name]; ok {
			return bound
		}
		return &Node{Kind: "VAR", Name: n.Name}
	case "BIN":
		a := specNode(n.A, funcs, env, depth+1)
		b := specNode(n.B, funcs, env, depth+1)
		if a.Kind == "CONST" && b.Kind == "CONST" {
			return &Node{Kind: "CONST", Val: evalOp(n.Op, a.Val, b.Val)}
		}
		if n.Op == "ADD" && b.Kind == "CONST" && b.Val == 0 {
			return a
		}
		if n.Op == "ADD" && a.Kind == "CONST" && a.Val == 0 {
			return b
		}
		if n.Op == "MUL" && ((a.Kind == "CONST" && a.Val == 0) || (b.Kind == "CONST" && b.Val == 0)) {
			return &Node{Kind: "CONST", Val: 0}
		}
		if n.Op == "MUL" && b.Kind == "CONST" && b.Val == 1 {
			return a
		}
		if n.Op == "MUL" && a.Kind == "CONST" && a.Val == 1 {
			return b
		}
		return &Node{Kind: "BIN", Op: n.Op, A: a, B: b}
	case "IF":
		c := specNode(n.Cond, funcs, env, depth+1)
		if c.Kind == "CONST" {
			if c.Val != 0 {
				return specNode(n.Then, funcs, env, depth+1)
			}
			return specNode(n.Else, funcs, env, depth+1)
		}
		return &Node{
			Kind: "IF",
			Cond: c,
			Then: specNode(n.Then, funcs, env, depth+1),
			Else: specNode(n.Else, funcs, env, depth+1),
		}
	case "CALL":
		fd := funcs[n.Fn]
		calleeEnv := make(map[string]*Node, len(fd.Params))
		for i, pname := range fd.Params {
			if i < len(n.Args) {
				calleeEnv[pname] = specNode(n.Args[i], funcs, env, depth+1)
			}
		}
		return specNode(fd.Body, funcs, calleeEnv, depth+1)
	default:
		return &Node{Kind: "CONST", Val: 0}
	}
}

func emitNode(n *Node, ops *[]Op) {
	switch n.Kind {
	case "CONST":
		*ops = append(*ops, Op{Op: "PUSH", Val: n.Val})
	case "VAR":
		*ops = append(*ops, Op{Op: "ARG", Name: n.Name})
	case "BIN":
		emitNode(n.A, ops)
		emitNode(n.B, ops)
		*ops = append(*ops, Op{Op: n.Op})
	case "IF":
		emitNode(n.Cond, ops)
		jzIdx := len(*ops)
		*ops = append(*ops, Op{Op: "JZ", Dest: 0})
		emitNode(n.Then, ops)
		jmpIdx := len(*ops)
		*ops = append(*ops, Op{Op: "JMP", Dest: 0})
		(*ops)[jzIdx].Dest = len(*ops)
		emitNode(n.Else, ops)
		(*ops)[jmpIdx].Dest = len(*ops)
	}
}

func MixProgram(funcs map[string]FuncDef, entry string, staticArgs map[string]int64) ResidualProg {
	env := make(map[string]*Node, len(staticArgs))
	for k, v := range staticArgs {
		env[k] = &Node{Kind: "CONST", Val: v}
	}
	fd := funcs[entry]
	folded := specNode(fd.Body, funcs, env, 0)
	var ops []Op
	emitNode(folded, &ops)
	return ResidualProg{Schema: "wren.f2.vm/1", Ops: ops}
}
"""
    g_vm = r"""package main

func ExecBytecode(prog ResidualProg, dynArgs map[string]int64) int64 {
	st := make([]int64, 0, 16)
	pc := 0
	for pc < len(prog.Ops) {
		ins := prog.Ops[pc]
		switch ins.Op {
		case "PUSH":
			st = append(st, ins.Val)
			pc++
		case "ARG":
			st = append(st, dynArgs[ins.Name])
			pc++
		case "ADD", "SUB", "MUL", "GT", "EQ":
			b := st[len(st)-1]
			a := st[len(st)-2]
			st = st[:len(st)-2]
			st = append(st, evalOp(ins.Op, a, b))
			pc++
		case "JZ":
			c := st[len(st)-1]
			st = st[:len(st)-1]
			if c == 0 {
				pc = ins.Dest
			} else {
				pc++
			}
		case "JMP":
			pc = ins.Dest
		default:
			pc++
		}
	}
	if len(st) == 0 {
		return 0
	}
	return st[len(st)-1]
}
"""
    pub = [
        {
            "funcs": {
                "affine": {"params": ["x", "m", "b"], "body": {"kind": "BIN", "op": "ADD", "a": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "m"}}, "b": {"kind": "VAR", "name": "b"}}},
                "main": {"params": ["x", "scale"], "body": {"kind": "CALL", "fn": "affine", "args": [{"kind": "VAR", "name": "x"}, {"kind": "VAR", "name": "scale"}, {"kind": "CONST", "val": 5}]}},
            },
            "entry": "main",
            "static_args": {"scale": 4},
            "dyn_args": [{"x": 3}, {"x": 10}],
        },
        {
            "funcs": {
                "clamp_pos": {"params": ["v"], "body": {"kind": "IF", "cond": {"kind": "BIN", "op": "GT", "a": {"kind": "VAR", "name": "v"}, "b": {"kind": "CONST", "val": 0}}, "then": {"kind": "VAR", "name": "v"}, "else": {"kind": "CONST", "val": 0}}},
                "main": {"params": ["a", "b"], "body": {"kind": "CALL", "fn": "clamp_pos", "args": [{"kind": "BIN", "op": "SUB", "a": {"kind": "VAR", "name": "a"}, "b": {"kind": "VAR", "name": "b"}}]}},
            },
            "entry": "main",
            "static_args": {"b": 10},
            "dyn_args": [{"a": 4}, {"a": 17}],
        },
    ]
    priv = [
        {
            "funcs": {
                "sq": {"params": ["u"], "body": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "u"}, "b": {"kind": "VAR", "name": "u"}}},
                "main": {"params": ["k", "x"], "body": {"kind": "IF", "cond": {"kind": "BIN", "op": "EQ", "a": {"kind": "VAR", "name": "k"}, "b": {"kind": "CONST", "val": 2}}, "then": {"kind": "CALL", "fn": "sq", "args": [{"kind": "VAR", "name": "x"}]}, "else": {"kind": "VAR", "name": "x"}}},
            },
            "entry": "main",
            "static_args": {"k": 2},
            "dyn_args": [{"x": 5}, {"x": -7}],
        },
        {
            "funcs": {
                "step": {"params": ["x", "w"], "body": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "w"}}},
                "main": {"params": ["x", "w"], "body": {"kind": "CALL", "fn": "step", "args": [{"kind": "VAR", "name": "x"}, {"kind": "VAR", "name": "w"}]}},
            },
            "entry": "main",
            "static_args": {"w": 1},
            "dyn_args": [{"x": 42}, {"x": -9}],
        },
    ]
    return {
        "idx": 3, "split": "train", "slug": "munificent/wren", "lic": "MIT",
        "lang": "go", "subtrack": "futamura_f2_wren_inline_vm", "exts": (".c", ".h", ".wren"),
        "contract": contract_go("main.go"),
        "starter": {"go.mod": go_mod, "ir.go": s_ir, "mix.go": s_mix, "vm.go": s_vm, "main.go": s_main},
        "gold": {"go.mod": go_mod, "ir.go": s_ir, "mix.go": g_mix, "vm.go": g_vm, "main.go": s_main},
        "edit_files": ["mix.go", "vm.go"],
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": (
            "Implement a multi-file Futamura F2 function-inlining specializer and bytecode VM in `dst://mix.go` and `dst://vm.go` "
            "(grounded alongside real-OSS `munificent/wren` in `src://upstream/`).\n"
            "Requirements:\n"
            "- `MixProgram(funcs, entry, staticArgs)` specializes `entry` by inlining `CALL` sites with specialized argument environments, "
            "constant-folding `ADD`/`SUB`/`MUL`/`GT`/`EQ`, eliminating `x+0`, `0+x`, `x*1`, `1*x`, `x*0`, `0*x`, pruning static `IF` branches, "
            "and emitting residual bytecode under schema `wren.f2.vm/1` (`PUSH`, `ARG`, binary ops, `JZ`, `JMP`).\n"
            "- `ExecBytecode(prog, dynArgs)` executes the residual bytecode on each dynamic argument map."
        ),
    }


# =============================================================================
# 8C-04 (dev, Rust): peggyjs/peggy — Futamura F2 PEG Grammar Parser-Generator Specializer
# =============================================================================

def _spec_8c_04_f2_peg_rust() -> dict[str, Any]:
    s_gram = r"""#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Lit(String),
    Seq(Vec<Expr>),
    Choice(Vec<Expr>),
    Star(Box<Expr>),
    Ref(String),
}

pub struct Grammar {
    pub start: String,
    pub rules: Vec<(String, Expr)>,
}

impl Expr {
    pub fn to_json(&self) -> String {
        match self {
            Expr::Lit(s) => format!("{{\"k\":\"lit\",\"v\":\"{}\"}}", s),
            Expr::Seq(xs) => {
                let inner: Vec<String> = xs.iter().map(|e| e.to_json()).collect();
                format!("{{\"k\":\"seq\",\"xs\":[{}]}}", inner.join(","))
            }
            Expr::Choice(xs) => {
                let inner: Vec<String> = xs.iter().map(|e| e.to_json()).collect();
                format!("{{\"k\":\"choice\",\"xs\":[{}]}}", inner.join(","))
            }
            Expr::Star(e) => format!("{{\"k\":\"star\",\"e\":{}}}", e.to_json()),
            Expr::Ref(r) => format!("{{\"k\":\"ref\",\"r\":\"{}\"}}", r),
        }
    }
}
"""
    s_spec = r"""use crate::grammar::{Expr, Grammar};

pub fn specialize_grammar(g: &Grammar) -> Expr {
    let _ = g;
    Expr::Lit(String::new())
}

pub fn parse_expr(e: &Expr, input: &str, pos: usize) -> Option<usize> {
    let _ = (e, input, pos);
    None
}
"""
    s_main = r"""mod grammar;
mod specialize;

use grammar::{Expr, Grammar};
use std::io::{self, Read};

fn build_case(id: usize) -> (Grammar, Vec<String>) {
    match id {
        0 => (
            Grammar {
                start: "main".into(),
                rules: vec![
                    ("a".into(), Expr::Lit("foo".into())),
                    ("b".into(), Expr::Lit("_bar".into())),
                    ("dead".into(), Expr::Lit("unused".into())),
                    ("main".into(), Expr::Seq(vec![
                        Expr::Ref("a".into()),
                        Expr::Ref("b".into()),
                        Expr::Star(Box::new(Expr::Lit("!".into()))),
                    ])),
                ],
            },
            vec!["foo_bar!!!".into(), "foo_bar".into(), "foo_baz".into()],
        ),
        1 => (
            Grammar {
                start: "stmt".into(),
                rules: vec![
                    ("kw".into(), Expr::Choice(vec![Expr::Lit("let ".into()), Expr::Lit("var ".into())])),
                    ("id".into(), Expr::Choice(vec![Expr::Lit("x".into()), Expr::Lit("y".into())])),
                    ("stmt".into(), Expr::Seq(vec![Expr::Ref("kw".into()), Expr::Ref("id".into()), Expr::Lit(";".into())])),
                ],
            },
            vec!["let x;".into(), "var y;".into(), "const x;".into()],
        ),
        2 => (
            Grammar {
                start: "url".into(),
                rules: vec![
                    ("scheme".into(), Expr::Lit("http".into())),
                    ("sep".into(), Expr::Lit("://".into())),
                    ("host".into(), Expr::Choice(vec![Expr::Lit("api".into()), Expr::Lit("cdn".into())])),
                    ("url".into(), Expr::Seq(vec![
                        Expr::Seq(vec![Expr::Ref("scheme".into()), Expr::Ref("sep".into())]),
                        Expr::Ref("host".into()),
                        Expr::Star(Box::new(Expr::Seq(vec![Expr::Lit("/".into()), Expr::Lit("v1".into())]))),
                    ])),
                ],
            },
            vec!["http://api/v1/v1".into(), "http://cdn".into(), "ftp://api".into()],
        ),
        _ => (
            Grammar {
                start: "tok".into(),
                rules: vec![
                    ("p".into(), Expr::Lit("0x".into())),
                    ("d".into(), Expr::Choice(vec![Expr::Lit("a".into()), Expr::Lit("f".into())])),
                    ("tok".into(), Expr::Seq(vec![Expr::Ref("p".into()), Expr::Ref("d".into()), Expr::Star(Box::new(Expr::Ref("d".into())))])),
                ],
            },
            vec!["0xafaf".into(), "0xa".into(), "0x".into()],
        ),
    }
}

fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let cid: usize = s.trim().parse().unwrap_or(0);
    let (g, inputs) = build_case(cid);
    let spec = specialize::specialize_grammar(&g);
    let mut res = Vec::new();
    for inp in &inputs {
        let got = specialize::parse_expr(&spec, inp, 0);
        let full = got == Some(inp.len());
        let consumed = got.map(|v| v as i64).unwrap_or(-1);
        res.push(format!("{{\"ok\":{},\"len\":{}}}", if full { "true" } else { "false" }, consumed));
    }
    println!("{{\"residual\":{},\"matches\":[{}]}}", spec.to_json(), res.join(","));
}
"""
    g_spec = r"""use crate::grammar::{Expr, Grammar};
use std::collections::HashMap;

fn inline_and_simplify(e: &Expr, table: &HashMap<&str, &Expr>, depth: usize) -> Expr {
    if depth > 16 {
        return e.clone();
    }
    match e {
        Expr::Lit(s) => Expr::Lit(s.clone()),
        Expr::Ref(name) => {
            if let Some(target) = table.get(name.as_str()) {
                inline_and_simplify(target, table, depth + 1)
            } else {
                Expr::Ref(name.clone())
            }
        }
        Expr::Star(inner) => Expr::Star(Box::new(inline_and_simplify(inner, table, depth + 1))),
        Expr::Choice(xs) => {
            let mut flat = Vec::new();
            for x in xs {
                let sx = inline_and_simplify(x, table, depth + 1);
                if let Expr::Choice(sub) = sx {
                    flat.extend(sub);
                } else {
                    flat.push(sx);
                }
            }
            if flat.len() == 1 {
                flat.pop().unwrap()
            } else {
                Expr::Choice(flat)
            }
        }
        Expr::Seq(xs) => {
            let mut flat: Vec<Expr> = Vec::new();
            for x in xs {
                let sx = inline_and_simplify(x, table, depth + 1);
                match sx {
                    Expr::Seq(sub) => {
                        for item in sub {
                            push_seq(&mut flat, item);
                        }
                    }
                    other => push_seq(&mut flat, other),
                }
            }
            if flat.is_empty() {
                Expr::Lit(String::new())
            } else if flat.len() == 1 {
                flat.pop().unwrap()
            } else {
                Expr::Seq(flat)
            }
        }
    }
}

fn push_seq(dst: &mut Vec<Expr>, item: Expr) {
    if let Expr::Lit(ref s) = item {
        if s.is_empty() {
            return;
        }
        if let Some(Expr::Lit(prev)) = dst.last_mut() {
            prev.push_str(s);
            return;
        }
    }
    dst.push(item);
}

pub fn specialize_grammar(g: &Grammar) -> Expr {
    let mut table: HashMap<&str, &Expr> = HashMap::new();
    for (k, v) in &g.rules {
        table.insert(k.as_str(), v);
    }
    let root = table.get(g.start.as_str()).expect("missing start rule");
    inline_and_simplify(root, &table, 0)
}

pub fn parse_expr(e: &Expr, input: &str, pos: usize) -> Option<usize> {
    match e {
        Expr::Lit(lit) => {
            if input[pos..].starts_with(lit.as_str()) {
                Some(pos + lit.len())
            } else {
                None
            }
        }
        Expr::Seq(xs) => {
            let mut cur = pos;
            for x in xs {
                cur = parse_expr(x, input, cur)?;
            }
            Some(cur)
        }
        Expr::Choice(xs) => {
            for x in xs {
                if let Some(next) = parse_expr(x, input, pos) {
                    return Some(next);
                }
            }
            None
        }
        Expr::Star(inner) => {
            let mut cur = pos;
            while let Some(next) = parse_expr(inner, input, cur) {
                if next == cur {
                    break;
                }
                cur = next;
            }
            Some(cur)
        }
        Expr::Ref(_) => None,
    }
}
"""
    return {
        "idx": 4, "split": "dev", "slug": "peggyjs/peggy", "lic": "MIT",
        "lang": "rust", "subtrack": "futamura_f2_peg_specializer", "exts": (".js",),
        "contract": contract_rust("main.rs"),
        "starter": {"grammar.rs": s_gram, "specialize.rs": s_spec, "main.rs": s_main},
        "gold": {"grammar.rs": s_gram, "specialize.rs": g_spec, "main.rs": s_main},
        "edit_files": ["specialize.rs"],
        "pub_inputs": ["0", "1"], "priv_inputs": ["2", "3"],
        "raw_stdin": True,
        "prompt": (
            "Implement a multi-file Futamura F2 PEG grammar specializer and residual parser in `dst://specialize.rs` "
            "(grounded alongside real-OSS `peggyjs/peggy` in `src://upstream/`).\n"
            "Requirements:\n"
            "- `specialize_grammar(g: &Grammar) -> Expr` inlines rule `Ref`s starting from `g.start` (dropping unreachable rules), "
            "flattens nested `Seq`/`Choice`, fuses adjacent `Lit` segments inside `Seq`, and unwraps singleton `Seq`/`Choice`.\n"
            "- `parse_expr(e: &Expr, input: &str, pos: usize) -> Option<usize>` executes ordered PEG matching (`Lit`, `Seq`, `Choice`, greedy `Star`)."
        ),
    }


# =============================================================================
# 8C-05 (train, JS -> Python): semver/semver — SemVer 2.0.0 Parser & Range Matcher
# =============================================================================

def _spec_8c_05_transpile_semver_py() -> dict[str, Any]:
    s_parser = '''"""SemVer 2.0.0 parser and precedence comparator (transpiled from semver/semver)."""

def parse_semver(text: str) -> dict:
    return {"major": 0, "minor": 0, "patch": 0, "prerelease": [], "build": []}

def compare_semver(a: str, b: str) -> int:
    return 0
'''
    s_ranges = '''"""SemVer comparator range evaluator (^, ~, >=, <=, >, <, =, hyphen, ||)."""
from parser import parse_semver, compare_semver

def satisfies(version: str, range_expr: str) -> bool:
    return False
'''
    s_main = '''import json
import sys
from parser import parse_semver, compare_semver
from ranges import satisfies

def main() -> None:
    req = json.loads(sys.stdin.read())
    parsed = [parse_semver(v) for v in req.get("parse", [])]
    cmps = [compare_semver(a, b) for a, b in req.get("compare", [])]
    sats = [satisfies(v, r) for v, r in req.get("satisfies", [])]
    print(json.dumps({"parsed": parsed, "compare": cmps, "satisfies": sats}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_parser = '''"""SemVer 2.0.0 parser and precedence comparator (transpiled from semver/semver)."""
import re

SEMVER_RE = re.compile(
    r"^v?(0|[1-9]\\d*)\\.(0|[1-9]\\d*)\\.(0|[1-9]\\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?"
    r"(?:\\+([0-9A-Za-z-]+(?:\\.[0-9A-Za-z-]+)*))?$"
)

def parse_semver(text: str) -> dict:
    m = SEMVER_RE.match(text.strip())
    if not m:
        raise ValueError(f"invalid semver: {text!r}")
    pre = [int(x) if x.isdigit() else x for x in m.group(4).split(".")] if m.group(4) else []
    bld = m.group(5).split(".") if m.group(5) else []
    return {
        "major": int(m.group(1)),
        "minor": int(m.group(2)),
        "patch": int(m.group(3)),
        "prerelease": pre,
        "build": bld,
    }

def _cmp_id(a, b) -> int:
    ai, bi = isinstance(a, int), isinstance(b, int)
    if ai and bi:
        return -1 if a < b else (1 if a > b else 0)
    if ai != bi:
        return -1 if ai else 1
    return -1 if a < b else (1 if a > b else 0)

def compare_parsed(pa: dict, pb: dict) -> int:
    for k in ("major", "minor", "patch"):
        if pa[k] != pb[k]:
            return -1 if pa[k] < pb[k] else 1
    ra, rb = pa["prerelease"], pb["prerelease"]
    if not ra and not rb:
        return 0
    if not ra:
        return 1
    if not rb:
        return -1
    for xa, xb in zip(ra, rb):
        c = _cmp_id(xa, xb)
        if c != 0:
            return c
    return -1 if len(ra) < len(rb) else (1 if len(ra) > len(rb) else 0)

def compare_semver(a: str, b: str) -> int:
    return compare_parsed(parse_semver(a), parse_semver(b))
'''
    g_ranges = '''"""SemVer comparator range evaluator (^, ~, >=, <=, >, <, =, hyphen, ||)."""
import re
from parser import compare_parsed, parse_semver

def _expand_token(tok: str) -> list[tuple[str, dict]]:
    tok = tok.strip()
    if tok.startswith("^"):
        p = parse_semver(tok[1:])
        ma, mi, pa = p["major"], p["minor"], p["patch"]
        if ma > 0:
            hi = {"major": ma + 1, "minor": 0, "patch": 0, "prerelease": [], "build": []}
        elif mi > 0:
            hi = {"major": 0, "minor": mi + 1, "patch": 0, "prerelease": [], "build": []}
        else:
            hi = {"major": 0, "minor": 0, "patch": pa + 1, "prerelease": [], "build": []}
        return [(">=", p), ("<", hi)]
    if tok.startswith("~"):
        p = parse_semver(tok[1:])
        hi = {"major": p["major"], "minor": p["minor"] + 1, "patch": 0, "prerelease": [], "build": []}
        return [(">=", p), ("<", hi)]
    for op in (">=", "<=", ">", "<", "="):
        if tok.startswith(op):
            return [(op, parse_semver(tok[len(op):]))]
    return [("=", parse_semver(tok))]

def _check_op(pv: dict, op: str, target: dict) -> bool:
    c = compare_parsed(pv, target)
    if op == "=":  return c == 0
    if op == ">=": return c >= 0
    if op == "<=": return c <= 0
    if op == ">":  return c > 0
    if op == "<":  return c < 0
    return False

def _satisfies_clause(pv: dict, clause: str) -> bool:
    clause = clause.strip()
    if " - " in clause:
        lo_s, hi_s = [x.strip() for x in clause.split(" - ", 1)]
        comps = [(">=", parse_semver(lo_s)), ("<=", parse_semver(hi_s))]
    else:
        comps = []
        for tok in clause.split():
            comps.extend(_expand_token(tok))
    if pv["prerelease"]:
        # SemVer prerelease rule: only matches if some comparator in the clause has same major.minor.patch with a prerelease
        ok_pre = any(
            t["prerelease"] and (pv["major"], pv["minor"], pv["patch"]) == (t["major"], t["minor"], t["patch"])
            for _, t in comps
        )
        if not ok_pre:
            return False
    return all(_check_op(pv, op, t) for op, t in comps)

def satisfies(version: str, range_expr: str) -> bool:
    pv = parse_semver(version)
    return any(_satisfies_clause(pv, cl) for cl in range_expr.split("||"))
'''
    pub = [
        {
            "parse": ["1.2.3", "v2.0.0-alpha.1+build.7"],
            "compare": [["1.0.0-alpha", "1.0.0-alpha.1"], ["1.0.0-beta.2", "1.0.0-beta.11"], ["1.0.0-rc.1", "1.0.0"], ["1.0.0+a", "1.0.0+b"]],
            "satisfies": [["1.4.2", "^1.2.3"], ["2.0.0", "^1.2.3"], ["1.2.9", "~1.2.3"], ["1.3.0", "~1.2.3"]],
        }
    ]
    priv = [
        {
            "parse": ["0.2.3-0.3.7", "10.0.1+20130313"],
            "compare": [["0.9.9", "1.0.0"], ["1.0.0-1", "1.0.0-alpha"], ["2.1.0", "2.1.0"]],
            "satisfies": [
                ["0.2.5", "^0.2.3"], ["0.3.0", "^0.2.3"], ["0.0.3", "^0.0.3"], ["0.0.4", "^0.0.3"],
                ["1.5.0", "1.2.0 - 2.0.0"], ["2.1.0", ">=1.0.0 <2.0.0 || >=2.1.0"],
                ["1.2.3-alpha.2", ">=1.2.3-alpha.1 <2.0.0"], ["1.2.4-alpha.1", ">=1.2.3-alpha.1 <2.0.0"],
            ],
        }
    ]
    return {
        "idx": 5, "split": "train", "slug": "semver/semver", "lic": "ISC",
        "lang": "python", "subtrack": "transpile_js_to_py_semver", "exts": (".js", ".md"),
        "contract": contract_py("main.py"),
        "starter": {"parser.py": s_parser, "ranges.py": s_ranges, "main.py": s_main},
        "gold": {"parser.py": g_parser, "ranges.py": g_ranges, "main.py": s_main},
        "edit_files": ["parser.py", "ranges.py"],
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": (
            "Transpile the SemVer 2.0.0 parser, precedence comparator, and range matcher from real-OSS `semver/semver` (`src://upstream/`) "
            "into Python across `dst://parser.py` and `dst://ranges.py`.\n"
            "Requirements:\n"
            "- `parse_semver(text)` parses optional `v` prefix, `major.minor.patch`, dotted prerelease identifiers (numeric as `int`, alphanumeric as `str`), and build metadata.\n"
            "- `compare_semver(a, b)` implements exact SemVer 2.0.0 precedence (ignoring build metadata; numeric < alphanumeric prerelease; release > prerelease).\n"
            "- `satisfies(version, range_expr)` supports `^`, `~`, `>=`, `<=`, `>`, `<`, `=`, hyphen `lo - hi`, space-AND, `||`-OR, and SemVer prerelease tuple matching."
        ),
    }


# =============================================================================
# 8C-06 (train, Python -> JS): python-jsonschema/jsonschema — Draft-7 Validator
# =============================================================================

def _spec_8c_06_transpile_jsonschema_js() -> dict[str, Any]:
    s_comb = '''"use strict";
function checkCombinators(schema, value, validateFn) {
  return [];
}
module.exports = { checkCombinators };
'''
    s_val = '''"use strict";
const { checkCombinators } = require("./combinators");
function validate(schema, value, path = "$") {
  return [];
}
module.exports = { validate };
'''
    s_main = '''"use strict";
const fs = require("fs");
const { validate } = require("./validator");

const req = JSON.parse(fs.readFileSync(0, "utf8"));
const results = req.cases.map((c) => {
  const errs = validate(c.schema, c.instance);
  return { valid: errs.length === 0, error_count: errs.length };
});
process.stdout.write(JSON.stringify({ results }) + "\\n");
'''
    g_comb = '''"use strict";

function checkCombinators(schema, value, validateFn, path) {
  const errs = [];
  if (Array.isArray(schema.allOf)) {
    for (const sub of schema.allOf) {
      errs.push(...validateFn(sub, value, path));
    }
  }
  if (Array.isArray(schema.anyOf)) {
    const ok = schema.anyOf.some((sub) => validateFn(sub, value, path).length === 0);
    if (!ok) errs.push(`${path}:anyOf`);
  }
  if (Array.isArray(schema.oneOf)) {
    const cnt = schema.oneOf.filter((sub) => validateFn(sub, value, path).length === 0).length;
    if (cnt !== 1) errs.push(`${path}:oneOf(${cnt})`);
  }
  if (schema.not && typeof schema.not === "object") {
    if (validateFn(schema.not, value, path).length === 0) {
      errs.push(`${path}:not`);
    }
  }
  return errs;
}

module.exports = { checkCombinators };
'''
    g_val = '''"use strict";
const { checkCombinators } = require("./combinators");

function deepEqual(a, b) {
  if (a === b) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    if (a.length !== b.length) return false;
    return a.every((v, i) => deepEqual(v, b[i]));
  }
  if (typeof a === "object") {
    const ka = Object.keys(a).sort();
    const kb = Object.keys(b).sort();
    if (ka.length !== kb.length) return false;
    return ka.every((k, i) => k === kb[i] && deepEqual(a[k], b[k]));
  }
  return false;
}

function matchesType(t, v) {
  if (t === "null") return v === null;
  if (t === "boolean") return typeof v === "boolean";
  if (t === "string") return typeof v === "string";
  if (t === "array") return Array.isArray(v);
  if (t === "object") return v !== null && typeof v === "object" && !Array.isArray(v);
  if (t === "number") return typeof v === "number" && Number.isFinite(v);
  if (t === "integer") return typeof v === "number" && Number.isInteger(v);
  return false;
}

function validate(schema, value, path = "$") {
  const errs = [];
  if (schema.type !== undefined) {
    const allowed = Array.isArray(schema.type) ? schema.type : [schema.type];
    if (!allowed.some((t) => matchesType(t, value))) {
      errs.push(`${path}:type`);
    }
  }
  if (Array.isArray(schema.enum)) {
    if (!schema.enum.some((e) => deepEqual(e, value))) errs.push(`${path}:enum`);
  }
  if (Object.prototype.hasOwnProperty.call(schema, "const")) {
    if (!deepEqual(schema.const, value)) errs.push(`${path}:const`);
  }
  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) errs.push(`${path}:minimum`);
    if (schema.maximum !== undefined && value > schema.maximum) errs.push(`${path}:maximum`);
  }
  if (typeof value === "string") {
    if (schema.minLength !== undefined && value.length < schema.minLength) errs.push(`${path}:minLength`);
    if (schema.maxLength !== undefined && value.length > schema.maxLength) errs.push(`${path}:maxLength`);
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) errs.push(`${path}:minItems`);
    if (schema.items && typeof schema.items === "object") {
      value.forEach((item, idx) => errs.push(...validate(schema.items, item, `${path}[${idx}]`)));
    }
  }
  if (value !== null && typeof value === "object" && !Array.isArray(value)) {
    if (Array.isArray(schema.required)) {
      for (const reqKey of schema.required) {
        if (!Object.prototype.hasOwnProperty.call(value, reqKey)) errs.push(`${path}:required:${reqKey}`);
      }
    }
    const props = schema.properties || {};
    for (const k of Object.keys(value)) {
      if (Object.prototype.hasOwnProperty.call(props, k)) {
        errs.push(...validate(props[k], value[k], `${path}.${k}`));
      } else if (schema.additionalProperties === false) {
        errs.push(`${path}:additionalProperties:${k}`);
      } else if (schema.additionalProperties && typeof schema.additionalProperties === "object") {
        errs.push(...validate(schema.additionalProperties, value[k], `${path}.${k}`));
      }
    }
  }
  errs.push(...checkCombinators(schema, value, validate, path));
  return errs;
}

module.exports = { validate };
'''
    pub = [
        {
            "cases": [
                {"schema": {"type": "object", "required": ["id", "score"], "properties": {"id": {"type": "integer", "minimum": 1}, "score": {"type": "number", "maximum": 100}}, "additionalProperties": False}, "instance": {"id": 5, "score": 92.5}},
                {"schema": {"type": "object", "required": ["id", "score"], "properties": {"id": {"type": "integer", "minimum": 1}, "score": {"type": "number", "maximum": 100}}, "additionalProperties": False}, "instance": {"id": 0, "score": 120, "extra": True}},
                {"schema": {"oneOf": [{"type": "integer", "minimum": 10}, {"type": "integer", "maximum": 20}]}, "instance": 15},
            ]
        }
    ]
    priv = [
        {
            "cases": [
                {"schema": {"type": "array", "minItems": 2, "items": {"anyOf": [{"type": "string", "minLength": 2}, {"type": "integer"}]}}, "instance": ["ok", 7]},
                {"schema": {"type": "array", "minItems": 2, "items": {"anyOf": [{"type": "string", "minLength": 2}, {"type": "integer"}]}}, "instance": ["x"]},
                {"schema": {"allOf": [{"type": "string", "maxLength": 5}, {"not": {"enum": ["admin", "root"]}}]}, "instance": "guest"},
                {"schema": {"allOf": [{"type": "string", "maxLength": 5}, {"not": {"enum": ["admin", "root"]}}]}, "instance": "root"},
                {"schema": {"type": ["null", "boolean"], "const": True}, "instance": None},
            ]
        }
    ]
    return {
        "idx": 6, "split": "train", "slug": "python-jsonschema/jsonschema", "lic": "MIT",
        "lang": "javascript", "subtrack": "transpile_py_to_js_jsonschema", "exts": (".py",),
        "contract": contract_js("main.js"),
        "starter": {"combinators.js": s_comb, "validator.js": s_val, "main.js": s_main},
        "gold": {"combinators.js": g_comb, "validator.js": g_val, "main.js": s_main},
        "edit_files": ["combinators.js", "validator.js"],
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": (
            "Transpile a JSON Schema Draft-7 core validator from real-OSS Python `python-jsonschema/jsonschema` (`src://upstream/`) "
            "into Node.js across `dst://combinators.js` and `dst://validator.js`.\n"
            "Requirements:\n"
            "- Support `type` (scalar or array of types including `integer` vs `number`, `null`, `array`, `object`), `enum`, `const`, "
            "`minimum`/`maximum`, `minLength`/`maxLength`, `minItems`/`items`, `required`/`properties`/`additionalProperties` (bool or schema), "
            "and combinators `allOf`, `anyOf`, `oneOf`, `not`.\n"
            "- Return an empty array when valid and one error string per violation when invalid."
        ),
    }


# =============================================================================
# 8C-07 (train, JS -> Go): dcodeIO/protobuf.js — Protobuf Binary Wire Codec
# =============================================================================

def _spec_8c_07_transpile_protobuf_go() -> dict[str, Any]:
    go_mod = "module pbwire\n\ngo 1.22\n"
    s_varint = r"""package main

func EncodeVarint(v uint64) []byte { return nil }
func DecodeVarint(buf []byte, off int) (uint64, int, error) { return 0, off, nil }
func ZigZagEncode(n int64) uint64 { return 0 }
func ZigZagDecode(u uint64) int64 { return 0 }
"""
    s_wire = r"""package main

type FieldVal struct {
	FieldNum uint64 `json:"field"`
	Kind     string `json:"kind"` // "uint64" | "sint64" | "string"
	UVal     uint64 `json:"uval,omitempty"`
	SVal     int64  `json:"sval,omitempty"`
	StrVal   string `json:"strval,omitempty"`
}

func EncodeMessage(fields []FieldVal) []byte { return nil }
func DecodeMessage(buf []byte, schema map[uint64]string) ([]FieldVal, error) { return nil, nil }
"""
    s_main = r"""package main

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Fields []FieldVal        `json:"fields"`
	Schema map[uint64]string `json:"schema"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	wire := EncodeMessage(req.Fields)
	dec, err := DecodeMessage(wire, req.Schema)
	if err != nil {
		fmt.Fprintf(os.Stderr, "decode error: %v\n", err)
		os.Exit(1)
	}
	b, _ := json.Marshal(map[string]any{"hex": hex.EncodeToString(wire), "decoded": dec})
	fmt.Println(string(b))
}
"""
    g_varint = r"""package main

import "errors"

func EncodeVarint(v uint64) []byte {
	var out []byte
	for v >= 0x80 {
		out = append(out, byte(v)|0x80)
		v >>= 7
	}
	out = append(out, byte(v))
	return out
}

func DecodeVarint(buf []byte, off int) (uint64, int, error) {
	var val uint64
	var shift uint
	for off < len(buf) {
		b := buf[off]
		off++
		val |= uint64(b&0x7f) << shift
		if (b & 0x80) == 0 {
			return val, off, nil
		}
		shift += 7
		if shift >= 64 {
			return 0, off, errors.New("varint overflow")
		}
	}
	return 0, off, errors.New("truncated varint")
}

func ZigZagEncode(n int64) uint64 {
	return uint64((n << 1) ^ (n >> 63))
}

func ZigZagDecode(u uint64) int64 {
	return int64((u >> 1) ^ -(u & 1))
}
"""
    g_wire = r"""package main

import "errors"

type FieldVal struct {
	FieldNum uint64 `json:"field"`
	Kind     string `json:"kind"`
	UVal     uint64 `json:"uval,omitempty"`
	SVal     int64  `json:"sval,omitempty"`
	StrVal   string `json:"strval,omitempty"`
}

func EncodeMessage(fields []FieldVal) []byte {
	var out []byte
	for _, f := range fields {
		switch f.Kind {
		case "uint64":
			tag := (f.FieldNum << 3) | 0
			out = append(out, EncodeVarint(tag)...)
			out = append(out, EncodeVarint(f.UVal)...)
		case "sint64":
			tag := (f.FieldNum << 3) | 0
			out = append(out, EncodeVarint(tag)...)
			out = append(out, EncodeVarint(ZigZagEncode(f.SVal))...)
		case "string":
			tag := (f.FieldNum << 3) | 2
			out = append(out, EncodeVarint(tag)...)
			sb := []byte(f.StrVal)
			out = append(out, EncodeVarint(uint64(len(sb)))...)
			out = append(out, sb...)
		}
	}
	return out
}

func DecodeMessage(buf []byte, schema map[uint64]string) ([]FieldVal, error) {
	var out []FieldVal
	off := 0
	for off < len(buf) {
		tag, next, err := DecodeVarint(buf, off)
		if err != nil {
			return nil, err
		}
		off = next
		fnum := tag >> 3
		wtype := tag & 7
		kind, known := schema[fnum]
		switch wtype {
		case 0:
			v, n2, err := DecodeVarint(buf, off)
			if err != nil {
				return nil, err
			}
			off = n2
			if known {
				if kind == "sint64" {
					out = append(out, FieldVal{FieldNum: fnum, Kind: "sint64", SVal: ZigZagDecode(v)})
				} else {
					out = append(out, FieldVal{FieldNum: fnum, Kind: "uint64", UVal: v})
				}
			}
		case 2:
			ln, n2, err := DecodeVarint(buf, off)
			if err != nil {
				return nil, err
			}
			off = n2
			if off+int(ln) > len(buf) {
				return nil, errors.New("truncated length-delimited field")
			}
			s := string(buf[off : off+int(ln)])
			off += int(ln)
			if known {
				out = append(out, FieldVal{FieldNum: fnum, Kind: "string", StrVal: s})
			}
		default:
			return nil, errors.New("unsupported wire type")
		}
	}
	return out, nil
}
"""
    pub = [
        {
            "fields": [
                {"field": 1, "kind": "uint64", "uval": 150},
                {"field": 2, "kind": "string", "strval": "testing"},
                {"field": 3, "kind": "sint64", "sval": -2},
            ],
            "schema": {"1": "uint64", "2": "string", "3": "sint64"},
        }
    ]
    priv = [
        {
            "fields": [
                {"field": 1, "kind": "uint64", "uval": 300000},
                {"field": 4, "kind": "sint64", "sval": -123456},
                {"field": 7, "kind": "string", "strval": "proto3-wire"},
                {"field": 9, "kind": "uint64", "uval": 42},
            ],
            "schema": {"1": "uint64", "4": "sint64", "7": "string"},
        }
    ]
    return {
        "idx": 7, "split": "train", "slug": "dcodeIO/protobuf.js", "lic": "BSD-3-Clause",
        "lang": "go", "subtrack": "transpile_js_to_go_protobuf", "exts": (".js",),
        "contract": contract_go("main.go"),
        "starter": {"go.mod": go_mod, "varint.go": s_varint, "wire.go": s_wire, "main.go": s_main},
        "gold": {"go.mod": go_mod, "varint.go": g_varint, "wire.go": g_wire, "main.go": s_main},
        "edit_files": ["varint.go", "wire.go"],
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": (
            "Transpile the Protobuf binary wire codec from real-OSS JS `dcodeIO/protobuf.js` (`src://upstream/`) "
            "into Go across `dst://varint.go` and `dst://wire.go`.\n"
            "Requirements:\n"
            "- Implement unsigned LEB128 varint encoding/decoding and 64-bit ZigZag encoding/decoding in `dst://varint.go`.\n"
            "- Implement `EncodeMessage` and `DecodeMessage` in `dst://wire.go` for wire types 0 (`uint64`, `sint64`) and 2 (`string`), "
            "cleanly skipping fields whose field number is absent from `schema`."
        ),
    }


# =============================================================================
# 8C-08 (dev, TS -> Rust): meriyah/meriyah — JS Expression Lexer, Pratt Parser & Folder
# =============================================================================

def _spec_8c_08_transpile_meriyah_rust() -> dict[str, Any]:
    s_lex = r"""#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Num(i64),
    Ident(String),
    Plus, Minus, Star, Slash,
    EqEq, BangEq, Lt, Gt,
    AndAnd, OrOr, Bang,
    Quest, Colon, LParen, RParen,
    Eof,
}

pub fn tokenize(src: &str) -> Vec<Tok> {
    let _ = src;
    vec![Tok::Eof]
}
"""
    s_par = r"""use crate::lexer::Tok;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum Ast {
    Num(i64),
    Var(String),
    Unary(String, Box<Ast>),
    Bin(String, Box<Ast>, Box<Ast>),
    Ternary(Box<Ast>, Box<Ast>, Box<Ast>),
}

pub fn parse_and_fold(toks: &[Tok]) -> Ast {
    let _ = toks;
    Ast::Num(0)
}

pub fn eval_ast(a: &Ast, env: &HashMap<String, i64>) -> i64 {
    let _ = (a, env);
    0
}

pub fn ast_to_sexpr(a: &Ast) -> String {
    let _ = a;
    "0".into()
}
"""
    s_main = r"""mod lexer;
mod parser;

use std::collections::HashMap;
use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    let _ = io::stdin().read_to_string(&mut s);
    let mut lines = s.lines();
    let expr_src = lines.next().unwrap_or("0");
    let mut env = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once('=') {
            if let Ok(n) = v.trim().parse::<i64>() {
                env.insert(k.trim().to_string(), n);
            }
        }
    }
    let toks = lexer::tokenize(expr_src);
    let ast = parser::parse_and_fold(&toks);
    let val = parser::eval_ast(&ast, &env);
    let sexpr = parser::ast_to_sexpr(&ast);
    println!("{{\"folded\":\"{}\",\"val\":{}}}", sexpr, val);
}
"""
    g_lex = r"""#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Num(i64),
    Ident(String),
    Plus, Minus, Star, Slash,
    EqEq, BangEq, Lt, Gt,
    AndAnd, OrOr, Bang,
    Quest, Colon, LParen, RParen,
    Eof,
}

pub fn tokenize(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() {
            let start = i;
            while i < b.len() && (b[i] as char).is_ascii_digit() {
                i += 1;
            }
            let n = src[start..i].parse::<i64>().unwrap();
            out.push(Tok::Num(n));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
        } else if i + 1 < b.len() && &src[i..i + 2] == "==" {
            out.push(Tok::EqEq); i += 2;
        } else if i + 1 < b.len() && &src[i..i + 2] == "!=" {
            out.push(Tok::BangEq); i += 2;
        } else if i + 1 < b.len() && &src[i..i + 2] == "&&" {
            out.push(Tok::AndAnd); i += 2;
        } else if i + 1 < b.len() && &src[i..i + 2] == "||" {
            out.push(Tok::OrOr); i += 2;
        } else {
            match c {
                '+' => out.push(Tok::Plus),
                '-' => out.push(Tok::Minus),
                '*' => out.push(Tok::Star),
                '/' => out.push(Tok::Slash),
                '<' => out.push(Tok::Lt),
                '>' => out.push(Tok::Gt),
                '!' => out.push(Tok::Bang),
                '?' => out.push(Tok::Quest),
                ':' => out.push(Tok::Colon),
                '(' => out.push(Tok::LParen),
                ')' => out.push(Tok::RParen),
                _ => {}
            }
            i += 1;
        }
    }
    out.push(Tok::Eof);
    out
}
"""
    g_par = r"""use crate::lexer::Tok;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub enum Ast {
    Num(i64),
    Var(String),
    Unary(String, Box<Ast>),
    Bin(String, Box<Ast>, Box<Ast>),
    Ternary(Box<Ast>, Box<Ast>, Box<Ast>),
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }
    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() { self.pos += 1; }
        t
    }
    fn parse_ternary(&mut self) -> Ast {
        let c = self.parse_or();
        if *self.peek() == Tok::Quest {
            self.bump();
            let t = self.parse_ternary();
            assert_eq!(self.bump(), Tok::Colon);
            let e = self.parse_ternary();
            Ast::Ternary(Box::new(c), Box::new(t), Box::new(e))
        } else {
            c
        }
    }
    fn parse_or(&mut self) -> Ast {
        let mut lhs = self.parse_and();
        while *self.peek() == Tok::OrOr {
            self.bump();
            let rhs = self.parse_and();
            lhs = Ast::Bin("||".into(), Box::new(lhs), Box::new(rhs));
        }
        lhs
    }
    fn parse_and(&mut self) -> Ast {
        let mut lhs = self.parse_eq();
        while *self.peek() == Tok::AndAnd {
            self.bump();
            let rhs = self.parse_eq();
            lhs = Ast::Bin("&&".into(), Box::new(lhs), Box::new(rhs));
        }
        lhs
    }
    fn parse_eq(&mut self) -> Ast {
        let mut lhs = self.parse_rel();
        while matches!(self.peek(), Tok::EqEq | Tok::BangEq) {
            let op = if self.bump() == Tok::EqEq { "==" } else { "!=" };
            let rhs = self.parse_rel();
            lhs = Ast::Bin(op.into(), Box::new(lhs), Box::new(rhs));
        }
        lhs
    }
    fn parse_rel(&mut self) -> Ast {
        let mut lhs = self.parse_add();
        while matches!(self.peek(), Tok::Lt | Tok::Gt) {
            let op = if self.bump() == Tok::Lt { "<" } else { ">" };
            let rhs = self.parse_add();
            lhs = Ast::Bin(op.into(), Box::new(lhs), Box::new(rhs));
        }
        lhs
    }
    fn parse_add(&mut self) -> Ast {
        let mut lhs = self.parse_mul();
        while matches!(self.peek(), Tok::Plus | Tok::Minus) {
            let op = if self.bump() == Tok::Plus { "+" } else { "-" };
            let rhs = self.parse_mul();
            lhs = Ast::Bin(op.into(), Box::new(lhs), Box::new(rhs));
        }
        lhs
    }
    fn parse_mul(&mut self) -> Ast {
        let mut lhs = self.parse_unary();
        while matches!(self.peek(), Tok::Star | Tok::Slash) {
            let op = if self.bump() == Tok::Star { "*" } else { "/" };
            let rhs = self.parse_unary();
            lhs = Ast::Bin(op.into(), Box::new(lhs), Box::new(rhs));
        }
        lhs
    }
    fn parse_unary(&mut self) -> Ast {
        if *self.peek() == Tok::Minus {
            self.bump();
            Ast::Unary("-".into(), Box::new(self.parse_unary()))
        } else if *self.peek() == Tok::Bang {
            self.bump();
            Ast::Unary("!".into(), Box::new(self.parse_unary()))
        } else {
            self.parse_primary()
        }
    }
    fn parse_primary(&mut self) -> Ast {
        match self.bump() {
            Tok::Num(n) => Ast::Num(n),
            Tok::Ident(s) => Ast::Var(s),
            Tok::LParen => {
                let inner = self.parse_ternary();
                assert_eq!(self.bump(), Tok::RParen);
                inner
            }
            _ => Ast::Num(0),
        }
    }
}

fn eval_bin_const(op: &str, a: i64, b: i64) -> i64 {
    match op {
        "+" => a + b,
        "-" => a - b,
        "*" => a * b,
        "/" => if b != 0 { a / b } else { 0 },
        "==" => if a == b { 1 } else { 0 },
        "!=" => if a != b { 1 } else { 0 },
        "<" => if a < b { 1 } else { 0 },
        ">" => if a > b { 1 } else { 0 },
        "&&" => if a != 0 && b != 0 { 1 } else { 0 },
        "||" => if a != 0 || b != 0 { 1 } else { 0 },
        _ => 0,
    }
}

fn fold(a: Ast) -> Ast {
    match a {
        Ast::Num(n) => Ast::Num(n),
        Ast::Var(v) => Ast::Var(v),
        Ast::Unary(op, inner) => {
            let f = fold(*inner);
            if let Ast::Num(n) = f {
                Ast::Num(if op == "-" { -n } else if n == 0 { 1 } else { 0 })
            } else {
                Ast::Unary(op, Box::new(f))
            }
        }
        Ast::Bin(op, l, r) => {
            let fl = fold(*l);
            let fr = fold(*r);
            if let (Ast::Num(a), Ast::Num(b)) = (&fl, &fr) {
                Ast::Num(eval_bin_const(&op, *a, *b))
            } else {
                Ast::Bin(op, Box::new(fl), Box::new(fr))
            }
        }
        Ast::Ternary(c, t, e) => {
            let fc = fold(*c);
            let ft = fold(*t);
            let fe = fold(*e);
            if let Ast::Num(n) = fc {
                if n != 0 { ft } else { fe }
            } else {
                Ast::Ternary(Box::new(fc), Box::new(ft), Box::new(fe))
            }
        }
    }
}

pub fn parse_and_fold(toks: &[Tok]) -> Ast {
    let mut p = Parser { toks, pos: 0 };
    fold(p.parse_ternary())
}

pub fn eval_ast(a: &Ast, env: &HashMap<String, i64>) -> i64 {
    match a {
        Ast::Num(n) => *n,
        Ast::Var(v) => *env.get(v).unwrap_or(&0),
        Ast::Unary(op, inner) => {
            let v = eval_ast(inner, env);
            if op == "-" { -v } else if v == 0 { 1 } else { 0 }
        }
        Ast::Bin(op, l, r) => eval_bin_const(op, eval_ast(l, env), eval_ast(r, env)),
        Ast::Ternary(c, t, e) => if eval_ast(c, env) != 0 { eval_ast(t, env) } else { eval_ast(e, env) },
    }
}

pub fn ast_to_sexpr(a: &Ast) -> String {
    match a {
        Ast::Num(n) => n.to_string(),
        Ast::Var(v) => v.clone(),
        Ast::Unary(op, inner) => format!("({} {})", op, ast_to_sexpr(inner)),
        Ast::Bin(op, l, r) => format!("({} {} {})", op, ast_to_sexpr(l), ast_to_sexpr(r)),
        Ast::Ternary(c, t, e) => format!("(?: {} {} {})", ast_to_sexpr(c), ast_to_sexpr(t), ast_to_sexpr(e)),
    }
}
"""
    return {
        "idx": 8, "split": "dev", "slug": "meriyah/meriyah", "lic": "ISC",
        "lang": "rust", "subtrack": "transpile_ts_to_rust_meriyah", "exts": (".ts",),
        "contract": contract_rust("main.rs"),
        "starter": {"lexer.rs": s_lex, "parser.rs": s_par, "main.rs": s_main},
        "gold": {"lexer.rs": g_lex, "parser.rs": g_par, "main.rs": s_main},
        "edit_files": ["lexer.rs", "parser.rs"],
        "pub_inputs": [
            "2 + 3 * 4 + x\nx=5\n",
            "(1 < 2) ? (x * (3 + 1)) : 99\nx=7\n",
        ],
        "priv_inputs": [
            "!(0 == 1) && (x > 3) ? -x + 10 : 2 * 5\nx=4\n",
            "x + (10 / 2 - 5) == 0 ? 1 : (y * (2 + 3))\nx=1\ny=6\n",
        ],
        "raw_stdin": True,
        "prompt": (
            "Transpile a JS expression tokenizer, precedence parser, and constant-folding AST evaluator from real-OSS TypeScript `meriyah/meriyah` (`src://upstream/`) "
            "into Rust across `dst://lexer.rs` and `dst://parser.rs`.\n"
            "Requirements:\n"
            "- Support integer literals, identifiers, parentheses, unary `-`/`!`, binary `*`/`/` > `+`/`-` > `<`/`>` > `==`/`!=` > `&&` > `||`, and right-associative ternary `?:`.\n"
            "- `parse_and_fold` constant-folds purely constant subtrees and prunes constant ternary conditions.\n"
            "- `eval_ast` evaluates the folded AST against `env`, and `ast_to_sexpr` formats canonical S-expressions."
        ),
    }


ALL_8C_SPEC_FNS = [
    _spec_8c_01_f2_expr_py,
    _spec_8c_02_f2_pug_js,
    _spec_8c_03_f2_wren_go,
    _spec_8c_04_f2_peg_rust,
    _spec_8c_05_transpile_semver_py,
    _spec_8c_06_transpile_jsonschema_js,
    _spec_8c_07_transpile_protobuf_go,
    _spec_8c_08_transpile_meriyah_rust,
]


def mine_track_8c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 8 Track 8C TransformRepoEnv tasks (6 train / 2 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 8C] Mining 8 Futamura F2/F3 Specialization & Disjoint Polyglot Transpilation Tasks (6 train / 2 dev) ===", flush=True)
    for fn in ALL_8C_SPEC_FNS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            up_files = collect_upstream_repo_files(
                rdir, exts=sp["exts"], min_files=2, max_files=6, max_total_bytes=80_000, prefix="upstream/"
            )
            tid = f"s8b-w8-t8c-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

            def _to_bytes(inp: Any) -> bytes:
                if sp.get("raw_stdin"):
                    return str(inp).encode("utf-8")
                return json.dumps(inp, separators=(",", ":")).encode("utf-8")

            pub_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["pub_inputs"]
            ]
            priv_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(inp), stdout_codec="json", out_dir=out_dir)
                for inp in sp["priv_inputs"]
            ]

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            is_spec = idx <= 4
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK8C_NAME,
                "subtrack": sp["subtrack"],
                "operator": "futamura_f23_specialize" if is_spec else "transpile_disjoint",
                "engine_family": f"transform_{'spec' if is_spec else 'transpile'}_{lang}",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(up_files),
                "dst_file_count": len(sp["starter"]),
                "workspace_bytes": ws_bytes,
                "workspace_tar_sha256": ws_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": ws_rel,
                    "target_starter_tar_gz": st_rel,
                    "target_contract": sp["contract"],
                    "target_edit_files": sp["edit_files"],
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"

            read_files = [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            gold_plan = [
                {"thinking": "Inspect `dst://` module layout.", "tool": "repo.atlas", "args": {"root": "dst://"}},
                {"thinking": "Read starter files in parallel.", "parallel_reads": read_files},
                {"thinking": "Run baseline public test cases.", "tool": "repo.run_test", "args": {}},
                {"thinking": f"Implement complete {sp['subtrack']} solution across target modules.", "write_files": write_files},
                {"thinking": "Re-run public test cases to verify exact JSON outputs.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All public tests passed cleanly. Submitting finalized implementation.", "submit": f"Completed {sp['subtrack']}."},
            ]
            neg_plan = [{"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Unmodified starter."}]

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)

            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)

            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid,
                "track": "8C",
                "subtrack": sp["subtrack"],
                "split": split,
                "env_type": "TransformRepoEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
                "neg_score": round(nr["score"], 4),
            })
            print(
                f"  [8C {idx:02d}/08] {split:5s} {lang:10s} {tid:44s} "
                f"GOLD=PASS({gr['score']:.2f}) NEG=REJECT({nr['score']:.2f}) RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
