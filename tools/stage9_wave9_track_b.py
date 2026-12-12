"""Track 9B — 10 Futamura F2/F3 Specialization & Disjoint Cross-Language Transpilation Tasks (7 train / 3 dev).

Runtime: `TransformRepoEnv` (`vloop_train.jsonl`: +7 -> 14, `vloop_dev.jsonl`: +3 -> 6).
Composition:
  - 5 Multi-File Futamura F2/F3 Partial Evaluation & Binding-Time Specialization tasks (3 train / 2 dev):
      9B-01 (train, Python): `djc/askama`         — F2 Template BTA & Residual Bytecode Specializer
      9B-02 (train, JS):     `harttle/liquidjs`   — F2/F3 Liquid Filter-Pipeline Compiler Generator
      9B-03 (train, Rust):   `pest-parser/pest`   — F2 PEG Grammar-to-Bytecode Specializer
      9B-04 (dev,   Go):     `zesterer/chumsky`   — F2/F3 Two-Level BTA & Let/Branch Specializer
      9B-05 (dev,   Python): `jsonata-js/jsonata` — F2/F3 JSON Query Path & Predicate Compiler Generator
  - 5 Disjoint Cross-Language Transpilation tasks (4 train / 1 dev):
      9B-06 (train, JS -> Python): `hjson/hjson-js`      — Hjson Relaxed-JSON Parser & Canonical Emitter
      9B-07 (train, Python -> JS): `hjson/hjson-py`      — Glob-Path Projection & Filter Rule Engine
      9B-08 (train, Rust -> C):    `rust-bakery/nom`     — Binary/Text Frame & Header Combinator Parser
      9B-09 (train, JS -> Go):     `estools/escodegen`   — ESTree AST Constant-Folding Code Generator
      9B-10 (dev,   JS -> Rust):   `jquery/esprima`      — JS-Subset Lexer, Pratt Parser & Scope Analyzer

Every task is 100% live-verified via Bubblewrap `observe_cli_case_live` + `TransformRepoEnv`:
  - 10/10 GOLD PASS + 10/10 unmodified starter NEG REJECT!
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage9_wave9_common import (
    LINEAGE,
    TRACK9B_NAME,
    clone_strict_oss_repo,
    collect_upstream_repo_files,
    contract_c,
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
# 9B-01 (train, Python): djc/askama — F2 Template BTA & Residual Specializer
# =============================================================================

def _spec_9b_01_f2_askama_py() -> dict[str, Any]:
    s_bta = '''"""Binding-time analysis and residual template compiler."""

def specialize_template(nodes: list[dict], static_ctx: dict) -> list[dict]:
    return [{"op": "LIT", "text": ""}]
'''
    s_vm = '''"""Execute residual template ops against dynamic context."""

def render_ops(ops: list[dict], dyn_ctx: dict) -> str:
    return ""
'''
    s_main = '''import json, sys
from bta import specialize_template
from vm import render_ops

def main() -> None:
    req = json.loads(sys.stdin.read())
    ops = specialize_template(req["nodes"], req.get("static_ctx", {}))
    renders = [render_ops(ops, ctx) for ctx in req.get("dyn_ctxs", [])]
    print(json.dumps({"ops": ops, "renders": renders}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_bta = '''"""Binding-time analysis and residual template compiler."""

def _apply_filter(val: str, flt: str) -> str:
    if flt == "upper":
        return val.upper()
    if flt == "lower":
        return val.lower()
    if flt == "trim":
        return val.strip()
    if flt == "escape":
        return val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return val

def _emit_lit(out: list[dict], text: str) -> None:
    if not text:
        return
    if out and out[-1]["op"] == "LIT":
        out[-1]["text"] += text
    else:
        out.append({"op": "LIT", "text": text})

def _spec_nodes(nodes: list[dict], sctx: dict, out: list[dict]) -> None:
    for nd in nodes:
        k = nd["kind"]
        if k == "TEXT":
            _emit_lit(out, str(nd["text"]))
        elif k == "VAR":
            name = nd["name"]
            flts = list(nd.get("filters", []))
            if name in sctx:
                val = str(sctx[name])
                for flt in flts:
                    val = _apply_filter(val, flt)
                _emit_lit(out, val)
            else:
                out.append({"op": "VAR", "name": name, "filters": flts})
        elif k == "IF":
            cond = nd["cond"]
            if cond in sctx:
                branch = nd["then"] if bool(sctx[cond]) else nd.get("else", [])
                _spec_nodes(branch, sctx, out)
            else:
                th: list[dict] = []
                el: list[dict] = []
                _spec_nodes(nd["then"], sctx, th)
                _spec_nodes(nd.get("else", []), sctx, el)
                out.append({"op": "IF", "cond": cond, "then": th, "else": el})
        elif k == "FOR":
            seq = nd["seq"]
            var = nd["var"]
            if seq in sctx and isinstance(sctx[seq], list):
                for item in sctx[seq]:
                    child_ctx = dict(sctx)
                    child_ctx[var] = item
                    _spec_nodes(nd["body"], child_ctx, out)
            else:
                body: list[dict] = []
                child_ctx = {kk: vv for kk, vv in sctx.items() if kk != var}
                _spec_nodes(nd["body"], child_ctx, body)
                out.append({"op": "FOR", "var": var, "seq": seq, "body": body})

def specialize_template(nodes: list[dict], static_ctx: dict) -> list[dict]:
    out: list[dict] = []
    _spec_nodes(nodes, dict(static_ctx), out)
    return out
'''
    g_vm = '''"""Execute residual template ops against dynamic context."""

def _apply_filter(val: str, flt: str) -> str:
    if flt == "upper":
        return val.upper()
    if flt == "lower":
        return val.lower()
    if flt == "trim":
        return val.strip()
    if flt == "escape":
        return val.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return val

def _run(ops: list[dict], dctx: dict, parts: list[str]) -> None:
    for op in ops:
        k = op["op"]
        if k == "LIT":
            parts.append(op["text"])
        elif k == "VAR":
            val = str(dctx.get(op["name"], ""))
            for flt in op.get("filters", []):
                val = _apply_filter(val, flt)
            parts.append(val)
        elif k == "IF":
            branch = op["then"] if bool(dctx.get(op["cond"])) else op.get("else", [])
            _run(branch, dctx, parts)
        elif k == "FOR":
            var = op["var"]
            for item in dctx.get(op["seq"], []):
                child = dict(dctx)
                child[var] = item
                _run(op["body"], child, parts)

def render_ops(ops: list[dict], dyn_ctx: dict) -> str:
    parts: list[str] = []
    _run(ops, dict(dyn_ctx), parts)
    return "".join(parts)
'''
    pub = [
        {
            "nodes": [
                {"kind": "TEXT", "text": "["},
                {"kind": "VAR", "name": "env", "filters": ["upper"]},
                {"kind": "TEXT", "text": "] "},
                {"kind": "IF", "cond": "debug", "then": [{"kind": "TEXT", "text": "DBG:"}], "else": [{"kind": "TEXT", "text": "PRD:"}]},
                {"kind": "FOR", "var": "t", "seq": "tags", "body": [{"kind": "VAR", "name": "t", "filters": ["lower"]}, {"kind": "TEXT", "text": ","}]},
                {"kind": "VAR", "name": "user", "filters": ["trim", "escape"]},
            ],
            "static_ctx": {"env": "prod", "debug": False, "tags": ["Core", "Edge"]},
            "dyn_ctxs": [{"user": " <Ada> "}, {"user": "Bob&Co"}],
        }
    ]
    priv = [
        {
            "nodes": [
                {"kind": "FOR", "var": "k", "seq": "cols", "body": [{"kind": "VAR", "name": "k", "filters": ["upper"]}, {"kind": "TEXT", "text": "|"}]},
                {"kind": "IF", "cond": "is_admin", "then": [{"kind": "VAR", "name": "role", "filters": ["upper"]}], "else": [{"kind": "TEXT", "text": "guest"}]},
                {"kind": "TEXT", "text": "::"},
                {"kind": "FOR", "var": "x", "seq": "items", "body": [{"kind": "VAR", "name": "x", "filters": ["escape"]}, {"kind": "TEXT", "text": ";"}]},
            ],
            "static_ctx": {"cols": ["id", "val"], "role": "root"},
            "dyn_ctxs": [
                {"is_admin": True, "items": ["a<1>", "b&2"]},
                {"is_admin": False, "items": ["z"]},
            ],
        }
    ]
    prompt = (
        "Implement a multi-file Python Futamura F2 template specializer in `dst://` grounded in `djc/askama`.\n\n"
        "### Specification\n"
        "1. `dst://bta.py`: `specialize_template(nodes, static_ctx) -> list[dict]` performs binding-time specialization:\n"
        "   - Node kinds: `TEXT` (`text`), `VAR` (`name`, optional `filters` in `{upper, lower, trim, escape}`), `IF` (`cond`, `then`, optional `else`), `FOR` (`var`, `seq`, `body`).\n"
        "   - Static variables, static `IF` conditions, and static `FOR` sequences present in `static_ctx` MUST be fully evaluated/unrolled at specialization time.\n"
        "   - Adjacent static text fragments MUST be coalesced into a single `{\"op\":\"LIT\",\"text\":...}` instruction (empty literals omitted).\n"
        "   - Dynamic nodes remain as residual `VAR` / `IF` / `FOR` ops (with nested bodies recursively specialized; dynamic `FOR` shadows `var` if present in `static_ctx`).\n"
        "2. `dst://vm.py`: `render_ops(ops, dyn_ctx) -> str` executes the residual ops against each unseen dynamic context.\n"
        "3. `dst://main.py` reads JSON stdin and emits `{\"ops\":...,\"renders\":...}`.\n"
    )
    return {
        "idx": 1, "split": "train", "lang": "python", "subtrack": "futamura_f2_template_bta",
        "slug": "djc/askama", "lic": "MIT", "exts": (".rs", ".md"),
        "starter": {"bta.py": s_bta, "vm.py": s_vm, "main.py": s_main},
        "gold": {"bta.py": g_bta, "vm.py": g_vm, "main.py": s_main},
        "edit_files": ["bta.py", "vm.py"],
        "contract": contract_py("main.py"),
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": prompt,
    }


# =============================================================================
# 9B-02 (train, JS): harttle/liquidjs — F2/F3 Filter-Pipeline Compiler-Generator
# =============================================================================

def _spec_9b_02_f23_liquid_js() -> dict[str, Any]:
    s_cogen = """'use strict';
function compilePipeline(ast, staticEnv) {
  return { schema: 'liquid.f2/1', stages: [] };
}
module.exports = { compilePipeline };
"""
    s_vm = """'use strict';
function execPipeline(prog, dynEnv) {
  return '';
}
module.exports = { execPipeline };
"""
    s_main = """'use strict';
const fs = require('fs');
const { compilePipeline } = require('./cogen');
const { execPipeline } = require('./vm');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const prog = compilePipeline(req.ast, req.static_env || {});
const outputs = (req.dyn_envs || []).map(env => execPipeline(prog, env));
console.log(JSON.stringify({ program: prog, outputs }));
"""
    g_cogen = """'use strict';

function applyFilter(val, flt) {
  const s = String(val);
  switch (flt.name) {
    case 'upcase': return s.toUpperCase();
    case 'downcase': return s.toLowerCase();
    case 'strip': return s.trim();
    case 'append': return s + String(flt.arg ?? '');
    case 'prepend': return String(flt.arg ?? '') + s;
    case 'replace': return s.split(String(flt.from ?? '')).join(String(flt.to ?? ''));
    case 'slice': return s.slice(Number(flt.start || 0), flt.len != null ? Number(flt.start || 0) + Number(flt.len) : undefined);
    default: throw new Error('unknown filter ' + flt.name);
  }
}

function compilePipeline(ast, staticEnv) {
  const senv = staticEnv || {};
  let isStatic = ast.source.kind === 'LIT' || (ast.source.kind === 'VAR' && Object.prototype.hasOwnProperty.call(senv, ast.source.name));
  let curVal = isStatic ? (ast.source.kind === 'LIT' ? String(ast.source.val) : String(senv[ast.source.name])) : null;
  const stages = [];

  if (!isStatic) {
    stages.push({ op: 'LOAD', name: ast.source.name });
  }

  for (const flt of (ast.filters || [])) {
    // Resolve static argument references inside filter spec
    const resolved = { name: flt.name };
    let argsStatic = true;
    for (const key of ['arg', 'from', 'to', 'start', 'len']) {
      if (flt[key] !== undefined) {
        if (flt[key] && typeof flt[key] === 'object' && flt[key].var) {
          const vn = flt[key].var;
          if (Object.prototype.hasOwnProperty.call(senv, vn)) {
            resolved[key] = senv[vn];
          } else {
            resolved[key] = { var: vn };
            argsStatic = false;
          }
        } else {
          resolved[key] = flt[key];
        }
      }
    }
    if (isStatic && argsStatic) {
      curVal = applyFilter(curVal, resolved);
    } else {
      if (isStatic) {
        stages.push({ op: 'CONST', val: curVal });
        isStatic = false;
      }
      // Fuse consecutive static append/prepend if possible? Keep clean residual FILTER op
      if (resolved.name === 'append' && typeof resolved.arg === 'string' && resolved.arg === '') continue;
      if (resolved.name === 'prepend' && typeof resolved.arg === 'string' && resolved.arg === '') continue;
      stages.push({ op: 'FILTER', ...resolved });
    }
  }
  if (isStatic) {
    stages.push({ op: 'CONST', val: curVal });
  }
  return { schema: 'liquid.f2/1', stages };
}

module.exports = { compilePipeline, applyFilter };
"""
    g_vm = """'use strict';
const { applyFilter } = require('./cogen');

function execPipeline(prog, dynEnv) {
  const env = dynEnv || {};
  let val = '';
  for (const st of prog.stages) {
    if (st.op === 'CONST') {
      val = String(st.val);
    } else if (st.op === 'LOAD') {
      val = String(env[st.name] ?? '');
    } else if (st.op === 'FILTER') {
      const flt = { name: st.name };
      for (const key of ['arg', 'from', 'to', 'start', 'len']) {
        if (st[key] !== undefined) {
          flt[key] = (st[key] && typeof st[key] === 'object' && st[key].var) ? env[st[key].var] : st[key];
        }
      }
      val = applyFilter(val, flt);
    }
  }
  return val;
}

module.exports = { execPipeline };
"""
    pub = [
        {
            "ast": {
                "source": {"kind": "VAR", "name": "prefix"},
                "filters": [
                    {"name": "strip"},
                    {"name": "upcase"},
                    {"name": "append", "arg": ":"},
                    {"name": "append", "arg": {"var": "item"}},
                    {"name": "replace", "from": " ", "to": "_"},
                ],
            },
            "static_env": {"prefix": "  svc  "},
            "dyn_envs": [{"item": "auth api"}, {"item": "edge node"}],
        }
    ]
    priv = [
        {
            "ast": {
                "source": {"kind": "VAR", "name": "raw"},
                "filters": [
                    {"name": "strip"},
                    {"name": "prepend", "arg": {"var": "ns"}},
                    {"name": "append", "arg": ""},
                    {"name": "downcase"},
                    {"name": "slice", "start": 0, "len": 12},
                ],
            },
            "static_env": {"ns": "ORG/"},
            "dyn_envs": [{"raw": "  AlphaBetaGamma "}, {"raw": "Delta"}],
        },
        {
            "ast": {
                "source": {"kind": "LIT", "val": "  hello world  "},
                "filters": [
                    {"name": "strip"},
                    {"name": "replace", "from": "world", "to": {"var": "who"}},
                    {"name": "upcase"},
                ],
            },
            "static_env": {"who": "liquid"},
            "dyn_envs": [{}, {"who": "ignored"}],
        },
    ]
    prompt = (
        "Implement a multi-file Node.js Futamura F2/F3 Liquid filter-pipeline compiler-generator in `dst://` "
        "grounded in `harttle/liquidjs`.\n\n"
        "### Specification\n"
        "1. `dst://cogen.js`: `compilePipeline(ast, staticEnv) -> { schema: 'liquid.f2/1', stages }`:\n"
        "   - `ast.source` is `{kind:'LIT', val}` or `{kind:'VAR', name}`; `ast.filters` is a sequence of filters "
        "in `{upcase, downcase, strip, append, prepend, replace, slice}` whose arguments may be constants or `{var: name}`.\n"
        "   - Resolve any `{var: name}` present in `staticEnv`. While the running value and filter arguments are static, "
        "fold the filter at compile time; emit a single `{op:'CONST', val}` once switching to dynamic stages (or at the end if completely static).\n"
        "   - Drop no-op `append`/`prepend` with empty string `\"\"`.\n"
        "2. `dst://vm.js`: `execPipeline(prog, dynEnv) -> string` evaluates residual stages on dynamic inputs.\n"
    )
    return {
        "idx": 2, "split": "train", "lang": "javascript", "subtrack": "futamura_f23_liquid_pipeline",
        "slug": "harttle/liquidjs", "lic": "MIT", "exts": (".ts", ".js", ".md"),
        "starter": {"cogen.js": s_cogen, "vm.js": s_vm, "main.js": s_main},
        "gold": {"cogen.js": g_cogen, "vm.js": g_vm, "main.js": s_main},
        "edit_files": ["cogen.js", "vm.js"],
        "contract": contract_js("main.js"),
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": prompt,
    }


# =============================================================================
# 9B-03 (train, Rust): pest-parser/pest — F2 PEG Grammar-to-Bytecode Specializer
# =============================================================================

def _spec_9b_03_f2_pest_rust() -> dict[str, Any]:
    s_cogen = r"""/// Specialize a mini-PEG grammar string into compact matcher VM instructions.
/// Supported grammar ops:
///   LIT:<str>     match exact literal
///   RANGE:<a-b>   match 1 byte in [a..=b]
///   SEQ:<e1>,<e2> sequence of 2 expressions (in JSON AST)
///   ALT:<e1>|<e2> ordered choice
///   REP:<e>       zero-or-more greedy repetition
#[derive(Clone, Debug)]
pub enum Inst {
    Lit(String),
    Range(u8, u8),
    Choice(usize),
    Commit(usize),
    Fail,
}

#[derive(Clone, Debug)]
pub enum Peg {
    Lit(String),
    Range(u8, u8),
    Seq(Vec<Peg>),
    Alt(Vec<Peg>),
    Star(Box<Peg>),
}

pub fn compile_peg(_expr: &Peg) -> Vec<Inst> {
    vec![Inst::Fail]
}
"""
    s_vm = r"""use crate::cogen::Inst;

pub fn match_vm(_code: &[Inst], _input: &[u8]) -> Option<usize> {
    None
}
"""
    s_main = r"""mod cogen;
mod vm;

use cogen::{compile_peg, Inst, Peg};
use std::io::{self, Read};

fn parse_expr(s: &str) -> Peg {
    let s = s.trim();
    if let Some(inner) = s.strip_prefix("SEQ(").and_then(|x| x.strip_suffix(')')) {
        return Peg::Seq(split_top(inner, ',').into_iter().map(|p| parse_expr(&p)).collect());
    }
    if let Some(inner) = s.strip_prefix("ALT(").and_then(|x| x.strip_suffix(')')) {
        return Peg::Alt(split_top(inner, '|').into_iter().map(|p| parse_expr(&p)).collect());
    }
    if let Some(inner) = s.strip_prefix("STAR(").and_then(|x| x.strip_suffix(')')) {
        return Peg::Star(Box::new(parse_expr(inner)));
    }
    if let Some(inner) = s.strip_prefix("RNG(").and_then(|x| x.strip_suffix(')')) {
        let b = inner.as_bytes();
        return Peg::Range(b[0], b[2]);
    }
    if let Some(inner) = s.strip_prefix("LIT(").and_then(|x| x.strip_suffix(')')) {
        return Peg::Lit(inner.to_string());
    }
    Peg::Lit(s.to_string())
}

fn split_top(s: &str, sep: char) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in s.chars() {
        if ch == '(' { depth += 1; cur.push(ch); }
        else if ch == ')' { depth -= 1; cur.push(ch); }
        else if ch == sep && depth == 0 { out.push(cur.trim().to_string()); cur.clear(); }
        else { cur.push(ch); }
    }
    if !cur.trim().is_empty() { out.push(cur.trim().to_string()); }
    out
}

fn inst_name(ins: &Inst) -> String {
    match ins {
        Inst::Lit(s) => format!("\"LIT:{}\"", s),
        Inst::Range(a, b) => format!("\"RNG:{}-{}\"", *a as char, *b as char),
        Inst::Choice(t) => format!("\"CHOICE:{}\"", t),
        Inst::Commit(t) => format!("\"COMMIT:{}\"", t),
        Inst::Fail => "\"FAIL\"".to_string(),
    }
}

fn main() {
    // Line 1: grammar expression, subsequent lines: test strings
    let mut buf = String::new();
    let _ = io::stdin().read_to_string(&mut buf);
    let mut lines = buf.lines();
    let gline = lines.next().unwrap_or("");
    let ast = parse_expr(gline);
    let code = compile_peg(&ast);
    let mut results = Vec::new();
    for line in lines {
        match vm::match_vm(&code, line.as_bytes()) {
            Some(pos) => results.push(format!("{}", pos)),
            None => results.push("null".to_string()),
        }
    }
    let ops: Vec<String> = code.iter().map(inst_name).collect();
    println!("{{\"ops\":[{}],\"matches\":[{}]}}", ops.join(","), results.join(","));
}
"""
    g_cogen = r"""#[derive(Clone, Debug)]
pub enum Inst {
    Lit(String),
    Range(u8, u8),
    Choice(usize),
    Commit(usize),
    Fail,
}

#[derive(Clone, Debug)]
pub enum Peg {
    Lit(String),
    Range(u8, u8),
    Seq(Vec<Peg>),
    Alt(Vec<Peg>),
    Star(Box<Peg>),
}

/// Static partial-evaluation simplification: flatten nested Seq and coalesce adjacent Lit nodes.
fn simplify(e: &Peg) -> Peg {
    match e {
        Peg::Lit(s) => Peg::Lit(s.clone()),
        Peg::Range(a, b) => Peg::Range(*a, *b),
        Peg::Star(inner) => Peg::Star(Box::new(simplify(inner))),
        Peg::Alt(xs) => {
            let mut flat = Vec::new();
            for x in xs {
                match simplify(x) {
                    Peg::Alt(sub) => flat.extend(sub),
                    other => flat.push(other),
                }
            }
            if flat.len() == 1 { flat.pop().unwrap() } else { Peg::Alt(flat) }
        }
        Peg::Seq(xs) => {
            let mut flat: Vec<Peg> = Vec::new();
            for x in xs {
                match simplify(x) {
                    Peg::Seq(sub) => {
                        for s in sub { push_seq(&mut flat, s); }
                    }
                    other => push_seq(&mut flat, other),
                }
            }
            if flat.is_empty() { Peg::Lit(String::new()) }
            else if flat.len() == 1 { flat.pop().unwrap() }
            else { Peg::Seq(flat) }
        }
    }
}

fn push_seq(out: &mut Vec<Peg>, item: Peg) {
    if let Peg::Lit(s) = &item {
        if s.is_empty() { return; }
        if let Some(Peg::Lit(prev)) = out.last_mut() {
            prev.push_str(s);
            return;
        }
    }
    out.push(item);
}

fn emit(e: &Peg, code: &mut Vec<Inst>) {
    match e {
        Peg::Lit(s) => {
            if !s.is_empty() { code.push(Inst::Lit(s.clone())); }
        }
        Peg::Range(a, b) => code.push(Inst::Range(*a, *b)),
        Peg::Seq(xs) => {
            for x in xs { emit(x, code); }
        }
        Peg::Alt(xs) => {
            if xs.is_empty() {
                code.push(Inst::Fail);
                return;
            }
            let mut commit_patches = Vec::new();
            for (i, alt) in xs.iter().enumerate() {
                let is_last = i + 1 == xs.len();
                let ch_idx = if !is_last {
                    let idx = code.len();
                    code.push(Inst::Choice(0));
                    Some(idx)
                } else {
                    None
                };
                emit(alt, code);
                if !is_last {
                    let cm_idx = code.len();
                    code.push(Inst::Commit(0));
                    commit_patches.push(cm_idx);
                    let next_alt = code.len();
                    if let Some(ci) = ch_idx {
                        code[ci] = Inst::Choice(next_alt);
                    }
                }
            }
            let end = code.len();
            for cm in commit_patches {
                code[cm] = Inst::Commit(end);
            }
        }
        Peg::Star(inner) => {
            let loop_start = code.len();
            let ch_idx = code.len();
            code.push(Inst::Choice(0));
            emit(inner, code);
            code.push(Inst::Commit(loop_start));
            let after = code.len();
            code[ch_idx] = Inst::Choice(after);
        }
    }
}

pub fn compile_peg(expr: &Peg) -> Vec<Inst> {
    let simp = simplify(expr);
    let mut code = Vec::new();
    emit(&simp, &mut code);
    code
}
"""
    g_vm = r"""use crate::cogen::Inst;

pub fn match_vm(code: &[Inst], input: &[u8]) -> Option<usize> {
    let mut pc = 0usize;
    let mut pos = 0usize;
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut steps = 0usize;

    while pc < code.len() {
        steps += 1;
        if steps > 100_000 { return None; }
        match &code[pc] {
            Inst::Lit(s) => {
                let b = s.as_bytes();
                if pos + b.len() <= input.len() && &input[pos..pos + b.len()] == b {
                    pos += b.len();
                    pc += 1;
                } else if let Some((bpc, bpos)) = stack.pop() {
                    pc = bpc;
                    pos = bpos;
                } else {
                    return None;
                }
            }
            Inst::Range(lo, hi) => {
                if pos < input.len() && input[pos] >= *lo && input[pos] <= *hi {
                    pos += 1;
                    pc += 1;
                } else if let Some((bpc, bpos)) = stack.pop() {
                    pc = bpc;
                    pos = bpos;
                } else {
                    return None;
                }
            }
            Inst::Choice(target) => {
                stack.push((*target, pos));
                pc += 1;
            }
            Inst::Commit(target) => {
                let _ = stack.pop();
                pc = *target;
            }
            Inst::Fail => {
                if let Some((bpc, bpos)) = stack.pop() {
                    pc = bpc;
                    pos = bpos;
                } else {
                    return None;
                }
            }
        }
    }
    Some(pos)
}
"""
    pub = [
        "SEQ(LIT(he),LIT(llo),LIT(_),STAR(RNG(0-9)))\nhello_429\nhello_\nworld_1\n",
    ]
    priv = [
        "SEQ(ALT(SEQ(LIT(v),LIT(1))|SEQ(LIT(v),LIT(2))),LIT(:),STAR(ALT(RNG(a-z)|RNG(0-9))))\nv2:abc99!\nv1:z\nv3:abc\n",
        "SEQ(LIT(0x),RNG(0-9),STAR(ALT(RNG(0-9)|RNG(a-f))))\n0x9f0a\n0x\n0x3z\n",
    ]
    prompt = (
        "Implement a multi-file Rust Futamura F2 PEG grammar-to-bytecode specializer & backtracking VM in `dst://` "
        "grounded in `pest-parser/pest`.\n\n"
        "### Specification\n"
        "1. `dst://cogen.rs`: `compile_peg(expr: &Peg) -> Vec<Inst>` MUST statically simplify the PEG AST "
        "(flatten nested `Seq`/`Alt`, drop empty `Lit`, and coalesce adjacent `Lit` nodes in `Seq` into one `Lit`) "
        "and compile it into `Inst::{Lit, Range, Choice, Commit, Fail}` bytecode.\n"
        "   - For `Alt([e1, e2, ...])`, emit `Choice(next_alt)`, `e_i`, `Commit(end)` for all non-final alternatives.\n"
        "   - For `Star(e)`, emit `Choice(after)`, `e`, `Commit(loop_start)`.\n"
        "2. `dst://vm.rs`: `match_vm(code: &[Inst], input: &[u8]) -> Option<usize>` executes the bytecode with "
        "backtracking stack `(alt_pc, saved_pos)` and returns the matched prefix byte length `Some(pos)` or `None`.\n"
    )
    return {
        "idx": 3, "split": "train", "lang": "rust", "subtrack": "futamura_f2_peg_bytecode",
        "slug": "pest-parser/pest", "lic": "MIT", "exts": (".rs", ".md"),
        "starter": {"cogen.rs": s_cogen, "vm.rs": s_vm, "main.rs": s_main},
        "gold": {"cogen.rs": g_cogen, "vm.rs": g_vm, "main.rs": s_main},
        "edit_files": ["cogen.rs", "vm.rs"],
        "contract": contract_rust("main.rs"),
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True,
        "prompt": prompt,
    }


# =============================================================================
# 9B-04 (dev, Go): zesterer/chumsky — F2/F3 Two-Level BTA & Let/Branch Specializer
# =============================================================================

def _spec_9b_04_f23_bta_go() -> dict[str, Any]:
    go_mod = "module btaspec\n\ngo 1.21\n"
    s_bta = r"""package main

type Expr struct {
	Kind string `json:"kind"` // CONST, VAR, BIN, LET, IF
	Val  int    `json:"val,omitempty"`
	Name string `json:"name,omitempty"`
	Op   string `json:"op,omitempty"`
	A    *Expr  `json:"a,omitempty"`
	B    *Expr  `json:"b,omitempty"`
	Bind *Expr  `json:"bind,omitempty"`
	Body *Expr  `json:"body,omitempty"`
	Cond *Expr  `json:"cond,omitempty"`
	Then *Expr  `json:"then,omitempty"`
	Else *Expr  `json:"else,omitempty"`
}

func Specialize(e *Expr, staticEnv map[string]int) *Expr {
	return &Expr{Kind: "CONST", Val: 0}
}
"""
    s_vm = r"""package main

func EvalResidual(e *Expr, dynEnv map[string]int) int {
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

type Req struct {
	Expr      *Expr            `json:"expr"`
	StaticEnv map[string]int   `json:"static_env"`
	DynEnvs   []map[string]int `json:"dyn_envs"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req Req
	_ = json.Unmarshal(raw, &req)
	if req.StaticEnv == nil {
		req.StaticEnv = map[string]int{}
	}
	res := Specialize(req.Expr, req.StaticEnv)
	outs := make([]int, len(req.DynEnvs))
	for i, env := range req.DynEnvs {
		outs[i] = EvalResidual(res, env)
	}
	out := map[string]any{"residual": res, "outputs": outs}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    g_bta = r"""package main

type Expr struct {
	Kind string `json:"kind"`
	Val  int    `json:"val,omitempty"`
	Name string `json:"name,omitempty"`
	Op   string `json:"op,omitempty"`
	A    *Expr  `json:"a,omitempty"`
	B    *Expr  `json:"b,omitempty"`
	Bind *Expr  `json:"bind,omitempty"`
	Body *Expr  `json:"body,omitempty"`
	Cond *Expr  `json:"cond,omitempty"`
	Then *Expr  `json:"then,omitempty"`
	Else *Expr  `json:"else,omitempty"`
}

func evalBin(op string, a, b int) int {
	switch op {
	case "ADD":
		return a + b
	case "SUB":
		return a - b
	case "MUL":
		return a * b
	case "EQ":
		if a == b {
			return 1
		}
		return 0
	case "GT":
		if a > b {
			return 1
		}
		return 0
	}
	return 0
}

func copyEnv(m map[string]int) map[string]int {
	out := make(map[string]int, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}

func Specialize(e *Expr, staticEnv map[string]int) *Expr {
	if e == nil {
		return &Expr{Kind: "CONST", Val: 0}
	}
	switch e.Kind {
	case "CONST":
		return &Expr{Kind: "CONST", Val: e.Val}
	case "VAR":
		if v, ok := staticEnv[e.Name]; ok {
			return &Expr{Kind: "CONST", Val: v}
		}
		return &Expr{Kind: "VAR", Name: e.Name}
	case "BIN":
		a := Specialize(e.A, staticEnv)
		b := Specialize(e.B, staticEnv)
		if a.Kind == "CONST" && b.Kind == "CONST" {
			return &Expr{Kind: "CONST", Val: evalBin(e.Op, a.Val, b.Val)}
		}
		if e.Op == "ADD" {
			if a.Kind == "CONST" && a.Val == 0 {
				return b
			}
			if b.Kind == "CONST" && b.Val == 0 {
				return a
			}
		}
		if e.Op == "SUB" && b.Kind == "CONST" && b.Val == 0 {
			return a
		}
		if e.Op == "MUL" {
			if (a.Kind == "CONST" && a.Val == 0) || (b.Kind == "CONST" && b.Val == 0) {
				return &Expr{Kind: "CONST", Val: 0}
			}
			if a.Kind == "CONST" && a.Val == 1 {
				return b
			}
			if b.Kind == "CONST" && b.Val == 1 {
				return a
			}
		}
		return &Expr{Kind: "BIN", Op: e.Op, A: a, B: b}
	case "LET":
		bv := Specialize(e.Bind, staticEnv)
		child := copyEnv(staticEnv)
		if bv.Kind == "CONST" {
			child[e.Name] = bv.Val
			return Specialize(e.Body, child)
		}
		delete(child, e.Name)
		return &Expr{Kind: "LET", Name: e.Name, Bind: bv, Body: Specialize(e.Body, child)}
	case "IF":
		c := Specialize(e.Cond, staticEnv)
		if c.Kind == "CONST" {
			if c.Val != 0 {
				return Specialize(e.Then, staticEnv)
			}
			return Specialize(e.Else, staticEnv)
		}
		return &Expr{Kind: "IF", Cond: c, Then: Specialize(e.Then, staticEnv), Else: Specialize(e.Else, staticEnv)}
	}
	return &Expr{Kind: "CONST", Val: 0}
}
"""
    g_vm = r"""package main

func EvalResidual(e *Expr, dynEnv map[string]int) int {
	if e == nil {
		return 0
	}
	switch e.Kind {
	case "CONST":
		return e.Val
	case "VAR":
		return dynEnv[e.Name]
	case "BIN":
		return evalBin(e.Op, EvalResidual(e.A, dynEnv), EvalResidual(e.B, dynEnv))
	case "LET":
		v := EvalResidual(e.Bind, dynEnv)
		child := copyEnv(dynEnv)
		child[e.Name] = v
		return EvalResidual(e.Body, child)
	case "IF":
		if EvalResidual(e.Cond, dynEnv) != 0 {
			return EvalResidual(e.Then, dynEnv)
		}
		return EvalResidual(e.Else, dynEnv)
	}
	return 0
}
"""
    pub = [
        {
            "expr": {
                "kind": "LET", "name": "k",
                "bind": {"kind": "BIN", "op": "ADD", "a": {"kind": "VAR", "name": "base"}, "b": {"kind": "CONST", "val": 2}},
                "body": {
                    "kind": "IF",
                    "cond": {"kind": "BIN", "op": "GT", "a": {"kind": "VAR", "name": "k"}, "b": {"kind": "CONST", "val": 3}},
                    "then": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "k"}},
                    "else": {"kind": "CONST", "val": 0},
                },
            },
            "static_env": {"base": 3},
            "dyn_envs": [{"x": 4}, {"x": -2}],
        }
    ]
    priv = [
        {
            "expr": {
                "kind": "LET", "name": "t",
                "bind": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "x"}, "b": {"kind": "VAR", "name": "scale"}},
                "body": {
                    "kind": "BIN", "op": "ADD",
                    "a": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "t"}, "b": {"kind": "CONST", "val": 1}},
                    "b": {"kind": "BIN", "op": "MUL", "a": {"kind": "VAR", "name": "y"}, "b": {"kind": "VAR", "name": "zero_flag"}},
                },
            },
            "static_env": {"scale": 2, "zero_flag": 0, "t": 999},
            "dyn_envs": [{"x": 7, "y": 100}, {"x": -3, "y": 50}],
        }
    ]
    prompt = (
        "Implement a multi-file Go Futamura F2/F3 two-level binding-time specializer (`LET`/`IF`/`BIN`) in `dst://` "
        "grounded in `zesterer/chumsky`.\n\n"
        "### Specification\n"
        "1. `dst://bta.go`: `Specialize(e *Expr, staticEnv map[string]int) *Expr`:\n"
        "   - Supports `CONST`, `VAR`, `BIN` (`ADD`, `SUB`, `MUL`, `EQ`, `GT`), `LET`, `IF`.\n"
        "   - Folds static `BIN` ops, algebraic identities (`x+0`, `0+x`, `x-0`, `x*1`, `1*x`, `x*0`, `0*x`), "
        "inlines static `LET` bindings, eliminates dead `IF` branches, and properly shadows dynamic `LET` names from `staticEnv`.\n"
        "2. `dst://vm.go`: `EvalResidual(e *Expr, dynEnv map[string]int) int` evaluates the specialized residual AST on unseen dynamic inputs.\n"
    )
    return {
        "idx": 4, "split": "dev", "lang": "go", "subtrack": "futamura_f23_bta_let",
        "slug": "zesterer/chumsky", "lic": "MIT", "exts": (".rs", ".md"),
        "starter": {"go.mod": go_mod, "bta.go": s_bta, "vm.go": s_vm, "main.go": s_main},
        "gold": {"go.mod": go_mod, "bta.go": g_bta, "vm.go": g_vm, "main.go": s_main},
        "edit_files": ["bta.go", "vm.go"],
        "contract": contract_go(),
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": prompt,
    }


# =============================================================================
# 9B-05 (dev, Python): jsonata-js/jsonata — F2/F3 JSON Query Path & Predicate Compiler
# =============================================================================

def _spec_9b_05_f23_jsonata_py() -> dict[str, Any]:
    s_cogen = '''"""Compile JSON query path & predicate AST against static parameter bindings."""

def compile_query(query: dict, static_params: dict) -> dict:
    return {"schema": "jsonata.f2/1", "steps": []}
'''
    s_vm = '''"""Execute compiled JSON query bytecode against dynamic document."""

def eval_query(prog: dict, doc: dict):
    return []
'''
    s_main = '''import json, sys
from cogen import compile_query
from vm import eval_query

def main() -> None:
    req = json.loads(sys.stdin.read())
    prog = compile_query(req["query"], req.get("static_params", {}))
    results = [eval_query(prog, doc) for doc in req.get("docs", [])]
    print(json.dumps({"program": prog, "results": results}, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_cogen = '''"""Compile JSON query path & predicate AST against static parameter bindings."""

def _resolve_val(v, sparams: dict):
    if isinstance(v, dict) and "$param" in v and v["$param"] in sparams:
        return sparams[v["$param"]]
    return v

def _spec_pred(pred: dict, sparams: dict):
    k = pred["op"]
    if k in ("eq", "gt", "lt"):
        rhs = _resolve_val(pred["rhs"], sparams)
        return {"op": k, "field": pred["field"], "rhs": rhs}
    if k == "and":
        subs = [_spec_pred(c, sparams) for c in pred["args"]]
        if any(s is False for s in subs):
            return False
        subs = [s for s in subs if s is not True]
        if not subs:
            return True
        if len(subs) == 1:
            return subs[0]
        return {"op": "and", "args": subs}
    if k == "const":
        val = _resolve_val(pred["val"], sparams)
        return bool(val)
    return pred

def compile_query(query: dict, static_params: dict) -> dict:
    sparams = dict(static_params or {})
    steps = []
    for st in query.get("steps", []):
        kind = st["kind"]
        if kind == "FIELD":
            steps.append({"op": "FIELD", "name": _resolve_val(st["name"], sparams)})
        elif kind == "FILTER":
            sp = _spec_pred(st["pred"], sparams)
            if sp is True:
                continue
            if sp is False:
                return {"schema": "jsonata.f2/1", "steps": [{"op": "EMPTY"}]}
            steps.append({"op": "FILTER", "pred": sp})
        elif kind == "PROJECT":
            steps.append({"op": "PROJECT", "fields": list(st["fields"])})
        elif kind == "AGG":
            steps.append({"op": "AGG", "fn": st["fn"]})
    return {"schema": "jsonata.f2/1", "steps": steps}
'''
    g_vm = '''"""Execute compiled JSON query bytecode against dynamic document."""

def _check_pred(item, pred: dict) -> bool:
    if not isinstance(item, dict):
        return False
    op = pred["op"]
    if op == "and":
        return all(_check_pred(item, c) for c in pred["args"])
    v = item.get(pred["field"])
    rhs = pred["rhs"]
    if v is None:
        return False
    if op == "eq":
        return v == rhs
    if op == "gt":
        return v > rhs
    if op == "lt":
        return v < rhs
    return False

def eval_query(prog: dict, doc: dict):
    cur = [doc]
    for st in prog["steps"]:
        op = st["op"]
        if op == "EMPTY":
            return []
        elif op == "FIELD":
            nxt = []
            for x in cur:
                if isinstance(x, dict) and st["name"] in x:
                    v = x[st["name"]]
                    if isinstance(v, list):
                        nxt.extend(v)
                    else:
                        nxt.append(v)
            cur = nxt
        elif op == "FILTER":
            cur = [x for x in cur if _check_pred(x, st["pred"])]
        elif op == "PROJECT":
            fs = st["fields"]
            cur = [{f: x.get(f) for f in fs} for x in cur if isinstance(x, dict)]
        elif op == "AGG":
            fn = st["fn"]
            if fn == "sum":
                return sum(cur)
            if fn == "count":
                return len(cur)
    return cur
'''
    pub = [
        {
            "query": {
                "steps": [
                    {"kind": "FIELD", "name": {"$param": "root"}},
                    {"kind": "FILTER", "pred": {"op": "and", "args": [
                        {"op": "const", "val": {"$param": "enabled"}},
                        {"op": "gt", "field": "price", "rhs": {"$param": "min_price"}},
                    ]}},
                    {"kind": "FIELD", "name": "price"},
                    {"kind": "AGG", "fn": "sum"},
                ]
            },
            "static_params": {"root": "orders", "enabled": True, "min_price": 10},
            "docs": [
                {"orders": [{"price": 5}, {"price": 15}, {"price": 20}]},
                {"orders": [{"price": 11}, {"price": 2}]},
            ],
        }
    ]
    priv = [
        {
            "query": {
                "steps": [
                    {"kind": "FIELD", "name": "items"},
                    {"kind": "FILTER", "pred": {"op": "and", "args": [
                        {"op": "eq", "field": "status", "rhs": {"$param": "want"}},
                        {"op": "lt", "field": "cost", "rhs": {"$param": "cap"}},
                    ]}},
                    {"kind": "PROJECT", "fields": ["id", "cost"]},
                ]
            },
            "static_params": {"want": "ok", "cap": 50},
            "docs": [
                {"items": [{"id": 1, "status": "ok", "cost": 30}, {"id": 2, "status": "err", "cost": 10}, {"id": 3, "status": "ok", "cost": 60}]},
                {"items": [{"id": 9, "status": "ok", "cost": 49}]},
            ],
        },
        {
            "query": {
                "steps": [
                    {"kind": "FIELD", "name": "items"},
                    {"kind": "FILTER", "pred": {"op": "and", "args": [{"op": "const", "val": {"$param": "on"}}, {"op": "gt", "field": "x", "rhs": 0}]}},
                ]
            },
            "static_params": {"on": False},
            "docs": [{"items": [{"x": 5}]}],
        },
    ]
    prompt = (
        "Implement a multi-file Python Futamura F2/F3 JSON query compiler-generator in `dst://` "
        "grounded in `jsonata-js/jsonata`.\n\n"
        "### Specification\n"
        "1. `dst://cogen.py`: `compile_query(query, static_params) -> {schema: 'jsonata.f2/1', steps}`:\n"
        "   - Resolves `{\"$param\": k}` placeholders from `static_params` across `FIELD`, `FILTER`, `PROJECT`, `AGG`.\n"
        "   - Simplifies `FILTER` predicates (`const`, `and`, `eq`, `gt`, `lt`): drops trivially `True` filters; "
        "short-circuits any statically `False` filter to `steps: [{\"op\":\"EMPTY\"}]`; flattens singleton `and`.\n"
        "2. `dst://vm.py`: `eval_query(prog, doc)` executes the compiled residual steps over unseen dynamic JSON documents.\n"
    )
    return {
        "idx": 5, "split": "dev", "lang": "python", "subtrack": "futamura_f23_json_query",
        "slug": "jsonata-js/jsonata", "lic": "MIT", "exts": (".js", ".md"),
        "starter": {"cogen.py": s_cogen, "vm.py": s_vm, "main.py": s_main},
        "gold": {"cogen.py": g_cogen, "vm.py": g_vm, "main.py": s_main},
        "edit_files": ["cogen.py", "vm.py"],
        "contract": contract_py("main.py"),
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": prompt,
    }


# =============================================================================
# 9B-06 (train, JS -> Python): hjson/hjson-js — Hjson Relaxed-JSON Parser
# =============================================================================

def _spec_9b_06_transpile_hjson_py() -> dict[str, Any]:
    s_parser = '''"""Transpiled Hjson relaxed-JSON parser (comments, quoteless keys/strings, trailing commas)."""

def parse_hjson(text: str):
    return {}
'''
    s_main = '''import json, sys
from parser import parse_hjson

def main() -> None:
    obj = parse_hjson(sys.stdin.read())
    print(json.dumps(obj, sort_keys=True, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
    g_parser = '''"""Transpiled Hjson relaxed-JSON parser (comments, quoteless keys/strings, trailing commas)."""
import json

class _Reader:
    def __init__(self, text: str):
        self.s = text
        self.n = len(text)
        self.i = 0

    def skip_ws(self) -> None:
        s, n = self.s, self.n
        while self.i < n:
            c = s[self.i]
            if c in " \\t\\r\\n":
                self.i += 1
            elif c == "#":
                while self.i < n and s[self.i] != "\\n":
                    self.i += 1
            elif c == "/" and self.i + 1 < n and s[self.i + 1] == "/":
                self.i += 2
                while self.i < n and s[self.i] != "\\n":
                    self.i += 1
            elif c == "/" and self.i + 1 < n and s[self.i + 1] == "*":
                self.i += 2
                while self.i + 1 < n and not (s[self.i] == "*" and s[self.i + 1] == "/"):
                    self.i += 1
                self.i = min(n, self.i + 2)
            else:
                break

    def parse_string(self) -> str:
        q = self.s[self.i]
        self.i += 1
        out = []
        while self.i < self.n:
            c = self.s[self.i]
            self.i += 1
            if c == q:
                return "".join(out)
            if c == "\\\\":
                esc = self.s[self.i]
                self.i += 1
                mapping = {"n": "\\n", "t": "\\t", "r": "\\r", "\\\\": "\\\\", '"': '"', "'": "'", "/": "/"}
                out.append(mapping.get(esc, esc))
            else:
                out.append(c)
        raise ValueError("unterminated string")

    def parse_key(self) -> str:
        self.skip_ws()
        if self.s[self.i] in ('"', "'"):
            return self.parse_string()
        start = self.i
        while self.i < self.n and self.s[self.i] not in ":\\r\\n,{}[]":
            self.i += 1
        return self.s[start:self.i].strip()

    def parse_value(self):
        self.skip_ws()
        c = self.s[self.i]
        if c == "{":
            return self.parse_object()
        if c == "[":
            return self.parse_array()
        if c in ('"', "'"):
            return self.parse_string()
        # Quoteless primitive or string up to newline / comma / closer / comment
        start = self.i
        while self.i < self.n:
            ch = self.s[self.i]
            if ch in "\\r\\n,}]":
                break
            if ch == "#" or (ch == "/" and self.i + 1 < self.n and self.s[self.i + 1] in "/*"):
                break
            self.i += 1
        raw = self.s[start:self.i].strip()
        if raw == "true":
            return True
        if raw == "false":
            return False
        if raw == "null":
            return None
        try:
            if "." not in raw and "e" not in raw.lower():
                return int(raw)
            return float(raw)
        except ValueError:
            return raw

    def parse_object(self) -> dict:
        self.i += 1  # '{'
        out = {}
        while True:
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == "}":
                self.i += 1
                return out
            k = self.parse_key()
            self.skip_ws()
            if self.s[self.i] != ":":
                raise ValueError(f"expected ':' at {self.i}")
            self.i += 1
            out[k] = self.parse_value()
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1

    def parse_array(self) -> list:
        self.i += 1  # '['
        out = []
        while True:
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == "]":
                self.i += 1
                return out
            out.append(self.parse_value())
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == ",":
                self.i += 1

def parse_hjson(text: str):
    r = _Reader(text)
    return r.parse_value()
'''
    pub = [
        """{
  # hash comment
  host: localhost
  port: 8080, // line comment
  tls: true
  tags: [
    alpha
    "beta,2"
  ]
}
""",
    ]
    priv = [
        """{
  /* block comment */
  service: {
    name: edge-gw
    retries: 3
    ratio: 0.75
    empty: null
    flags: [false, true, "a\\nb",]
  }
}
""",
    ]
    prompt = (
        "Transpile an Hjson relaxed-JSON parser from `src://upstream` (`hjson/hjson-js`, JavaScript) into pure Python in `dst://parser.py`.\n\n"
        "### Requirements\n"
        "1. Implement `parse_hjson(text: str)` supporting `#`, `//`, and `/* ... */` comments, quoteless object keys, "
        "optional commas/newlines between members/elements, trailing commas, quoted (`\"`/`'`) and quoteless string values, "
        "booleans (`true`/`false`), `null`, integers, and floats.\n"
        "2. `dst://main.py` emits canonical sorted JSON.\n"
    )
    return {
        "idx": 6, "split": "train", "lang": "python", "subtrack": "transpile_js_to_python_hjson",
        "slug": "hjson/hjson-js", "lic": "MIT", "exts": (".js", ".md"),
        "starter": {"parser.py": s_parser, "main.py": s_main},
        "gold": {"parser.py": g_parser, "main.py": s_main},
        "edit_files": ["parser.py"],
        "contract": contract_py("main.py"),
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True,
        "prompt": prompt,
    }


# =============================================================================
# 9B-07 (train, Python -> JS): hjson/hjson-py — Structured Glob-Path Filter Engine
# =============================================================================

def _spec_9b_07_transpile_py_to_js() -> dict[str, Any]:
    s_matcher = """'use strict';
function matchPath(pattern, pathStr) {
  return false;
}
function filterRecords(records, rules) {
  return [];
}
module.exports = { matchPath, filterRecords };
"""
    s_main = """'use strict';
const fs = require('fs');
const { filterRecords } = require('./matcher');

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
console.log(JSON.stringify({ matched: filterRecords(req.records, req.rules) }));
"""
    g_matcher = """'use strict';

function matchSeg(pat, seg) {
  let pi = 0, si = 0, star = -1, match = 0;
  while (si < seg.length) {
    if (pi < pat.length && (pat[pi] === '?' || pat[pi] === seg[si])) {
      pi++; si++;
    } else if (pi < pat.length && pat[pi] === '*') {
      star = pi++; match = si;
    } else if (star !== -1) {
      pi = star + 1; si = ++match;
    } else {
      return false;
    }
  }
  while (pi < pat.length && pat[pi] === '*') pi++;
  return pi === pat.length;
}

function matchPath(pattern, pathStr) {
  const pParts = pattern.split('/').filter(Boolean);
  const sParts = pathStr.split('/').filter(Boolean);
  const memo = new Map();
  function dp(i, j) {
    const key = i * 1024 + j;
    if (memo.has(key)) return memo.get(key);
    let ok = false;
    if (i === pParts.length && j === sParts.length) {
      ok = true;
    } else if (i < pParts.length && pParts[i] === '**') {
      ok = dp(i + 1, j) || (j < sParts.length && dp(i, j + 1));
    } else if (i < pParts.length && j < sParts.length && matchSeg(pParts[i], sParts[j])) {
      ok = dp(i + 1, j + 1);
    }
    memo.set(key, ok);
    return ok;
  }
  return dp(0, 0);
}

function filterRecords(records, rules) {
  // Ordered allow/deny rules: {action: 'allow'|'deny', glob: '...'}, last match wins; default deny
  const out = [];
  for (const rec of records) {
    let allowed = false;
    for (const r of rules) {
      if (matchPath(r.glob, rec.path)) {
        allowed = (r.action === 'allow');
      }
    }
    if (allowed) out.push(rec.id);
  }
  return out;
}

module.exports = { matchPath, filterRecords };
"""
    pub = [
        {
            "records": [
                {"id": 1, "path": "src/core/app.py"},
                {"id": 2, "path": "src/core/app_test.py"},
                {"id": 3, "path": "docs/readme.md"},
                {"id": 4, "path": "src/a/b/c/util.py"},
            ],
            "rules": [
                {"action": "allow", "glob": "src/**/*.py"},
                {"action": "deny", "glob": "**/*_test.py"},
            ],
        }
    ]
    priv = [
        {
            "records": [
                {"id": 10, "path": "pkg/v1/api.js"},
                {"id": 11, "path": "pkg/v2/api.ts"},
                {"id": 12, "path": "pkg/v2/internal/secret.ts"},
                {"id": 13, "path": "pkg/v2/internal/public.ts"},
            ],
            "rules": [
                {"action": "allow", "glob": "pkg/v?/**/*.?s"},
                {"action": "deny", "glob": "**/internal/**"},
                {"action": "allow", "glob": "**/public.ts"},
            ],
        }
    ]
    prompt = (
        "Transpile a structured path-glob rule filter engine from Python conventions (grounded in `hjson/hjson-py`) "
        "into pure Node.js in `dst://matcher.js`.\n\n"
        "### Requirements\n"
        "1. `matchPath(pattern, pathStr)` supports segment wildcards `*`, `?`, and multi-segment recursive glob `**` (matching 0 or more path segments).\n"
        "2. `filterRecords(records, rules)` evaluates ordered `{action:'allow'|'deny', glob}` rules where the LAST matching rule wins (default deny), "
        "returning the array of matching `rec.id` values in input order.\n"
    )
    return {
        "idx": 7, "split": "train", "lang": "javascript", "subtrack": "transpile_python_to_js_glob",
        "slug": "hjson/hjson-py", "lic": "MIT", "exts": (".py", ".md"),
        "starter": {"matcher.js": s_matcher, "main.js": s_main},
        "gold": {"matcher.js": g_matcher, "main.js": s_main},
        "edit_files": ["matcher.js"],
        "contract": contract_js("main.js"),
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": prompt,
    }


# =============================================================================
# 9B-08 (train, Rust -> C): rust-bakery/nom — Combinator TLV & Header Frame Parser
# =============================================================================

def _spec_9b_08_transpile_nom_c() -> dict[str, Any]:
    s_h = r"""#ifndef TLV_PARSER_H
#define TLV_PARSER_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t tag;
    uint16_t len;
    uint32_t checksum;
    char text[64];
} TlvRecord;

/* Parse hex-encoded stream of frames: [magic 0xA5 0x5A][tag u8][len u16 BE][payload bytes][xor_crc u8].
   Validate magic & xor checksum (XOR of tag, len_hi, len_lo, and payload bytes).
   Returns number of valid frames parsed, or -1 on malformed input. */
int parse_hex_frames(const char *hex, TlvRecord *out, int max_out);

#endif
"""
    s_c = r"""#include "tlv.h"

int parse_hex_frames(const char *hex, TlvRecord *out, int max_out) {
    (void)hex; (void)out; (void)max_out;
    return 0;
}
"""
    s_main = r"""#include "tlv.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    char buf[4096];
    size_t nr = fread(buf, 1, sizeof(buf) - 1, stdin);
    buf[nr] = '\0';
    TlvRecord recs[32];
    int n = parse_hex_frames(buf, recs, 32);
    if (n < 0) {
        printf("{\"ok\":false,\"frames\":[]}\n");
        return 0;
    }
    printf("{\"ok\":true,\"frames\":[");
    for (int i = 0; i < n; ++i) {
        if (i) printf(",");
        printf("{\"tag\":%u,\"len\":%u,\"sum\":%u,\"text\":\"%s\"}",
               recs[i].tag, recs[i].len, recs[i].checksum, recs[i].text);
    }
    printf("]}\n");
    return 0;
}
"""
    g_c = r"""#include "tlv.h"
#include <ctype.h>
#include <string.h>

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

int parse_hex_frames(const char *hex, TlvRecord *out, int max_out) {
    uint8_t bytes[2048];
    size_t nbytes = 0;
    int hi = -1;
    for (const char *p = hex; *p; ++p) {
        if (isspace((unsigned char)*p)) continue;
        int v = hex_val(*p);
        if (v < 0) return -1;
        if (hi < 0) {
            hi = v;
        } else {
            if (nbytes >= sizeof(bytes)) return -1;
            bytes[nbytes++] = (uint8_t)((hi << 4) | v);
            hi = -1;
        }
    }
    if (hi >= 0) return -1;

    size_t pos = 0;
    int count = 0;
    while (pos < nbytes) {
        if (pos + 6 > nbytes) return -1;
        if (bytes[pos] != 0xA5 || bytes[pos + 1] != 0x5A) return -1;
        uint8_t tag = bytes[pos + 2];
        uint8_t lhi = bytes[pos + 3];
        uint8_t llo = bytes[pos + 4];
        uint16_t len = (uint16_t)(((uint16_t)lhi << 8) | llo);
        if (pos + 5 + len + 1 > nbytes) return -1;
        uint8_t x = (uint8_t)(tag ^ lhi ^ llo);
        uint32_t sum = 0;
        for (uint16_t i = 0; i < len; ++i) {
            uint8_t b = bytes[pos + 5 + i];
            x ^= b;
            sum += b;
        }
        uint8_t got_crc = bytes[pos + 5 + len];
        if (x != got_crc) return -1;
        if (count < max_out) {
            out[count].tag = tag;
            out[count].len = len;
            out[count].checksum = sum;
            size_t copy_n = (len < 63) ? len : 63;
            memcpy(out[count].text, &bytes[pos + 5], copy_n);
            out[count].text[copy_n] = '\0';
            count++;
        }
        pos += 5 + len + 1;
    }
    return count;
}
"""
    def _mk_frame(tag: int, payload: bytes, corrupt: bool = False) -> str:
        lhi, llo = (len(payload) >> 8) & 0xFF, len(payload) & 0xFF
        x = tag ^ lhi ^ llo
        for b in payload:
            x ^= b
        if corrupt:
            x ^= 0xFF
        raw = bytes([0xA5, 0x5A, tag, lhi, llo]) + payload + bytes([x])
        return raw.hex()

    pub = [_mk_frame(1, b"hello") + " " + _mk_frame(2, b"nom")]
    priv = [
        _mk_frame(7, b"alpha") + "\n" + _mk_frame(9, b"beta42") + _mk_frame(3, b""),
        _mk_frame(1, b"badcrc", corrupt=True),
    ]
    prompt = (
        "Transpile a combinator-style binary TLV frame parser (grounded in Rust `rust-bakery/nom`) into clean C in `dst://tlv.c`.\n\n"
        "### Protocol Specification (`tlv.h`)\n"
        "- Input is whitespace-tolerant hexadecimal bytes representing concatenated frames.\n"
        "- Each frame: `[0xA5, 0x5A][tag: u8][len: u16 big-endian][payload: len bytes][xor_crc: u8]`.\n"
        "- `xor_crc` equals `tag ^ len_hi ^ len_lo ^ payload[0] ^ ... ^ payload[len-1]`.\n"
        "- `TlvRecord.checksum` is the unsigned byte sum of `payload`, and `TlvRecord.text` holds up to 63 null-terminated payload bytes.\n"
        "- Return `-1` on invalid hex, bad magic, truncated frame, or CRC mismatch.\n"
    )
    return {
        "idx": 8, "split": "train", "lang": "c", "subtrack": "transpile_rust_to_c_tlv",
        "slug": "rust-bakery/nom", "lic": "MIT", "exts": (".rs", ".md"),
        "starter": {"tlv.h": s_h, "tlv.c": s_c, "main.c": s_main},
        "gold": {"tlv.h": s_h, "tlv.c": g_c, "main.c": s_main},
        "edit_files": ["tlv.c"],
        "contract": contract_c("main.c", ["tlv.c"]),
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True,
        "prompt": prompt,
    }


# =============================================================================
# 9B-09 (train, JS -> Go): estools/escodegen — ESTree AST Code Generator
# =============================================================================

def _spec_9b_09_transpile_escodegen_go() -> dict[str, Any]:
    go_mod = "module esgen\n\ngo 1.21\n"
    s_gen = r"""package main

type AstNode struct {
	Type     string     `json:"type"`
	Value    any        `json:"value,omitempty"`
	Name     string     `json:"name,omitempty"`
	Operator string     `json:"operator,omitempty"`
	Left     *AstNode   `json:"left,omitempty"`
	Right    *AstNode   `json:"right,omitempty"`
	Argument *AstNode   `json:"argument,omitempty"`
	Id       *AstNode   `json:"id,omitempty"`
	Init     *AstNode   `json:"init,omitempty"`
	Body     []*AstNode `json:"body,omitempty"`
	Params   []*AstNode `json:"params,omitempty"`
	Callee   *AstNode   `json:"callee,omitempty"`
	Args     []*AstNode `json:"arguments,omitempty"`
}

func GenerateJS(node *AstNode) string {
	return ""
}
"""
    s_main = r"""package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var ast AstNode
	_ = json.Unmarshal(raw, &ast)
	out := map[string]string{"code": GenerateJS(&ast)}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    g_gen = r"""package main

import (
	"fmt"
	"strconv"
	"strings"
)

type AstNode struct {
	Type     string     `json:"type"`
	Value    any        `json:"value,omitempty"`
	Name     string     `json:"name,omitempty"`
	Operator string     `json:"operator,omitempty"`
	Left     *AstNode   `json:"left,omitempty"`
	Right    *AstNode   `json:"right,omitempty"`
	Argument *AstNode   `json:"argument,omitempty"`
	Id       *AstNode   `json:"id,omitempty"`
	Init     *AstNode   `json:"init,omitempty"`
	Body     []*AstNode `json:"body,omitempty"`
	Params   []*AstNode `json:"params,omitempty"`
	Callee   *AstNode   `json:"callee,omitempty"`
	Args     []*AstNode `json:"arguments,omitempty"`
}

func prec(op string) int {
	switch op {
	case "||":
		return 1
	case "&&":
		return 2
	case "==", "===", "!=", "!==":
		return 3
	case "<", "<=", ">", ">=":
		return 4
	case "+", "-":
		return 5
	case "*", "/", "%":
		return 6
	}
	return 0
}

func fmtVal(v any) string {
	switch t := v.(type) {
	case float64:
		if t == float64(int64(t)) {
			return strconv.FormatInt(int64(t), 10)
		}
		return strconv.FormatFloat(t, 'f', -1, 64)
	case bool:
		if t {
			return "true"
		}
		return "false"
	case string:
		return strconv.Quote(t)
	case nil:
		return "null"
	}
	return fmt.Sprintf("%v", v)
}

func genExpr(n *AstNode, parentPrec int, isRight bool) string {
	if n == nil {
		return ""
	}
	switch n.Type {
	case "Literal":
		return fmtVal(n.Value)
	case "Identifier":
		return n.Name
	case "UnaryExpression":
		return n.Operator + genExpr(n.Argument, 10, false)
	case "BinaryExpression":
		p := prec(n.Operator)
		l := genExpr(n.Left, p, false)
		r := genExpr(n.Right, p, true)
		s := l + " " + n.Operator + " " + r
		if p < parentPrec || (isRight && p == parentPrec && (n.Operator == "-" || n.Operator == "/")) {
			return "(" + s + ")"
		}
		return s
	case "CallExpression":
		parts := make([]string, len(n.Args))
		for i, a := range n.Args {
			parts[i] = genExpr(a, 0, false)
		}
		return genExpr(n.Callee, 10, false) + "(" + strings.Join(parts, ", ") + ")"
	}
	return ""
}

func genStmt(n *AstNode) string {
	if n == nil {
		return ""
	}
	switch n.Type {
	case "Program":
		lines := make([]string, len(n.Body))
		for i, st := range n.Body {
			lines[i] = genStmt(st)
		}
		return strings.Join(lines, "\n")
	case "VariableDeclaration":
		return "const " + n.Id.Name + " = " + genExpr(n.Init, 0, false) + ";"
	case "ReturnStatement":
		return "return " + genExpr(n.Argument, 0, false) + ";"
	case "FunctionDeclaration":
		ps := make([]string, len(n.Params))
		for i, p := range n.Params {
			ps[i] = p.Name
		}
		body := make([]string, len(n.Body))
		for i, st := range n.Body {
			body[i] = "  " + genStmt(st)
		}
		return "function " + n.Id.Name + "(" + strings.Join(ps, ", ") + ") {\n" + strings.Join(body, "\n") + "\n}"
	}
	return genExpr(n, 0, false) + ";"
}

func GenerateJS(node *AstNode) string {
	return genStmt(node)
}
"""
    pub = [
        {
            "type": "Program",
            "body": [
                {
                    "type": "FunctionDeclaration",
                    "id": {"type": "Identifier", "name": "area"},
                    "params": [{"type": "Identifier", "name": "a"}, {"type": "Identifier", "name": "b"}],
                    "body": [
                        {
                            "type": "ReturnStatement",
                            "argument": {
                                "type": "BinaryExpression", "operator": "*",
                                "left": {"type": "BinaryExpression", "operator": "+", "left": {"type": "Identifier", "name": "a"}, "right": {"type": "Literal", "value": 1}},
                                "right": {"type": "Identifier", "name": "b"},
                            },
                        }
                    ],
                }
            ],
        }
    ]
    priv = [
        {
            "type": "Program",
            "body": [
                {
                    "type": "VariableDeclaration",
                    "id": {"type": "Identifier", "name": "res"},
                    "init": {
                        "type": "BinaryExpression", "operator": "-",
                        "left": {"type": "Identifier", "name": "x"},
                        "right": {
                            "type": "BinaryExpression", "operator": "-",
                            "left": {"type": "Identifier", "name": "y"},
                            "right": {
                                "type": "CallExpression",
                                "callee": {"type": "Identifier", "name": "fn"},
                                "arguments": [{"type": "Literal", "value": "ok"}, {"type": "UnaryExpression", "operator": "-", "argument": {"type": "Literal", "value": 3}}],
                            },
                        },
                    },
                }
            ],
        }
    ]
    prompt = (
        "Transpile an ESTree-subset JavaScript code generator from `src://upstream` (`estools/escodegen`, JavaScript) "
        "into pure Go in `dst://codegen.go`.\n\n"
        "### Requirements\n"
        "1. Support `Program`, `FunctionDeclaration`, `VariableDeclaration` (`const <id> = <init>;`), `ReturnStatement`, "
        "`BinaryExpression` (with minimal precedence-respecting parentheses including right-associative `-`/`/`), "
        "`UnaryExpression`, `CallExpression`, `Identifier`, and `Literal`.\n"
        "2. Indent function body statements with 2 spaces and separate top-level statements by `\\n`.\n"
    )
    return {
        "idx": 9, "split": "train", "lang": "go", "subtrack": "transpile_js_to_go_escodegen",
        "slug": "estools/escodegen", "lic": "BSD-2-Clause", "exts": (".js", ".md"),
        "starter": {"go.mod": go_mod, "codegen.go": s_gen, "main.go": s_main},
        "gold": {"go.mod": go_mod, "codegen.go": g_gen, "main.go": s_main},
        "edit_files": ["codegen.go"],
        "contract": contract_go(),
        "pub_inputs": pub, "priv_inputs": priv,
        "prompt": prompt,
    }


# =============================================================================
# 9B-10 (dev, JS -> Rust): jquery/esprima — JS-Subset Lexer, Parser & Scope Analyzer
# =============================================================================

def _spec_9b_10_transpile_esprima_rust() -> dict[str, Any]:
    s_parser = r"""/// Parse simple `let <id> = <expr>;` statements with arithmetic (+,-,*,/) and parentheses,
/// evaluate statically in order, and collect declared vs free identifiers.
pub struct Analysis {
    pub declared: Vec<String>,
    pub free_vars: Vec<String>,
    pub values: Vec<(String, i64)>,
}

pub fn analyze_program(_src: &str) -> Analysis {
    Analysis { declared: vec![], free_vars: vec![], values: vec![] }
}
"""
    s_main = r"""mod parser;

use std::io::{self, Read};

fn main() {
    let mut src = String::new();
    let _ = io::stdin().read_to_string(&mut src);
    let a = parser::analyze_program(&src);
    let decl: Vec<String> = a.declared.iter().map(|s| format!("\"{}\"", s)).collect();
    let free: Vec<String> = a.free_vars.iter().map(|s| format!("\"{}\"", s)).collect();
    let vals: Vec<String> = a.values.iter().map(|(k, v)| format!("\"{}\":{}", k, v)).collect();
    println!(
        "{{\"declared\":[{}],\"free\":[{}],\"values\":{{{}}}}}",
        decl.join(","), free.join(","), vals.join(",")
    );
}
"""
    g_parser = r"""use std::collections::{BTreeSet, HashMap};

pub struct Analysis {
    pub declared: Vec<String>,
    pub free_vars: Vec<String>,
    pub values: Vec<(String, i64)>,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Let,
    Ident(String),
    Num(i64),
    Eq,
    Semi,
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn lex(src: &str) -> Vec<Tok> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c == '/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' { i += 1; }
            continue;
        }
        match c {
            '=' => { out.push(Tok::Eq); i += 1; }
            ';' => { out.push(Tok::Semi); i += 1; }
            '+' => { out.push(Tok::Plus); i += 1; }
            '-' => { out.push(Tok::Minus); i += 1; }
            '*' => { out.push(Tok::Star); i += 1; }
            '/' => { out.push(Tok::Slash); i += 1; }
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            _ if c.is_ascii_digit() => {
                let s = i;
                while i < b.len() && (b[i] as char).is_ascii_digit() { i += 1; }
                let v: i64 = src[s..i].parse().unwrap_or(0);
                out.push(Tok::Num(v));
            }
            _ if c.is_ascii_alphabetic() || c == '_' => {
                let s = i;
                while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
                let id = &src[s..i];
                if id == "let" { out.push(Tok::Let); } else { out.push(Tok::Ident(id.to_string())); }
            }
            _ => { i += 1; }
        }
    }
    out
}

struct Parser<'a> {
    toks: &'a [Tok],
    pos: usize,
    env: HashMap<String, i64>,
    free: BTreeSet<String>,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn next(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.pos).cloned();
        if t.is_some() { self.pos += 1; }
        t
    }

    fn parse_add(&mut self) -> Option<i64> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Some(Tok::Plus) => { self.next(); let rhs = self.parse_mul()?; lhs = lhs.wrapping_add(rhs); }
                Some(Tok::Minus) => { self.next(); let rhs = self.parse_mul()?; lhs = lhs.wrapping_sub(rhs); }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_mul(&mut self) -> Option<i64> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Tok::Star) => { self.next(); let rhs = self.parse_unary()?; lhs = lhs.wrapping_mul(rhs); }
                Some(Tok::Slash) => { self.next(); let rhs = self.parse_unary()?; lhs = if rhs != 0 { lhs / rhs } else { 0 }; }
                _ => break,
            }
        }
        Some(lhs)
    }

    fn parse_unary(&mut self) -> Option<i64> {
        if let Some(Tok::Minus) = self.peek() {
            self.next();
            return Some(-self.parse_unary()?);
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Option<i64> {
        match self.next()? {
            Tok::Num(n) => Some(n),
            Tok::Ident(name) => {
                if let Some(&v) = self.env.get(&name) {
                    Some(v)
                } else {
                    self.free.insert(name);
                    None
                }
            }
            Tok::LParen => {
                let v = self.parse_add();
                if let Some(Tok::RParen) = self.peek() { self.next(); }
                v
            }
            _ => None,
        }
    }
}

pub fn analyze_program(src: &str) -> Analysis {
    let toks = lex(src);
    let mut p = Parser { toks: &toks, pos: 0, env: HashMap::new(), free: BTreeSet::new() };
    let mut declared = Vec::new();
    let mut values = Vec::new();

    while let Some(t) = p.peek().cloned() {
        if t == Tok::Let {
            p.next();
            if let Some(Tok::Ident(name)) = p.next() {
                if let Some(Tok::Eq) = p.peek() { p.next(); }
                let val_opt = p.parse_add();
                if let Some(Tok::Semi) = p.peek() { p.next(); }
                declared.push(name.clone());
                if let Some(v) = val_opt {
                    p.env.insert(name.clone(), v);
                    values.push((name, v));
                }
            }
        } else {
            p.next();
        }
    }
    Analysis {
        declared,
        free_vars: p.free.into_iter().collect(),
        values,
    }
}
"""
    pub = [
        "let a = 3 + 4 * 2;\nlet b = (a - 1) / 2;\nlet c = b + ext_in;\n",
    ]
    priv = [
        "// scope test\nlet x = -5 + 12;\nlet y = x * (2 + 1) - 4;\nlet z = y + missing_a * missing_b;\nlet w = y / 5;\n",
    ]
    prompt = (
        "Transpile a JS-subset lexer, recursive-descent expression parser, and static scope/constant analyzer "
        "from `src://upstream` (`jquery/esprima`, JavaScript) into pure Rust in `dst://parser.rs`.\n\n"
        "### Requirements\n"
        "1. Parse `let <ident> = <expr>;` statements (ignoring `//` line comments), supporting `+`, `-`, `*`, `/`, unary `-`, and `(...)` with standard precedence.\n"
        "2. Track declared identifiers in declaration order (`declared`), sorted unique undeclared/free identifiers referenced in expressions (`free_vars`), "
        "and exact evaluated integer bindings (`values`) for statements whose dependencies are all statically known.\n"
    )
    return {
        "idx": 10, "split": "dev", "lang": "rust", "subtrack": "transpile_js_to_rust_esprima",
        "slug": "jquery/esprima", "lic": "BSD-2-Clause", "exts": (".ts", ".js", ".md"),
        "starter": {"parser.rs": s_parser, "main.rs": s_main},
        "gold": {"parser.rs": g_parser, "main.rs": s_main},
        "edit_files": ["parser.rs"],
        "contract": contract_rust("main.rs"),
        "pub_inputs": pub, "priv_inputs": priv, "raw_stdin": True,
        "prompt": prompt,
    }


ALL_9B_SPEC_FNS = [
    _spec_9b_01_f2_askama_py,
    _spec_9b_02_f23_liquid_js,
    _spec_9b_03_f2_pest_rust,
    _spec_9b_04_f23_bta_go,
    _spec_9b_05_f23_jsonata_py,
    _spec_9b_06_transpile_hjson_py,
    _spec_9b_07_transpile_py_to_js,
    _spec_9b_08_transpile_nom_c,
    _spec_9b_09_transpile_escodegen_go,
    _spec_9b_10_transpile_esprima_rust,
]


def mine_track_9b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 10 Track 9B TransformRepoEnv tasks (7 train / 3 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 9B] Mining 10 Futamura F2/F3 Specialization & Disjoint Transpilation Tasks (7 train / 3 dev) ===", flush=True)
    for fn in ALL_9B_SPEC_FNS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with clone_strict_oss_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _lic_txt):
            up_files = collect_upstream_repo_files(
                rdir, exts=sp["exts"], min_files=2, max_files=6, max_total_bytes=80_000, prefix="upstream/"
            )
            tid = f"s9-w9-t9b-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"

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

            is_spec = idx <= 5
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK9B_NAME,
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
                "track": "9B",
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
                f"  [9B {idx:02d}/10] {split:5s} {lang:10s} {tid:44s} "
                f"GOLD=PASS({gr['score']:.2f}) NEG=REJECT({nr['score']:.2f}) RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
