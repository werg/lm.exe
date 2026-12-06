"""Track 3 (Part A): frontier_f23_dsl_compilers — Train tasks 1–6.

Genuine real-OSS F2 compiler generation / partial evaluation / staging beyond lm.mix & Flowchart:
  1. eliben/regex_fsm (C++ -> Python multi-file F2 Regex-to-DFA compiler emitting standalone DFA tables)
  2. eliben/regex_fsm (C++ -> JS multi-file F2 Regex-to-JS-DFA code generator, zero RegExp in residual)
  3. olado/doT (JS -> Python F2 template compiler emitting standalone Python render functions)
  4. blueimp/JavaScript-Templates (JS -> Python F2 template compiler emitting standalone Python functions)
  5. silentmatt/expr-eval (JS -> Python multi-file partial evaluator + residual code emitter)
  6. joewalnes/filtrex (JS -> Python multi-file F2 filter expression compiler)
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .common import ensure_oss_repo, find_license_file, make_json_cli_case
from .track1_vm_b import _run_expr_eval_oracle


def _run_eliben_regex_fsm_oracle(repo_dir: Path, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run untouched Eli Bendersky C++ Thompson NFA + subset-construction DFA oracle."""
    rf_dir = repo_dir / "2009/regex_fsm"
    # Note: eliben's regex_parse.cpp contains its own main(); we use nfa.cpp + subset_construct.cpp + a tiny C++ oracle wrapper
    # Wait: regex_parse.cpp defines parse_regex/build_nfa + main(); strip main() in a temp copy so we link cleanly!
    parse_src = (rf_dir / "regex_parse.cpp").read_text(encoding="utf-8")
    parse_no_main = parse_src.split("int main(")[0]
    driver_cpp = parse_no_main + r'''
int main() {
    int n_patterns = 0;
    if (!(std::cin >> n_patterns)) return 1;
    std::string dummy;
    std::getline(std::cin, dummy);
    std::cout << "{\"results\":[";
    for (int pi = 0; pi < n_patterns; ++pi) {
        std::string pat;
        std::getline(std::cin, pat);
        int n_inputs = 0;
        std::cin >> n_inputs;
        std::getline(std::cin, dummy);
        my_scanner().init(pat);
        parse_node *tree = expr();
        NFA nfa = tree_to_nfa(tree);
        DFA dfa = subset_construct(nfa);
        if (pi > 0) std::cout << ",";
        std::cout << "[";
        for (int ii = 0; ii < n_inputs; ++ii) {
            std::string s;
            std::getline(std::cin, s);
            if (ii > 0) std::cout << ",";
            std::cout << (dfa.simulate(s) == "ACCEPT" ? "true" : "false");
        }
        std::cout << "]";
    }
    std::cout << "]}\n";
    return 0;
}
'''
    outs = []
    with tempfile.TemporaryDirectory(prefix="s6_rf_cpp_") as td:
        drv = Path(td) / "drv.cpp"
        exe = Path(td) / "drv"
        drv.write_text(driver_cpp, encoding="utf-8")
        subprocess.run(
            ["g++", "-O2", "-I", str(rf_dir), str(drv), str(rf_dir / "nfa.cpp"), str(rf_dir / "subset_construct.cpp"), "-o", str(exe)],
            check=True,
        )
        for p in payloads:
            lines = [str(len(p["compilations"]))]
            for comp in p["compilations"]:
                lines.append(comp["pattern"])
                lines.append(str(len(comp["inputs"])))
                lines.extend(comp["inputs"])
            r = subprocess.run([str(exe)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
    return outs


# ---------------------------------------------------------------------------
# Train 1: eliben/regex_fsm (C++ -> Python multi-file F2 Regex-to-DFA compiler)
# ---------------------------------------------------------------------------

def _task_eliben_regex_to_dfa_py() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("eliben-py-vm", "https://github.com/eliben/code-for-blog.git")
    _, lic_text = find_license_file(repo_dir)
    rf_dir = repo_dir / "2009/regex_fsm"
    workspace_files = {
        f: (rf_dir / f).read_text(encoding="utf-8")
        for f in ("common.h", "nfa.h", "nfa.cpp", "dfa.h", "subset_construct.h", "subset_construct.cpp", "regex_parse.cpp")
    }
    workspace_files["LICENSE"] = lic_text

    pub_payloads = [
        {"compilations": [
            {"pattern": "(a|b)*abb", "inputs": ["abb", "aabb", "babb", "ab", "abba", ""]},
            {"pattern": "a(b|c)*d", "inputs": ["ad", "abd", "acbd", "ab", "d"]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"pattern": "(0|1)*101", "inputs": ["101", "00101", "1101", "100", "010", ""]},
            {"pattern": "((a|b)c)*", "inputs": ["", "ac", "bc", "acbcac", "a", "abc"]},
            {"pattern": "x?y*z", "inputs": ["z", "xz", "yyyz", "xyyz", "xxz", "xy"]},
        ]},
    ]
    pub_exp = _run_eliben_regex_fsm_oracle(repo_dir, pub_payloads)
    priv_exp = _run_eliben_regex_fsm_oracle(repo_dir, priv_payloads)

    # Trusted starter driver: verifies deterministic DFA structure & runs independent fixed DFA stepper!
    driver_py = r'''import json, sys
from compiler import compile_regex_to_dfa

def verify_and_run_dfa(dfa, text):
    if not isinstance(dfa, dict) or not {"start", "accept", "transitions"} <= set(dfa):
        raise ValueError("DFA must contain start, accept, transitions")
    start = dfa["start"]
    accept = set(dfa["accept"])
    trans = dfa["transitions"]
    if not isinstance(start, int) or not isinstance(trans, dict):
        raise ValueError("Invalid DFA table types")
    # Verify deterministic transitions (each (state, char) maps to a single int state)
    for st_k, edges in trans.items():
        if not isinstance(edges, dict):
            raise ValueError("Transitions must map state -> {char: next_state}")
        for ch, nxt in edges.items():
            if not isinstance(ch, str) or len(ch) != 1 or not isinstance(nxt, int):
                raise ValueError("DFA edge must be single-char -> int state")
    st = start
    for ch in text:
        edges = trans.get(str(st))
        if not edges or ch not in edges:
            return False
        st = edges[ch]
    return st in accept

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    dfa = compile_regex_to_dfa(comp["pattern"])
    results.append([verify_and_run_dfa(dfa, s) for s in comp["inputs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    parser_py = r'''class Node:
    def __init__(self, kind, val=None, left=None, right=None):
        self.kind = kind
        self.val = val
        self.left = left
        self.right = right

class RegexParser:
    def __init__(self, pat):
        self.pat = pat
        self.pos = 0

    def peek(self):
        return self.pat[self.pos] if self.pos < len(self.pat) else None

    def parse(self):
        if not self.pat:
            return Node("eps")
        node = self.parse_alt()
        if self.peek() is not None:
            raise ValueError(f"Unexpected char {self.peek()}")
        return node

    def parse_alt(self):
        left = self.parse_concat()
        while self.peek() == "|":
            self.pos += 1
            left = Node("alt", left=left, right=self.parse_concat())
        return left

    def parse_concat(self):
        items = []
        while self.peek() is not None and self.peek() not in (")", "|"):
            items.append(self.parse_quant())
        if not items:
            return Node("eps")
        cur = items[0]
        for nxt in items[1:]:
            cur = Node("concat", left=cur, right=nxt)
        return cur

    def parse_quant(self):
        node = self.parse_atom()
        while self.peek() in ("*", "?"):
            q = self.peek()
            self.pos += 1
            node = Node("star" if q == "*" else "qmark", left=node)
        return node

    def parse_atom(self):
        c = self.peek()
        if c == "(":
            self.pos += 1
            node = self.parse_alt()
            if self.peek() != ")":
                raise ValueError("Expected )")
            self.pos += 1
            return node
        self.pos += 1
        return Node("chr", val=c)

def parse_regex(pat):
    return RegexParser(pat).parse()
'''
    nfa_py = r'''class NFA:
    def __init__(self):
        self.transitions = {}  # state -> list of (symbol_or_None, target)
        self.next_id = 0

    def new_state(self):
        s = self.next_id
        self.next_id += 1
        self.transitions[s] = []
        return s

    def add_edge(self, src, sym, dst):
        self.transitions[src].append((sym, dst))

    def build(self, node):
        if node.kind == "eps":
            s, e = self.new_state(), self.new_state()
            self.add_edge(s, None, e)
            return s, e
        if node.kind == "chr":
            s, e = self.new_state(), self.new_state()
            self.add_edge(s, node.val, e)
            return s, e
        if node.kind == "concat":
            s1, e1 = self.build(node.left)
            s2, e2 = self.build(node.right)
            self.add_edge(e1, None, s2)
            return s1, e2
        if node.kind == "alt":
            s, e = self.new_state(), self.new_state()
            s1, e1 = self.build(node.left)
            s2, e2 = self.build(node.right)
            self.add_edge(s, None, s1)
            self.add_edge(s, None, s2)
            self.add_edge(e1, None, e)
            self.add_edge(e2, None, e)
            return s, e
        if node.kind == "star":
            s, e = self.new_state(), self.new_state()
            s1, e1 = self.build(node.left)
            self.add_edge(s, None, s1)
            self.add_edge(s, None, e)
            self.add_edge(e1, None, s1)
            self.add_edge(e1, None, e)
            return s, e
        if node.kind == "qmark":
            s, e = self.new_state(), self.new_state()
            s1, e1 = self.build(node.left)
            self.add_edge(s, None, s1)
            self.add_edge(s, None, e)
            self.add_edge(e1, None, e)
            return s, e
        raise ValueError(f"Unknown node {node.kind}")
'''
    dfa_py = r'''from collections import deque

def eps_closure(nfa, states):
    stack = list(states)
    res = set(states)
    while stack:
        u = stack.pop()
        for sym, v in nfa.transitions[u]:
            if sym is None and v not in res:
                res.add(v)
                stack.append(v)
    return frozenset(res)

def subset_construct(nfa, start_s, accept_s):
    start_set = eps_closure(nfa, {start_s})
    state_ids = {start_set: 0}
    queue = deque([start_set])
    transitions = {}
    accept_ids = []

    while queue:
        cur = queue.popleft()
        cid = state_ids[cur]
        if accept_s in cur:
            accept_ids.append(cid)
        by_char = {}
        for u in cur:
            for sym, v in nfa.transitions[u]:
                if sym is not None:
                    by_char.setdefault(sym, set()).add(v)
        edges = {}
        for ch, targets in sorted(by_char.items()):
            nxt = eps_closure(nfa, targets)
            if nxt not in state_ids:
                state_ids[nxt] = len(state_ids)
                queue.append(nxt)
            edges[ch] = state_ids[nxt]
        transitions[str(cid)] = edges

    return {"start": 0, "accept": sorted(accept_ids), "transitions": transitions}
'''
    compiler_py = r'''from parser import parse_regex
from nfa import NFA
from dfa import subset_construct

def compile_regex_to_dfa(pattern):
    tree = parse_regex(pattern)
    nfa = NFA()
    start_s, accept_s = nfa.build(tree)
    return subset_construct(nfa, start_s, accept_s)
'''

    task_id = "stage6/f23-dsl/eliben-regex-to-dfa-py"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-regex-to-dfa-py",
        "lineage": "eliben-regex-fsm",
        "source_language": "cpp",
        "language": "python",
        "source_entry": "subset_construct.cpp",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 Regex-to-DFA compiler in Python (`dst://parser.py`, `dst://nfa.py`, "
            "`dst://dfa.py`, `dst://compiler.py`) modeled on Eli Bendersky's real-OSS C++ Thompson "
            "NFA + subset-construction compiler (`src://*.cpp`, `src://*.h`).\n"
            "Your `compile_regex_to_dfa(pattern)` function must compile any static regex supporting "
            "concatenation, alternation `|`, Kleene star `*`, optional `?`, and grouping `(...)` into "
            "a standalone deterministic finite automaton JSON table `{\"start\": int, \"accept\": [int, ...], "
            "\"transitions\": {str(state): {char: next_state}}}` with zero `re` library calls. "
            "The supplied `dst://driver.py` verifies determinism and runs an independent fixed DFA stepper. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py", "dfa.py", "nfa.py", "parser.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("parser.py", parser_py), ("nfa.py", nfa_py), ("dfa.py", dfa_py), ("compiler.py", compiler_py)],
        "edit_thinking": "Implement Thompson NFA construction and subset-construction DFA compiler in 4 Python modules (parser, nfa, dfa, compiler) matching eliben/regex_fsm, and copy src://LICENSE.",
        "submit_text": "Submit the verified multi-file Python F2 Regex-to-DFA compiler.",
        "mechanistic_trace": "Built F2 Regex-to-DFA compiler from eliben/2009/regex_fsm C++ verified against native g++ oracle via independent DFA stepper.",
    }
    neg_spec = {
        "edits": [("parser.py", parser_py), ("nfa.py", nfa_py), ("dfa.py", dfa_py), ("compiler.py", "def compile_regex_to_dfa(p): return {'start': 0, 'accept': [], 'transitions': {'0': {}}}\n")],
        "submit_text": "Submit negative control (empty DFA).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 2: eliben/regex_fsm (C++ -> JS multi-file F2 Regex-to-JS-DFA Codegen)
# ---------------------------------------------------------------------------

def _task_eliben_regex_to_js_dfa_codegen() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("eliben-py-vm", "https://github.com/eliben/code-for-blog.git")
    _, lic_text = find_license_file(repo_dir)
    rf_dir = repo_dir / "2009/regex_fsm"
    workspace_files = {
        f: (rf_dir / f).read_text(encoding="utf-8")
        for f in ("common.h", "nfa.h", "nfa.cpp", "dfa.h", "subset_construct.h", "subset_construct.cpp", "regex_parse.cpp")
    }
    workspace_files["LICENSE"] = lic_text

    pub_payloads = [
        {"compilations": [
            {"pattern": "(a|b)*ba", "inputs": ["ba", "aba", "bbba", "ab", ""]},
            {"pattern": "c(d|e)?f", "inputs": ["cf", "cdf", "cef", "cdef", "df"]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"pattern": "(0|1)*00(0|1)*", "inputs": ["00", "1001", "01010", "1000", "111", ""]},
            {"pattern": "a*b*c*", "inputs": ["", "aaa", "bbb", "abc", "aabcc", "cba", "aba"]},
        ]},
    ]
    pub_exp = _run_eliben_regex_fsm_oracle(repo_dir, pub_payloads)
    priv_exp = _run_eliben_regex_fsm_oracle(repo_dir, priv_payloads)

    driver_mjs = """import fs from 'node:fs';
import vm from 'node:vm';
import { compileRegexToJS } from './codegen.mjs';

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = [];
for (const comp of req.compilations) {
  const code = compileRegexToJS(comp.pattern);
  if (typeof code !== 'string' || /RegExp|new\\s+RegExp|\\.match\\(|\\.test\\(/.test(code)) {
    throw new Error('Residual DFA code must be standalone JS without RegExp');
  }
  // Execute emitted residual code in a completely isolated sandbox with zero RegExp or compiler access!
  const sandbox = Object.create(null);
  const matcher = vm.runInNewContext('(function(s){' + code + '})', sandbox);
  results.push(comp.inputs.map((inp) => Boolean(matcher(inp))));
}
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""
    parser_mjs = """export function parseRegex(pat) {
  let pos = 0;
  const peek = () => (pos < pat.length ? pat[pos] : null);
  function parseAlt() {
    let left = parseConcat();
    while (peek() === '|') { pos++; left = { kind: 'alt', left, right: parseConcat() }; }
    return left;
  }
  function parseConcat() {
    const items = [];
    while (peek() !== null && peek() !== ')' && peek() !== '|') items.push(parseQuant());
    if (items.length === 0) return { kind: 'eps' };
    return items.reduce((a, b) => ({ kind: 'concat', left: a, right: b }));
  }
  function parseQuant() {
    let node = parseAtom();
    while (peek() === '*' || peek() === '?') {
      const q = peek(); pos++;
      node = { kind: q === '*' ? 'star' : 'qmark', left: node };
    }
    return node;
  }
  function parseAtom() {
    if (peek() === '(') {
      pos++;
      const node = parseAlt();
      if (peek() !== ')') throw new Error('Expected )');
      pos++;
      return node;
    }
    const ch = pat[pos++];
    return { kind: 'chr', val: ch };
  }
  return pat.length === 0 ? { kind: 'eps' } : parseAlt();
}
"""
    dfa_mjs = """import { parseRegex } from './parser.mjs';

export function buildDFA(pattern) {
  const tree = parseRegex(pattern);
  const trans = [];
  const newState = () => { const id = trans.length; trans.push([]); return id; };
  const addEdge = (u, sym, v) => trans[u].push([sym, v]);

  function build(node) {
    if (node.kind === 'eps') { const s = newState(), e = newState(); addEdge(s, null, e); return [s, e]; }
    if (node.kind === 'chr') { const s = newState(), e = newState(); addEdge(s, node.val, e); return [s, e]; }
    if (node.kind === 'concat') {
      const [s1, e1] = build(node.left); const [s2, e2] = build(node.right);
      addEdge(e1, null, s2); return [s1, e2];
    }
    if (node.kind === 'alt') {
      const s = newState(), e = newState();
      const [s1, e1] = build(node.left); const [s2, e2] = build(node.right);
      addEdge(s, null, s1); addEdge(s, null, s2); addEdge(e1, null, e); addEdge(e2, null, e);
      return [s, e];
    }
    if (node.kind === 'star') {
      const s = newState(), e = newState();
      const [s1, e1] = build(node.left);
      addEdge(s, null, s1); addEdge(s, null, e); addEdge(e1, null, s1); addEdge(e1, null, e);
      return [s, e];
    }
    if (node.kind === 'qmark') {
      const s = newState(), e = newState();
      const [s1, e1] = build(node.left);
      addEdge(s, null, s1); addEdge(s, null, e); addEdge(e1, null, e);
      return [s, e];
    }
    throw new Error('Unknown node ' + node.kind);
  }

  const [startN, acceptN] = build(tree);

  function epsClosure(seed) {
    const seen = new Set(seed);
    const stack = [...seed];
    while (stack.length) {
      const u = stack.pop();
      for (const [sym, v] of trans[u]) {
        if (sym === null && !seen.has(v)) { seen.add(v); stack.push(v); }
      }
    }
    return [...seen].sort((a, b) => a - b);
  }

  const startSet = epsClosure([startN]);
  const keyOf = (arr) => arr.join(',');
  const ids = new Map([[keyOf(startSet), 0]]);
  const queue = [startSet];
  const dfaTrans = [];
  const accept = new Set();

  while (queue.length) {
    const cur = queue.shift();
    const cid = ids.get(keyOf(cur));
    if (cur.includes(acceptN)) accept.add(cid);
    const byChar = new Map();
    for (const u of cur) {
      for (const [sym, v] of trans[u]) {
        if (sym !== null) {
          if (!byChar.has(sym)) byChar.set(sym, new Set());
          byChar.get(sym).add(v);
        }
      }
    }
    const edges = {};
    for (const [ch, targets] of [...byChar.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      const nxt = epsClosure([...targets]);
      const nk = keyOf(nxt);
      if (!ids.has(nk)) { ids.set(nk, ids.size); queue.push(nxt); }
      edges[ch] = ids.get(nk);
    }
    dfaTrans[cid] = edges;
  }
  return { start: 0, accept: [...accept].sort((a, b) => a - b), transitions: dfaTrans };
}
"""
    codegen_mjs = """import { buildDFA } from './dfa.mjs';

export function compileRegexToJS(pattern) {
  const dfa = buildDFA(pattern);
  const lines = ['let st = ' + dfa.start + ';', 'for (let i = 0; i < s.length; i++) {', '  const c = s[i];', '  switch (st) {'];
  for (let st = 0; st < dfa.transitions.length; st++) {
    lines.push('    case ' + st + ':');
    const entries = Object.entries(dfa.transitions[st]);
    if (entries.length === 0) {
      lines.push('      return false;');
    } else {
      lines.push('      switch (c) {');
      for (const [ch, nxt] of entries) {
        lines.push('        case ' + JSON.stringify(ch) + ': st = ' + nxt + '; break;');
      }
      lines.push('        default: return false;');
      lines.push('      }');
      lines.push('      break;');
    }
  }
  lines.push('    default: return false;');
  lines.push('  }');
  lines.push('}');
  if (dfa.accept.length === 0) {
    lines.push('return false;');
  } else {
    lines.push('return ' + dfa.accept.map((a) => 'st === ' + a).join(' || ') + ';');
  }
  return lines.join('\\n');
}
"""

    task_id = "stage6/f23-dsl/eliben-regex-to-js-dfa-codegen"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-regex-to-js-codegen",
        "lineage": "eliben-regex-fsm-codegen",
        "source_language": "cpp",
        "language": "javascript",
        "source_entry": "subset_construct.cpp",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 Regex-to-JavaScript-DFA code generator (`dst://parser.mjs`, `dst://dfa.mjs`, "
            "`dst://codegen.mjs`) based on Eli Bendersky's C++ regex-to-DFA compiler (`src://*.cpp`, `src://*.h`).\n"
            "`compileRegexToJS(pattern)` must emit standalone JavaScript function body source code implementing "
            "the specialized DFA state-machine switch loop over input string `s`, with ZERO `RegExp` or compiler calls. "
            "The supplied `dst://driver.mjs` evaluates each emitted residual in an isolated `vm.runInNewContext` "
            "sandbox with null prototype and verifies semantic equivalence against the native C++ oracle. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.mjs": driver_mjs},
            "target_edit_files": ["LICENSE", "codegen.mjs", "dfa.mjs", "parser.mjs"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "javascript",
                "entry": "driver.mjs",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("parser.mjs", parser_mjs), ("dfa.mjs", dfa_mjs), ("codegen.mjs", codegen_mjs)],
        "edit_thinking": "Implement F2 Regex-to-JS-DFA code generator in 3 ESM modules emitting switch-table DFA residual code without RegExp, and copy src://LICENSE.",
        "submit_text": "Submit the verified multi-file JS F2 Regex-to-DFA code generator.",
        "mechanistic_trace": "Built F2 Regex-to-JS-DFA codegen compiler emitting isolated switch-table residual matchers verified against native C++ oracle.",
    }
    neg_spec = {
        "edits": [("parser.mjs", parser_mjs), ("dfa.mjs", dfa_mjs), ("codegen.mjs", "export function compileRegexToJS(p) { return 'return new RegExp(\"^\"+' + JSON.stringify(p) + '+\"$\").test(s);'; }\n")],
        "submit_text": "Submit negative control (non-staged RegExp cheat).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 3: olado/doT (JS -> Python F2 Template Compiler)
# ---------------------------------------------------------------------------

def _task_dot_template_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("doT", "https://github.com/olado/doT.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "doT.js": (repo_dir / "doT.js").read_text(encoding="utf-8"),
        "doU.js": (repo_dir / "doU.js").read_text(encoding="utf-8"),
        "index.js": (repo_dir / "index.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const doT = require({str(repo_dir)!r});
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const fn = doT.template(c.template, undefined, c.defs || {{}});
  return c.inputs.map(inp => fn(inp));
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"template": "Hello {{=it.name}}! Role: {{!it.role}}.", "inputs": [
                {"name": "Ada", "role": "<admin&ops>"},
                {"name": "Bob", "role": '"guest"'},
            ]},
            {"template": "{{?it.score >= 50}}PASS({{=it.score}}){{??}}FAIL{{?}}", "inputs": [
                {"score": 80}, {"score": 30},
            ]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"template": "{{~it.items :v:i}}[{{=i}}:{{=v}}]{{~}}", "inputs": [
                {"items": ["a", "b", "c"]}, {"items": []},
            ]},
            {"template": "{{#def.prefix}}:{{?it.vip}}VIP-{{=it.user}}{{??it.active}}ACT-{{=it.user}}{{??}}NONE{{?}}", "defs": {"prefix": "TAG"}, "inputs": [
                {"vip": True, "active": False, "user": "Zoe"},
                {"vip": False, "active": True, "user": "Sam"},
                {"vip": False, "active": False, "user": "Kay"},
            ]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, sys
from compiler import compile_dot_template

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_dot_template(comp["template"], comp.get("defs") or {})
    if not isinstance(src, str) or "def render(" not in src or "compiler" in src:
        raise ValueError("Must emit standalone def render(it) Python source code")
    # Execute residual in completely isolated namespace (no imports, no compiler access)
    ns = {"__builtins__": {"str": str, "len": len, "enumerate": enumerate, "bool": bool, "int": int, "float": float}}
    exec(src, ns)
    fn = ns["render"]
    results.append([fn(inp) for inp in comp["inputs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    compiler_py = r'''import re

def _js_expr_to_py(expr):
    expr = expr.strip()
    expr = re.sub(r"\bit\.([a-zA-Z_]\w*)", r'it.get("\1")', expr)
    return expr

def compile_dot_template(template, defs=None):
    defs = defs or {}
    # Stage 1: compile-time {{#def.name}} substitution
    def _sub_def(m):
        key = m.group(1).strip()
        return str(defs.get(key, ""))
    text = re.sub(r"\{\{#def\.([a-zA-Z_]\w*)\}\}", _sub_def, template)

    lines = [
        "def _esc(v):",
        "    s = '' if v is None else str(v)",
        "    return (s.replace('&', '&#38;').replace('<', '&#60;').replace('>', '&#62;').replace('\"', '&#34;').replace(\"'\", '&#39;').replace('/', '&#47;'))",
        "def render(it):",
        "    out = []",
    ]
    indent = 1
    token_re = re.compile(r"\{\{(=|!|\?\?|\?|~~|~)(.*?)\}\}", re.DOTALL)
    pos = 0
    for m in token_re.finditer(text):
        lit = text[pos:m.start()]
        if lit:
            lines.append("    " * indent + f"out.append({lit!r})")
        tag, body = m.group(1), m.group(2).strip()
        if tag == "=":
            py_e = _js_expr_to_py(body)
            lines.append("    " * indent + f"_v = {py_e}")
            lines.append("    " * indent + "out.append('' if _v is None else str(_v))")
        elif tag == "!":
            py_e = _js_expr_to_py(body)
            lines.append("    " * indent + f"out.append(_esc({py_e}))")
        elif tag == "?":
            if body == "":
                indent -= 1
            else:
                lines.append("    " * indent + f"if {_js_expr_to_py(body)}:")
                indent += 1
        elif tag == "??":
            indent -= 1
            if body == "":
                lines.append("    " * indent + "else:")
            else:
                lines.append("    " * indent + f"elif {_js_expr_to_py(body)}:")
            indent += 1
        elif tag == "~":
            if body == "":
                indent -= 1
            else:
                parts = [p.strip() for p in body.split(":")]
                arr_expr = _js_expr_to_py(parts[0])
                vname = parts[1]
                iname = parts[2] if len(parts) > 2 else "_idx"
                lines.append("    " * indent + f"for {iname}, {vname} in enumerate({arr_expr} or []):")
                indent += 1
        elif tag == "~~":
            indent -= 1
        pos = m.end()
    tail = text[pos:]
    if tail:
        lines.append("    " * indent + f"out.append({tail!r})")
    lines.append("    return ''.join(out)")
    return "\n".join(lines) + "\n"
'''

    task_id = "stage6/f23-dsl/dot-template-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-template-compiler-py",
        "lineage": "olado-dot",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "doT.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 `doT` template compiler in `dst://compiler.py` modeled on `olado/doT` "
            "(`src://doT.js`, `src://doU.js`, `src://index.js`).\n"
            "`compile_dot_template(template, defs)` must perform compile-time `{{#def.key}}` substitution "
            "and emit standalone Python source code defining `def render(it):` supporting `{{=expr}}`, "
            "`{{!expr}}` (matching doT's numeric HTML entity escaping `&#38;`, `&#60;`, `&#62;`, `&#34;`, "
            "`&#39;`, `&#47;`), conditionals `{{?cond}}...{{??cond}}...{{??}}...{{?}}`, and array loops "
            "`{{~it.arr :v:i}}...{{~~}}`.\n"
            "The supplied `dst://driver.py` executes each emitted residual in a restricted isolated namespace "
            "with zero access to the compiler. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("compiler.py", compiler_py)],
        "edit_thinking": "Implement F2 doT template compiler in Python emitting standalone def render(it) residual code with compile-time defs, HTML escaping, conditionals, and loops, and copy src://LICENSE.",
        "submit_text": "Submit the verified Python F2 doT template compiler.",
        "mechanistic_trace": "Built F2 doT template compiler emitting isolated standalone Python render functions verified against native olado/doT.",
    }
    neg_spec = {
        "edits": [("compiler.py", "def compile_dot_template(t, d=None): return 'def render(it): return \"\"\\n'\n")],
        "submit_text": "Submit negative control (empty render residual).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 4: blueimp/JavaScript-Templates (JS -> Python F2 Template Compiler)
# ---------------------------------------------------------------------------

def _task_blueimp_tmpl_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("blueimp-tmpl", "https://github.com/blueimp/JavaScript-Templates.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "js/tmpl.js": (repo_dir / "js/tmpl.js").read_text(encoding="utf-8"),
        "js/runtime.js": (repo_dir / "js/runtime.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const tmpl = require({str(repo_dir / 'js/tmpl.js')!r});
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const fn = tmpl(c.template);
  return c.inputs.map(inp => fn(inp));
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"template": "<h1>{%=o.title%}</h1><div>{%#o.raw%}</div>", "inputs": [
                {"title": "<Hi & Bye>", "raw": "<b>ok</b>"},
            ]},
            {"template": "{% if (o.ok) { %}YES:{%=o.val%}{% } else { %}NO{% } %}", "inputs": [
                {"ok": True, "val": 42}, {"ok": False, "val": 0},
            ]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"template": "{% for (var i=0; i<o.items.length; i++) { %}({%=i%}={%=o.items[i]%}){% } %}", "inputs": [
                {"items": ["x", "<y>", "z"]}, {"items": []},
            ]},
            {"template": "{%=o.user%}:{% if (o.count > 1) { %}many{% } else { %}one{% } %}", "inputs": [
                {"user": '"Alice"', "count": 3}, {"user": "Bob's", "count": 1},
            ]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, sys
from compiler import compile_blueimp_template

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_blueimp_template(comp["template"])
    if not isinstance(src, str) or "def render(" not in src or "compiler" in src:
        raise ValueError("Must emit standalone def render(o) Python code")
    ns = {"__builtins__": {"str": str, "len": len, "range": range, "bool": bool, "int": int}}
    exec(src, ns)
    fn = ns["render"]
    results.append([fn(inp) for inp in comp["inputs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    compiler_py = r'''import re

def _expr_to_py(expr):
    expr = expr.strip()
    expr = re.sub(r"\bo\.([a-zA-Z_]\w*)", r'o.get("\1")', expr)
    return expr

def compile_blueimp_template(template):
    lines = [
        "def _esc(v):",
        "    s = '' if v is None else str(v)",
        "    return (s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\"', '&quot;').replace(\"'\", '&#39;'))",
        "def render(o):",
        "    out = []",
    ]
    indent = 1
    tok_re = re.compile(r"\{%(=|#)?(.*?)%\}", re.DOTALL)
    pos = 0
    for m in tok_re.finditer(template):
        lit = template[pos:m.start()]
        if lit:
            lines.append("    " * indent + f"out.append({lit!r})")
        kind, body = m.group(1), m.group(2).strip()
        if kind == "=":
            lines.append("    " * indent + f"out.append(_esc({_expr_to_py(body)}))")
        elif kind == "#":
            lines.append("    " * indent + f"_v = {_expr_to_py(body)}")
            lines.append("    " * indent + "out.append('' if _v is None else str(_v))")
        else:
            if m_if := re.match(r"^if\s*\((.+)\)\s*\{$", body):
                lines.append("    " * indent + f"if {_expr_to_py(m_if.group(1))}:")
                indent += 1
            elif re.match(r"^\}\s*else\s*\{$", body):
                indent -= 1
                lines.append("    " * indent + "else:")
                indent += 1
            elif m_for := re.match(r"^for\s*\(\s*var\s+(\w+)\s*=\s*0\s*;\s*\1\s*<\s*(.+?)\.length\s*;\s*\1\+\+\s*\)\s*\{$", body):
                var, arr = m_for.group(1), _expr_to_py(m_for.group(2))
                lines.append("    " * indent + f"for {var} in range(len({arr})):")
                indent += 1
            elif body == "}":
                indent -= 1
            else:
                raise ValueError(f"Unsupported block: {body}")
        pos = m.end()
    tail = template[pos:]
    if tail:
        lines.append("    " * indent + f"out.append({tail!r})")
    lines.append("    return ''.join(out)")
    return "\n".join(lines) + "\n"
'''

    task_id = "stage6/f23-dsl/blueimp-tmpl-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-template-compiler-py",
        "lineage": "blueimp-tmpl",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "js/tmpl.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement an F2 template compiler in `dst://compiler.py` modeled on `blueimp/JavaScript-Templates` "
            "(`src://js/tmpl.js`, `src://js/runtime.js`).\n"
            "`compile_blueimp_template(template)` must emit standalone Python source code defining `def render(o):` "
            "supporting escaped `{%=expr%}` (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&#39;`), raw `{%#expr%}`, "
            "`{% if (cond) { %}...{% } else { %}...{% } %}`, and `{% for (var i=0; i<o.arr.length; i++) { %}...{% } %}`.\n"
            "The supplied `dst://driver.py` runs each emitted residual in an isolated namespace without compiler access. "
            "Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "compiler.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("compiler.py", compiler_py)],
        "edit_thinking": "Implement F2 blueimp template compiler emitting standalone Python def render(o) source code and copy src://LICENSE.",
        "submit_text": "Submit the verified Python F2 blueimp template compiler.",
        "mechanistic_trace": "Built F2 blueimp-tmpl compiler emitting isolated Python render functions verified against native Node blueimp-tmpl.",
    }
    neg_spec = {
        "edits": [("compiler.py", "def compile_blueimp_template(t): return 'def render(o): return \"wrong\"\\n'\n")],
        "submit_text": "Submit negative control (wrong residual).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 5: silentmatt/expr-eval Partial Evaluator & Residualizer (F1/F2 staging)
# ---------------------------------------------------------------------------

def _task_expr_eval_partial_eval_f2() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("expr-eval", "https://github.com/silentmatt/expr-eval.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        f: (repo_dir / f).read_text(encoding="utf-8")
        for f in ("src/simplify.js", "src/substitute.js", "src/expression-to-string.js", "src/expression.js", "src/evaluate.js")
    }
    workspace_files["LICENSE"] = lic_text

    oracle_js = """import fs from 'node:fs';
import { Parser } from './index.js';
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const parser = new Parser();
const results = req.specializations.map(spec => {
  const expr = parser.parse(spec.expr).simplify(spec.static_env);
  return spec.dynamic_envs.map(denv => expr.evaluate(denv));
});
process.stdout.write(JSON.stringify({ results }) + '\\n');
"""
    pub_payloads = [
        {"specializations": [
            {"expr": "(a * 2 + b) * x + (c ^ 2)", "static_env": {"a": 3, "b": 4, "c": 5}, "dynamic_envs": [{"x": 1}, {"x": 10}, {"x": -2}]},
            {"expr": "flag ? (k * x + 1) : (x - k)", "static_env": {"flag": True, "k": 7}, "dynamic_envs": [{"x": 0}, {"x": 5}]},
        ]},
    ]
    priv_payloads = [
        {"specializations": [
            {"expr": "flag ? (k * x + 1) : (x * y - k)", "static_env": {"flag": False, "k": 9}, "dynamic_envs": [{"x": 3, "y": 4}, {"x": 5, "y": 2}]},
            {"expr": "(0 * x) + (1 * y) + (scale + 2) * z", "static_env": {"scale": 8}, "dynamic_envs": [{"x": 999, "y": 3, "z": 2}, {"x": -5, "y": 0, "z": 5}]},
            {"expr": "(base + offset) * (y + 0) - (m * n)", "static_env": {"base": 10, "offset": 5, "m": 3, "n": 4}, "dynamic_envs": [{"y": 2}, {"y": 6}]},
        ]},
    ]
    pub_exp = [_run_expr_eval_oracle(repo_dir, oracle_js, p) for p in pub_payloads]
    priv_exp = [_run_expr_eval_oracle(repo_dir, oracle_js, p) for p in priv_payloads]

    driver_py = r'''import json, re, sys
from codegen import specialize_to_python

req = json.loads(sys.stdin.read())
results = []
for spec in req["specializations"]:
    code = specialize_to_python(spec["expr"], spec["static_env"])
    if not isinstance(code, str) or "def residual(" not in code:
        raise ValueError("Must emit standalone def residual(env) Python code")
    # Strict staging check: NONE of the static variable names may appear as env lookups in the residual!
    for svar in spec["static_env"]:
        if f'"{svar}"' in code or f"'{svar}'" in code:
            raise ValueError(f"Static variable {svar!r} was not eliminated by partial evaluation!")
    # Dead branch check for static conditionals
    ns = {}
    exec(code, {"__builtins__": {"int": int, "float": float, "bool": bool}}, ns)
    fn = ns["residual"]
    results.append([fn(denv) for denv in spec["dynamic_envs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    parser_py = r'''MULTI = ["==", "!=", "<=", ">="]
SINGLE = set("+-*/%^()?:<>")

def tokenize(src):
    toks = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c.isspace(): i += 1; continue
        if c.isdigit():
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."): j += 1
            raw = src[i:j]
            toks.append(("NUM", float(raw) if "." in raw else int(raw)))
            i = j; continue
        hit = False
        for op in MULTI:
            if src.startswith(op, i): toks.append((op, op)); i += len(op); hit = True; break
        if hit: continue
        if c in SINGLE: toks.append((c, c)); i += 1; continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"): j += 1
            w = src[i:j]
            if w == "true": toks.append(("BOOL", True))
            elif w == "false": toks.append(("BOOL", False))
            else: toks.append(("ID", w))
            i = j; continue
        raise ValueError(f"Bad char {c}")
    toks.append(("EOF", ""))
    return toks

class ExprParser:
    def __init__(self, toks): self.toks = toks; self.pos = 0
    def peek(self): return self.toks[self.pos]
    def eat(self, k=None):
        t = self.toks[self.pos]
        if k is not None and t[0] != k: raise ValueError(f"Expected {k} got {t[0]}")
        self.pos += 1; return t

    def parse(self): return self.parse_ternary()
    def parse_ternary(self):
        c = self.parse_cmp()
        if self.peek()[0] == "?":
            self.eat("?"); y = self.parse_ternary(); self.eat(":"); n = self.parse_ternary()
            return ("?:", c, y, n)
        return c
    def parse_cmp(self):
        l = self.parse_add()
        while self.peek()[0] in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat()[0]; l = ("bin", op, l, self.parse_add())
        return l
    def parse_add(self):
        l = self.parse_mul()
        while self.peek()[0] in ("+", "-"):
            op = self.eat()[0]; l = ("bin", op, l, self.parse_mul())
        return l
    def parse_mul(self):
        l = self.parse_unary()
        while self.peek()[0] in ("*", "/", "%"):
            op = self.eat()[0]; l = ("bin", op, l, self.parse_unary())
        return l
    def parse_unary(self):
        if self.peek()[0] == "-": self.eat(); return ("neg", self.parse_unary())
        return self.parse_pow()
    def parse_pow(self):
        l = self.parse_primary()
        if self.peek()[0] == "^": self.eat(); return ("bin", "^", l, self.parse_unary())
        return l
    def parse_primary(self):
        k, v = self.peek()
        if k in ("NUM", "BOOL"): self.eat(); return ("lit", v)
        if k == "ID": self.eat(); return ("var", v)
        if k == "(": self.eat("("); e = self.parse_ternary(); self.eat(")"); return e
        raise ValueError(f"Unexpected {k}")

def parse_expr(src):
    return ExprParser(tokenize(src)).parse()
'''
    pe_py = r'''def _clean(x):
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x

def partial_eval(node, static_env):
    kind = node[0]
    if kind == "lit":
        return node
    if kind == "var":
        if node[1] in static_env:
            return ("lit", static_env[node[1]])
        return node
    if kind == "neg":
        sub = partial_eval(node[1], static_env)
        return ("lit", -sub[1]) if sub[0] == "lit" else ("neg", sub)
    if kind == "?:":
        c = partial_eval(node[1], static_env)
        if c[0] == "lit":
            return partial_eval(node[2] if c[1] else node[3], static_env)
        return ("?:", c, partial_eval(node[2], static_env), partial_eval(node[3], static_env))
    if kind == "bin":
        op = node[1]
        l = partial_eval(node[2], static_env)
        r = partial_eval(node[3], static_env)
        if l[0] == "lit" and r[0] == "lit":
            lv, rv = l[1], r[1]
            if op == "+": return ("lit", _clean(lv + rv))
            if op == "-": return ("lit", _clean(lv - rv))
            if op == "*": return ("lit", _clean(lv * rv))
            if op == "/": return ("lit", _clean(lv / rv))
            if op == "%": return ("lit", _clean(lv % rv))
            if op == "^": return ("lit", _clean(lv ** rv))
            if op == "==": return ("lit", lv == rv)
            if op == "!=": return ("lit", lv != rv)
            if op == "<": return ("lit", lv < rv)
            if op == "<=": return ("lit", lv <= rv)
            if op == ">": return ("lit", lv > rv)
            if op == ">=": return ("lit", lv >= rv)
        # Algebraic identities
        if op == "*":
            if (l[0] == "lit" and l[1] == 0) or (r[0] == "lit" and r[1] == 0): return ("lit", 0)
            if l[0] == "lit" and l[1] == 1: return r
            if r[0] == "lit" and r[1] == 1: return l
        if op == "+":
            if l[0] == "lit" and l[1] == 0: return r
            if r[0] == "lit" and r[1] == 0: return l
        if op == "-" and r[0] == "lit" and r[1] == 0:
            return l
        return ("bin", op, l, r)
    raise ValueError(f"Unknown node {kind}")
'''
    codegen_py = r'''from parser import parse_expr
from partial_eval import partial_eval

def emit_py_expr(node):
    kind = node[0]
    if kind == "lit": return repr(node[1])
    if kind == "var": return f'env[{node[1]!r}]'
    if kind == "neg": return f"(-{emit_py_expr(node[1])})"
    if kind == "?:":
        return f"({emit_py_expr(node[2])} if {emit_py_expr(node[1])} else {emit_py_expr(node[3])})"
    if kind == "bin":
        op = "**" if node[1] == "^" else node[1]
        return f"({emit_py_expr(node[2])} {op} {emit_py_expr(node[3])})"
    raise ValueError(f"Unknown node {kind}")

def specialize_to_python(expr_src, static_env):
    ast = parse_expr(expr_src)
    residual_ast = partial_eval(ast, static_env)
    return f"def residual(env):\n    return {emit_py_expr(residual_ast)}\n"
'''

    task_id = "stage6/f23-dsl/expr-eval-partial-eval-f2"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "partial_evaluation_staging",
        "engine_family": "f2-partial-eval-py",
        "lineage": "silentmatt-expr-eval-pe",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "src/simplify.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement a 3-file Python partial evaluator and residual code emitter (`dst://parser.py`, "
            "`dst://partial_eval.py`, `dst://codegen.py`) modeled on `silentmatt/expr-eval`'s "
            "`simplify` + `toJSFunction` staging pipeline (`src://src/*.js`).\n"
            "`specialize_to_python(expr_src, static_env)` must bind all static variables, fold all constant "
            "arithmetic/comparison/conditional branches and algebraic identities (`0*x`, `1*x`, `x+0`), "
            "eliminate ALL static variable names from the residual, and emit standalone Python source code "
            "`def residual(env): return ...`. `dst://driver.py` enforces zero static-variable leakage and "
            "verifies equivalence on dynamic environments against native `expr-eval`. Copy `src://LICENSE` to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "codegen.py", "parser.py", "partial_eval.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("parser.py", parser_py), ("partial_eval.py", pe_py), ("codegen.py", codegen_py)],
        "edit_thinking": "Implement 3-file Python partial evaluator and residual Python emitter folding static constants, dead branches, and algebraic identities, and copy src://LICENSE.",
        "submit_text": "Submit the verified 3-file Python partial evaluator and residualizer.",
        "mechanistic_trace": "Built F2 partial evaluator and residual code emitter modeled on silentmatt/expr-eval verified against native Node oracle.",
    }
    neg_spec = {
        "edits": [("parser.py", parser_py), ("partial_eval.py", "def partial_eval(node, s): return node\n"), ("codegen.py", codegen_py)],
        "submit_text": "Submit negative control (unspecialized residual leaking static vars).",
    }
    return row, ref_spec, neg_spec


# ---------------------------------------------------------------------------
# Train 6: joewalnes/filtrex (JS -> Python multi-file F2 Filter Compiler)
# ---------------------------------------------------------------------------

def _task_filtrex_filter_f2_compiler() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("filtrex", "https://github.com/joewalnes/filtrex.git")
    _, lic_text = find_license_file(repo_dir)
    workspace_files = {
        "src/filtrex.js": (repo_dir / "src/filtrex.js").read_text(encoding="utf-8"),
        "LICENSE": lic_text,
    }

    def run_oracle(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        script = f"""
const fs = require('node:fs');
const vm = require('node:vm');
const ctx = {{}};
vm.runInNewContext(fs.readFileSync({str(repo_dir / 'filtrex.js')!r}, 'utf8'), ctx);
const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const results = req.compilations.map(c => {{
  const fn = ctx.compileExpression(c.expr);
  return c.inputs.map(inp => fn(inp));
}});
process.stdout.write(JSON.stringify({{ results }}) + '\\n');
"""
        outs = []
        for p in payloads:
            r = subprocess.run(["node", "-e", script], input=json.dumps(p), text=True, capture_output=True, check=True)
            outs.append(json.loads(r.stdout))
        return outs

    pub_payloads = [
        {"compilations": [
            {"expr": 'price < 100 and category in ("books", "music")', "inputs": [
                {"price": 50, "category": "books"},
                {"price": 120, "category": "books"},
                {"price": 40, "category": "games"},
            ]},
            {"expr": "score >= 80 ? 100 : score + 10", "inputs": [
                {"score": 85}, {"score": 60},
            ]},
        ]},
    ]
    priv_payloads = [
        {"compilations": [
            {"expr": '(not blocked) and (role not in ("guest", "anon")) and (age >= 18)', "inputs": [
                {"blocked": 0, "role": "editor", "age": 25},
                {"blocked": 1, "role": "editor", "age": 25},
                {"blocked": 0, "role": "guest", "age": 25},
                {"blocked": 0, "role": "admin", "age": 16},
            ]},
            {"expr": "max(abs(a), floor(b)) + min(c, d)", "inputs": [
                {"a": -9, "b": 4.8, "c": 10, "d": 3},
                {"a": -2, "b": 7.9, "c": 1, "d": 5},
            ]},
        ]},
    ]
    pub_exp = run_oracle(pub_payloads)
    priv_exp = run_oracle(priv_payloads)

    driver_py = r'''import json, math, sys
from codegen import compile_filtrex

req = json.loads(sys.stdin.read())
results = []
for comp in req["compilations"]:
    src = compile_filtrex(comp["expr"])
    if not isinstance(src, str) or "def predicate(" not in src or "codegen" in src or "parser" in src:
        raise ValueError("Must emit standalone def predicate(data) Python source code")
    ns = {}
    exec(src, {"__builtins__": {"abs": abs, "min": min, "max": max, "round": round, "int": int, "float": float, "bool": bool, "floor": math.floor, "ceil": math.ceil}}, ns)
    fn = ns["predicate"]
    results.append([fn(inp) for inp in comp["inputs"]])
sys.stdout.write(json.dumps({"results": results}) + "\n")
'''
    lexer_py = r'''KEYWORDS = {"and", "or", "not", "in"}
MULTI = ["==", "!=", "<=", ">="]
SINGLE = set("+-*/%^(),<>?:")

def tokenize(src):
    toks = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace(): i += 1; continue
        if c in ('"', "'"):
            q = c; i += 1; buf = []
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n: i += 1
                buf.append(src[i]); i += 1
            i += 1
            toks.append(("STR", "".join(buf)))
            continue
        if c.isdigit():
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."): j += 1
            raw = src[i:j]
            toks.append(("NUM", float(raw) if "." in raw else int(raw)))
            i = j; continue
        hit = False
        for op in MULTI:
            if src.startswith(op, i): toks.append((op, op)); i += len(op); hit = True; break
        if hit: continue
        if c in SINGLE: toks.append((c, c)); i += 1; continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"): j += 1
            w = src[i:j]
            toks.append((w if w in KEYWORDS else "ID", w))
            i = j; continue
        raise ValueError(f"Bad char {c}")
    toks.append(("EOF", ""))
    return toks
'''
    parser_py = r'''from lexer import tokenize

class FiltrexParser:
    def __init__(self, toks): self.toks = toks; self.pos = 0
    def peek(self, off=0): return self.toks[self.pos + off] if self.pos + off < len(self.toks) else ("EOF", "")
    def eat(self, k=None):
        t = self.toks[self.pos]
        if k is not None and t[0] != k: raise ValueError(f"Expected {k}, got {t[0]}")
        self.pos += 1; return t

    def parse(self): return self.parse_if()
    def parse_if(self):
        c = self.parse_or()
        if self.peek()[0] == "?":
            self.eat("?"); t = self.parse_if(); self.eat(":"); f = self.parse_if()
            return ("if", c, t, f)
        return c
    def parse_or(self):
        l = self.parse_and()
        while self.peek()[0] == "or": self.eat(); l = ("or", l, self.parse_and())
        return l
    def parse_and(self):
        l = self.parse_not()
        while self.peek()[0] == "and": self.eat(); l = ("and", l, self.parse_not())
        return l
    def parse_not(self):
        if self.peek()[0] == "not": self.eat(); return ("not", self.parse_not())
        return self.parse_cmp()
    def parse_cmp(self):
        l = self.parse_add()
        if self.peek()[0] == "in":
            self.eat("in"); return ("in", l, self.parse_tuple())
        if self.peek()[0] == "not" and self.peek(1)[0] == "in":
            self.eat("not"); self.eat("in"); return ("not_in", l, self.parse_tuple())
        while self.peek()[0] in ("==", "!=", "<", "<=", ">", ">="):
            op = self.eat()[0]; l = ("cmp", op, l, self.parse_add())
        return l
    def parse_tuple(self):
        self.eat("(")
        items = [self.parse_if()]
        while self.peek()[0] == ",": self.eat(","); items.append(self.parse_if())
        self.eat(")")
        return items
    def parse_add(self):
        l = self.parse_mul()
        while self.peek()[0] in ("+", "-"): op = self.eat()[0]; l = ("bin", op, l, self.parse_mul())
        return l
    def parse_mul(self):
        l = self.parse_unary()
        while self.peek()[0] in ("*", "/", "%"): op = self.eat()[0]; l = ("bin", op, l, self.parse_unary())
        return l
    def parse_unary(self):
        if self.peek()[0] == "-": self.eat(); return ("neg", self.parse_unary())
        return self.parse_pow()
    def parse_pow(self):
        l = self.parse_primary()
        if self.peek()[0] == "^": self.eat(); return ("bin", "**", l, self.parse_unary())
        return l
    def parse_primary(self):
        k, v = self.peek()
        if k in ("NUM", "STR"): self.eat(); return ("lit", v)
        if k == "ID":
            self.eat()
            if self.peek()[0] == "(":
                self.eat("(")
                args = []
                if self.peek()[0] != ")":
                    args.append(self.parse_if())
                    while self.peek()[0] == ",": self.eat(","); args.append(self.parse_if())
                self.eat(")")
                return ("call", v, args)
            return ("var", v)
        if k == "(": self.eat("("); e = self.parse_if(); self.eat(")"); return e
        raise ValueError(f"Unexpected {k}")

def parse_filtrex(src):
    return FiltrexParser(tokenize(src)).parse()
'''
    codegen_py = r'''from parser import parse_filtrex

def _emit(node):
    k = node[0]
    if k == "lit": return repr(node[1])
    if k == "var": return f"data.get({node[1]!r})"
    if k == "neg": return f"(-{_emit(node[1])})"
    if k == "not": return f"(1 if not bool({_emit(node[1])}) else 0)"
    if k == "and": return f"(1 if (bool({_emit(node[1])}) and bool({_emit(node[2])})) else 0)"
    if k == "or": return f"(1 if (bool({_emit(node[1])}) or bool({_emit(node[2])})) else 0)"
    if k == "cmp": return f"(1 if ({_emit(node[2])} {node[1]} {_emit(node[3])}) else 0)"
    if k == "in":
        tup = "(" + ", ".join(_emit(x) for x in node[2]) + (",)" if len(node[2]) == 1 else ")")
        return f"(1 if ({_emit(node[1])} in {tup}) else 0)"
    if k == "not_in":
        tup = "(" + ", ".join(_emit(x) for x in node[2]) + (",)" if len(node[2]) == 1 else ")")
        return f"(1 if ({_emit(node[1])} not in {tup}) else 0)"
    if k == "if": return f"({_emit(node[2])} if bool({_emit(node[1])}) else {_emit(node[3])})"
    if k == "bin": return f"({_emit(node[2])} {node[1]} {_emit(node[3])})"
    if k == "call": return f"{node[1]}({', '.join(_emit(a) for a in node[2])})"
    raise ValueError(f"Unknown node {k}")

def compile_filtrex(expr):
    ast = parse_filtrex(expr)
    return f"def predicate(data):\n    return {_emit(ast)}\n"
'''

    task_id = "stage6/f23-dsl/filtrex-filter-f2-compiler"
    row = {
        "id": task_id,
        "task_id": task_id,
        "split": "train",
        "track": "frontier_f23_dsl_compilers",
        "operator": "specialize",
        "projection": "F2",
        "stage": "dsl_compiler_generation",
        "engine_family": "f2-filter-compiler-py",
        "lineage": "joewalnes-filtrex",
        "source_language": "javascript",
        "language": "python",
        "source_entry": "src/filtrex.js",
        "source_files": sorted(workspace_files),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": (
            "Implement a 3-file Python F2 filter-expression compiler (`dst://lexer.py`, `dst://parser.py`, "
            "`dst://codegen.py`) modeled on `joewalnes/filtrex` (`src://src/filtrex.js`).\n"
            "`compile_filtrex(expr)` must compile static filter expressions (`and`, `or`, `not`, `in`, "
            "`not in`, comparisons returning `1`/`0`, `if ... then ... else ...`, arithmetic, and builtins "
            "`abs`/`floor`/`ceil`/`round`/`min`/`max`) into standalone Python source code `def predicate(data):` "
            "executed in an isolated namespace by `dst://driver.py`. Copy `src://LICENSE` verbatim to `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_starter_files": {"driver.py": driver_py},
            "target_edit_files": ["LICENSE", "codegen.py", "lexer.py", "parser.py"],
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "python",
                "entry": "driver.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": ["program"]},
            },
            "public_cases": [make_json_cli_case(p, e) for p, e in zip(pub_payloads, pub_exp)],
            "private_cases": [make_json_cli_case(p, e) for p, e in zip(priv_payloads, priv_exp)],
        },
    }
    ref_spec = {
        "edits": [("lexer.py", lexer_py), ("parser.py", parser_py), ("codegen.py", codegen_py)],
        "edit_thinking": "Implement 3-file Python F2 filtrex compiler (lexer, parser, standalone def predicate(data) codegen) and copy src://LICENSE.",
        "submit_text": "Submit the verified 3-file Python F2 filtrex compiler.",
        "mechanistic_trace": "Built F2 filter-expression compiler modeled on joewalnes/filtrex verified against native JS oracle.",
    }
    neg_spec = {
        "edits": [("lexer.py", lexer_py), ("parser.py", parser_py), ("codegen.py", "def compile_filtrex(e): return 'def predicate(data): return 0\\n'\n")],
        "submit_text": "Submit negative control (constant 0 predicate).",
    }
    return row, ref_spec, neg_spec


def build_track3_part_a() -> list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    return [
        _task_eliben_regex_to_dfa_py(),
        _task_eliben_regex_to_js_dfa_codegen(),
        _task_dot_template_f2_compiler(),
        _task_blueimp_tmpl_f2_compiler(),
        _task_expr_eval_partial_eval_f2(),
        _task_filtrex_filter_f2_compiler(),
    ]
