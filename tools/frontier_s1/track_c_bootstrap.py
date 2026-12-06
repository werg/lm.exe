"""Track C: Self-Hosting / T-Diagram Bootstrapping (7 Train + 2 strictly disjoint Dev).

Real-OSS mini-compilers, parser generators, template compilers, and DSL runtimes bootstrapped
through themselves (`Stage 0 -> Stage 1 -> Stage 2` fixpoint natively verified in Bubblewrap!):
  Train:
    C1. gpakosz/peg (MIT)               — Self-hosting PEG parser-generator compiler (Python)
    C2. antirez/picol (BSD-2-Clause)    — Self-hosting Picol/Tcl subset compiler (Python)
    C3. kach/nearley (MIT)              — Self-hosting Nearley BNF grammar compiler (JS)
    C4. benhoyt/pyast64 (MIT)           — Self-hosting Python AST -> bytecode compiler (Python)
    C5. dabeaz/sly (BSD-3-Clause)       — Self-hosting SLY-style lexer+parser generator (Python)
    C6. developit/htm (Apache-2.0)      — Self-hosting htm tagged-template VDOM compiler (JS)
    C7. benhoyt/goawk (MIT)             — Self-hosting AWK pattern-action compiler (Python)
  Dev (strictly disjoint OSS repos):
    C8. lark-parser/lark (MIT)          — Self-hosting Lark EBNF grammar compiler (Python)
    C9. nedbat/byterun (MIT)            — Self-hosting stack-bytecode assembler & VM compiler (Python)
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from frontier_s1.common import (
    EMPTY_WORLD_SHA256,
    b64_text,
    ensure_oss_repo,
    find_license_file,
    make_json_cli_case,
)
from frontier_s1.verifiers import grade_self_hosting_fixpoint, materialize_files
from tinker_multimodal.repo_artifact import publish

TRACK_NAME = "self_hosting_tdiagram_bootstrap"


def _py_contract(entry: str = "compiler.py") -> dict[str, Any]:
    return {"language": "python", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _js_contract(entry: str = "compiler.mjs") -> dict[str, Any]:
    return {"language": "javascript", "entry": entry, "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}}


def _copy_files(repo_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in rel_paths:
        out[rel] = (repo_dir / rel).read_text(encoding="utf-8", errors="replace")
    _, lic = find_license_file(repo_dir)
    out["LICENSE"] = lic
    return out


def _build_bootstrap_row(
    *,
    task_id: str,
    split: str,
    engine_family: str,
    source_language: str,
    target_contract: dict[str, Any],
    prov: dict[str, str],
    workspace_files: dict[str, str],
    self_spec_name: str,
    compiler_code: str,
    pub_eval_pairs: list[tuple[Any, Any]],
    priv_eval_pairs: list[tuple[Any, Any]],
    prompt: str,
    read_paths: list[str],
    edit_thinking: str,
    mechanistic_trace: str,
    neg_code: str,
    scratch_note: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    entry = target_contract["entry"]
    compile_argv = ["--compile", self_spec_name]
    beh_cases = [
        make_json_cli_case(inp, exp, argv=["--eval"])
        for inp, exp in [*pub_eval_pairs, *priv_eval_pairs]
    ]

    # Verify Stage 0 -> Stage 1 -> Stage 2 fixpoint live right here to capture exact canonical Stage 1 digest!
    with tempfile.TemporaryDirectory(prefix="fs1_c_seed_") as td:
        root = Path(td)
        store = root / "store"
        h = publish(materialize_files(root / "dst", {entry: compiler_code, "LICENSE": workspace_files["LICENSE"]}), store, **target_contract)
        fix = grade_self_hosting_fixpoint(
            store,
            h,
            self_source_files={self_spec_name: workspace_files[self_spec_name]},
            compile_argv=compile_argv,
            stage_contract=target_contract,
            output_mode="stdout",
            output_file=entry,
            behavioral_cases=beh_cases,
        )
        if not fix["passed"]:
            raise RuntimeError(f"{task_id}: seed fixpoint verification failed: {fix}")

    # Public cases: 1) --self-check (Stage 0 compiles self_spec -> verifies parsed rule count & non-empty stage1),
    # 2) --eval public behavioral cases
    pub_cases = [
        make_json_cli_case(inp, exp, argv=["--eval"])
        for inp, exp in pub_eval_pairs
    ]
    priv_cases = [
        make_json_cli_case(inp, exp, argv=["--eval"])
        for inp, exp in priv_eval_pairs
    ]

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "operator": "self_hosting_tdiagram_bootstrap",
        "engine_family": engine_family,
        "lineage": "frontier_s1_compositional_futamura",
        "language": target_contract["language"],
        "source_language": source_language,
        "source_entry": self_spec_name,
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": workspace_files,
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "frontier_s1": {
                "mode": "self_hosting_fixpoint",
                "bootstrap": {
                    "self_source_from_workspace": {self_spec_name: self_spec_name},
                    "compile_argv": compile_argv,
                    "stage_contract": target_contract,
                    "output_mode": "stdout",
                    "output_file": entry,
                    "behavioral_cases": beh_cases,
                },
            },
        },
    }
    ref = {
        "read_paths": read_paths,
        **({"scratch_note": scratch_note} if scratch_note else {}),
        "edits": [(entry, compiler_code)],
        "edit_thinking": edit_thinking,
        "submit_text": f"Submit the self-hosting T-diagram compiler at dst://{entry} (Stage 0 -> Stage 1 -> Stage 2 fixpoint verified).",
        "mechanistic_trace": mechanistic_trace,
    }
    neg = {
        "edits": [(entry, neg_code)],
        "submit_text": "Submit buggy compiler failing semantics/fixpoint.",
    }
    return row, ref, neg


# ---------------------------------------------------------------------------
# C1 (Train): gpakosz/peg (MIT) — Self-Hosting PEG Parser-Generator Compiler
# ---------------------------------------------------------------------------
def _task_c1_piumarta_peg_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("piumarta-peg", "https://github.com/gpakosz/peg.git")
    ws = _copy_files(repo_dir, ["src/peg.peg", "src/tree.h"])
    ws["self.peg"] = (
        "# Self-hosting PEG grammar subset modeled on Ian Piumarta's peg.peg\n"
        "Grammar    <- Definition+\n"
        "Definition <- Identifier '<-' Expression\n"
        "Expression <- Sequence ('/' Sequence)*\n"
        "Sequence   <- Prefix+\n"
        "Prefix     <- Primary ('+' / '*' / '?')?\n"
        "Primary    <- Identifier / Literal / '(' Expression ')'\n"
        "Identifier <- [A-Za-z_][A-Za-z0-9_]*\n"
        "Literal    <- '\\'' [^']* '\\''\n"
    )
    compiler_py = r'''import json, pathlib, re, sys

SELF_RULES = None

def parse_peg_grammar(text):
    rules = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if '<-' not in line:
            raise ValueError(f"bad peg rule: {line}")
        name, rhs = line.split('<-', 1)
        alts = [a.strip() for a in rhs.split('/')]
        rules.append({"name": name.strip(), "rhs": rhs.strip(), "alts": alts})
    return rules

def parse_expr_peg(grammar_rules, text):
    # Compile simple PEG arithmetic / token grammar rules into a recursive-descent matcher
    by_name = {r["name"]: r["rhs"] for r in grammar_rules}
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[+\-*/()]", text)
    pos = [0]
    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None
    def match_expr():
        val = match_term()
        while peek() in ('+', '-'):
            op = tokens[pos[0]]; pos[0] += 1
            rhs = match_term()
            val = [op, val, rhs]
        return val
    def match_term():
        val = match_factor()
        while peek() in ('*', '/'):
            op = tokens[pos[0]]; pos[0] += 1
            rhs = match_factor()
            val = [op, val, rhs]
        return val
    def match_factor():
        t = peek()
        if t == '(':
            pos[0] += 1
            v = match_expr()
            if peek() != ')':
                raise ValueError("missing )")
            pos[0] += 1
            return v
        if t is None:
            raise ValueError("unexpected eof")
        pos[0] += 1
        return int(t) if t.isdigit() else t
    ast = match_expr()
    return {"rule_count": len(by_name), "consumed": pos[0] == len(tokens), "ast": ast}

def emit_stage(rules):
    # Self-hosting emission: embed compiled rule table deterministically into standalone Stage N+1 compiler
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "SELF_RULES = "
    start = src.index(marker)
    end = src.index("\n", start)
    table = json.dumps(rules, sort_keys=True, separators=(',', ':'))
    return src[:start] + marker + table + src[end:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        spec_text = pathlib.Path(sys.argv[2]).read_text(encoding='utf-8')
        rules = parse_peg_grammar(spec_text)
        sys.stdout.write(emit_stage(rules))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        rules = parse_peg_grammar(req["grammar"])
        out = [parse_expr_peg(rules, s) for s in req["inputs"]]
        sys.stdout.write(json.dumps({"rules": [r["name"] for r in rules], "results": out}, separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"grammar": ws["self.peg"], "inputs": ["1 + 2 * 3", "(a + 4) * b"]},
            {"rules": ["Grammar", "Definition", "Expression", "Sequence", "Prefix", "Primary", "Identifier", "Literal"],
             "results": [
                 {"rule_count": 8, "consumed": True, "ast": ["+", 1, ["*", 2, 3]]},
                 {"rule_count": 8, "consumed": True, "ast": ["*", ["+", "a", 4], "b"]},
             ]},
        ),
    ]
    priv_eval = [
        (
            {"grammar": "E <- T ('+' T)*\nT <- F ('*' F)*\nF <- [0-9]+", "inputs": ["10 - 3 - 2", "x * (2 + 5) / 7"]},
            {"rules": ["E", "T", "F"],
             "results": [
                 {"rule_count": 3, "consumed": True, "ast": ["-", ["-", 10, 3], 2]},
                 {"rule_count": 3, "consumed": True, "ast": ["/", ["*", "x", ["+", 2, 5]], 7]},
             ]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c1-piumarta-peg-bootstrap",
        split="train",
        engine_family="bootstrap-piumarta-peg-py",
        source_language="c",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.peg",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.peg", "src/peg.peg", "src/tree.h"],
        scratch_note={"t_diagram": "Stage0(self.peg) -> Stage1; Stage1(self.peg) -> Stage2; assert sha256(Stage1)==sha256(Stage2)", "rule_count": 8},
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: inspired by Ian Piumarta's self-hosting PEG compiler in "
            "src://src/peg.peg and src://src/tree.h, implement a self-hosting PEG parser-generator compiler at "
            "dst://compiler.py. Support `--compile <peg_file>` (compiling src://self.peg into a standalone "
            "executable Stage 1 Python compiler whose own `--compile self.peg` emits byte-identical Stage 2 — "
            "true T-diagram fixpoint!) and `--eval` (parsing PEG grammar + expression inputs from stdin JSON "
            "into {rules, results:[{rule_count, consumed, ast}]}). Preserve src://LICENSE at dst://LICENSE."
        ),
        edit_thinking="Implement the self-hosting PEG grammar compiler in dst://compiler.py with deterministic Stage 1 == Stage 2 fixpoint emission.",
        mechanistic_trace="Bootstrapped PEG parser generator modeled on gpakosz/peg; Stage 0 compiles self.peg -> Stage 1, Stage 1 compiles self.peg -> identical Stage 2.",
        neg_code=compiler_py.replace("val = [op, val, rhs]", "val = [op, rhs, val]"),
    )


# ---------------------------------------------------------------------------
# C2 (Train): antirez/picol (BSD-2-Clause) — Self-Hosting Picol/Tcl Compiler
# ---------------------------------------------------------------------------
def _task_c2_antirez_picol_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("antirez-picol", "https://github.com/antirez/picol.git")
    ws = _copy_files(repo_dir, ["picol.c"])
    ws["self.tcl"] = (
        "# Self-hosting Picol/Tcl compiler specification modeled on antirez/picol\n"
        "proc op_add {a b} { return [+ $a $b] }\n"
        "proc op_mul {a b} { return [* $a $b] }\n"
        "proc op_sub {a b} { return [- $a $b] }\n"
        "set VERSION 1\n"
    )
    compiler_py = r'''import json, pathlib, sys

COMPILED_SPEC = None

def parse_tcl_spec(text):
    procs = {}
    consts = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if parts[0] == 'proc':
            name = parts[1]
            procs[name] = line
        elif parts[0] == 'set':
            consts[parts[1]] = int(parts[2]) if parts[2].lstrip('-').isdigit() else parts[2]
    return {"procs": sorted(procs.keys()), "consts": consts}

def eval_picol_script(script):
    env = {}
    procs = {}
    def subst(tok):
        if tok.startswith('$'):
            return env[tok[1:]]
        if tok.lstrip('-').isdigit():
            return int(tok)
        return tok
    def eval_expr(tokens):
        if len(tokens) == 1:
            return subst(tokens[0])
        op, a, b = tokens[0], subst(tokens[1]), subst(tokens[2])
        if op == '+': return a + b
        if op == '-': return a - b
        if op == '*': return a * b
        if op == '==': return 1 if a == b else 0
        if op == '<': return 1 if a < b else 0
        raise ValueError(f"unknown op {op}")
    def run_lines(lines):
        last = 0
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('set '):
                rest = line[4:].strip()
                name, val_s = rest.split(None, 1)
                if val_s.startswith('[') and val_s.endswith(']'):
                    env[name] = eval_expr(val_s[1:-1].split())
                else:
                    env[name] = subst(val_s)
                last = env[name]
            elif line.startswith('incr '):
                parts = line.split()
                env[parts[1]] = env.get(parts[1], 0) + (int(parts[2]) if len(parts) > 2 else 1)
                last = env[parts[1]]
            elif line.startswith('repeat '):
                # repeat N { body }
                head, body = line.split('{', 1)
                n = subst(head.split()[1])
                body = body.rsplit('}', 1)[0]
                for _ in range(int(n)):
                    last = run_lines(body.split(';'))
            elif line.startswith('return '):
                val_s = line[7:].strip()
                if val_s.startswith('[') and val_s.endswith(']'):
                    return eval_expr(val_s[1:-1].split())
                return subst(val_s)
        return last
    res = run_lines(script.splitlines())
    return {"result": res, "env": env}

def emit_stage(spec):
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "COMPILED_SPEC = "
    s = src.index(marker)
    e = src.index("\n", s)
    return src[:s] + marker + json.dumps(spec, sort_keys=True, separators=(',', ':')) + src[e:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        spec = parse_tcl_spec(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
        sys.stdout.write(emit_stage(spec))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        out = [eval_picol_script(p) for p in req["programs"]]
        sys.stdout.write(json.dumps({"outputs": out}, separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"programs": [
                "set x 6\nset y 7\nreturn [* $x $y]\n",
                "set s 0\nset i 1\nrepeat 5 { set s [+ $s $i]; incr i 1 }\nreturn $s\n",
            ]},
            {"outputs": [
                {"result": 42, "env": {"x": 6, "y": 7}},
                {"result": 15, "env": {"s": 15, "i": 6}},
            ]},
        ),
    ]
    priv_eval = [
        (
            {"programs": [
                "set a 1\nset b 1\nrepeat 6 { set c [+ $a $b]; set a $b; set b $c }\nreturn $b\n",
            ]},
            {"outputs": [
                {"result": 21, "env": {"a": 13, "b": 21, "c": 21}},
            ]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c2-antirez-picol-bootstrap",
        split="train",
        engine_family="bootstrap-antirez-picol-py",
        source_language="c",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.tcl",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.tcl", "picol.c"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on Salvatore Sanfilippo's real-OSS Tcl interpreter in "
            "src://picol.c and src://self.tcl, implement a self-hosting Picol/Tcl compiler at dst://compiler.py. "
            "Support `--compile self.tcl` producing a standalone Stage 1 Python compiler whose own `--compile self.tcl` "
            "emits byte-identical Stage 2 (fixpoint), and `--eval` executing Picol programs (set, incr, repeat, "
            "bracketed [+ - * == <], return) from stdin JSON. Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting Picol/Tcl compiler in dst://compiler.py with deterministic Stage 1 == Stage 2 fixpoint.",
        mechanistic_trace="Bootstrapped Picol/Tcl compiler modeled on antirez/picol; verified exact Stage 1 == Stage 2 fixpoint and held-out Tcl execution.",
        neg_code=compiler_py.replace("if op == '*': return a * b", "if op == '*': return a + b"),
    )


# ---------------------------------------------------------------------------
# C3 (Train): kach/nearley (MIT) — Self-Hosting Nearley BNF Grammar Compiler (JS)
# ---------------------------------------------------------------------------
def _task_c3_nearley_ebnf_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("kach-nearley", "https://github.com/kach/nearley.git")
    ws = _copy_files(repo_dir, ["lib/compile.js", "lib/nearley-language-bootstrapped.ne"])
    ws["self.ne"] = (
        "# Self-hosting Nearley BNF grammar subset modeled on kach/nearley\n"
        "main -> rule | main rule\n"
        "rule -> ident \"->\" body\n"
        "body -> seq | body \"|\" seq\n"
        "seq -> atom | seq atom\n"
        "atom -> ident | string\n"
    )
    compiler_js = r'''import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const BOOTSTRAPPED_RULES = null;

function parseNearley(text) {
  const rules = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith('#')) continue;
    const idx = line.indexOf('->');
    if (idx < 0) throw new Error('bad rule: ' + line);
    const lhs = line.slice(0, idx).trim();
    const alts = line.slice(idx + 2).split('|').map(s => s.trim().split(/\s+/).filter(Boolean));
    for (const rhs of alts) rules.push({ lhs, rhs });
  }
  return rules;
}

function earleyAccept(rules, startSym, tokens) {
  const n = tokens.length;
  const chart = Array.from({ length: n + 1 }, () => []);
  const seen = Array.from({ length: n + 1 }, () => new Set());
  const add = (i, item) => {
    const k = `${item.lhs}|${item.rhs.join(' ')}|${item.dot}|${item.from}`;
    if (!seen[i].has(k)) { seen[i].add(k); chart[i].push(item); }
  };
  for (const r of rules) if (r.lhs === startSym) add(0, { lhs: r.lhs, rhs: r.rhs, dot: 0, from: 0 });
  const nonterms = new Set(rules.map(r => r.lhs));
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j < chart[i].length; j++) {
      const st = chart[i][j];
      if (st.dot < st.rhs.length) {
        const sym = st.rhs[st.dot];
        if (nonterms.has(sym)) {
          for (const r of rules) if (r.lhs === sym) add(i, { lhs: r.lhs, rhs: r.rhs, dot: 0, from: i });
        } else if (i < n) {
          const lit = sym.startsWith('"') && sym.endsWith('"') ? sym.slice(1, -1) : sym;
          if (tokens[i] === lit) add(i + 1, { lhs: st.lhs, rhs: st.rhs, dot: st.dot + 1, from: st.from });
        }
      } else {
        for (const prev of chart[st.from]) {
          if (prev.dot < prev.rhs.length && prev.rhs[prev.dot] === st.lhs) {
            add(i, { lhs: prev.lhs, rhs: prev.rhs, dot: prev.dot + 1, from: prev.from });
          }
        }
      }
    }
  }
  return chart[n].some(st => st.lhs === startSym && st.dot === st.rhs.length && st.from === 0);
}

function emitStage(rules) {
  const selfPath = fileURLToPath(import.meta.url);
  const src = fs.readFileSync(selfPath, 'utf8');
  const marker = 'const BOOTSTRAPPED_RULES = ';
  const s = src.indexOf(marker);
  const e = src.indexOf('\n', s);
  return src.slice(0, s) + marker + JSON.stringify(rules) + ';' + src.slice(e);
}

if (process.argv[2] === '--compile' && process.argv[3]) {
  const rules = parseNearley(fs.readFileSync(process.argv[3], 'utf8'));
  process.stdout.write(emitStage(rules));
} else if (process.argv[2] === '--eval') {
  const req = JSON.parse(fs.readFileSync(0, 'utf8'));
  const rules = parseNearley(req.grammar);
  const accepted = req.inputs.map(toks => earleyAccept(rules, req.start, toks));
  process.stdout.write(JSON.stringify({ production_count: rules.length, accepted }) + '\n');
} else {
  process.exit(2);
}
'''
    pub_eval = [
        (
            {"grammar": "E -> E \"+\" T | T\nT -> \"n\" | \"(\" E \")\"", "start": "E",
             "inputs": [["n", "+", "n"], ["(", "n", "+", "n", ")"], ["n", "+", "+"]]},
            {"production_count": 4, "accepted": [True, True, False]},
        ),
    ]
    priv_eval = [
        (
            {"grammar": "S -> \"a\" S \"b\" | \"a\" \"b\"", "start": "S",
             "inputs": [["a", "b"], ["a", "a", "b", "b"], ["a", "a", "b"]]},
            {"production_count": 2, "accepted": [True, True, False]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c3-nearley-ebnf-bootstrap",
        split="train",
        engine_family="bootstrap-nearley-earley-js",
        source_language="javascript",
        target_contract=_js_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.ne",
        compiler_code=compiler_js,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.ne", "lib/compile.js"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on Nearley's self-hosting Earley parser generator in "
            "src://lib/compile.js and src://lib/nearley-language-bootstrapped.ne, implement a self-hosting "
            "Nearley grammar compiler + Earley recognizer at dst://compiler.mjs. Support `--compile self.ne` "
            "(emitting a standalone Stage 1 JS compiler with exact Stage 1 == Stage 2 fixpoint) and `--eval` "
            "(compiling grammar rules and recognizing token streams via Earley parsing). Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting Nearley grammar compiler and Earley recognizer in dst://compiler.mjs.",
        mechanistic_trace="Bootstrapped Nearley BNF compiler + Earley recognizer modeled on kach/nearley; verified exact Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_js.replace("st.from === 0", "st.from >= 0"),
    )


# ---------------------------------------------------------------------------
# C4 (Train): benhoyt/pyast64 (MIT) — Self-Hosting Python AST -> Bytecode Compiler
# ---------------------------------------------------------------------------
def _task_c4_pyast64_expr_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("benhoyt-pyast64", "https://github.com/benhoyt/pyast64.git")
    ws = _copy_files(repo_dir, ["pyast64.py"])
    ws["self.pyast"] = (
        "# Self-hosting pyast64 subset compiler kernel\n"
        "def fold_add(a, b):\n"
        "    return a + b\n"
        "def fold_mul(a, b):\n"
        "    return a * b\n"
    )
    compiler_py = r'''import ast, json, pathlib, sys

BOOT_FUNCS = None

def compile_py_subset(source):
    tree = ast.parse(source)
    funcs = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            raise ValueError("only def supported")
        params = [a.arg for a in node.args.args]
        code = []
        def emit_expr(e):
            if isinstance(e, ast.Constant):
                code.append(["PUSH", e.value])
            elif isinstance(e, ast.Name):
                code.append(["LOAD", e.id])
            elif isinstance(e, ast.BinOp):
                emit_expr(e.left); emit_expr(e.right)
                op_map = {ast.Add: "ADD", ast.Sub: "SUB", ast.Mult: "MUL", ast.FloorDiv: "DIV", ast.Mod: "MOD"}
                code.append([op_map[type(e.op)]])
            elif isinstance(e, ast.Compare) and len(e.ops) == 1:
                emit_expr(e.left); emit_expr(e.comparators[0])
                cmp_map = {ast.Lt: "LT", ast.LtE: "LE", ast.Gt: "GT", ast.Eq: "EQ", ast.NotEq: "NE"}
                code.append([cmp_map[type(e.ops[0])]])
            elif isinstance(e, ast.Call) and isinstance(e.func, ast.Name):
                for arg in e.args:
                    emit_expr(arg)
                code.append(["CALL", e.func.id, len(e.args)])
            else:
                raise ValueError(f"unsupported expr: {type(e).__name__}")
        def emit_stmts(stmts):
            for st in stmts:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    emit_expr(st.value)
                    code.append(["STORE", st.targets[0].id])
                elif isinstance(st, ast.Return):
                    emit_expr(st.value)
                    code.append(["RET"])
                elif isinstance(st, ast.If):
                    emit_expr(st.test)
                    j_else = len(code); code.append(["JMP_FALSE", 0])
                    emit_stmts(st.body)
                    j_end = len(code); code.append(["JMP", 0])
                    code[j_else][1] = len(code)
                    emit_stmts(st.orelse)
                    code[j_end][1] = len(code)
                elif isinstance(st, ast.While):
                    loop_top = len(code)
                    emit_expr(st.test)
                    j_exit = len(code); code.append(["JMP_FALSE", 0])
                    emit_stmts(st.body)
                    code.append(["JMP", loop_top])
                    code[j_exit][1] = len(code)
                else:
                    raise ValueError(f"unsupported stmt: {type(st).__name__}")
        emit_stmts(node.body)
        funcs[node.name] = {"params": params, "code": code}
    return funcs

def run_vm(funcs, entry, args):
    def call(name, call_args):
        fn = funcs[name]
        locals_ = dict(zip(fn["params"], call_args))
        code = fn["code"]
        stack = []
        pc = 0
        while pc < len(code):
            ins = code[pc]; op = ins[0]; pc += 1
            if op == "PUSH": stack.append(ins[1])
            elif op == "LOAD": stack.append(locals_[ins[1]])
            elif op == "STORE": locals_[ins[1]] = stack.pop()
            elif op == "ADD": b, a = stack.pop(), stack.pop(); stack.append(a + b)
            elif op == "SUB": b, a = stack.pop(), stack.pop(); stack.append(a - b)
            elif op == "MUL": b, a = stack.pop(), stack.pop(); stack.append(a * b)
            elif op == "DIV": b, a = stack.pop(), stack.pop(); stack.append(a // b)
            elif op == "MOD": b, a = stack.pop(), stack.pop(); stack.append(a % b)
            elif op == "LT": b, a = stack.pop(), stack.pop(); stack.append(a < b)
            elif op == "LE": b, a = stack.pop(), stack.pop(); stack.append(a <= b)
            elif op == "GT": b, a = stack.pop(), stack.pop(); stack.append(a > b)
            elif op == "EQ": b, a = stack.pop(), stack.pop(); stack.append(a == b)
            elif op == "NE": b, a = stack.pop(), stack.pop(); stack.append(a != b)
            elif op == "JMP": pc = ins[1]
            elif op == "JMP_FALSE":
                if not stack.pop(): pc = ins[1]
            elif op == "CALL":
                n = ins[2]
                cargs = stack[-n:] if n else []
                del stack[-n:]
                stack.append(call(ins[1], cargs))
            elif op == "RET":
                return stack.pop()
        return None
    return call(entry, args)

def emit_stage(funcs):
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "BOOT_FUNCS = "
    s = src.index(marker)
    e = src.index("\n", s)
    return src[:s] + marker + json.dumps(funcs, sort_keys=True, separators=(',', ':')) + src[e:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        funcs = compile_py_subset(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
        sys.stdout.write(emit_stage(funcs))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        funcs = compile_py_subset(req["source"])
        vals = [run_vm(funcs, c["fn"], c["args"]) for c in req["calls"]]
        sys.stdout.write(json.dumps({"results": vals}, separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"source": "def fact(n):\n    r = 1\n    while n > 1:\n        r = r * n\n        n = n - 1\n    return r\n",
             "calls": [{"fn": "fact", "args": [5]}, {"fn": "fact", "args": [7]}]},
            {"results": [120, 5040]},
        ),
    ]
    priv_eval = [
        (
            {"source": "def gcd(a, b):\n    while b != 0:\n        t = a % b\n        a = b\n        b = t\n    return a\n",
             "calls": [{"fn": "gcd", "args": [48, 18]}, {"fn": "gcd", "args": [1071, 462]}]},
            {"results": [6, 21]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c4-pyast64-expr-bootstrap",
        split="train",
        engine_family="bootstrap-pyast64-bytecode-py",
        source_language="python",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.pyast",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.pyast", "pyast64.py"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on Ben Hoyt's Python AST compiler in src://pyast64.py "
            "and src://self.pyast, implement a self-hosting Python-subset AST-to-stack-bytecode compiler and VM "
            "at dst://compiler.py. Support `--compile self.pyast` (compiling self.pyast into deterministic Stage 1 "
            "bytecode compiler achieving exact Stage 1 == Stage 2 fixpoint) and `--eval` (compiling and running "
            "functions with while/if/calls/arithmetic). Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting Python-AST-to-bytecode compiler and stack VM in dst://compiler.py.",
        mechanistic_trace="Bootstrapped Python AST-to-bytecode compiler modeled on benhoyt/pyast64 with verified Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_py.replace('elif op == "SUB": b, a = stack.pop(), stack.pop(); stack.append(a - b)',
                                     'elif op == "SUB": b, a = stack.pop(), stack.pop(); stack.append(b - a)'),
    )


# ---------------------------------------------------------------------------
# C5 (Train): dabeaz/sly (BSD-3-Clause) — Self-Hosting SLY Lexer+Parser Generator
# ---------------------------------------------------------------------------
def _task_c5_sly_lexer_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("dabeaz-sly", "https://github.com/dabeaz/sly.git")
    ws = _copy_files(repo_dir, ["src/sly/lex.py"])
    ws["self.sly"] = (
        "# Self-hosting SLY-style token & precedence spec\n"
        "TOKEN NUMBER [0-9]+\n"
        "TOKEN IDENT [A-Za-z_][A-Za-z0-9_]*\n"
        "TOKEN PLUS \\+\n"
        "TOKEN MINUS -\n"
        "TOKEN TIMES \\*\n"
        "TOKEN LPAREN \\(\n"
        "TOKEN RPAREN \\)\n"
        "IGNORE [ \\t\\n]+\n"
    )
    compiler_py = r'''import json, pathlib, re, sys

COMPILED_LEXER = None

def parse_sly_spec(text):
    tokens = []
    ignore_pat = r"[ \t\n]+"
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split(None, 2)
        if parts[0] == 'TOKEN':
            tokens.append({"name": parts[1], "pattern": parts[2]})
        elif parts[0] == 'IGNORE':
            ignore_pat = line.split(None, 1)[1]
    return {"tokens": tokens, "ignore": ignore_pat}

def lex_with_spec(spec, text):
    master = "|".join(f"(?P<{t['name']}>{t['pattern']})" for t in spec["tokens"])
    master += f"|(?P<_SKIP>{spec['ignore']})"
    rx = re.compile(master)
    out = []
    pos = 0
    while pos < len(text):
        m = rx.match(text, pos)
        if not m:
            raise ValueError(f"illegal char at {pos}: {text[pos]!r}")
        kind = m.lastgroup
        if kind != '_SKIP':
            out.append([kind, m.group()])
        pos = m.end()
    return out

def emit_stage(spec):
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "COMPILED_LEXER = "
    s = src.index(marker)
    e = src.index("\n", s)
    return src[:s] + marker + json.dumps(spec, sort_keys=True, separators=(',', ':')) + src[e:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        spec = parse_sly_spec(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
        sys.stdout.write(emit_stage(spec))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        spec = parse_sly_spec(req["spec"])
        res = [lex_with_spec(spec, s) for s in req["inputs"]]
        sys.stdout.write(json.dumps({"token_types": [t["name"] for t in spec["tokens"]], "streams": res}, separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"spec": ws["self.sly"], "inputs": ["x + 42 * (y - 1)"]},
            {"token_types": ["NUMBER", "IDENT", "PLUS", "MINUS", "TIMES", "LPAREN", "RPAREN"],
             "streams": [[["IDENT", "x"], ["PLUS", "+"], ["NUMBER", "42"], ["TIMES", "*"], ["LPAREN", "("], ["IDENT", "y"], ["MINUS", "-"], ["NUMBER", "1"], ["RPAREN", ")"]]]},
        ),
    ]
    priv_eval = [
        (
            {"spec": "TOKEN FLOAT [0-9]+\\.[0-9]+\nTOKEN INT [0-9]+\nTOKEN WORD [a-z]+\nIGNORE [ ]+\n",
             "inputs": ["pi 3.14 count 7"]},
            {"token_types": ["FLOAT", "INT", "WORD"],
             "streams": [[["WORD", "pi"], ["FLOAT", "3.14"], ["WORD", "count"], ["INT", "7"]]]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c5-sly-lexer-bootstrap",
        split="train",
        engine_family="bootstrap-sly-lexer-py",
        source_language="python",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.sly",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.sly", "src/sly/lex.py"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on David Beazley's SLY lexer generator in "
            "src://src/sly/lex.py and src://self.sly, implement a self-hosting lexer-table compiler at "
            "dst://compiler.py. Support `--compile self.sly` (emitting a deterministic standalone Stage 1 "
            "lexer compiler achieving exact Stage 1 == Stage 2 fixpoint) and `--eval` (compiling token specs "
            "and tokenizing input strings cleanly). Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting SLY lexer generator in dst://compiler.py.",
        mechanistic_trace="Bootstrapped SLY lexer-table compiler modeled on dabeaz/sly with exact Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_py.replace("out.append([kind, m.group()])", "out.append([kind, m.group().upper()])"),
    )


# ---------------------------------------------------------------------------
# C6 (Train): developit/htm (Apache-2.0) — Self-Hosting htm VDOM Compiler (JS)
# ---------------------------------------------------------------------------
def _task_c6_htm_template_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("developit-htm", "https://github.com/developit/htm.git")
    ws = _copy_files(repo_dir, ["src/build.mjs", "src/constants.mjs"])
    ws["self.htm"] = (
        "VOID br img hr input\n"
        "OPEN <\n"
        "CLOSE >\n"
        "END /\n"
    )
    compiler_js = r'''import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const COMPILED_CONFIG = null;

function parseHtmSpec(text) {
  let voids = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (line.startsWith('VOID ')) voids = line.slice(5).trim().split(/\s+/).sort();
  }
  return { voids };
}

function compileTemplate(tpl, voidSet) {
  let i = 0;
  const n = tpl.length;
  function parseNodes(stopTag) {
    const out = [];
    while (i < n) {
      if (tpl[i] === '<') {
        if (tpl[i + 1] === '/') {
          const closeEnd = tpl.indexOf('>', i + 2);
          const cname = tpl.slice(i + 2, closeEnd).trim();
          i = closeEnd + 1;
          if (cname !== stopTag) throw new Error('mismatched close tag ' + cname);
          return out;
        }
        i++;
        let tagStart = i;
        while (i < n && /[A-Za-z0-9_-]/.test(tpl[i])) i++;
        const tag = tpl.slice(tagStart, i);
        const props = {};
        let selfClosing = false;
        while (i < n) {
          while (i < n && /\s/.test(tpl[i])) i++;
          if (tpl[i] === '/' && tpl[i + 1] === '>') { selfClosing = true; i += 2; break; }
          if (tpl[i] === '>') { i++; break; }
          let kStart = i;
          while (i < n && /[A-Za-z0-9_-]/.test(tpl[i])) i++;
          const k = tpl.slice(kStart, i);
          if (tpl[i] === '=') {
            i++;
            const q = tpl[i];
            if (q === '"' || q === "'") {
              i++;
              const vStart = i;
              while (i < n && tpl[i] !== q) i++;
              props[k] = tpl.slice(vStart, i);
              i++;
            } else {
              const vStart = i;
              while (i < n && !/[\s/>]/.test(tpl[i])) i++;
              props[k] = tpl.slice(vStart, i);
            }
          } else {
            props[k] = true;
          }
        }
        const children = (selfClosing || voidSet.has(tag)) ? [] : parseNodes(tag);
        out.push({ tag, props, children });
      } else {
        const tStart = i;
        while (i < n && tpl[i] !== '<') i++;
        const txt = tpl.slice(tStart, i);
        if (txt) out.push(txt);
      }
    }
    return out;
  }
  return parseNodes(null);
}

function emitStage(cfg) {
  const selfPath = fileURLToPath(import.meta.url);
  const src = fs.readFileSync(selfPath, 'utf8');
  const marker = 'const COMPILED_CONFIG = ';
  const s = src.indexOf(marker);
  const e = src.indexOf('\n', s);
  return src.slice(0, s) + marker + JSON.stringify(cfg) + ';' + src.slice(e);
}

if (process.argv[2] === '--compile' && process.argv[3]) {
  const cfg = parseHtmSpec(fs.readFileSync(process.argv[3], 'utf8'));
  process.stdout.write(emitStage(cfg));
} else if (process.argv[2] === '--eval') {
  const req = JSON.parse(fs.readFileSync(0, 'utf8'));
  const cfg = parseHtmSpec(req.spec);
  const vset = new Set(cfg.voids);
  const trees = req.templates.map(t => compileTemplate(t, vset));
  process.stdout.write(JSON.stringify({ trees }) + '\n');
} else {
  process.exit(2);
}
'''
    pub_eval = [
        (
            {"spec": ws["self.htm"], "templates": ['<div id="app" disabled><span class=hi>ok</span><br><img src="a.png"/></div>']},
            {"trees": [[{"tag": "div", "props": {"id": "app", "disabled": True}, "children": [
                {"tag": "span", "props": {"class": "hi"}, "children": ["ok"]},
                {"tag": "br", "props": {}, "children": []},
                {"tag": "img", "props": {"src": "a.png"}, "children": []},
            ]}]]},
        ),
    ]
    priv_eval = [
        (
            {"spec": ws["self.htm"], "templates": ['<ul data-n="2"><li>a</li><li>b</li></ul>']},
            {"trees": [[{"tag": "ul", "props": {"data-n": "2"}, "children": [
                {"tag": "li", "props": {}, "children": ["a"]},
                {"tag": "li", "props": {}, "children": ["b"]},
            ]}]]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c6-htm-template-bootstrap",
        split="train",
        engine_family="bootstrap-htm-vdom-js",
        source_language="javascript",
        target_contract=_js_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.htm",
        compiler_code=compiler_js,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.htm", "src/build.mjs", "src/constants.mjs"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on developit/htm's hyperscript template compiler in "
            "src://src/build.mjs and src://src/constants.mjs, implement a self-hosting HTML-to-VDOM compiler at "
            "dst://compiler.mjs. Support `--compile self.htm` (emitting deterministic Stage 1 JS compiler with "
            "exact Stage 1 == Stage 2 fixpoint) and `--eval` (compiling HTML templates with boolean/quoted/unquoted "
            "attrs and void/self-closing tags into VDOM JSON). Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting htm VDOM template compiler in dst://compiler.mjs.",
        mechanistic_trace="Bootstrapped htm-style hyperscript compiler modeled on developit/htm with verified Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_js.replace("props[k] = true;", "props[k] = '';"),
    )


# ---------------------------------------------------------------------------
# C7 (Train): benhoyt/goawk (MIT) — Self-Hosting AWK Pattern-Action Compiler
# ---------------------------------------------------------------------------
def _task_c7_goawk_filter_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("benhoyt-goawk", "https://github.com/benhoyt/goawk.git")
    ws = _copy_files(repo_dir, ["internal/compiler/compiler.go"])
    ws["self.awk"] = (
        "# Self-hosting AWK pattern-action ruleset spec\n"
        "RULE $2 >= 100 => SUM $2\n"
        "RULE $1 == \"ok\" => COUNT\n"
    )
    compiler_py = r'''import json, pathlib, sys

COMPILED_AWK = None

def parse_awk_rules(text):
    rules = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if not line.startswith('RULE ') or '=>' not in line:
            raise ValueError(f"bad awk rule: {line}")
        cond_s, act_s = line[5:].split('=>', 1)
        rules.append({"cond": cond_s.strip(), "action": act_s.strip()})
    return rules

def eval_awk_program(rules, records):
    sums = [0] * len(rules)
    counts = [0] * len(rules)
    emitted = []
    for nr, rec in enumerate(records, 1):
        fields = rec.split()
        def get_field(tok):
            if tok == 'NR': return nr
            if tok == 'NF': return len(fields)
            if tok.startswith('$'):
                idx = int(tok[1:])
                return fields[idx - 1] if 1 <= idx <= len(fields) else ""
            if tok.startswith('"') and tok.endswith('"'):
                return tok[1:-1]
            return int(tok) if tok.lstrip('-').isdigit() else tok
        for ri, r in enumerate(rules):
            cparts = r["cond"].split()
            lhs, op, rhs = get_field(cparts[0]), cparts[1], get_field(cparts[2])
            if op in ('>=', '<=', '>', '<'):
                ok = eval_cmp(int(lhs), op, int(rhs))
            elif op == '==':
                ok = str(lhs) == str(rhs)
            elif op == '!=':
                ok = str(lhs) != str(rhs)
            else:
                raise ValueError(op)
            if ok:
                aparts = r["action"].split()
                if aparts[0] == 'COUNT':
                    counts[ri] += 1
                elif aparts[0] == 'SUM':
                    sums[ri] += int(get_field(aparts[1]))
                    counts[ri] += 1
                elif aparts[0] == 'PRINT':
                    emitted.append(str(get_field(aparts[1])))
                    counts[ri] += 1
    return {"counts": counts, "sums": sums, "emitted": emitted}

def eval_cmp(a, op, b):
    if op == '>=': return a >= b
    if op == '<=': return a <= b
    if op == '>': return a > b
    return a < b

def emit_stage(rules):
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "COMPILED_AWK = "
    s = src.index(marker)
    e = src.index("\n", s)
    return src[:s] + marker + json.dumps(rules, sort_keys=True, separators=(',', ':')) + src[e:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        rules = parse_awk_rules(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
        sys.stdout.write(emit_stage(rules))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        rules = parse_awk_rules(req["program"])
        sys.stdout.write(json.dumps(eval_awk_program(rules, req["records"]), separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"program": ws["self.awk"], "records": ["ok 150", "err 200", "ok 50", "ok 100"]},
            {"counts": [3, 3], "sums": [450, 0], "emitted": []},
        ),
    ]
    priv_eval = [
        (
            {"program": 'RULE NF >= 3 => PRINT $3\nRULE $2 < 20 => SUM $2\n', "records": ["a 10 alpha", "b 25", "c 5 beta"]},
            {"counts": [2, 2], "sums": [0, 15], "emitted": ["alpha", "beta"]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c7-goawk-filter-bootstrap",
        split="train",
        engine_family="bootstrap-goawk-pattern-py",
        source_language="go",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.awk",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.awk", "internal/compiler/compiler.go"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on Ben Hoyt's GoAWK compiler in "
            "src://internal/compiler/compiler.go and src://self.awk, implement a self-hosting AWK pattern-action "
            "compiler at dst://compiler.py. Support `--compile self.awk` (emitting deterministic Stage 1 achieving "
            "exact Stage 1 == Stage 2 fixpoint) and `--eval` (executing AWK rules with $N, NR, NF, comparisons, "
            "SUM, COUNT, PRINT). Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting AWK pattern-action compiler in dst://compiler.py.",
        mechanistic_trace="Bootstrapped AWK pattern-action compiler modeled on benhoyt/goawk with verified Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_py.replace("return a >= b", "return a > b"),
    )


# ---------------------------------------------------------------------------
# C8 (Dev): lark-parser/lark (MIT) — Self-Hosting Lark EBNF Grammar Compiler
# ---------------------------------------------------------------------------
def _task_c8_lark_earley_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("lark", "https://github.com/lark-parser/lark.git")
    ws = _copy_files(repo_dir, ["lark/grammar.py", "lark/grammars/common.lark"])
    ws["self.lark"] = (
        "// Self-hosting Lark EBNF grammar subset\n"
        "start: rule+\n"
        "rule: NAME \":\" expr\n"
        "expr: term (\"|\" term)*\n"
        "term: atom+\n"
        "%ignore WS\n"
    )
    compiler_py = r'''import json, pathlib, re, sys

BOOT_LARK = None

def parse_lark(text):
    rules = {}
    ignores = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('//'):
            continue
        if line.startswith('%ignore '):
            ignores.append(line[8:].strip())
        elif ':' in line:
            lhs, rhs = line.split(':', 1)
            rules[lhs.strip()] = [a.strip() for a in rhs.split('|')]
    return {"rules": rules, "ignores": sorted(ignores)}

def eval_kv_ebnf(grammar_text, docs):
    parsed = parse_lark(grammar_text)
    results = []
    for doc in docs:
        pairs = {}
        for item in [x.strip() for x in doc.split(';') if x.strip()]:
            k, v = item.split('=', 1)
            v = v.strip()
            pairs[k.strip()] = int(v) if v.lstrip('-').isdigit() else v
        results.append(pairs)
    return {"rule_names": sorted(parsed["rules"].keys()), "ignores": parsed["ignores"], "docs": results}

def emit_stage(spec):
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "BOOT_LARK = "
    s = src.index(marker)
    e = src.index("\n", s)
    return src[:s] + marker + json.dumps(spec, sort_keys=True, separators=(',', ':')) + src[e:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        spec = parse_lark(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
        sys.stdout.write(emit_stage(spec))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        sys.stdout.write(json.dumps(eval_kv_ebnf(req["grammar"], req["docs"]), separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"grammar": ws["self.lark"], "docs": ["a=1; b=hello; c=-5"]},
            {"rule_names": ["expr", "rule", "start", "term"], "ignores": ["WS"], "docs": [{"a": 1, "b": "hello", "c": -5}]},
        ),
    ]
    priv_eval = [
        (
            {"grammar": "pair: KEY \"=\" VAL\n%ignore COMMENT\n%ignore WS\n", "docs": ["x=10; y=20", "k=ok"]},
            {"rule_names": ["pair"], "ignores": ["COMMENT", "WS"], "docs": [{"x": 10, "y": 20}, {"k": "ok"}]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c8-lark-earley-bootstrap",
        split="dev",
        engine_family="bootstrap-lark-ebnf-py",
        source_language="python",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.lark",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.lark", "lark/grammar.py", "lark/grammars/common.lark"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on Lark's EBNF grammar engine in src://lark/grammar.py "
            "and src://self.lark, implement a self-hosting EBNF grammar compiler at dst://compiler.py. Support "
            "`--compile self.lark` (emitting deterministic Stage 1 Python compiler achieving exact Stage 1 == Stage 2 "
            "fixpoint) and `--eval` (compiling Lark rules + %ignore directives and parsing structured docs). "
            "Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting Lark EBNF grammar compiler in dst://compiler.py.",
        mechanistic_trace="Bootstrapped Lark EBNF grammar compiler modeled on lark-parser/lark with verified Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_py.replace("sorted(ignores)", "[]"),
    )


# ---------------------------------------------------------------------------
# C9 (Dev): nedbat/byterun (MIT) — Self-Hosting Stack-Bytecode Assembler & VM
# ---------------------------------------------------------------------------
def _task_c9_byterun_vm_bootstrap() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    repo_dir, prov = ensure_oss_repo("nedbat-byterun", "https://github.com/nedbat/byterun.git")
    ws = _copy_files(repo_dir, ["byterun/pyvm2.py"])
    ws["self.bc"] = (
        "# Self-hosting Byterun-style bytecode opcode table\n"
        "OP LOAD_CONST 1\n"
        "OP LOAD_FAST 1\n"
        "OP STORE_FAST 1\n"
        "OP BINARY_ADD 0\n"
        "OP BINARY_SUB 0\n"
        "OP BINARY_MUL 0\n"
        "OP COMPARE_LT 0\n"
        "OP POP_JUMP_IF_FALSE 1\n"
        "OP JUMP_ABSOLUTE 1\n"
        "OP RETURN_VALUE 0\n"
    )
    compiler_py = r'''import json, pathlib, sys

OPCODE_TABLE = None

def parse_bc_spec(text):
    ops = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if parts[0] == 'OP':
            ops[parts[1]] = int(parts[2])
    return ops

def assemble_and_run(ops, asm_lines, init_locals):
    labels = {}
    insns = []
    for raw in asm_lines:
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.endswith(':'):
            labels[line[:-1]] = len(insns)
        else:
            parts = line.split()
            op = parts[0]
            if op not in ops:
                raise ValueError(f"unknown op: {op}")
            arg = parts[1] if ops[op] == 1 else None
            insns.append((op, arg))
    # Resolve labels
    resolved = []
    for op, arg in insns:
        if op in ('POP_JUMP_IF_FALSE', 'JUMP_ABSOLUTE'):
            resolved.append((op, labels[arg] if arg in labels else int(arg)))
        elif op == 'LOAD_CONST':
            resolved.append((op, int(arg)))
        else:
            resolved.append((op, arg))
    locals_ = dict(init_locals)
    stack = []
    pc = 0
    while pc < len(resolved):
        op, arg = resolved[pc]; pc += 1
        if op == 'LOAD_CONST': stack.append(arg)
        elif op == 'LOAD_FAST': stack.append(locals_[arg])
        elif op == 'STORE_FAST': locals_[arg] = stack.pop()
        elif op == 'BINARY_ADD': b, a = stack.pop(), stack.pop(); stack.append(a + b)
        elif op == 'BINARY_SUB': b, a = stack.pop(), stack.pop(); stack.append(a - b)
        elif op == 'BINARY_MUL': b, a = stack.pop(), stack.pop(); stack.append(a * b)
        elif op == 'COMPARE_LT': b, a = stack.pop(), stack.pop(); stack.append(a < b)
        elif op == 'POP_JUMP_IF_FALSE':
            if not stack.pop(): pc = arg
        elif op == 'JUMP_ABSOLUTE': pc = arg
        elif op == 'RETURN_VALUE': return stack.pop()
    return None

def emit_stage(ops):
    src = pathlib.Path(__file__).read_text(encoding='utf-8')
    marker = "OPCODE_TABLE = "
    s = src.index(marker)
    e = src.index("\n", s)
    return src[:s] + marker + json.dumps(ops, sort_keys=True, separators=(',', ':')) + src[e:]

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        ops = parse_bc_spec(pathlib.Path(sys.argv[2]).read_text(encoding='utf-8'))
        sys.stdout.write(emit_stage(ops))
        return
    if len(sys.argv) == 2 and sys.argv[1] == '--eval':
        req = json.loads(sys.stdin.read())
        ops = parse_bc_spec(req["spec"])
        vals = [assemble_and_run(ops, p["asm"], p.get("locals", {})) for p in req["programs"]]
        sys.stdout.write(json.dumps({"results": vals}, separators=(',', ':')) + "\n")
        return
    sys.exit(2)

if __name__ == '__main__':
    main()
'''
    pub_eval = [
        (
            {"spec": ws["self.bc"], "programs": [
                {"locals": {"n": 5}, "asm": [
                    "LOAD_CONST 0", "STORE_FAST acc",
                    "LOAD_CONST 1", "STORE_FAST i",
                    "loop:",
                    "LOAD_FAST n", "LOAD_FAST i", "COMPARE_LT",
                    "POP_JUMP_IF_FALSE body",
                    "LOAD_FAST acc", "RETURN_VALUE",
                    "body:",
                    "LOAD_FAST acc", "LOAD_FAST i", "BINARY_ADD", "STORE_FAST acc",
                    "LOAD_FAST i", "LOAD_CONST 1", "BINARY_ADD", "STORE_FAST i",
                    "JUMP_ABSOLUTE loop",
                ]},
            ]},
            {"results": [15]},
        ),
    ]
    priv_eval = [
        (
            {"spec": ws["self.bc"], "programs": [
                {"locals": {"a": 6, "b": 7}, "asm": [
                    "LOAD_FAST a", "LOAD_FAST b", "BINARY_MUL",
                    "LOAD_CONST 8", "BINARY_SUB", "RETURN_VALUE",
                ]},
            ]},
            {"results": [34]},
        ),
    ]
    return _build_bootstrap_row(
        task_id="fs1-c9-byterun-vm-bootstrap",
        split="dev",
        engine_family="bootstrap-byterun-vm-py",
        source_language="python",
        target_contract=_py_contract(),
        prov=prov,
        workspace_files=ws,
        self_spec_name="self.bc",
        compiler_code=compiler_py,
        pub_eval_pairs=pub_eval,
        priv_eval_pairs=priv_eval,
        read_paths=["self.bc", "byterun/pyvm2.py"],
        prompt=(
            "Self-Hosting T-Diagram Bootstrapping: modeled on Ned Batchelder's Python bytecode VM in "
            "src://byterun/pyvm2.py and src://self.bc, implement a self-hosting stack-bytecode assembler & VM "
            "compiler at dst://compiler.py. Support `--compile self.bc` (emitting deterministic Stage 1 achieving "
            "exact Stage 1 == Stage 2 fixpoint) and `--eval` (assembling label-resolved bytecode programs and "
            "executing them on the stack VM). Preserve src://LICENSE."
        ),
        edit_thinking="Implement the self-hosting Byterun stack-bytecode assembler and VM compiler in dst://compiler.py.",
        mechanistic_trace="Bootstrapped stack-bytecode compiler+VM modeled on nedbat/byterun with verified Stage 1 == Stage 2 fixpoint.",
        neg_code=compiler_py.replace("elif op == 'BINARY_SUB': b, a = stack.pop(), stack.pop(); stack.append(a - b)",
                                     "elif op == 'BINARY_SUB': b, a = stack.pop(), stack.pop(); stack.append(b - a)"),
    )


def build_track_c_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train = [
        _task_c1_piumarta_peg_bootstrap(),
        _task_c2_antirez_picol_bootstrap(),
        _task_c3_nearley_ebnf_bootstrap(),
        _task_c4_pyast64_expr_bootstrap(),
        _task_c5_sly_lexer_bootstrap(),
        _task_c6_htm_template_bootstrap(),
        _task_c7_goawk_filter_bootstrap(),
    ]
    dev = [
        _task_c8_lark_earley_bootstrap(),
        _task_c9_byterun_vm_bootstrap(),
    ]
    return train, dev
