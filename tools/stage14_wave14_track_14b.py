"""Track 14B — 7 Real-World OSS Interpreter F2/F3 Specialization Tasks
(`5` train / `2` dev -> `vloop_train.jsonl`, `vloop_dev.jsonl`, `TransformRepoEnv`).

Real OSS interpreters/evaluators where the model builds a genuine partial evaluator /
compiler (`F2: mix(int, p)` emitting standalone specialized code or residual IR, or
`F3: mix(mix, int)` compiler generator) verified natively on UNSEEN held-out guest programs!

7 Unique Pinned-SHA Real OSS Interpreter/Evaluator Repos (5 train / 2 dev):
  14B-01 (train, Python, F2, MIT):        `nadirizr/json-logic-py`     — JSONLogic F2 rule->Python compiler + constant folding
  14B-02 (train, Go,     F2, MIT):        `casbin/govaluate`           — Infix predicate F2 partial evaluator + dead-branch elim
  14B-03 (train, Python, F2, MIT):        `fengari-lua/fengari`        — Lua-subset AST F2 compiler emitting standalone Python
  14B-04 (train, Rust,   F2, Apache-2.0): `sqlparser-rs/sqlparser-rs`  — SQL WHERE/SELECT F2 specializer + predicate simplification
  14B-05 (train, Python, F3, MIT):        `micropython/micropython`    — Stack bytecode VM F3 compiler-generator (unrolled codegen)
  14B-06 (dev,   Python, F2, Apache-2.0): `apache/datafusion`          — Relational query plan F2 compiler + pushdown/fold
  14B-07 (dev,   Go,     F3, Apache-2.0): `risor-io/risor`             — Embedded script VM F3 compiler-generator + static env binding
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage14_wave14_common import (
    LINEAGE,
    TRACK14B_NAME,
    contract_go,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    write_artifact_tar_gz,
)
from tinker_multimodal.multi_env import classify_interactive_env


# =============================================================================
# 14B-01 (train, Python, F2, MIT): nadirizr/json-logic-py
# =============================================================================
def _spec_14b_01_jsonlogic_f2_py() -> dict[str, Any]:
    interp_py = r'''"""Reference JSONLogic Interpreter (grounded in nadirizr/json-logic-py).
Supported operators:
  - {"var": "path.to.key"} or {"var": ["path", default]}
  - arithmetic: "+", "-", "*", "/", "%" (binary or n-ary for +, *)
  - comparisons: "==", "!=", "<", "<=", ">", ">="
  - boolean: "and", "or", "!"
  - conditional: "if": [cond, then_expr, else_expr]
Your F2 compiler (`dst://main.py`) must read JSON stdin:
  {"rule": <jsonlogic>, "static": {<static_vars>}, "records": [<dynamic_data>, ...]}
1. Partially evaluate `rule` with `static` bindings (constant folding arithmetic/comparisons/boolean/if).
2. Emit a standalone Python expression string `code` referencing ONLY `d` (the dynamic record) — NO calls to `eval_rule` or interpreter helpers!
3. Evaluate the compiled expression `eval("lambda d: " + code)` on each record in `records`.
4. Output JSON: {"folded_const": <bool whether emitted code has no "d.get" / no dynamic var lookup>, "results": [<val>, ...]}.
"""
def get_var(data, path, default=None):
    cur = data
    for part in str(path).split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur
'''
    starter_py = r'''import json
import sys

def compile_rule(rule, static_env):
    return "None"

def main() -> None:
    _ = json.loads(sys.stdin.read())
    print(json.dumps({"folded_const": False, "results": []}))

if __name__ == "__main__":
    main()
'''
    gold_py = r'''import json
import sys
from typing import Any


def _lookup(env: dict[str, Any], path: str) -> tuple[bool, Any]:
    cur: Any = env
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _dyn_expr(path: str, default: Any) -> str:
    parts = path.split(".")
    cur = "d"
    for p in parts:
        cur = f"({cur}.get({p!r}) if isinstance({cur}, dict) else None)"
    if default is None:
        return cur
    return f"(lambda _v: {default!r} if _v is None else _v)({cur})"


def pe_compile(rule: Any, static_env: dict[str, Any]) -> tuple[bool, Any, str]:
    """Return (is_static, static_val, python_expr_code)."""
    if not isinstance(rule, dict) or len(rule) != 1:
        return True, rule, repr(rule)

    op, args = next(iter(rule.items()))
    if not isinstance(args, list):
        args = [args]

    if op == "var":
        path = str(args[0])
        default = args[1] if len(args) > 1 else None
        found, val = _lookup(static_env, path)
        if found:
            return True, val, repr(val)
        return False, None, _dyn_expr(path, default)

    if op == "!":
        s, v, c = pe_compile(args[0], static_env)
        if s:
            r = not bool(v)
            return True, r, repr(r)
        return False, None, f"(not bool({c}))"

    if op == "if":
        sc, vc, cc = pe_compile(args[0], static_env)
        if sc:
            branch = args[1] if vc else (args[2] if len(args) > 2 else None)
            return pe_compile(branch, static_env)
        st, vt, ct = pe_compile(args[1], static_env)
        se, ve, ce = pe_compile(args[2] if len(args) > 2 else None, static_env)
        return False, None, f"({ct} if {cc} else {ce})"

    if op in ("and", "or"):
        compiled = [pe_compile(a, static_env) for a in args]
        if op == "and":
            rem = []
            for s, v, c in compiled:
                if s:
                    if not v:
                        return True, False, "False"
                else:
                    rem.append(c)
            if not rem:
                return True, True, "True"
            return False, None, "(" + " and ".join(f"bool({x})" for x in rem) + ")"
        else:
            rem = []
            for s, v, c in compiled:
                if s:
                    if v:
                        return True, True, "True"
                else:
                    rem.append(c)
            if not rem:
                return True, False, "False"
            return False, None, "(" + " or ".join(f"bool({x})" for x in rem) + ")"

    compiled = [pe_compile(a, static_env) for a in args]
    all_static = all(x[0] for x in compiled)
    vals = [x[1] for x in compiled]
    codes = [x[2] for x in compiled]

    if op == "+":
        if all_static:
            r = sum(vals)
            return True, r, repr(r)
        return False, None, "(" + " + ".join(codes) + ")"
    if op == "*":
        if all_static:
            r = 1
            for v in vals:
                r *= v
            return True, r, repr(r)
        return False, None, "(" + " * ".join(codes) + ")"
    if op == "-":
        if all_static:
            r = -vals[0] if len(vals) == 1 else vals[0] - vals[1]
            return True, r, repr(r)
        return False, None, (f"(-{codes[0]})" if len(codes) == 1 else f"({codes[0]} - {codes[1]})")
    if op == "/":
        if all_static:
            r = vals[0] / vals[1]
            return True, r, repr(r)
        return False, None, f"({codes[0]} / {codes[1]})"
    if op == "%":
        if all_static:
            r = vals[0] % vals[1]
            return True, r, repr(r)
        return False, None, f"({codes[0]} % {codes[1]})"

    cmp_ops = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
               "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
    if op in cmp_ops:
        if all_static:
            r = cmp_ops[op](vals[0], vals[1])
            return True, r, repr(r)
        return False, None, f"({codes[0]} {op} {codes[1]})"

    raise ValueError(f"Unsupported op: {op}")


def main() -> None:
    payload = json.loads(sys.stdin.read())
    is_static, _val, code = pe_compile(payload["rule"], payload.get("static") or {})
    assert "pe_compile" not in code and "eval" not in code
    fn = eval(f"lambda d: {code}", {"__builtins__": {"isinstance": isinstance, "dict": dict, "bool": bool}})
    results = [fn(rec) for rec in payload.get("records", [])]
    print(json.dumps({"folded_const": is_static, "results": results}, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''
    return {
        "idx": 1, "split": "train", "lang": "python", "proj": "F2", "slug": "nadirizr/json-logic-py", "lic": "MIT",
        "exts": (".py",), "prefs": ("json_logic/",),
        "subtrack": "interp_f2_jsonlogic_compiler_py",
        "contract": contract_py("main.py"), "edit_files": ["main.py"],
        "starter": {"main.py": starter_py}, "gold": {"main.py": gold_py},
        "interp_file": ("interpreter.py", interp_py),
        "pub_inputs": [
            {
                "rule": {"if": [{">=": [{"var": "tier"}, 2]}, {"*": [{"var": "price"}, {"-": [100, {"var": "discount"}]}]}, {"*": [{"var": "price"}, 100]}]},
                "static": {"tier": 2, "discount": 15},
                "records": [{"price": 20}, {"price": 50}],
            },
            {
                "rule": {"and": [{">": [{"var": "x"}, 10]}, {"==": [{"var": "flag"}, True]}]},
                "static": {"flag": False},
                "records": [{"x": 99}, {"x": 5}],
            },
        ],
        "priv_inputs": [
            {
                "rule": {"if": [{"and": [{"==": [{"var": "region"}, "eu"]}, {">": [{"var": "user.age"}, {"+": [10, 8]}]}]}, {"+": [{"var": "base"}, {"*": [{"var": "units"}, 3]}]}, 0]},
                "static": {"region": "eu", "base": 25},
                "records": [{"user": {"age": 21}, "units": 4}, {"user": {"age": 17}, "units": 9}, {"user": {"age": 30}, "units": 0}],
            },
            {
                "rule": {"or": [{"==": [{"var": "role"}, "admin"]}, {"and": [{">=": [{"var": "score"}, {"*": [5, 12]}]}, {"!": [{"var": "banned"}]}]}]},
                "static": {"role": "guest", "banned": False},
                "records": [{"score": 60}, {"score": 59}, {"score": 95}],
            },
        ],
        "prompt": (
            "Perform Second Futamura Projection (F2) specialization grounded in real OSS `nadirizr/json-logic-py`: "
            "read `src://interpreter.py` and `src://upstream/`, then implement a partial evaluator / compiler in `dst://main.py` "
            "that specializes unseen JSONLogic rules against static bindings (constant folding & dead-branch elimination), "
            "emits standalone Python expressions, and evaluates them on unseen dynamic records."
        ),
    }


# =============================================================================
# 14B-02 (train, Go, F2, MIT): casbin/govaluate — Expression Partial Evaluator
# =============================================================================
def _spec_14b_02_govaluate_f2_go() -> dict[str, Any]:
    interp_go = r'''// Reference Infix Expression Evaluator (grounded in casbin/govaluate).
// AST node JSON schema:
//   {"op": "const", "val": <int>}
//   {"op": "var",   "name": "<ident>"}
//   {"op": "+"|"-"|"*"|"/"|"=="|"!="|"<"|"<="|">"|">="|"&&"|"||", "a": <node>, "b": <node>}
//   {"op": "?: ",   "cond": <node>, "then": <node>, "else": <node>}   (op == "?:")
//   (Booleans are represented as 1 (true) and 0 (false); integer division truncates toward zero.)
//
// Input JSON on stdin:
//   {"ast": <node>, "static": {"k": int, ...}, "runs": [{"k": int, ...}, ...]}
//
// F2 Partial Evaluation Requirements (`dst://main.go`):
// 1. Specialize `ast` against `static`:
//    - Replace static `var` nodes with `const`.
//    - Constant-fold any binary op whose both operands are `const`.
//    - Algebraic / short-circuit simplifications:
//        * `x + 0` or `0 + x` -> `x`; `x * 1` or `1 * x` -> `x`; `x * 0` or `0 * x` -> `const 0`
//        * `&&` with `const 0` -> `const 0`; `||` with `const != 0` -> `const 1`
//        * `?:` with static `cond` -> specialize ONLY the chosen branch (dead-branch elimination!)
// 2. Count nodes in the specialized residual AST (`residual_nodes`).
// 3. Evaluate the specialized residual AST on every dynamic env in `runs`.
// Output JSON: {"residual_nodes": <int>, "results": [<int>, ...]}
'''
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"residual_nodes":0,"results":[]}`)
}
'''
    gold_go = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Node struct {
	Op   string `json:"op"`
	Val  int    `json:"val,omitempty"`
	Name string `json:"name,omitempty"`
	A    *Node  `json:"a,omitempty"`
	B    *Node  `json:"b,omitempty"`
	Cond *Node  `json:"cond,omitempty"`
	Then *Node  `json:"then,omitempty"`
	Else *Node  `json:"else,omitempty"`
}

type Input struct {
	AST    *Node            `json:"ast"`
	Static map[string]int   `json:"static"`
	Runs   []map[string]int `json:"runs"`
}

func cNode(v int) *Node { return &Node{Op: "const", Val: v} }

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

func evalBin(op string, a, b int) int {
	switch op {
	case "+":
		return a + b
	case "-":
		return a - b
	case "*":
		return a * b
	case "/":
		return a / b
	case "==":
		return b2i(a == b)
	case "!=":
		return b2i(a != b)
	case "<":
		return b2i(a < b)
	case "<=":
		return b2i(a <= b)
	case ">":
		return b2i(a > b)
	case ">=":
		return b2i(a >= b)
	case "&&":
		return b2i(a != 0 && b != 0)
	case "||":
		return b2i(a != 0 || b != 0)
	}
	panic("unknown op " + op)
}

func specialize(n *Node, st map[string]int) *Node {
	switch n.Op {
	case "const":
		return cNode(n.Val)
	case "var":
		if v, ok := st[n.Name]; ok {
			return cNode(v)
		}
		return &Node{Op: "var", Name: n.Name}
	case "?:":
		sc := specialize(n.Cond, st)
		if sc.Op == "const" {
			if sc.Val != 0 {
				return specialize(n.Then, st)
			}
			return specialize(n.Else, st)
		}
		return &Node{Op: "?:", Cond: sc, Then: specialize(n.Then, st), Else: specialize(n.Else, st)}
	default:
		sa := specialize(n.A, st)
		sb := specialize(n.B, st)
		if sa.Op == "const" && sb.Op == "const" {
			return cNode(evalBin(n.Op, sa.Val, sb.Val))
		}
		if n.Op == "+" {
			if sa.Op == "const" && sa.Val == 0 {
				return sb
			}
			if sb.Op == "const" && sb.Val == 0 {
				return sa
			}
		} else if n.Op == "*" {
			if (sa.Op == "const" && sa.Val == 0) || (sb.Op == "const" && sb.Val == 0) {
				return cNode(0)
			}
			if sa.Op == "const" && sa.Val == 1 {
				return sb
			}
			if sb.Op == "const" && sb.Val == 1 {
				return sa
			}
		} else if n.Op == "&&" {
			if (sa.Op == "const" && sa.Val == 0) || (sb.Op == "const" && sb.Val == 0) {
				return cNode(0)
			}
		} else if n.Op == "||" {
			if (sa.Op == "const" && sa.Val != 0) || (sb.Op == "const" && sb.Val != 0) {
				return cNode(1)
			}
		}
		return &Node{Op: n.Op, A: sa, B: sb}
	}
}

func countNodes(n *Node) int {
	if n == nil {
		return 0
	}
	return 1 + countNodes(n.A) + countNodes(n.B) + countNodes(n.Cond) + countNodes(n.Then) + countNodes(n.Else)
}

func evalAST(n *Node, env map[string]int) int {
	switch n.Op {
	case "const":
		return n.Val
	case "var":
		return env[n.Name]
	case "?:":
		if evalAST(n.Cond, env) != 0 {
			return evalAST(n.Then, env)
		}
		return evalAST(n.Else, env)
	default:
		return evalBin(n.Op, evalAST(n.A, env), evalAST(n.B, env))
	}
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	var inp Input
	if err := json.Unmarshal(raw, &inp); err != nil {
		panic(err)
	}
	res := specialize(inp.AST, inp.Static)
	vals := make([]int, 0, len(inp.Runs))
	for _, env := range inp.Runs {
		vals = append(vals, evalAST(res, env))
	}
	out := map[string]any{"residual_nodes": countNodes(res), "results": vals}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    return {
        "idx": 2, "split": "train", "lang": "go", "proj": "F2", "slug": "casbin/govaluate", "lic": "MIT",
        "exts": (".go",), "prefs": ("EvaluableExpression.go", "evaluationStage.go"),
        "subtrack": "interp_f2_govaluate_pe_go",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "interp_file": ("interpreter.go", interp_go),
        "pub_inputs": [
            {
                "ast": {
                    "op": "?:",
                    "cond": {"op": ">=", "a": {"op": "var", "name": "mode"}, "b": {"op": "const", "val": 2}},
                    "then": {"op": "+", "a": {"op": "*", "a": {"op": "var", "name": "x"}, "b": {"op": "var", "name": "scale"}}, "b": {"op": "const", "val": 0}},
                    "else": {"op": "*", "a": {"op": "var", "name": "x"}, "b": {"op": "const", "val": 999}},
                },
                "static": {"mode": 3, "scale": 1},
                "runs": [{"x": 7}, {"x": 42}],
            },
        ],
        "priv_inputs": [
            {
                "ast": {
                    "op": "+",
                    "a": {"op": "*", "a": {"op": "var", "name": "dead"}, "b": {"op": "var", "name": "y"}},
                    "b": {
                        "op": "?:",
                        "cond": {"op": "&&", "a": {"op": "var", "name": "en"}, "b": {"op": ">", "a": {"op": "var", "name": "x"}, "b": {"op": "const", "val": 5}}},
                        "then": {"op": "-", "a": {"op": "*", "a": {"op": "var", "name": "x"}, "b": {"op": "const", "val": 4}}, "b": {"op": "+", "a": {"op": "const", "val": 3}, "b": {"op": "const", "val": 7}}},
                        "else": {"op": "const", "val": -1},
                    },
                },
                "static": {"dead": 0, "en": 1},
                "runs": [{"x": 3, "y": 100}, {"x": 8, "y": 200}, {"x": 5, "y": 50}],
            },
            {
                "ast": {
                    "op": "||",
                    "a": {"op": "==", "a": {"op": "var", "name": "admin"}, "b": {"op": "const", "val": 1}},
                    "b": {"op": ">=", "a": {"op": "var", "name": "lvl"}, "b": {"op": "const", "val": 10}},
                },
                "static": {"admin": 1},
                "runs": [{"lvl": 0}, {"lvl": 20}],
            },
        ],
        "prompt": (
            "Perform Second Futamura Projection (F2) partial evaluation grounded in real OSS `casbin/govaluate`: "
            "read `src://interpreter.go` and `src://upstream/`, then implement a partial evaluator in `dst://main.go` "
            "that folds constants, applies algebraic/short-circuit simplifications and dead-branch elimination on unseen "
            "expression ASTs, reports `residual_nodes`, and evaluates on unseen dynamic runs."
        ),
    }


# =============================================================================
# 14B-03 (train, Python, F2, MIT): fengari-lua/fengari — Lua-Subset AST Compiler
# =============================================================================
def _spec_14b_03_fengari_lua_f2_py() -> dict[str, Any]:
    interp_py = r'''"""Reference Lua-Subset Interpreter (grounded in fengari-lua/fengari).
Statement AST nodes (list of statements):
  - ["set", var_name, expr]
  - ["if", cond_expr, then_stmts, else_stmts]
  - ["while", cond_expr, body_stmts]
  - ["return", expr]
Expression AST nodes:
  - int literal
  - ["var", name]
  - ["bin", op, e1, e2]   where op in {"+", "-", "*", "//", "%", "==", "!=", "<", "<=", ">", ">="}

Input JSON on stdin:
  {"program": [stmt, ...], "static": {name: int}, "inputs": [{name: int}, ...]}
F2 Compiler Requirements (`dst://main.py`):
1. Compile `program` into a standalone Python function string `def run(env): ...` specialized to `static`
   (fold constant expressions and eliminate statically known `if` branches!).
2. Execute the compiled Python function (NOT an AST interpreter!) on each dict in `inputs`.
3. Output JSON: {"compiled_lines": <int>, "results": [<int>, ...]}.
"""
'''
    starter_py = r'''import json
import sys

def main() -> None:
    _ = json.loads(sys.stdin.read())
    print(json.dumps({"compiled_lines": 0, "results": []}))

if __name__ == "__main__":
    main()
'''
    gold_py = r'''import json
import sys
from typing import Any


def _eval_bin(op: str, a: int, b: int) -> int:
    if op == "+": return a + b
    if op == "-": return a - b
    if op == "*": return a * b
    if op == "//": return a // b
    if op == "%": return a % b
    if op == "==": return int(a == b)
    if op == "!=": return int(a != b)
    if op == "<": return int(a < b)
    if op == "<=": return int(a <= b)
    if op == ">": return int(a > b)
    if op == ">=": return int(a >= b)
    raise ValueError(op)


def _compile_expr(expr: Any, static: dict[str, int]) -> tuple[bool, int, str]:
    if isinstance(expr, int):
        return True, expr, str(expr)
    tag = expr[0]
    if tag == "var":
        name = expr[1]
        if name in static:
            return True, static[name], str(static[name])
        return False, 0, f"env[{name!r}]"
    if tag == "bin":
        op, e1, e2 = expr[1], expr[2], expr[3]
        s1, v1, c1 = _compile_expr(e1, static)
        s2, v2, c2 = _compile_expr(e2, static)
        if s1 and s2:
            v = _eval_bin(op, v1, v2)
            return True, v, str(v)
        if op in ("==", "!=", "<", "<=", ">", ">="):
            return False, 0, f"int(({c1}) {op} ({c2}))"
        return False, 0, f"(({c1}) {op} ({c2}))"
    raise ValueError(expr)


def _assigned_vars(stmts: list[Any]) -> set[str]:
    out: set[str] = set()
    for st in stmts:
        if st[0] == "set":
            out.add(st[1])
        elif st[0] == "if":
            out |= _assigned_vars(st[2]) | _assigned_vars(st[3])
        elif st[0] == "while":
            out |= _assigned_vars(st[2])
    return out


def _compile_block(stmts: list[Any], static: dict[str, int], indent: str) -> list[str]:
    lines: list[str] = []
    cur_static = dict(static)
    for st in stmts:
        tag = st[0]
        if tag == "set":
            name, expr = st[1], st[2]
            is_s, val, code = _compile_expr(expr, cur_static)
            if is_s:
                cur_static[name] = val
                lines.append(f"{indent}env[{name!r}] = {val}")
            else:
                cur_static.pop(name, None)
                lines.append(f"{indent}env[{name!r}] = {code}")
        elif tag == "if":
            is_s, val, code = _compile_expr(st[1], cur_static)
            if is_s:
                branch = st[2] if val else st[3]
                lines.extend(_compile_block(branch, cur_static, indent))
                for v in _assigned_vars(branch):
                    cur_static.pop(v, None)
            else:
                lines.append(f"{indent}if {code}:")
                tb = _compile_block(st[2], cur_static, indent + "    ") or [f"{indent}    pass"]
                lines.extend(tb)
                if st[3]:
                    lines.append(f"{indent}else:")
                    eb = _compile_block(st[3], cur_static, indent + "    ") or [f"{indent}    pass"]
                    lines.extend(eb)
                for v in _assigned_vars(st[2]) | _assigned_vars(st[3]):
                    cur_static.pop(v, None)
        elif tag == "while":
            mutated = _assigned_vars(st[2])
            for v in mutated:
                cur_static.pop(v, None)
            _s, _v, ccode = _compile_expr(st[1], cur_static)
            lines.append(f"{indent}while {ccode}:")
            wb = _compile_block(st[2], cur_static, indent + "    ") or [f"{indent}    pass"]
            lines.extend(wb)
        elif tag == "return":
            _s, _v, code = _compile_expr(st[1], cur_static)
            lines.append(f"{indent}return {code}")
    return lines


def main() -> None:
    payload = json.loads(sys.stdin.read())
    body = _compile_block(payload["program"], dict(payload.get("static") or {}), "    ")
    src = "def run(env):\n" + ("\n".join(body) if body else "    return 0") + "\n"
    ns: dict[str, Any] = {}
    exec(compile(src, "<lua_f2>", "exec"), {"__builtins__": {"int": int}}, ns)
    run_fn = ns["run"]
    results = [run_fn(dict(inp)) for inp in payload.get("inputs", [])]
    print(json.dumps({"compiled_lines": len(body), "results": results}, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''
    return {
        "idx": 3, "split": "train", "lang": "python", "proj": "F2", "slug": "fengari-lua/fengari", "lic": "MIT",
        "exts": (".js",), "prefs": ("src/lvm.js", "src/lparser.js", "src/"),
        "subtrack": "interp_f2_fengari_lua_compiler_py",
        "contract": contract_py("main.py"), "edit_files": ["main.py"],
        "starter": {"main.py": starter_py}, "gold": {"main.py": gold_py},
        "interp_file": ("interpreter.py", interp_py),
        "pub_inputs": [
            {
                "program": [
                    ["set", "acc", 0],
                    ["set", "i", 1],
                    ["while", ["bin", "<=", ["var", "i"], ["var", "n"]], [
                        ["set", "acc", ["bin", "+", ["var", "acc"], ["bin", "*", ["var", "i"], ["var", "k"]]]],
                        ["set", "i", ["bin", "+", ["var", "i"], 1]],
                    ]],
                    ["return", ["var", "acc"]],
                ],
                "static": {"k": 3},
                "inputs": [{"n": 4}, {"n": 6}],
            },
        ],
        "priv_inputs": [
            {
                "program": [
                    ["if", ["bin", "==", ["var", "mode"], 1],
                        [["set", "res", ["bin", "+", ["bin", "*", ["var", "x"], 2], ["var", "bias"]]]],
                        [["set", "res", ["bin", "-", ["var", "x"], 100]]]],
                    ["return", ["var", "res"]],
                ],
                "static": {"mode": 1, "bias": 11},
                "inputs": [{"x": 5}, {"x": 20}, {"x": 0}],
            },
            {
                "program": [
                    ["set", "p", 1],
                    ["set", "i", 0],
                    ["while", ["bin", "<", ["var", "i"], ["var", "e"]], [
                        ["set", "p", ["bin", "*", ["var", "p"], ["var", "base"]]],
                        ["set", "i", ["bin", "+", ["var", "i"], 1]],
                    ]],
                    ["return", ["var", "p"]],
                ],
                "static": {"base": 2},
                "inputs": [{"e": 0}, {"e": 5}, {"e": 10}],
            },
        ],
        "prompt": (
            "Perform Second Futamura Projection (F2) compilation grounded in real OSS `fengari-lua/fengari`: "
            "read `src://interpreter.py` and `src://upstream/`, then implement an F2 compiler in `dst://main.py` "
            "that compiles unseen Lua-subset ASTs into standalone Python `def run(env):` code specialized to static "
            "bindings (folding constants and eliminating static `if` branches) and executes it on unseen inputs."
        ),
    }


# =============================================================================
# 14B-04 (train, Rust, F2, Apache-2.0): sqlparser-rs/sqlparser-rs — SQL F2 Spec
# =============================================================================
def _spec_14b_04_sqlparser_f2_rust() -> dict[str, Any]:
    interp_rs = r'''// Reference SQL Predicate & Projection Interpreter (grounded in sqlparser-rs/sqlparser-rs).
// Input lines on stdin (pipe-delimited):
//   PARAM|<name>|<int_val>              (static query parameter binding)
//   PRED|<col>|<op>|<rhs_token>         (conjunctive WHERE clause; op in =,!=,<,<=,>,>=; rhs_token is int or :param)
//   SCALE|<col>|<mul_token>|<add_token> (computed output metric = row[col] * mul + add; tokens are int or :param)
//   ROW|<k1=v1,k2=v2,...>               (table row with integer column values)
//
// F2 Specialization Requirements (`dst://main.rs`):
// 1. Bind all `:param` tokens statically at compile time into typed numeric predicates & scale constants.
// 2. Detect statically contradictory predicates on the SAME column (e.g. `x > 10` AND `x < 5`, or `x = 3` AND `x = 4`):
//    mark `unsat = true` and short-circuit row scanning (0 rows matched)!
// 3. Evaluate the specialized filter + scaled projection on all unseen `ROW` inputs.
// Output JSON: {"unsat":<bool>,"matched":<int>,"projections":[<int>,...]}
'''
    starter_rs = r'''use std::io::{self, Read};

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    println!("{{\"unsat\":false,\"matched\":0,\"projections\":[]}}");
}
'''
    gold_rs = r'''use std::collections::HashMap;
use std::io::{self, Read};

#[derive(Clone)]
struct Pred {
    col: String,
    op: String,
    val: i64,
}

fn resolve(tok: &str, params: &HashMap<String, i64>) -> i64 {
    if let Some(name) = tok.strip_prefix(':') {
        *params.get(name).unwrap_or(&0)
    } else {
        tok.parse::<i64>().unwrap_or(0)
    }
}

fn check_unsat(preds: &[Pred]) -> bool {
    let mut lo: HashMap<String, i64> = HashMap::new();
    let mut hi: HashMap<String, i64> = HashMap::new();
    let mut neq: HashMap<String, Vec<i64>> = HashMap::new();
    for p in preds {
        match p.op.as_str() {
            "=" => {
                let l = lo.entry(p.col.clone()).or_insert(i64::MIN);
                *l = (*l).max(p.val);
                let h = hi.entry(p.col.clone()).or_insert(i64::MAX);
                *h = (*h).min(p.val);
            }
            ">=" => {
                let l = lo.entry(p.col.clone()).or_insert(i64::MIN);
                *l = (*l).max(p.val);
            }
            ">" => {
                let l = lo.entry(p.col.clone()).or_insert(i64::MIN);
                *l = (*l).max(p.val + 1);
            }
            "<=" => {
                let h = hi.entry(p.col.clone()).or_insert(i64::MAX);
                *h = (*h).min(p.val);
            }
            "<" => {
                let h = hi.entry(p.col.clone()).or_insert(i64::MAX);
                *h = (*h).min(p.val - 1);
            }
            "!=" => {
                neq.entry(p.col.clone()).or_default().push(p.val);
            }
            _ => {}
        }
    }
    for (col, l) in &lo {
        if let Some(h) = hi.get(col) {
            if l > h { return true; }
            if l == h {
                if let Some(ns) = neq.get(col) {
                    if ns.contains(l) { return true; }
                }
            }
        }
    }
    false
}

fn eval_pred(p: &Pred, row: &HashMap<String, i64>) -> bool {
    let v = *row.get(&p.col).unwrap_or(&0);
    match p.op.as_str() {
        "=" => v == p.val,
        "!=" => v != p.val,
        "<" => v < p.val,
        "<=" => v <= p.val,
        ">" => v > p.val,
        ">=" => v >= p.val,
        _ => false,
    }
}

fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut params: HashMap<String, i64> = HashMap::new();
    let mut raw_preds: Vec<(String, String, String)> = Vec::new();
    let mut scale_raw = (String::new(), "1".to_string(), "0".to_string());
    let mut rows: Vec<HashMap<String, i64>> = Vec::new();

    for raw in s.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() { continue; }
        let parts: Vec<&str> = line.split('|').collect();
        match parts[0] {
            "PARAM" if parts.len() >= 3 => {
                params.insert(parts[1].to_string(), parts[2].parse().unwrap_or(0));
            }
            "PRED" if parts.len() >= 4 => {
                raw_preds.push((parts[1].to_string(), parts[2].to_string(), parts[3].to_string()));
            }
            "SCALE" if parts.len() >= 4 => {
                scale_raw = (parts[1].to_string(), parts[2].to_string(), parts[3].to_string());
            }
            "ROW" if parts.len() >= 2 => {
                let mut m = HashMap::new();
                for kv in parts[1].split(',') {
                    if let Some((k, v)) = kv.split_once('=') {
                        m.insert(k.trim().to_string(), v.trim().parse().unwrap_or(0));
                    }
                }
                rows.push(m);
            }
            _ => {}
        }
    }

    let preds: Vec<Pred> = raw_preds.into_iter().map(|(c, o, r)| Pred { col: c, op: o, val: resolve(&r, &params) }).collect();
    let mul = resolve(&scale_raw.1, &params);
    let add = resolve(&scale_raw.2, &params);
    let unsat = check_unsat(&preds);

    let mut projs: Vec<i64> = Vec::new();
    if !unsat {
        for r in &rows {
            if preds.iter().all(|p| eval_pred(p, r)) {
                let v = *r.get(&scale_raw.0).unwrap_or(&0);
                projs.push(v * mul + add);
            }
        }
    }
    let ps: Vec<String> = projs.iter().map(|x| x.to_string()).collect();
    println!("{{\"unsat\":{},\"matched\":{},\"projections\":[{}]}}", if unsat { "true" } else { "false" }, projs.len(), ps.join(","));
}
'''
    return {
        "idx": 4, "split": "train", "lang": "rust", "proj": "F2", "slug": "sqlparser-rs/sqlparser-rs", "lic": "Apache-2.0",
        "exts": (".rs",), "prefs": ("src/parser/", "src/ast/"),
        "subtrack": "interp_f2_sqlparser_query_spec_rust",
        "contract": contract_rust("main.rs"), "edit_files": ["main.rs"],
        "starter": {"main.rs": starter_rs}, "gold": {"main.rs": gold_rs},
        "interp_file": ("interpreter.rs", interp_rs), "raw_stdin": True,
        "pub_inputs": [
            "PARAM|min_age|21\nPARAM|mult|10\nPRED|age|>=|:min_age\nPRED|score|>|50\nSCALE|score|:mult|5\nROW|age=25,score=60\nROW|age=19,score=90\nROW|age=30,score=50\nROW|age=21,score=72\n",
            "PARAM|a|20\nPARAM|b|10\nPRED|x|>|:a\nPRED|x|<|:b\nSCALE|x|1|0\nROW|x=15\nROW|x=25\n",
        ],
        "priv_inputs": [
            "PARAM|lo|10\nPARAM|hi|10\nPRED|k|>=|:lo\nPRED|k|<=|:hi\nPRED|k|!=|10\nSCALE|k|2|1\nROW|k=10\n",
            "PARAM|tax|2\nPARAM|fee|7\nPRED|qty|>=|3\nPRED|qty|<=|8\nPRED|active|=|1\nSCALE|qty|:tax|:fee\nROW|qty=2,active=1\nROW|qty=3,active=1\nROW|qty=8,active=1\nROW|qty=5,active=0\nROW|qty=9,active=1\n",
        ],
        "prompt": (
            "Perform Second Futamura Projection (F2) SQL predicate specialization grounded in real OSS `sqlparser-rs/sqlparser-rs`: "
            "read `src://interpreter.rs` and `src://upstream/`, then implement an F2 specializer in `dst://main.rs` "
            "that binds `:param` tokens statically, detects contradictory column predicates (`unsat`), and executes "
            "the specialized filter+projection pipeline over unseen rows."
        ),
    }


# =============================================================================
# 14B-05 (train, Python, F3, MIT): micropython/micropython — Bytecode VM F3 Cogen
# =============================================================================
def _spec_14b_05_micropython_f3_py() -> dict[str, Any]:
    interp_py = r'''"""Reference Stack Bytecode VM Interpreter (grounded in micropython/micropython).
VM instructions (list of [op, ...]):
  - ["PUSH", int_val]
  - ["LOAD", slot_idx]      (reads dynamic or static slot `slot_idx`)
  - ["STORE", slot_idx]     (pops top of stack into slot `slot_idx`)
  - ["ADD" | "SUB" | "MUL" | "FLOOR_DIV" | "MOD"]  (pops b, then a; pushes a op b)
  - ["DUP"]                 (duplicates top of stack)
  - ["HALT"]                (returns top of stack)

F3 Compiler-Generator (`mix(mix, vm_interp)`) Requirements (`dst://main.py`):
Input JSON on stdin:
  {"bytecode": [[op, ...], ...], "static_slots": {"0": 10, ...}, "runs": [{"1": 4, ...}, ...]}
1. Implement `cogen(bytecode, static_slots) -> (python_code_str, folded_ops_count)` that unrolls
   the VM bytecode straight-line into standalone Python code with static stack & slot propagation
   (constant-folding any ALU op whose two stack operands are statically known, counting each folded ALU op!).
2. Execute the generated standalone Python function `def run(slots): ...` (zero VM dispatch loop!)
   on each dynamic slot map in `runs`.
3. Output JSON: {"folded_ops": <int>, "results": [<int>, ...]}.
"""
'''
    starter_py = r'''import json
import sys

def main() -> None:
    _ = json.loads(sys.stdin.read())
    print(json.dumps({"folded_ops": 0, "results": []}))

if __name__ == "__main__":
    main()
'''
    gold_py = r'''import json
import sys
from typing import Any


def _alu(op: str, a: int, b: int) -> int:
    if op == "ADD": return a + b
    if op == "SUB": return a - b
    if op == "MUL": return a * b
    if op == "FLOOR_DIV": return a // b
    if op == "MOD": return a % b
    raise ValueError(op)


def cogen(bytecode: list[list[Any]], static_slots: dict[int, int]) -> tuple[str, int]:
    """F3 compiler generator: unroll VM bytecode with abstract static stack/slot tracking."""
    # Each stack item is (is_const, const_val, expr_str)
    stack: list[tuple[bool, int, str]] = []
    slot_const: dict[int, int] = dict(static_slots)
    lines: list[str] = []
    tmp_id = 0
    folded_ops = 0

    def new_tmp(expr: str) -> str:
        nonlocal tmp_id
        tmp_id += 1
        name = f"_t{tmp_id}"
        lines.append(f"    {name} = {expr}")
        return name

    for ins in bytecode:
        op = ins[0]
        if op == "PUSH":
            v = int(ins[1])
            stack.append((True, v, str(v)))
        elif op == "LOAD":
            idx = int(ins[1])
            if idx in slot_const:
                v = slot_const[idx]
                stack.append((True, v, str(v)))
            else:
                stack.append((False, 0, f"slots[{idx}]"))
        elif op == "STORE":
            idx = int(ins[1])
            is_c, v, expr = stack.pop()
            if is_c:
                slot_const[idx] = v
                lines.append(f"    slots[{idx}] = {v}")
            else:
                slot_const.pop(idx, None)
                lines.append(f"    slots[{idx}] = {expr}")
        elif op == "DUP":
            is_c, v, expr = stack[-1]
            if is_c:
                stack.append((True, v, expr))
            else:
                t = new_tmp(expr)
                stack[-1] = (False, 0, t)
                stack.append((False, 0, t))
        elif op in ("ADD", "SUB", "MUL", "FLOOR_DIV", "MOD"):
            bc, bv, be = stack.pop()
            ac, av, ae = stack.pop()
            if ac and bc:
                rv = _alu(op, av, bv)
                folded_ops += 1
                stack.append((True, rv, str(rv)))
            else:
                py_op = {"ADD": "+", "SUB": "-", "MUL": "*", "FLOOR_DIV": "//", "MOD": "%"}[op]
                t = new_tmp(f"({ae}) {py_op} ({be})")
                stack.append((False, 0, t))
        elif op == "HALT":
            _c, _v, expr = stack.pop()
            lines.append(f"    return {expr}")
            break
        else:
            raise ValueError(f"Unknown opcode {op}")

    code = "def run(slots):\n" + ("\n".join(lines) if lines else "    return 0") + "\n"
    return code, folded_ops


def main() -> None:
    payload = json.loads(sys.stdin.read())
    st = {int(k): int(v) for k, v in (payload.get("static_slots") or {}).items()}
    code, folded = cogen(payload["bytecode"], st)
    assert "while" not in code and "for" not in code
    ns: dict[str, Any] = {}
    exec(compile(code, "<mpy_f3_cogen>", "exec"), {"__builtins__": {}}, ns)
    run_fn = ns["run"]
    results = []
    for r in payload.get("runs", []):
        slots = {**st, **{int(k): int(v) for k, v in r.items()}}
        results.append(run_fn(slots))
    print(json.dumps({"folded_ops": folded, "results": results}, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''
    return {
        "idx": 5, "split": "train", "lang": "python", "proj": "F3", "slug": "micropython/micropython", "lic": "MIT",
        "exts": (".c", ".h"), "prefs": ("py/vm.c", "py/bc.c", "py/"),
        "subtrack": "interp_f3_micropython_vm_cogen_py",
        "contract": contract_py("main.py"), "edit_files": ["main.py"],
        "starter": {"main.py": starter_py}, "gold": {"main.py": gold_py},
        "interp_file": ("interpreter.py", interp_py),
        "pub_inputs": [
            {
                "bytecode": [
                    ["LOAD", 0], ["PUSH", 4], ["MUL"], ["PUSH", 7], ["ADD"], ["STORE", 2],
                    ["LOAD", 1], ["DUP"], ["MUL"], ["LOAD", 2], ["ADD"], ["HALT"],
                ],
                "static_slots": {"0": 5},
                "runs": [{"1": 3}, {"1": 6}],
            },
        ],
        "priv_inputs": [
            {
                "bytecode": [
                    ["LOAD", 0], ["LOAD", 1], ["SUB"], ["PUSH", 3], ["MUL"], ["STORE", 3],
                    ["LOAD", 2], ["LOAD", 3], ["ADD"], ["PUSH", 2], ["FLOOR_DIV"], ["PUSH", 10], ["MOD"], ["HALT"],
                ],
                "static_slots": {"0": 20, "1": 6},
                "runs": [{"2": 14}, {"2": 33}, {"2": 0}],
            },
            {
                "bytecode": [
                    ["PUSH", 100], ["PUSH", 25], ["FLOOR_DIV"], ["STORE", 0],
                    ["LOAD", 0], ["LOAD", 1], ["MUL"], ["PUSH", 1], ["ADD"], ["HALT"],
                ],
                "static_slots": {},
                "runs": [{"1": 7}, {"1": 12}],
            },
        ],
        "prompt": (
            "Perform Third Futamura Projection (F3) compiler-generator construction grounded in real OSS "
            "`micropython/micropython`: read `src://interpreter.py` and `src://upstream/`, then implement an F3 "
            "stack-VM compiler generator in `dst://main.py` that unrolls unseen VM bytecode into loop-free Python "
            "code with static slot & stack constant folding, reports `folded_ops`, and executes on unseen slot runs."
        ),
    }


# =============================================================================
# 14B-06 (dev, Python, F2, Apache-2.0): apache/datafusion — Query Plan F2 Comp
# =============================================================================
def _spec_14b_06_datafusion_f2_py() -> dict[str, Any]:
    interp_py = r'''"""Reference Relational Query Plan Interpreter (grounded in apache/datafusion).
Logical Plan JSON:
  {
    "filter": [  # conjunctive list of {"col": str, "op": "=="|"!="|"<"|"<="|">"|">=", "val": int|str}
      ...
    ],
    "group_by": "<col>",
    "agg": {"op": "sum"|"count"|"max"|"min", "col": "<col>"},
    "having_min": <int or null>
  }
Input JSON on stdin:
  {"plan": <plan>, "rows": [{col: val, ...}, ...]}
F2 Query Compiler Requirements (`dst://main.py`):
1. Compile `plan` into standalone Python function source `def exec_plan(rows): ...` (inlining the
   specific filter predicates, group key, aggregation op, and optional `having_min` threshold!).
2. Execute the compiled Python query function on `rows`.
3. Output JSON: {"groups": {group_key: int_agg_val}} (sorted by group_key; empty if no groups survive).
"""
'''
    starter_py = r'''import json
import sys

def main() -> None:
    _ = json.loads(sys.stdin.read())
    print(json.dumps({"groups": {}}))

if __name__ == "__main__":
    main()
'''
    gold_py = r'''import json
import sys
from typing import Any


def compile_plan(plan: dict[str, Any]) -> str:
    preds = plan.get("filter") or []
    conds = [f"(r[{p['col']!r}] {p['op']} {p['val']!r})" for p in preds]
    cond_expr = " and ".join(conds) if conds else "True"
    gb = plan["group_by"]
    agg_op = plan["agg"]["op"]
    agg_col = plan["agg"]["col"]
    having = plan.get("having_min")

    lines = [
        "def exec_plan(rows):",
        "    acc = {}",
        "    for r in rows:",
        f"        if not ({cond_expr}):",
        "            continue",
        f"        k = str(r[{gb!r}])",
    ]
    if agg_op == "sum":
        lines.append(f"        acc[k] = acc.get(k, 0) + r[{agg_col!r}]")
    elif agg_op == "count":
        lines.append("        acc[k] = acc.get(k, 0) + 1")
    elif agg_op == "max":
        lines.append(f"        v = r[{agg_col!r}]")
        lines.append("        acc[k] = v if k not in acc or v > acc[k] else acc[k]")
    elif agg_op == "min":
        lines.append(f"        v = r[{agg_col!r}]")
        lines.append("        acc[k] = v if k not in acc or v < acc[k] else acc[k]")
    else:
        raise ValueError(f"Unsupported agg op: {agg_op}")

    if having is not None:
        lines.append(f"    return {{k: acc[k] for k in sorted(acc) if acc[k] >= {int(having)}}}")
    else:
        lines.append("    return {k: acc[k] for k in sorted(acc)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    payload = json.loads(sys.stdin.read())
    src = compile_plan(payload["plan"])
    ns: dict[str, Any] = {}
    exec(compile(src, "<datafusion_f2>", "exec"), {"__builtins__": {"str": str, "sorted": sorted}}, ns)
    groups = ns["exec_plan"](payload.get("rows", []))
    print(json.dumps({"groups": groups}, separators=(",", ":")))


if __name__ == "__main__":
    main()
'''
    return {
        "idx": 6, "split": "dev", "lang": "python", "proj": "F2", "slug": "apache/datafusion", "lic": "Apache-2.0",
        "exts": (".rs",), "prefs": ("datafusion/optimizer/src/", "datafusion/physical-plan/src/"),
        "subtrack": "interp_f2_datafusion_query_compiler_py",
        "contract": contract_py("main.py"), "edit_files": ["main.py"],
        "starter": {"main.py": starter_py}, "gold": {"main.py": gold_py},
        "interp_file": ("interpreter.py", interp_py),
        "pub_inputs": [
            {
                "plan": {
                    "filter": [{"col": "status", "op": "==", "val": "paid"}, {"col": "amount", "op": ">=", "val": 20}],
                    "group_by": "region",
                    "agg": {"op": "sum", "col": "amount"},
                    "having_min": 50,
                },
                "rows": [
                    {"region": "us", "status": "paid", "amount": 30},
                    {"region": "us", "status": "paid", "amount": 40},
                    {"region": "eu", "status": "paid", "amount": 25},
                    {"region": "eu", "status": "void", "amount": 100},
                    {"region": "ap", "status": "paid", "amount": 15},
                ],
            },
        ],
        "priv_inputs": [
            {
                "plan": {
                    "filter": [{"col": "latency", "op": ">", "val": 100}],
                    "group_by": "svc",
                    "agg": {"op": "max", "col": "latency"},
                    "having_min": None,
                },
                "rows": [
                    {"svc": "auth", "latency": 80},
                    {"svc": "auth", "latency": 140},
                    {"svc": "auth", "latency": 220},
                    {"svc": "edge", "latency": 105},
                    {"svc": "edge", "latency": 95},
                ],
            },
            {
                "plan": {
                    "filter": [{"col": "code", "op": "!=", "val": 200}],
                    "group_by": "host",
                    "agg": {"op": "count", "col": "code"},
                    "having_min": 2,
                },
                "rows": [
                    {"host": "h1", "code": 500},
                    {"host": "h1", "code": 503},
                    {"host": "h1", "code": 200},
                    {"host": "h2", "code": 404},
                    {"host": "h3", "code": 500},
                    {"host": "h3", "code": 502},
                    {"host": "h3", "code": 504},
                ],
            },
        ],
        "prompt": (
            "Perform Second Futamura Projection (F2) relational query compilation grounded in real OSS `apache/datafusion`: "
            "read `src://interpreter.py` and `src://upstream/`, then implement an F2 query compiler in `dst://main.py` "
            "that compiles unseen filter/group_by/agg/having query plans into standalone Python `exec_plan(rows)` code "
            "and executes it on unseen tables."
        ),
    }


# =============================================================================
# 14B-07 (dev, Go, F3, Apache-2.0): risor-io/risor — Script VM F3 Cogen
# =============================================================================
def _spec_14b_07_risor_f3_go() -> dict[str, Any]:
    interp_go = r'''// Reference Register Script VM Interpreter (grounded in risor-io/risor).
// Script IR (list of instructions operating on named variables):
//   {"op": "const", "dst": "a", "val": 5}
//   {"op": "load",  "dst": "x", "arg": "in_x"}    (reads from static_env or dynamic input map)
//   {"op": "add"|"sub"|"mul"|"div", "dst": "z", "a": "x", "b": "y"}
//   {"op": "ret",   "a": "z"}
//
// F3 Compiler-Generator (`mix(mix, interp)`) Requirements (`dst://main.go`):
// Input JSON on stdin:
//   {"code": [Instr, ...], "static": {"in_k": 3, ...}, "runs": [{"in_x": 10, ...}, ...]}
// 1. Specialize `code` against `static`:
//    - Propagate statically known variable constants across `const`, `load`, and ALU ops.
//    - Eliminate dead instructions whose `dst` is never used by any remaining live instruction or `ret`.
//    - Emit the minimized specialized residual IR (`residual_len` = count of remaining instructions).
// 2. Execute the specialized residual IR on every dynamic map in `runs`.
// Output JSON: {"residual_len": <int>, "results": [<int>, ...]}
'''
    starter_go = r'''package main

import (
	"fmt"
	"io"
	"os"
)

func main() {
	_, _ = io.ReadAll(os.Stdin)
	fmt.Println(`{"residual_len":0,"results":[]}`)
}
'''
    gold_go = r'''package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type Instr struct {
	Op  string `json:"op"`
	Dst string `json:"dst,omitempty"`
	Arg string `json:"arg,omitempty"`
	Val int    `json:"val,omitempty"`
	A   string `json:"a,omitempty"`
	B   string `json:"b,omitempty"`
}

type Input struct {
	Code   []Instr          `json:"code"`
	Static map[string]int   `json:"static"`
	Runs   []map[string]int `json:"runs"`
}

func alu(op string, a, b int) int {
	switch op {
	case "add":
		return a + b
	case "sub":
		return a - b
	case "mul":
		return a * b
	case "div":
		return a / b
	}
	panic("unknown op " + op)
}

func cogen(code []Instr, static map[string]int) []Instr {
	consts := map[string]int{}
	stage1 := make([]Instr, 0, len(code))
	for _, ins := range code {
		switch ins.Op {
		case "const":
			consts[ins.Dst] = ins.Val
			stage1 = append(stage1, ins)
		case "load":
			if v, ok := static[ins.Arg]; ok {
				consts[ins.Dst] = v
				stage1 = append(stage1, Instr{Op: "const", Dst: ins.Dst, Val: v})
			} else {
				delete(consts, ins.Dst)
				stage1 = append(stage1, ins)
			}
		case "add", "sub", "mul", "div":
			va, oka := consts[ins.A]
			vb, okb := consts[ins.B]
			if oka && okb {
				rv := alu(ins.Op, va, vb)
				consts[ins.Dst] = rv
				stage1 = append(stage1, Instr{Op: "const", Dst: ins.Dst, Val: rv})
			} else {
				delete(consts, ins.Dst)
				stage1 = append(stage1, ins)
			}
		case "ret":
			if v, ok := consts[ins.A]; ok {
				stage1 = append(stage1, Instr{Op: "const", Dst: "__ret", Val: v})
				stage1 = append(stage1, Instr{Op: "ret", A: "__ret"})
			} else {
				stage1 = append(stage1, ins)
			}
		}
	}

	// Backward dead-code elimination
	needed := map[string]bool{}
	keep := make([]bool, len(stage1))
	for i := len(stage1) - 1; i >= 0; i-- {
		ins := stage1[i]
		if ins.Op == "ret" {
			keep[i] = true
			needed[ins.A] = true
			continue
		}
		if needed[ins.Dst] {
			keep[i] = true
			delete(needed, ins.Dst)
			if ins.A != "" {
				needed[ins.A] = true
			}
			if ins.B != "" {
				needed[ins.B] = true
			}
		}
	}
	res := make([]Instr, 0, len(stage1))
	for i, ins := range stage1 {
		if keep[i] {
			res = append(res, ins)
		}
	}
	return res
}

func runIR(ir []Instr, inp map[string]int) int {
	regs := map[string]int{}
	for _, ins := range ir {
		switch ins.Op {
		case "const":
			regs[ins.Dst] = ins.Val
		case "load":
			regs[ins.Dst] = inp[ins.Arg]
		case "add", "sub", "mul", "div":
			regs[ins.Dst] = alu(ins.Op, regs[ins.A], regs[ins.B])
		case "ret":
			return regs[ins.A]
		}
	}
	return 0
}

func main() {
	raw, err := io.ReadAll(os.Stdin)
	if err != nil {
		panic(err)
	}
	var inp Input
	if err := json.Unmarshal(raw, &inp); err != nil {
		panic(err)
	}
	ir := cogen(inp.Code, inp.Static)
	results := make([]int, 0, len(inp.Runs))
	for _, r := range inp.Runs {
		results = append(results, runIR(ir, r))
	}
	out := map[string]any{"residual_len": len(ir), "results": results}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
'''
    return {
        "idx": 7, "split": "dev", "lang": "go", "proj": "F3", "slug": "risor-io/risor", "lic": "Apache-2.0",
        "exts": (".go",), "prefs": ("vm/", "compiler/"),
        "subtrack": "interp_f3_risor_vm_cogen_go",
        "contract": contract_go("main.go"), "edit_files": ["main.go"],
        "starter": {"main.go": starter_go}, "gold": {"main.go": gold_go},
        "interp_file": ("interpreter.go", interp_go),
        "pub_inputs": [
            {
                "code": [
                    {"op": "load", "dst": "a", "arg": "k"},
                    {"op": "const", "dst": "b", "val": 4},
                    {"op": "mul", "dst": "c", "a": "a", "b": "b"},
                    {"op": "const", "dst": "dead", "val": 999},
                    {"op": "load", "dst": "x", "arg": "x"},
                    {"op": "add", "dst": "res", "a": "c", "b": "x"},
                    {"op": "ret", "a": "res"},
                ],
                "static": {"k": 5},
                "runs": [{"x": 10}, {"x": 2}],
            },
        ],
        "priv_inputs": [
            {
                "code": [
                    {"op": "load", "dst": "p", "arg": "p"},
                    {"op": "load", "dst": "q", "arg": "q"},
                    {"op": "add", "dst": "s", "a": "p", "b": "q"},
                    {"op": "const", "dst": "two", "val": 2},
                    {"op": "div", "dst": "half", "a": "s", "b": "two"},
                    {"op": "ret", "a": "half"},
                ],
                "static": {"p": 14, "q": 10},
                "runs": [{}, {}],
            },
            {
                "code": [
                    {"op": "load", "dst": "u", "arg": "u"},
                    {"op": "load", "dst": "scale", "arg": "scale"},
                    {"op": "const", "dst": "bias", "val": 3},
                    {"op": "add", "dst": "m", "a": "scale", "b": "bias"},
                    {"op": "mul", "dst": "unused", "a": "u", "b": "bias"},
                    {"op": "mul", "dst": "out", "a": "u", "b": "m"},
                    {"op": "ret", "a": "out"},
                ],
                "static": {"scale": 7},
                "runs": [{"u": 4}, {"u": -3}, {"u": 9}],
            },
        ],
        "prompt": (
            "Perform Third Futamura Projection (F3) compiler-generator construction grounded in real OSS `risor-io/risor`: "
            "read `src://interpreter.go` and `src://upstream/`, then implement an F3 register-IR specializer in `dst://main.go` "
            "with constant propagation and backward dead-code elimination, returning `residual_len` and results on unseen runs."
        ),
    }


ALL_14B_SPECS = [
    _spec_14b_01_jsonlogic_f2_py,
    _spec_14b_02_govaluate_f2_go,
    _spec_14b_03_fengari_lua_f2_py,
    _spec_14b_04_sqlparser_f2_rust,
    _spec_14b_05_micropython_f3_py,
    _spec_14b_06_datafusion_f2_py,
    _spec_14b_07_risor_f3_go,
]


def mine_track_14b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 14B (7 Real-OSS Interpreter F2/F3 Specialization tasks: 5 train / 2 dev)."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 14B] Mining 7 Real-World OSS Interpreter F2/F3 Specialization Tasks (5 train / 2 dev) ===", flush=True)

    for fn in ALL_14B_SPECS:
        sp = fn()
        idx = sp["idx"]
        split = sp["split"]
        lang = sp["lang"]
        proj = sp["proj"]
        slug = sp["slug"]
        tid = f"s14-w14-t14b-{idx:02d}-{proj.lower()}-{lang}-{slug_id(slug).replace('_', '-')}"

        with sparse_clone_oss_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=6, max_file_bytes=6_000, max_total_bytes=40_000,
            out_dir=out_dir, used_repos=used_repos,
        ) as (collected, prov):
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

            iname, itext = sp["interp_file"]
            up_files = {
                **collected,
                iname: itext.encode("utf-8"),
            }

            ws_rel, ws_sha, ws_bytes = write_artifact_tar_gz(up_files, out_dir, f"{tid}_src")
            st_files = {k: v.encode("utf-8") for k, v in sp["starter"].items()}
            st_rel, _st_sha, _st_bytes = write_artifact_tar_gz(st_files, out_dir, f"{tid}_starter")

            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK14B_NAME,
                "subtrack": sp["subtrack"],
                "operator": f"futamura_{proj.lower()}_real_interp",
                "projection": proj,
                "engine_family": f"w14_interp_{proj.lower()}_{lang}",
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

            read_files = [f"src://{iname}"] + [f"dst://{k}" for k in sorted(sp["starter"])]
            write_files = {f"dst://{k}": sp["gold"][k] for k in sp["edit_files"]}
            gold_plan = [
                {"thinking": f"Inspect interpreter spec {iname} and starter files.", "parallel_reads": read_files},
                {"thinking": f"Implement {proj} partial evaluator / compiler in {lang}.", "write_files": write_files},
                {"thinking": "Run public test cases.", "tool": "repo.run_test", "args": {}},
                {"thinking": "All public tests passed; submitting verified specializer.", "submit": f"Completed {tid}."},
            ]
            neg_plan = [{"thinking": "Submit unmodified starter.", "submit": "Unmodified starter."}]

            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=12)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)

            (train_rows if split == "train" else dev_rows).append(row)
            used_repos.add(normalize_repo_url(slug))
            track_peak_rss()
            verif_log.append({
                "id": tid,
                "track": f"14B-interp-{proj.lower()}",
                "subtrack": sp["subtrack"],
                "operator": row["operator"],
                "projection": proj,
                "split": split,
                "env_type": "TransformRepoEnv",
                "language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "file_count": len(up_files),
                "upstream_source_files": prov["upstream_source_files"],
                "temp_clone_mib": prov["temp_clone_mib"],
                "gold_passed": gr["passed"],
                "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"],
            })
            print(
                f"  [14B {idx:02d}/07] {split:5s} {proj:2s} {lang:6s} {tid:44s} "
                f"lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    return train_rows, dev_rows, verif_log
