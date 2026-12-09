"""Track 2: Multi-Module Futamura F2/F3 Specializers & Partial Evaluators (8 tasks: 6 train / 2 dev).

Uses `TransformRepoEnv` (`verifier.kind = "transform_repo"`).
Targets Stage 7H's 0% weaknesses (`futamura_f23`, `specialize::mustache`, `hvar`) with
3-module specializers across Go, Python, Rust, and C.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage8a_wave4_common import (
    LINEAGE,
    TRACK2_NAME,
    clone_ephemeral_repo,
    collect_upstream_files,
    contract_c,
    contract_go,
    contract_py,
    contract_rust,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    slug_id,
    write_artifact_tar_gz,
)


def _t2_plans(
    read_files: list[str],
    gold_files: dict[str, str],
    think_design: str,
    summary: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gold_plan = [
        {"thinking": "Inspect the multi-module `dst://` starter layout.", "tool": "repo.atlas", "args": {"root": "dst://"}},
        {"thinking": "Read all starter modules in `dst://` in parallel to understand the exact CLI contract and gaps.", "parallel_reads": read_files},
        {"thinking": "Run public tests against the starter to see baseline failures.", "tool": "repo.run_test", "args": {}},
        {"thinking": think_design, "write_files": gold_files},
        {"thinking": "Re-run public tests to confirm specialized IR and residual execution outputs match.", "tool": "repo.run_test", "args": {}},
        {"thinking": "All public tests passed cleanly. Submitting final multi-module specializer.", "submit": summary},
    ]
    neg_plan = [
        {"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Unmodified starter."},
    ]
    return gold_plan, neg_plan


# =============================================================================
# Task 13 (2A, train, Go): cbroglie/mustache — Mustache F2/F3 Specializer
# =============================================================================

def _spec_2a_go_mustache() -> dict[str, Any]:
    starter_parser = """package main

type Op struct {
	Kind string `json:"kind"`
	Arg  string `json:"arg,omitempty"`
	Jump int    `json:"jump,omitempty"`
}

func ParseMustache(tmpl string, partials map[string]string) []Op {
	return []Op{{Kind: "LIT", Arg: tmpl}}
}
"""
    starter_spec = """package main

func SpecializeOps(ops []Op) []Op {
	return ops
}

func ExecResidual(ops []Op, ctx map[string]any) string {
	out := ""
	for _, op := range ops {
		if op.Kind == "LIT" {
			out += op.Arg
		}
	}
	return out
}
"""
    starter_main = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Template string            `json:"template"`
	Partials map[string]string `json:"partials"`
	Contexts []map[string]any  `json:"contexts"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	ops := SpecializeOps(ParseMustache(req.Template, req.Partials))
	rendered := make([]string, len(req.Contexts))
	for i, c := range req.Contexts {
		rendered[i] = ExecResidual(ops, c)
	}
	b, _ := json.Marshal(map[string]any{"ir": ops, "rendered": rendered})
	fmt.Println(string(b))
}
"""
    gold_parser = """package main

import "strings"

type Op struct {
	Kind string `json:"kind"`
	Arg  string `json:"arg,omitempty"`
	Jump int    `json:"jump,omitempty"`
}

func parseRec(tmpl string, partials map[string]string, depth int) []Op {
	if depth > 8 {
		return nil
	}
	ops := make([]Op, 0)
	i := 0
	n := len(tmpl)
	for i < n {
		open := strings.Index(tmpl[i:], "{{")
		if open < 0 {
			if i < n {
				ops = append(ops, Op{Kind: "LIT", Arg: tmpl[i:]})
			}
			break
		}
		if open > 0 {
			ops = append(ops, Op{Kind: "LIT", Arg: tmpl[i : i+open]})
		}
		pos := i + open + 2
		if pos < n && tmpl[pos] == '{' {
			end := strings.Index(tmpl[pos+1:], "}}}")
			if end < 0 {
				ops = append(ops, Op{Kind: "LIT", Arg: tmpl[i+open:]})
				break
			}
			key := strings.TrimSpace(tmpl[pos+1 : pos+1+end])
			ops = append(ops, Op{Kind: "VAR_RAW", Arg: key})
			i = pos + 1 + end + 3
			continue
		}
		end := strings.Index(tmpl[pos:], "}}")
		if end < 0 {
			ops = append(ops, Op{Kind: "LIT", Arg: tmpl[i+open:]})
			break
		}
		tag := strings.TrimSpace(tmpl[pos : pos+end])
		i = pos + end + 2
		if tag == "" {
			continue
		}
		switch tag[0] {
		case '!':
			// Comment stripped at specialization time
		case '>':
			pname := strings.TrimSpace(tag[1:])
			if pt, ok := partials[pname]; ok {
				ops = append(ops, parseRec(pt, partials, depth+1)...)
			}
		case '&':
			ops = append(ops, Op{Kind: "VAR_RAW", Arg: strings.TrimSpace(tag[1:])})
		case '#':
			ops = append(ops, Op{Kind: "SEC_OPEN", Arg: strings.TrimSpace(tag[1:])})
		case '^':
			ops = append(ops, Op{Kind: "INV_OPEN", Arg: strings.TrimSpace(tag[1:])})
		case '/':
			ops = append(ops, Op{Kind: "SEC_CLOSE", Arg: strings.TrimSpace(tag[1:])})
		default:
			ops = append(ops, Op{Kind: "VAR_ESC", Arg: tag})
		}
	}
	return ops
}

func ParseMustache(tmpl string, partials map[string]string) []Op {
	return parseRec(tmpl, partials, 0)
}
"""
    gold_spec = """package main

import (
	"fmt"
	"strconv"
	"strings"
)

// SpecializeOps coalesces adjacent static literals and resolves section jump targets.
func SpecializeOps(raw []Op) []Op {
	ops := make([]Op, 0, len(raw))
	for _, op := range raw {
		if op.Kind == "LIT" {
			if op.Arg == "" {
				continue
			}
			if len(ops) > 0 && ops[len(ops)-1].Kind == "LIT" {
				ops[len(ops)-1].Arg += op.Arg
				continue
			}
		}
		ops = append(ops, op)
	}
	stack := make([]int, 0)
	for i := range ops {
		if ops[i].Kind == "SEC_OPEN" || ops[i].Kind == "INV_OPEN" {
			stack = append(stack, i)
		} else if ops[i].Kind == "SEC_CLOSE" && len(stack) > 0 {
			openIdx := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			ops[openIdx].Jump = i
			ops[i].Jump = openIdx
		}
	}
	return ops
}

func htmlEscape(s string) string {
	r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", "\\"", "&quot;")
	return r.Replace(s)
}

func lookup(stack []any, key string) (any, bool) {
	if key == "." {
		if len(stack) > 0 {
			return stack[len(stack)-1], true
		}
		return nil, false
	}
	parts := strings.Split(key, ".")
	for s := len(stack) - 1; s >= 0; s-- {
		cur := stack[s]
		ok := true
		for idx, p := range parts {
			m, isMap := cur.(map[string]any)
			if !isMap {
				ok = false
				break
			}
			v, exists := m[p]
			if !exists {
				if idx == 0 {
					ok = false
					break
				}
				return nil, false
			}
			cur = v
		}
		if ok {
			return cur, true
		}
	}
	return nil, false
}

func isTruthy(v any, ok bool) bool {
	if !ok || v == nil {
		return false
	}
	switch t := v.(type) {
	case bool:
		return t
	case string:
		return t != ""
	case float64:
		return t != 0
	case []any:
		return len(t) > 0
	case map[string]any:
		return len(t) > 0
	default:
		return true
	}
}

func fmtVal(v any) string {
	if v == nil {
		return ""
	}
	switch t := v.(type) {
	case string:
		return t
	case bool:
		if t {
			return "true"
		}
		return "false"
	case float64:
		if t == float64(int64(t)) {
			return strconv.FormatInt(int64(t), 10)
		}
		return strconv.FormatFloat(t, 'g', -1, 64)
	default:
		return fmt.Sprint(v)
	}
}

func execRange(ops []Op, start, end int, stack []any, b *strings.Builder) {
	for pc := start; pc < end; pc++ {
		op := ops[pc]
		switch op.Kind {
		case "LIT":
			b.WriteString(op.Arg)
		case "VAR_ESC":
			if v, ok := lookup(stack, op.Arg); ok && v != nil {
				b.WriteString(htmlEscape(fmtVal(v)))
			}
		case "VAR_RAW":
			if v, ok := lookup(stack, op.Arg); ok && v != nil {
				b.WriteString(fmtVal(v))
			}
		case "SEC_OPEN":
			closeIdx := op.Jump
			v, ok := lookup(stack, op.Arg)
			if isTruthy(v, ok) {
				if arr, isArr := v.([]any); isArr {
					for _, elem := range arr {
						execRange(ops, pc+1, closeIdx, append(stack, elem), b)
					}
				} else if m, isMap := v.(map[string]any); isMap {
					execRange(ops, pc+1, closeIdx, append(stack, m), b)
				} else {
					execRange(ops, pc+1, closeIdx, stack, b)
				}
			}
			pc = closeIdx
		case "INV_OPEN":
			closeIdx := op.Jump
			v, ok := lookup(stack, op.Arg)
			if !isTruthy(v, ok) {
				execRange(ops, pc+1, closeIdx, stack, b)
			}
			pc = closeIdx
		}
	}
}

func ExecResidual(ops []Op, ctx map[string]any) string {
	var b strings.Builder
	execRange(ops, 0, len(ops), []any{ctx}, &b)
	return b.String()
}
"""
    gold_main = starter_main
    pub_inputs = [
        {
            "template": "Hello {{! static note }}{{user.name}}! {{>badge}}{{#items}}[{{.}}]{{/items}}{{^items}}NONE{{/items}}",
            "partials": {"badge": "<{{&role}}>"},
            "contexts": [
                {"user": {"name": "A & B"}, "role": "admin", "items": ["x", "y"]},
                {"user": {"name": "C"}, "role": "guest", "items": []},
            ],
        },
        {
            "template": "Row:{{{raw}}}|{{esc}}|{{#nested}}{{outer}}:{{inner}}{{/nested}}",
            "partials": {},
            "contexts": [
                {"raw": "<b>1</b>", "esc": "<b>1</b>", "outer": "O", "nested": {"inner": "I"}},
                {"raw": "ok", "esc": "\"q\"", "outer": "Z", "nested": False},
            ],
        },
    ]
    priv_inputs = [
        {
            "template": "{{>hdr}}{{#rows}}({{id}}:{{>cell}}){{/rows}}{{^rows}}EMPTY{{/rows}}",
            "partials": {"hdr": "H:{{!ignored}}|", "cell": "{{val}}={{#flag}}Y{{/flag}}{{^flag}}N{{/flag}}"},
            "contexts": [
                {"rows": [{"id": 1, "val": "<a&b>", "flag": True}, {"id": 2, "val": "ok", "flag": False}]},
                {"rows": []},
                {"rows": [{"id": 9, "val": "\"x\"", "flag": True}]},
            ],
        },
        {
            "template": "{{#a}}{{#b}}{{x}}/{{y}}{{/b}}{{^b}}no-b{{/b}}{{/a}}{{^a}}no-a{{/a}}",
            "partials": {},
            "contexts": [
                {"a": {"x": 10, "b": [{"y": 1}, {"y": 2}]}},
                {"a": {"x": 10, "b": []}},
                {"a": None},
            ],
        },
    ]
    return {
        "slug": "cbroglie/mustache",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2a_mustache_f23_go",
        "lang": "go",
        "starter": {"parser.go": starter_parser, "specializer.go": starter_spec, "main.go": starter_main},
        "gold": {"parser.go": gold_parser, "specializer.go": gold_spec, "main.go": gold_main},
        "contract": contract_go("main.go"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-module Mustache template specializer in Go alongside upstream `cbroglie/mustache` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `parser.go`: `Op{Kind, Arg, Jump}` and `ParseMustache(tmpl string, partials map[string]string) []Op`.\n"
            "- `specializer.go`: `SpecializeOps(ops []Op) []Op` and `ExecResidual(ops []Op, ctx map[string]any) string`.\n"
            "- `main.go`: reads JSON `{template, partials, contexts}` from stdin and writes JSON `{\"ir\": ops, \"rendered\": [...]}`.\n\n"
            "### Specialization & Semantics Specification\n"
            "- At specialization time (`ParseMustache` + `SpecializeOps`): inline partials (`{{>name}}`), strip comments (`{{! ... }}`), coalesce adjacent non-empty `LIT` ops, emit op kinds `LIT`, `VAR_ESC` (`{{k}}`), `VAR_RAW` (`{{{k}}}` / `{{&k}}`), `SEC_OPEN` (`{{#k}}`), `INV_OPEN` (`{{^k}}`), `SEC_CLOSE` (`{{/k}}`), and link each `SEC_OPEN`/`INV_OPEN` to its matching `SEC_CLOSE` via `Jump` (both directions).\n"
            "- Residual execution (`ExecResidual`): dotted path lookup across context stack, `.` current item lookup, HTML escaping (`& < > \"`) on `VAR_ESC`, list/object/boolean section semantics, and inverted sections."
        ),
        "think_design": "I will implement recursive partial-inlining and comment-stripping Mustache parsing in `parser.go`, literal coalescing + jump-target linking + context-stack residual execution in `specializer.go`, and verify against all public cases.",
        "summary": "Implemented multi-module Mustache F2/F3 specializer across `parser.go` and `specializer.go`, passing all IR specialization and rendering checks.",
    }


# =============================================================================
# Task 14 (2A, dev, Python): jg-rp/liquid — Liquid F2/F3 Compiler-Generator
# =============================================================================

def _spec_2a_py_liquid() -> dict[str, Any]:
    starter_ast = """def parse_liquid(template: str):
    return [("LIT", template)]
"""
    starter_spec = """def specialize_to_python(ast_nodes, static_env: dict):
    code = "def render(ctx):\\n    return ''\\n"
    return code, {"folded_literals": 0, "eliminated_branches": 0}
"""
    starter_main = """import json, sys
from ast_ir import parse_liquid
from specializer import specialize_to_python

req = json.loads(sys.stdin.read())
ast_nodes = parse_liquid(req["template"])
code, stats = specialize_to_python(ast_nodes, req.get("static_env") or {})
# Execute emitted standalone residual Python module in a clean isolated namespace
ns = {"__builtins__": {"str": str, "len": len, "list": list, "dict": dict, "int": int, "float": float, "bool": bool, "isinstance": isinstance}}
exec(compile(code, "<residual_liquid>", "exec"), ns)
render_fn = ns["render"]
rendered = [render_fn(c) for c in req["contexts"]]
print(json.dumps({
    "folded_literals": stats["folded_literals"],
    "eliminated_branches": stats["eliminated_branches"],
    "has_parser_call": ("parse_liquid" in code),
    "rendered": rendered,
}, sort_keys=True))
"""
    gold_ast = """import re

TAG_RE = re.compile(r"(\\{\\{.*?\\}\\}|\\{%.*?%\\})", re.DOTALL)

def _parse_expr(raw: str):
    parts = [p.strip() for p in raw.split("|")]
    base = parts[0]
    filters = []
    for f in parts[1:]:
        if ":" in f:
            fname, arg_str = f.split(":", 1)
            args = [a.strip() for a in arg_str.split(",")]
            filters.append((fname.strip(), args))
        else:
            filters.append((f.strip(), []))
    return (base, filters)

def parse_liquid(template: str):
    tokens = TAG_RE.split(template)
    def parse_seq(idx, stop_tags):
        nodes = []
        while idx < len(tokens):
            tok = tokens[idx]
            idx += 1
            if not tok:
                continue
            if tok.startswith("{{") and tok.endswith("}}"):
                nodes.append(("OUT", _parse_expr(tok[2:-2].strip())))
            elif tok.startswith("{%") and tok.endswith("%}"):
                body = tok[2:-2].strip()
                parts = body.split(None, 1)
                head = parts[0]
                rest = parts[1].strip() if len(parts) > 1 else ""
                if head in stop_tags:
                    return nodes, head, rest, idx
                if head == "if":
                    branches = []
                    cur_cond = rest
                    else_nodes = []
                    while True:
                        b_nodes, hit, hit_rest, idx = parse_seq(idx, {"elsif", "else", "endif"})
                        branches.append((cur_cond, b_nodes))
                        if hit == "elsif":
                            cur_cond = hit_rest
                        elif hit == "else":
                            else_nodes, _hit2, _hr2, idx = parse_seq(idx, {"endif"})
                            break
                        else:
                            break
                    nodes.append(("IF", branches, else_nodes))
                elif head == "for":
                    var_name, col_expr = [x.strip() for x in rest.split(" in ", 1)]
                    body_nodes, _hit, _hr, idx = parse_seq(idx, {"endfor"})
                    nodes.append(("FOR", var_name, col_expr, body_nodes))
                elif head == "assign":
                    lhs, rhs = [x.strip() for x in rest.split("=", 1)]
                    nodes.append(("ASSIGN", lhs, _parse_expr(rhs)))
            else:
                nodes.append(("LIT", tok))
        return nodes, "", "", idx

    ast, _, _, _ = parse_seq(0, set())
    return ast
"""
    gold_spec = """def _parse_lit(token: str):
    if (len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"')):
        return True, token[1:-1]
    if token == "true":
        return True, True
    if token == "false":
        return True, False
    try:
        return True, int(token)
    except ValueError:
        return False, None

def _apply_filter(val, fname, args):
    fns = {
        "upcase": lambda v, a: str(v).upper(),
        "downcase": lambda v, a: str(v).lower(),
        "strip": lambda v, a: str(v).strip(),
        "size": lambda v, a: len(v) if v is not None else 0,
        "default": lambda v, a: a[0] if (v is None or v == "" or v == []) else v,
        "join": lambda v, a: (a[0] if a else ",").join(str(x) for x in (v or [])),
        "replace": lambda v, a: str(v).replace(a[0], a[1]),
    }
    fn = fns.get(fname)
    return fn(val, args) if fn else val

def _try_static_val(base: str, static_env: dict):
    is_lit, lv = _parse_lit(base)
    if is_lit:
        return True, lv
    parts = base.split(".")
    if parts[0] not in static_env:
        return False, None
    cur = static_env[parts[0]]
    for p in parts[1:]:
        if not (isinstance(cur, dict) and p in cur):
            return False, None
        cur = cur[p]
    return True, cur

def _try_static_expr(expr, static_env: dict):
    base, filters = expr
    ok, val = _try_static_val(base, static_env)
    if not ok:
        return False, None
    for fname, raw_args in filters:
        resolved = [_try_static_val(ra, static_env) for ra in raw_args]
        if not all(r[0] for r in resolved):
            return False, None
        val = _apply_filter(val, fname, [r[1] for r in resolved])
    return True, val

def _try_static_cond(cond: str, static_env: dict):
    for op in ("==", "!="):
        if op in cond:
            l, r = [x.strip() for x in cond.split(op, 1)]
            lok, lv = _try_static_val(l, static_env)
            rok, rv = _try_static_val(r, static_env)
            return (True, (lv == rv if op == "==" else lv != rv)) if (lok and rok) else (False, None)
    ok, v = _try_static_val(cond.strip(), static_env)
    return (True, bool(v)) if ok else (False, None)

def _py_val(base: str, local_vars: set[str]):
    is_lit, lv = _parse_lit(base)
    if is_lit:
        return repr(lv)
    parts = base.split(".")
    if parts[0] in local_vars:
        cur = f"_loc[{parts[0]!r}]"
    else:
        cur = f"_get(ctx, {parts[0]!r})"
    for p in parts[1:]:
        cur = f"_get({cur}, {p!r})"
    return cur

def _py_expr(expr, local_vars: set[str]):
    base, filters = expr
    code = _py_val(base, local_vars)
    for fname, raw_args in filters:
        a_codes = ", ".join(_py_val(a, local_vars) for a in raw_args)
        code = f"_flt({code}, {fname!r}, [{a_codes}])"
    return code

def _py_cond(cond: str, local_vars: set[str]):
    for op in ("==", "!="):
        if op in cond:
            l, r = [x.strip() for x in cond.split(op, 1)]
            return f"({_py_val(l, local_vars)} {op} {_py_val(r, local_vars)})"
    return f"bool({_py_val(cond.strip(), local_vars)})"

def specialize_to_python(ast_nodes, static_env: dict):
    stats = {"folded_literals": 0, "eliminated_branches": 0}
    lines = [
        "def _get(obj, key):",
        "    if isinstance(obj, dict):",
        "        return obj.get(key)",
        "    return None",
        "def _flt(val, fname, args):",
        "    if fname == 'upcase': return str(val).upper()",
        "    if fname == 'downcase': return str(val).lower()",
        "    if fname == 'strip': return str(val).strip()",
        "    if fname == 'size': return len(val) if val is not None else 0",
        "    if fname == 'default': return args[0] if (val is None or val == '' or val == []) else val",
        "    if fname == 'join': return (args[0] if args else ',').join(str(x) for x in (val or []))",
        "    if fname == 'replace': return str(val).replace(args[0], args[1])",
        "    return val",
        "def render(ctx):",
        "    _out = []",
        "    _loc = {}",
    ]

    def emit(nodes, indent: int, senv: dict, lvars: set[str]):
        pad = " " * indent
        for node in nodes:
            kind = node[0]
            if kind == "LIT":
                lines.append(f"{pad}_out.append({node[1]!r})")
            elif kind == "OUT":
                ok, val = _try_static_expr(node[1], senv)
                if ok:
                    stats["folded_literals"] += 1
                    lines.append(f"{pad}_out.append({str(val)!r})")
                else:
                    lines.append(f"{pad}_v = {_py_expr(node[1], lvars)}")
                    lines.append(f"{pad}_out.append('' if _v is None else str(_v))")
            elif kind == "ASSIGN":
                lhs, rhs = node[1], node[2]
                ok, val = _try_static_expr(rhs, senv)
                if ok:
                    stats["folded_literals"] += 1
                    senv = {**senv, lhs: val}
                else:
                    lvars = set(lvars) | {lhs}
                    lines.append(f"{pad}_loc[{lhs!r}] = {_py_expr(rhs, lvars)}")
            elif kind == "IF":
                branches, else_nodes = node[1], node[2]
                # Try static resolution of leading branches
                resolved = False
                rem_branches = []
                for idx_b, (cond, bnodes) in enumerate(branches):
                    ok, truth = _try_static_cond(cond, senv)
                    if ok:
                        stats["eliminated_branches"] += 1
                        if truth:
                            # Remaining branches + else are dead!
                            stats["eliminated_branches"] += (len(branches) - 1 - idx_b) + (1 if else_nodes else 0)
                            emit(bnodes, indent, senv, lvars)
                            resolved = True
                            break
                        else:
                            continue
                    else:
                        rem_branches.append((cond, bnodes))
                if not resolved:
                    if not rem_branches:
                        if else_nodes:
                            emit(else_nodes, indent, senv, lvars)
                    else:
                        for bi, (cond, bnodes) in enumerate(rem_branches):
                            kw = "if" if bi == 0 else "elif"
                            lines.append(f"{pad}{kw} {_py_cond(cond, lvars)}:")
                            if bnodes:
                                emit(bnodes, indent + 4, senv, lvars)
                            else:
                                lines.append(f"{pad}    pass")
                        if else_nodes:
                            lines.append(f"{pad}else:")
                            emit(else_nodes, indent + 4, senv, lvars)
            elif kind == "FOR":
                vname, col_expr, bnodes = node[1], node[2], node[3]
                ok, col_val = _try_static_val(col_expr, senv)
                if ok and isinstance(col_val, list):
                    for item in col_val:
                        emit(bnodes, indent, {**senv, vname: item}, lvars)
                else:
                    lines.append(f"{pad}for _it_{vname} in ({_py_val(col_expr, lvars)} or []):")
                    lines.append(f"{pad}    _loc[{vname!r}] = _it_{vname}")
                    emit(bnodes, indent + 4, {k: v for k, v in senv.items() if k != vname}, set(lvars) | {vname})

    emit(ast_nodes, 4, dict(static_env), set())
    lines.append("    return ''.join(_out)")
    return "\\n".join(lines) + "\\n", stats
"""
    pub_inputs = [
        {
            "template": "{% assign title = site | upcase %}{{ title }}:{% if mode == 'prod' %}PROD{% elsif mode == 'dev' %}DEV{% else %}OTHER{% endif %}|{% for x in items %}[{{ x | strip | downcase }}]{% endfor %}",
            "static_env": {"site": "acme", "mode": "prod"},
            "contexts": [
                {"items": [" A ", "B"]},
                {"items": []},
            ],
        },
        {
            "template": "{% if show_hdr %}HDR:{% endif %}{{ user.name | default: 'anon' }}|{{ tags | join: '-' }}",
            "static_env": {"show_hdr": False},
            "contexts": [
                {"user": {"name": "Sam"}, "tags": ["a", "b"]},
                {"user": {}, "tags": ["z"]},
            ],
        },
    ]
    priv_inputs = [
        {
            "template": "{% assign p = env | replace: '-', '_' | upcase %}{{ p }}|{% if tier == 'gold' %}G{% elsif tier == 'silver' %}S{% else %}B{% endif %}|{% for k in keys %}{{ k }}={{ val | default: '0' }};{% endfor %}",
            "static_env": {"env": "us-east", "tier": "silver", "keys": ["k1", "k2"]},
            "contexts": [
                {"val": "42"},
                {"val": ""},
            ],
        },
        {
            "template": "{% if dyn %}D1:{{ name | size }}{% else %}D0:{{ static_tag | downcase }}{% endif %}",
            "static_env": {"static_tag": "FALLBACK"},
            "contexts": [
                {"dyn": True, "name": "hello"},
                {"dyn": False, "name": "ignored"},
            ],
        },
    ]
    return {
        "slug": "jg-rp/liquid",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "2a_liquid_f23_py",
        "lang": "python",
        "starter": {"ast_ir.py": starter_ast, "specializer.py": starter_spec, "main.py": starter_main},
        "gold": {"ast_ir.py": gold_ast, "specializer.py": gold_spec, "main.py": starter_main},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-module Liquid template compiler-generator (F2/F3 specializer) in Python alongside upstream `jg-rp/liquid` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `ast_ir.py`: `parse_liquid(template: str)` parsing literals, `{{ expr | filter... }}`, `{% if ... %}/{% elsif ... %}/{% else %}/{% endif %}`, `{% for v in col %}/{% endfor %}`, and `{% assign v = expr %}`.\n"
            "- `specializer.py`: `specialize_to_python(ast_nodes, static_env: dict) -> (code: str, stats: dict)` emitting standalone Python defining `render(ctx)` with zero references to `parse_liquid`.\n"
            "- `main.py`: executes the emitted Python code in an isolated namespace on all dynamic `contexts` and prints JSON `{folded_literals, eliminated_branches, has_parser_call, rendered}`.\n\n"
            "### Specialization Rules\n"
            "- Statically fold `assign` and `{{ ... }}` expressions whose inputs are in `static_env` or literals (incrementing `folded_literals`).\n"
            "- Statically eliminate `if`/`elsif`/`else` branches whose conditions resolve against `static_env` (counting every statically resolved or dead-eliminated branch in `eliminated_branches`).\n"
            "- Statically unroll `for` loops over lists known in `static_env`.\n"
            "- Support filters: `upcase`, `downcase`, `strip`, `size`, `default`, `join`, `replace`."
        ),
        "think_design": "I will implement the Liquid template parser in `ast_ir.py` and a partial-evaluation Python code generator in `specializer.py` that folds static expressions/filters, eliminates static branches, unrolls static loops, and emits standalone `render(ctx)` code.",
        "summary": "Implemented multi-module Liquid F2/F3 compiler-generator across `ast_ir.py` and `specializer.py` with static folding, branch elimination, and isolated residual execution.",
    }


# =============================================================================
# Task 15 (2B, train, Python): facelessuser/wcmatch — Glob F2/F3 Compiler-Generator
# =============================================================================

def _spec_2b_py_wcmatch() -> dict[str, Any]:
    starter_ir = """def expand_braces(pattern: str) -> list[str]:
    return [pattern]

def compile_pattern_ir(patterns: list[str]) -> list[dict]:
    return [{"neg": False, "raw": p} for p in patterns]
"""
    starter_gen = """def emit_matcher_python(rules: list[dict]) -> str:
    return "def match_all(paths):\\n    return [False for _ in paths]\\n"
"""
    starter_main = """import json, re, sys
from pattern_ir import compile_pattern_ir
from compiler_gen import emit_matcher_python

req = json.loads(sys.stdin.read())
rules = compile_pattern_ir(req["patterns"])
code = emit_matcher_python(rules)
ns = {"__builtins__": {"bool": bool, "list": list, "any": any, "all": all}, "re": re}
exec(compile(code, "<residual_glob>", "exec"), ns)
matches = ns["match_all"](req["paths"])
print(json.dumps({
    "expanded_count": len(rules),
    "has_compiler_call": ("compile_pattern_ir" in code),
    "matches": matches,
}, sort_keys=True))
"""
    gold_ir = """def expand_braces(pattern: str) -> list[str]:
    # Expand top-level {a,b,c} recursively
    depth = 0
    start = -1
    for i, ch in enumerate(pattern):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                prefix = pattern[:start]
                suffix = pattern[i + 1:]
                inner = pattern[start + 1:i]
                parts = []
                cur = []
                d2 = 0
                for c in inner:
                    if c == "{":
                        d2 += 1
                        cur.append(c)
                    elif c == "}":
                        d2 -= 1
                        cur.append(c)
                    elif c == "," and d2 == 0:
                        parts.append("".join(cur))
                        cur = []
                    else:
                        cur.append(c)
                parts.append("".join(cur))
                out = []
                for p in parts:
                    out.extend(expand_braces(prefix + p + suffix))
                return out
    return [pattern]

def glob_to_regex(pat: str) -> str:
    i, n = 0, len(pat)
    res = ["^"]
    while i < n:
        c = pat[i]
        if c == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    res.append("(?:.+/)?")
                    i += 3
                else:
                    res.append(".*")
                    i += 2
            else:
                res.append("[^/]*")
                i += 1
        elif c == "?":
            res.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                res.append(r"\\[")
                i += 1
            else:
                inner = pat[i + 1:j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                res.append("[" + inner + "]")
                i = j + 1
        else:
            if c in ".^$+()|\\\\{}":
                res.append("\\\\" + c)
            else:
                res.append(c)
            i += 1
    res.append("$")
    return "".join(res)

def compile_pattern_ir(patterns: list[str]) -> list[dict]:
    rules = []
    for raw in patterns:
        neg = raw.startswith("!")
        body = raw[1:] if neg else raw
        for exp in expand_braces(body):
            rules.append({"neg": neg, "glob": exp, "regex": glob_to_regex(exp)})
    return rules
"""
    gold_gen = """def emit_matcher_python(rules: list[dict]) -> str:
    lines = []
    pos_idx = []
    neg_idx = []
    for i, r in enumerate(rules):
        lines.append(f"_R{i} = re.compile({r['regex']!r})")
        if r["neg"]:
            neg_idx.append(i)
        else:
            pos_idx.append(i)
    lines.append("def _match_one(p):")
    if not pos_idx:
        lines.append("    return False")
    else:
        pos_expr = " or ".join(f"(_R{i}.match(p) is not None)" for i in pos_idx)
        lines.append(f"    if not ({pos_expr}):")
        lines.append("        return False")
        if neg_idx:
            neg_expr = " or ".join(f"(_R{i}.match(p) is not None)" for i in neg_idx)
            lines.append(f"    if ({neg_expr}):")
            lines.append("        return False")
        lines.append("    return True")
    lines.append("def match_all(paths):")
    lines.append("    return [_match_one(p) for p in paths]")
    return "\\n".join(lines) + "\\n"
"""
    pub_inputs = [
        {
            "patterns": ["src/**/*.{c,h}", "!src/**/test_*.c"],
            "paths": ["src/a.c", "src/sub/b.h", "src/sub/test_x.c", "doc/a.c", "src/x.py"],
        },
        {
            "patterns": ["lib/mod_[0-9]?.{py,go}", "!lib/mod_00.py"],
            "paths": ["lib/mod_1a.py", "lib/mod_9z.go", "lib/mod_00.py", "lib/mod_aa.py", "lib/mod_123.py"],
        },
    ]
    priv_inputs = [
        {
            "patterns": ["pkg/**/{core,util}/[!_]*.{rs,toml}", "!pkg/**/legacy/**"],
            "paths": ["pkg/core/a.rs", "pkg/x/util/b.toml", "pkg/core/_priv.rs", "pkg/legacy/core/a.rs", "pkg/util/c.txt"],
        },
        {
            "patterns": ["{a,b}/**/[a-c][!0-9].txt", "!b/**/b?.txt"],
            "paths": ["a/az.txt", "a/d/e/cx.txt", "a/a5.txt", "b/bx.txt", "b/sub/ay.txt"],
        },
    ]
    return {
        "slug": "Keats/tera",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2b_glob_f23_py",
        "lang": "python",
        "starter": {"pattern_ir.py": starter_ir, "compiler_gen.py": starter_gen, "main.py": starter_main},
        "gold": {"pattern_ir.py": gold_ir, "compiler_gen.py": gold_gen, "main.py": starter_main},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-module glob/wildcard compiler-generator in Python alongside upstream `Keats/tera` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `pattern_ir.py`: `expand_braces(pattern)` and `compile_pattern_ir(patterns)` expanding `{a,b}` braces, negation (`!pattern`), `**/`, `*`, `?`, `[...]`, `[!...]`, and compiling each expanded rule.\n"
            "- `compiler_gen.py`: `emit_matcher_python(rules)` emitting standalone Python source defining `match_all(paths)` with precompiled pattern checks and no calls back into `pattern_ir`.\n"
            "- `main.py`: executes the emitted Python source in an isolated namespace and prints JSON `{expanded_count, has_compiler_call, matches}`.\n\n"
            "### Semantics\n"
            "- A path matches iff it matches at least one positive expanded pattern and matches zero negated (`!`) expanded patterns."
        ),
        "think_design": "I will implement recursive brace expansion and glob-to-regex compilation (`**/`, `*`, `?`, `[!...]`) in `pattern_ir.py` and emit a standalone precompiled Python matcher module in `compiler_gen.py`.",
        "summary": "Implemented multi-module glob F2/F3 compiler-generator across `pattern_ir.py` and `compiler_gen.py`, passing all brace, globstar, character-class, and negation checks.",
    }


# =============================================================================
# Task 16 (2B, train, Go): dlclark/regexp2 — Regex-to-Minimal-DFA Compiler-Generator
# =============================================================================

def _spec_2b_go_regexp2() -> dict[str, Any]:
    starter_nfa = """package main

type Dfa struct {
	Start  int
	Accept []bool
	Trans  []map[byte]int
}

func CompileRegexToDfa(pattern string) Dfa {
	return Dfa{Start: 0, Accept: []bool{false}, Trans: []map[byte]int{{}}}
}
"""
    starter_gen = """package main

func RunDfa(d Dfa, s string) bool {
	st := d.Start
	for i := 0; i < len(s); i++ {
		nxt, ok := d.Trans[st][s[i]]
		if !ok {
			return false
		}
		st = nxt
	}
	return d.Accept[st]
}
"""
    starter_main = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Pattern string   `json:"pattern"`
	Inputs  []string `json:"inputs"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	dfa := CompileRegexToDfa(req.Pattern)
	matches := make([]bool, len(req.Inputs))
	for i, s := range req.Inputs {
		matches[i] = RunDfa(dfa, s)
	}
	b, _ := json.Marshal(map[string]any{
		"dfa_states": len(dfa.Accept),
		"matches":    matches,
	})
	fmt.Println(string(b))
}
"""
    gold_nfa = """package main

import "sort"

type Dfa struct {
	Start  int
	Accept []bool
	Trans  []map[byte]int
}

type nfaEdge struct {
	eps bool
	ch  byte
	to  int
}

type nfaBuilder struct {
	edges [][]nfaEdge
}

func (b *nfaBuilder) newState() int {
	id := len(b.edges)
	b.edges = append(b.edges, nil)
	return id
}

func (b *nfaBuilder) addEps(u, v int) {
	b.edges[u] = append(b.edges[u], nfaEdge{eps: true, to: v})
}

func (b *nfaBuilder) addChar(u int, ch byte, v int) {
	b.edges[u] = append(b.edges[u], nfaEdge{ch: ch, to: v})
}

type frag struct{ start, end int }

type rxParser struct {
	s   string
	pos int
	b   *nfaBuilder
}

func (p *rxParser) parseAlt() frag {
	left := p.parseConcat()
	for p.pos < len(p.s) && p.s[p.pos] == '|' {
		p.pos++
		right := p.parseConcat()
		s := p.b.newState()
		e := p.b.newState()
		p.b.addEps(s, left.start)
		p.b.addEps(s, right.start)
		p.b.addEps(left.end, e)
		p.b.addEps(right.end, e)
		left = frag{s, e}
	}
	return left
}

func (p *rxParser) parseConcat() frag {
	var parts []frag
	for p.pos < len(p.s) && p.s[p.pos] != ')' && p.s[p.pos] != '|' {
		parts = append(parts, p.parseQuant())
	}
	if len(parts) == 0 {
		s := p.b.newState()
		e := p.b.newState()
		p.b.addEps(s, e)
		return frag{s, e}
	}
	cur := parts[0]
	for _, nxt := range parts[1:] {
		p.b.addEps(cur.end, nxt.start)
		cur = frag{cur.start, nxt.end}
	}
	return cur
}

func (p *rxParser) parseQuant() frag {
	f := p.parseAtom()
	for p.pos < len(p.s) {
		ch := p.s[p.pos]
		if ch == '*' || ch == '+' || ch == '?' {
			p.pos++
			s := p.b.newState()
			e := p.b.newState()
			p.b.addEps(s, f.start)
			p.b.addEps(f.end, e)
			if ch == '*' || ch == '?' {
				p.b.addEps(s, e)
			}
			if ch == '*' || ch == '+' {
				p.b.addEps(f.end, f.start)
			}
			f = frag{s, e}
		} else {
			break
		}
	}
	return f
}

func (p *rxParser) parseAtom() frag {
	ch := p.s[p.pos]
	if ch == '(' {
		p.pos++
		f := p.parseAlt()
		if p.pos < len(p.s) && p.s[p.pos] == ')' {
			p.pos++
		}
		return f
	}
	if ch == '[' {
		p.pos++
		s := p.b.newState()
		e := p.b.newState()
		for p.pos < len(p.s) && p.s[p.pos] != ']' {
			lo := p.s[p.pos]
			p.pos++
			if p.pos+1 < len(p.s) && p.s[p.pos] == '-' && p.s[p.pos+1] != ']' {
				p.pos++
				hi := p.s[p.pos]
				p.pos++
				for c := lo; c <= hi; c++ {
					p.b.addChar(s, c, e)
				}
			} else {
				p.b.addChar(s, lo, e)
			}
		}
		if p.pos < len(p.s) && p.s[p.pos] == ']' {
			p.pos++
		}
		return frag{s, e}
	}
	p.pos++
	s := p.b.newState()
	e := p.b.newState()
	p.b.addChar(s, ch, e)
	return frag{s, e}
}

func epsClosure(edges [][]nfaEdge, seeds []int) []int {
	seen := make([]bool, len(edges))
	stack := make([]int, 0, len(seeds))
	for _, s := range seeds {
		if !seen[s] {
			seen[s] = true
			stack = append(stack, s)
		}
	}
	for len(stack) > 0 {
		u := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, ed := range edges[u] {
			if ed.eps && !seen[ed.to] {
				seen[ed.to] = true
				stack = append(stack, ed.to)
			}
		}
	}
	out := make([]int, 0)
	for i, ok := range seen {
		if ok {
			out = append(out, i)
		}
	}
	return out
}

func setKey(states []int) string {
	b := make([]byte, 0, len(states)*3)
	for _, s := range states {
		b = append(b, byte(s>>8), byte(s&0xff), ',')
	}
	return string(b)
}

func CompileRegexToDfa(pattern string) Dfa {
	nb := &nfaBuilder{}
	pr := &rxParser{s: pattern, b: nb}
	f := pr.parseAlt()

	startSet := epsClosure(nb.edges, []int{f.start})
	idMap := map[string]int{setKey(startSet): 0}
	sets := [][]int{startSet}
	trans := []map[byte]int{{}}
	accept := []bool{false}
	for _, st := range startSet {
		if st == f.end {
			accept[0] = true
		}
	}
	for idx := 0; idx < len(sets); idx++ {
		cur := sets[idx]
		byChar := map[byte][]int{}
		for _, u := range cur {
			for _, ed := range nb.edges[u] {
				if !ed.eps {
					byChar[ed.ch] = append(byChar[ed.ch], ed.to)
				}
			}
		}
		chars := make([]int, 0, len(byChar))
		for c := range byChar {
			chars = append(chars, int(c))
		}
		sort.Ints(chars)
		for _, ci := range chars {
			c := byte(ci)
			nxt := epsClosure(nb.edges, byChar[c])
			k := setKey(nxt)
			nid, ok := idMap[k]
			if !ok {
				nid = len(sets)
				idMap[k] = nid
				sets = append(sets, nxt)
				trans = append(trans, map[byte]int{})
				acc := false
				for _, st := range nxt {
					if st == f.end {
						acc = true
					}
				}
				accept = append(accept, acc)
			}
			trans[idx][c] = nid
		}
	}
	return MinimizeDfa(Dfa{Start: 0, Accept: accept, Trans: trans})
}
"""
    gold_gen = """package main

import (
	"fmt"
	"sort"
	"strings"
)

func MinimizeDfa(d Dfa) Dfa {
	n := len(d.Accept)
	part := make([]int, n)
	for i := 0; i < n; i++ {
		if d.Accept[i] {
			part[i] = 1
		}
	}
	for {
		sigMap := map[string]int{}
		nextPart := make([]int, n)
		nextId := 0
		for i := 0; i < n; i++ {
			keys := make([]int, 0, len(d.Trans[i]))
			for c := range d.Trans[i] {
				keys = append(keys, int(c))
			}
			sort.Ints(keys)
			var sb strings.Builder
			sb.WriteString(fmt.Sprintf("%d:", part[i]))
			for _, c := range keys {
				sb.WriteString(fmt.Sprintf("%d=%d,", c, part[d.Trans[i][byte(c)]]))
			}
			sig := sb.String()
			id, ok := sigMap[sig]
			if !ok {
				id = nextId
				sigMap[sig] = id
				nextId++
			}
			nextPart[i] = id
		}
		same := true
		for i := 0; i < n; i++ {
			if nextPart[i] != part[i] {
				same = false
				break
			}
		}
		part = nextPart
		if same {
			break
		}
	}
	// Canonical BFS renumbering from start state
	numC := 0
	for _, p := range part {
		if p+1 > numC {
			numC = p + 1
		}
	}
	rep := make([]int, numC)
	for i := range rep {
		rep[i] = -1
	}
	for i, p := range part {
		if rep[p] == -1 {
			rep[p] = i
		}
	}
	newAccept := make([]bool, numC)
	newTrans := make([]map[byte]int, numC)
	for c := 0; c < numC; c++ {
		r := rep[c]
		newAccept[c] = d.Accept[r]
		m := map[byte]int{}
		for ch, to := range d.Trans[r] {
			m[ch] = part[to]
		}
		newTrans[c] = m
	}
	return Dfa{Start: part[d.Start], Accept: newAccept, Trans: newTrans}
}

func RunDfa(d Dfa, s string) bool {
	st := d.Start
	for i := 0; i < len(s); i++ {
		nxt, ok := d.Trans[st][s[i]]
		if !ok {
			return false
		}
		st = nxt
	}
	return d.Accept[st]
}
"""
    pub_inputs = [
        {"pattern": "(a|b)*abb", "inputs": ["abb", "aabb", "babb", "aba", "ab", ""]},
        {"pattern": "[a-z]+[0-9]?(_[a-z]+)*", "inputs": ["foo", "bar9_baz", "x_y_z", "9abc", "a__b", ""]},
    ]
    priv_inputs = [
        {"pattern": "(ab|aba)*c+", "inputs": ["c", "abc", "abac", "ababaccc", "ab", "abba"]},
        {"pattern": "(0|1(01*0)*1)+", "inputs": ["0", "11", "110", "1001", "10", "101", "1111"]},
    ]
    return {
        "slug": "noirbizarre/gonja",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2b_regex_dfa_go",
        "lang": "go",
        "starter": {"nfa_ir.go": starter_nfa, "compiler_gen.go": starter_gen, "main.go": starter_main},
        "gold": {"nfa_ir.go": gold_nfa, "compiler_gen.go": gold_gen, "main.go": starter_main},
        "contract": contract_go("main.go"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-module Regex-to-Minimal-DFA compiler-generator in Go alongside upstream `noirbizarre/gonja` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `nfa_ir.go`: `Dfa{Start, Accept, Trans}` and `CompileRegexToDfa(pattern string) Dfa` supporting literals, concatenation, `|`, `(...)`, `*`, `+`, `?`, and `[a-z]` character classes.\n"
            "- `compiler_gen.go`: DFA state minimization (`MinimizeDfa`) and residual execution `RunDfa(d Dfa, s string) bool`.\n"
            "- `main.go`: reads JSON `{pattern, inputs}` and outputs JSON `{\"dfa_states\": len(dfa.Accept), \"matches\": [...]}`.\n\n"
            "### Requirements\n"
            "- The compiled DFA must be strictly minimized (exact minimal reachable state count, e.g. 4 states for `(a|b)*abb`) and match full strings exactly."
        ),
        "think_design": "I will implement Thompson NFA construction and subset-construction determinization in `nfa_ir.go`, partition-refinement DFA minimization and DFA execution in `compiler_gen.go`, and verify minimal state counts and matches.",
        "summary": "Implemented Regex-to-Minimal-DFA compiler-generator across `nfa_ir.go` and `compiler_gen.go`, matching both minimal state counts and all test inputs.",
    }


# =============================================================================
# Task 17 (2C, train, Rust): Knetic/govaluate — Expression Partial Evaluator
# =============================================================================

def _spec_2c_rust_govaluate() -> dict[str, Any]:
    starter_ir = """#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    Bool(bool),
    Var(String),
    Bin(String, Box<Expr>, Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
}

pub fn parse_expr(src: &str) -> Expr {
    Expr::Var(src.trim().to_string())
}

pub fn to_sexpr(e: &Expr) -> String {
    match e {
        Expr::Int(v) => v.to_string(),
        Expr::Bool(b) => if *b { "true".into() } else { "false".into() },
        Expr::Var(s) => s.clone(),
        Expr::Bin(op, l, r) => format!("({} {} {})", op, to_sexpr(l), to_sexpr(r)),
        Expr::If(c, t, f) => format!("(if {} {} {})", to_sexpr(c), to_sexpr(t), to_sexpr(f)),
    }
}
"""
    starter_peval = """use crate::expr_ir::Expr;
use std::collections::BTreeMap;

pub fn partial_eval(e: &Expr, _static_env: &BTreeMap<String, i64>) -> Expr {
    e.clone()
}

pub fn eval_residual(_e: &Expr, _dyn_env: &BTreeMap<String, i64>) -> i64 {
    0
}
"""
    starter_main = """mod expr_ir;
mod peval;

use std::collections::BTreeMap;
use std::io::Read;

fn parse_env(line: &str) -> BTreeMap<String, i64> {
    let mut m = BTreeMap::new();
    for pair in line.split(',') {
        let p = pair.trim();
        if let Some((k, v)) = p.split_once('=') {
            if let Ok(iv) = v.trim().parse::<i64>() {
                m.insert(k.trim().to_string(), iv);
            }
        }
    }
    m
}

fn main() {
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).unwrap();
    let lines: Vec<&str> = buf.lines().collect();
    let expr_src = lines.get(0).copied().unwrap_or("0");
    let static_env = parse_env(lines.get(1).copied().unwrap_or(""));
    let ast = expr_ir::parse_expr(expr_src);
    let resid = peval::partial_eval(&ast, &static_env);
    let mut results = Vec::new();
    for line in lines.iter().skip(2) {
        if line.trim().is_empty() { continue; }
        let denv = parse_env(line);
        results.push(peval::eval_residual(&resid, &denv).to_string());
    }
    let sexpr = expr_ir::to_sexpr(&resid).replace('"', "\\\\\\"");
    println!("{{\\"residual_expr\\":\\"{}\\",\\"results\\":[{}]}}", sexpr, results.join(","));
}
"""
    gold_ir = """#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    Bool(bool),
    Var(String),
    Bin(String, Box<Expr>, Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Int(i64),
    Ident(String),
    Op(String),
    LParen,
    RParen,
    QMark,
    Colon,
}

fn tokenize(s: &str) -> Vec<Tok> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c.is_ascii_digit() {
            let st = i;
            while i < b.len() && (b[i] as char).is_ascii_digit() { i += 1; }
            out.push(Tok::Int(s[st..i].parse().unwrap()));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            out.push(Tok::Ident(s[st..i].to_string()));
            continue;
        }
        if i + 1 < b.len() {
            let two = &s[i..i+2];
            if matches!(two, "==" | "!=" | "<=" | ">=" | "&&" | "||") {
                out.push(Tok::Op(two.to_string()));
                i += 2;
                continue;
            }
        }
        match c {
            '(' => out.push(Tok::LParen),
            ')' => out.push(Tok::RParen),
            '?' => out.push(Tok::QMark),
            ':' => out.push(Tok::Colon),
            '+' | '-' | '*' | '/' | '<' | '>' => out.push(Tok::Op(c.to_string())),
            _ => {}
        }
        i += 1;
    }
    out
}

struct Parser { toks: Vec<Tok>, pos: usize }

impl Parser {
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn bump(&mut self) -> Tok { let t = self.toks[self.pos].clone(); self.pos += 1; t }

    fn parse_ternary(&mut self) -> Expr {
        let c = self.parse_or();
        if self.peek() == Some(&Tok::QMark) {
            self.bump();
            let t = self.parse_ternary();
            if self.peek() == Some(&Tok::Colon) { self.bump(); }
            let f = self.parse_ternary();
            return Expr::If(Box::new(c), Box::new(t), Box::new(f));
        }
        c
    }
    fn parse_bin_level(&mut self, ops: &[&str], next_fn: fn(&mut Self) -> Expr) -> Expr {
        let mut lhs = next_fn(self);
        while let Some(Tok::Op(op)) = self.peek().cloned() {
            if ops.iter().any(|&o| o == op) {
                self.bump();
                let rhs = next_fn(self);
                lhs = Expr::Bin(op, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        lhs
    }
    fn parse_or(&mut self) -> Expr { self.parse_bin_level(&["||"], Self::parse_and) }
    fn parse_and(&mut self) -> Expr { self.parse_bin_level(&["&&"], Self::parse_cmp) }
    fn parse_cmp(&mut self) -> Expr { self.parse_bin_level(&["==", "!=", "<", ">", "<=", ">="], Self::parse_add) }
    fn parse_add(&mut self) -> Expr { self.parse_bin_level(&["+", "-"], Self::parse_mul) }
    fn parse_mul(&mut self) -> Expr { self.parse_bin_level(&["*", "/"], Self::parse_atom) }
    fn parse_atom(&mut self) -> Expr {
        match self.bump() {
            Tok::Int(v) => Expr::Int(v),
            Tok::Ident(s) => match s.as_str() {
                "true" => Expr::Bool(true),
                "false" => Expr::Bool(false),
                _ => Expr::Var(s),
            },
            Tok::LParen => {
                let e = self.parse_ternary();
                if self.peek() == Some(&Tok::RParen) { self.bump(); }
                e
            }
            Tok::Op(op) if op == "-" => {
                let e = self.parse_atom();
                Expr::Bin("-".into(), Box::new(Expr::Int(0)), Box::new(e))
            }
            _ => Expr::Int(0),
        }
    }
}

pub fn parse_expr(src: &str) -> Expr {
    let mut p = Parser { toks: tokenize(src), pos: 0 };
    p.parse_ternary()
}

pub fn to_sexpr(e: &Expr) -> String {
    match e {
        Expr::Int(v) => v.to_string(),
        Expr::Bool(b) => if *b { "true".into() } else { "false".into() },
        Expr::Var(s) => s.clone(),
        Expr::Bin(op, l, r) => format!("({} {} {})", op, to_sexpr(l), to_sexpr(r)),
        Expr::If(c, t, f) => format!("(if {} {} {})", to_sexpr(c), to_sexpr(t), to_sexpr(f)),
    }
}
"""
    gold_peval = """use crate::expr_ir::Expr;
use std::collections::BTreeMap;

pub fn partial_eval(e: &Expr, senv: &BTreeMap<String, i64>) -> Expr {
    match e {
        Expr::Int(v) => Expr::Int(*v),
        Expr::Bool(b) => Expr::Bool(*b),
        Expr::Var(k) => {
            if let Some(&v) = senv.get(k) {
                Expr::Int(v)
            } else {
                Expr::Var(k.clone())
            }
        }
        Expr::If(c, t, f) => {
            let cs = partial_eval(c, senv);
            match cs {
                Expr::Bool(true) => partial_eval(t, senv),
                Expr::Bool(false) => partial_eval(f, senv),
                Expr::Int(v) => if v != 0 { partial_eval(t, senv) } else { partial_eval(f, senv) },
                other => Expr::If(
                    Box::new(other),
                    Box::new(partial_eval(t, senv)),
                    Box::new(partial_eval(f, senv)),
                ),
            }
        }
        Expr::Bin(op, l, r) => {
            let ls = partial_eval(l, senv);
            let rs = partial_eval(r, senv);
            match (op.as_str(), &ls, &rs) {
                ("+", Expr::Int(a), Expr::Int(b)) => Expr::Int(a + b),
                ("-", Expr::Int(a), Expr::Int(b)) => Expr::Int(a - b),
                ("*", Expr::Int(a), Expr::Int(b)) => Expr::Int(a * b),
                ("/", Expr::Int(a), Expr::Int(b)) if *b != 0 => Expr::Int(a / b),
                ("+", Expr::Int(0), _) => rs,
                ("+", _, Expr::Int(0)) => ls,
                ("-", _, Expr::Int(0)) => ls,
                ("*", Expr::Int(0), _) | ("*", _, Expr::Int(0)) => Expr::Int(0),
                ("*", Expr::Int(1), _) => rs,
                ("*", _, Expr::Int(1)) => ls,
                ("==", Expr::Int(a), Expr::Int(b)) => Expr::Bool(a == b),
                ("!=", Expr::Int(a), Expr::Int(b)) => Expr::Bool(a != b),
                ("<", Expr::Int(a), Expr::Int(b)) => Expr::Bool(a < b),
                (">", Expr::Int(a), Expr::Int(b)) => Expr::Bool(a > b),
                ("<=", Expr::Int(a), Expr::Int(b)) => Expr::Bool(a <= b),
                (">=", Expr::Int(a), Expr::Int(b)) => Expr::Bool(a >= b),
                ("&&", Expr::Bool(false), _) | ("&&", _, Expr::Bool(false)) => Expr::Bool(false),
                ("&&", Expr::Bool(true), _) => rs,
                ("&&", _, Expr::Bool(true)) => ls,
                ("||", Expr::Bool(true), _) | ("||", _, Expr::Bool(true)) => Expr::Bool(true),
                ("||", Expr::Bool(false), _) => rs,
                ("||", _, Expr::Bool(false)) => ls,
                _ => Expr::Bin(op.clone(), Box::new(ls), Box::new(rs)),
            }
        }
    }
}

fn eval_val(e: &Expr, denv: &BTreeMap<String, i64>) -> i64 {
    match e {
        Expr::Int(v) => *v,
        Expr::Bool(b) => if *b { 1 } else { 0 },
        Expr::Var(k) => *denv.get(k).unwrap_or(&0),
        Expr::If(c, t, f) => if eval_val(c, denv) != 0 { eval_val(t, denv) } else { eval_val(f, denv) },
        Expr::Bin(op, l, r) => {
            let a = eval_val(l, denv);
            let b = eval_val(r, denv);
            match op.as_str() {
                "+" => a + b,
                "-" => a - b,
                "*" => a * b,
                "/" => if b != 0 { a / b } else { 0 },
                "==" => if a == b { 1 } else { 0 },
                "!=" => if a != b { 1 } else { 0 },
                "<" => if a < b { 1 } else { 0 },
                ">" => if a > b { 1 } else { 0 },
                "<=" => if a <= b { 1 } else { 0 },
                ">=" => if a >= b { 1 } else { 0 },
                "&&" => if a != 0 && b != 0 { 1 } else { 0 },
                "||" => if a != 0 || b != 0 { 1 } else { 0 },
                _ => 0,
            }
        }
    }
}

pub fn eval_residual(e: &Expr, denv: &BTreeMap<String, i64>) -> i64 {
    eval_val(e, denv)
}
"""
    pub_inputs = [
        "mode == 1 ? (x * (2 + 3) + y * 0) : (x + 999)\nmode=1\nx=4,y=7\nx=10,y=99\n",
        "(flag > 0 && x > threshold) ? (x * scale + offset) : (x + 0)\nflag=2,threshold=5,scale=1,offset=10\nx=3\nx=8\n",
    ]
    priv_inputs = [
        "(a + b == 10 || z > 0) ? (x * (c - c) + y * (d / 2) + 0) : (999)\na=4,b=6,c=7,d=6\nx=100,y=5,z=0\nx=3,y=11,z=1\n",
        "(k < 0 && x > 0) ? (x * 100) : (x > limit ? x - limit : 0)\nk=3,limit=12\nx=5\nx=12\nx=20\n",
    ]
    return {
        "slug": "Knetic/govaluate",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2c_expr_peval_rust",
        "lang": "rust",
        "starter": {"expr_ir.rs": starter_ir, "peval.rs": starter_peval, "main.rs": starter_main},
        "gold": {"expr_ir.rs": gold_ir, "peval.rs": gold_peval, "main.rs": starter_main},
        "contract": contract_rust("main.rs"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "raw_stdin": True,
        "prompt": (
            "You are building a multi-module Rust expression partial evaluator alongside upstream `Knetic/govaluate` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `expr_ir.rs`: `Expr` AST (`Int`, `Bool`, `Var`, `Bin`, `If`), `parse_expr(&str) -> Expr` (precedence: ternary `?:`, `||`, `&&`, comparisons `== != < > <= >=`, `+ -`, `* /`, parens, unary `-`), and `to_sexpr(&Expr) -> String`.\n"
            "- `peval.rs`: `partial_eval(e: &Expr, static_env: &BTreeMap<String, i64>) -> Expr` and `eval_residual(e: &Expr, dyn_env: &BTreeMap<String, i64>) -> i64`.\n"
            "- `main.rs`: line 1 is expression, line 2 is `k=v,...` static bindings, remaining lines are dynamic `k=v,...` records; emits JSON `{residual_expr, results}`.\n\n"
            "### Partial Evaluation Rules\n"
            "- Substitute variables bound in `static_env`, constant-fold arithmetic & comparisons, simplify algebraic identities (`+0`, `-0`, `*0`, `*1`), short-circuit boolean `&&`/`||`, and eliminate static ternary branches."
        ),
        "think_design": "I will implement the recursive-descent tokenizer/parser in `expr_ir.rs` and the bottom-up partial evaluator with constant folding, algebraic identities, boolean short-circuiting, and dead-branch elimination in `peval.rs`.",
        "summary": "Implemented multi-module Rust expression partial evaluator across `expr_ir.rs` and `peval.rs`, matching both residual S-expressions and dynamic evaluation results.",
    }


# =============================================================================
# Task 18 (2C, dev, Python): json-e/json-e — JSON-e Partial Evaluator
# =============================================================================

def _spec_2c_py_jsone() -> dict[str, Any]:
    starter_ast = """def is_static_expr(expr: str, static_env: dict) -> bool:
    return False
"""
    starter_peval = """def partial_eval_jsone(template, static_env: dict):
    return template

def eval_jsone(template, ctx: dict):
    return template
"""
    starter_main = """import json, sys
from peval import eval_jsone, partial_eval_jsone

req = json.loads(sys.stdin.read())
senv = req.get("static_env") or {}
resid = partial_eval_jsone(req["template"], senv)
results = [eval_jsone(resid, c) for c in req["contexts"]]
print(json.dumps({"residual_template": resid, "results": results}, sort_keys=True))
"""
    gold_ast = """import ast
import operator as opmod
import re

INTERP_RE = re.compile(r"\\$\\{([^}]+)\\}")

class _DynError(Exception):
    pass

_BIN_OPS = {
    ast.Add: opmod.add,
    ast.Sub: opmod.sub,
    ast.Mult: opmod.mul,
    ast.FloorDiv: opmod.floordiv,
}
_CMP_OPS = {
    ast.Eq: opmod.eq,
    ast.NotEq: opmod.ne,
    ast.Lt: opmod.lt,
    ast.LtE: opmod.le,
    ast.Gt: opmod.gt,
    ast.GtE: opmod.ge,
    ast.In: lambda a, b: a in b,
}

def _fail():
    raise _DynError()

def _eval_strict(node, env: dict):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id] if node.id in env else _fail()
    if isinstance(node, ast.Attribute):
        base = _eval_strict(node.value, env)
        return base[node.attr] if (isinstance(base, dict) and node.attr in base) else _fail()
    if isinstance(node, ast.Subscript):
        base = _eval_strict(node.value, env)
        idx = _eval_strict(node.slice, env)
        try:
            return base[idx]
        except Exception:
            _fail()
    if isinstance(node, ast.UnaryOp):
        v = _eval_strict(node.operand, env)
        if isinstance(node.op, ast.Not):
            return not v
        if isinstance(node.op, ast.USub):
            return -v
        _fail()
    if isinstance(node, ast.BinOp):
        fn = _BIN_OPS.get(type(node.op))
        return fn(_eval_strict(node.left, env), _eval_strict(node.right, env)) if fn else _fail()
    if isinstance(node, ast.BoolOp):
        vals = [_eval_strict(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(vals)
        return any(vals) if isinstance(node.op, ast.Or) else _fail()
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        fn = _CMP_OPS.get(type(node.ops[0]))
        return fn(_eval_strict(node.left, env), _eval_strict(node.comparators[0], env)) if fn else _fail()
    _fail()

def try_eval_expr(expr: str, env: dict):
    tree = ast.parse(expr.strip(), mode="eval")
    try:
        return True, _eval_strict(tree.body, env)
    except _DynError:
        return False, None

def is_static_expr(expr: str, static_env: dict) -> bool:
    ok, _ = try_eval_expr(expr, static_env)
    return ok

def partial_interp(s: str, env: dict) -> str:
    def repl(m):
        ok, val = try_eval_expr(m.group(1), env)
        return str(val) if ok else m.group(0)
    return INTERP_RE.sub(repl, s)
"""
    gold_peval = """from expr_ast import partial_interp, try_eval_expr

def partial_eval_jsone(node, senv: dict):
    if isinstance(node, str):
        return partial_interp(node, senv)
    if isinstance(node, list):
        return [partial_eval_jsone(x, senv) for x in node]
    if not isinstance(node, dict):
        return node

    if "$eval" in node:
        ok, val = try_eval_expr(node["$eval"], senv)
        return val if ok else {"$eval": node["$eval"]}

    if "$if" in node:
        ok, cond = try_eval_expr(node["$if"], senv)
        if ok:
            branch = node.get("then") if cond else node.get("else")
            return partial_eval_jsone(branch, senv)
        out = {"$if": node["$if"]}
        if "then" in node:
            out["then"] = partial_eval_jsone(node["then"], senv)
        if "else" in node:
            out["else"] = partial_eval_jsone(node["else"], senv)
        return out

    if "$let" in node:
        new_senv = dict(senv)
        rem_let = {}
        for k, v in node["$let"].items():
            pv = partial_eval_jsone(v, new_senv)
            if isinstance(pv, (int, float, bool, str)) and "${" not in str(pv):
                new_senv[k] = pv
            elif isinstance(pv, list) and all(isinstance(x, (int, float, bool, str)) and "${" not in str(x) for x in pv):
                new_senv[k] = pv
            else:
                rem_let[k] = pv
                new_senv.pop(k, None)
        body = partial_eval_jsone(node["in"], new_senv)
        if not rem_let:
            return body
        return {"$let": rem_let, "in": body}

    if "$flatten" in node:
        sub = partial_eval_jsone(node["$flatten"], senv)
        if isinstance(sub, list) and all(isinstance(x, list) for x in sub):
            out = []
            for x in sub:
                out.extend(x)
            return out
        return {"$flatten": sub}

    if "$merge" in node:
        sub = partial_eval_jsone(node["$merge"], senv)
        if isinstance(sub, list) and all(isinstance(x, dict) and not any(k.startswith("$") for k in x) for x in sub):
            merged = {}
            for d in sub:
                merged.update(d)
            return merged
        return {"$merge": sub}

    if "$map" in node:
        src = partial_eval_jsone(node["$map"], senv)
        each_key = next(k for k in node if k.startswith("each(") and k.endswith(")"))
        var = each_key[5:-1].strip()
        body = node[each_key]
        if isinstance(src, list):
            return [partial_eval_jsone(body, {**senv, var: elem}) for elem in src]
        return {"$map": src, each_key: partial_eval_jsone(body, {k: v for k, v in senv.items() if k != var})}

    return {partial_interp(k, senv): partial_eval_jsone(v, senv) for k, v in node.items()}

def eval_jsone(node, ctx: dict):
    return partial_eval_jsone(node, ctx)
"""
    pub_inputs = [
        {
            "template": {
                "$let": {"prefix": "${region}-svc", "mult": {"$eval": "base * 2"}},
                "in": {
                    "host": "${prefix}-${node}",
                    "tier": {"$if": "env == 'prod'", "then": "high", "else": "low"},
                    "limit": {"$eval": "mult + extra"},
                },
            },
            "static_env": {"region": "eu", "base": 15, "env": "prod"},
            "contexts": [{"node": "a1", "extra": 5}, {"node": "b2", "extra": 20}],
        },
        {
            "template": {
                "tags": {"$flatten": [["core", "${env}"], {"$map": ["x", "y"], "each(v)": "${v}-${id}"}]},
                "cfg": {"$merge": [{"a": 1}, {"b": {"$eval": "k + 1"}}]},
            },
            "static_env": {"env": "stg", "k": 9},
            "contexts": [{"id": 1}, {"id": 2}],
        },
    ]
    priv_inputs = [
        {
            "template": {
                "$let": {"w": {"$eval": "scale * 3"}, "dyn": {"$eval": "x + 1"}},
                "in": {
                    "items": {"$map": [1, 2, 3], "each(i)": {"$eval": "i * w + dyn"}},
                    "mode": {"$if": "flag and x > 5", "then": "fast", "else": "safe"},
                },
            },
            "static_env": {"scale": 4, "flag": True},
            "contexts": [{"x": 2}, {"x": 8}],
        },
        {
            "template": {
                "$merge": [
                    {"static_only": {"$if": "ver >= 2", "then": "v2", "else": "v1"}},
                    {"dyn_key_${k}": {"$eval": "ver * 10 + n"}},
                ]
            },
            "static_env": {"ver": 3},
            "contexts": [{"k": "alpha", "n": 4}, {"k": "beta", "n": 9}],
        },
    ]
    return {
        "slug": "json-e/json-e",
        "lic": "MPL-2.0",
        "split": "dev",
        "subtrack": "2c_jsone_peval_py",
        "lang": "python",
        "starter": {"expr_ast.py": starter_ast, "peval.py": starter_peval, "main.py": starter_main},
        "gold": {"expr_ast.py": gold_ast, "peval.py": gold_peval, "main.py": starter_main},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-module JSON-e partial evaluator in Python alongside upstream `json-e/json-e` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `expr_ast.py`: safe expression evaluator and `${expr}` string interpolation partial-evaluator.\n"
            "- `peval.py`: `partial_eval_jsone(template, static_env)` and `eval_jsone(residual_template, ctx)`.\n"
            "- `main.py`: reads JSON `{template, static_env, contexts}` and prints JSON `{residual_template, results}`.\n\n"
            "### JSON-e Operators & Partial Evaluation Rules\n"
            "- Support `$eval`, `$if`/`then`/`else`, `$let`/`in`, `$map`/`each(v)`, `$flatten`, `$merge`, and `${...}` string interpolation in both keys and values.\n"
            "- Partially evaluate all expressions, interpolations, `$if` branches, static `$let` bindings, static `$map` expansions, `$flatten`, and `$merge` when their inputs resolve in `static_env`, leaving only dynamic residual structure."
        ),
        "think_design": "I will implement a safe AST expression evaluator and partial `${...}` interpolator in `expr_ast.py`, and recursive JSON-e partial evaluation for `$eval`, `$if`, `$let`, `$map`, `$flatten`, and `$merge` in `peval.py`.",
        "summary": "Implemented multi-module JSON-e partial evaluator across `expr_ast.py` and `peval.py`, producing minimal residual templates and exact dynamic results.",
    }


# =============================================================================
# Task 19 (2D, train, C): adrian-thurston/ragel — Deterministic FSM Specializer
# =============================================================================

def _spec_2d_c_ragel() -> dict[str, Any]:
    header = """#ifndef FSM_SPEC_H
#define FSM_SPEC_H

#define MAX_STATES 64
#define MAX_TRANS  512

typedef struct {
    int from;
    unsigned char lo;
    unsigned char hi;
    int to;
    int action;
} FsmRule;

typedef struct {
    int num_states;
    int start_state;
    int accept_tag[MAX_STATES];
    int trans[MAX_STATES][128];
    int act[MAX_STATES][128];
    int live_count;
} CompiledFsm;

void compile_and_prune_fsm(int nstates, int start, const int *accept_tags,
                           const FsmRule *rules, int nrules, CompiledFsm *out);
void run_compiled_fsm(const CompiledFsm *fsm, const char *input,
                      int *out_accept, int *out_action_sum);

#endif
"""
    starter_gen = """#include "fsm.h"
#include <string.h>

void compile_and_prune_fsm(int nstates, int start, const int *accept_tags,
                           const FsmRule *rules, int nrules, CompiledFsm *out) {
    (void)rules; (void)nrules;
    memset(out, 0, sizeof(*out));
    out->num_states = nstates;
    out->start_state = start;
    out->live_count = nstates;
    for (int i = 0; i < nstates; ++i) {
        out->accept_tag[i] = accept_tags[i];
        for (int c = 0; c < 128; ++c) out->trans[i][c] = -1;
    }
}

void run_compiled_fsm(const CompiledFsm *fsm, const char *input,
                      int *out_accept, int *out_action_sum) {
    (void)fsm; (void)input;
    *out_accept = 0;
    *out_action_sum = 0;
}
"""
    starter_main = """#include "fsm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    int nstates = 0, start = 0, nrules = 0, ninputs = 0;
    if (scanf("%d %d %d %d", &nstates, &start, &nrules, &ninputs) != 4) return 1;
    int accept_tags[MAX_STATES];
    for (int i = 0; i < nstates; ++i) scanf("%d", &accept_tags[i]);
    FsmRule rules[MAX_TRANS];
    for (int i = 0; i < nrules; ++i) {
        int f, lo, hi, to, act;
        scanf("%d %d %d %d %d", &f, &lo, &hi, &to, &act);
        rules[i].from = f;
        rules[i].lo = (unsigned char)lo;
        rules[i].hi = (unsigned char)hi;
        rules[i].to = to;
        rules[i].action = act;
    }
    CompiledFsm fsm;
    compile_and_prune_fsm(nstates, start, accept_tags, rules, nrules, &fsm);
    printf("{\\"live_states\\":%d,\\"results\\":[", fsm.live_count);
    char line[512];
    for (int i = 0; i < ninputs; ++i) {
        scanf("%511s", line);
        if (strcmp(line, "_") == 0) line[0] = '\\0';
        int tag = 0, asum = 0;
        run_compiled_fsm(&fsm, line, &tag, &asum);
        if (i) printf(",");
        printf("[\\"%s\\",%d,%d]", line, tag, asum);
    }
    printf("]}\\n");
    return 0;
}
"""
    gold_gen = """#include "fsm.h"
#include <string.h>

void compile_and_prune_fsm(int nstates, int start, const int *accept_tags,
                           const FsmRule *rules, int nrules, CompiledFsm *out) {
    int raw_trans[MAX_STATES][128];
    int raw_act[MAX_STATES][128];
    for (int i = 0; i < nstates; ++i) {
        for (int c = 0; c < 128; ++c) {
            raw_trans[i][c] = -1;
            raw_act[i][c] = 0;
        }
    }
    for (int r = 0; r < nrules; ++r) {
        int u = rules[r].from;
        for (int c = rules[r].lo; c <= rules[r].hi && c < 128; ++c) {
            raw_trans[u][c] = rules[r].to;
            raw_act[u][c] = rules[r].action;
        }
    }
    // Forward reachability from start
    int fwd[MAX_STATES] = {0};
    int q[MAX_STATES], qh = 0, qt = 0;
    fwd[start] = 1; q[qt++] = start;
    while (qh < qt) {
        int u = q[qh++];
        for (int c = 0; c < 128; ++c) {
            int v = raw_trans[u][c];
            if (v >= 0 && !fwd[v]) { fwd[v] = 1; q[qt++] = v; }
        }
    }
    // Backward co-reachability from accepting states
    int bwd[MAX_STATES] = {0};
    qh = qt = 0;
    for (int i = 0; i < nstates; ++i) {
        if (accept_tags[i] > 0) { bwd[i] = 1; q[qt++] = i; }
    }
    while (qh < qt) {
        int v = q[qh++];
        for (int u = 0; u < nstates; ++u) {
            if (bwd[u]) continue;
            for (int c = 0; c < 128; ++c) {
                if (raw_trans[u][c] == v) { bwd[u] = 1; q[qt++] = u; break; }
            }
        }
    }
    int remap[MAX_STATES];
    int live = 0;
    for (int i = 0; i < nstates; ++i) {
        if (fwd[i] && bwd[i]) remap[i] = live++;
        else remap[i] = -1;
    }
    memset(out, 0, sizeof(*out));
    out->num_states = live;
    out->live_count = live;
    out->start_state = remap[start];
    for (int i = 0; i < live; ++i)
        for (int c = 0; c < 128; ++c) out->trans[i][c] = -1;
    for (int u = 0; u < nstates; ++u) {
        if (remap[u] < 0) continue;
        int nu = remap[u];
        out->accept_tag[nu] = accept_tags[u];
        for (int c = 0; c < 128; ++c) {
            int v = raw_trans[u][c];
            if (v >= 0 && remap[v] >= 0) {
                out->trans[nu][c] = remap[v];
                out->act[nu][c] = raw_act[u][c];
            }
        }
    }
}

void run_compiled_fsm(const CompiledFsm *fsm, const char *input,
                      int *out_accept, int *out_action_sum) {
    int st = fsm->start_state;
    int asum = 0;
    if (st < 0) { *out_accept = 0; *out_action_sum = 0; return; }
    for (const unsigned char *p = (const unsigned char *)input; *p; ++p) {
        if (*p >= 128) { *out_accept = 0; *out_action_sum = 0; return; }
        int nxt = fsm->trans[st][*p];
        if (nxt < 0) { *out_accept = 0; *out_action_sum = 0; return; }
        asum += fsm->act[st][*p];
        st = nxt;
    }
    *out_accept = fsm->accept_tag[st];
    *out_action_sum = (*out_accept > 0) ? asum : 0;
}
"""
    # Format: nstates start nrules ninputs \n accept_tags... \n rules(from lo hi to act)... \n inputs...
    pub_inputs = [
        # States: 0=start, 1=ident(tag=1), 2=int(tag=2), 3=dead_sink, 4=unreachable_accept
        "5 0 6 5\n0 1 2 0 9\n0 97 122 1 1\n1 97 122 1 2\n1 48 57 1 3\n0 48 57 2 5\n2 48 57 2 5\n0 33 33 3 99\nabc1\n42\n!bad\n_\nx0\n",
        # Protocol token: 'G' 'E' 'T' (tag=10), plus dead branch 4 and unreachable 5
        "6 0 6 4\n0 0 0 10 0 99\n0 71 71 1 1\n1 69 69 2 2\n2 84 84 3 4\n0 88 88 4 8\n4 88 88 4 8\n5 65 65 3 1\nGET\nGE\nXXX\nGETS\n",
    ]
    priv_inputs = [
        # Hex number 0x[0-9a-f]+ (tag=7) or dec [1-9][0-9]* (tag=3), plus dead/unreachable states
        "7 0 9 6\n0 0 0 7 3 0 5\n0 48 48 1 1\n1 120 120 2 2\n2 48 57 3 3\n2 97 102 3 4\n3 48 57 3 3\n3 97 102 3 4\n0 49 57 4 5\n4 48 57 4 5\n0 45 45 5 1\n0x1f\n0x\n908\n012\n-5\n0x9a0\n",
        # Cyclic parity checker on 'a','b' accepting even 'b' (tag=2) + unreachable state 2 + dead state 3
        "4 0 6 5\n2 0 4 0\n0 97 97 0 1\n0 98 98 1 2\n1 97 97 1 1\n1 98 98 0 2\n0 99 99 3 9\n2 97 97 0 1\n_\nabba\nabb\naaa\nc\n",
    ]
    return {
        "slug": "adrian-thurston/ragel",
        "lic": "MIT",
        "split": "train",
        "subtrack": "2d_fsm_f23_c",
        "lang": "c",
        "starter": {"fsm.h": header, "fsm_gen.c": starter_gen, "main.c": starter_main},
        "gold": {"fsm.h": header, "fsm_gen.c": gold_gen, "main.c": starter_main},
        "contract": contract_c("main.c", extra_srcs=["fsm_gen.c"]),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "raw_stdin": True,
        "prompt": (
            "You are building a multi-file C deterministic FSM compiler & pruner alongside upstream `adrian-thurston/ragel` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `fsm.h`: `FsmRule`, `CompiledFsm`, `compile_and_prune_fsm`, and `run_compiled_fsm`.\n"
            "- `fsm_gen.c`: compiles character-range transition rules into dense O(1) tables, prunes both unreachable and non-co-reachable (dead) states, renumbers live states compactly, and executes the compiled FSM.\n"
            "- `main.c`: parses the FSM specification and test strings from stdin and emits JSON `{\"live_states\": ..., \"results\": [[input, accept_tag, action_sum], ...]}`.\n\n"
            "### Rules\n"
            "- A state is live iff it is reachable from `start` AND can reach a state with `accept_tag > 0`.\n"
            "- If an input fails to reach an accepting state, output `accept_tag = 0` and `action_sum = 0`; otherwise output the accepting state's tag and sum of edge actions along the path."
        ),
        "think_design": "I will implement forward BFS reachability from `start`, backward co-reachability from accepting states, compact live-state remapping into dense `[state][byte]` lookup tables, and O(len) residual execution in `fsm_gen.c`.",
        "summary": "Implemented deterministic FSM compilation, reachability/co-reachability pruning, and action-accumulating execution in `fsm_gen.c`.",
    }


# =============================================================================
# Task 20 (2D, train, Go): tdewolff/parse — Lexer / Scanner Compiler-Generator
# =============================================================================

def _spec_2d_go_parse() -> dict[str, Any]:
    starter_spec = """package main

type LexSpec struct {
	Keywords  []string `json:"keywords"`
	Operators []string `json:"operators"`
}

type Token struct {
	Kind string `json:"kind"`
	Text string `json:"text"`
}
"""
    starter_gen = """package main

type CompiledLexer struct {
	RuleCount int
}

func CompileLexer(spec LexSpec) CompiledLexer {
	return CompiledLexer{RuleCount: 0}
}

func (l CompiledLexer) Tokenize(src string) []Token {
	return []Token{}
}
"""
    starter_main = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

type reqIn struct {
	Spec    LexSpec  `json:"spec"`
	Sources []string `json:"sources"`
}

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req reqIn
	_ = json.Unmarshal(raw, &req)
	lex := CompileLexer(req.Spec)
	allToks := make([][]Token, len(req.Sources))
	for i, s := range req.Sources {
		allToks[i] = lex.Tokenize(s)
	}
	b, _ := json.Marshal(map[string]any{"rule_count": lex.RuleCount, "tokens": allToks})
	fmt.Println(string(b))
}
"""
    gold_spec = starter_spec
    gold_gen = """package main

import "sort"

type CompiledLexer struct {
	RuleCount int
	kwSet     map[string]bool
	ops       []string
}

func CompileLexer(spec LexSpec) CompiledLexer {
	kw := make(map[string]bool, len(spec.Keywords))
	for _, k := range spec.Keywords {
		kw[k] = true
	}
	ops := make([]string, len(spec.Operators))
	copy(ops, spec.Operators)
	// Longest-match operator ordering (deterministic tie-break)
	sort.Slice(ops, func(i, j int) bool {
		if len(ops[i]) != len(ops[j]) {
			return len(ops[i]) > len(ops[j])
		}
		return ops[i] < ops[j]
	})
	return CompiledLexer{
		RuleCount: len(kw) + len(ops) + 3, // keywords + ops + IDENT + NUM + STR
		kwSet:     kw,
		ops:       ops,
	}
}

func isAlpha(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_'
}

func isDigit(b byte) bool {
	return b >= '0' && b <= '9'
}

func (l CompiledLexer) Tokenize(src string) []Token {
	toks := make([]Token, 0)
	i, n := 0, len(src)
	for i < n {
		c := src[i]
		if c == ' ' || c == '\\t' || c == '\\r' || c == '\\n' {
			i++
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '/' {
			for i < n && src[i] != '\\n' {
				i++
			}
			continue
		}
		if c == '"' {
			st := i
			i++
			for i < n && src[i] != '"' {
				if src[i] == '\\\\' && i+1 < n {
					i += 2
				} else {
					i++
				}
			}
			if i < n {
				i++
			}
			toks = append(toks, Token{Kind: "STR", Text: src[st:i]})
			continue
		}
		if isAlpha(c) {
			st := i
			for i < n && (isAlpha(src[i]) || isDigit(src[i])) {
				i++
			}
			word := src[st:i]
			kind := "IDENT"
			if l.kwSet[word] {
				kind = "KW"
			}
			toks = append(toks, Token{Kind: kind, Text: word})
			continue
		}
		if isDigit(c) {
			st := i
			for i < n && isDigit(src[i]) {
				i++
			}
			if i+1 < n && src[i] == '.' && isDigit(src[i+1]) {
				i++
				for i < n && isDigit(src[i]) {
					i++
				}
			}
			toks = append(toks, Token{Kind: "NUM", Text: src[st:i]})
			continue
		}
		matchedOp := ""
		for _, op := range l.ops {
			if i+len(op) <= n && src[i:i+len(op)] == op {
				matchedOp = op
				break
			}
		}
		if matchedOp != "" {
			toks = append(toks, Token{Kind: "OP", Text: matchedOp})
			i += len(matchedOp)
			continue
		}
		toks = append(toks, Token{Kind: "ERR", Text: src[i : i+1]})
		i++
	}
	return toks
}
"""
    pub_inputs = [
        {
            "spec": {"keywords": ["let", "if", "return"], "operators": ["=", "==", "!=", "+", "(", ")", ";"]},
            "sources": ["let x = 42; // comment\nif (x == 42) return \"ok\";"],
        },
        {
            "spec": {"keywords": ["fn", "else"], "operators": ["->", "::", ":", "=", "<=", "<"]},
            "sources": ["fn a::b -> 3.14 <= 4 else \"hi\\\"!\""],
        },
    ]
    priv_inputs = [
        {
            "spec": {"keywords": ["while", "true", "false"], "operators": ["&&", "||", ">=", ">", "+=", "+", "{", "}"]},
            "sources": [
                "while true && x >= 10 { x += 1.5 } // done",
                "false || y > 0 + @",
            ],
        },
        {
            "spec": {"keywords": ["match", "case"], "operators": ["===", "==", "=>", "=", ","]},
            "sources": ["match a === b => case 1,2 == 3"],
        },
    ]
    return {
        "slug": "PaesslerAG/jsonpath",
        "lic": "BSD-3-Clause",
        "split": "train",
        "subtrack": "2d_lexer_gen_go",
        "lang": "go",
        "starter": {"spec.go": starter_spec, "codegen.go": starter_gen, "main.go": starter_main},
        "gold": {"spec.go": gold_spec, "codegen.go": gold_gen, "main.go": starter_main},
        "contract": contract_go("main.go"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-module Go lexer compiler-generator alongside upstream `PaesslerAG/jsonpath` sources in `src://`.\n\n"
            "### Multi-Module Contract (`dst://`)\n"
            "- `spec.go`: `LexSpec{Keywords, Operators}` and `Token{Kind, Text}`.\n"
            "- `codegen.go`: `CompileLexer(spec LexSpec) CompiledLexer` and `(l CompiledLexer) Tokenize(src string) []Token`.\n"
            "- `main.go`: reads JSON `{spec, sources}` and writes JSON `{rule_count, tokens}`.\n\n"
            "### Lexer Specification\n"
            "- `RuleCount = len(unique keywords) + len(operators) + 3` (`IDENT`, `NUM`, `STR`).\n"
            "- Skip whitespace and `// ...` line comments; recognize double-quoted strings with backslash escapes (`STR`), integer/decimal numbers (`NUM`), identifiers vs keywords (`IDENT`/`KW`), longest-match operators (`OP`), and single-byte `ERR` for unknown characters."
        ),
        "think_design": "I will build a keyword lookup set and longest-match sorted operator table in `CompileLexer`, then implement the single-pass scanner in `codegen.go`.",
        "summary": "Implemented multi-module lexer compiler-generator in `codegen.go`, passing all longest-match, keyword, number, escape-string, and comment tests.",
    }


def mine_track2(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_2a_go_mustache,
        _spec_2a_py_liquid,
        _spec_2b_py_wcmatch,
        _spec_2b_go_regexp2,
        _spec_2c_rust_govaluate,
        _spec_2c_py_jsone,
        _spec_2d_c_ragel,
        _spec_2d_go_parse,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, 1):
        sp = fn()
        slug = sp["slug"]
        with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov):
            src_files = collect_upstream_files(rdir, max_files=8, max_total_bytes=96_000, prefix="upstream/")
            for k, v in sp["starter"].items():
                src_files[f"starter/{k}"] = v.encode("utf-8")
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"t2_{idx:02d}_{slug_id(slug)}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"t2_{idx:02d}_{slug_id(slug)}_dst")

            def _to_bytes(inp: Any) -> bytes:
                if sp.get("raw_stdin"):
                    return str(inp).encode("utf-8")
                return json.dumps(inp, separators=(",", ":")).encode("utf-8")

            pub_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(x), stdout_codec="json", out_dir=out_dir)
                for x in sp["pub_inputs"]
            ]
            priv_cases = [
                observe_cli_case_live(sp["gold"], sp["contract"], stdin_bytes=_to_bytes(x), stdout_codec="json", out_dir=out_dir)
                for x in sp["priv_inputs"]
            ]

            tid = f"s8w4_t2_{sp['subtrack']}_{slug_id(slug)}"
            row = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK2_NAME,
                "subtrack": sp["subtrack"],
                "operator": "futamura_f23_specialize",
                "engine_family": "futamura_f23_multimodule",
                "env_type": "TransformRepoEnv",
                "lineage": LINEAGE,
                "language": sp["lang"],
                "source_language": sp["lang"],
                "oss_repo": prov["slug"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(src_files),
                "dst_file_count": len(sp["gold"]),
                "workspace_bytes": src_bytes,
                "workspace_tar_sha256": src_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "target_contract": sp["contract"],
                    "required_source_copies": {},
                    "public_cases": pub_cases,
                    "private_cases": priv_cases,
                },
            }
            read_files = [f"dst://{k}" for k in sp["starter"].keys()]
            gold_plan, neg_plan = _t2_plans(
                read_files=read_files,
                gold_files={f"dst://{k}": v for k, v in sp["gold"].items()},
                think_design=sp["think_design"],
                summary=sp["summary"],
            )
            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T2 {idx:02d}/08] {sp['split']:5s} {sp['lang']:6s} {tid:44s} ({prov['license']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records
