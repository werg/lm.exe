"""Track 3: Multi-File Bytecode VMs / Interpreters & No-Crutch Systems Refactors (6 tasks: 4 train / 2 dev).

Uses `TransformRepoEnv` (`verifier.kind = "transform_repo"`).
Targets `stage6/vm-interp`, `fr2-t4`, `s7_nc3a`: >= 3 modified files in `dst://`,
zero hint comments, hidden edge-case private tests across Go, Rust, Python, and C.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from stage8a_wave4_common import (
    LINEAGE,
    TRACK3_NAME,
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


def _t3_plans(
    read_files: list[str],
    gold_files: dict[str, str],
    think_design: str,
    summary: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gold_plan = [
        {"thinking": "Inspect the multi-file `dst://` repository layout.", "tool": "repo.atlas", "args": {"root": "dst://"}},
        {"thinking": "Read all source modules in `dst://` in parallel to trace the cross-file behavior and defects.", "parallel_reads": read_files},
        {"thinking": "Run the public tests to observe baseline failures.", "tool": "repo.run_test", "args": {}},
        {"thinking": think_design, "write_files": gold_files},
        {"thinking": "Re-run public tests to confirm all multi-file invariants and edge cases pass.", "tool": "repo.run_test", "args": {}},
        {"thinking": "All public tests passed cleanly. Submitting refactored multi-file implementation.", "submit": summary},
    ]
    neg_plan = [
        {"thinking": "Submit unmodified starter baseline as negative control.", "submit": "Unmodified starter."},
    ]
    return gold_plan, neg_plan


# =============================================================================
# Task 21 (3A, train, Go): mattn/anko — Multi-file Bytecode Compiler & Stack VM
# =============================================================================

def _spec_3a_go_anko() -> dict[str, Any]:
    starter_lexer = """package main

type TokKind int

const (
	T_EOF TokKind = iota
	T_INT
	T_IDENT
	T_KW
	T_OP
	T_LPAREN
	T_RPAREN
	T_LBRACE
	T_RBRACE
	T_COMMA
	T_SEMI
)

type Tok struct {
	Kind TokKind
	Text string
}

func Lex(src string) []Tok {
	kws := map[string]bool{"fn": true, "let": true, "if": true, "else": true, "while": true, "return": true}
	var out []Tok
	i, n := 0, len(src)
	for i < n {
		c := src[i]
		if c == ' ' || c == '\\t' || c == '\\n' || c == '\\r' {
			i++
			continue
		}
		if c >= '0' && c <= '9' {
			st := i
			for i < n && src[i] >= '0' && src[i] <= '9' {
				i++
			}
			out = append(out, Tok{T_INT, src[st:i]})
			continue
		}
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' {
			st := i
			for i < n && ((src[i] >= 'a' && src[i] <= 'z') || (src[i] >= 'A' && src[i] <= 'Z') || (src[i] >= '0' && src[i] <= '9') || src[i] == '_') {
				i++
			}
			w := src[st:i]
			if kws[w] {
				out = append(out, Tok{T_KW, w})
			} else {
				out = append(out, Tok{T_IDENT, w})
			}
			continue
		}
		if i+1 < n && (src[i:i+2] == "==" || src[i:i+2] == "&&" || src[i:i+2] == "||") {
			out = append(out, Tok{T_OP, src[i : i+2]})
			i += 2
			continue
		}
		switch c {
		case '(':
			out = append(out, Tok{T_LPAREN, "("})
		case ')':
			out = append(out, Tok{T_RPAREN, ")"})
		case '{':
			out = append(out, Tok{T_LBRACE, "{"})
		case '}':
			out = append(out, Tok{T_RBRACE, "}"})
		case ',':
			out = append(out, Tok{T_COMMA, ","})
		case ';':
			out = append(out, Tok{T_SEMI, ";"})
		default:
			out = append(out, Tok{T_OP, src[i : i+1]})
		}
		i++
	}
	out = append(out, Tok{T_EOF, ""})
	return out
}
"""
    gold_lexer = starter_lexer.replace(
        'if i+1 < n && (src[i:i+2] == "==" || src[i:i+2] == "&&" || src[i:i+2] == "||") {',
        'if i+1 < n && (src[i:i+2] == "==" || src[i:i+2] == "!=" || src[i:i+2] == "<=" || src[i:i+2] == ">=" || src[i:i+2] == "&&" || src[i:i+2] == "||") {',
    )
    starter_compiler = """package main

import "strconv"

type OpCode int

const (
	OP_PUSH OpCode = iota
	OP_LOAD
	OP_STORE
	OP_ADD
	OP_SUB
	OP_MUL
	OP_DIV
	OP_MOD
	OP_EQ
	OP_NE
	OP_LT
	OP_LE
	OP_GT
	OP_GE
	OP_JMP
	OP_JZ
	OP_JNZ_PEEK
	OP_JZ_PEEK
	OP_POP
	OP_CALL
	OP_RET
)

type Instr struct {
	Op   OpCode
	Arg  int64
	Name string
}

type FnChunk struct {
	Name   string
	Params []string
	Code   []Instr
}

type Program struct {
	Funcs map[string]*FnChunk
	Main  []Instr
}

type compiler struct {
	toks []Tok
	pos  int
	code []Instr
	prog *Program
}

func (c *compiler) cur() Tok { return c.toks[c.pos] }
func (c *compiler) eat() Tok { t := c.toks[c.pos]; c.pos++; return t }
func (c *compiler) emit(op OpCode, arg int64, name string) int {
	c.code = append(c.code, Instr{Op: op, Arg: arg, Name: name})
	return len(c.code) - 1
}

func (c *compiler) eatSemi() {
	if c.cur().Kind == T_SEMI {
		c.eat()
	}
}

func (c *compiler) compileExprSemi() {
	c.compileExpr()
	c.eatSemi()
}

func (c *compiler) compileParenExpr() {
	c.eat()
	c.compileExpr()
	c.eat()
}

func (c *compiler) compileStmt() {
	t := c.cur()
	if t.Kind == T_KW && t.Text == "fn" {
		c.eat()
		fname := c.eat().Text
		c.eat()
		var params []string
		for c.cur().Kind != T_RPAREN && c.cur().Kind != T_EOF {
			params = append(params, c.eat().Text)
			if c.cur().Kind == T_COMMA {
				c.eat()
			}
		}
		c.eat()
		saved := c.code
		c.code = nil
		c.compileBlock()
		c.emit(OP_PUSH, 0, "")
		c.emit(OP_RET, 0, "")
		c.prog.Funcs[fname] = &FnChunk{Name: fname, Params: params, Code: c.code}
		c.code = saved
		return
	}
	if t.Kind == T_KW && t.Text == "let" {
		c.eat()
		v := c.eat().Text
		c.eat()
		c.compileExprSemi()
		c.emit(OP_STORE, 0, v)
		return
	}
	if t.Kind == T_KW && t.Text == "return" {
		c.eat()
		c.compileExprSemi()
		c.emit(OP_RET, 0, "")
		return
	}
	if t.Kind == T_KW && t.Text == "if" {
		c.eat()
		c.compileParenExpr()
		jz := c.emit(OP_JZ, 0, "")
		c.compileBlock()
		if c.cur().Kind == T_KW && c.cur().Text == "else" {
			c.eat()
			jmp := c.emit(OP_JMP, 0, "")
			c.code[jz].Arg = int64(len(c.code))
			c.compileBlock()
			c.code[jmp].Arg = int64(len(c.code))
		} else {
			c.code[jz].Arg = int64(len(c.code))
		}
		return
	}
	if t.Kind == T_KW && t.Text == "while" {
		c.eat()
		loopStart := len(c.code)
		c.compileParenExpr()
		jz := c.emit(OP_JZ, 0, "")
		c.compileBlock()
		c.emit(OP_JMP, int64(loopStart), "")
		c.code[jz].Arg = int64(len(c.code))
		return
	}
	if t.Kind == T_IDENT && c.pos+1 < len(c.toks) && c.toks[c.pos+1].Kind == T_OP && c.toks[c.pos+1].Text == "=" {
		v := c.eat().Text
		c.eat()
		c.compileExprSemi()
		c.emit(OP_STORE, 0, v)
		return
	}
	c.compileExprSemi()
	c.emit(OP_POP, 0, "")
}

func (c *compiler) compileBlock() {
	c.eat() // {
	for c.cur().Kind != T_RBRACE && c.cur().Kind != T_EOF {
		c.compileStmt()
	}
	if c.cur().Kind == T_RBRACE {
		c.eat()
	}
}

func (c *compiler) compileExpr() { c.compileOr() }

func (c *compiler) compileOr() {
	c.compileAnd()
	for c.cur().Kind == T_OP && c.cur().Text == "||" {
		c.eat()
		// Non-short-circuit eager evaluation in starter
		c.compileAnd()
		c.emit(OP_ADD, 0, "")
	}
}

func (c *compiler) compileAnd() {
	c.compileCmp()
	for c.cur().Kind == T_OP && c.cur().Text == "&&" {
		c.eat()
		c.compileCmp()
		c.emit(OP_MUL, 0, "")
	}
}

func (c *compiler) compileCmp() {
	c.compileAdd()
	for c.cur().Kind == T_OP && (c.cur().Text == "==" || c.cur().Text == "!=" || c.cur().Text == "<" || c.cur().Text == "<=" || c.cur().Text == ">" || c.cur().Text == ">=") {
		op := c.eat().Text
		c.compileAdd()
		switch op {
		case "==":
			c.emit(OP_EQ, 0, "")
		case "!=":
			c.emit(OP_NE, 0, "")
		case "<":
			c.emit(OP_LT, 0, "")
		case "<=":
			c.emit(OP_LE, 0, "")
		case ">":
			c.emit(OP_GT, 0, "")
		case ">=":
			c.emit(OP_GE, 0, "")
		}
	}
}

func (c *compiler) compileAdd() {
	c.compileMul()
	for c.cur().Kind == T_OP && (c.cur().Text == "+" || c.cur().Text == "-") {
		op := c.eat().Text
		c.compileMul()
		if op == "+" {
			c.emit(OP_ADD, 0, "")
		} else {
			c.emit(OP_SUB, 0, "")
		}
	}
}

func (c *compiler) compileMul() {
	c.compileUnary()
	for c.cur().Kind == T_OP && (c.cur().Text == "*" || c.cur().Text == "/" || c.cur().Text == "%") {
		op := c.eat().Text
		c.compileUnary()
		switch op {
		case "*":
			c.emit(OP_MUL, 0, "")
		case "/":
			c.emit(OP_DIV, 0, "")
		case "%":
			c.emit(OP_MOD, 0, "")
		}
	}
}

func (c *compiler) compileUnary() {
	if c.cur().Kind == T_OP && c.cur().Text == "-" {
		c.eat()
		c.emit(OP_PUSH, 0, "")
		c.compileUnary()
		c.emit(OP_SUB, 0, "")
		return
	}
	c.compileAtom()
}

func (c *compiler) compileAtom() {
	t := c.eat()
	if t.Kind == T_INT {
		v, _ := strconv.ParseInt(t.Text, 10, 64)
		c.emit(OP_PUSH, v, "")
		return
	}
	if t.Kind == T_IDENT {
		if c.cur().Kind == T_LPAREN {
			c.eat()
			argc := 0
			for c.cur().Kind != T_RPAREN && c.cur().Kind != T_EOF {
				c.compileExpr()
				argc++
				if c.cur().Kind == T_COMMA {
					c.eat()
				}
			}
			c.eat()
			c.emit(OP_CALL, int64(argc), t.Text)
			return
		}
		c.emit(OP_LOAD, 0, t.Text)
		return
	}
	if t.Kind == T_LPAREN {
		c.compileExpr()
		c.eat()
	}
}

func Compile(src string) *Program {
	prog := &Program{Funcs: map[string]*FnChunk{}}
	c := &compiler{toks: Lex(src), prog: prog}
	for c.cur().Kind != T_EOF {
		c.compileStmt()
	}
	prog.Main = c.code
	return prog
}
"""
    gold_compiler = starter_compiler.replace(
        """func (c *compiler) compileOr() {
	c.compileAnd()
	for c.cur().Kind == T_OP && c.cur().Text == "||" {
		c.eat()
		// Non-short-circuit eager evaluation in starter
		c.compileAnd()
		c.emit(OP_ADD, 0, "")
	}
}

func (c *compiler) compileAnd() {
	c.compileCmp()
	for c.cur().Kind == T_OP && c.cur().Text == "&&" {
		c.eat()
		c.compileCmp()
		c.emit(OP_MUL, 0, "")
	}
}""",
        """func (c *compiler) compileOr() {
	c.compileAnd()
	for c.cur().Kind == T_OP && c.cur().Text == "||" {
		c.eat()
		jnz := c.emit(OP_JNZ_PEEK, 0, "")
		c.emit(OP_POP, 0, "")
		c.compileAnd()
		c.code[jnz].Arg = int64(len(c.code))
	}
}

func (c *compiler) compileAnd() {
	c.compileCmp()
	for c.cur().Kind == T_OP && c.cur().Text == "&&" {
		c.eat()
		jz := c.emit(OP_JZ_PEEK, 0, "")
		c.emit(OP_POP, 0, "")
		c.compileCmp()
		c.code[jz].Arg = int64(len(c.code))
	}
}""",
    )
    starter_vm = """package main

func RunChunk(prog *Program, code []Instr, env map[string]int64, globals map[string]int64) int64 {
	var stack []int64
	pop := func() int64 {
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		return v
	}
	pc := 0
	for pc < len(code) {
		ins := code[pc]
		pc++
		switch ins.Op {
		case OP_PUSH:
			stack = append(stack, ins.Arg)
		case OP_LOAD:
			if v, ok := env[ins.Name]; ok {
				stack = append(stack, v)
			} else {
				stack = append(stack, globals[ins.Name])
			}
		case OP_STORE:
			v := pop()
			globals[ins.Name] = v
		case OP_ADD:
			b, a := pop(), pop()
			stack = append(stack, a+b)
		case OP_SUB:
			b, a := pop(), pop()
			stack = append(stack, a-b)
		case OP_MUL:
			b, a := pop(), pop()
			stack = append(stack, a*b)
		case OP_DIV:
			b, a := pop(), pop()
			if b == 0 {
				stack = append(stack, 0)
			} else {
				stack = append(stack, a/b)
			}
		case OP_MOD:
			b, a := pop(), pop()
			stack = append(stack, a%b)
		case OP_EQ:
			b, a := pop(), pop()
			if a == b { stack = append(stack, 1) } else { stack = append(stack, 0) }
		case OP_NE:
			b, a := pop(), pop()
			if a != b { stack = append(stack, 1) } else { stack = append(stack, 0) }
		case OP_LT:
			b, a := pop(), pop()
			if a < b { stack = append(stack, 1) } else { stack = append(stack, 0) }
		case OP_LE:
			b, a := pop(), pop()
			if a <= b { stack = append(stack, 1) } else { stack = append(stack, 0) }
		case OP_GT:
			b, a := pop(), pop()
			if a > b { stack = append(stack, 1) } else { stack = append(stack, 0) }
		case OP_GE:
			b, a := pop(), pop()
			if a >= b { stack = append(stack, 1) } else { stack = append(stack, 0) }
		case OP_JMP:
			pc = int(ins.Arg)
		case OP_JZ:
			if pop() == 0 {
				pc = int(ins.Arg)
			}
		case OP_POP:
			if len(stack) > 0 {
				pop()
			}
		case OP_CALL:
			argc := int(ins.Arg)
			args := make([]int64, argc)
			for i := argc - 1; i >= 0; i-- {
				args[i] = pop()
			}
			fn := prog.Funcs[ins.Name]
			fenv := map[string]int64{}
			for i, p := range fn.Params {
				fenv[p] = args[i]
			}
			ret := RunChunk(prog, fn.Code, fenv, globals)
			stack = append(stack, ret)
		case OP_RET:
			return pop()
		}
	}
	if len(stack) > 0 {
		return stack[len(stack)-1]
	}
	return 0
}
"""
    gold_vm = """package main

func b2i(cond bool) int64 {
	if cond {
		return 1
	}
	return 0
}

func evalBinOp(op OpCode, a, b int64) int64 {
	switch op {
	case OP_ADD: return a + b
	case OP_SUB: return a - b
	case OP_MUL: return a * b
	case OP_DIV:
		if b == 0 { return 0 }
		return a / b
	case OP_MOD:
		if b == 0 { return 0 }
		return a % b
	case OP_EQ: return b2i(a == b)
	case OP_NE: return b2i(a != b)
	case OP_LT: return b2i(a < b)
	case OP_LE: return b2i(a <= b)
	case OP_GT: return b2i(a > b)
	case OP_GE: return b2i(a >= b)
	}
	return 0
}

func RunChunk(prog *Program, code []Instr, env map[string]int64, globals map[string]int64) int64 {
	var stack []int64
	pop := func() int64 {
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		return v
	}
	pc := 0
	for pc < len(code) {
		ins := code[pc]
		pc++
		switch ins.Op {
		case OP_PUSH:
			stack = append(stack, ins.Arg)
		case OP_LOAD:
			if env != nil {
				if v, ok := env[ins.Name]; ok {
					stack = append(stack, v)
					continue
				}
			}
			stack = append(stack, globals[ins.Name])
		case OP_STORE:
			v := pop()
			if env != nil {
				if _, isGlob := globals[ins.Name]; isGlob {
					if _, isLoc := env[ins.Name]; !isLoc {
						globals[ins.Name] = v
						continue
					}
				}
				env[ins.Name] = v
			} else {
				globals[ins.Name] = v
			}
		case OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD, OP_EQ, OP_NE, OP_LT, OP_LE, OP_GT, OP_GE:
			rhs := pop()
			lhs := pop()
			stack = append(stack, evalBinOp(ins.Op, lhs, rhs))
		case OP_JMP:
			pc = int(ins.Arg)
		case OP_JZ:
			if pop() == 0 {
				pc = int(ins.Arg)
			}
		case OP_JZ_PEEK:
			if stack[len(stack)-1] == 0 {
				stack[len(stack)-1] = 0
				pc = int(ins.Arg)
			}
		case OP_JNZ_PEEK:
			if stack[len(stack)-1] != 0 {
				stack[len(stack)-1] = 1
				pc = int(ins.Arg)
			}
		case OP_POP:
			if len(stack) > 0 {
				pop()
			}
		case OP_CALL:
			argc := int(ins.Arg)
			args := make([]int64, argc)
			for i := argc - 1; i >= 0; i-- {
				args[i] = pop()
			}
			fn := prog.Funcs[ins.Name]
			fenv := map[string]int64{}
			for i, p := range fn.Params {
				fenv[p] = args[i]
			}
			ret := RunChunk(prog, fn.Code, fenv, globals)
			stack = append(stack, ret)
		case OP_RET:
			return pop()
		}
	}
	if len(stack) > 0 {
		return stack[len(stack)-1]
	}
	return 0
}
"""
    main_go = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	prog := Compile(string(raw))
	globals := map[string]int64{}
	ret := RunChunk(prog, prog.Main, nil, globals)
	b, _ := json.Marshal(map[string]any{"result": ret, "globals": globals})
	fmt.Println(string(b))
}
"""
    pub_inputs = [
        "fn fib(n) { if (n <= 1) { return n; } return fib(n - 1) + fib(n - 2); } let calls = 0; fn bump() { calls = calls + 1; return 1; } let a = 0 && bump(); let b = 1 || bump(); return fib(8) + calls * 100 + a + b;",
        "fn gcd(a, b) { while (b != 0) { let t = a % b; a = b; b = t; } return a; } return gcd(84, 36);",
    ]
    priv_inputs = [
        "let side = 0; fn touch(v) { side = side + v; return v; } fn f(n) { let acc = 1; while (n >= 2) { acc = acc * n; n = n - 1; } return acc; } let x = (0 && touch(9)) + (5 || touch(7)) + (1 && touch(3)); return f(6) + side * 10 + x;",
        "fn ack(m, n) { if (m == 0) { return n + 1; } if (n == 0) { return ack(m - 1, 1); } return ack(m - 1, ack(m, n - 1)); } let top = 100; fn rec(k) { let tmp = k * 2; if (k <= 0) { return 0; } return tmp + rec(k - 1); } return ack(2, 4) + rec(5) + top;",
    ]
    return {
        "slug": "mattn/anko",
        "lic": "MIT",
        "split": "train",
        "subtrack": "3a_bytecode_vm_go",
        "lang": "go",
        "starter": {"lexer.go": starter_lexer, "compiler.go": starter_compiler, "vm.go": starter_vm, "main.go": main_go},
        "gold": {"lexer.go": gold_lexer, "compiler.go": gold_compiler, "vm.go": gold_vm, "main.go": main_go},
        "contract": contract_go("main.go"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "raw_stdin": True,
        "prompt": (
            "You are repairing and completing a multi-file Go bytecode compiler and stack VM accompanied by upstream `mattn/anko` sources in `src://`.\n\n"
            "### Multi-File Workspace (`dst://`)\n"
            "- `lexer.go`: tokenizer for keywords (`fn`, `let`, `if`, `else`, `while`, `return`), integers, identifiers, and operators (`==`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `+`, `-`, `*`, `/`, `%`, `=`).\n"
            "- `compiler.go`: recursive-descent bytecode emitter (`Compile`).\n"
            "- `vm.go`: stack VM frame executor (`RunChunk`).\n"
            "- `main.go`: compiles stdin program, runs `Main`, prints JSON `{\"result\": ret, \"globals\": globals}`.\n\n"
            "### Semantic Contract\n"
            "- Two-character comparison operators (`!=`, `<=`, `>=`) must tokenize and execute properly.\n"
            "- `&&` and `||` must short-circuit (do NOT evaluate the RHS when LHS determines the result; short-circuited `||` yields `1` when LHS is nonzero, `&&` yields `0` when LHS is zero).\n"
            "- Function frames must isolate local variables/parameters per recursive call (writes to new/local variables inside a function must stay local to `env`, while updates to existing global variables that are not local mutate `globals`)."
        ),
        "think_design": "Three files have coupled defects: `lexer.go` misses `!=`, `<=`, `>=`; `compiler.go` compiles `&&`/`||` eagerly instead of emitting short-circuit jump opcodes (`OP_JZ_PEEK`/`OP_JNZ_PEEK`); and `vm.go` writes all `OP_STORE` instructions directly into `globals` instead of isolating per-call locals in `env` and lacks handlers for `OP_JZ_PEEK`/`OP_JNZ_PEEK`.",
        "summary": "Fixed tokenizer operators in `lexer.go`, short-circuit bytecode emission in `compiler.go`, and lexical frame scoping/short-circuit execution in `vm.go`.",
    }


# =============================================================================
# Task 22 (3A, train, Rust): rhaiscript/rhai — Multi-file Bytecode VM with Loops & Traps
# =============================================================================

def _spec_3a_rust_rhai() -> dict[str, Any]:
    starter_ir = """#[derive(Clone, Debug)]
pub enum Op {
    Push(i64),
    Load(String),
    Store(String),
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    Eq,
    Jmp(usize),
    Jz(usize),
    Call(String, usize),
    Ret,
}

#[derive(Clone, Debug)]
pub struct Chunk {
    pub params: Vec<String>,
    pub code: Vec<Op>,
}
"""
    gold_ir = """#[derive(Clone, Debug)]
pub enum Op {
    Push(i64),
    Load(String),
    Store(String),
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    Le,
    Eq,
    Ne,
    Jmp(usize),
    Jz(usize),
    Call(String, usize),
    Ret,
    Pop,
}

#[derive(Clone, Debug)]
pub struct Chunk {
    pub params: Vec<String>,
    pub code: Vec<Op>,
}
"""
    starter_compiler = """use crate::ir::{Chunk, Op};
use std::collections::BTreeMap;

pub fn compile_program(src: &str) -> (BTreeMap<String, Chunk>, Vec<Op>) {
    let mut funcs = BTreeMap::new();
    let mut main_code = Vec::new();
    for line in src.lines() {
        let l = line.trim();
        if l.is_empty() { continue; }
        if let Ok(v) = l.parse::<i64>() {
            main_code.push(Op::Push(v));
        }
    }
    funcs.insert("__empty".to_string(), Chunk { params: vec![], code: vec![Op::Push(0), Op::Ret] });
    (funcs, main_code)
}
"""
    gold_compiler = """use crate::ir::{Chunk, Op};
use std::collections::BTreeMap;

fn tokenize(src: &str) -> Vec<String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c.is_ascii_digit() {
            let st = i;
            while i < b.len() && (b[i] as char).is_ascii_digit() { i += 1; }
            out.push(src[st..i].to_string());
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            out.push(src[st..i].to_string());
            continue;
        }
        if i + 1 < b.len() {
            let two = &src[i..i+2];
            if matches!(two, "==" | "!=" | "<=" | ">=") {
                out.push(two.to_string());
                i += 2;
                continue;
            }
        }
        out.push(c.to_string());
        i += 1;
    }
    out
}

struct LoopCtx {
    start: usize,
    breaks: Vec<usize>,
    continues: Vec<usize>,
}

struct Comp {
    toks: Vec<String>,
    pos: usize,
    code: Vec<Op>,
    funcs: BTreeMap<String, Chunk>,
    loops: Vec<LoopCtx>,
}

impl Comp {
    fn peek(&self) -> &str { self.toks.get(self.pos).map(|s| s.as_str()).unwrap_or("") }
    fn eat(&mut self) -> String { let s = self.toks[self.pos].clone(); self.pos += 1; s }
    fn opt_semi(&mut self) { if self.peek() == ";" { self.eat(); } }
    fn expr_semi(&mut self) { self.parse_expr(); self.opt_semi(); }
    fn paren_expr(&mut self) { self.eat(); self.parse_expr(); self.eat(); }
    fn emit(&mut self, op: Op) -> usize { self.code.push(op); self.code.len() - 1 }

    fn parse_stmt(&mut self) {
        match self.peek() {
            "fn" => {
                self.eat();
                let name = self.eat();
                self.eat();
                let mut params = Vec::new();
                while self.peek() != ")" && !self.peek().is_empty() {
                    params.push(self.eat());
                    if self.peek() == "," { self.eat(); }
                }
                self.eat();
                let saved = std::mem::take(&mut self.code);
                let saved_loops = std::mem::take(&mut self.loops);
                self.parse_block();
                self.emit(Op::Push(0));
                self.emit(Op::Ret);
                let fn_code = std::mem::replace(&mut self.code, saved);
                self.funcs.insert(name, Chunk { params, code: fn_code });
                self.loops = saved_loops;
            }
            "let" => {
                self.eat();
                let name = self.eat();
                self.eat();
                self.expr_semi();
                self.emit(Op::Store(name));
            }
            "return" => {
                self.eat();
                self.expr_semi();
                self.emit(Op::Ret);
            }
            "break" => {
                self.eat();
                self.opt_semi();
                let idx = self.emit(Op::Jmp(0));
                if let Some(lc) = self.loops.last_mut() { lc.breaks.push(idx); }
            }
            "continue" => {
                self.eat();
                self.opt_semi();
                let idx = self.emit(Op::Jmp(0));
                if let Some(lc) = self.loops.last_mut() { lc.continues.push(idx); }
            }
            "if" => {
                self.eat();
                self.paren_expr();
                let jz = self.emit(Op::Jz(0));
                self.parse_block();
                if self.peek() == "else" {
                    self.eat();
                    let jmp = self.emit(Op::Jmp(0));
                    let target = self.code.len();
                    self.code[jz] = Op::Jz(target);
                    self.parse_block();
                    let end = self.code.len();
                    self.code[jmp] = Op::Jmp(end);
                } else {
                    let end = self.code.len();
                    self.code[jz] = Op::Jz(end);
                }
            }
            "while" => {
                self.eat();
                let start = self.code.len();
                self.paren_expr();
                let jz = self.emit(Op::Jz(0));
                self.loops.push(LoopCtx { start, breaks: Vec::new(), continues: Vec::new() });
                self.parse_block();
                self.emit(Op::Jmp(start));
                let end = self.code.len();
                self.code[jz] = Op::Jz(end);
                let lc = self.loops.pop().unwrap();
                for b in lc.breaks { self.code[b] = Op::Jmp(end); }
                for c in lc.continues { self.code[c] = Op::Jmp(lc.start); }
            }
            _ => {
                if self.pos + 1 < self.toks.len() && self.toks[self.pos + 1] == "=" {
                    let name = self.eat();
                    self.eat();
                    self.expr_semi();
                    self.emit(Op::Store(name));
                } else {
                    self.expr_semi();
                    self.emit(Op::Pop);
                }
            }
        }
    }

    fn parse_block(&mut self) {
        self.eat(); // {
        while self.peek() != "}" && !self.peek().is_empty() {
            self.parse_stmt();
        }
        if self.peek() == "}" { self.eat(); }
    }

    fn parse_expr(&mut self) { self.parse_cmp(); }

    fn parse_cmp(&mut self) {
        self.parse_add();
        while matches!(self.peek(), "==" | "!=" | "<" | "<=") {
            let op = self.eat();
            self.parse_add();
            match op.as_str() {
                "==" => { self.emit(Op::Eq); }
                "!=" => { self.emit(Op::Ne); }
                "<" => { self.emit(Op::Lt); }
                "<=" => { self.emit(Op::Le); }
                _ => {}
            }
        }
    }

    fn parse_add(&mut self) {
        self.parse_mul();
        while matches!(self.peek(), "+" | "-") {
            let op = self.eat();
            self.parse_mul();
            if op == "+" { self.emit(Op::Add); } else { self.emit(Op::Sub); }
        }
    }

    fn parse_mul(&mut self) {
        self.parse_atom();
        while matches!(self.peek(), "*" | "/" | "%") {
            let op = self.eat();
            self.parse_atom();
            match op.as_str() {
                "*" => { self.emit(Op::Mul); }
                "/" => { self.emit(Op::Div); }
                "%" => { self.emit(Op::Mod); }
                _ => {}
            }
        }
    }

    fn parse_atom(&mut self) {
        let t = self.eat();
        if let Ok(v) = t.parse::<i64>() {
            self.emit(Op::Push(v));
            return;
        }
        if t == "(" {
            self.parse_expr();
            if self.peek() == ")" { self.eat(); }
            return;
        }
        if t == "-" {
            self.emit(Op::Push(0));
            self.parse_atom();
            self.emit(Op::Sub);
            return;
        }
        if self.peek() == "(" {
            self.eat();
            let mut argc = 0usize;
            while self.peek() != ")" && !self.peek().is_empty() {
                self.parse_expr();
                argc += 1;
                if self.peek() == "," { self.eat(); }
            }
            if self.peek() == ")" { self.eat(); }
            self.emit(Op::Call(t, argc));
        } else {
            self.emit(Op::Load(t));
        }
    }
}

pub fn compile_program(src: &str) -> (BTreeMap<String, Chunk>, Vec<Op>) {
    let mut c = Comp { toks: tokenize(src), pos: 0, code: Vec::new(), funcs: BTreeMap::new(), loops: Vec::new() };
    while !c.peek().is_empty() {
        c.parse_stmt();
    }
    (c.funcs, c.code)
}
"""
    starter_vm = """use crate::ir::{Chunk, Op};
use std::collections::BTreeMap;

pub fn run_vm(_funcs: &BTreeMap<String, Chunk>, _main_code: &[Op]) -> Result<i64, String> {
    Ok(0)
}
"""
    gold_vm = """use crate::ir::{Chunk, Op};
use std::collections::BTreeMap;

const MAX_DEPTH: usize = 64;

fn exec(funcs: &BTreeMap<String, Chunk>, code: &[Op], env: &mut BTreeMap<String, i64>, depth: usize) -> Result<i64, String> {
    if depth > MAX_DEPTH {
        return Err("stack_overflow".to_string());
    }
    let mut stack: Vec<i64> = Vec::new();
    let mut pc = 0usize;
    while pc < code.len() {
        let op = &code[pc];
        pc += 1;
        match op {
            Op::Push(v) => stack.push(*v),
            Op::Load(k) => stack.push(*env.get(k).unwrap_or(&0)),
            Op::Store(k) => { let v = stack.pop().unwrap_or(0); env.insert(k.clone(), v); }
            Op::Add => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(a.wrapping_add(b)); }
            Op::Sub => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(a.wrapping_sub(b)); }
            Op::Mul => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(a.wrapping_mul(b)); }
            Op::Div => {
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                if b == 0 { return Err("div_by_zero".to_string()); }
                stack.push(a / b);
            }
            Op::Mod => {
                let b = stack.pop().unwrap();
                let a = stack.pop().unwrap();
                if b == 0 { return Err("div_by_zero".to_string()); }
                stack.push(a % b);
            }
            Op::Lt => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(if a < b { 1 } else { 0 }); }
            Op::Le => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(if a <= b { 1 } else { 0 }); }
            Op::Eq => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(if a == b { 1 } else { 0 }); }
            Op::Ne => { let b = stack.pop().unwrap(); let a = stack.pop().unwrap(); stack.push(if a != b { 1 } else { 0 }); }
            Op::Jmp(t) => pc = *t,
            Op::Jz(t) => { if stack.pop().unwrap_or(0) == 0 { pc = *t; } }
            Op::Pop => { stack.pop(); }
            Op::Call(name, argc) => {
                let mut args = vec![0i64; *argc];
                for i in (0..*argc).rev() { args[i] = stack.pop().unwrap_or(0); }
                let ch = funcs.get(name).ok_or_else(|| format!("unknown_fn:{}", name))?;
                let mut fenv = BTreeMap::new();
                for (p, v) in ch.params.iter().zip(args.into_iter()) {
                    fenv.insert(p.clone(), v);
                }
                let rv = exec(funcs, &ch.code, &mut fenv, depth + 1)?;
                stack.push(rv);
            }
            Op::Ret => return Ok(stack.pop().unwrap_or(0)),
        }
    }
    Ok(stack.pop().unwrap_or(0))
}

pub fn run_vm(funcs: &BTreeMap<String, Chunk>, main_code: &[Op]) -> Result<i64, String> {
    let mut env = BTreeMap::new();
    exec(funcs, main_code, &mut env, 0)
}
"""
    main_rs = """mod ir;
mod compiler;
mod vm;

use std::io::Read;

fn main() {
    let mut src = String::new();
    std::io::stdin().read_to_string(&mut src).unwrap();
    let (funcs, main_code) = compiler::compile_program(&src);
    match vm::run_vm(&funcs, &main_code) {
        Ok(v) => println!("{{\\"ok\\":true,\\"value\\":{}}}", v),
        Err(e) => println!("{{\\"ok\\":false,\\"error\\":\\"{}\\"}}", e),
    }
}
"""
    pub_inputs = [
        "let s = 0; let i = 0; while (i < 10) { i = i + 1; if (i % 2 == 0) { continue; } if (i == 9) { break; } s = s + i; } return s;",
        "fn safe(a, b) { return a / b; } return safe(10, 0);",
    ]
    priv_inputs = [
        # Nested loops with inner break/continue + recursion
        "fn sum_grid(n) { let tot = 0; let r = 0; while (r < n) { r = r + 1; let c = 0; while (c < n) { c = c + 1; if (c == r) { continue; } if (c == 5) { break; } tot = tot + r * 10 + c; } if (r == 4) { break; } } return tot; } return sum_grid(8);",
        # Stack overflow trap on unbounded recursion
        "fn blow(n) { return blow(n + 1); } return blow(1);",
    ]
    return {
        "slug": "rhaiscript/rhai",
        "lic": "Apache-2.0",
        "split": "train",
        "subtrack": "3a_loop_trap_vm_rust",
        "lang": "rust",
        "starter": {"ir.rs": starter_ir, "compiler.rs": starter_compiler, "vm.rs": starter_vm, "main.rs": main_rs},
        "gold": {"ir.rs": gold_ir, "compiler.rs": gold_compiler, "vm.rs": gold_vm, "main.rs": main_rs},
        "contract": contract_rust("main.rs"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "raw_stdin": True,
        "prompt": (
            "You are implementing a multi-file Rust bytecode compiler and VM accompanied by upstream `rhaiscript/rhai` sources in `src://`.\n\n"
            "### Multi-File Workspace (`dst://`)\n"
            "- `ir.rs`: `Op` instruction enum and `Chunk{params, code}`.\n"
            "- `compiler.rs`: `compile_program(src: &str) -> (BTreeMap<String, Chunk>, Vec<Op>)`.\n"
            "- `vm.rs`: `run_vm(funcs, main_code) -> Result<i64, String>`.\n"
            "- `main.rs`: prints JSON `{\"ok\":true,\"value\":...}` or `{\"ok\":false,\"error\":\"...\"}`.\n\n"
            "### Language & Trap Contract\n"
            "- Statements: `fn name(a, b) { ... }`, `let x = expr;`, `x = expr;`, `if (cond) { ... } else { ... }`, `while (cond) { ... }`, `break;`, `continue;`, `return expr;`.\n"
            "- Expressions: integers, unary `-`, `+ - * / %`, comparisons `== != < <=`, function calls.\n"
            "- `break` and `continue` must target only the innermost enclosing `while` loop.\n"
            "- Division or modulo by zero returns `Err(\"div_by_zero\")`; call depth > 64 returns `Err(\"stack_overflow\")`."
        ),
        "think_design": "I will extend `ir.rs` with comparison and stack ops (`Le`, `Ne`, `Pop`), implement a full nested-loop backpatching compiler in `compiler.rs`, and build a depth-bounded trap-checked VM in `vm.rs`.",
        "summary": "Implemented multi-file Rust bytecode IR, nested-loop compiler, and trap-safe VM across `ir.rs`, `compiler.rs`, and `vm.rs`.",
    }


# =============================================================================
# Task 23 (3A, dev, Python): dop251/goja — Bytecode VM with Try/Catch/Finally & Closures
# =============================================================================

def _spec_3a_py_goja() -> dict[str, Any]:
    starter_bc = """OP_CONST = "CONST"
OP_LOAD = "LOAD"
OP_STORE = "STORE"
OP_ADD = "ADD"
OP_SUB = "SUB"
OP_MUL = "MUL"
OP_RET = "RET"
"""
    gold_bc = """OP_CONST = "CONST"
OP_LOAD = "LOAD"
OP_STORE = "STORE"
OP_DEF = "DEF"
OP_ADD = "ADD"
OP_SUB = "SUB"
OP_MUL = "MUL"
OP_PUSH_SCOPE = "PUSH_SCOPE"
OP_POP_SCOPE = "POP_SCOPE"
OP_MAKE_CLOSURE = "MAKE_CLOSURE"
OP_CALL = "CALL"
OP_THROW = "THROW"
OP_PUSH_TRY = "PUSH_TRY"
OP_POP_TRY = "POP_TRY"
OP_END_FINALLY = "END_FINALLY"
OP_JMP = "JMP"
OP_RET = "RET"
OP_LOG = "LOG"
"""
    starter_comp = """from bytecode import OP_CONST, OP_RET

def compile_ast(stmts):
    return [(OP_CONST, 0), (OP_RET, None)]
"""
    gold_comp = """from bytecode import (
    OP_ADD, OP_CALL, OP_CONST, OP_DEF, OP_END_FINALLY, OP_JMP, OP_LOAD,
    OP_LOG, OP_MAKE_CLOSURE, OP_MUL, OP_POP_SCOPE, OP_POP_TRY, OP_PUSH_SCOPE,
    OP_PUSH_TRY, OP_RET, OP_STORE, OP_SUB, OP_THROW,
)

def _compile_expr(e, code):
    k = e["op"]
    if k == "const":
        code.append((OP_CONST, e["v"]))
    elif k == "var":
        code.append((OP_LOAD, e["name"]))
    elif k in ("add", "sub", "mul"):
        _compile_expr(e["l"], code)
        _compile_expr(e["r"], code)
        code.append(({"add": OP_ADD, "sub": OP_SUB, "mul": OP_MUL}[k], None))
    elif k == "fn":
        body_code = compile_ast(e["body"])
        code.append((OP_MAKE_CLOSURE, {"params": e["params"], "code": body_code}))
    elif k == "call":
        _compile_expr(e["callee"], code)
        for a in e["args"]:
            _compile_expr(a, code)
        code.append((OP_CALL, len(e["args"])))

def _compile_stmt(s, code):
    k = s["op"]
    if k == "let":
        _compile_expr(s["expr"], code)
        code.append((OP_DEF, s["name"]))
    elif k == "set":
        _compile_expr(s["expr"], code)
        code.append((OP_STORE, s["name"]))
    elif k == "log":
        _compile_expr(s["expr"], code)
        code.append((OP_LOG, None))
    elif k == "return":
        _compile_expr(s["expr"], code)
        code.append((OP_RET, None))
    elif k == "throw":
        _compile_expr(s["expr"], code)
        code.append((OP_THROW, None))
    elif k == "block":
        code.append((OP_PUSH_SCOPE, None))
        for st in s["body"]:
            _compile_stmt(st, code)
        code.append((OP_POP_SCOPE, None))
    elif k == "try":
        push_idx = len(code)
        code.append((OP_PUSH_TRY, None))
        for st in s["try"]:
            _compile_stmt(st, code)
        code.append((OP_POP_TRY, "normal"))
        jmp_to_fin = len(code)
        code.append((OP_JMP, 0))

        catch_pc = None
        catch_var = s.get("catch_var")
        if s.get("catch") is not None:
            catch_pc = len(code)
            code.append((OP_PUSH_SCOPE, None))
            code.append((OP_DEF, catch_var))
            for st in s["catch"]:
                _compile_stmt(st, code)
            code.append((OP_POP_SCOPE, None))
            code.append((OP_POP_TRY, "after_catch"))
            jmp_after_catch = len(code)
            code.append((OP_JMP, 0))
        else:
            jmp_after_catch = None

        fin_pc = len(code)
        code[jmp_to_fin] = (OP_JMP, fin_pc)
        if jmp_after_catch is not None:
            code[jmp_after_catch] = (OP_JMP, fin_pc)
        for st in (s.get("finally") or []):
            _compile_stmt(st, code)
        code.append((OP_END_FINALLY, None))
        code[push_idx] = (OP_PUSH_TRY, {"catch_pc": catch_pc, "fin_pc": fin_pc})

def compile_ast(stmts):
    code = []
    for s in stmts:
        _compile_stmt(s, code)
    code.append((OP_CONST, None))
    code.append((OP_RET, None))
    return code
"""
    starter_vm = """def run_bytecode(code):
    return {"value": None, "logs": [], "uncaught": None}
"""
    gold_vm = """from bytecode import (
    OP_ADD, OP_CALL, OP_CONST, OP_DEF, OP_END_FINALLY, OP_JMP, OP_LOAD,
    OP_LOG, OP_MAKE_CLOSURE, OP_MUL, OP_POP_SCOPE, OP_POP_TRY, OP_PUSH_SCOPE,
    OP_PUSH_TRY, OP_RET, OP_STORE, OP_SUB, OP_THROW,
)

class _Env:
    def __init__(self, parent=None):
        self.parent = parent
        self.vars = {}

    def define(self, k, v):
        self.vars[k] = v

    def get(self, k):
        cur = self
        while cur is not None:
            if k in cur.vars:
                return cur.vars[k]
            cur = cur.parent
        raise KeyError(k)

    def set(self, k, v):
        cur = self
        while cur is not None:
            if k in cur.vars:
                cur.vars[k] = v
                return
            cur = cur.parent
        self.vars[k] = v

class _Thrown(Exception):
    def __init__(self, val):
        self.val = val

def _exec_frame(code, env, logs):
    stack = []
    # handler entry: {"catch_pc": int|None, "fin_pc": int, "env_depth": int, "env": _Env, "phase": "try"|"catch"|"finally", "pending": None|("ret",v)|("throw",v)}
    handlers = []
    pc = 0

    def unwind_for_throw(val):
        nonlocal pc, env
        while handlers:
            h = handlers[-1]
            if h["phase"] == "try":
                env = h["env"]
                if h["catch_pc"] is not None:
                    h["phase"] = "catch"
                    stack.append(val)
                    pc = h["catch_pc"]
                    return True
                h["phase"] = "finally"
                h["pending"] = ("throw", val)
                pc = h["fin_pc"]
                return True
            elif h["phase"] == "catch":
                env = h["env"]
                h["phase"] = "finally"
                h["pending"] = ("throw", val)
                pc = h["fin_pc"]
                return True
            else:
                handlers.pop()
        return False

    def unwind_for_return(val):
        nonlocal pc, env
        while handlers:
            h = handlers[-1]
            if h["phase"] in ("try", "catch"):
                env = h["env"]
                h["phase"] = "finally"
                h["pending"] = ("ret", val)
                pc = h["fin_pc"]
                return True
            else:
                # A return inside finally overrides any pending throw/return of this handler!
                handlers.pop()
        return False

    while pc < len(code):
        op, arg = code[pc]
        pc += 1
        if op == OP_CONST:
            stack.append(arg)
        elif op == OP_LOAD:
            stack.append(env.get(arg))
        elif op == OP_DEF:
            env.define(arg, stack.pop())
        elif op == OP_STORE:
            env.set(arg, stack.pop())
        elif op == OP_ADD:
            b, a = stack.pop(), stack.pop()
            stack.append(a + b)
        elif op == OP_SUB:
            b, a = stack.pop(), stack.pop()
            stack.append(a - b)
        elif op == OP_MUL:
            b, a = stack.pop(), stack.pop()
            stack.append(a * b)
        elif op == OP_PUSH_SCOPE:
            env = _Env(env)
        elif op == OP_POP_SCOPE:
            env = env.parent
        elif op == OP_MAKE_CLOSURE:
            stack.append({"params": arg["params"], "code": arg["code"], "env": env})
        elif op == OP_CALL:
            args = [stack.pop() for _ in range(arg)][::-1]
            fn = stack.pop()
            fenv = _Env(fn["env"])
            for p, v in zip(fn["params"], args):
                fenv.define(p, v)
            try:
                rv = _exec_frame(fn["code"], fenv, logs)
                stack.append(rv)
            except _Thrown as ex:
                if not unwind_for_throw(ex.val):
                    raise
        elif op == OP_LOG:
            logs.append(stack.pop())
        elif op == OP_JMP:
            pc = arg
        elif op == OP_PUSH_TRY:
            handlers.append({"catch_pc": arg["catch_pc"], "fin_pc": arg["fin_pc"], "env": env, "phase": "try", "pending": None})
        elif op == OP_POP_TRY:
            h = handlers[-1]
            h["phase"] = "finally"
        elif op == OP_END_FINALLY:
            h = handlers.pop()
            pend = h["pending"]
            if pend is not None:
                kind, val = pend
                if kind == "ret":
                    if not unwind_for_return(val):
                        return val
                elif kind == "throw":
                    if not unwind_for_throw(val):
                        raise _Thrown(val)
        elif op == OP_THROW:
            val = stack.pop()
            if not unwind_for_throw(val):
                raise _Thrown(val)
        elif op == OP_RET:
            val = stack.pop()
            if not unwind_for_return(val):
                return val
    return None

def run_bytecode(code):
    logs = []
    try:
        val = _exec_frame(code, _Env(), logs)
        return {"value": val, "logs": logs, "uncaught": None}
    except _Thrown as ex:
        return {"value": None, "logs": logs, "uncaught": ex.val}
"""
    main_py = """import json, sys
from compiler import compile_ast
from vm import run_bytecode

stmts = json.loads(sys.stdin.read())
code = compile_ast(stmts)
print(json.dumps(run_bytecode(code), sort_keys=True))
"""
    pub_inputs = [
        # Closure capturing mutable counter + lexical shadowing in inner block
        [
            {"op": "let", "name": "x", "expr": {"op": "const", "v": 10}},
            {"op": "let", "name": "mk", "expr": {"op": "fn", "params": ["base"], "body": [
                {"op": "let", "name": "n", "expr": {"op": "var", "name": "base"}},
                {"op": "return", "expr": {"op": "fn", "params": ["d"], "body": [
                    {"op": "set", "name": "n", "expr": {"op": "add", "l": {"op": "var", "name": "n"}, "r": {"op": "var", "name": "d"}}},
                    {"op": "return", "expr": {"op": "var", "name": "n"}},
                ]}},
            ]}},
            {"op": "let", "name": "c", "expr": {"op": "call", "callee": {"op": "var", "name": "mk"}, "args": [{"op": "const", "v": 5}]}},
            {"op": "log", "expr": {"op": "call", "callee": {"op": "var", "name": "c"}, "args": [{"op": "const", "v": 3}]}},
            {"op": "block", "body": [
                {"op": "let", "name": "x", "expr": {"op": "const", "v": 99}},
                {"op": "log", "expr": {"op": "var", "name": "x"}},
            ]},
            {"op": "return", "expr": {"op": "add", "l": {"op": "var", "name": "x"}, "r": {"op": "call", "callee": {"op": "var", "name": "c"}, "args": [{"op": "const", "v": 4}]}}},
        ],
        # Try/catch/finally with return inside try (finally runs before return!)
        [
            {"op": "let", "name": "f", "expr": {"op": "fn", "params": [], "body": [
                {"op": "try",
                 "try": [{"op": "log", "expr": {"op": "const", "v": "try"}}, {"op": "return", "expr": {"op": "const", "v": 42}}],
                 "catch_var": "e", "catch": [{"op": "log", "expr": {"op": "var", "name": "e"}}],
                 "finally": [{"op": "log", "expr": {"op": "const", "v": "fin"}}]},
            ]}},
            {"op": "return", "expr": {"op": "call", "callee": {"op": "var", "name": "f"}, "args": []}},
        ],
    ]
    priv_inputs = [
        # Nested try/catch/finally: inner catch rethrows, inner finally runs, outer catch catches, outer finally runs
        [
            {"op": "try",
             "try": [
                 {"op": "try",
                  "try": [{"op": "throw", "expr": {"op": "const", "v": 7}}],
                  "catch_var": "e1",
                  "catch": [{"op": "log", "expr": {"op": "var", "name": "e1"}}, {"op": "throw", "expr": {"op": "mul", "l": {"op": "var", "name": "e1"}, "r": {"op": "const", "v": 3}}}],
                  "finally": [{"op": "log", "expr": {"op": "const", "v": "inner_fin"}}]},
             ],
             "catch_var": "e2",
             "catch": [{"op": "log", "expr": {"op": "var", "name": "e2"}}, {"op": "return", "expr": {"op": "add", "l": {"op": "var", "name": "e2"}, "r": {"op": "const", "v": 100}}}],
             "finally": [{"op": "log", "expr": {"op": "const", "v": "outer_fin"}}]},
        ],
        # Return inside finally overrides a thrown exception; plus uncaught exception across function call boundary
        [
            {"op": "let", "name": "g", "expr": {"op": "fn", "params": [], "body": [
                {"op": "try",
                 "try": [{"op": "throw", "expr": {"op": "const", "v": "boom"}}],
                 "catch_var": None, "catch": None,
                 "finally": [{"op": "log", "expr": {"op": "const", "v": "override"}}, {"op": "return", "expr": {"op": "const", "v": 77}}]},
            ]}},
            {"op": "log", "expr": {"op": "call", "callee": {"op": "var", "name": "g"}, "args": []}},
            {"op": "throw", "expr": {"op": "const", "v": "top_err"}},
        ],
    ]
    return {
        "slug": "dop251/goja",
        "lic": "MIT",
        "split": "dev",
        "subtrack": "3a_try_closure_vm_py",
        "lang": "python",
        "starter": {"bytecode.py": starter_bc, "compiler.py": starter_comp, "vm.py": starter_vm, "main.py": main_py},
        "gold": {"bytecode.py": gold_bc, "compiler.py": gold_comp, "vm.py": gold_vm, "main.py": main_py},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are building a multi-file Python bytecode VM supporting lexical closures and structured `try`/`catch`/`finally` unwinding alongside upstream `dop251/goja` sources in `src://`.\n\n"
            "### Multi-File Workspace (`dst://`)\n"
            "- `bytecode.py`: opcode definitions.\n"
            "- `compiler.py`: `compile_ast(stmts)` compiling JSON AST statements (`let`, `set`, `log`, `return`, `throw`, `block`, `try`) and expressions (`const`, `var`, `add`, `sub`, `mul`, `fn`, `call`).\n"
            "- `vm.py`: `run_bytecode(code) -> {\"value\": ..., \"logs\": [...], \"uncaught\": ...}`.\n"
            "- `main.py`: reads JSON statement list from stdin and prints the VM result JSON.\n\n"
            "### Semantics\n"
            "- `block` introduces a nested lexical scope (`let` shadows outer bindings; `set` mutates the nearest enclosing binding).\n"
            "- `fn` captures its lexical environment by reference (mutable upvalues).\n"
            "- `finally` MUST execute on normal exit, `return`, and `throw` (and propagate exceptions across nested `try` blocks and function calls). A `return` or `throw` executed inside `finally` overrides any pending abrupt completion."
        ),
        "think_design": "I will define scoping, closure, and exception-handler opcodes in `bytecode.py`, emit structured `PUSH_TRY`/`POP_TRY`/`END_FINALLY` bytecode in `compiler.py`, and implement lexical environment chains plus pending-completion unwinding in `vm.py`.",
        "summary": "Implemented full lexical-closure and try/catch/finally bytecode VM across `bytecode.py`, `compiler.py`, and `vm.py`.",
    }


# =============================================================================
# Task 24 (3B, train, Go): hashicorp/raft — Multi-file Raft Consensus State Machine
# =============================================================================

def _spec_3b_go_raft() -> dict[str, Any]:
    starter_log = """package main

type LogEntry struct {
	Index int    `json:"index"`
	Term  int    `json:"term"`
	Cmd   string `json:"cmd"`
}

type RaftLog struct {
	Entries []LogEntry
}

func (l *RaftLog) LastIndex() int {
	return len(l.Entries)
}

func (l *RaftLog) LastTerm() int {
	if len(l.Entries) == 0 {
		return 0
	}
	return l.Entries[len(l.Entries)-1].Term
}

func (l *RaftLog) TermAt(idx int) int {
	if idx <= 0 || idx > len(l.Entries) {
		return 0
	}
	return l.Entries[idx-1].Term
}

func (l *RaftLog) AppendEntries(prevIdx int, entries []LogEntry) {
	// Appends without checking/truncating conflicting suffix
	for _, e := range entries {
		if e.Index > len(l.Entries) {
			l.Entries = append(l.Entries, e)
		}
	}
}
"""
    gold_log = """package main

type LogEntry struct {
	Index int    `json:"index"`
	Term  int    `json:"term"`
	Cmd   string `json:"cmd"`
}

type RaftLog struct {
	Entries []LogEntry
}

func (l *RaftLog) LastIndex() int {
	return len(l.Entries)
}

func (l *RaftLog) LastTerm() int {
	if len(l.Entries) == 0 {
		return 0
	}
	return l.Entries[len(l.Entries)-1].Term
}

func (l *RaftLog) TermAt(idx int) int {
	if idx <= 0 || idx > len(l.Entries) {
		return 0
	}
	return l.Entries[idx-1].Term
}

func (l *RaftLog) AppendEntries(prevIdx int, entries []LogEntry) {
	for i, e := range entries {
		pos := prevIdx + 1 + i
		if pos <= len(l.Entries) {
			if l.Entries[pos-1].Term != e.Term {
				l.Entries = append(l.Entries[:pos-1], entries[i:]...)
				return
			}
		} else {
			l.Entries = append(l.Entries, entries[i:]...)
			return
		}
	}
}
"""
    starter_state = """package main

type NodeState struct {
	ID          string
	Role        string
	CurrentTerm int
	VotedFor    string
	CommitIndex int
	Log         RaftLog
	MatchIndex  map[string]int
}

func NewNode(id string) *NodeState {
	return &NodeState{ID: id, Role: "follower", MatchIndex: map[string]int{}}
}

func (n *NodeState) BecomeTerm(term int) {
	if term > n.CurrentTerm {
		n.CurrentTerm = term
		n.Role = "follower"
	}
}
"""
    gold_state = """package main

type NodeState struct {
	ID          string
	Role        string
	CurrentTerm int
	VotedFor    string
	CommitIndex int
	Log         RaftLog
	MatchIndex  map[string]int
}

func NewNode(id string) *NodeState {
	return &NodeState{ID: id, Role: "follower", MatchIndex: map[string]int{}}
}

func (n *NodeState) BecomeTerm(term int) {
	if term > n.CurrentTerm {
		n.CurrentTerm = term
		n.Role = "follower"
		n.VotedFor = ""
	}
}

func (n *NodeState) IsLogUpToDate(candLastIdx, candLastTerm int) bool {
	myTerm := n.Log.LastTerm()
	if candLastTerm != myTerm {
		return candLastTerm > myTerm
	}
	return candLastIdx >= n.Log.LastIndex()
}
"""
    starter_raft = """package main

type Event struct {
	Kind         string     `json:"kind"`
	Term         int        `json:"term"`
	From         string     `json:"from"`
	PrevLogIndex int        `json:"prev_log_index"`
	PrevLogTerm  int        `json:"prev_log_term"`
	LeaderCommit int        `json:"leader_commit"`
	LastLogIndex int        `json:"last_log_index"`
	LastLogTerm  int        `json:"last_log_term"`
	Entries      []LogEntry `json:"entries"`
	PeerCount    int        `json:"peer_count"`
	Peer         string     `json:"peer"`
	MatchIndex   int        `json:"match_index"`
	Cmd          string     `json:"cmd"`
}

func HandleEvent(n *NodeState, ev Event) map[string]any {
	switch ev.Kind {
	case "request_vote":
		n.BecomeTerm(ev.Term)
		if ev.Term < n.CurrentTerm {
			return map[string]any{"granted": false, "term": n.CurrentTerm}
		}
		if n.VotedFor == "" || n.VotedFor == ev.From {
			n.VotedFor = ev.From
			return map[string]any{"granted": true, "term": n.CurrentTerm}
		}
		return map[string]any{"granted": false, "term": n.CurrentTerm}
	case "append_entries":
		n.BecomeTerm(ev.Term)
		if ev.Term < n.CurrentTerm {
			return map[string]any{"ok": false, "term": n.CurrentTerm}
		}
		n.Log.AppendEntries(ev.PrevLogIndex, ev.Entries)
		if ev.LeaderCommit > n.CommitIndex {
			n.CommitIndex = ev.LeaderCommit
		}
		return map[string]any{"ok": true, "term": n.CurrentTerm}
	case "become_leader":
		n.Role = "leader"
		if ev.Term > n.CurrentTerm {
			n.CurrentTerm = ev.Term
		}
		n.MatchIndex = map[string]int{n.ID: n.Log.LastIndex()}
		return map[string]any{"role": n.Role, "term": n.CurrentTerm}
	case "client_cmd":
		idx := n.Log.LastIndex() + 1
		n.Log.Entries = append(n.Log.Entries, LogEntry{Index: idx, Term: n.CurrentTerm, Cmd: ev.Cmd})
		n.MatchIndex[n.ID] = idx
		return map[string]any{"index": idx}
	case "append_ack":
		n.MatchIndex[ev.Peer] = ev.MatchIndex
		// Advances commit even for old-term entries
		for idx := n.Log.LastIndex(); idx > n.CommitIndex; idx-- {
			cnt := 0
			for _, mi := range n.MatchIndex {
				if mi >= idx {
					cnt++
				}
			}
			if cnt*2 > ev.PeerCount {
				n.CommitIndex = idx
				break
			}
		}
		return map[string]any{"commit_index": n.CommitIndex}
	}
	return map[string]any{}
}
"""
    gold_raft = """package main

type Event struct {
	Kind         string     `json:"kind"`
	Term         int        `json:"term"`
	From         string     `json:"from"`
	PrevLogIndex int        `json:"prev_log_index"`
	PrevLogTerm  int        `json:"prev_log_term"`
	LeaderCommit int        `json:"leader_commit"`
	LastLogIndex int        `json:"last_log_index"`
	LastLogTerm  int        `json:"last_log_term"`
	Entries      []LogEntry `json:"entries"`
	PeerCount    int        `json:"peer_count"`
	Peer         string     `json:"peer"`
	MatchIndex   int        `json:"match_index"`
	Cmd          string     `json:"cmd"`
}

func HandleEvent(n *NodeState, ev Event) map[string]any {
	switch ev.Kind {
	case "request_vote":
		n.BecomeTerm(ev.Term)
		if ev.Term < n.CurrentTerm {
			return map[string]any{"granted": false, "term": n.CurrentTerm}
		}
		if (n.VotedFor == "" || n.VotedFor == ev.From) && n.IsLogUpToDate(ev.LastLogIndex, ev.LastLogTerm) {
			n.VotedFor = ev.From
			return map[string]any{"granted": true, "term": n.CurrentTerm}
		}
		return map[string]any{"granted": false, "term": n.CurrentTerm}
	case "append_entries":
		n.BecomeTerm(ev.Term)
		if ev.Term < n.CurrentTerm {
			return map[string]any{"ok": false, "term": n.CurrentTerm}
		}
		n.Role = "follower"
		if ev.PrevLogIndex > 0 {
			if ev.PrevLogIndex > n.Log.LastIndex() || n.Log.TermAt(ev.PrevLogIndex) != ev.PrevLogTerm {
				return map[string]any{"ok": false, "term": n.CurrentTerm}
			}
		}
		n.Log.AppendEntries(ev.PrevLogIndex, ev.Entries)
		if ev.LeaderCommit > n.CommitIndex {
			lastNew := n.Log.LastIndex()
			if ev.LeaderCommit < lastNew {
				n.CommitIndex = ev.LeaderCommit
			} else {
				n.CommitIndex = lastNew
			}
		}
		return map[string]any{"ok": true, "term": n.CurrentTerm}
	case "become_leader":
		if ev.Term > n.CurrentTerm {
			n.BecomeTerm(ev.Term)
		}
		n.Role = "leader"
		n.MatchIndex = map[string]int{n.ID: n.Log.LastIndex()}
		return map[string]any{"role": n.Role, "term": n.CurrentTerm}
	case "client_cmd":
		idx := n.Log.LastIndex() + 1
		n.Log.Entries = append(n.Log.Entries, LogEntry{Index: idx, Term: n.CurrentTerm, Cmd: ev.Cmd})
		n.MatchIndex[n.ID] = idx
		return map[string]any{"index": idx}
	case "append_ack":
		if ev.Term > n.CurrentTerm {
			n.BecomeTerm(ev.Term)
			return map[string]any{"commit_index": n.CommitIndex}
		}
		if n.Role != "leader" || ev.Term < n.CurrentTerm {
			return map[string]any{"commit_index": n.CommitIndex}
		}
		if ev.MatchIndex > n.MatchIndex[ev.Peer] {
			n.MatchIndex[ev.Peer] = ev.MatchIndex
		}
		// Raft 5.4.2: leader may only advance CommitIndex for entries from CurrentTerm
		for idx := n.Log.LastIndex(); idx > n.CommitIndex; idx-- {
			if n.Log.TermAt(idx) != n.CurrentTerm {
				continue
			}
			cnt := 0
			for _, mi := range n.MatchIndex {
				if mi >= idx {
					cnt++
				}
			}
			if cnt*2 > ev.PeerCount {
				n.CommitIndex = idx
				break
			}
		}
		return map[string]any{"commit_index": n.CommitIndex}
	}
	return map[string]any{}
}
"""
    main_go = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var events []Event
	_ = json.Unmarshal(raw, &events)
	n := NewNode("n1")
	replies := make([]map[string]any, 0, len(events))
	for _, ev := range events {
		replies = append(replies, HandleEvent(n, ev))
	}
	out := map[string]any{
		"term":         n.CurrentTerm,
		"role":         n.Role,
		"voted_for":    n.VotedFor,
		"commit_index": n.CommitIndex,
		"log":          n.Log.Entries,
		"replies":      replies,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""
    pub_inputs = [
        [
            {"kind": "append_entries", "term": 2, "prev_log_index": 0, "prev_log_term": 0, "leader_commit": 1, "entries": [{"index": 1, "term": 1, "cmd": "a"}, {"index": 2, "term": 2, "cmd": "stale"}]},
            {"kind": "append_entries", "term": 3, "prev_log_index": 1, "prev_log_term": 1, "leader_commit": 5, "entries": [{"index": 2, "term": 3, "cmd": "fresh"}]},
            {"kind": "request_vote", "term": 4, "from": "n2", "last_log_index": 1, "last_log_term": 2},
            {"kind": "request_vote", "term": 4, "from": "n3", "last_log_index": 2, "last_log_term": 3},
        ],
    ]
    priv_inputs = [
        # Raft 5.4.2 Figure 8 test: leader at term 4 must NOT commit term-2 entry until term-4 entry is replicated to majority!
        [
            {"kind": "append_entries", "term": 2, "prev_log_index": 0, "prev_log_term": 0, "leader_commit": 0, "entries": [{"index": 1, "term": 1, "cmd": "x"}, {"index": 2, "term": 2, "cmd": "y"}]},
            {"kind": "become_leader", "term": 4},
            {"kind": "append_ack", "term": 4, "peer": "n2", "match_index": 2, "peer_count": 3},
            {"kind": "client_cmd", "cmd": "z"},
            {"kind": "append_ack", "term": 4, "peer": "n2", "match_index": 3, "peer_count": 3},
        ],
        # Higher term resets VotedFor + prev_log_term mismatch rejects AppendEntries + higher-term ack steps down leader
        [
            {"kind": "request_vote", "term": 2, "from": "n2", "last_log_index": 0, "last_log_term": 0},
            {"kind": "request_vote", "term": 3, "from": "n3", "last_log_index": 0, "last_log_term": 0},
            {"kind": "append_entries", "term": 3, "prev_log_index": 2, "prev_log_term": 1, "leader_commit": 0, "entries": [{"index": 3, "term": 3, "cmd": "bad"}]},
            {"kind": "become_leader", "term": 4},
            {"kind": "append_ack", "term": 5, "peer": "n2", "match_index": 0, "peer_count": 3},
        ],
    ]
    return {
        "slug": "hashicorp/raft",
        "lic": "MPL-2.0",
        "split": "train",
        "subtrack": "3b_raft_consensus_go",
        "lang": "go",
        "starter": {"log.go": starter_log, "state.go": starter_state, "raft.go": starter_raft, "main.go": main_go},
        "gold": {"log.go": gold_log, "state.go": gold_state, "raft.go": gold_raft, "main.go": main_go},
        "contract": contract_go("main.go"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are refactoring a multi-file Go Raft consensus state machine accompanied by upstream `hashicorp/raft` sources in `src://`.\n\n"
            "### Multi-File Workspace (`dst://`)\n"
            "- `log.go`: `RaftLog` storage and conflict-aware `AppendEntries`.\n"
            "- `state.go`: `NodeState`, term transitions (`BecomeTerm`), and log up-to-date comparison.\n"
            "- `raft.go`: `HandleEvent` handling `request_vote`, `append_entries`, `become_leader`, `client_cmd`, and `append_ack`.\n"
            "- `main.go`: replays JSON event slice on node `n1` and prints final state + replies.\n\n"
            "### Consensus Safety Contract\n"
            "- Advancing to a higher term must revert role to `follower` and clear `VotedFor`.\n"
            "- `request_vote` must reject candidates whose log is less up-to-date than the receiver's log (compare `LastTerm`, then `LastIndex`).\n"
            "- `append_entries` must verify `PrevLogIndex`/`PrevLogTerm`, truncate conflicting log suffixes before appending, and clamp `CommitIndex` to `min(LeaderCommit, LastIndex)`.\n"
            "- `append_ack` must step down if `ev.Term > CurrentTerm` and enforce Raft §5.4.2: a leader may only advance `CommitIndex` to an index `N` replicated on a strict majority (`count * 2 > PeerCount`) whose entry term equals `CurrentTerm`."
        ),
        "think_design": "I will fix conflicting-suffix truncation in `log.go`, clear `VotedFor` on term advance and add `IsLogUpToDate` in `state.go`, and enforce `PrevLog` consistency, clamped `LeaderCommit`, leader step-down, and Raft §5.4.2 current-term commit safety in `raft.go`.",
        "summary": "Refactored `log.go`, `state.go`, and `raft.go` to enforce all Raft log-matching, election, and §5.4.2 commit safety invariants.",
    }


# =============================================================================
# Task 25 (3B, train, Python): syndtr/goleveldb — Multi-file LSM WAL/MemTable/SSTable
# =============================================================================

def _spec_3b_py_goleveldb() -> dict[str, Any]:
    starter_wal = """import json, zlib

def encode_record(seq: int, kind: str, key: str, val: str | None) -> str:
    payload = json.dumps({"seq": seq, "kind": kind, "key": key, "val": val}, sort_keys=True, separators=(",", ":"))
    crc = zlib.crc32(payload.encode("utf-8")) & 0xFFFFFFFF
    return f"{crc:08x}|{payload}"

def replay_wal(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        if "|" in line:
            _, payload = line.split("|", 1)
            out.append(json.loads(payload))
    return out
"""
    gold_wal = """import json, zlib

def encode_record(seq: int, kind: str, key: str, val: str | None) -> str:
    payload = json.dumps({"seq": seq, "kind": kind, "key": key, "val": val}, sort_keys=True, separators=(",", ":"))
    crc = zlib.crc32(payload.encode("utf-8")) & 0xFFFFFFFF
    return f"{crc:08x}|{payload}"

def replay_wal(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        if "|" not in line:
            break
        crc_hex, payload = line.split("|", 1)
        try:
            want = int(crc_hex, 16)
            got = zlib.crc32(payload.encode("utf-8")) & 0xFFFFFFFF
            if got != want:
                break
            rec = json.loads(payload)
            if not isinstance(rec, dict) or "seq" not in rec or "kind" not in rec or "key" not in rec:
                break
            out.append(rec)
        except Exception:
            break
    return out
"""
    starter_mem = """class MemTable:
    def __init__(self):
        self._data = {}

    def apply(self, seq: int, kind: str, key: str, val: str | None):
        if kind == "put":
            self._data[key] = (seq, kind, val)
        elif kind == "del":
            self._data.pop(key, None)

    def entries(self):
        return sorted((k, v[0], v[1], v[2]) for k, v in self._data.items())
"""
    gold_mem = """class MemTable:
    def __init__(self):
        # Preserve versioned history per key so snapshots and tombstones never lose older/tombstone state
        self._versions: dict[str, list[tuple[int, str, str | None]]] = {}

    def apply(self, seq: int, kind: str, key: str, val: str | None):
        self._versions.setdefault(key, []).append((seq, kind, val))

    def entries(self):
        out = []
        for k in sorted(self._versions.keys()):
            for seq, kind, val in sorted(self._versions[k], key=lambda x: -x[0]):
                out.append((k, seq, kind, val))
        return out
"""
    starter_sst = """class LsmEngine:
    def __init__(self):
        self.levels: list[list[tuple[str, int, str, str | None]]] = []

    def flush(self, mem_entries: list[tuple[str, int, str, str | None]]):
        if mem_entries:
            self.levels.insert(0, list(mem_entries))

    def get(self, key: str, snapshot_seq: int | None = None):
        for tbl in self.levels:
            for k, seq, kind, val in tbl:
                if k == key:
                    return val if kind == "put" else None
        return None

    def scan(self, start: str, end: str, snapshot_seq: int | None = None):
        best = {}
        for tbl in reversed(self.levels):
            for k, seq, kind, val in tbl:
                if start <= k < end:
                    best[k] = val
        return [[k, best[k]] for k in sorted(best.keys())]

    def compact(self):
        pass
"""
    gold_sst = """class LsmEngine:
    def __init__(self):
        self.levels: list[list[tuple[str, int, str, str | None]]] = []

    def flush(self, mem_entries: list[tuple[str, int, str, str | None]]):
        if mem_entries:
            self.levels.insert(0, list(mem_entries))

    def _latest_for_key(self, key: str, snapshot_seq: int | None):
        best_seq = -1
        best = None
        for tbl in self.levels:
            for k, seq, kind, val in tbl:
                if k != key:
                    continue
                if snapshot_seq is not None and seq > snapshot_seq:
                    continue
                if seq > best_seq:
                    best_seq = seq
                    best = (kind, val)
        return best

    def get(self, key: str, snapshot_seq: int | None = None):
        res = self._latest_for_key(key, snapshot_seq)
        if res is None or res[0] == "del":
            return None
        return res[1]

    def scan(self, start: str, end: str, snapshot_seq: int | None = None):
        best: dict[str, tuple[int, str, str | None]] = {}
        for tbl in self.levels:
            for k, seq, kind, val in tbl:
                if not (start <= k < end):
                    continue
                if snapshot_seq is not None and seq > snapshot_seq:
                    continue
                cur = best.get(k)
                if cur is None or seq > cur[0]:
                    best[k] = (seq, kind, val)
        return [[k, v[2]] for k, v in sorted(best.items()) if v[1] == "put"]

    def compact(self, min_snapshot_seq: int | None = None):
        # Merge all levels into one sorted base level, keeping latest version per key
        # (and preserving any version visible at min_snapshot_seq if requested)
        all_recs = [rec for tbl in self.levels for rec in tbl]
        by_key: dict[str, list[tuple[int, str, str | None]]] = {}
        for k, seq, kind, val in all_recs:
            by_key.setdefault(k, []).append((seq, kind, val))
        merged = []
        for k in sorted(by_key.keys()):
            vers = sorted(by_key[k], key=lambda x: -x[0])
            if min_snapshot_seq is None:
                top_seq, top_kind, top_val = vers[0]
                if top_kind == "put":
                    merged.append((k, top_seq, top_kind, top_val))
            else:
                kept = []
                seen_snap = False
                for seq, kind, val in vers:
                    if seq > min_snapshot_seq:
                        kept.append((seq, kind, val))
                    elif not seen_snap:
                        kept.append((seq, kind, val))
                        seen_snap = True
                for seq, kind, val in kept:
                    merged.append((k, seq, kind, val))
        self.levels = [merged] if merged else []
"""
    main_py = """import json, sys
from memtable import MemTable
from sstable import LsmEngine
from wal import encode_record, replay_wal

req = json.loads(sys.stdin.read())
eng = LsmEngine()
mem = MemTable()
seq = 0
outputs = []
for op in req["ops"]:
    kind = op["op"]
    if kind == "put":
        seq += 1
        mem.apply(seq, "put", op["key"], op["val"])
    elif kind == "del":
        seq += 1
        mem.apply(seq, "del", op["key"], None)
    elif kind == "flush":
        eng.flush(mem.entries())
        mem = MemTable()
    elif kind == "compact":
        eng.compact()
    elif kind == "wal_recover":
        # Build WAL lines with optional injected corruption, then recover into fresh memtable + flush
        lines = []
        for rec in op["records"]:
            if "corrupt" in rec:
                lines.append(rec["corrupt"])
            else:
                seq += 1
                lines.append(encode_record(seq, rec["kind"], rec["key"], rec.get("val")))
        recovered = replay_wal(lines)
        rmem = MemTable()
        for r in recovered:
            rmem.apply(r["seq"], r["kind"], r["key"], r["val"])
        eng.flush(rmem.entries())
        outputs.append({"recovered_count": len(recovered)})
    elif kind == "get":
        # Check live memtable + SSTables together via temporary view
        view = LsmEngine()
        view.levels = ([mem.entries()] if mem.entries() else []) + list(eng.levels)
        outputs.append(view.get(op["key"], op.get("snap")))
    elif kind == "scan":
        view = LsmEngine()
        view.levels = ([mem.entries()] if mem.entries() else []) + list(eng.levels)
        outputs.append(view.scan(op["start"], op["end"], op.get("snap")))
print(json.dumps({"outputs": outputs, "level_count": len(eng.levels)}, sort_keys=True))
"""
    pub_inputs = [
        {"ops": [
            {"op": "put", "key": "a", "val": "v1"},
            {"op": "put", "key": "b", "val": "v2"},
            {"op": "flush"},
            {"op": "del", "key": "a"},
            {"op": "flush"},
            {"op": "get", "key": "a"},
            {"op": "get", "key": "a", "snap": 2},
            {"op": "scan", "start": "a", "end": "z"},
            {"op": "compact"},
            {"op": "get", "key": "a"},
            {"op": "get", "key": "b"},
        ]},
    ]
    priv_inputs = [
        # Crash recovery stops at first corrupt WAL tail record (ignoring trailing garbage/torn writes) + tombstone shadowing across 3 flushed levels
        {"ops": [
            {"op": "put", "key": "k1", "val": "old1"},
            {"op": "put", "key": "k2", "val": "old2"},
            {"op": "put", "key": "k3", "val": "old3"},
            {"op": "flush"},
            {"op": "wal_recover", "records": [
                {"kind": "del", "key": "k2"},
                {"kind": "put", "key": "k1", "val": "new1"},
                {"corrupt": "deadbeef|{\"key\":\"k3\",\"kind\":\"put\",\"seq\":99,\"val\":\"corrupt\"}"},
                {"kind": "put", "key": "k4", "val": "after_tear"},
            ]},
            {"op": "scan", "start": "k0", "end": "k9"},
            {"op": "scan", "start": "k0", "end": "k9", "snap": 3},
            {"op": "compact"},
            {"op": "scan", "start": "k0", "end": "k9"},
        ]},
        # Multiple overwrites & deletes within same MemTable before flush + snapshot reads
        {"ops": [
            {"op": "put", "key": "x", "val": "1"},
            {"op": "put", "key": "x", "val": "2"},
            {"op": "del", "key": "x"},
            {"op": "put", "key": "x", "val": "3"},
            {"op": "get", "key": "x", "snap": 1},
            {"op": "get", "key": "x", "snap": 2},
            {"op": "get", "key": "x", "snap": 3},
            {"op": "get", "key": "x", "snap": 4},
            {"op": "flush"},
            {"op": "compact"},
            {"op": "get", "key": "x"},
        ]},
    ]
    return {
        "slug": "syndtr/goleveldb",
        "lic": "BSD-2-Clause",
        "split": "train",
        "subtrack": "3b_lsm_storage_py",
        "lang": "python",
        "starter": {"wal.py": starter_wal, "memtable.py": starter_mem, "sstable.py": starter_sst, "main.py": main_py},
        "gold": {"wal.py": gold_wal, "memtable.py": gold_mem, "sstable.py": gold_sst, "main.py": main_py},
        "contract": contract_py("main.py"),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "prompt": (
            "You are refactoring a multi-file Python LSM-tree storage engine accompanied by upstream `syndtr/goleveldb` sources in `src://`.\n\n"
            "### Multi-File Workspace (`dst://`)\n"
            "- `wal.py`: CRC32-framed WAL encoder and crash-safe `replay_wal`.\n"
            "- `memtable.py`: versioned `MemTable` recording sequence-numbered puts and delete tombstones.\n"
            "- `sstable.py`: `LsmEngine` supporting `flush`, snapshot-aware `get`/`scan`, and `compact`.\n"
            "- `main.py`: executes operation batches and emits JSON `{\"outputs\": [...], \"level_count\": ...}`.\n\n"
            "### Storage Semantics\n"
            "- `replay_wal` must verify each record's CRC32 checksum and stop replay immediately at the first malformed or corrupted record (torn-tail recovery).\n"
            "- Deletes must be retained as sequence-numbered tombstones in `MemTable` so newer tombstones shadow older flushed SSTables and historical snapshots (`snap`) still see versions `<= snap`.\n"
            "- `compact` merges all flushed levels into 1 sorted level, dropping shadowed older versions and bottom-level tombstones."
        ),
        "think_design": "All three storage modules need coordinated fixes: `wal.py` must verify CRC32 and stop at the first torn/corrupt record; `memtable.py` must store sequence-numbered version lists including delete tombstones instead of dropping keys; and `sstable.py` must honor `snapshot_seq`, tombstone shadowing in `get`/`scan`, and full merge compaction.",
        "summary": "Refactored `wal.py`, `memtable.py`, and `sstable.py` for CRC32 torn-tail recovery, sequence-numbered tombstones, snapshot reads, and full compaction.",
    }


# =============================================================================
# Task 26 (3B, dev, C): cloudflare/boringtun — Sliding-Window Anti-Replay & Session Rekey
# =============================================================================

def _spec_3b_c_boringtun() -> dict[str, Any]:
    starter_h = """#ifndef REPLAY_SESSION_H
#define REPLAY_SESSION_H

#include <stdint.h>

typedef struct {
    uint64_t last;
    uint64_t bitmap;
    int initialized;
} ReplayWindow;

typedef struct {
    int cur_key_id;
    int prev_key_id;
    ReplayWindow cur_win;
    ReplayWindow prev_win;
    int accepted;
    int rejected;
} SessionState;

void rw_init(ReplayWindow *w);
int rw_check_and_update(ReplayWindow *w, uint64_t counter);
void session_init(SessionState *s, int key_id);
void session_rekey(SessionState *s, int new_key_id);
int session_recv(SessionState *s, int key_id, uint64_t counter);

#endif
"""
    gold_h = """#ifndef REPLAY_SESSION_H
#define REPLAY_SESSION_H

#include <stdint.h>

#define REPLAY_WINDOW_SIZE 64ULL

typedef struct {
    uint64_t last;
    uint64_t bitmap;
    int initialized;
} ReplayWindow;

typedef struct {
    int cur_key_id;
    int prev_key_id;
    int has_prev;
    ReplayWindow cur_win;
    ReplayWindow prev_win;
    int accepted;
    int rejected;
} SessionState;

void rw_init(ReplayWindow *w);
int rw_check_and_update(ReplayWindow *w, uint64_t counter);
void session_init(SessionState *s, int key_id);
void session_rekey(SessionState *s, int new_key_id);
int session_recv(SessionState *s, int key_id, uint64_t counter);

#endif
"""
    starter_replay = """#include "replay.h"

void rw_init(ReplayWindow *w) {
    w->last = 0;
    w->bitmap = 0;
    w->initialized = 0;
}

int rw_check_and_update(ReplayWindow *w, uint64_t counter) {
    if (!w->initialized) {
        w->initialized = 1;
        w->last = counter;
        w->bitmap = 1ULL;
        return 1;
    }
    if (counter > w->last) {
        uint64_t diff = counter - w->last;
        w->bitmap <<= diff;
        w->bitmap |= 1ULL;
        w->last = counter;
        return 1;
    }
    return 0;
}
"""
    gold_replay = """#include "replay.h"

void rw_init(ReplayWindow *w) {
    w->last = 0;
    w->bitmap = 0;
    w->initialized = 0;
}

int rw_check_and_update(ReplayWindow *w, uint64_t counter) {
    if (!w->initialized) {
        w->initialized = 1;
        w->last = counter;
        w->bitmap = 1ULL;
        return 1;
    }
    if (counter > w->last) {
        uint64_t diff = counter - w->last;
        if (diff >= REPLAY_WINDOW_SIZE) {
            w->bitmap = 1ULL;
        } else {
            w->bitmap = (w->bitmap << diff) | 1ULL;
        }
        w->last = counter;
        return 1;
    }
    uint64_t back = w->last - counter;
    if (back >= REPLAY_WINDOW_SIZE) {
        return 0;
    }
    uint64_t mask = 1ULL << back;
    if (w->bitmap & mask) {
        return 0;
    }
    w->bitmap |= mask;
    return 1;
}
"""
    starter_session = """#include "replay.h"

void session_init(SessionState *s, int key_id) {
    s->cur_key_id = key_id;
    s->prev_key_id = -1;
    rw_init(&s->cur_win);
    rw_init(&s->prev_win);
    s->accepted = 0;
    s->rejected = 0;
}

void session_rekey(SessionState *s, int new_key_id) {
    s->cur_key_id = new_key_id;
    rw_init(&s->cur_win);
}

int session_recv(SessionState *s, int key_id, uint64_t counter) {
    int ok = 0;
    if (key_id == s->cur_key_id) {
        ok = rw_check_and_update(&s->cur_win, counter);
    }
    if (ok) s->accepted++;
    else s->rejected++;
    return ok;
}
"""
    gold_session = """#include "replay.h"

void session_init(SessionState *s, int key_id) {
    s->cur_key_id = key_id;
    s->prev_key_id = -1;
    s->has_prev = 0;
    rw_init(&s->cur_win);
    rw_init(&s->prev_win);
    s->accepted = 0;
    s->rejected = 0;
}

void session_rekey(SessionState *s, int new_key_id) {
    s->prev_key_id = s->cur_key_id;
    s->prev_win = s->cur_win;
    s->has_prev = 1;
    s->cur_key_id = new_key_id;
    rw_init(&s->cur_win);
}

int session_recv(SessionState *s, int key_id, uint64_t counter) {
    int ok = 0;
    if (key_id == s->cur_key_id) {
        ok = rw_check_and_update(&s->cur_win, counter);
    } else if (s->has_prev && key_id == s->prev_key_id) {
        ok = rw_check_and_update(&s->prev_win, counter);
    }
    if (ok) s->accepted++;
    else s->rejected++;
    return ok;
}
"""
    main_c = """#include "replay.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    int init_key = 0, nops = 0;
    if (scanf("%d %d", &init_key, &nops) != 2) return 1;
    SessionState s;
    session_init(&s, init_key);
    printf("{\\"decisions\\":[");
    int first = 1;
    for (int i = 0; i < nops; ++i) {
        char cmd[16];
        scanf("%15s", cmd);
        if (strcmp(cmd, "R") == 0) {
            int kid = 0;
            uint64_t ctr = 0;
            scanf("%d %" SCNu64, &kid, &ctr);
            int ok = session_recv(&s, kid, ctr);
            if (!first) printf(",");
            printf("%d", ok);
            first = 0;
        } else if (strcmp(cmd, "K") == 0) {
            int nkid = 0;
            scanf("%d", &nkid);
            session_rekey(&s, nkid);
        }
    }
    printf("],\\"accepted\\":%d,\\"rejected\\":%d,\\"cur_last\\":%" PRIu64 "}\\n",
           s.accepted, s.rejected, s.cur_win.last);
    return 0;
}
"""
    pub_inputs = [
        # Out-of-order within 64-pkt window, duplicates, and previous-key grace delivery after rekey
        "1 11\nR 1 10\nR 1 5\nR 1 5\nR 1 10\nR 1 0\nK 2\nR 2 0\nR 1 8\nR 1 5\nR 2 0\nR 2 1\n",
    ]
    priv_inputs = [
        # Boundary jump >= 64 (must not invoke UB shift!), exact window edge (last - 63 accepted, last - 64 rejected), second rekey retires key 1
        "10 15\nR 10 0\nR 10 64\nR 10 1\nR 10 0\nR 10 1\nR 10 200\nR 10 137\nR 10 136\nR 10 137\nK 11\nR 10 199\nR 11 5\nK 12\nR 10 198\nR 11 3\n",
        # Large 64-bit counters near uint64 boundary and reordered burst
        "7 10\nR 7 1000000000000\nR 7 1000000000063\nR 7 1000000000000\nR 7 1000000000001\nR 7 1000000000064\nR 7 1000000000000\nR 7 1000000000001\nR 7 1000000000002\nK 8\nR 7 1000000000050\n",
    ]
    return {
        "slug": "cloudflare/boringtun",
        "lic": "BSD-3-Clause",
        "split": "dev",
        "subtrack": "3b_antireplay_rekey_c",
        "lang": "c",
        "starter": {"replay.h": starter_h, "replay.c": starter_replay, "session.c": starter_session, "main.c": main_c},
        "gold": {"replay.h": gold_h, "replay.c": gold_replay, "session.c": gold_session, "main.c": main_c},
        "contract": contract_c("main.c", extra_srcs=["replay.c", "session.c"]),
        "pub_inputs": pub_inputs,
        "priv_inputs": priv_inputs,
        "raw_stdin": True,
        "prompt": (
            "You are refactoring a multi-file C sliding-window anti-replay and session key-rotation module accompanied by upstream `cloudflare/boringtun` sources in `src://`.\n\n"
            "### Multi-File Workspace (`dst://`)\n"
            "- `replay.h`: `ReplayWindow` and `SessionState` definitions.\n"
            "- `replay.c`: 64-packet sliding-window anti-replay filter (`rw_init`, `rw_check_and_update`).\n"
            "- `session.c`: session initialization, rekeying (`session_rekey`), and packet admission (`session_recv`).\n"
            "- `main.c`: processes `R <key_id> <counter>` and `K <new_key_id>` commands and emits JSON `{decisions, accepted, rejected, cur_last}`.\n\n"
            "### Security & Protocol Invariants\n"
            "- Accept packets with `counter > last` (advancing the 64-bit window safely without undefined shift behavior when `diff >= 64`) AND out-of-order unseen packets with `last - counter < 64`.\n"
            "- Reject all duplicates and any packet with `last - counter >= 64`.\n"
            "- `session_rekey(new_key_id)` must rotate the current key and its anti-replay window into the previous-key slot (retiring any older previous key) so in-flight packets encrypted under the immediately preceding key remain verifiable against its preserved replay window."
        ),
        "think_design": "I will add `REPLAY_WINDOW_SIZE` and `has_prev` to `replay.h`, implement out-of-order bitmap tracking and safe `diff >= 64` reset in `replay.c`, and preserve the previous key + replay window across rekeying in `session.c`.",
        "summary": "Refactored `replay.h`, `replay.c`, and `session.c` for safe 64-packet sliding-window anti-replay and dual-key grace-period rekeying.",
    }


def mine_track3(used_repos: set[str], out_dir: Path) -> list[dict[str, Any]]:
    builders = [
        _spec_3a_go_anko,
        _spec_3a_rust_rhai,
        _spec_3a_py_goja,
        _spec_3b_go_raft,
        _spec_3b_py_goleveldb,
        _spec_3b_c_boringtun,
    ]
    records: list[dict[str, Any]] = []
    for idx, fn in enumerate(builders, 1):
        sp = fn()
        slug = sp["slug"]
        # Sanity check: >= 3 distinct files modified between starter and gold
        mod_count = sum(1 for k, v in sp["gold"].items() if sp["starter"].get(k) != v)
        if mod_count < 3:
            raise RuntimeError(f"Track 3 task {sp['subtrack']} modified only {mod_count} files (< 3 required)!")

        with clone_ephemeral_repo(slug, sp["lic"], out_dir, used_repos) as (rdir, prov):
            src_files = collect_upstream_files(rdir, max_files=8, max_total_bytes=96_000, prefix="upstream/")
            for k, v in sp["starter"].items():
                src_files[f"starter/{k}"] = v.encode("utf-8")
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"t3_{idx:02d}_{slug_id(slug)}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"t3_{idx:02d}_{slug_id(slug)}_dst")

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

            tid = f"s8w4_t3_{sp['subtrack']}_{slug_id(slug)}"
            row = {
                "id": tid,
                "task_id": tid,
                "split": sp["split"],
                "track": TRACK3_NAME,
                "subtrack": sp["subtrack"],
                "operator": "vm_nocrutch_refactor",
                "engine_family": "vm_and_systems_multifile",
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
                "modified_file_count": mod_count,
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
            gold_plan, neg_plan = _t3_plans(
                read_files=read_files,
                gold_files={f"dst://{k}": v for k, v in sp["gold"].items()},
                think_design=sp["think_design"],
                summary=sp["summary"],
            )
            used_repos.add(normalize_repo_url(slug))
            records.append({"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan})
            print(f"  [T3 {idx:02d}/06] {sp['split']:5s} {sp['lang']:6s} {tid:44s} (mod={mod_count}, {prov['license']}) RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()
    return records
