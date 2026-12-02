#!/usr/bin/env python3
"""Track A specs for Wave 35 (`wave35-parsers-ast-eval`):
Real-OSS Lexers, Parsers & AST/Template Evaluators across 6 languages
(Rust, Go, Python, TypeScript, C, OCaml) — 60 train / 12 eval = 72 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave35_compilers_interpreters_vms import (
    TRACK_A_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        bucket.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# RUST (10 train + 2 eval):
#   Train 1: jsdf/lisp.rs (MIT) — Scheme/Lisp parser & evaluator
#   Train 2: CasualX/pupil-rs (MIT) — Arithmetic expression lexer/parser/eval
#   Eval:    orhanbalci/ferrocron (MIT) — no_std cron parser & schedule evaluator
# ===========================================================================

def _build_rust_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: jsdf/lisp.rs (MIT) ---
    repo1 = "jsdf/lisp.rs"
    lisp_rs = read_repo_file("rust", repo1, "src/lisp.rs")

    def lisp_ws(main_rs: str) -> dict[str, str]:
        return {
            "src/lisp.rs": lisp_rs,
            "src/main.rs": main_rs,
        }

    # A-rust-01 (exec): S-expr parsing & nested arithmetic/comparison evaluation
    _safe_add(train, errors, "w35_a_rs_lisprs_01", lambda: build_exec_row(
        task_id="w35_a_rs_lisprs_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lisp.rs"],
        workspace_files=lisp_ws("""#![allow(dead_code, unused_imports, unused_variables)]
include!("lisp.rs");

fn eval_str(src: &str) -> String {
    let env = standard_env();
    let v = eval(parse(src), env);
    format_val(&v)
}

fn main() {
    let r1 = eval_str("(+ (* 3 4) (- 20 5 2) (/ 36 6))");
    let r2 = eval_str("(if (> (* 4 5) (+ 9 9)) (+ 100 23) (- 50 7))");
    let r3 = eval_str("(if (not (= 7 (+ 3 4))) 11 (* 6 7))");
    let r4 = eval_str("(list (+ 1 2) (* 3 5) (quote (alpha beta)))");
    println!(
        r#"{{"arith":"{}","branch_t":"{}","branch_f":"{}","quoted_list":"{}"}}"#,
        r1, r2, r3, r4
    );
}
"""),
        run_config={"entry": "src/main.rs"},
        schema_description='JSON object with string keys `arith`, `branch_t`, `branch_f`, and `quoted_list`.',
        subtopic="sexpr_lisp_eval",
    ))

    # A-rust-02 (exec): Tokenization, AST list lengths, and `begin` sequencing
    _safe_add(train, errors, "w35_a_rs_lisprs_02", lambda: build_exec_row(
        task_id="w35_a_rs_lisprs_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lisp.rs"],
        workspace_files=lisp_ws("""#![allow(dead_code, unused_imports, unused_variables)]
include!("lisp.rs");

fn ast_depth(v: &Val) -> usize {
    match v {
        Val::List(xs) => 1 + xs.iter().map(ast_depth).max().unwrap_or(0),
        _ => 0,
    }
}

fn main() {
    let src = "(begin (list 1 2 3) (if (<= 5 5) (+ 10 (* 2 8)) 0))";
    let toks = tokenize(src);
    let ast = parse(src);
    let depth = ast_depth(&ast);
    let res = eval(ast, standard_env());
    let cmp_ge = eval(parse("(>= (- 15 4) (+ 5 6))"), standard_env());
    let cmp_lt = eval(parse("(< (/ 18 3) (* 2 3))"), standard_env());
    println!(
        r#"{{"token_count":{},"ast_depth":{},"begin_val":"{}","ge":"{}","lt":"{}"}}"#,
        toks.len(),
        depth,
        format_val(&res),
        format_val(&cmp_ge),
        format_val(&cmp_lt)
    );
}
"""),
        run_config={"entry": "src/main.rs"},
        schema_description='JSON object with `token_count` (int), `ast_depth` (int), `begin_val` (string), `ge` (string), `lt` (string).',
        subtopic="sexpr_ast_depth_and_begin",
    ))

    # A-rust-03 (exec): Environment lookup (`pi`), nested `if` falsy `#f` handling, quote preservation
    _safe_add(train, errors, "w35_a_rs_lisprs_03", lambda: build_exec_row(
        task_id="w35_a_rs_lisprs_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lisp.rs"],
        workspace_files=lisp_ws("""#![allow(dead_code, unused_imports, unused_variables)]
include!("lisp.rs");

fn main() {
    let q = eval(parse("(quote (if (< 1 2) (+ 3 4) 9))"), standard_env());
    let c1 = eval(parse("(if (quote #f) 101 202)"), standard_env());
    let c2 = eval(parse("(if (quote #t) 303 404)"), standard_env());
    let c3 = eval(parse("(if 0 505 606)"), standard_env());
    let sub_chain = eval(parse("(- 100 20 15 5)"), standard_env());
    let div_chain = eval(parse("(/ 144 4 3)"), standard_env());
    println!(
        r#"{{"quoted":"{}","if_f":"{}","if_t":"{}","if_zero":"{}","sub_chain":"{}","div_chain":"{}"}}"#,
        format_val(&q),
        format_val(&c1),
        format_val(&c2),
        format_val(&c3),
        format_val(&sub_chain),
        format_val(&div_chain)
    );
}
"""),
        run_config={"entry": "src/main.rs"},
        schema_description='JSON object with string keys `quoted`, `if_f`, `if_t`, `if_zero`, `sub_chain`, `div_chain`.',
        subtopic="lisp_truthiness_and_fold",
    ))

    # A-rust-04 (bugfix): Fix inverted `if` branch selection in jsdf/lisp.rs
    _safe_add(train, errors, "w35_a_rs_lisprs_04", lambda: build_bugfix_row(
        task_id="w35_a_rs_lisprs_04",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lisp.rs"],
        clean_workspace_files=lisp_ws("""#![allow(dead_code, unused_imports, unused_variables)]
include!("lisp.rs");

fn check(src: &str, want: &str) {
    let got = format_val(&eval(parse(src), standard_env()));
    if got != want {
        eprintln!("FAIL {}: got={} want={}", src, got, want);
        std::process::exit(1);
    }
}

fn main() {
    check("(if (> 5 2) 10 20)", "10");
    check("(if (< 5 2) 10 20)", "20");
    check("(if (not (= 3 4)) (+ 7 8) 0)", "15");
    check("(if (quote #f) 99 42)", "42");
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/lisp.rs",
        bug_old="let exp = if !is_false(test_result) { conseq } else { alt };",
        bug_new="let exp = if is_false(test_result) { conseq } else { alt };",
        run_config={"entry": "src/main.rs"},
        subtopic="lisp_if_branch_bugfix",
    ))

    # A-rust-05 (bugfix): Fix `apply_arithmetic` initial accumulator bug on first operand
    _safe_add(train, errors, "w35_a_rs_lisprs_05", lambda: build_bugfix_row(
        task_id="w35_a_rs_lisprs_05",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lisp.rs"],
        clean_workspace_files=lisp_ws("""#![allow(dead_code, unused_imports, unused_variables)]
include!("lisp.rs");

fn check(src: &str, want: &str) {
    let got = format_val(&eval(parse(src), standard_env()));
    if got != want {
        eprintln!("FAIL {}: got={} want={}", src, got, want);
        std::process::exit(1);
    }
}

fn main() {
    check("(- 20 5 3)", "12");
    check("(* 3 4 5)", "60");
    check("(/ 120 5 4)", "6");
    check("(+ 10 20 30)", "60");
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/lisp.rs",
        bug_old="if i == 0 { operand } else { operator(accumulated, operand) }",
        bug_new="operator(accumulated, operand)",
        run_config={"entry": "src/main.rs"},
        subtopic="lisp_arithmetic_fold_bugfix",
    ))

    # --- Train Repo 2: z2oh/sexe (Unlicense) — AST expression evaluator ---
    repo2 = "z2oh/sexe"
    sexe_rs = read_repo_file("rust", repo2, "sexe-expression/src/lib.rs")

    def sexe_ws(main_rs: str) -> dict[str, str]:
        return {
            "src/lib.rs": sexe_rs,
            "src/main.rs": main_rs,
        }

    sexe_run = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "sexe_expression",
    }

    # A-rust-06 (exec): Binary, unary & variable AST evaluation in sexe-expression
    _safe_add(train, errors, "w35_a_rs_sexe_01", lambda: build_exec_row(
        task_id="w35_a_rs_sexe_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["sexe-expression/src/lib.rs"],
        workspace_files=sexe_ws("""extern crate sexe_expression;
use std::collections::HashMap;
use sexe_expression::{BinaryOperator, ExpressionNode, UnaryOperator};

fn c(v: f64) -> Box<ExpressionNode> { Box::new(ExpressionNode::ConstantExprNode { value: v }) }
fn var(k: &str) -> Box<ExpressionNode> { Box::new(ExpressionNode::VariableExprNode { variable_key: k.into() }) }
fn bin(op: BinaryOperator, l: Box<ExpressionNode>, r: Box<ExpressionNode>) -> Box<ExpressionNode> {
    Box::new(ExpressionNode::BinaryExprNode { operator: op, left_node: l, right_node: r })
}
fn un(op: UnaryOperator, ch: Box<ExpressionNode>) -> Box<ExpressionNode> {
    Box::new(ExpressionNode::UnaryExprNode { operator: op, child_node: ch })
}

fn main() {
    let mut vars = HashMap::new();
    vars.insert("x".into(), 3.0);
    vars.insert("y".into(), 4.0);
    // (x^2 + y^2) - abs(-7) * 2
    let ast = bin(
        BinaryOperator::Subtraction,
        bin(
            BinaryOperator::Addition,
            bin(BinaryOperator::Exponentiation, var("x"), c(2.0)),
            bin(BinaryOperator::Exponentiation, var("y"), c(2.0)),
        ),
        bin(
            BinaryOperator::Multiplication,
            un(UnaryOperator::Abs, un(UnaryOperator::Negation, c(7.0))),
            c(2.0),
        ),
    );
    let r1 = ast.evaluate(&vars).unwrap();
    let r2 = bin(
        BinaryOperator::Addition,
        un(UnaryOperator::Floor, c(9.8)),
        un(UnaryOperator::Ceil, c(2.1)),
    ).evaluate(&vars).unwrap();
    println!(r#"{{"expr_val":{},"floor_ceil":{}}}"#, r1 as i64, r2 as i64);
}
"""),
        run_config=sexe_run,
        schema_description='JSON object with ints `expr_val` and `floor_ceil`.',
        subtopic="sexe_ast_eval",
    ))

    # A-rust-07 (exec): N-ary `Log`, `Log2`/`Log10`, and `evaluate_function_over_domain` sampling
    _safe_add(train, errors, "w35_a_rs_sexe_02", lambda: build_exec_row(
        task_id="w35_a_rs_sexe_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["sexe-expression/src/lib.rs"],
        workspace_files=sexe_ws("""extern crate sexe_expression;
use std::collections::HashMap;
use sexe_expression::{BinaryOperator, ExpressionNode, NaryOperator, UnaryOperator, evaluate_function_over_domain};

fn main() {
    let vars = HashMap::new();
    let log_ast = ExpressionNode::NaryExprNode {
        operator: NaryOperator::Log,
        child_nodes: Box::new(vec![
            ExpressionNode::ConstantExprNode { value: 81.0 },
            ExpressionNode::ConstantExprNode { value: 3.0 },
        ]),
    };
    let log2_ast = ExpressionNode::UnaryExprNode {
        operator: UnaryOperator::Log2,
        child_node: Box::new(ExpressionNode::ConstantExprNode { value: 64.0 }),
    };
    // f(x) = 2*x + 1 over [0, 10) resolution 5 -> x = 0,2,4,6,8 -> y = 1,5,9,13,17
    let f = ExpressionNode::BinaryExprNode {
        operator: BinaryOperator::Addition,
        left_node: Box::new(ExpressionNode::BinaryExprNode {
            operator: BinaryOperator::Multiplication,
            left_node: Box::new(ExpressionNode::ConstantExprNode { value: 2.0 }),
            right_node: Box::new(ExpressionNode::VariableExprNode { variable_key: "x".into() }),
        }),
        right_node: Box::new(ExpressionNode::ConstantExprNode { value: 1.0 }),
    };
    let pts = evaluate_function_over_domain(0.0, 10.0, 5, &f);
    let ys: Vec<i64> = pts.iter().map(|(_, y)| *y as i64).collect();
    println!(
        r#"{{"log3_81":{},"log2_64":{},"ys":{:?}}}"#,
        log_ast.evaluate(&vars).unwrap().round() as i64,
        log2_ast.evaluate(&vars).unwrap().round() as i64,
        ys
    );
}
"""),
        run_config=sexe_run,
        schema_description='JSON object with ints `log3_81`, `log2_64` and list of ints `ys`.',
        subtopic="sexe_nary_log_and_domain",
    ))

    # A-rust-08 (exec): Error variants (`VariableNotFoundError`, `WrongNumberOfArgsError`)
    _safe_add(train, errors, "w35_a_rs_sexe_03", lambda: build_exec_row(
        task_id="w35_a_rs_sexe_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["sexe-expression/src/lib.rs"],
        workspace_files=sexe_ws("""extern crate sexe_expression;
use std::collections::HashMap;
use sexe_expression::{EvaluationError, ExpressionNode, NaryOperator};

fn main() {
    let vars = HashMap::new();
    let e_var = ExpressionNode::VariableExprNode { variable_key: "missing".into() }.evaluate(&vars);
    let e_arity = ExpressionNode::NaryExprNode {
        operator: NaryOperator::Log,
        child_nodes: Box::new(vec![ExpressionNode::ConstantExprNode { value: 8.0 }]),
    }.evaluate(&vars);
    let e_ok = ExpressionNode::NaryExprNode {
        operator: NaryOperator::Log,
        child_nodes: Box::new(vec![
            ExpressionNode::ConstantExprNode { value: 1000.0 },
            ExpressionNode::ConstantExprNode { value: 10.0 },
        ]),
    }.evaluate(&vars);
    println!(
        r#"{{"var_not_found":{},"wrong_args":{},"log10_1000":{}}}"#,
        e_var == Err(EvaluationError::VariableNotFoundError),
        e_arity == Err(EvaluationError::WrongNumberOfArgsError),
        e_ok.unwrap().round() as i64
    );
}
"""),
        run_config=sexe_run,
        schema_description='JSON object with bools `var_not_found`, `wrong_args` and int `log10_1000`.',
        subtopic="sexe_error_variants",
    ))

    # A-rust-09 (bugfix): Fix `NaryOperator::Log` argument order (`a.log(*b)` vs `b.log(*a)`) in `sexe-expression`
    _safe_add(train, errors, "w35_a_rs_sexe_04", lambda: build_bugfix_row(
        task_id="w35_a_rs_sexe_04",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["sexe-expression/src/lib.rs"],
        clean_workspace_files=sexe_ws("""extern crate sexe_expression;
use std::collections::HashMap;
use sexe_expression::{ExpressionNode, NaryOperator};

fn main() {
    let vars = HashMap::new();
    let ast = ExpressionNode::NaryExprNode {
        operator: NaryOperator::Log,
        child_nodes: Box::new(vec![
            ExpressionNode::ConstantExprNode { value: 16.0 },
            ExpressionNode::ConstantExprNode { value: 2.0 },
        ]),
    };
    let v = ast.evaluate(&vars).unwrap();
    if (v - 4.0).abs() > 1e-9 {
        eprintln!("FAIL log_2(16) got {} want 4.0", v);
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="Ok(a.log(*b))",
        bug_new="Ok(b.log(*a))",
        run_config=sexe_run,
        subtopic="sexe_log_base_order_bugfix",
    ))

    # A-rust-10 (bugfix): Fix `BinaryOperator::Subtraction` operand order in `sexe-expression`
    _safe_add(train, errors, "w35_a_rs_sexe_05", lambda: build_bugfix_row(
        task_id="w35_a_rs_sexe_05",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["sexe-expression/src/lib.rs"],
        clean_workspace_files=sexe_ws("""extern crate sexe_expression;
use std::collections::HashMap;
use sexe_expression::{BinaryOperator, ExpressionNode};

fn main() {
    let vars = HashMap::new();
    let ast = ExpressionNode::BinaryExprNode {
        operator: BinaryOperator::Subtraction,
        left_node: Box::new(ExpressionNode::ConstantExprNode { value: 25.0 }),
        right_node: Box::new(ExpressionNode::ConstantExprNode { value: 9.0 }),
    };
    let v = ast.evaluate(&vars).unwrap();
    if (v - 16.0).abs() > 1e-9 {
        eprintln!("FAIL 25 - 9 got {} want 16", v);
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="BinaryOperator::Subtraction => Ok(left_value - right_value),",
        bug_new="BinaryOperator::Subtraction => Ok(right_value - left_value),",
        run_config=sexe_run,
        subtopic="sexe_subtraction_order_bugfix",
    ))

    # --- Eval Repo: partsfoundry/byte_glob (MIT) — #![no_std] fnmatch glob matcher ---
    repo_ev = "partsfoundry/byte_glob"
    bg_rs = read_repo_file("rust", repo_ev, "src/lib.rs")
    bg_run = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "byte_glob",
    }

    def bg_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": bg_rs, "src/main.rs": main_rs}

    # A-rust-eval-01 (exec): Glob pattern matching, leading-dot rules, case folding, char classes & magic detection
    _safe_add(eval_, errors, "w35_a_rs_byteglob_eval_01", lambda: build_exec_row(
        task_id="w35_a_rs_byteglob_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        workspace_files=bg_ws("""extern crate byte_glob;
use byte_glob::{Case, LeadingDot, MatchOptions, Pattern, has_magic, match_steps, matches, matches_with, step_bound};

fn main() {
    let m_star = matches(b"*.rs", b"parser.rs");
    let m_dot_default = matches(b"*", b".env");
    let opts = MatchOptions::new()
        .with_leading_dot(LeadingDot::Ordinary)
        .with_case(Case::AsciiInsensitive);
    let m_dot_ci = matches_with(b"*.LOG", b".Server.log", opts);
    let pat = Pattern::new(b"v[0-9]_[!a-c]?.tar");
    let p_hit = pat.matches(b"v7_dx.tar");
    let p_miss = pat.matches(b"v7_bx.tar");
    let magic_esc = has_magic(br"a\\*b\\[0\\]");
    let outcome = match_steps(b"a*a*b", b"aaaaaa", MatchOptions::new());
    let bounded = outcome.steps <= step_bound(5, 6);
    println!(
        r#"{{"star":{},"dot_default":{},"dot_ci":{},"cls_hit":{},"cls_miss":{},"esc_magic":{},"bounded":{},"steps_matched":{}}}"#,
        m_star, m_dot_default, m_dot_ci, p_hit, p_miss, magic_esc, bounded, outcome.matched
    );
}
"""),
        run_config=bg_run,
        schema_description='JSON object with bool keys `star`, `dot_default`, `dot_ci`, `cls_hit`, `cls_miss`, `esc_magic`, `bounded`, `steps_matched`.',
        subtopic="byte_glob_pattern_eval",
    ))

    # A-rust-eval-02 (bugfix): Fix `Pattern::matches_with` leading-dot guard in `partsfoundry/byte_glob/src/lib.rs`
    _safe_add(eval_, errors, "w35_a_rs_byteglob_eval_02", lambda: build_bugfix_row(
        task_id="w35_a_rs_byteglob_eval_02",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        clean_workspace_files=bg_ws("""extern crate byte_glob;
use byte_glob::Pattern;

fn main() {
    let p = Pattern::new(b"*.txt");
    if p.matches(b".secret.txt") {
        eprintln!("FAIL *.txt must not match .secret.txt under LeadingDot::Special");
        std::process::exit(1);
    }
    let pdot = Pattern::new(b".*.txt");
    if !pdot.matches(b".secret.txt") || !p.matches(b"notes.txt") {
        eprintln!("FAIL expected valid matches");
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="if options.leading_dot == LeadingDot::Special\n            && name.first() == Some(&b'.')\n            && !self.opens_with_a_literal_dot\n        {\n            return false;\n        }",
        bug_new="if options.leading_dot == LeadingDot::Special\n            && name.first() == Some(&b'.')\n            && self.opens_with_a_literal_dot\n        {\n            return false;\n        }",
        run_config=bg_run,
        subtopic="byte_glob_leading_dot_bugfix",
    ))


# ===========================================================================
# GO (10 train + 2 eval):
#   Train 1: DeluxeOwl/exprinterpreter (MIT) — Pratt lexer/parser/AST evaluator
#   Train 2: yalp/jsonpath (BSD-3-Clause) — JSONPath parser & evaluator
#   Eval:    evylang/pratt (Apache-2.0) — Pratt precedence & associativity parser
# ===========================================================================

def _build_go_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: DeluxeOwl/exprinterpreter (MIT) ---
    repo1 = "DeluxeOwl/exprinterpreter"
    ei_ast = read_repo_file("go", repo1, "interpreter/ast.go")
    ei_lex = read_repo_file("go", repo1, "interpreter/lexer.go")
    ei_par = read_repo_file("go", repo1, "interpreter/parser.go")
    go_mod1 = "module wave35ei\n\ngo 1.24\n"

    def ei_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": go_mod1,
            "interpreter/ast.go": ei_ast,
            "interpreter/lexer.go": ei_lex,
            "interpreter/parser.go": ei_par,
            "cmd/main.go": main_go,
        }

    # A-go-01 (exec): Pratt expression AST construction & precedence evaluation
    _safe_add(train, errors, "w35_a_go_exprinterp_01", lambda: build_exec_row(
        task_id="w35_a_go_exprinterp_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["interpreter/ast.go", "interpreter/lexer.go", "interpreter/parser.go"],
        workspace_files=ei_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35ei/interpreter"
)

func evalAST(e interpreter.Expression) int64 {
\tswitch n := e.(type) {
\tcase *interpreter.IntegerExpression:
\t\treturn n.Value
\tcase *interpreter.UnaryExpression:
\t\treturn -evalAST(n.Right)
\tcase *interpreter.InfixExpression:
\t\tl, r := evalAST(n.Left), evalAST(n.Right)
\t\tswitch n.Operator {
\t\tcase "+":
\t\t\treturn l + r
\t\tcase "-":
\t\t\treturn l - r
\t\tcase "*":
\t\t\treturn l * r
\t\tcase "/":
\t\t\treturn l / r
\t\t}
\t}
\treturn 0
}

func runOne(s string) (string, int64) {
\tp := interpreter.NewParser(interpreter.NewLexer(s))
\tprog := p.ParseProgram()
\treturn prog.String(), evalAST(prog.Expressions[0])
}

func main() {
\ts1, v1 := runOne("1 + 2 * 3 - 4 / 2")
\ts2, v2 := runOne("(1 + 2) * (8 - 3)")
\ts3, v3 := runOne("-5 + 3 * -2")
\ts4, v4 := runOne("100 / 5 / 4")
\tout := map[string]any{
\t\t"ast1": s1, "val1": v1,
\t\t"ast2": s2, "val2": v2,
\t\t"ast3": s3, "val3": v3,
\t\t"ast4": s4, "val4": v4,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with AST strings `ast1`..`ast4` and int values `val1`..`val4`.',
        subtopic="pratt_ast_and_eval",
    ))

    # A-go-02 (exec): Lexer token stream inspection + nested parenthesized Pratt AST
    _safe_add(train, errors, "w35_a_go_exprinterp_02", lambda: build_exec_row(
        task_id="w35_a_go_exprinterp_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["interpreter/ast.go", "interpreter/lexer.go", "interpreter/parser.go"],
        workspace_files=ei_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35ei/interpreter"
)

func main() {
\tsrc := "((12 - 3) * 4) / (2 + 4)"
\tl := interpreter.NewLexer(src)
\ttoks := []string{}
\tfor {
\t\tt := l.NextToken()
\t\tif t.Type == interpreter.EOFToken {
\t\t\tbreak
\t\t}
\t\ttoks = append(toks, string(t.Type)+":"+t.Value)
\t}
\tp := interpreter.NewParser(interpreter.NewLexer(src))
\tprog := p.ParseProgram()
\tout := map[string]any{
\t\t"token_count": len(toks),
\t\t"first_tok":   toks[0],
\t\t"last_tok":    toks[len(toks)-1],
\t\t"ast":         prog.String(),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with `token_count` (int), `first_tok` (string), `last_tok` (string), `ast` (string).',
        subtopic="pratt_lexer_and_nested_parens",
    ))

    # A-go-03 (exec): Double-unary negation, grouped unary, and illegal-token lexer handling
    _safe_add(train, errors, "w35_a_go_exprinterp_03", lambda: build_exec_row(
        task_id="w35_a_go_exprinterp_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["interpreter/ast.go", "interpreter/lexer.go", "interpreter/parser.go"],
        workspace_files=ei_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35ei/interpreter"
)

func main() {
\tp1 := interpreter.NewParser(interpreter.NewLexer("--7 + 3")).ParseProgram()
\tp2 := interpreter.NewParser(interpreter.NewLexer("-(4 + 6) * -2")).ParseProgram()
\tl := interpreter.NewLexer("5 @ 9")
\t_ = l.NextToken()
\tbad := l.NextToken()
\tout := map[string]any{
\t\t"double_neg_ast": p1.String(),
\t\t"grouped_neg_ast": p2.String(),
\t\t"illegal_type":   string(bad.Type),
\t\t"illegal_val":    bad.Value,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with strings `double_neg_ast`, `grouped_neg_ast`, `illegal_type`, `illegal_val`.',
        subtopic="pratt_unary_and_illegal_token",
    ))

    # A-go-04 (bugfix): Fix operator precedence bug in `exprinterpreter/interpreter/parser.go`
    _safe_add(train, errors, "w35_a_go_exprinterp_04", lambda: build_bugfix_row(
        task_id="w35_a_go_exprinterp_04",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["interpreter/ast.go", "interpreter/lexer.go", "interpreter/parser.go"],
        clean_workspace_files=ei_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave35ei/interpreter"
)

func main() {
\tcases := []struct {
\t\ts    string
\t\twant string
\t}{
\t\t{"2 + 3 * 4", "(2 + (3 * 4))"},
\t\t{"20 - 12 / 3", "(20 - (12 / 3))"},
\t\t{"1 + 2 * 3 + 4 * 5", "((1 + (2 * 3)) + (4 * 5))"},
\t}
\tfor _, c := range cases {
\t\tgot := interpreter.NewParser(interpreter.NewLexer(c.s)).ParseProgram().String()
\t\tif got != c.want {
\t\t\tfmt.Fprintf(os.Stderr, "FAIL %s: got=%s want=%s\\n", c.s, got, c.want)
\t\t\tos.Exit(1)
\t\t}
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="interpreter/parser.go",
        bug_old="AsteriskToken: PriorityTwo,",
        bug_new="AsteriskToken: PriorityOne,",
        run_config={"go_pkg": "./cmd"},
        subtopic="pratt_precedence_bugfix",
    ))

    # A-go-05 (bugfix): Fix unary expression precedence in `exprinterpreter/interpreter/parser.go`
    _safe_add(train, errors, "w35_a_go_exprinterp_05", lambda: build_bugfix_row(
        task_id="w35_a_go_exprinterp_05",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["interpreter/ast.go", "interpreter/lexer.go", "interpreter/parser.go"],
        clean_workspace_files=ei_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave35ei/interpreter"
)

func main() {
\tgot := interpreter.NewParser(interpreter.NewLexer("-8 + 3 * -2")).ParseProgram().String()
\twant := "((-8) + (3 * (-2)))"
\tif got != want {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%s want=%s\\n", got, want)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="interpreter/parser.go",
        bug_old="expression.Right = p.parseExpression(PriorityThree)",
        bug_new="expression.Right = p.parseExpression(PriorityZero)",
        run_config={"go_pkg": "./cmd"},
        subtopic="pratt_unary_prec_bugfix",
    ))

    # --- Train Repo 2: yalp/jsonpath (BSD-3-Clause) ---
    repo2 = "yalp/jsonpath"
    jp_go = read_repo_file("go", repo2, "jsonpath.go")
    go_mod2 = "module wave35jp\n\ngo 1.24\n"

    def jp_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": go_mod2,
            "jsonpath/jsonpath.go": jp_go,
            "cmd/main.go": main_go,
        }

    # A-go-06 (exec): JSONPath deep search, filters, and slices over nested catalog JSON
    _safe_add(train, errors, "w35_a_go_jsonpath_01", lambda: build_exec_row(
        task_id="w35_a_go_jsonpath_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["jsonpath.go"],
        workspace_files=jp_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35jp/jsonpath"
)

func main() {
\traw := `{
\t  "store": {
\t    "books": [
\t      {"title": "Compilers", "price": 45, "tag": "cs"},
\t      {"title": "Types", "price": 32, "tag": "pl"},
\t      {"title": "VMs", "price": 18, "tag": "sys"},
\t      {"title": "Parsing", "price": 25, "tag": "cs"}
\t    ],
\t    "discount": 20
\t  }
\t}`
\tvar doc any
\t_ = json.Unmarshal([]byte(raw), &doc)
\tcheap, _ := jsonpath.Read(doc, "$.store.books[?(@.price < 30)].title")
\tcsBooks, _ := jsonpath.Read(doc, `$.store.books[?(@.tag == "cs")].title`)
\tallPrices, _ := jsonpath.Read(doc, "$..price")
\tsliced, _ := jsonpath.Read(doc, "$.store.books[1:3].title")
\tout := map[string]any{
\t\t"cheap":      cheap,
\t\t"cs_books":   csBooks,
\t\t"all_prices": allPrices,
\t\t"sliced":     sliced,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with lists `cheap`, `cs_books`, `all_prices`, `sliced`.',
        subtopic="jsonpath_filter_and_deep_search",
    ))

    # A-go-07 (exec): JSONPath prepared queries, union indexing, wildcard object traversal
    _safe_add(train, errors, "w35_a_go_jsonpath_02", lambda: build_exec_row(
        task_id="w35_a_go_jsonpath_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["jsonpath.go"],
        workspace_files=jp_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35jp/jsonpath"
)

func main() {
\traw := `{
\t  "nodes": {
\t    "b": {"score": 20, "active": true},
\t    "a": {"score": 10, "active": false},
\t    "c": {"score": 30, "active": true}
\t  },
\t  "nums": [10, 20, 30, 40, 50]
\t}`
\tvar doc any
\t_ = json.Unmarshal([]byte(raw), &doc)
\tscores, _ := jsonpath.Read(doc, "$.nodes.*.score")
\tunion, _ := jsonpath.Read(doc, "$.nums[0,2,4]")
\tlastTwo, _ := jsonpath.Read(doc, "$.nums[-2:]")
\tactive, _ := jsonpath.Read(doc, "$.nodes.*[?(@.active == true)].score")
\tout := map[string]any{
\t\t"sorted_scores": scores,
\t\t"union":         union,
\t\t"last_two":      lastTwo,
\t\t"active_scores": active,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with lists `sorted_scores`, `union`, `last_two`, `active_scores`.',
        subtopic="jsonpath_wildcard_union_slice",
    ))

    # A-go-08 (exec): JSONPath error handling for missing fields, invalid paths, and out-of-bounds
    _safe_add(train, errors, "w35_a_go_jsonpath_03", lambda: build_exec_row(
        task_id="w35_a_go_jsonpath_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["jsonpath.go"],
        workspace_files=jp_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35jp/jsonpath"
)

func main() {
\tvar doc any
\t_ = json.Unmarshal([]byte(`{"a": {"b": [7, 8, 9]}}`), &doc)
\tv, e1 := jsonpath.Read(doc, "$.a.b[1]")
\t_, e2 := jsonpath.Read(doc, "$.a.missing")
\t_, e3 := jsonpath.Prepare("$.a..")
\t_, e4 := jsonpath.Read(doc, "$.a.b[9]")
\tout := map[string]any{
\t\t"valid_ok":    e1 == nil,
\t\t"valid_val":   int(v.(float64)),
\t\t"missing_err": e2 != nil,
\t\t"syntax_err":  e3 != nil,
\t\t"oob_err":     e4 != nil,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with `valid_ok` (bool), `valid_val` (int), `missing_err` (bool), `syntax_err` (bool), `oob_err` (bool).',
        subtopic="jsonpath_error_cases",
    ))

    # A-go-09 (bugfix): Fix wildcard object traversal missing key-sort in `jsonpath.go`
    _safe_add(train, errors, "w35_a_go_jsonpath_04", lambda: build_bugfix_row(
        task_id="w35_a_go_jsonpath_04",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["jsonpath.go"],
        clean_workspace_files=jp_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
\t"wave35jp/jsonpath"
)

func main() {
\tvar doc any
\t_ = json.Unmarshal([]byte(`{"m": {"x": 1, "y": 2, "z": 3}}`), &doc)
\tgot, err := jsonpath.Read(doc, "$.m.*")
\tif err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tarr, ok := got.([]any)
\tif !ok || len(arr) != 3 || arr[0].(float64) != 1 || arr[1].(float64) != 2 || arr[2].(float64) != 3 {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%v want=[1 2 3]\\n", got)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="jsonpath/jsonpath.go",
        bug_old="values = values.append(v)\n\t\t\t}\n\t\t} else if array, ok := c.([]interface{}); ok {",
        bug_new="values = append(values, v)\n\t\t\t\tbreak\n\t\t\t}\n\t\t} else if array, ok := c.([]interface{}); ok {",
        run_config={"go_pkg": "./cmd"},
        subtopic="jsonpath_wildcard_break_bugfix",
    ))

    # A-go-10 (bugfix): Fix bracket wildcard parser check in `jsonpath.go`
    _safe_add(train, errors, "w35_a_go_jsonpath_05", lambda: build_bugfix_row(
        task_id="w35_a_go_jsonpath_05",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["jsonpath.go"],
        clean_workspace_files=jp_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
\t"wave35jp/jsonpath"
)

func main() {
\tvar doc any
\t_ = json.Unmarshal([]byte(`{"items": [{"k": 10}, {"k": 20}, {"k": 30}]}`), &doc)
\tgot, err := jsonpath.Read(doc, "$.items[*].k")
\tif err != nil {
\t\tfmt.Fprintln(os.Stderr, err)
\t\tos.Exit(1)
\t}
\tarr, ok := got.([]any)
\tif !ok || len(arr) != 3 || arr[2].(float64) != 30 {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%v\\n", got)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="jsonpath/jsonpath.go",
        bug_old="if p.scan() != ']' {\n\t\t\treturn fmt.Errorf(\"expected closing bracket after [* at %d\", p.column())\n\t\t}",
        bug_new="if p.scan() == ']' {\n\t\t\treturn fmt.Errorf(\"expected closing bracket after [* at %d\", p.column())\n\t\t}",
        run_config={"go_pkg": "./cmd"},
        subtopic="jsonpath_bracket_wildcard_bugfix",
    ))

    # --- Eval Repo: evylang/pratt (Apache-2.0) ---
    repo_ev = "evylang/pratt"
    pratt_main = read_repo_file("go", repo_ev, "main.go")
    go_mod_ev = "module wave35pratt\n\ngo 1.24\n"

    # A-go-eval-01 (exec): Run evylang/pratt in precedence, left-assoc, and right-assoc modes
    _safe_add(eval_, errors, "w35_a_go_pratt_eval_01", lambda: build_exec_row(
        task_id="w35_a_go_pratt_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["main.go"],
        workspace_files={
            "go.mod": go_mod_ev,
            "pratt.go": pratt_main.replace("func main()", "func cliMain()"),
            "driver.go": """package main

import (
\t"encoding/json"
\t"fmt"
)

func main() {
\tinp := "1 + 2 * 3 - 4 / 2 == 5"
\tpPrec := fmt.Sprint(parse(newTokens(inp), lowest))
\tpLeft := fmt.Sprint(parseL(newTokens("1 + 2 * 3 - 4")))
\tpRight := fmt.Sprint(parseR(newTokens("1 + 2 * 3 - 4")))
\tout := map[string]any{
\t\t"pratt_ast": pPrec,
\t\t"left_ast":  pLeft,
\t\t"right_ast": pRight,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
""",
        },
        run_config={"go_pkg": "."},
        schema_description='JSON object with strings `pratt_ast`, `left_ast`, `right_ast`.',
        subtopic="pratt_precedence_modes",
    ))

    # A-go-eval-02 (bugfix): Fix precedence loop condition (`prec <= t.curPrec()` -> `prec < t.curPrec()`) in evylang/pratt
    _safe_add(eval_, errors, "w35_a_go_pratt_eval_02", lambda: build_bugfix_row(
        task_id="w35_a_go_pratt_eval_02",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["main.go"],
        clean_workspace_files={
            "go.mod": go_mod_ev,
            "pratt.go": pratt_main.replace("func main()", "func cliMain()"),
            "driver.go": """package main

import (
\t"fmt"
\t"os"
)

func main() {
\tgot := fmt.Sprint(parse(newTokens("10 - 3 - 2 + 4 * 5"), lowest))
\twant := "{{{10 - 3} - 2} + {4 * 5}}"
\tif got != want {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%s want=%s\\n", got, want)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
""",
        },
        bug_file="pratt.go",
        bug_old="for !t.done() && prec < t.curPrec() {",
        bug_new="for !t.done() && prec <= t.curPrec() {",
        run_config={"go_pkg": "."},
        subtopic="pratt_left_assoc_bugfix",
    ))


# ===========================================================================
# PYTHON (10 train + 2 eval):
#   Train 1: nukata/little-scheme-in-python (MIT) — Scheme w/ closures & call/cc
#   Train 2: percolate/pratt-parser (MIT) — Pratt parser with custom grammar
#   Eval:    louisfisch/mathematical-expression-parser (MIT) — RD math evaluator
# ===========================================================================

def _build_python_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: nukata/little-scheme-in-python (MIT) ---
    repo1 = "nukata/little-scheme-in-python"
    scm_py = read_repo_file("python", repo1, "scm.py")

    def scm_ws(driver_py: str) -> dict[str, str]:
        return {"scm.py": scm_py, "driver.py": driver_py}

    # A-py-01 (exec): Lexical closures, recursion, and higher-order list mapping in Little Scheme
    _safe_add(train, errors, "w35_a_py_scm_01", lambda: build_exec_row(
        task_id="w35_a_py_scm_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["scm.py"],
        workspace_files=scm_ws("""import json, scm

def run_scm(code):
    toks = scm.split_string_into_tokens(code)
    res = None
    while toks:
        res = scm.evaluate(scm.read_from_tokens(toks))
    return res

prog = '''
(define make-adder (lambda (k) (lambda (x) (+ x k))))
(define add7 (make-adder 7))
(define fact (lambda (n) (if (= n 0) 1 (* n (fact (- n 1))))))
(define map1 (lambda (f xs) (if (null? xs) '() (cons (f (car xs)) (map1 f (cdr xs))))))
(list (add7 15) (fact 6) (map1 add7 '(1 2 3 4)))
'''
val = run_scm(prog)
out = {
    "result_str": scm.stringify(val),
    "adder": val.car,
    "fact6": val.cdr.car,
    "mapped": list(val.cdr.cdr.car),
}
print(json.dumps(out))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `result_str` (string), `adder` (int), `fact6` (int), `mapped` (list of ints).',
        subtopic="scheme_closures_and_recursion",
    ))

    # A-py-02 (exec): First-class continuations (`call/cc`) non-local escape & re-entry
    _safe_add(train, errors, "w35_a_py_scm_02", lambda: build_exec_row(
        task_id="w35_a_py_scm_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["scm.py"],
        workspace_files=scm_ws("""import json, scm

def run_scm(code):
    toks = scm.split_string_into_tokens(code)
    res = None
    while toks:
        res = scm.evaluate(scm.read_from_tokens(toks))
    return res

v1 = run_scm("(+ 10 (call/cc (lambda (k) (+ 100 (k 5)))))")
v2 = run_scm('''
(define prod-list
  (lambda (xs)
    (call/cc
      (lambda (exit)
        (define loop
          (lambda (ys)
            (if (null? ys) 1
                (if (= (car ys) 0) (exit 0)
                    (* (car ys) (loop (cdr ys)))))))
        (loop xs)))))
(list (prod-list '(2 3 4)) (prod-list '(2 0 9)))
''')
print(json.dumps({
    "escape_val": v1,
    "prod_nonzero": v2.car,
    "prod_zero_shortcircuit": v2.cdr.car,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with ints `escape_val`, `prod_nonzero`, `prod_zero_shortcircuit`.',
        subtopic="scheme_callcc_continuations",
    ))

    # A-py-03 (exec): Mutable bindings (`set!`), `apply`, dotted pairs & `quote` AST
    _safe_add(train, errors, "w35_a_py_scm_03", lambda: build_exec_row(
        task_id="w35_a_py_scm_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["scm.py"],
        workspace_files=scm_ws("""import json, scm

def run_scm(code):
    toks = scm.split_string_into_tokens(code)
    res = None
    while toks:
        res = scm.evaluate(scm.read_from_tokens(toks))
    return res

res = run_scm('''
(define make-counter
  (lambda (init)
    (lambda (step)
      (begin (set! init (+ init step)) init))))
(define c (make-counter 10))
(define a (c 3))
(define b (c 5))
(define d (apply * '(6 7)))
(define p '(alpha . 99))
(list a b d (car p) (cdr p))
''')
print(json.dumps({
    "first_tick": res.car,
    "second_tick": res.cdr.car,
    "applied": res.cdr.cdr.car,
    "pair_car": str(res.cdr.cdr.cdr.car),
    "pair_cdr": res.cdr.cdr.cdr.cdr.car,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `first_tick` (int), `second_tick` (int), `applied` (int), `pair_car` (string), `pair_cdr` (int).',
        subtopic="scheme_set_apply_pairs",
    ))

    # A-py-04 (bugfix): Fix `Environment.prepend_defs` argument binding order bug in `scm.py`
    _safe_add(train, errors, "w35_a_py_scm_04", lambda: build_bugfix_row(
        task_id="w35_a_py_scm_04",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["scm.py"],
        clean_workspace_files=scm_ws("""import sys, scm

def eval_all(code):
    toks = scm.split_string_into_tokens(code)
    res = None
    while toks:
        res = scm.evaluate(scm.read_from_tokens(toks))
    return res

got = eval_all('''
(define sub3 (lambda (a b c) (- (- a b) c)))
(sub3 50 12 7)
''')
if got != 31:
    print(f"FAIL got={got} want=31", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="scm.py",
        bug_old="return Environment(symbols.car, data.car,\n                               self.prepend_defs(symbols.cdr, data.cdr))",
        bug_new="return Environment(symbols.car, data.cdr,\n                               self.prepend_defs(symbols.cdr, data.cdr))",
        run_config={"entry": "driver.py"},
        subtopic="scheme_env_binding_bugfix",
    ))

    # A-py-05 (bugfix): Fix `quote` vs `if` evaluation bug in `scm.py`
    _safe_add(train, errors, "w35_a_py_scm_05", lambda: build_bugfix_row(
        task_id="w35_a_py_scm_05",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["scm.py"],
        clean_workspace_files=scm_ws("""import sys, scm

def eval_all(code):
    toks = scm.split_string_into_tokens(code)
    res = None
    while toks:
        res = scm.evaluate(scm.read_from_tokens(toks))
    return res

r1 = eval_all("(not #f)")
r2 = eval_all("(not #t)")
r3 = eval_all("(not 0)")
if (r1, r2, r3) != (True, False, False):
    print(f"FAIL got={(r1, r2, r3)} want=(True, False, False)", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="scm.py",
        bug_old="_('not', 1, lambda x: x.car is False,",
        bug_new="_('not', 1, lambda x: not x.car,",
        run_config={"entry": "driver.py"},
        subtopic="scheme_truthiness_not_bugfix",
    ))

    # --- Train Repo 2: cuu508/cronsim (BSD-3-Clause) — Cron expression parser & evaluator ---
    repo2 = "cuu508/cronsim"
    cs_init = read_repo_file("python", repo2, "cronsim/__init__.py")
    cs_py = read_repo_file("python", repo2, "cronsim/cronsim.py")

    def cs_ws(driver_py: str) -> dict[str, str]:
        return {
            "cronsim/__init__.py": cs_init,
            "cronsim/cronsim.py": cs_py,
            "driver.py": driver_py,
        }

    # A-py-06 (exec): 5-field & 6-field cron parsing, step ranges, weekday names, forward iteration
    _safe_add(train, errors, "w35_a_py_cronsim_01", lambda: build_exec_row(
        task_id="w35_a_py_cronsim_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["cronsim/__init__.py", "cronsim/cronsim.py"],
        workspace_files=cs_ws("""import json
from datetime import datetime
from cronsim.cronsim import CronSim

it = CronSim("15/20 9-17 * * MON-FRI", datetime(2025, 3, 14, 17, 40, 0))
nexts = [next(it).isoformat() for _ in range(3)]
it6 = CronSim("0/30 0 12 * JAN,JUN *", datetime(2025, 1, 1, 11, 59, 0))
next6 = [next(it6).isoformat() for _ in range(2)]
print(json.dumps({"weekday_nexts": nexts, "six_field_nexts": next6}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with lists of ISO strings `weekday_nexts` and `six_field_nexts`.',
        subtopic="cronsim_forward_schedule",
    ))

    # A-py-07 (exec): Debian cron DOM/DOW OR semantics, `L` last-day-of-month, and reverse iteration
    _safe_add(train, errors, "w35_a_py_cronsim_02", lambda: build_exec_row(
        task_id="w35_a_py_cronsim_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["cronsim/__init__.py", "cronsim/cronsim.py"],
        workspace_files=cs_ws("""import json
from datetime import datetime
from cronsim.cronsim import CronSim

it_or = CronSim("0 8 15 * MON", datetime(2025, 6, 1, 0, 0, 0))
or_hits = [next(it_or).isoformat() for _ in range(3)]
it_last = CronSim("0 23 L * *", datetime(2024, 1, 31, 23, 0, 0))
last_hits = [next(it_last).isoformat() for _ in range(3)]
it_rev = CronSim("0 9 * * MON-FRI", datetime(2025, 3, 17, 9, 0, 0), reverse=True)
rev_hits = [next(it_rev).isoformat() for _ in range(2)]
print(json.dumps({
    "day_and": it_or.day_and,
    "or_hits": or_hits,
    "last_hits": last_hits,
    "rev_hits": rev_hits,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `day_and` (bool) and lists of ISO strings `or_hits`, `last_hits`, `rev_hits`.',
        subtopic="cronsim_or_last_and_reverse",
    ))

    # A-py-08 (exec): CronSim validation & `CronSimError` rejection on impossible dates / bad fields
    _safe_add(train, errors, "w35_a_py_cronsim_03", lambda: build_exec_row(
        task_id="w35_a_py_cronsim_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["cronsim/__init__.py", "cronsim/cronsim.py"],
        workspace_files=cs_ws("""import json
from datetime import datetime
from cronsim.cronsim import CronSim, CronSimError

dt = datetime(2025, 1, 1, 0, 0, 0)
cases = {
    "feb30": "0 0 30 2 *",
    "bad_fields": "0 0 * *",
    "bad_min": "61 * * * *",
    "bad_step": "*/0 * * * *",
    "valid_leap": "0 0 29 2 *",
}
out = {}
for k, expr in cases.items():
    try:
        it = CronSim(expr, dt)
        out[k] = next(it).isoformat()
    except CronSimError as ex:
        out[k] = f"ERR:{ex}"
print(json.dumps(out))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object mapping `feb30`, `bad_fields`, `bad_min`, `bad_step`, `valid_leap` to ISO timestamp or `ERR:...` string.',
        subtopic="cronsim_validation_errors",
    ))

    # A-py-09 (bugfix): Fix `day_and` AND vs OR semantics bug in `cronsim/cronsim.py`
    _safe_add(train, errors, "w35_a_py_cronsim_04", lambda: build_bugfix_row(
        task_id="w35_a_py_cronsim_04",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["cronsim/__init__.py", "cronsim/cronsim.py"],
        clean_workspace_files=cs_ws("""import sys
from datetime import datetime
from cronsim.cronsim import CronSim

# 15th OR Monday in June 2025: June 2 (Mon), June 9 (Mon), June 15 (Sun)
it = CronSim("0 8 15 * MON", datetime(2025, 6, 1, 0, 0, 0))
got = [next(it).day for _ in range(3)]
if got != [2, 9, 15]:
    print(f"FAIL got={got} want=[2, 9, 15]", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="cronsim/cronsim.py",
        bug_old='self.day_and = self.parts[3].startswith("*") or self.parts[5].startswith("*")',
        bug_new='self.day_and = not (self.parts[3].startswith("*") or self.parts[5].startswith("*"))',
        run_config={"entry": "driver.py"},
        subtopic="cronsim_day_and_bugfix",
    ))

    # A-py-10 (bugfix): Fix `tick_direction` reverse iteration bug in `cronsim/cronsim.py`
    _safe_add(train, errors, "w35_a_py_cronsim_05", lambda: build_bugfix_row(
        task_id="w35_a_py_cronsim_05",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["cronsim/__init__.py", "cronsim/cronsim.py"],
        clean_workspace_files=cs_ws("""import sys
from datetime import datetime
from cronsim.cronsim import CronSim

it = CronSim("0 9 * * *", datetime(2025, 5, 10, 9, 0, 0), reverse=True)
t1 = next(it)
t2 = next(it)
if (t1.day, t2.day) != (9, 8):
    print(f"FAIL got={(t1.day, t2.day)} want=(9, 8)", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="cronsim/cronsim.py",
        bug_old="self.tick_direction = -1 if reverse else 1",
        bug_new="self.tick_direction = 1 if reverse else -1",
        run_config={"entry": "driver.py"},
        subtopic="cronsim_reverse_tick_bugfix",
    ))

    # --- Eval Repo: louisfisch/mathematical-expression-parser (MIT) ---
    repo_ev = "louisfisch/mathematical-expression-parser"
    mep_par = read_repo_file("python", repo_ev, "parser.py")

    def mep_ws(driver_py: str) -> dict[str, str]:
        return {"parser.py": mep_par, "driver.py": driver_py}

    # A-py-eval-01 (exec): Recursive-descent evaluation with variables, nested parens, division & functions
    _safe_add(eval_, errors, "w35_a_py_mep_eval_01", lambda: build_exec_row(
        task_id="w35_a_py_mep_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["parser.py"],
        workspace_files=mep_ws("""import json
from parser import Parser

v1 = Parser("3 + 4 * (2 - 6) / 2").getValue()
v2 = Parser("a * 5 - (b + 1) / 2", {"a": 7, "b": 9}).getValue()
v3 = Parser("-(3 + 4) * -(2 + 1)").getValue()
div0_err = False
try:
    Parser("10 / (5 - 5)").getValue()
except Exception:
    div0_err = True
print(json.dumps({
    "v1": int(v1),
    "v2": int(v2),
    "v3": int(v3),
    "div0_rejected": div0_err,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with ints `v1`, `v2`, `v3` and bool `div0_rejected`.',
        subtopic="rd_math_parser_eval",
    ))

    # A-py-eval-02 (bugfix): Fix division inversion in `louisfisch/mathematical-expression-parser/parser.py`
    _safe_add(eval_, errors, "w35_a_py_mep_eval_02", lambda: build_bugfix_row(
        task_id="w35_a_py_mep_eval_02",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["parser.py"],
        clean_workspace_files=mep_ws("""import sys
from parser import Parser

v1 = Parser("100 / 4 / 5").getValue()
v2 = Parser("24 / (2 * 3) + 18 / 9").getValue()
if abs(v1 - 5.0) > 1e-9 or abs(v2 - 6.0) > 1e-9:
    print(f"FAIL v1={v1} v2={v2}", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="parser.py",
        bug_old="values.append(1.0 / denominator)",
        bug_new="values.append(denominator)",
        run_config={"entry": "driver.py"},
        subtopic="rd_math_div_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (10 train + 2 eval):
#   Train 1: camiha/lisp-ts (MIT) — Lisp tokenizer, AST parenthesizer & evaluator
#   Train 2: NimitzDEV/logical-expression-parser (MIT) — Precedence-climbing logical AST
#   Eval:    bigmistqke/plis (MIT) — Cons-list Scheme/Lisp with quote/quasiquote
# ===========================================================================

def _build_ts_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: camiha/lisp-ts (MIT) ---
    repo1 = "camiha/lisp-ts"
    lisp_ts = read_repo_file("typescript", repo1, "src/lisp.ts")

    def lispts_ws(driver_ts: str) -> dict[str, str]:
        return {"src/lisp.ts": lisp_ts, "driver.ts": driver_ts}

    # A-ts-01 (exec): Lisp tokenization, parenthesization, `setq`, `defun` & recursion
    _safe_add(train, errors, "w35_a_ts_lispts_01", lambda: build_exec_row(
        task_id="w35_a_ts_lispts_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lisp.ts"],
        workspace_files=lispts_ws("""import { tokenize, parenthesize, evaluation, Env } from "./src/lisp";

const env: Env = {};
const run = (s: string) => evaluation(parenthesize(tokenize(s)), env);
run("(setq base 10)");
run("(defun sq (x) (* x x))");
run("(defun fact (n) (if (<= n 1) 1 (* n (fact (- n 1)))))");
const out = {
  sq_plus_base: run("(+ (sq 6) base)"),
  fact5: run("(fact 5)"),
  cmp: run("(== (+ 7 8) (* 3 5))"),
  logic: run("(&& (> 9 4) (|| (< 5 2) (>= 6 6)))"),
};
console.log(JSON.stringify(out));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with ints `sq_plus_base`, `fact5` and bools `cmp`, `logic`.',
        subtopic="ts_lisp_defun_recursion",
    ))

    # A-ts-02 (exec): Nested AST structure from `parenthesize` + multi-arg arithmetic reduction
    _safe_add(train, errors, "w35_a_ts_lispts_02", lambda: build_exec_row(
        task_id="w35_a_ts_lispts_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lisp.ts"],
        workspace_files=lispts_ws("""import { tokenize, parenthesize, evaluation } from "./src/lisp";

const src = "(+ (- 50 12 8) (* 2 3 4) (/ 96 4 3))";
const toks = tokenize(src);
const ast = parenthesize(tokenize(src));
const val = evaluation(ast, {});
console.log(JSON.stringify({
  token_count: toks.length,
  ast: ast,
  value: val,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `token_count` (int), `ast` (nested JSON array), `value` (int).',
        subtopic="ts_lisp_ast_and_reduce",
    ))

    # A-ts-03 (exec): Conditional branching, lexical UDF scope isolation, and error handling
    _safe_add(train, errors, "w35_a_ts_lispts_03", lambda: build_exec_row(
        task_id="w35_a_ts_lispts_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lisp.ts"],
        workspace_files=lispts_ws("""import { tokenize, parenthesize, evaluation, Env } from "./src/lisp";

const env: Env = {};
const run = (s: string) => evaluation(parenthesize(tokenize(s)), env);
run("(setq x 100)");
run("(defun add3 (x y z) (+ x (* y z)))");
const r1 = run("(add3 2 3 4)");
const outerX = run("x");
let badArity = false;
try { run("(> 1 2 3)"); } catch { badArity = true; }
console.log(JSON.stringify({
  call_res: r1,
  outer_x_preserved: outerX,
  bad_arity_threw: badArity,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `call_res` (int), `outer_x_preserved` (int), `bad_arity_threw` (bool).',
        subtopic="ts_lisp_scope_and_errors",
    ))

    # A-ts-04 (bugfix): Fix `execIfOps` branch selection bug in `camiha/lisp-ts/src/lisp.ts`
    _safe_add(train, errors, "w35_a_ts_lispts_04", lambda: build_bugfix_row(
        task_id="w35_a_ts_lispts_04",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lisp.ts"],
        clean_workspace_files=lispts_ws("""import { tokenize, parenthesize, evaluation } from "./src/lisp";

const run = (s: string) => evaluation(parenthesize(tokenize(s)), {});
const a = run("(if (> 10 3) 42 99)");
const b = run("(if (< 10 3) 42 99)");
if (a !== 42 || b !== 99) {
  console.error(`FAIL a=${a} b=${b}`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/lisp.ts",
        bug_old="return evaluation(check, env)\n        ? evaluation(ifTrue, env)\n        : evaluation(ifFalse, env);",
        bug_new="return evaluation(check, env)\n        ? evaluation(ifFalse, env)\n        : evaluation(ifTrue, env);",
        run_config={"entry": "driver.ts"},
        subtopic="ts_lisp_if_bugfix",
    ))

    # A-ts-05 (bugfix): Fix `execComparisonOps` arity guard in `camiha/lisp-ts/src/lisp.ts`
    _safe_add(train, errors, "w35_a_ts_lispts_05", lambda: build_bugfix_row(
        task_id="w35_a_ts_lispts_05",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/lisp.ts"],
        clean_workspace_files=lispts_ws("""import { tokenize, parenthesize, evaluation } from "./src/lisp";

const run = (s: string) => evaluation(parenthesize(tokenize(s)), {});
if (run("(<= 4 4)") !== true || run("(< 5 3)") !== false) {
  console.error("FAIL comparison");
  process.exit(1);
}
let threw = false;
try { run("(< 1 2 3)"); } catch { threw = true; }
if (!threw) {
  console.error("FAIL expected arity error");
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/lisp.ts",
        bug_old="const fn = comparisonOps[first];\n    if (rest.length !== 2) {",
        bug_new="const fn = comparisonOps[first];\n    if (rest.length < 2) {",
        run_config={"entry": "driver.ts"},
        subtopic="ts_lisp_cmp_arity_bugfix",
    ))

    # --- Train Repo 2: NimitzDEV/logical-expression-parser (MIT) ---
    repo2 = "NimitzDEV/logical-expression-parser"
    lep_files = {
        "src/ast.ts": read_repo_file("typescript", repo2, "src/ast.ts"),
        "src/tokenizer.ts": read_repo_file("typescript", repo2, "src/tokenizer.ts"),
        "src/parser.ts": read_repo_file("typescript", repo2, "src/parser.ts"),
        "src/index.ts": read_repo_file("typescript", repo2, "src/index.ts"),
    }

    def lep_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(lep_files)
        ws["driver.ts"] = driver_ts
        return ws

    # A-ts-06 (exec): Logical AST precedence (`! > & > |`), evaluation & short-circuit call trace
    _safe_add(train, errors, "w35_a_ts_lep_01", lambda: build_exec_row(
        task_id="w35_a_ts_lep_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lep_files.keys()),
        workspace_files=lep_ws("""import { parse, parseAst } from "./src/index.js";

const expr = "admin | !guest & verified & (eu | us)";
const ast = parseAst(expr);
const seen1: string[] = [];
const r1 = parse(expr, (tok) => {
  seen1.push(tok);
  return tok === "verified" || tok === "us";
});
const seen2: string[] = [];
const r2 = parse(expr, (tok) => {
  seen2.push(tok);
  return tok === "admin";
});
console.log(JSON.stringify({
  root_type: ast.type,
  r1,
  seen1,
  r2,
  seen2,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `root_type` (string), `r1` (bool), `seen1` (list of strings), `r2` (bool), `seen2` (list of strings).',
        subtopic="logical_parser_short_circuit",
    ))

    # A-ts-07 (exec): Custom binary/unary operators with custom precedence & right-associativity (`->`, `^`)
    _safe_add(train, errors, "w35_a_ts_lep_02", lambda: build_exec_row(
        task_id="w35_a_ts_lep_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lep_files.keys()),
        workspace_files=lep_ws("""import { createParser } from "./src/index.js";

const p = createParser({
  customOperators: [
    { symbol: "->", kind: "binary", precedence: 5, associativity: "right", evaluate: (a: boolean, b: () => boolean) => !a || b() },
    { symbol: "^", kind: "binary", precedence: 15, associativity: "left", evaluate: (a: boolean, b: () => boolean) => a !== b() },
  ],
});
const ast = p.parseAst("a -> b -> c ^ d");
const env = (t: string) => ({ a: true, b: true, c: false, d: true } as Record<string, boolean>)[t] ?? false;
const val1 = p.evaluate(ast, env);
const val2 = p.parse("a -> b -> c", (t) => t === "a" || t === "b");
console.log(JSON.stringify({
  ast_top: ast.type,
  right_is_impl: ast.type === "custom_binary" && ast.right.type === "custom_binary" && ast.right.operator === "->",
  val1,
  val2,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `ast_top` (string), `right_is_impl` (bool), `val1` (bool), `val2` (bool).',
        subtopic="logical_parser_custom_ops",
    ))

    # A-ts-08 (exec): Syntax error offset tracking (`LEPSyntaxError`) across malformed expressions
    _safe_add(train, errors, "w35_a_ts_lep_03", lambda: build_exec_row(
        task_id="w35_a_ts_lep_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lep_files.keys()),
        workspace_files=lep_ws("""import { parseAst, LEPSyntaxError } from "./src/index.js";

function checkErr(s: string): number {
  try {
    parseAst(s);
    return -1;
  } catch (e) {
    return e instanceof LEPSyntaxError ? e.offset : -2;
  }
}
console.log(JSON.stringify({
  empty: checkErr(""),
  trailing: checkErr("a & b c"),
  unclosed: checkErr("(a | b"),
  dangling_op: checkErr("a & "),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with integer error offsets `empty`, `trailing`, `unclosed`, `dangling_op`.',
        subtopic="logical_parser_error_offsets",
    ))

    # A-ts-09 (bugfix): Fix right-associativity nextMinPrecedence bug in `NimitzDEV/logical-expression-parser/src/parser.ts`
    _safe_add(train, errors, "w35_a_ts_lep_04", lambda: build_bugfix_row(
        task_id="w35_a_ts_lep_04",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lep_files.keys()),
        clean_workspace_files=lep_ws("""import { createParser } from "./src/index.js";

const p = createParser({
  customOperators: [
    { symbol: "->", kind: "binary", precedence: 5, associativity: "right", evaluate: (a: boolean, b: () => boolean) => !a || b() },
  ],
});
// Right-assoc: false -> (false -> false) === true; left-assoc: (false -> false) -> false === false
const val = p.parse("a -> b -> c", () => false);
if (val !== true) {
  console.error(`FAIL got=${val} want=true`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/parser.ts",
        bug_old="const nextMinPrecedence =\n        binaryOp.associativity === 'right'\n          ? binaryOp.precedence\n          : binaryOp.precedence + 1;",
        bug_new="const nextMinPrecedence =\n        binaryOp.associativity === 'right'\n          ? binaryOp.precedence + 1\n          : binaryOp.precedence;",
        run_config={"entry": "driver.ts"},
        subtopic="logical_parser_assoc_bugfix",
    ))

    # A-ts-10 (bugfix): Fix prefix `!` precedence bug in `NimitzDEV/logical-expression-parser/src/parser.ts`
    _safe_add(train, errors, "w35_a_ts_lep_05", lambda: build_bugfix_row(
        task_id="w35_a_ts_lep_05",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lep_files.keys()),
        clean_workspace_files=lep_ws("""import { parse } from "./src/index.js";

// !a & b with a=false, b=false should be (!false) & false = false;
// if ! binds looser than &, !(false & false) = true!
const v = parse("!a & b", () => false);
if (v !== false) {
  console.error(`FAIL !a & b got=${v} want=false`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/parser.ts",
        bug_old="operand: this.parseExpression(30),",
        bug_new="operand: this.parseExpression(0),",
        run_config={"entry": "driver.ts"},
        subtopic="logical_parser_prefix_prec_bugfix",
    ))

    # --- Eval Repo: bigmistqke/plis (MIT) ---
    repo_ev = "bigmistqke/plis"
    plis_files = {
        "src/cons.ts": read_repo_file("typescript", repo_ev, "src/cons.ts"),
        "src/utils.ts": read_repo_file("typescript", repo_ev, "src/utils.ts"),
        "src/index.ts": read_repo_file("typescript", repo_ev, "src/index.ts"),
    }

    def plis_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(plis_files)
        ws["driver.ts"] = driver_ts
        return ws

    # A-ts-eval-01 (exec): Cons-list parsing, `fn` closures, `let*`, quote/quasiquote/unquote evaluation in plis
    _safe_add(eval_, errors, "w35_a_ts_plis_eval_01", lambda: build_exec_row(
        task_id="w35_a_ts_plis_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=sorted(plis_files.keys()),
        workspace_files=plis_ws("""import { interpret, createStandardEnvironment, toJson } from "./src/index";

const env = createStandardEnvironment();
interpret("(define x 7)", env);
interpret("(define mul-add (fn (a b) (+ (* a b) x)))", env);
const r1 = interpret("(mul-add 4 5)", env);
const q1 = toJson(interpret("'(a (+ 1 2) c)", env));
const qq1 = toJson(interpret("`(a ,(+ 1 2) ,x)", env));
const letStar = interpret("(let* ((a 3) (b (+ a 4))) (* a b))", env);
console.log(JSON.stringify({
  mul_add: r1,
  quoted: q1,
  quasiquoted: qq1,
  let_star: letStar,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `mul_add` (int), `quoted` (list), `quasiquoted` (list), `let_star` (int).',
        subtopic="plis_quasiquote_and_fn",
    ))

    # A-ts-eval-02 (bugfix): Fix quasiquote tag bug in `bigmistqke/plis/src/index.ts`
    _safe_add(eval_, errors, "w35_a_ts_plis_eval_02", lambda: build_bugfix_row(
        task_id="w35_a_ts_plis_eval_02",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=sorted(plis_files.keys()),
        clean_workspace_files=plis_ws("""import { interpret, createStandardEnvironment, toJson } from "./src/index";

const env = createStandardEnvironment();
interpret("(define n 9)", env);
const got = JSON.stringify(toJson(interpret("`(val ,(+ n 1) ,(* n 2))", env)));
const want = JSON.stringify(["val", 10, 18]);
if (got !== want) {
  console.error(`FAIL got=${got} want=${want}`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/index.ts",
        bug_old='case "`":\n      return new Cons("quasiquote", new Cons(parse(tokens)))',
        bug_new='case "`":\n      return new Cons("quote", new Cons(parse(tokens)))',
        run_config={"entry": "driver.ts"},
        subtopic="plis_quasiquote_parse_bugfix",
    ))


# ===========================================================================
# C (10 train + 2 eval):
#   Train 1: fragglet/yoctolisp (ISC) — Scheme-like Lisp interpreter with GC
#   Train 2: benthepoet/c-sexpr-parser (MIT) — S-expression parser in C
#   Eval:    goodpaul6/s-expr.h (MIT) — Zero-allocation single-header S-expr parser
# ===========================================================================

def _build_c_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: fragglet/yoctolisp (ISC) ---
    repo1 = "fragglet/yoctolisp"
    ylisp_c = read_repo_file("c", repo1, "yoctolisp.c")
    ylisp_std = read_repo_file("c", repo1, "stdlib.l")

    def ylisp_ws(prog_l: str) -> dict[str, str]:
        return {
            "yoctolisp.c": ylisp_c,
            "stdlib.l": ylisp_std,
            "prog.l": prog_l,
        }

    # A-c-01 (exec): Higher-order map, foldl, reverse, and closures in yoctolisp
    _safe_add(train, errors, "w35_a_c_yoctolisp_01", lambda: build_exec_row(
        task_id="w35_a_c_yoctolisp_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["yoctolisp.c", "stdlib.l"],
        workspace_files=ylisp_ws("""(define (square x) (* x x))
(define xs '(2 3 4 5))
(define sqs (map square xs))
(define total (foldl (lambda (a b) (+ a b)) 0 sqs))
(define rev (reverse xs))
(print total)
(print sqs)
(print rev)
"""),
        run_config={"c_sources": ["yoctolisp.c"], "args": ["prog.l"]},
        initial_input_files=["prog.l"],
        expected_builder=lambda res: {
            "lines": [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()],
        },
        schema_description='JSON object with `lines` (list of 3 printed output strings from yoctolisp).',
        subtopic="yoctolisp_map_foldl_reverse",
    ))

    # A-c-02 (exec): Lexical closures, `let` bindings, and tail-recursive factorial in yoctolisp
    _safe_add(train, errors, "w35_a_c_yoctolisp_02", lambda: build_exec_row(
        task_id="w35_a_c_yoctolisp_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["yoctolisp.c", "stdlib.l"],
        workspace_files=ylisp_ws("""(define (make-linear m b)
  (lambda (x) (+ (* m x) b)))
(define f (make-linear 3 7))
(define (fact-acc n acc)
  (if (= n 0) acc (fact-acc (- n 1) (* n acc))))
(let ((a (f 5)) (b (f 10)))
  (print a)
  (print b)
  (print (fact-acc 7 1)))
"""),
        run_config={"c_sources": ["yoctolisp.c"], "args": ["prog.l"]},
        initial_input_files=["prog.l"],
        expected_builder=lambda res: {
            "lines": [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()],
        },
        schema_description='JSON object with `lines` (list of 3 printed output strings from yoctolisp).',
        subtopic="yoctolisp_closures_tail_recursion",
    ))

    # A-c-03 (exec): `cond` dispatch, varargs `min`/`max`, and chained comparisons in yoctolisp
    _safe_add(train, errors, "w35_a_c_yoctolisp_03", lambda: build_exec_row(
        task_id="w35_a_c_yoctolisp_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["yoctolisp.c", "stdlib.l"],
        workspace_files=ylisp_ws("""(define (classify x)
  (cond ((< x 10) "small")
        ((< x 50) "medium")
        (#t "large")))
(print (classify 7))
(print (classify 25))
(print (classify 90))
(print (min 42 17 88 19 31))
(print (max 42 17 88 19 31))
(print (< 1 3 5 9))
"""),
        run_config={"c_sources": ["yoctolisp.c"], "args": ["prog.l"]},
        initial_input_files=["prog.l"],
        expected_builder=lambda res: {
            "lines": [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()],
        },
        schema_description='JSON object with `lines` (list of 6 printed output strings from yoctolisp).',
        subtopic="yoctolisp_cond_and_varargs",
    ))

    # A-c-04 (bugfix): Fix `if` truthiness branch inversion in `yoctolisp.c`
    _safe_add(train, errors, "w35_a_c_yoctolisp_04", lambda: build_bugfix_row(
        task_id="w35_a_c_yoctolisp_04",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["yoctolisp.c", "stdlib.l"],
        clean_workspace_files=ylisp_ws("""(define r1 (if (< 2 5) 11 22))
(define r2 (if (> 2 5) 11 22))
(if (and (= r1 11) (= r2 22))
    (print "WAVE35_PASS")
    (print "FAIL"))
"""),
        bug_file="yoctolisp.c",
        bug_old="if (val->v.i) {\n\t\t\treturn defer_eval(context, CAR(CDR(CDR(code))));\n\t\t} else if (CDR(CDR(CDR(code))) != NULL) {\n\t\t\treturn defer_eval(context, CAR(CDR(CDR(CDR(code)))));\n\t\t}",
        bug_new="if (!val->v.i) {\n\t\t\treturn defer_eval(context, CAR(CDR(CDR(code))));\n\t\t} else if (CDR(CDR(CDR(code))) != NULL) {\n\t\t\treturn defer_eval(context, CAR(CDR(CDR(CDR(code)))));\n\t\t}",
        run_config={"c_sources": ["yoctolisp.c"], "args": ["prog.l"]},
        initial_input_files=["prog.l"],
        subtopic="yoctolisp_if_bugfix",
    ))

    # A-c-05 (bugfix): Fix `let` parent-context link bug in `yoctolisp.c`
    _safe_add(train, errors, "w35_a_c_yoctolisp_05", lambda: build_bugfix_row(
        task_id="w35_a_c_yoctolisp_05",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["yoctolisp.c", "stdlib.l"],
        clean_workspace_files=ylisp_ws("""(define outer 30)
(define res (let ((a 12)) (+ a outer)))
(if (= res 42)
    (print "WAVE35_PASS")
    (print "FAIL"))
"""),
        bug_file="yoctolisp.c",
        bug_old="newcontext->v.context.parent = context;\n\t\tpin_variable(&newcontext);",
        bug_new="newcontext->v.context.parent = NULL;\n\t\tpin_variable(&newcontext);",
        run_config={"c_sources": ["yoctolisp.c"], "args": ["prog.l"]},
        initial_input_files=["prog.l"],
        subtopic="yoctolisp_let_parent_bugfix",
    ))

    # --- Train Repo 2: benthepoet/c-sexpr-parser (MIT) ---
    repo2 = "benthepoet/c-sexpr-parser"
    sexpr_h = read_repo_file("c", repo2, "src/sexpr.h")
    sexpr_c = read_repo_file("c", repo2, "src/sexpr.c")

    def csexpr_ws(main_c: str, input_sexp: str) -> dict[str, str]:
        return {
            "sexpr.h": sexpr_h,
            "sexpr.c": sexpr_c,
            "main.c": main_c,
            "input.sexp": input_sexp,
        }

    # A-c-06 (exec): S-expression AST type classification & nested list counting
    _safe_add(train, errors, "w35_a_c_sexpr_01", lambda: build_exec_row(
        task_id="w35_a_c_sexpr_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["src/sexpr.h", "src/sexpr.c"],
        workspace_files=csexpr_ws("""#include <stdio.h>
#include <stdlib.h>
#include "sexpr.h"

int cnt_list=0, cnt_str=0, cnt_sym=0, cnt_int=0, cnt_flt=0;
long sum_int=0;

void walk(struct SNode *n) {
    for (; n != NULL; n = n->next) {
        if (n->type == LIST) { cnt_list++; walk(n->list); }
        else if (n->type == STRING) cnt_str++;
        else if (n->type == SYMBOL) cnt_sym++;
        else if (n->type == INTEGER) { cnt_int++; sum_int += strtol(n->value, NULL, 10); }
        else if (n->type == FLOAT) cnt_flt++;
    }
}

int main(void) {
    FILE *fp = fopen("input.sexp", "r");
    struct SNode *root = snode_parse(fp);
    fclose(fp);
    walk(root);
    printf("{\\"lists\\":%d,\\"strings\\":%d,\\"symbols\\":%d,\\"ints\\":%d,\\"floats\\":%d,\\"sum_int\\":%ld}\\n",
           cnt_list, cnt_str, cnt_sym, cnt_int, cnt_flt, sum_int);
    snode_free(root);
    return 0;
}
""", '(define (calc x) (+ x 42 -7 3.5 "ok" (list 10 20 "end")))'),
        run_config={"c_sources": ["sexpr.c", "main.c"]},
        initial_input_files=["input.sexp"],
        schema_description='JSON object with ints `lists`, `strings`, `symbols`, `ints`, `floats`, `sum_int`.',
        subtopic="c_sexpr_ast_classification",
    ))

    # A-c-07 (exec): S-expression serialization back to canonical JSON array tree
    _safe_add(train, errors, "w35_a_c_sexpr_02", lambda: build_exec_row(
        task_id="w35_a_c_sexpr_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["src/sexpr.h", "src/sexpr.c"],
        workspace_files=csexpr_ws("""#include <stdio.h>
#include "sexpr.h"

void print_json(struct SNode *n) {
    printf("[");
    int first = 1;
    for (; n != NULL; n = n->next) {
        if (!first) printf(",");
        first = 0;
        if (n->type == LIST) print_json(n->list);
        else if (n->type == INTEGER) printf("%s", n->value);
        else if (n->type == STRING) printf("\\"S:%s\\"", n->value);
        else if (n->type == SYMBOL) printf("\\"Y:%s\\"", n->value);
        else printf("\\"F:%s\\"", n->value);
    }
    printf("]");
}

int main(void) {
    FILE *fp = fopen("input.sexp", "r");
    struct SNode *root = snode_parse(fp);
    fclose(fp);
    printf("{\\"tree\\":");
    print_json(root);
    printf("}\\n");
    snode_free(root);
    return 0;
}
""", '(let ((a 10) (b "hi")) (+ a 2.5))'),
        run_config={"c_sources": ["sexpr.c", "main.c"]},
        initial_input_files=["input.sexp"],
        schema_description='JSON object with `tree` (nested JSON array encoding parsed S-expression nodes).',
        subtopic="c_sexpr_tree_serialization",
    ))

    # A-c-08 (exec): Multiple top-level S-expressions & empty list depth calculation
    _safe_add(train, errors, "w35_a_c_sexpr_03", lambda: build_exec_row(
        task_id="w35_a_c_sexpr_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["src/sexpr.h", "src/sexpr.c"],
        workspace_files=csexpr_ws("""#include <stdio.h>
#include "sexpr.h"

int max_depth(struct SNode *n) {
    int m = 0;
    for (; n != NULL; n = n->next) {
        int d = (n->type == LIST) ? (1 + max_depth(n->list)) : 0;
        if (d > m) m = d;
    }
    return m;
}

int top_count(struct SNode *n) {
    int c = 0;
    for (; n != NULL; n = n->next) c++;
    return c;
}

int main(void) {
    FILE *fp = fopen("input.sexp", "r");
    struct SNode *root = snode_parse(fp);
    fclose(fp);
    printf("{\\"top_forms\\":%d,\\"max_depth\\":%d,\\"first_type\\":%d}\\n",
           top_count(root), max_depth(root), root ? (int)root->type : -1);
    snode_free(root);
    return 0;
}
""", '(a (b (c ()))) "label" 99 (x y)'),
        run_config={"c_sources": ["sexpr.c", "main.c"]},
        initial_input_files=["input.sexp"],
        schema_description='JSON object with ints `top_forms`, `max_depth`, `first_type`.',
        subtopic="c_sexpr_multi_top_depth",
    ))

    # A-c-09 (bugfix): Fix integer vs float classification order bug in `sexpr.c`
    _safe_add(train, errors, "w35_a_c_sexpr_04", lambda: build_bugfix_row(
        task_id="w35_a_c_sexpr_04",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["src/sexpr.h", "src/sexpr.c"],
        clean_workspace_files=csexpr_ws("""#include <stdio.h>
#include <stdlib.h>
#include "sexpr.h"

int main(void) {
    FILE *fp = fopen("input.sexp", "r");
    struct SNode *r = snode_parse(fp);
    fclose(fp);
    struct SNode *a = r->list;
    struct SNode *b = a->next;
    if (a->type != INTEGER || b->type != FLOAT) {
        fprintf(stderr, "FAIL a=%d b=%d want INTEGER(%d),FLOAT(%d)\\n", a->type, b->type, INTEGER, FLOAT);
        return 1;
    }
    snode_free(r);
    printf("WAVE35_PASS\\n");
    return 0;
}
""", "(42 3.14)"),
        bug_file="sexpr.c",
        bug_old="if (is_integer(node->value)) {\n        node->type = INTEGER;\n      } else if (is_float(node->value)) {\n        node->type = FLOAT;",
        bug_new="if (is_float(node->value)) {\n        node->type = FLOAT;\n      } else if (is_integer(node->value)) {\n        node->type = INTEGER;",
        run_config={"c_sources": ["sexpr.c", "main.c"]},
        initial_input_files=["input.sexp"],
        subtopic="c_sexpr_int_float_order_bugfix",
    ))

    # A-c-10 (bugfix): Fix missing `ungetc(c, fp)` after terminator in `sexpr.c`
    _safe_add(train, errors, "w35_a_c_sexpr_05", lambda: build_bugfix_row(
        task_id="w35_a_c_sexpr_05",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["src/sexpr.h", "src/sexpr.c"],
        clean_workspace_files=csexpr_ws("""#include <stdio.h>
#include "sexpr.h"

int main(void) {
    FILE *fp = fopen("input.sexp", "r");
    struct SNode *r = snode_parse(fp);
    fclose(fp);
    // Two sibling lists: (1 2) and (3 4)
    if (!r || !r->next || r->type != LIST || r->next->type != LIST) {
        fprintf(stderr, "FAIL expected two sibling lists\\n");
        return 1;
    }
    snode_free(r);
    printf("WAVE35_PASS\\n");
    return 0;
}
""", "(1 2)(3 4)"),
        bug_file="sexpr.c",
        bug_old="// Put the terminator back\n      ungetc(c, fp);",
        bug_new="// Put the terminator back\n      /* skipped ungetc */",
        run_config={"c_sources": ["sexpr.c", "main.c"]},
        initial_input_files=["input.sexp"],
        subtopic="c_sexpr_ungetc_bugfix",
    ))

    # --- Eval Repo: goodpaul6/s-expr.h (MIT) ---
    repo_ev = "goodpaul6/s-expr.h"
    gsexpr_h = read_repo_file("c", repo_ev, "sexpr.h")

    # A-c-eval-01 (exec): Two-pass zero-allocation S-expr arena counting & typed AST inspection
    _safe_add(eval_, errors, "w35_a_c_gsexpr_eval_01", lambda: build_exec_row(
        task_id="w35_a_c_gsexpr_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["sexpr.h"],
        workspace_files={
            "sexpr.h": gsexpr_h,
            "main.c": """#include <stdio.h>
#include <stdlib.h>
#define SEXPR_IMPLEMENTATION
#include "sexpr.h"

int main(void) {
    char src[] = "(cfg true false -42 3.5 \\"v1\\" (ports 80 443 ()))";
    SExprResult cnt = ParseSExpr(src, sizeof(src), NULL);
    SExpr *buf = malloc(sizeof(SExpr) * cnt.count);
    SExprPool pool = { cnt.count, buf };
    SExprResult res = ParseSExpr(src, sizeof(src), &pool);
    SExpr *e0 = res.expr->head;
    SExpr *e1 = e0->next;
    SExpr *e2 = e1->next;
    SExpr *e3 = e2->next;
    SExpr *e4 = e3->next;
    SExpr *e5 = e4->next;
    SExpr *e6 = e5->next;
    SExpr *p1 = e6->head->next;
    SExpr *p2 = p1->next;
    SExpr *p3 = p2->next;
    printf("{\\"pool_count\\":%d,\\"ok\\":%s,\\"b1\\":%s,\\"b2\\":%s,\\"neg_int\\":%d,\\"port_sum\\":%d,\\"tail_nil\\":%s}\\n",
           cnt.count,
           res.type == SE_SUCCESS ? "true" : "false",
           e1->b ? "true" : "false",
           e2->b ? "true" : "false",
           e3->i,
           p1->i + p2->i,
           p3->type == SE_NIL ? "true" : "false");
    free(buf);
    return 0;
}
""",
        },
        run_config={"c_sources": ["main.c"]},
        schema_description='JSON object with `pool_count` (int), `ok` (bool), `b1` (bool), `b2` (bool), `neg_int` (int), `port_sum` (int), `tail_nil` (bool).',
        subtopic="zero_alloc_sexpr_pool",
    ))

    # A-c-eval-02 (bugfix): Fix `false` boolean literal value bug in `goodpaul6/s-expr.h/sexpr.h`
    _safe_add(eval_, errors, "w35_a_c_gsexpr_eval_02", lambda: build_bugfix_row(
        task_id="w35_a_c_gsexpr_eval_02",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["sexpr.h"],
        clean_workspace_files={
            "sexpr.h": gsexpr_h,
            "main.c": """#include <stdio.h>
#include <stdlib.h>
#define SEXPR_IMPLEMENTATION
#include "sexpr.h"

int main(void) {
    char src[] = "(flags true false)";
    SExprResult cnt = ParseSExpr(src, sizeof(src), NULL);
    SExpr *buf = malloc(sizeof(SExpr) * cnt.count);
    SExprPool pool = { cnt.count, buf };
    SExprResult res = ParseSExpr(src, sizeof(src), &pool);
    SExpr *t = res.expr->head->next;
    SExpr *f = t->next;
    if (res.type != SE_SUCCESS || t->type != SE_BOOL || !t->b || f->type != SE_BOOL || f->b) {
        fprintf(stderr, "FAIL t=%d f=%d\\n", t->b, f->b);
        return 1;
    }
    free(buf);
    printf("WAVE35_PASS\\n");
    return 0;
}
""",
        },
        bug_file="sexpr.h",
        bug_old="sfalse.b = false;",
        bug_new="sfalse.b = true;",
        run_config={"c_sources": ["main.c"]},
        subtopic="gsexpr_bool_false_bugfix",
    ))


# ===========================================================================
# OCAML (10 train + 2 eval):
#   Train 1: 4y8/combo (BSD-3-Clause) — Monadic parser combinators + calc/json
#   Train 2: samarthkishor/MLisp (MIT) — Lisp parser & evaluator
#   Eval:    tsoding/parcoom (MIT) — Parser combinators of monad + INI parser
# ===========================================================================

def _build_ocaml_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: 4y8/combo (BSD-3-Clause) ---
    repo1 = "4y8/combo"
    combo_ml = read_repo_file("ocaml", repo1, "src/combo.ml")
    combo_mli = read_repo_file("ocaml", repo1, "src/combo.mli")

    def combo_ws(driver_ml: str) -> dict[str, str]:
        return {
            "combo.mli": combo_mli,
            "combo.ml": combo_ml,
            "driver.ml": driver_ml,
        }

    combo_run = {"ocaml_mode": "ocamlc", "compile_sources": ["combo.mli", "combo.ml", "driver.ml"]}

    # A-ocaml-01 (exec): Arithmetic expression parser with `chainl1` and `chainr1` built on 4y8/combo
    _safe_add(train, errors, "w35_a_ml_combo_01", lambda: build_exec_row(
        task_id="w35_a_ml_combo_01",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/combo.mli", "src/combo.ml"],
        workspace_files=combo_ws("""open Combo

let ws = many (satisfy (fun c -> c = ' ' || c = '\\t'))
let lexeme p = ws *> p <* ws
let number =
  lexeme (many1 digit <&> fun cs -> int_of_string (inplode cs))

let rec ipow a b = if b <= 0 then 1 else a * ipow a (b - 1)

let rec expr s =
  let addop = ((+) <$ lexeme (char '+')) <|> ((-) <$ lexeme (char '-')) in
  chainl1 addop term s
and term s =
  let mulop = (( * ) <$ lexeme (char '*')) <|> ((/) <$ lexeme (char '/')) in
  chainl1 mulop power s
and power s =
  let powop = ipow <$ lexeme (char '^') in
  chainr1 powop atom s
and atom s =
  (number <|> (lexeme (char '(') *> expr <* lexeme (char ')'))) s

let eval_str str =
  match expr (explode str) with
  | Some (v, []) -> v
  | _ -> -9999

let () =
  let v1 = eval_str "2 + 3 * 4 ^ 2" in
  let v2 = eval_str "2 ^ 3 ^ 2" in
  let v3 = eval_str "100 - 30 - 15 + (8 - 3) * 4" in
  let v4 = eval_str "120 / 4 / 3" in
  Printf.printf "{\\"prec\\":%d,\\"rpow\\":%d,\\"lsub\\":%d,\\"ldiv\\":%d}\\n" v1 v2 v3 v4
"""),
        run_config=combo_run,
        schema_description='JSON object with ints `prec`, `rpow`, `lsub`, `ldiv`.',
        subtopic="combo_chainl_chainr_calc",
    ))

    # A-ocaml-02 (exec): Recursive S-expr/JSON list parser using lazy combinators (`sepBy`, `word`)
    _safe_add(train, errors, "w35_a_ml_combo_02", lambda: build_exec_row(
        task_id="w35_a_ml_combo_02",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/combo.mli", "src/combo.ml"],
        workspace_files=combo_ws("""open Combo

type jval = JInt of int | JBool of bool | JArr of jval list

let ws = many (satisfy (fun c -> c = ' ' || c = '\\n' || c = '\\t'))
let tok p = ws *> p <* ws
let jint =
  tok (many1 digit <&> fun cs -> JInt (int_of_string (inplode cs)))
let jbool =
  (JBool true <$ tok (word "true")) <|> (JBool false <$ tok (word "false"))

let rec jval s =
  (jint <|> jbool <|> jarr) s
and jarr s =
  (tok (char '[') *> sepBy (tok (char ',')) jval <* tok (char ']') <&> fun xs -> JArr xs) s

let rec sum_ints = function
  | JInt n -> n
  | JBool _ -> 0
  | JArr xs -> List.fold_left (fun acc x -> acc + sum_ints x) 0 xs

let rec count_true = function
  | JBool true -> 1
  | JArr xs -> List.fold_left (fun acc x -> acc + count_true x) 0 xs
  | _ -> 0

let () =
  match jval (explode "[1, [2, true, [3, 4, false]], 5, true]") with
  | Some (v, []) ->
      Printf.printf "{\\"ok\\":true,\\"sum\\":%d,\\"trues\\":%d}\\n" (sum_ints v) (count_true v)
  | _ ->
      Printf.printf "{\\"ok\\":false,\\"sum\\":0,\\"trues\\":0}\\n"
"""),
        run_config=combo_run,
        schema_description='JSON object with `ok` (bool), `sum` (int), `trues` (int).',
        subtopic="combo_recursive_json_parser",
    ))

    # A-ocaml-03 (exec): Backtracking choice (`<|>`), `many1`, `sepEndBy1`, and full-consumption check
    _safe_add(train, errors, "w35_a_ml_combo_03", lambda: build_exec_row(
        task_id="w35_a_ml_combo_03",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/combo.mli", "src/combo.ml"],
        workspace_files=combo_ws("""open Combo

let ident =
  many1 (satisfy (fun c -> (c >= 'a' && c <= 'z') || c = '_'))
  <&> inplode
let kv =
  (fun k v -> (k, v)) <$> ident <*> (char '=' *> ident)
let pairs = sepEndBy1 (char ';') kv

let () =
  let r1 = pairs (explode "host=db;port=pg;mode=rw;") in
  let r2 = pairs (explode "bad==syntax") in
  let n1 = match r1 with Some (xs, []) -> List.length xs | _ -> -1 in
  let k2 = match r1 with Some (_ :: (k, v) :: _, []) -> k ^ ":" ^ v | _ -> "" in
  let r2_ok = match r2 with Some (_, []) -> true | _ -> false in
  Printf.printf "{\\"count\\":%d,\\"second\\":\\"%s\\",\\"bad_ok\\":%b}\\n" n1 k2 r2_ok
"""),
        run_config=combo_run,
        schema_description='JSON object with `count` (int), `second` (string), `bad_ok` (bool).',
        subtopic="combo_sependby_and_backtracking",
    ))

    # A-ocaml-04 (bugfix): Fix `chainr1` operand order bug in `4y8/combo/src/combo.ml`
    _safe_add(train, errors, "w35_a_ml_combo_04", lambda: build_bugfix_row(
        task_id="w35_a_ml_combo_04",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/combo.mli", "src/combo.ml"],
        clean_workspace_files=combo_ws("""open Combo

let num = many1 digit <&> fun cs -> int_of_string (inplode cs)
let rec ipow a b = if b <= 0 then 1 else a * ipow a (b - 1)
let p = chainr1 (ipow <$ char '^') num

let () =
  match p (explode "2^3^2") with
  | Some (512, []) -> print_endline "WAVE35_PASS"
  | Some (v, _) -> Printf.eprintf "FAIL got=%d want=512\\n" v; exit 1
  | None -> Printf.eprintf "FAIL parse returned None\\n"; exit 1
"""),
        bug_file="combo.ml",
        bug_old="let rec chainr1 op p =\n  p <??> (flip <$> op <*>| lazy (chainr1 op p))",
        bug_new="let rec chainr1 op p =\n  p <??> (op <*>| lazy (chainr1 op p))",
        run_config=combo_run,
        subtopic="combo_chainr1_order_bugfix",
    ))

    # A-ocaml-05 (bugfix): Fix `appall` fold direction in `4y8/combo/src/combo.ml`
    _safe_add(train, errors, "w35_a_ml_combo_05", lambda: build_bugfix_row(
        task_id="w35_a_ml_combo_05",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/combo.mli", "src/combo.ml"],
        clean_workspace_files=combo_ws("""open Combo

let num = many1 digit <&> fun cs -> int_of_string (inplode cs)
let p = chainl1 ((fun a b -> a * 10 + b) <$ char ',') num

let () =
  match p (explode "1,2,3") with
  | Some (123, []) -> print_endline "WAVE35_PASS"
  | Some (v, _) -> Printf.eprintf "FAIL got=%d want=123\\n" v; exit 1
  | None -> Printf.eprintf "FAIL None\\n"; exit 1
"""),
        bug_file="combo.ml",
        bug_old="| hd :: tl -> appall (hd x) tl",
        bug_new="| hd :: tl -> hd (appall x tl)",
        run_config=combo_run,
        subtopic="combo_chainl1_appall_bugfix",
    ))

    # --- Train Repo 2: samarthkishor/MLisp (MIT) ---
    repo2 = "samarthkishor/MLisp"
    mlisp_ml = read_repo_file("ocaml", repo2, "lib/MLisp.ml")

    def mlisp_ws(driver_ml: str) -> dict[str, str]:
        return {"mLisp.ml": mlisp_ml, "driver.ml": driver_ml}

    mlisp_run = {"ocaml_mode": "ocamlc", "compile_sources": ["mLisp.ml", "driver.ml"]}

    # A-ocaml-06 (exec): MLisp AST evaluation, `define`, `lambda` & recursion
    _safe_add(train, errors, "w35_a_ml_mlisp_01", lambda: build_exec_row(
        task_id="w35_a_ml_mlisp_01",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["lib/MLisp.ml"],
        workspace_files=mlisp_ws("""open MLisp
open Type

let sym s = Symbol s
let num n = Int (Int64.of_int n)

let () =
  let env = global_env in
  ignore (eval env (List [sym "define"; sym "sq";
    List [sym "lambda"; List [sym "x"]; List [sym "*"; sym "x"; sym "x"]]]));
  ignore (eval env (List [sym "define"; sym "fact";
    List [sym "lambda"; List [sym "n"];
      List [sym "if"; List [sym "<="; sym "n"; num 1]; num 1;
        List [sym "*"; sym "n"; List [sym "fact"; List [sym "-"; sym "n"; num 1]]]]]]));
  let v1 = eval env (List [sym "+"; List [sym "sq"; num 7]; List [sym "-"; num 20; num 8]]) in
  let v2 = eval env (List [sym "fact"; num 6]) in
  let v3 = eval env (List [sym "list"; num 1; List [sym "+"; num 2; num 3]; List [sym "*"; num 4; num 5]]) in
  Printf.printf "{\\"v1\\":%s,\\"v2\\":%s,\\"list_str\\":\\"%s\\"}\\n"
    (Type.to_string v1) (Type.to_string v2) (Type.to_string v3)
"""),
        run_config=mlisp_run,
        schema_description='JSON object with ints `v1`, `v2` and string `list_str`.',
        subtopic="mlisp_lambda_and_recursion",
    ))

    # A-ocaml-07 (exec): MLisp `begin`, `set!`, `quote`, and boolean/numeric comparisons
    _safe_add(train, errors, "w35_a_ml_mlisp_02", lambda: build_exec_row(
        task_id="w35_a_ml_mlisp_02",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["lib/MLisp.ml"],
        workspace_files=mlisp_ws("""open MLisp
open Type

let sym s = Symbol s
let num n = Int (Int64.of_int n)

let () =
  let env = Env.init (Some global_env) [] in
  let v1 = eval env (List [sym "begin";
    List [sym "define"; sym "a"; num 5];
    List [sym "set!"; sym "a"; List [sym "+"; sym "a"; num 9]];
    List [sym "*"; sym "a"; num 3]]) in
  let v2 = eval env (List [sym "quote"; List [sym "alpha"; num 1; num 2]]) in
  let v3 = eval env (List [sym "="; List [sym "+"; num 6; num 7]; num 13]) in
  let v4 = eval env (List [sym "<"; num 9; num 4]) in
  Printf.printf "{\\"seq\\":%s,\\"quoted\\":\\"%s\\",\\"eq_t\\":%s,\\"lt_f\\":%s}\\n"
    (Type.to_string v1) (Type.to_string v2) (Type.to_string v3) (Type.to_string v4)
"""),
        run_config=mlisp_run,
        schema_description='JSON object with `seq` (int), `quoted` (string), `eq_t` (bool), `lt_f` (bool).',
        subtopic="mlisp_begin_quote_cmp",
    ))

    # A-ocaml-08 (exec): MLisp nested scopes & runtime error capture for undefined symbols / wrong arity
    _safe_add(train, errors, "w35_a_ml_mlisp_03", lambda: build_exec_row(
        task_id="w35_a_ml_mlisp_03",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["lib/MLisp.ml"],
        workspace_files=mlisp_ws("""open MLisp
open Type

let sym s = Symbol s
let num n = Int (Int64.of_int n)
let fails env ast =
  try ignore (eval env ast); false
  with Runtime_error _ | Syntax_error _ -> true

let () =
  let env = Env.init (Some global_env) [] in
  ignore (eval env (List [sym "define"; sym "f";
    List [sym "lambda"; List [sym "a"; sym "b"];
      List [sym "/"; List [sym "+"; sym "a"; sym "b"]; num 2]]]));
  let avg = eval env (List [sym "f"; num 14; num 26]) in
  let bad_sym = fails env (List [sym "+"; sym "missing"; num 1]) in
  let bad_arity = fails env (List [sym "f"; num 1; num 2; num 3]) in
  let bad_call = fails env (List [num 42; num 1; num 2]) in
  Printf.printf "{\\"avg\\":%s,\\"bad_sym\\":%b,\\"bad_arity\\":%b,\\"bad_call\\":%b}\\n"
    (Type.to_string avg) bad_sym bad_arity bad_call
"""),
        run_config=mlisp_run,
        schema_description='JSON object with `avg` (int) and bools `bad_sym`, `bad_arity`, `bad_call`.',
        subtopic="mlisp_errors_and_arity",
    ))

    # A-ocaml-09 (bugfix): Fix `if` branch inversion bug in `samarthkishor/MLisp/lib/MLisp.ml`
    _safe_add(train, errors, "w35_a_ml_mlisp_04", lambda: build_bugfix_row(
        task_id="w35_a_ml_mlisp_04",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["lib/MLisp.ml"],
        clean_workspace_files=mlisp_ws("""open MLisp
open Type

let () =
  let a = eval global_env (List [Symbol "if"; List [Symbol ">"; Int 8L; Int 3L]; Int 100L; Int 200L]) in
  let b = eval global_env (List [Symbol "if"; List [Symbol "<"; Int 8L; Int 3L]; Int 100L; Int 200L]) in
  if a = Type.Int 100L && b = Type.Int 200L then
    print_endline "WAVE35_PASS"
  else begin
    Printf.eprintf "FAIL a=%s b=%s\\n" (Type.to_string a) (Type.to_string b);
    exit 1
  end
"""),
        bug_file="mLisp.ml",
        bug_old="if Type.is_truthy (eval env cond) then eval env then_branch\n      else eval env else_branch",
        bug_new="if Type.is_truthy (eval env cond) then eval env else_branch\n      else eval env then_branch",
        run_config=mlisp_run,
        subtopic="mlisp_if_branch_bugfix",
    ))

    # A-ocaml-10 (bugfix): Fix `div_fun` operand order bug in `samarthkishor/MLisp/lib/MLisp.ml`
    _safe_add(train, errors, "w35_a_ml_mlisp_05", lambda: build_bugfix_row(
        task_id="w35_a_ml_mlisp_05",
        split="train",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["lib/MLisp.ml"],
        clean_workspace_files=mlisp_ws("""open MLisp
open Type

let () =
  let a = eval global_env (List [Symbol "/"; Int 84L; Int 7L]) in
  let b = eval global_env (List [Symbol "-"; Int 50L; Int 18L]) in
  if a = Type.Int 12L && b = Type.Int 32L then
    print_endline "WAVE35_PASS"
  else begin
    Printf.eprintf "FAIL a=%s b=%s\\n" (Type.to_string a) (Type.to_string b);
    exit 1
  end
"""),
        bug_file="mLisp.ml",
        bug_old="| [ Type.Int a; Type.Int b ] -> Type.Int (Int64.div a b)",
        bug_new="| [ Type.Int a; Type.Int b ] -> Type.Int (Int64.div b a)",
        run_config=mlisp_run,
        subtopic="mlisp_div_order_bugfix",
    ))

    # --- Eval Repo: tsoding/parcoom (MIT) ---
    repo_ev = "tsoding/parcoom"
    parcoom_ml = read_repo_file("ocaml", repo_ev, "src/parcoom.ml")

    def parc_ws(driver_ml: str) -> dict[str, str]:
        return {"parcoom.ml": parcoom_ml, "driver.ml": driver_ml}

    parc_run = {"ocaml_mode": "ocamlc", "compile_sources": ["parcoom.ml", "driver.ml"]}

    # A-ocaml-eval-01 (exec): INI section/key-value parser & error position tracking built on Parcoom
    _safe_add(eval_, errors, "w35_a_ml_parcoom_eval_01", lambda: build_exec_row(
        task_id="w35_a_ml_parcoom_eval_01",
        split="eval",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=["src/parcoom.ml"],
        workspace_files=parc_ws("""open Parcoom

let is_space x = x = ' ' || x = '\\n'
let wss = parse_while is_space
let section_name = wss *> prefix "[" *> parse_while (fun x -> x <> ']') <* prefix "]" <* wss
let word = parse_while (fun x -> not (is_space x) && x <> '=' && x <> '[')
let pair =
  (wss *> word <* wss <* prefix "=" <* wss) <*> (word <* wss)
let section = section_name <*> many pair
let ini = many section

let () =
  let cfg = "[db]\\nhost = localhost\\nport = 5432\\n[cache]\\nengine = redis\\n" in
  match Parcoom.run ini cfg with
  | Ok secs ->
      let sec_names = List.map fst secs in
      let total_pairs = List.fold_left (fun a (_, ps) -> a + List.length ps) 0 secs in
      let err_pos = match Parcoom.run (prefix "hello" *> prefix " world") "hello_bad" with
        | Ok _ -> -1
        | Error e -> e.pos
      in
      Printf.printf "{\\"sections\\":[\\"%s\\"],\\"total_pairs\\":%d,\\"err_pos\\":%d}\\n"
        (String.concat "\\",\\"" sec_names) total_pairs err_pos
  | Error e ->
      Printf.eprintf "FAIL %s\\n" e.desc; exit 1
"""),
        run_config=parc_run,
        schema_description='JSON object with `sections` (list of strings), `total_pairs` (int), `err_pos` (int).',
        subtopic="parcoom_ini_and_error_pos",
    ))

    # A-ocaml-eval-02 (bugfix): Fix `many_exact` list-reversal bug in `tsoding/parcoom/src/parcoom.ml`
    _safe_add(eval_, errors, "w35_a_ml_parcoom_eval_02", lambda: build_bugfix_row(
        task_id="w35_a_ml_parcoom_eval_02",
        split="eval",
        track=TRACK_A_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=["src/parcoom.ml"],
        clean_workspace_files=parc_ws("""open Parcoom

let () =
  match Parcoom.run (many_exact 4 any_char) "ABCD" with
  | Ok ['A'; 'B'; 'C'; 'D'] -> print_endline "WAVE35_PASS"
  | Ok xs ->
      Printf.eprintf "FAIL got=%s\\n" (String.of_seq (List.to_seq xs));
      exit 1
  | Error e ->
      Printf.eprintf "FAIL err=%s\\n" e.desc;
      exit 1
"""),
        bug_file="parcoom.ml",
        bug_old="input', Ok (List.rev xs)",
        bug_new="input', Ok xs",
        run_config=parc_run,
        subtopic="parcoom_many_exact_order_bugfix",
    ))


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    _build_rust_track_a(train, eval_, errors)
    _build_go_track_a(train, eval_, errors)
    _build_python_track_a(train, eval_, errors)
    _build_ts_track_a(train, eval_, errors)
    _build_c_track_a(train, eval_, errors)
    _build_ocaml_track_a(train, eval_, errors)
    return train, eval_, errors
