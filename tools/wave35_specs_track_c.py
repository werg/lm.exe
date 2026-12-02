#!/usr/bin/env python3
"""Wave 35 Track C: Real-OSS Typecheckers, Logic/Unification Engines & Static Analyzers.

Track C (`wave35-typecheckers-unification-ir`):
  56 train / 14 eval across 21 strictly disjoint permissive OSS repositories
  covering all 7 Track C languages (OCaml, SWI-Prolog, Erlang, Python, TypeScript,
  Rust, Go), with BOTH `wave35_exec_json` and `wave35_native_bugfix` in every
  language for both train and eval splits.

Languages & Real Permissive OSS Repos (21 total = 14 train + 7 eval):
  - OCaml (8 train / 2 eval):
      Train 1: bynect/algorithm-w (MIT) — Algorithm W HM type inference with tuples & let-poly
      Train 2: purefunctor/algorithm-w (BSD-3-Clause) — Constraint-based HM type inference & unifier
      Eval:    wenyuzhao/Lambda (Apache-2.0) — Capture-avoiding lambda-calculus reducer
  - SWI-Prolog (8 train / 2 eval):
      Train 1: dtaskoff/lambda-pro (MIT) — De Bruijn beta/eta reduction & Church numeral engine
      Train 2: jdswalker/Interpreter-in-Prolog (MIT) — Lexer, RD parser, symbol table & evaluator
      Eval:    khueue/prolog-json (MIT) — DCG JSON-to-Prolog term parser & serializer
  - Erlang (8 train / 2 eval):
      Train 1: ieQu1/typerefl (Unlicense) — Runtime Erlang typespec typechecker & string decoder
      Train 2: Arcelyth/erlisp (MIT) — Lisp/Scheme AST evaluator with let/let*/letrec & closures
      Eval:    otpcl/otpcl (ISC) — Multi-level command/brace/string/list grammar parser
  - Python (8 train / 2 eval):
      Train 1: rob-smallshire/hindley-milner-python (MIT) — Cardelli/Damas-Milner HM inference
      Train 2: milesbarr/hindley-milner-in-python (Apache-2.0) — Union-find HM type inference
      Eval:    Tarunpathak001/MINI_LLVM (MIT) — SSA IR optimization pipeline (constfold/prop/DCE/phi)
  - TypeScript (8 train / 2 eval):
      Train 1: domdomegg/hindley-milner-typescript-minimal (MIT) — Dual Algorithm W & Algorithm M
      Train 2: glibmiklushys/lumenlang (MIT) — Lexer, parser & Hindley-Milner type inferencer
      Eval:    kawmra/typist-json (MIT) — Structural JSON runtime schema/type checker
  - Rust (8 train / 2 eval):
      Train 1: adriannoes/compiler-mini-rust (MIT) — Static name resolver, typechecker & return checker
      Train 2: BookOwl/type-inference (Unlicense) — HM polymorphic type inference & occurs check
      Eval:    tendstofortytwo/lambda (MIT) — Untyped lambda-calculus lexer, parser & lazy reducer
  - Go (8 train / 2 eval):
      Train 1: markkurossi/hm (MIT) — Algorithm W Hindley-Milner type inferencer
      Train 2: kuba--/ut (MIT) — Unification Table (MGU) term tokenizer & unifier
      Eval:    faiface/lambda (MIT) — Lambda-calculus parser, compiler & abstract reducer
"""

from __future__ import annotations

from typing import Any

from wave35_compilers_interpreters_vms import (
    TRACK_C_NAME,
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
# OCAML (8 train + 2 eval):
#   Train 1: bynect/algorithm-w (MIT)
#   Train 2: purefunctor/algorithm-w (BSD-3-Clause)
#   Eval:    wenyuzhao/Lambda (Apache-2.0)
# ===========================================================================

def _build_ocaml_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: bynect/algorithm-w (MIT) ---
    repo1 = "bynect/algorithm-w"
    aw_files = {
        "state.ml": read_repo_file("ocaml", repo1, "state.ml"),
        "ast.ml": read_repo_file("ocaml", repo1, "ast.ml"),
        "infer.ml": read_repo_file("ocaml", repo1, "infer.ml"),
    }
    aw_run = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["state.ml", "ast.ml", "infer.ml", "driver.ml"],
    }

    def aw_ws(driver_ml: str) -> dict[str, str]:
        ws = dict(aw_files)
        ws["driver.ml"] = driver_ml
        return ws

    # C-ml-01 (exec): Let-polymorphism, tuple inference & function composition types
    _safe_add(train, errors, "w35_c_ml_algw_01", lambda: build_exec_row(
        task_id="w35_c_ml_algw_01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=sorted(aw_files.keys()),
        workspace_files=aw_ws("""open Ast
open Infer

let base_ctx =
  List.fold_left (fun acc (k, v) -> Map.add k v acc) Map.empty [
    ("+", Scheme ([], TFun (TInt, TFun (TInt, TInt))));
    ("pair", Scheme (["'a"; "'b"], TFun (TVar "'a", TFun (TVar "'b", TTup [TVar "'a"; TVar "'b"]))));
  ]

let () =
  (* let id = fun x -> x in (id 1, id true) *)
  let e1 = Let ("id", Fun (["x"], Var "x"),
                Tup [App (Var "id", Lit (Int 1)); App (Var "id", Lit (Bool true))]) in
  (* fun f g x -> f (g x) *)
  let e2 = Fun (["f"; "g"; "x"], App (Var "f", App (Var "g", Var "x"))) in
  (* fun x -> if x then 10 else 20 *)
  let e3 = Fun (["x"], If (Var "x", Lit (Int 10), Lit (Int 20))) in
  let t1 = string_of_typ (infer_exp e1 base_ctx) in
  let t2 = string_of_typ (infer_exp e2 base_ctx) in
  let t3 = string_of_typ (infer_exp e3 base_ctx) in
  Printf.printf "{\\"poly_tup\\":\\"%s\\",\\"compose\\":\\"%s\\",\\"cond_fn\\":\\"%s\\"}\\n" t1 t2 t3
"""),
        run_config=aw_run,
        schema_description='JSON object with inferred type strings `poly_tup`, `compose`, `cond_fn`.',
        subtopic="algw_let_poly_compose",
    ))

    # C-ml-02 (exec): Type annotations, occurs-check failure & unification error rejection
    _safe_add(train, errors, "w35_c_ml_algw_02", lambda: build_exec_row(
        task_id="w35_c_ml_algw_02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=sorted(aw_files.keys()),
        workspace_files=aw_ws("""open Ast
open Infer

let try_infer e =
  try "ok:" ^ string_of_typ (infer_exp e Map.empty)
  with Failure msg -> "err:" ^ msg

let () =
  (* Self-application (fun x -> x x) must fail occurs check *)
  let self_app = Fun (["x"], App (Var "x", Var "x")) in
  (* Annotating int literal with bool must fail unification *)
  let bad_annot = Annot (Lit (Int 42), TBool) in
  (* Valid annotated identity *)
  let ok_annot = Annot (Fun (["x"], Var "x"), TFun (TInt, TInt)) in
  Printf.printf "{\\"self_app_err\\":%b,\\"bad_annot_err\\":%b,\\"ok_annot\\":\\"%s\\"}\\n"
    (String.length (try_infer self_app) >= 4 && String.sub (try_infer self_app) 0 4 = "err:")
    (String.length (try_infer bad_annot) >= 4 && String.sub (try_infer bad_annot) 0 4 = "err:")
    (try_infer ok_annot)
"""),
        run_config=aw_run,
        schema_description='JSON object with bools `self_app_err`, `bad_annot_err` and string `ok_annot`.',
        subtopic="algw_occurs_and_annot",
    ))

    # C-ml-03 (bugfix): Fix occurs-check guard in `bynect/algorithm-w/infer.ml`
    _safe_add(train, errors, "w35_c_ml_algw_03", lambda: build_bugfix_row(
        task_id="w35_c_ml_algw_03",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=sorted(aw_files.keys()),
        clean_workspace_files=aw_ws("""open Ast
open Infer

let () =
  (* 1. Self-application MUST raise Failure (occurs check) *)
  let rejected =
    try ignore (infer_exp (Fun (["x"], App (Var "x", Var "x"))) Map.empty); false
    with Failure _ -> true
  in
  if not rejected then (prerr_endline "FAIL self-app accepted"; exit 1);
  (* 2. Normal identity MUST succeed *)
  let t = string_of_typ (infer_exp (Fun (["x"], Var "x")) Map.empty) in
  if t <> "a0 -> a0" then (prerr_endline ("FAIL id=" ^ t); exit 1);
  print_endline "WAVE35_PASS"
"""),
        bug_file="infer.ml",
        bug_old='if Set.mem v (ftv_typ ty) then\n        Printf.sprintf "Occurs check failed for %s in %s" v (string_of_typ ty)\n        |> failwith',
        bug_new='if not (Set.mem v (ftv_typ ty)) then\n        Printf.sprintf "Occurs check failed for %s in %s" v (string_of_typ ty)\n        |> failwith',
        run_config=aw_run,
        subtopic="algw_occurs_check_bugfix",
    ))

    # C-ml-04 (bugfix): Fix `If` condition unification type in `bynect/algorithm-w/infer.ml`
    _safe_add(train, errors, "w35_c_ml_algw_04", lambda: build_bugfix_row(
        task_id="w35_c_ml_algw_04",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=sorted(aw_files.keys()),
        clean_workspace_files=aw_ws("""open Ast
open Infer

let () =
  let ok = string_of_typ (infer_exp (If (Lit (Bool true), Lit (Int 1), Lit (Int 2))) Map.empty) in
  if ok <> "int" then (prerr_endline ("FAIL ok=" ^ ok); exit 1);
  let bad_rejected =
    try ignore (infer_exp (If (Lit (Int 1), Lit (Int 2), Lit (Int 3))) Map.empty); false
    with Failure _ -> true
  in
  if not bad_rejected then (prerr_endline "FAIL int condition accepted"; exit 1);
  print_endline "WAVE35_PASS"
"""),
        bug_file="infer.ml",
        bug_old="let s4 = unify (apply_typ cond s1) TBool in",
        bug_new="let s4 = unify (apply_typ cond s1) TInt in",
        run_config=aw_run,
        subtopic="algw_if_cond_bugfix",
    ))

    # --- Train Repo 2: purefunctor/algorithm-w (BSD-3-Clause) ---
    repo2 = "purefunctor/algorithm-w"
    pf_files = {
        "Syntax.mli": read_repo_file("ocaml", repo2, "lib/Syntax.mli"),
        "Syntax.ml": read_repo_file("ocaml", repo2, "lib/Syntax.ml"),
        "Environment.mli": read_repo_file("ocaml", repo2, "lib/Environment.mli"),
        "Environment.ml": read_repo_file("ocaml", repo2, "lib/Environment.ml"),
        "Substitution.mli": read_repo_file("ocaml", repo2, "lib/Substitution.mli"),
        "Substitution.ml": read_repo_file("ocaml", repo2, "lib/Substitution.ml"),
        "Unification.mli": read_repo_file("ocaml", repo2, "lib/Unification.mli"),
        "Unification.ml": read_repo_file("ocaml", repo2, "lib/Unification.ml"),
        "Constraints.mli": read_repo_file("ocaml", repo2, "lib/Constraints.mli"),
        "Constraints.ml": read_repo_file("ocaml", repo2, "lib/Constraints.ml"),
        "Inference.mli": read_repo_file("ocaml", repo2, "lib/Inference.mli"),
        "Inference.ml": read_repo_file("ocaml", repo2, "lib/Inference.ml"),
    }
    pf_run = {
        "ocaml_mode": "ocamlc",
        "compile_sources": [
            "Syntax.mli", "Syntax.ml",
            "Environment.mli", "Environment.ml",
            "Substitution.mli", "Substitution.ml",
            "Unification.mli", "Unification.ml",
            "Constraints.mli", "Constraints.ml",
            "Inference.mli", "Inference.ml",
            "driver.ml",
        ],
    }

    def pf_ws(driver_ml: str) -> dict[str, str]:
        ws = dict(pf_files)
        ws["driver.ml"] = driver_ml
        return ws

    # C-ml-05 (exec): Constraint generation & solving for S/K/I combinators & let-poly
    _safe_add(train, errors, "w35_c_ml_purew_01", lambda: build_exec_row(
        task_id="w35_c_ml_purew_01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=[f"lib/{k}" for k in sorted(pf_files.keys())],
        workspace_files=pf_ws("""open Syntax

let rec show_mono = function
  | MonoUnit -> "()"
  | MonoVar v -> v
  | MonoFun (MonoFun _ as a, b) -> "(" ^ show_mono a ^ ") -> " ^ show_mono b
  | MonoFun (a, b) -> show_mono a ^ " -> " ^ show_mono b

let rec show_poly = function
  | PolyMono m -> show_mono m
  | PolyQuan (q, p) -> "forall " ^ q ^ ". " ^ show_poly p

let () =
  (* K combinator: fun x -> fun y -> x *)
  let k = ExprLam ("x", ExprLam ("y", ExprVar "x")) in
  (* Let-polymorphic id applied to unit and id *)
  let e_let = ExprLet ("id", ExprLam ("x", ExprVar "x"),
                ExprApp (ExprApp (ExprVar "id", ExprVar "id"), ExprUnit)) in
  (* S combinator: fun x y z -> (x z) (y z) *)
  let s = ExprLam ("x", ExprLam ("y", ExprLam ("z",
            ExprApp (ExprApp (ExprVar "x", ExprVar "z"), ExprApp (ExprVar "y", ExprVar "z"))))) in
  Printf.printf "{\\"k\\":\\"%s\\",\\"let_id_unit\\":\\"%s\\",\\"s\\":\\"%s\\"}\\n"
    (show_poly (Inference.inferExpression k))
    (show_poly (Inference.inferExpression e_let))
    (show_poly (Inference.inferExpression s))
"""),
        run_config=pf_run,
        schema_description='JSON object with quantified type strings `k`, `let_id_unit`, `s`.',
        subtopic="purew_ski_combinators",
    ))

    # C-ml-06 (exec): Direct constraint solver (`Constraints.solve`) & unification failure on unit-vs-arrow
    _safe_add(train, errors, "w35_c_ml_purew_02", lambda: build_exec_row(
        task_id="w35_c_ml_purew_02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=[f"lib/{k}" for k in sorted(pf_files.keys())],
        workspace_files=pf_ws("""open Syntax
open Substitution

let rec show_mono = function
  | MonoUnit -> "()"
  | MonoVar v -> v
  | MonoFun (MonoFun _ as a, b) -> "(" ^ show_mono a ^ ") -> " ^ show_mono b
  | MonoFun (a, b) -> show_mono a ^ " -> " ^ show_mono b

let () =
  let cs = [
    (MonoFun (MonoVar "a", MonoVar "b"), MonoFun (MonoUnit, MonoFun (MonoVar "c", MonoVar "a")));
    (MonoVar "c", MonoUnit);
  ] in
  let sub = Constraints.solve cs in
  let res_b = show_mono (Mono.apply_subst sub (MonoVar "b")) in
  let clash =
    try ignore (Unification.unify MonoUnit (MonoFun (MonoUnit, MonoUnit))); false
    with Failure _ -> true
  in
  let occurs =
    try ignore (Unification.unify (MonoVar "a") (MonoFun (MonoVar "a", MonoUnit))); false
    with Failure _ -> true
  in
  Printf.printf "{\\"b_solved\\":\\"%s\\",\\"clash_rejected\\":%b,\\"occurs_rejected\\":%b}\\n"
    res_b clash occurs
"""),
        run_config=pf_run,
        schema_description='JSON object with string `b_solved` and bools `clash_rejected`, `occurs_rejected`.',
        subtopic="purew_constraints_solver",
    ))

    # C-ml-07 (bugfix): Fix `Unification.unify` substitution composition order in `purefunctor/algorithm-w/lib/Unification.ml`
    _safe_add(train, errors, "w35_c_ml_purew_03", lambda: build_bugfix_row(
        task_id="w35_c_ml_purew_03",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=[f"lib/{k}" for k in sorted(pf_files.keys())],
        clean_workspace_files=pf_ws("""open Syntax
open Substitution

let () =
  (* Unify (a -> a) with (b -> ()): f = {a -> b}, g = {b -> ()}.
     compose g f maps a -> (), whereas compose f g maps a -> b (WRONG!). *)
  let s = Unification.unify
    (MonoFun (MonoVar "a", MonoVar "a"))
    (MonoFun (MonoVar "b", MonoUnit)) in
  if Mono.apply_subst s (MonoVar "a") <> MonoUnit then (
    prerr_endline "FAIL a not unified to MonoUnit";
    exit 1
  );
  print_endline "WAVE35_PASS"
"""),
        bug_file="Unification.ml",
        bug_old="Substitution.compose g f",
        bug_new="Substitution.compose f g",
        run_config=pf_run,
        subtopic="purew_subst_compose_bugfix",
    ))

    # C-ml-08 (bugfix): Fix `occurs_check` polarity in `purefunctor/algorithm-w/lib/Unification.ml`
    _safe_add(train, errors, "w35_c_ml_purew_04", lambda: build_bugfix_row(
        task_id="w35_c_ml_purew_04",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=[f"lib/{k}" for k in sorted(pf_files.keys())],
        clean_workspace_files=pf_ws("""open Syntax

let () =
  let cyc_rejected =
    try ignore (Unification.unify (MonoVar "x") (MonoFun (MonoVar "x", MonoUnit))); false
    with Failure _ -> true
  in
  if not cyc_rejected then (prerr_endline "FAIL infinite type accepted"; exit 1);
  let ok =
    try ignore (Unification.unify (MonoVar "x") MonoUnit); true
    with Failure _ -> false
  in
  if not ok then (prerr_endline "FAIL valid unification rejected"; exit 1);
  print_endline "WAVE35_PASS"
"""),
        bug_file="Unification.ml",
        bug_old='if Mono.occurs_check a b then\n       failwith "infinite type"',
        bug_new='if not (Mono.occurs_check a b) then\n       failwith "infinite type"',
        run_config=pf_run,
        subtopic="purew_occurs_bugfix",
    ))

    # --- Eval Repo: wenyuzhao/Lambda (Apache-2.0) — Capture-avoiding lambda-calculus normalizer ---
    repo_ev = "wenyuzhao/Lambda"
    lam_files = {
        "syntax.ml": read_repo_file("ocaml", repo_ev, "src/syntax.ml"),
        "eval.ml": read_repo_file("ocaml", repo_ev, "src/eval.ml"),
    }
    lam_run = {
        "ocaml_mode": "ocamlc",
        "libs": ["-I", "+str", "str.cma"],
        "compile_sources": ["syntax.ml", "eval.ml", "driver.ml"],
    }

    def lam_ws(driver_ml: str) -> dict[str, str]:
        ws = dict(lam_files)
        ws["driver.ml"] = driver_ml
        return ws

    # C-ml-eval-01 (exec): Capture-avoiding beta reduction, Church arithmetic & free-variable analysis
    _safe_add(eval_, errors, "w35_c_ml_lambda_eval_01", lambda: build_exec_row(
        task_id="w35_c_ml_lambda_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=["src/syntax.ml", "src/eval.ml"],
        workspace_files=lam_ws("""open Syntax
open Eval

let () =
  (* Church 2 applied to (fun f x -> f (f x)): compute 2 + 1 via succ *)
  let church n =
    let rec body k = if k = 0 then Variable "x" else Application (Variable "f", body (k - 1)) in
    Abstraction ("f", Abstraction ("x", body n))
  in
  let succ =
    Abstraction ("n", Abstraction ("f", Abstraction ("x",
      Application (Variable "f", Application (Application (Variable "n", Variable "f"), Variable "x")))))
  in
  let three = eval ~log:false (Application (succ, church 2)) in
  (* Shadowing test: (fun x -> (fun x -> x)) y => fun x -> x *)
  let shadow = eval ~log:false (Application (Abstraction ("x", Abstraction ("x", Variable "x")), Variable "y")) in
  let fvs = SS.elements (free_variables (Abstraction ("x", Application (Variable "x", Variable "z")))) in
  Printf.printf "{\\"three\\":\\"%s\\",\\"shadow\\":\\"%s\\",\\"fvs\\":[%s]}\\n"
    (string_of_expr three)
    (string_of_expr shadow)
    (String.concat "," (List.map (Printf.sprintf "\\"%s\\"") fvs))
"""),
        run_config=lam_run,
        schema_description='JSON object with strings `three`, `shadow` and list of strings `fvs`.',
        subtopic="lambda_beta_church_fv",
    ))

    # C-ml-eval-02 (bugfix): Fix shadowed-binder substitution guard in `wenyuzhao/Lambda/src/eval.ml`
    _safe_add(eval_, errors, "w35_c_ml_lambda_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_ml_lambda_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=["src/syntax.ml", "src/eval.ml"],
        clean_workspace_files=lam_ws("""open Syntax
open Eval

let () =
  (* substitute (fun x -> x) "x" (Variable "y") MUST leave (fun x -> x) unchanged! *)
  let res = substitute (Abstraction ("x", Variable "x")) "x" (Variable "y") in
  if res <> Abstraction ("x", Variable "x") then (
    prerr_endline ("FAIL got=" ^ string_of_expr res);
    exit 1
  );
  (* substitute (fun z -> x) "x" (Variable "y") MUST yield (fun z -> y) *)
  let res2 = substitute (Abstraction ("z", Variable "x")) "x" (Variable "y") in
  if res2 <> Abstraction ("z", Variable "y") then (
    prerr_endline ("FAIL got2=" ^ string_of_expr res2);
    exit 1
  );
  print_endline "WAVE35_PASS"
"""),
        bug_file="eval.ml",
        bug_old="if x = a then Abstraction (x, y) else Abstraction (x, substitute y a b)",
        bug_new="if x <> a then Abstraction (x, y) else Abstraction (x, substitute y a b)",
        run_config=lam_run,
        subtopic="lambda_shadow_subst_bugfix",
    ))


# ===========================================================================
# SWI-PROLOG (8 train + 2 eval):
#   Train 1: dtaskoff/lambda-pro (MIT) — De Bruijn beta/eta reduction & Church numerals
#   Train 2: jdswalker/Interpreter-in-Prolog (MIT) — Lexer, parser, symtab & evaluator
#   Eval:    khueue/prolog-json (MIT) — DCG JSON-to-Prolog term parser & serializer
# ===========================================================================

def _build_prolog_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: dtaskoff/lambda-pro (MIT) ---
    repo1 = "dtaskoff/lambda-pro"
    lp_files = {
        "lib/utils.pl": read_repo_file("prolog", repo1, "lib/utils.pl"),
        "lib/terms.pl": read_repo_file("prolog", repo1, "lib/terms.pl"),
        "lib/reduction.pl": read_repo_file("prolog", repo1, "lib/reduction.pl"),
        "lib/interpret.pl": read_repo_file("prolog", repo1, "lib/interpret.pl"),
        "lib/church_encoding.pl": read_repo_file("prolog", repo1, "lib/church_encoding.pl"),
    }

    def lp_ws(driver_pl: str) -> dict[str, str]:
        ws = dict(lp_files)
        ws["driver.pl"] = driver_pl
        return ws

    # C-pl-01 (exec): Parse & beta-reduce Church addition (2 + 3 = 5) & eta-reduce `(x. f x)` -> `f`
    _safe_add(train, errors, "w35_c_pl_lambdapro_01", lambda: build_exec_row(
        task_id="w35_c_pl_lambdapro_01",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=sorted(lp_files.keys()),
        workspace_files=lp_ws(""" :- use_module('lib/terms').
:- use_module('lib/reduction').
:- use_module('lib/church_encoding').

main :-
    % Church 2 + Church 3 = Church 5
    C2 = abs(f, abs(x, app(f-1, 2, x-0))),
    C3 = abs(f, abs(x, app(f-1, 3, x-0))),
    Add = abs(m, abs(n, abs(f, abs(x, app(app(m-3, 1, f-1), 1, app(app(n-2, 1, f-1), 1, x-0)))))),
    b_reducetr(app(app(Add, 1, C2), 1, C3), SumTerm),
    numeral_to_atom(SumTerm, SumNum),
    % Eta-reduction: (\\x. f x) -> f
    e_reducetr(abs(x, app(f-1, 1, x-0)), EtaTerm),
    term_to_atom(EtaTerm, EtaAtom, normal),
    % Alpha-equivalence check
    (eq(abs(a, a-0), abs(b, b-0)) -> EqStr = true ; EqStr = false),
    format('{"sum":~w,"eta":"~w","alpha_eq":~w}~n', [SumNum, EtaAtom, EqStr]).
"""),
        run_config={"entry": "driver.pl", "goal": "main"},
        schema_description='JSON object with int `sum`, string `eta`, bool `alpha_eq`.',
        subtopic="lambdapro_church_beta_eta",
    ))

    # C-pl-02 (exec): Capture-avoiding substitution & free-variable analysis in De Bruijn lambda terms
    _safe_add(train, errors, "w35_c_pl_lambdapro_02", lambda: build_exec_row(
        task_id="w35_c_pl_lambdapro_02",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=sorted(lp_files.keys()),
        workspace_files=lp_ws(""" :- use_module('lib/terms').
:- use_module('lib/reduction').

main :-
    % (\\x. x y)[y -> x] must alpha-rename inner binder to avoid capture!
    substitute(abs(x, app(x-0, 1, y-1)), y, x-0, SubRes),
    term_to_atom(SubRes, SubAtom, normal),
    % Free check: y is free in (\\x. x y), x is NOT free
    (free_in(y, abs(x, app(x-0, 1, y-1))) -> YFree = true ; YFree = false),
    (free_in(x, abs(x, app(x-0, 1, y-1))) -> XFree = true ; XFree = false),
    % K combinator applied: ((\\x. \\y. x) a) b -> a
    K = abs(x, abs(y, x-1)),
    b_reducetr(app(app(K, 1, a-0), 1, b-0), KRes),
    term_to_atom(KRes, KAtom, normal),
    format('{"sub":"~w","y_free":~w,"x_free":~w,"k_res":"~w"}~n', [SubAtom, YFree, XFree, KAtom]).
"""),
        run_config={"entry": "driver.pl", "goal": "main"},
        schema_description='JSON object with strings `sub`, `k_res` and bools `y_free`, `x_free`.',
        subtopic="lambdapro_capture_avoiding_subst",
    ))

    # C-pl-03 (bugfix): Fix iterated application beta-reduction decrement in `dtaskoff/lambda-pro/lib/reduction.pl`
    _safe_add(train, errors, "w35_c_pl_lambdapro_03", lambda: build_bugfix_row(
        task_id="w35_c_pl_lambdapro_03",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=sorted(lp_files.keys()),
        clean_workspace_files=lp_ws(""" :- use_module('lib/reduction').
:- use_module('lib/church_encoding').

main :-
    % Church 3 applied twice to succ and zero via iterated app(f, 3, x)
    C3 = abs(f, abs(x, app(f-1, 3, x-0))),
    C2 = abs(f, abs(x, app(f-1, 2, x-0))),
    % Multiply 2 * 3 = 6: \\f. C2 (C3 f)
    Mul = abs(m, abs(n, abs(f, app(m-2, 1, app(n-1, 1, f-0))))),
    b_reducetr(app(app(Mul, 1, C2), 1, C3), Prod),
    numeral_to_atom(Prod, N),
    (N =:= 6 -> writeln('WAVE35_PASS') ; format(user_error, 'FAIL N=~w~n', [N]), fail).
"""),
        bug_file="lib/reduction.pl",
        bug_old="J is I - 1, b_reduce(app(abs(X, M), 1, app(abs(X, M), J, N)), P)).",
        bug_new="J is I - 2, b_reduce(app(abs(X, M), 1, app(abs(X, M), J, N)), P)).",
        run_config={"entry": "driver.pl", "goal": "main"},
        subtopic="lambdapro_iter_app_bugfix",
    ))

    # C-pl-04 (bugfix): Fix De Bruijn index shift (`up`) direction in `dtaskoff/lambda-pro/lib/reduction.pl`
    _safe_add(train, errors, "w35_c_pl_lambdapro_04", lambda: build_bugfix_row(
        task_id="w35_c_pl_lambdapro_04",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=sorted(lp_files.keys()),
        clean_workspace_files=lp_ws(""" :- use_module('lib/terms').
:- use_module('lib/reduction').

main :-
    % (\\x. \\y. x) z -> \\y. z  (z must stay free with index 1 under \\y)
    b_reduce(app(abs(x, abs(y, x-1)), 1, z-0), R),
    (R = abs(y, z-1) -> writeln('WAVE35_PASS') ; format(user_error, 'FAIL R=~w~n', [R]), fail).
"""),
        bug_file="lib/reduction.pl",
        bug_old="up(X-I, X-J, K, L) :- I >= L, J is I + K, J >= L, !.",
        bug_new="up(X-I, X-J, K, L) :- I >= L, J is I - K, J >= L, !.",
        run_config={"entry": "driver.pl", "goal": "main"},
        subtopic="lambdapro_debruijn_up_bugfix",
    ))

    # --- Train Repo 2: jdswalker/Interpreter-in-Prolog (MIT) ---
    repo2 = "jdswalker/Interpreter-in-Prolog"
    jds_files = {
        "src/tokenizer.pl": read_repo_file("prolog", repo2, "src/tokenizer.pl"),
        "src/lexer.pl": read_repo_file("prolog", repo2, "src/lexer.pl"),
        "src/grammar.pl": read_repo_file("prolog", repo2, "src/grammar.pl"),
        "src/parser.pl": read_repo_file("prolog", repo2, "src/parser.pl"),
        "src/symbol_table.pl": read_repo_file("prolog", repo2, "src/symbol_table.pl"),
        "src/interpreter.pl": read_repo_file("prolog", repo2, "src/interpreter.pl"),
        "src/language_executor.pl": read_repo_file("prolog", repo2, "src/language_executor.pl"),
    }

    def jds_ws(driver_pl: str, script_txt: str) -> dict[str, str]:
        ws = dict(jds_files)
        ws["prog.txt"] = script_txt
        ws["driver.pl"] = driver_pl
        return ws

    # C-pl-05 (exec): Multi-function typed script execution (arithmetic, calls & modulo pipeline)
    _safe_add(train, errors, "w35_c_pl_jdsinterp_01", lambda: build_exec_row(
        task_id="w35_c_pl_jdsinterp_01",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=sorted(jds_files.keys()),
        workspace_files=jds_ws(""" :- consult('src/language_executor.pl').

main :-
    run_program('prog.txt', [7], R1),
    run_program('prog.txt', [13], R2),
    run_program('prog.txt', [0], R3),
    format('{"r7":~w,"r13":~w,"r0":~w}~n', [R1, R2, R3]).
""", """int square ( int x ) = x * x
int poly ( int n ) = square ( n ) + 3
int main ( int input ) = poly ( input ) % 17
"""),
        run_config={"entry": "driver.pl", "goal": "main"},
        initial_input_files=["prog.txt"],
        schema_description='JSON object with ints `r7`, `r13`, `r0`.',
        subtopic="jds_multifunc_eval",
    ))

    # C-pl-06 (exec): Typed boolean comparisons & multi-arg function dispatch (`if ... then ... else`)
    _safe_add(train, errors, "w35_c_pl_jdsinterp_02", lambda: build_exec_row(
        task_id="w35_c_pl_jdsinterp_02",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=sorted(jds_files.keys()),
        workspace_files=jds_ws(""" :- consult('src/language_executor.pl').

main :-
    run_program('prog.txt', [10, 4], R1),
    run_program('prog.txt', [4, 10], R2),
    run_program('prog.txt', [7, 7], R3),
    format('{"gt_10_4":~w,"gt_4_10":~w,"gt_7_7":~w}~n', [R1, R2, R3]).
""", """int max2 ( int a , int b ) = if a > b then a else b
int main ( int x , int y ) = max2 ( x , y )
"""),
        run_config={"entry": "driver.pl", "goal": "main"},
        initial_input_files=["prog.txt"],
        schema_description='JSON object with ints `gt_10_4`, `gt_4_10`, `gt_7_7`.',
        subtopic="jds_bool_type_cmp",
    ))

    # C-pl-07 (bugfix): Fix subtraction operator in `jdswalker/Interpreter-in-Prolog/src/interpreter.pl`
    _safe_add(train, errors, "w35_c_pl_jdsinterp_03", lambda: build_bugfix_row(
        task_id="w35_c_pl_jdsinterp_03",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=sorted(jds_files.keys()),
        clean_workspace_files=jds_ws(""" :- consult('src/language_executor.pl').

main :-
    run_program('prog.txt', [25, 9], R),
    (R =:= 16 -> writeln('WAVE35_PASS') ; format(user_error, 'FAIL R=~w want 16~n', [R]), fail).
""", """int main ( int a , int b ) = a - b
"""),
        bug_file="src/interpreter.pl",
        bug_old="evaluate(Value1, ['-', Value2], Result) :-  % Subtraction\n  Result is Value1 - Value2.",
        bug_new="evaluate(Value1, ['-', Value2], Result) :-  % Subtraction\n  Result is Value2 - Value1.",
        run_config={"entry": "driver.pl", "goal": "main"},
        initial_input_files=["prog.txt"],
        subtopic="jds_sub_order_bugfix",
    ))

    # C-pl-08 (bugfix): Fix `>=` comparison result inversion in `jdswalker/Interpreter-in-Prolog/src/interpreter.pl`
    _safe_add(train, errors, "w35_c_pl_jdsinterp_04", lambda: build_bugfix_row(
        task_id="w35_c_pl_jdsinterp_04",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=sorted(jds_files.keys()),
        clean_workspace_files=jds_ws(""" :- consult('src/language_executor.pl').

main :-
    run_program('prog.txt', [10, 10], R1),
    run_program('prog.txt', [3, 9], R2),
    ((R1 =:= 1, R2 =:= 0) -> writeln('WAVE35_PASS') ; format(user_error, 'FAIL R1=~w R2=~w~n', [R1, R2]), fail).
""", """int main ( int a , int b ) = if a >= b then 1 else 0
"""),
        bug_file="src/interpreter.pl",
        bug_old="evaluate(Value1, ['>=', Value2], 0) :-  % Greater than or equal to\n  Value1 @>= Value2,\n  !.",
        bug_new="evaluate(Value1, ['>=', Value2], 1) :-  % Greater than or equal to\n  Value1 @>= Value2,\n  !.",
        run_config={"entry": "driver.pl", "goal": "main"},
        initial_input_files=["prog.txt"],
        subtopic="jds_gte_cmp_bugfix",
    ))

    # --- Eval Repo: khueue/prolog-json (MIT) — DCG JSON-to-Prolog Term Parser & Serializer ---
    repo_ev = "khueue/prolog-json"
    pj_files = {
        "load.pl": read_repo_file("prolog", repo_ev, "load.pl"),
        "src/include/common.pl": read_repo_file("prolog", repo_ev, "src/include/common.pl"),
        "src/util.pl": read_repo_file("prolog", repo_ev, "src/util.pl"),
        "src/json_to_term.pl": read_repo_file("prolog", repo_ev, "src/json_to_term.pl"),
        "src/term_to_json.pl": read_repo_file("prolog", repo_ev, "src/term_to_json.pl"),
        "src/json.pl": read_repo_file("prolog", repo_ev, "src/json.pl"),
    }

    def pj_ws(driver_pl: str) -> dict[str, str]:
        ws = dict(pj_files)
        ws["driver.pl"] = driver_pl
        return ws

    # C-pl-eval-01 (exec): DCG parse nested JSON into Prolog terms, extract fields, and serialize back
    _safe_add(eval_, errors, "w35_c_pl_pjson_eval_01", lambda: build_exec_row(
        task_id="w35_c_pl_pjson_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo_ev,
        oss_files=sorted(pj_files.keys()),
        workspace_files=pj_ws(""" :- consult('load.pl').
:- json_configure_load_paths.
:- use_module(json(json)).

main :-
    In = '{"name":"wave35","nums":[10,20,30],"ok":true,"empty":null}',
    term_json(Term, In),
    Term = json(Pairs),
    member(nums-Nums, Pairs),
    sum_list(Nums, Sum),
    member(ok-OkVal, Pairs),
    term_json(json([sum-Sum, ok-OkVal, count-3]), OutJson),
    writeln(OutJson).
"""),
        run_config={"entry": "driver.pl", "goal": "main"},
        schema_description='JSON object with ints `sum`, `count` and bool `ok`.',
        subtopic="prolog_json_dcg_roundtrip",
    ))

    # C-pl-eval-02 (bugfix): Fix JSON boolean `true`/`false` DCG rule in `khueue/prolog-json/src/json_to_term.pl`
    _safe_add(eval_, errors, "w35_c_pl_pjson_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_pl_pjson_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo_ev,
        oss_files=sorted(pj_files.keys()),
        clean_workspace_files=pj_ws(""" :- consult('load.pl').
:- json_configure_load_paths.
:- use_module(json(json)).

main :-
    term_json(T1, '{"a":true,"b":false}'),
    (T1 = json([a-(+true), b-(+false)]) -> writeln('WAVE35_PASS') ; format(user_error, 'FAIL T1=~w~n', [T1]), fail).
"""),
        bug_file="src/json_to_term.pl",
        bug_old="parse_symbol(+true)  --> [t,r,u,e], !.",
        bug_new="parse_symbol(+false) --> [t,r,u,e], !.",
        run_config={"entry": "driver.pl", "goal": "main"},
        subtopic="prolog_json_bool_dcg_bugfix",
    ))


# ===========================================================================
# ERLANG (8 train + 2 eval):
#   Train 1: ieQu1/typerefl (Unlicense) — Runtime Erlang typespec typechecker
#   Train 2: Arcelyth/erlisp (MIT) — Lisp/Scheme AST evaluator with letrec & closures
#   Eval:    otpcl/otpcl (ISC) — Multi-level command/brace/string/list grammar parser
# ===========================================================================

def _build_erlang_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: ieQu1/typerefl (Unlicense) ---
    repo1 = "ieQu1/typerefl"
    tr_files = {
        "src/typerefl_int.hrl": read_repo_file("erlang", repo1, "src/typerefl_int.hrl"),
        "src/typerefl.erl": read_repo_file("erlang", repo1, "src/typerefl.erl"),
    }
    tr_run = {
        "compile_erls": ["src/typerefl.erl"],
        "include_dirs": ["src"],
        "ebin_dir": ".",
        "entry": "driver.escript",
    }

    def tr_ws(driver_es: str) -> dict[str, str]:
        ws = dict(tr_files)
        ws["driver.escript"] = driver_es
        return ws

    # C-erl-01 (exec): Runtime typechecking of union, range, tuple, list & map typespecs
    _safe_add(train, errors, "w35_c_erl_typerefl_01", lambda: build_exec_row(
        task_id="w35_c_erl_typerefl_01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=sorted(tr_files.keys()),
        workspace_files=tr_ws("""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    PortT = typerefl:range(1, 65535),
    CfgT = typerefl:tuple([typerefl:atom(), PortT, typerefl:union([ok, error])]),
    Ok1 = typerefl:typecheck(CfgT, {http, 8080, ok}) =:= ok,
    Bad1 = typerefl:typecheck(CfgT, {http, 0, ok}) =/= ok,
    Bad2 = typerefl:typecheck(CfgT, {http, 8080, unknown}) =/= ok,
    ListT = [typerefl:non_neg_integer()],
    OkList = typerefl:typecheck(ListT, [0, 5, 42]) =:= ok,
    BadList = typerefl:typecheck(ListT, [0, -1, 42]) =/= ok,
    io:format("{\\"cfg_ok\\":~p,\\"port0_rej\\":~p,\\"tag_rej\\":~p,\\"list_ok\\":~p,\\"neg_rej\\":~p}~n",
              [Ok1, Bad1, Bad2, OkList, BadList]).
"""),
        run_config=tr_run,
        schema_description='JSON object with bools `cfg_ok`, `port0_rej`, `tag_rej`, `list_ok`, `neg_rej`.',
        subtopic="typerefl_compound_typecheck",
    ))

    # C-erl-02 (exec): Type-directed string decoding (`from_string/2`) across unions, booleans & integers
    _safe_add(train, errors, "w35_c_erl_typerefl_02", lambda: build_exec_row(
        task_id="w35_c_erl_typerefl_02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=sorted(tr_files.keys()),
        workspace_files=tr_ws("""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    {ok, I1} = typerefl:from_string(typerefl:integer(), "42"),
    {ok, B1} = typerefl:from_string(typerefl:boolean(), "true"),
    UnionT = typerefl:union([typerefl:integer(), typerefl:boolean()]),
    {ok, U1} = typerefl:from_string(UnionT, "-7"),
    {ok, U2} = typerefl:from_string(UnionT, "false"),
    Err = case typerefl:from_string(typerefl:range(10, 20), "25") of
        {error, _} -> true;
        _ -> false
    end,
    io:format("{\\"i1\\":~p,\\"b1\\":~p,\\"u1\\":~p,\\"u2\\":~p,\\"range_err\\":~p}~n",
              [I1, B1, U1, U2, Err]).
"""),
        run_config=tr_run,
        schema_description='JSON object with ints `i1`, `u1` and bools `b1`, `u2`, `range_err`.',
        subtopic="typerefl_from_string_unions",
    ))

    # C-erl-03 (bugfix): Fix `range/2` inclusive boundary check in `ieQu1/typerefl/src/typerefl.erl`
    _safe_add(train, errors, "w35_c_erl_typerefl_03", lambda: build_bugfix_row(
        task_id="w35_c_erl_typerefl_03",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=sorted(tr_files.keys()),
        clean_workspace_files=tr_ws("""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    R = typerefl:range(10, 20),
    case {typerefl:typecheck(R, 10), typerefl:typecheck(R, 20), typerefl:typecheck(R, 21)} of
        {ok, ok, {error, _}} -> io:format("WAVE35_PASS~n");
        Other ->
            io:format(standard_error, "FAIL got ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="src/typerefl.erl",
        bug_old="I =< Max andalso (Min =:= '-inf' orelse I >= Min);",
        bug_new="I < Max andalso (Min =:= '-inf' orelse I > Min);",
        run_config=tr_run,
        subtopic="typerefl_range_bounds_bugfix",
    ))

    # C-erl-04 (bugfix): Fix `non_neg_integer` boundary (`>= 0`) in `ieQu1/typerefl/src/typerefl.erl`
    _safe_add(train, errors, "w35_c_erl_typerefl_04", lambda: build_bugfix_row(
        task_id="w35_c_erl_typerefl_04",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=sorted(tr_files.keys()),
        clean_workspace_files=tr_ws("""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    T = typerefl:non_neg_integer(),
    case {typerefl:typecheck(T, 0), typerefl:typecheck(T, -1)} of
        {ok, {error, _}} -> io:format("WAVE35_PASS~n");
        Other ->
            io:format(standard_error, "FAIL got ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="src/typerefl.erl",
        bug_old='alias("non_neg_integer", nodef(range(0, inf))).',
        bug_new='alias("non_neg_integer", nodef(range(1, inf))).',
        run_config=tr_run,
        subtopic="typerefl_non_neg_bugfix",
    ))

    # --- Train Repo 2: Arcelyth/erlisp (MIT) — Lisp/Scheme evaluator in Erlang ---
    repo2 = "Arcelyth/erlisp"
    el_src = read_repo_file("erlang", repo2, "erlisp.erl")
    el_run = {
        "compile_erls": ["erlisp.erl"],
        "include_dirs": ["."],
        "ebin_dir": ".",
        "entry": "driver.escript",
    }

    def el_ws(prog_lisp: str, driver_es: str) -> dict[str, str]:
        return {
            "erlisp.erl": el_src,
            "prog.lisp": prog_lisp,
            "driver.escript": driver_es,
        }

    # C-erl-05 (exec): Execute higher-order Lisp `define`, `lambda` closures & `compose`
    _safe_add(train, errors, "w35_c_erl_erlisp_01", lambda: build_exec_row(
        task_id="w35_c_erl_erlisp_01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["erlisp.erl"],
        workspace_files=el_ws("""(define make-adder (k)
  (lambda (x) (+ x k)))
(define compose (f g)
  (lambda (x) (f (g x))))
(define dbl (x) (* x 2))
(val add7 (make-adder 7))
(val f (compose add7 dbl))
(print (f 15))
(print (itoc 44))
(print (add7 35))
""", """#!/usr/bin/env escript
main(_) ->
    Out = os:cmd("erl -noshell -pa . -s erlisp main -- prog.lisp"),
    Parts = string:tokens(string:trim(Out), ","),
    [F, A] = [list_to_integer(P) || P <- Parts],
    io:format("{\\"comp_15\\":~p,\\"add7_35\\":~p}~n", [F, A]).
"""),
        run_config=el_run,
        initial_input_files=["prog.lisp"],
        schema_description='JSON object with ints `comp_15` and `add7_35`.',
        subtopic="erlisp_rec_closures",
    ))

    # C-erl-06 (exec): Execute `let`, `let*`, list `pair`/`car`/`cdr` & short-circuit `and`/`or`
    _safe_add(train, errors, "w35_c_erl_erlisp_02", lambda: build_exec_row(
        task_id="w35_c_erl_erlisp_02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["erlisp.erl"],
        workspace_files=el_ws("""(val a (let* ((x 4) (y (* x 3))) (+ x y)))
(val xs (list 10 20 30))
(val b (car (cdr xs)))
(val c (if (and (> a 10) (< b 25)) 1 0))
(print a)
(print (itoc 44))
(print b)
(print (itoc 44))
(print c)
""", """#!/usr/bin/env escript
main(_) ->
    Out = os:cmd("erl -noshell -pa . -s erlisp main -- prog.lisp"),
    [A, B, C] = [list_to_integer(P) || P <- string:tokens(string:trim(Out), ",")],
    io:format("{\\"letstar\\":~p,\\"second\\":~p,\\"cond\\":~p}~n", [A, B, C]).
"""),
        run_config=el_run,
        initial_input_files=["prog.lisp"],
        schema_description='JSON object with ints `letstar`, `second`, `cond`.',
        subtopic="erlisp_letstar_lists",
    ))

    # C-erl-07 (bugfix): Fix `cdr` primitive returning car instead of cdr in `Arcelyth/erlisp/erlisp.erl`
    _safe_add(train, errors, "w35_c_erl_erlisp_03", lambda: build_bugfix_row(
        task_id="w35_c_erl_erlisp_03",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["erlisp.erl"],
        clean_workspace_files=el_ws("""(print (car (cdr (list 11 22 33))))
""", """#!/usr/bin/env escript
main(_) ->
    Out = string:trim(os:cmd("erl -noshell -pa . -s erlisp main -- prog.lisp")),
    case Out of
        "22" -> io:format("WAVE35_PASS~n");
        _ ->
            io:format(standard_error, "FAIL got ~p want 22~n", [Out]),
            halt(1)
    end.
"""),
        bug_file="erlisp.erl",
        bug_old='PrimCdr = {"cdr", {primitive, "cdr", fun\n        ([{pair, _, Cdr}]) -> Cdr;',
        bug_new='PrimCdr = {"cdr", {primitive, "cdr", fun\n        ([{pair, Cdr, _}]) -> Cdr;',
        run_config=el_run,
        initial_input_files=["prog.lisp"],
        subtopic="erlisp_cdr_bugfix",
    ))

    # C-erl-08 (bugfix): Fix subtraction primitive operand order in `Arcelyth/erlisp/erlisp.erl`
    _safe_add(train, errors, "w35_c_erl_erlisp_04", lambda: build_bugfix_row(
        task_id="w35_c_erl_erlisp_04",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["erlisp.erl"],
        clean_workspace_files=el_ws("""(print (- 40 13))
""", """#!/usr/bin/env escript
main(_) ->
    Out = string:trim(os:cmd("erl -noshell -pa . -s erlisp main -- prog.lisp")),
    case Out of
        "27" -> io:format("WAVE35_PASS~n");
        _ ->
            io:format(standard_error, "FAIL got ~p want 27~n", [Out]),
            halt(1)
    end.
"""),
        bug_file="erlisp.erl",
        bug_old='NumPrim("-", fun(A, B) -> A - B end),',
        bug_new='NumPrim("-", fun(A, B) -> B - A end),',
        run_config=el_run,
        initial_input_files=["prog.lisp"],
        subtopic="erlisp_sub_bugfix",
    ))

    # --- Eval Repo: otpcl/otpcl (ISC) — Multi-level TCL/OTPCL grammar parser ---
    repo_ev = "otpcl/otpcl"
    op_files = {
        "src/otpcl.hrl": read_repo_file("erlang", repo_ev, "src/otpcl.hrl"),
        "src/otpcl_parse.erl": read_repo_file("erlang", repo_ev, "src/otpcl_parse.erl"),
    }
    op_run = {
        "compile_erls": ["src/otpcl_parse.erl"],
        "include_dirs": ["src"],
        "ebin_dir": ".",
        "entry": "driver.escript",
    }

    def op_ws(driver_es: str) -> dict[str, str]:
        ws = dict(op_files)
        ws["driver.escript"] = driver_es
        return ws

    # C-erl-eval-01 (exec): Scan & parse multi-command OTPCL program with vars, braces, lists & tuples
    _safe_add(eval_, errors, "w35_c_erl_otpcl_eval_01", lambda: build_exec_row(
        task_id="w35_c_erl_otpcl_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo_ev,
        oss_files=sorted(op_files.keys()),
        workspace_files=op_ws("""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    Src = "set x (1 2 3)\\nprint \\"hi\\" $x <ok {a b}>\\n",
    {ok, {parsed, program, Cmds}, []} = otpcl_parse:parse(Src),
    [{parsed, command, C1}, {parsed, command, C2}] = Cmds,
    Tags1 = [element(2, N) || N <- C1],
    Tags2 = [element(2, N) || N <- C2],
    {error, ErrReason, _, _, _} = otpcl_parse:parse("set x (1 2"),
    HasErr = is_tuple(ErrReason),
    FmtTags = fun(Ts) -> "[" ++ string:join(["\\"" ++ atom_to_list(T) ++ "\\"" || T <- Ts], ",") ++ "]" end,
    io:format("{\\"cmd_count\\":~p,\\"tags1\\":~s,\\"tags2\\":~s,\\"unclosed_err\\":~p}~n",
              [length(Cmds), FmtTags(Tags1), FmtTags(Tags2), HasErr]).
"""),
        run_config=op_run,
        schema_description='JSON object with int `cmd_count`, string lists `tags1`, `tags2`, and bool `unclosed_err`.',
        subtopic="otpcl_multilevel_parse",
    ))

    # C-erl-eval-02 (bugfix): Fix `list` vs `tuple` opener dispatch in `otpcl/otpcl/src/otpcl_parse.erl`
    _safe_add(eval_, errors, "w35_c_erl_otpcl_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_erl_otpcl_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo_ev,
        oss_files=sorted(op_files.keys()),
        clean_workspace_files=op_ws("""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    case otpcl_parse:parse("emit (1 2) <3 4>") of
        {ok, {parsed, program, [{parsed, command, [{parsed, unquoted, _}, {parsed, list, _}, {parsed, tuple, _}]}]}, []} ->
            io:format("WAVE35_PASS~n");
        Other ->
            io:format(standard_error, "FAIL got ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="src/otpcl_parse.erl",
        bug_old="?TOKEN_DROP_SWITCH(word, $(, list);\n?TOKEN_EXIT_ERROR(word, $), {unexpected, $)});\n?TOKEN_DROP_SWITCH(word, $<, tuple);",
        bug_new="?TOKEN_DROP_SWITCH(word, $(, tuple);\n?TOKEN_EXIT_ERROR(word, $), {unexpected, $)});\n?TOKEN_DROP_SWITCH(word, $<, list);",
        run_config=op_run,
        subtopic="otpcl_list_tuple_bugfix",
    ))


# ===========================================================================
# PYTHON (8 train + 2 eval):
#   Train 1: rob-smallshire/hindley-milner-python (MIT)
#   Train 2: milesbarr/hindley-milner-in-python (Apache-2.0)
#   Eval:    Tarunpathak001/MINI_LLVM (MIT) — SSA IR optimization pipeline
# ===========================================================================

def _build_python_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: rob-smallshire/hindley-milner-python (MIT) ---
    repo1 = "rob-smallshire/hindley-milner-python"
    rs_inf = read_repo_file("python", repo1, "inference.py")

    def rs_ws(driver_py: str) -> dict[str, str]:
        return {"inference.py": rs_inf, "driver.py": driver_py}

    # C-py-01 (exec): Cardelli/HM polymorphic `let`, `letrec` factorial & pair type inference
    _safe_add(train, errors, "w35_c_py_robhm_01", lambda: build_exec_row(
        task_id="w35_c_py_robhm_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["inference.py"],
        workspace_files=rs_ws("""import json
import inference as hm

def make_env():
    var1 = hm.TypeVariable()
    var2 = hm.TypeVariable()
    pair_type = hm.TypeOperator("*", (var1, var2))
    var3 = hm.TypeVariable()
    return {
        "pair": hm.Function(var1, hm.Function(var2, pair_type)),
        "true": hm.Bool,
        "cond": hm.Function(hm.Bool, hm.Function(var3, hm.Function(var3, var3))),
        "zero": hm.Function(hm.Integer, hm.Bool),
        "pred": hm.Function(hm.Integer, hm.Integer),
        "times": hm.Function(hm.Integer, hm.Function(hm.Integer, hm.Integer)),
    }

hm.TypeVariable.next_variable_id = 0
hm.TypeVariable.next_variable_name = 'a'
env = make_env()

# let f = fn x => x in pair (f 4) (f true)
e1 = hm.Let("f", hm.Lambda("x", hm.Identifier("x")),
            hm.Apply(hm.Apply(hm.Identifier("pair"), hm.Apply(hm.Identifier("f"), hm.Identifier("4"))),
                     hm.Apply(hm.Identifier("f"), hm.Identifier("true"))))
t1 = str(hm.analyse(e1, env))

# letrec factorial = fn n => cond (zero n) 1 (times n (factorial (pred n))) in factorial 5
e2 = hm.Letrec("factorial",
        hm.Lambda("n",
            hm.Apply(hm.Apply(hm.Apply(hm.Identifier("cond"), hm.Apply(hm.Identifier("zero"), hm.Identifier("n"))),
                              hm.Identifier("1")),
                     hm.Apply(hm.Apply(hm.Identifier("times"), hm.Identifier("n")),
                              hm.Apply(hm.Identifier("factorial"), hm.Apply(hm.Identifier("pred"), hm.Identifier("n")))))),
        hm.Apply(hm.Identifier("factorial"), hm.Identifier("5")))
t2 = str(hm.analyse(e2, env))

print(json.dumps({"poly_pair": t1, "fact_apply": t2}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with type strings `poly_pair` and `fact_apply`.',
        subtopic="robhm_letrec_poly",
    ))

    # C-py-02 (exec): Recursive unification rejection (occurs check) & lambda non-generic monomorphism
    _safe_add(train, errors, "w35_c_py_robhm_02", lambda: build_exec_row(
        task_id="w35_c_py_robhm_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["inference.py"],
        workspace_files=rs_ws("""import json
import inference as hm

var1, var2 = hm.TypeVariable(), hm.TypeVariable()
env = {
    "pair": hm.Function(var1, hm.Function(var2, hm.TypeOperator("*", (var1, var2)))),
    "true": hm.Bool,
}

def check(expr):
    try:
        return {"ok": True, "type": str(hm.analyse(expr, env))}
    except (hm.InferenceError, hm.ParseError) as e:
        return {"ok": False, "err": type(e).__name__}

# 1. fn x => x x (recursive unification)
r_self = check(hm.Lambda("x", hm.Apply(hm.Identifier("x"), hm.Identifier("x"))))
# 2. fn f => pair (f 3) (f true) (lambda arg is monomorphic -> InferenceError)
r_mono = check(hm.Lambda("f",
            hm.Apply(hm.Apply(hm.Identifier("pair"), hm.Apply(hm.Identifier("f"), hm.Identifier("3"))),
                     hm.Apply(hm.Identifier("f"), hm.Identifier("true")))))
# 3. Undefined identifier -> ParseError
r_undef = check(hm.Identifier("nope"))

print(json.dumps({"self_app": r_self, "mono_lambda": r_mono, "undef": r_undef}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with sub-objects `self_app`, `mono_lambda`, `undef` each having `ok` and `err`/`type`.',
        subtopic="robhm_occurs_and_monomorph",
    ))

    # C-py-03 (bugfix): Fix `occurs_in_type` guard in `rob-smallshire/hindley-milner-python/inference.py`
    _safe_add(train, errors, "w35_c_py_robhm_03", lambda: build_bugfix_row(
        task_id="w35_c_py_robhm_03",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["inference.py"],
        clean_workspace_files=rs_ws("""import sys
import inference as hm

try:
    hm.analyse(hm.Lambda("x", hm.Apply(hm.Identifier("x"), hm.Identifier("x"))), {})
    print("FAIL self-application accepted!", file=sys.stderr)
    sys.exit(1)
except hm.InferenceError:
    pass

t = str(hm.analyse(hm.Apply(hm.Lambda("x", hm.Identifier("x")), hm.Identifier("42")), {}))
if t != "int":
    print(f"FAIL got={t} want=int", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="inference.py",
        bug_old='if occurs_in_type(a, b):\n                raise InferenceError("recursive unification")',
        bug_new='if not occurs_in_type(a, b):\n                raise InferenceError("recursive unification")',
        run_config={"entry": "driver.py"},
        subtopic="robhm_occurs_bugfix",
    ))

    # C-py-04 (bugfix): Fix `Lambda` non-generic tracking in `rob-smallshire/hindley-milner-python/inference.py`
    _safe_add(train, errors, "w35_c_py_robhm_04", lambda: build_bugfix_row(
        task_id="w35_c_py_robhm_04",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["inference.py"],
        clean_workspace_files=rs_ws("""import sys
import inference as hm

v1, v2 = hm.TypeVariable(), hm.TypeVariable()
env = {
    "pair": hm.Function(v1, hm.Function(v2, hm.TypeOperator("*", (v1, v2)))),
    "true": hm.Bool,
}
# Lambda-bound f MUST NOT be generalized (cannot apply f to both int and bool)
bad = hm.Lambda("f",
        hm.Apply(hm.Apply(hm.Identifier("pair"), hm.Apply(hm.Identifier("f"), hm.Identifier("3"))),
                 hm.Apply(hm.Identifier("f"), hm.Identifier("true"))))
try:
    t = hm.analyse(bad, env)
    print(f"FAIL unsound generalization accepted: {t}", file=sys.stderr)
    sys.exit(1)
except hm.InferenceError:
    pass
print("WAVE35_PASS")
"""),
        bug_file="inference.py",
        bug_old="new_env[node.v] = arg_type\n        new_non_generic = non_generic.copy()\n        new_non_generic.add(arg_type)",
        bug_new="new_env[node.v] = arg_type\n        new_non_generic = non_generic.copy()",
        run_config={"entry": "driver.py"},
        subtopic="robhm_nongeneric_bugfix",
    ))

    # --- Train Repo 2: milesbarr/hindley-milner-in-python (Apache-2.0) ---
    repo2 = "milesbarr/hindley-milner-in-python"
    mb_hm = read_repo_file("python", repo2, "hindley_milner.py")

    def mb_ws(driver_py: str) -> dict[str, str]:
        return {"hindley_milner.py": mb_hm, "driver.py": driver_py}

    # C-py-05 (exec): Union-find HM inference for polymorphic `id`, `const` & higher-order `apply`
    _safe_add(train, errors, "w35_c_py_mileshm_01", lambda: build_exec_row(
        task_id="w35_c_py_mileshm_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["hindley_milner.py"],
        workspace_files=mb_ws("""import json
from hindley_milner import infer, collapse

def fmt(t):
    t = collapse(t)
    if t[0] in ("int", "bool"):
        return t[0]
    if t[0] == "lambda":
        return f"({fmt(t[1])} -> {fmt(t[2])})"
    return "any"

# let id = \\x. x in let _ = id 1 in id true
e1 = ["let", "id", ["lambda", "x", ["identifier", "x"]],
      ["let", "_", ["apply", ["identifier", "id"], ["int", 1]],
       ["apply", ["identifier", "id"], ["bool", True]]]]

# (\\f. \\x. f (f x)) (\\y. y) 5
e2 = ["apply", ["apply",
        ["lambda", "f", ["lambda", "x", ["apply", ["identifier", "f"], ["apply", ["identifier", "f"], ["identifier", "x"]]]]],
        ["lambda", "y", ["identifier", "y"]]],
      ["int", 5]]

# (\\x. \\y. x) true 42
e3 = ["apply", ["apply", ["lambda", "x", ["lambda", "y", ["identifier", "x"]]], ["bool", True]], ["int", 42]]

print(json.dumps({"e1": fmt(infer(e1, {})), "e2": fmt(infer(e2, {})), "e3": fmt(infer(e3, {}))}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with type strings `e1`, `e2`, `e3`.',
        subtopic="mileshm_unionfind_infer",
    ))

    # C-py-06 (exec): Type unification mismatch detection & `dup` shared-variable preservation
    _safe_add(train, errors, "w35_c_py_mileshm_02", lambda: build_exec_row(
        task_id="w35_c_py_mileshm_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["hindley_milner.py"],
        workspace_files=mb_ws("""import json
from hindley_milner import infer, dup, unify, collapse

# Shared type variable identity preserved by dup
tv = ["any"]
orig = ["lambda", tv, tv]
cloned = dup(orig, {})
shared_preserved = cloned[1] is cloned[2] and cloned[1] is not tv

# Type mismatch: applying (int -> int) to bool
bad_caught = False
try:
    env = {"inc": ["lambda", ["int"], ["int"]]}
    infer(["apply", ["identifier", "inc"], ["bool", False]], env)
except AssertionError:
    bad_caught = True

# Valid application: inc 10 -> int
ok_res = collapse(infer(["apply", ["identifier", "inc"], ["int", 10]], {"inc": ["lambda", ["int"], ["int"]]}))[0]

print(json.dumps({
    "shared_preserved": shared_preserved,
    "bad_caught": bad_caught,
    "ok_res": ok_res,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with bools `shared_preserved`, `bad_caught` and string `ok_res`.',
        subtopic="mileshm_dup_and_mismatch",
    ))

    # C-py-07 (bugfix): Fix `dup` cycle/sharing memoization in `milesbarr/hindley-milner-in-python/hindley_milner.py`
    _safe_add(train, errors, "w35_c_py_mileshm_03", lambda: build_bugfix_row(
        task_id="w35_c_py_mileshm_03",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["hindley_milner.py"],
        clean_workspace_files=mb_ws("""import sys
from hindley_milner import infer, collapse

# (\\x. x) 42 MUST unify input and return type to ["int"], not ["any"]!
e = ["apply", ["lambda", "x", ["identifier", "x"]], ["int", 42]]
t = collapse(infer(e, {}))
if t != ["int"]:
    print(f"FAIL got={t} want=['int']", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="hindley_milner.py",
        bug_old="if id(typ) in copied:\n        return copied[id(typ)]",
        bug_new="if False and id(typ) in copied:\n        return copied[id(typ)]",
        run_config={"entry": "driver.py"},
        subtopic="mileshm_dup_sharing_bugfix",
    ))

    # C-py-08 (bugfix): Fix `unify` lambda return-type unification in `milesbarr/hindley-milner-in-python/hindley_milner.py`
    _safe_add(train, errors, "w35_c_py_mileshm_04", lambda: build_bugfix_row(
        task_id="w35_c_py_mileshm_04",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["hindley_milner.py"],
        clean_workspace_files=mb_ws("""import sys
from hindley_milner import unify

# Unifying (int -> int) with (int -> bool) MUST fail!
try:
    unify(["lambda", ["int"], ["int"]], ["lambda", ["int"], ["bool"]])
    print("FAIL return type mismatch not caught!", file=sys.stderr)
    sys.exit(1)
except AssertionError:
    pass
print("WAVE35_PASS")
"""),
        bug_file="hindley_milner.py",
        bug_old="unify(type_a[1], type_b[1])\n        unify(type_a[2], type_b[2])",
        bug_new="unify(type_a[1], type_b[1])\n        unify(type_a[1], type_b[1])",
        run_config={"entry": "driver.py"},
        subtopic="mileshm_unify_ret_bugfix",
    ))

    # --- Eval Repo: Tarunpathak001/MINI_LLVM (MIT) — SSA IR Optimization Pipeline ---
    repo_ev = "Tarunpathak001/MINI_LLVM"
    llvm_files = {
        "src/__init__.py": "",
        "src/ir.py": read_repo_file("python", repo_ev, "src/ir.py"),
        "optimizations/__init__.py": "",
        "optimizations/ssa_constfold.py": read_repo_file("python", repo_ev, "optimizations/ssa_constfold.py"),
        "optimizations/ssa_constprop.py": read_repo_file("python", repo_ev, "optimizations/ssa_constprop.py"),
        "optimizations/ssa_dce.py": read_repo_file("python", repo_ev, "optimizations/ssa_dce.py"),
        "optimizations/ssa_phi_simplify.py": read_repo_file("python", repo_ev, "optimizations/ssa_phi_simplify.py"),
        "optimizations/ssa_branch_simplify.py": read_repo_file("python", repo_ev, "optimizations/ssa_branch_simplify.py"),
    }

    def llvm_ws(driver_py: str) -> dict[str, str]:
        ws = dict(llvm_files)
        ws["driver.py"] = driver_py
        return ws

    # C-py-eval-01 (exec): Multi-pass SSA pipeline (ConstFold -> ConstProp -> PhiSimplify -> BranchSimplify -> DCE)
    _safe_add(eval_, errors, "w35_c_py_minillvm_eval_01", lambda: build_exec_row(
        task_id="w35_c_py_minillvm_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=[k for k in sorted(llvm_files.keys()) if not k.endswith("__init__.py")],
        workspace_files=llvm_ws("""import json
from src.ir import IRProgram, Const, BinaryOp, Mov, Phi, Branch, Label, Print
from optimizations.ssa_constfold import SSAConstFold
from optimizations.ssa_constprop import SSAConstProp
from optimizations.ssa_phi_simplify import SSAPhiSimplify
from optimizations.ssa_branch_simplify import SSABranchSimplify
from optimizations.ssa_dce import SSADCE

prog = IRProgram([
    Const("t0", 12),
    Const("t1", 30),
    BinaryOp("add", "t2", "t0", "t1"),     # folds to 42
    Const("dead0", 999),
    BinaryOp("sub", "dead1", "dead0", "t0"),  # dead!
    Phi("p0", [("L1", "t2"), ("L2", "t2")]),  # simplifies to Mov("p0", "t2")
    BinaryOp("lt", "cond", "t0", "t1"),    # folds to True
    Branch("cond", "L_then", "L_else"),    # simplifies to Jump("L_then")
    Label("L_then"),
    Print("p0"),
])
n0 = len(prog.instructions)
p = SSAConstFold().run(prog)
p = SSAPhiSimplify().run(p)
p = SSAConstProp().run(p)
p = SSABranchSimplify().run(p)
p = SSADCE().run(p)

ops = [type(i).__name__ for i in p.instructions]
final_consts = {i.target: i.value for i in p.instructions if isinstance(i, Const)}
print(json.dumps({
    "before_count": n0,
    "after_count": len(p.instructions),
    "ops": ops,
    "final_consts": final_consts,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with ints `before_count`, `after_count`, string list `ops`, and dict `final_consts`.',
        subtopic="minillvm_ssa_opt_pipeline",
    ))

    # C-py-eval-02 (bugfix): Fix `SSAConstFold` subtraction operator in `optimizations/ssa_constfold.py`
    _safe_add(eval_, errors, "w35_c_py_minillvm_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_py_minillvm_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=[k for k in sorted(llvm_files.keys()) if not k.endswith("__init__.py")],
        clean_workspace_files=llvm_ws("""import sys
from src.ir import IRProgram, Const, BinaryOp, Print
from optimizations.ssa_constfold import SSAConstFold

prog = IRProgram([
    Const("a", 50),
    Const("b", 17),
    BinaryOp("sub", "c", "a", "b"),
    Print("c"),
])
opt = SSAConstFold().run(prog)
c_instr = [i for i in opt.instructions if getattr(i, "target", None) == "c"][0]
if not isinstance(c_instr, Const) or c_instr.value != 33:
    print(f"FAIL got={c_instr!r} want Const('c', 33)", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="optimizations/ssa_constfold.py",
        bug_old="elif instr.op == 'sub':\n                        val = a - b",
        bug_new="elif instr.op == 'sub':\n                        val = b - a",
        run_config={"entry": "driver.py"},
        subtopic="minillvm_constfold_sub_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (8 train + 2 eval):
#   Train 1: domdomegg/hindley-milner-typescript-minimal (MIT)
#   Train 2: glibmiklushys/lumenlang (MIT)
#   Eval:    kawmra/typist-json (MIT)
# ===========================================================================

def _build_ts_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: domdomegg/hindley-milner-typescript-minimal (MIT) ---
    repo1 = "domdomegg/hindley-milner-typescript-minimal"
    dm_files = {
        "models.ts": read_repo_file("typescript", repo1, "models.ts"),
        "helper.ts": read_repo_file("typescript", repo1, "helper.ts"),
        "w.ts": read_repo_file("typescript", repo1, "w.ts"),
        "m.ts": read_repo_file("typescript", repo1, "m.ts"),
    }

    def dm_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(dm_files)
        ws["driver.ts"] = driver_ts
        return ws

    # C-ts-01 (exec): Compare Algorithm W vs Algorithm M on polymorphic `let` & function application
    _safe_add(train, errors, "w35_c_ts_domhm_01", lambda: build_exec_row(
        task_id="w35_c_ts_domhm_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(dm_files.keys()),
        workspace_files=dm_ws("""import { Context, Expression, MonoType, PolyType, makeContext } from "./models";
import { newTypeVar } from "./helper";
import { W } from "./w";
import { M } from "./m";

function fmt(t: PolyType): string {
  if (t.type === "ty-var") return t.a;
  if (t.type === "ty-quantifier") return `forall ${t.a}. ${fmt(t.sigma)}`;
  if (t.C === "->") return `(${fmt(t.mus[0])} -> ${fmt(t.mus[1])})`;
  return t.mus.length ? `${t.C}<${t.mus.map(fmt).join(",")}>` : t.C;
}

const tInt: MonoType = { type: "ty-app", C: "Int", mus: [] };
const tBool: MonoType = { type: "ty-app", C: "Bool", mus: [] };
const ctx: Context = makeContext({
  "1": tInt,
  "true": tBool,
  "cons": {
    type: "ty-quantifier", a: "a",
    sigma: {
      type: "ty-app", C: "->", mus: [
        { type: "ty-var", a: "a" },
        { type: "ty-app", C: "->", mus: [
          { type: "ty-app", C: "List", mus: [{ type: "ty-var", a: "a" }] },
          { type: "ty-app", C: "List", mus: [{ type: "ty-var", a: "a" }] },
        ] },
      ],
    },
  },
  "nil": {
    type: "ty-quantifier", a: "a",
    sigma: { type: "ty-app", C: "List", mus: [{ type: "ty-var", a: "a" }] },
  },
});

// let id = \\x. x in cons (id 1) nil
const expr: Expression = {
  type: "let",
  x: "id",
  e1: { type: "abs", x: "x", e: { type: "var", x: "x" } },
  e2: {
    type: "app",
    e1: {
      type: "app",
      e1: { type: "var", x: "cons" },
      e2: { type: "app", e1: { type: "var", x: "id" }, e2: { type: "var", x: "1" } },
    },
    e2: { type: "var", x: "nil" },
  },
};

const [, tw] = W(ctx, expr);
const tv = newTypeVar();
const sm = M(ctx, expr, tv);
const tm = sm(tv);

console.log(JSON.stringify({
  w_type: fmt(tw),
  m_type: fmt(tm),
  agree: fmt(tw) === fmt(tm),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with strings `w_type`, `m_type` and bool `agree`.',
        subtopic="domhm_algw_vs_algm",
    ))

    # C-ts-02 (exec): Direct unification, occurs-check failure & arity/constructor mismatch rejection
    _safe_add(train, errors, "w35_c_ts_domhm_02", lambda: build_exec_row(
        task_id="w35_c_ts_domhm_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(dm_files.keys()),
        workspace_files=dm_ws("""import { MonoType, PolyType } from "./models";
import { unify } from "./helper";

function fmt(t: PolyType): string {
  if (t.type === "ty-var") return t.a;
  if (t.type === "ty-quantifier") return `forall ${t.a}. ${fmt(t.sigma)}`;
  if (t.C === "->") return `(${fmt(t.mus[0])} -> ${fmt(t.mus[1])})`;
  return t.mus.length ? `${t.C}<${t.mus.map(fmt).join(",")}>` : t.C;
}

const a: MonoType = { type: "ty-var", a: "a" };
const b: MonoType = { type: "ty-var", a: "b" };
const tInt: MonoType = { type: "ty-app", C: "Int", mus: [] };
const tBool: MonoType = { type: "ty-app", C: "Bool", mus: [] };

const s = unify(
  { type: "ty-app", C: "->", mus: [a, { type: "ty-app", C: "List", mus: [b] }] },
  { type: "ty-app", C: "->", mus: [tInt, { type: "ty-app", C: "List", mus: [a] }] },
);

let infErr = false;
try {
  unify(a, { type: "ty-app", C: "List", mus: [a] });
} catch { infErr = true; }

let clashErr = false;
try {
  unify(tInt, tBool);
} catch { clashErr = true; }

console.log(JSON.stringify({
  a_res: fmt(s(a)),
  b_res: fmt(s(b)),
  inf_rejected: infErr,
  clash_rejected: clashErr,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with strings `a_res`, `b_res` and bools `inf_rejected`, `clash_rejected`.',
        subtopic="domhm_unify_and_errors",
    ))

    # C-ts-03 (bugfix): Fix occurs-check guard in `domdomegg/hindley-milner-typescript-minimal/helper.ts`
    _safe_add(train, errors, "w35_c_ts_domhm_03", lambda: build_bugfix_row(
        task_id="w35_c_ts_domhm_03",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(dm_files.keys()),
        clean_workspace_files=dm_ws("""import { MonoType } from "./models";
import { unify } from "./helper";

const a: MonoType = { type: "ty-var", a: "a" };
let rejected = false;
try {
  unify(a, { type: "ty-app", C: "->", mus: [a, a] });
} catch { rejected = true; }
if (!rejected) {
  console.error("FAIL infinite type accepted");
  process.exit(1);
}
const s = unify(a, { type: "ty-app", C: "Int", mus: [] });
if (s(a).type !== "ty-app") {
  console.error("FAIL valid unify failed");
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="helper.ts",
        bug_old="if (contains(type2, type1)) throw new Error('Infinite type detected')",
        bug_new="if (!contains(type2, type1)) throw new Error('Infinite type detected')",
        run_config={"entry": "driver.ts"},
        subtopic="domhm_occurs_bugfix",
    ))

    # C-ts-04 (bugfix): Fix `freeVars` bound-variable filtering in `domdomegg/hindley-milner-typescript-minimal/helper.ts`
    _safe_add(train, errors, "w35_c_ts_domhm_04", lambda: build_bugfix_row(
        task_id="w35_c_ts_domhm_04",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(dm_files.keys()),
        clean_workspace_files=dm_ws("""import { Context, MonoType, makeContext } from "./models";
import { generalise } from "./helper";

// In context { f: forall a. a -> a }, `a` is BOUND in ctx, so generalising `a -> a`
// MUST still quantify `a` (resulting in a ty-quantifier, not an unquantified MonoType)!
const ctx: Context = makeContext({
  f: {
    type: "ty-quantifier",
    a: "a",
    sigma: { type: "ty-app", C: "->", mus: [{ type: "ty-var", a: "a" }, { type: "ty-var", a: "a" }] },
  },
});
const ty: MonoType = { type: "ty-app", C: "->", mus: [{ type: "ty-var", a: "a" }, { type: "ty-var", a: "a" }] };
const gen = generalise(ctx, ty);
if (gen.type !== "ty-quantifier" || gen.a !== "a") {
  console.error("FAIL got=" + JSON.stringify(gen));
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="helper.ts",
        bug_old="return freeVars(value.sigma).filter(v => v !== value.a)",
        bug_new="return freeVars(value.sigma).filter(v => v === value.a)",
        run_config={"entry": "driver.ts"},
        subtopic="domhm_freevars_bound_bugfix",
    ))

    # --- Train Repo 2: glibmiklushys/lumenlang (MIT) ---
    repo2 = "glibmiklushys/lumenlang"
    lm_files = {
        "src/ast.ts": read_repo_file("typescript", repo2, "src/ast.ts"),
        "src/lexer.ts": read_repo_file("typescript", repo2, "src/lexer.ts"),
        "src/parser.ts": read_repo_file("typescript", repo2, "src/parser.ts"),
        "src/infer.ts": read_repo_file("typescript", repo2, "src/infer.ts"),
    }

    def lm_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(lm_files)
        ws["driver.ts"] = driver_ts
        return ws

    # C-ts-05 (exec): Parse & Hindley-Milner type-infer recursive functions, polymorphic identity & conditionals
    _safe_add(train, errors, "w35_c_ts_lumen_01", lambda: build_exec_row(
        task_id="w35_c_ts_lumen_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lm_files.keys()),
        workspace_files=lm_ws("""import { parse } from "./src/parser.js";
import { Inferencer, formatType } from "./src/infer.js";

const src = `
fn id(x) = x
fn add(a, b) = a + b
fn fact(n) = if n == 0 then 1 else n * fact(n - 1)
let r1 = id(42)
let r2 = id("hello")
let r3 = fact(5) + add(1, 2)
`;
const prog = parse(src);
const inf = new Inferencer();
inf.inferProgram(prog);
const out: Record<string, string> = {};
for (const [k, v] of inf.env.entries()) {
  if (["id", "add", "fact", "r1", "r2", "r3"].includes(k)) {
    out[k] = formatType(v.type);
  }
}
console.log(JSON.stringify(out));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object mapping `id`, `add`, `fact`, `r1`, `r2`, `r3` to inferred type strings.',
        subtopic="lumen_hm_parse_and_infer",
    ))

    # C-ts-06 (exec): Type error detection for branch mismatch, non-bool condition & wrong arity
    _safe_add(train, errors, "w35_c_ts_lumen_02", lambda: build_exec_row(
        task_id="w35_c_ts_lumen_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lm_files.keys()),
        workspace_files=lm_ws("""import { parse } from "./src/parser.js";
import { inferProgram } from "./src/infer.js";

function fails(src: string): boolean {
  try {
    inferProgram(parse(src));
    return false;
  } catch {
    return true;
  }
}

console.log(JSON.stringify({
  branch_mismatch: fails('let x = if true then 1 else "no"'),
  int_condition: fails('let x = if 42 then 1 else 2'),
  arity_mismatch: fails('fn f(a, b) = a + b\\nlet x = f(1)'),
  valid_concat: !fails('let s = "hi" + "!"'),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with bools `branch_mismatch`, `int_condition`, `arity_mismatch`, `valid_concat`.',
        subtopic="lumen_type_error_checks",
    ))

    # C-ts-07 (bugfix): Fix `If` branch type unification in `glibmiklushys/lumenlang/src/infer.ts`
    _safe_add(train, errors, "w35_c_ts_lumen_03", lambda: build_bugfix_row(
        task_id="w35_c_ts_lumen_03",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lm_files.keys()),
        clean_workspace_files=lm_ws("""import { parse } from "./src/parser.js";
import { inferProgram } from "./src/infer.js";

let rejected = false;
try {
  inferProgram(parse('let x = if true then 1 else "bad"'));
} catch { rejected = true; }
if (!rejected) {
  console.error("FAIL mismatched if branches accepted");
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/infer.ts",
        bug_old='        this.unify(\n          thenType,\n          elseType,\n          expr.loc,\n          "If branches must have the same type",\n        );',
        bug_new='        this.unify(\n          thenType,\n          thenType,\n          expr.loc,\n          "If branches must have the same type",\n        );',
        run_config={"entry": "driver.ts"},
        subtopic="lumen_if_branch_bugfix",
    ))

    # C-ts-08 (bugfix): Fix `Unary '-'` operand type check in `glibmiklushys/lumenlang/src/infer.ts`
    _safe_add(train, errors, "w35_c_ts_lumen_04", lambda: build_bugfix_row(
        task_id="w35_c_ts_lumen_04",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=sorted(lm_files.keys()),
        clean_workspace_files=lm_ws("""import { parse } from "./src/parser.js";
import { inferProgram } from "./src/infer.js";

inferProgram(parse("let a = -7"));
let rejected = false;
try {
  inferProgram(parse("let b = -true"));
} catch { rejected = true; }
if (!rejected) {
  console.error("FAIL unary minus on Bool accepted");
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/infer.ts",
        bug_old='this.unify(t, TInt, expr.loc, "Unary \'-\' expects Int");',
        bug_new='this.unify(t, TBool, expr.loc, "Unary \'-\' expects Int");',
        run_config={"entry": "driver.ts"},
        subtopic="lumen_unary_minus_bugfix",
    ))

    # --- Eval Repo: kawmra/typist-json (MIT) — Structural JSON Runtime Schema Checker ---
    repo_ev = "kawmra/typist-json"
    tj_files = {
        "src/types.ts": read_repo_file("typescript", repo_ev, "src/types.ts"),
        "src/checker.ts": read_repo_file("typescript", repo_ev, "src/checker.ts"),
    }

    def tj_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(tj_files)
        ws["driver.ts"] = driver_ts
        return ws

    # C-ts-eval-01 (exec): Recursive lazy schema, optional/nullable fields, tagged union & array checks
    _safe_add(eval_, errors, "w35_c_ts_typist_eval_01", lambda: build_exec_row(
        task_id="w35_c_ts_typist_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=sorted(tj_files.keys()),
        workspace_files=tj_ws("""import * as t from "./src/checker";

const nodeSchema: any = t.object({
  kind: t.any([t.literal("leaf"), t.literal("branch")]),
  val: t.nullable(t.number),
  "note?": t.string,
  "children?": () => t.array(nodeSchema),
});

const okLeaf = { kind: "leaf", val: 42 };
const okTree = { kind: "branch", val: null, note: "root", children: [okLeaf] };
const badKind = { kind: "other", val: 1 };
const badChild = { kind: "branch", val: 0, children: [{ kind: "leaf", val: "not-num" }] };

console.log(JSON.stringify({
  ok_leaf: nodeSchema.check(okLeaf),
  ok_tree: nodeSchema.check(okTree),
  bad_kind: nodeSchema.check(badKind),
  bad_child: nodeSchema.check(badChild),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with bools `ok_leaf`, `ok_tree`, `bad_kind`, `bad_child`.',
        subtopic="typist_recursive_json_schema",
    ))

    # C-ts-eval-02 (bugfix): Fix `array` element validation (`every` vs `some`) in `kawmra/typist-json/src/checker.ts`
    _safe_add(eval_, errors, "w35_c_ts_typist_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_ts_typist_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=sorted(tj_files.keys()),
        clean_workspace_files=tj_ws("""import * as t from "./src/checker";

const numArr = t.array(t.number);
if (!numArr.check([1, 2, 3]) || numArr.check([1, "bad", 3])) {
  console.error("FAIL array check broken");
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/checker.ts",
        bug_old="return Array.isArray(value) && value.every(it => checker.check(it));",
        bug_new="return Array.isArray(value) && value.some(it => checker.check(it));",
        run_config={"entry": "driver.ts"},
        subtopic="typist_array_every_bugfix",
    ))


# ===========================================================================
# RUST (8 train + 2 eval):
#   Train 1: adriannoes/compiler-mini-rust (MIT) — Static name resolver, typechecker & definite-return analyzer
#   Train 2: BookOwl/type-inference (Unlicense) — Hindley-Milner polymorphic type inference
#   Eval:    tendstofortytwo/lambda (MIT) — Untyped lambda-calculus parser & lazy normal-order reducer
# ===========================================================================

def _build_rust_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: adriannoes/compiler-mini-rust (MIT) ---
    repo1 = "adriannoes/compiler-mini-rust"
    cmr_files = {
        "src/lib.rs": (
            "pub mod ast;\n"
            "pub mod resolver;\n"
            "mod token;\n"
            "mod type_checker;\n"
            "pub use resolver::{AnalysisError, Resolution, resolve_names};\n"
            "pub use token::{Position, Token, TokenKind};\n"
            "pub use type_checker::{Type, TypeAnalysis, check_types};\n"
        ),
        "src/token.rs": read_repo_file("rust", repo1, "src/token.rs"),
        "src/ast.rs": read_repo_file("rust", repo1, "src/ast.rs"),
        "src/ast/display.rs": "",
        "src/ast/node.rs": read_repo_file("rust", repo1, "src/ast/node.rs"),
        "src/resolver.rs": read_repo_file("rust", repo1, "src/resolver.rs"),
        "src/type_checker.rs": read_repo_file("rust", repo1, "src/type_checker.rs"),
    }
    cmr_run = {
        "entry": "src/main.rs",
        "rust_edition": "2024",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "minic_tc",
        "rust_lib_edition": "2024",
    }

    def cmr_ws(main_rs: str) -> dict[str, str]:
        ws = dict(cmr_files)
        ws["src/main.rs"] = main_rs
        return ws

    cmr_oss = [
        "src/token.rs", "src/ast.rs",
        "src/ast/node.rs", "src/resolver.rs", "src/type_checker.rs",
    ]

    # C-rs-01 (exec): Static typecheck & definite-return analysis over multi-function AST with arrays
    _safe_add(train, errors, "w35_c_rs_minictc_01", lambda: build_exec_row(
        task_id="w35_c_rs_minictc_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=cmr_oss,
        workspace_files=cmr_ws("""extern crate minic_tc;
use minic_tc::ast::*;
use minic_tc::{Position, TokenKind, check_types};

fn pos(line: usize, col: usize) -> Position { Position { line, column: col } }
fn ty(k: TokenKind, line: usize) -> TypeSyntax { TypeSyntax { keyword: k, position: pos(line, 1) } }

fn main() {
    // int clamp(int x) { int buf[4]; if (x > 0) { return x; } else { return 0; } }
    let cmp_expr = Expr::new(pos(2, 8), ExprKind::Binary {
        left: Box::new(Expr::new(pos(2, 8), ExprKind::Name("x".into()))),
        op: TokenKind::Greater,
        right: Box::new(Expr::new(pos(2, 12), ExprKind::Integer("0".into()))),
    });
    let cmp_id = cmp_expr.id();
    let arr_name = Name::new("buf".into(), pos(1, 20));
    let prog = Program {
        functions: vec![Function {
            name: Name::new("clamp".into(), pos(1, 5)),
            return_type: ty(TokenKind::Int, 1),
            parameters: vec![Parameter { name: Name::new("x".into(), pos(1, 15)), ty: ty(TokenKind::Int, 1) }],
            body: Block {
                position: pos(1, 18),
                statements: vec![
                    Stmt::Variable {
                        name: arr_name,
                        ty: ty(TokenKind::Int, 1),
                        initializer: None,
                        extent: Some(ArrayExtent { digits: "4".into(), position: pos(1, 24) }),
                    },
                    Stmt::If {
                        position: pos(2, 4),
                        condition: cmp_expr,
                        then_branch: Box::new(Stmt::Return {
                            position: pos(2, 18),
                            value: Some(Expr::new(pos(2, 25), ExprKind::Name("x".into()))),
                        }),
                        else_branch: Some(Box::new(Stmt::Return {
                            position: pos(3, 10),
                            value: Some(Expr::new(pos(3, 17), ExprKind::Integer("0".into()))),
                        })),
                    },
                ],
            },
        }],
    };
    let analysis = check_types(&prog).unwrap();
    let cmp_ty = format!("{}", analysis.type_of(cmp_id).unwrap());
    let bindings = analysis.resolution.bindings().len();
    println!(r#"{{"ok":true,"cmp_type":"{}","bindings":{}}}"#, cmp_ty, bindings);
}
"""),
        run_config=cmr_run,
        schema_description='JSON object with bool `ok`, string `cmp_type`, and int `bindings`.',
        subtopic="minictc_definite_return_and_arrays",
    ))

    # C-rs-02 (exec): Reject missing return path, void variable & arity mismatch in static analyzer
    _safe_add(train, errors, "w35_c_rs_minictc_02", lambda: build_exec_row(
        task_id="w35_c_rs_minictc_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=cmr_oss,
        workspace_files=cmr_ws("""extern crate minic_tc;
use minic_tc::ast::*;
use minic_tc::{Position, TokenKind, check_types};

fn pos(line: usize) -> Position { Position { line, column: 1 } }
fn ty(k: TokenKind) -> TypeSyntax { TypeSyntax { keyword: k, position: pos(1) } }

fn main() {
    // 1. Non-void function missing else return path -> error
    let p_noret = Program {
        functions: vec![Function {
            name: Name::new("f".into(), pos(1)),
            return_type: ty(TokenKind::Int),
            parameters: vec![],
            body: Block {
                position: pos(1),
                statements: vec![Stmt::If {
                    position: pos(2),
                    condition: Expr::new(pos(2), ExprKind::Boolean(true)),
                    then_branch: Box::new(Stmt::Return {
                        position: pos(2),
                        value: Some(Expr::new(pos(2), ExprKind::Integer("1".into()))),
                    }),
                    else_branch: None,
                }],
            },
        }],
    };
    // 2. Variable declared with type void -> error
    let p_void = Program {
        functions: vec![Function {
            name: Name::new("g".into(), pos(1)),
            return_type: ty(TokenKind::Void),
            parameters: vec![],
            body: Block {
                position: pos(1),
                statements: vec![Stmt::Variable {
                    name: Name::new("bad".into(), pos(2)),
                    ty: ty(TokenKind::Void),
                    initializer: None,
                    extent: None,
                }],
            },
        }],
    };
    // 3. Valid void function with empty body -> ok
    let p_ok = Program {
        functions: vec![Function {
            name: Name::new("noop".into(), pos(1)),
            return_type: ty(TokenKind::Void),
            parameters: vec![],
            body: Block { position: pos(1), statements: vec![] },
        }],
    };
    println!(
        r#"{{"noret_err":{},"void_var_err":{},"ok_void":{}}}"#,
        check_types(&p_noret).is_err(),
        check_types(&p_void).is_err(),
        check_types(&p_ok).is_ok()
    );
}
"""),
        run_config=cmr_run,
        schema_description='JSON object with bools `noret_err`, `void_var_err`, `ok_void`.',
        subtopic="minictc_static_errors",
    ))

    # C-rs-03 (bugfix): Fix definite-return check in `adriannoes/compiler-mini-rust/src/type_checker.rs`
    _safe_add(train, errors, "w35_c_rs_minictc_03", lambda: build_bugfix_row(
        task_id="w35_c_rs_minictc_03",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=cmr_oss,
        clean_workspace_files=cmr_ws("""extern crate minic_tc;
use minic_tc::ast::*;
use minic_tc::{Position, TokenKind, check_types};

fn pos(line: usize) -> Position { Position { line, column: 1 } }
fn ty(k: TokenKind) -> TypeSyntax { TypeSyntax { keyword: k, position: pos(1) } }

fn main() {
    let missing_ret = Program {
        functions: vec![Function {
            name: Name::new("f".into(), pos(1)),
            return_type: ty(TokenKind::Int),
            parameters: vec![],
            body: Block { position: pos(1), statements: vec![] },
        }],
    };
    if check_types(&missing_ret).is_ok() {
        eprintln!("FAIL non-void function without return accepted");
        std::process::exit(1);
    }
    let has_ret = Program {
        functions: vec![Function {
            name: Name::new("g".into(), pos(1)),
            return_type: ty(TokenKind::Int),
            parameters: vec![],
            body: Block {
                position: pos(1),
                statements: vec![Stmt::Return {
                    position: pos(2),
                    value: Some(Expr::new(pos(2), ExprKind::Integer("7".into()))),
                }],
            },
        }],
    };
    if check_types(&has_ret).is_err() {
        eprintln!("FAIL valid returning function rejected");
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/type_checker.rs",
        bug_old="if signature.result != Type::Void && !returns {",
        bug_new="if signature.result == Type::Void && !returns {",
        run_config=cmr_run,
        subtopic="minictc_def_return_bugfix",
    ))

    # C-rs-04 (bugfix): Fix `Type::require` equality check in `adriannoes/compiler-mini-rust/src/type_checker.rs`
    _safe_add(train, errors, "w35_c_rs_minictc_04", lambda: build_bugfix_row(
        task_id="w35_c_rs_minictc_04",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=cmr_oss,
        clean_workspace_files=cmr_ws("""extern crate minic_tc;
use minic_tc::ast::*;
use minic_tc::{Position, TokenKind, check_types};

fn pos(line: usize) -> Position { Position { line, column: 1 } }
fn ty(k: TokenKind) -> TypeSyntax { TypeSyntax { keyword: k, position: pos(1) } }

fn main() {
    let bad = Program {
        functions: vec![Function {
            name: Name::new("f".into(), pos(1)),
            return_type: ty(TokenKind::Int),
            parameters: vec![],
            body: Block {
                position: pos(1),
                statements: vec![Stmt::Return {
                    position: pos(2),
                    value: Some(Expr::new(pos(2), ExprKind::Boolean(true))),
                }],
            },
        }],
    };
    if check_types(&bad).is_ok() {
        eprintln!("FAIL bool returned from int function accepted");
        std::process::exit(1);
    }
    let ok = Program {
        functions: vec![Function {
            name: Name::new("g".into(), pos(1)),
            return_type: ty(TokenKind::Bool),
            parameters: vec![],
            body: Block {
                position: pos(1),
                statements: vec![Stmt::Return {
                    position: pos(2),
                    value: Some(Expr::new(pos(2), ExprKind::Boolean(false))),
                }],
            },
        }],
    };
    if check_types(&ok).is_err() {
        eprintln!("FAIL valid bool function rejected");
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/type_checker.rs",
        bug_old="fn require(self, expected: Self, position: Position) -> Result<(), AnalysisError> {\n        if self == expected {",
        bug_new="fn require(self, expected: Self, position: Position) -> Result<(), AnalysisError> {\n        if self != expected {",
        run_config=cmr_run,
        subtopic="minictc_require_bugfix",
    ))

    # --- Train Repo 2: BookOwl/type-inference (Unlicense) — HM Polymorphic Type Inference ---
    repo2 = "BookOwl/type-inference"
    bo_files = {
        "src/lib.rs": "pub mod ast;\npub mod infer;\n",
        "src/ast.rs": read_repo_file("rust", repo2, "src/ast.rs"),
        "src/infer.rs": read_repo_file("rust", repo2, "src/infer.rs"),
    }
    bo_run = {
        "entry": "src/main.rs",
        "rust_edition": "2015",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "bookowl_hm",
        "rust_lib_edition": "2015",
    }

    def bo_ws(main_rs: str) -> dict[str, str]:
        ws = dict(bo_files)
        ws["src/main.rs"] = main_rs
        return ws

    # C-rs-05 (exec): Infer polymorphic `let`, `letrec` recursion & builtin List primitives
    _safe_add(train, errors, "w35_c_rs_bookowl_01", lambda: build_exec_row(
        task_id="w35_c_rs_bookowl_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/ast.rs", "src/infer.rs"],
        workspace_files=bo_ws("""extern crate bookowl_hm;
use bookowl_hm::ast::{Expr, Op};
use bookowl_hm::infer::{top_level_env, type_of, VarGenerator};

fn main() {
    let mut vg = VarGenerator::new();
    let env = top_level_env(&mut vg);

    // let id = fun x -> x in if (id true) then (id 10) else 20
    let e1 = Expr::Let(
        "id".into(),
        Box::new(Expr::Fun("x".into(), Box::new(Expr::Var("x".into())))),
        Box::new(Expr::If(
            Box::new(Expr::App(Box::new(Expr::Var("id".into())), Box::new(Expr::Bool(true)))),
            Box::new(Expr::App(Box::new(Expr::Var("id".into())), Box::new(Expr::Num(10)))),
            Box::new(Expr::Num(20)),
        )),
    );
    // pair 1 nil : List int
    let e2 = Expr::App(
        Box::new(Expr::App(Box::new(Expr::Var("pair".into())), Box::new(Expr::Num(1)))),
        Box::new(Expr::Var("nil".into())),
    );
    // fun x -> x + 1 : int -> int
    let e3 = Expr::Fun(
        "x".into(),
        Box::new(Expr::BinOp(Box::new(Expr::Var("x".into())), Op::Add, Box::new(Expr::Num(1)))),
    );
    let t1 = format!("{}", type_of(&e1, &env, &mut vg).unwrap());
    let t2 = format!("{}", type_of(&e2, &env, &mut vg).unwrap());
    let t3 = format!("{}", type_of(&e3, &env, &mut vg).unwrap());
    println!(r#"{{"let_poly":"{}","list_int":"{}","inc_fn":"{}"}}"#, t1, t2, t3);
}
"""),
        run_config=bo_run,
        schema_description='JSON object with type strings `let_poly`, `list_int`, `inc_fn`.',
        subtopic="bookowl_hm_list_and_poly",
    ))

    # C-rs-06 (exec): Occurs-check rejection, undefined name error & polymorphic equality operator
    _safe_add(train, errors, "w35_c_rs_bookowl_02", lambda: build_exec_row(
        task_id="w35_c_rs_bookowl_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/ast.rs", "src/infer.rs"],
        workspace_files=bo_ws("""extern crate bookowl_hm;
use bookowl_hm::ast::{Expr, Op};
use bookowl_hm::infer::{top_level_env, type_of, VarGenerator};

fn main() {
    let mut vg = VarGenerator::new();
    let env = top_level_env(&mut vg);

    // Self-application: fun x -> x x -> TypeError
    let self_app = Expr::Fun("x".into(), Box::new(Expr::App(Box::new(Expr::Var("x".into())), Box::new(Expr::Var("x".into())))));
    // Mismatched equality: 1 = true -> TypeError
    let bad_eq = Expr::BinOp(Box::new(Expr::Num(1)), Op::Equal, Box::new(Expr::Bool(true)));
    // Valid equality: true = false -> bool
    let ok_eq = Expr::BinOp(Box::new(Expr::Bool(true)), Op::Equal, Box::new(Expr::Bool(false)));
    // Undefined var -> UndefinedName
    let undef = Expr::Var("missing_var".into());

    println!(
        r#"{{"self_err":{},"bad_eq_err":{},"ok_eq":"{}","undef_err":{}}}"#,
        type_of(&self_app, &env, &mut vg).is_err(),
        type_of(&bad_eq, &env, &mut vg).is_err(),
        type_of(&ok_eq, &env, &mut vg).unwrap(),
        type_of(&undef, &env, &mut vg).is_err(),
    );
}
"""),
        run_config=bo_run,
        schema_description='JSON object with bools `self_err`, `bad_eq_err`, `undef_err` and string `ok_eq`.',
        subtopic="bookowl_hm_occurs_and_eq",
    ))

    # C-rs-07 (bugfix): Fix `mgu` occurs-check guard in `BookOwl/type-inference/src/infer.rs`
    _safe_add(train, errors, "w35_c_rs_bookowl_03", lambda: build_bugfix_row(
        task_id="w35_c_rs_bookowl_03",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/ast.rs", "src/infer.rs"],
        clean_workspace_files=bo_ws("""extern crate bookowl_hm;
use bookowl_hm::ast::Expr;
use bookowl_hm::infer::{top_level_env, type_of, VarGenerator};

fn main() {
    let mut vg = VarGenerator::new();
    let env = top_level_env(&mut vg);
    let self_app = Expr::Fun("x".into(), Box::new(Expr::App(Box::new(Expr::Var("x".into())), Box::new(Expr::Var("x".into())))));
    if type_of(&self_app, &env, &mut vg).is_ok() {
        eprintln!("FAIL self-application accepted");
        std::process::exit(1);
    }
    let ok_id = Expr::App(
        Box::new(Expr::Fun("x".into(), Box::new(Expr::Var("x".into())))),
        Box::new(Expr::Num(9)),
    );
    if format!("{}", type_of(&ok_id, &env, &mut vg).unwrap()) != "int" {
        eprintln!("FAIL id 9 not int");
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/infer.rs",
        bug_old="(Var(a), _) if !r.type_vars().contains(&a) => Ok(s.extend(Var(a), u.clone())),",
        bug_new="(Var(a), _) if r.type_vars().contains(&a) => Ok(s.extend(Var(a), u.clone())),",
        run_config=bo_run,
        subtopic="bookowl_occurs_bugfix",
    ))

    # C-rs-08 (bugfix): Fix `Op::And | Op::Or` expected type in `BookOwl/type-inference/src/infer.rs`
    _safe_add(train, errors, "w35_c_rs_bookowl_04", lambda: build_bugfix_row(
        task_id="w35_c_rs_bookowl_04",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/ast.rs", "src/infer.rs"],
        clean_workspace_files=bo_ws("""extern crate bookowl_hm;
use bookowl_hm::ast::{Expr, Op};
use bookowl_hm::infer::{top_level_env, type_of, VarGenerator};

fn main() {
    let mut vg = VarGenerator::new();
    let env = top_level_env(&mut vg);
    let ok = Expr::BinOp(Box::new(Expr::Bool(true)), Op::And, Box::new(Expr::Bool(false)));
    if format!("{}", type_of(&ok, &env, &mut vg).unwrap()) != "bool" {
        eprintln!("FAIL bool && bool failed");
        std::process::exit(1);
    }
    let bad = Expr::BinOp(Box::new(Expr::Num(1)), Op::And, Box::new(Expr::Num(2)));
    if type_of(&bad, &env, &mut vg).is_ok() {
        eprintln!("FAIL int && int accepted");
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/infer.rs",
        bug_old="Op::And | Op::Or => (bool_type(), bool_type(), bool_type()),",
        bug_new="Op::And | Op::Or => (int_type(), bool_type(), int_type()),",
        run_config=bo_run,
        subtopic="bookowl_logic_op_bugfix",
    ))

    # --- Eval Repo: tendstofortytwo/lambda (MIT) — Untyped Lambda-Calculus Parser & Lazy Reducer ---
    repo_ev = "tendstofortytwo/lambda"
    tl_rs = read_repo_file("rust", repo_ev, "src/main.rs")

    # C-rs-eval-01 (exec): Execute lambda definitions (TRUE/FALSE/AND/SUCC/CHURCH) via lazy reducer
    _safe_add(eval_, errors, "w35_c_rs_tlambda_eval_01", lambda: build_exec_row(
        task_id="w35_c_rs_tlambda_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/main.rs"],
        workspace_files={"src/main.rs": tl_rs},
        run_config={
            "entry": "src/main.rs",
            "rust_edition": "2018",
            "stdin": (
                "T = \\x.\\y.x\n"
                "F = \\x.\\y.y\n"
                "AND = \\p.\\q.p q p\n"
                "AND T F\n"
                "AND T T\n"
                "exit\n"
            ),
        },
        expected_builder=lambda res: {
            "lines": [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()],
        },
        schema_description='JSON object with `lines` (list of non-empty stdout lines from the lambda reducer).',
        subtopic="tlambda_church_booleans",
    ))

    # C-rs-eval-02 (bugfix): Fix shadowed-binder substitution in `tendstofortytwo/lambda/src/main.rs`
    _safe_add(eval_, errors, "w35_c_rs_tlambda_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_rs_tlambda_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/main.rs"],
        clean_workspace_files={"src/main.rs": tl_rs},
        bug_file="src/main.rs",
        bug_old="if v == var {\n                Expr::Abs(v, body)",
        bug_new="if v != var {\n                Expr::Abs(v, body)",
        run_config={
            "entry": "src/main.rs",
            "rust_edition": "2018",
            "stdin": "(\\x.\\y.x) a b\nexit\n",
        },
        pass_marker="-> a",
        subtopic="tlambda_shadow_subst_bugfix",
    ))


# ===========================================================================
# GO (8 train + 2 eval):
#   Train 1: markkurossi/hm (MIT) — Algorithm W Hindley-Milner type inferencer
#   Train 2: kuba--/ut (MIT) — Unification Table (MGU) term tokenizer & unifier
#   Eval:    faiface/lambda (MIT) — Lambda-calculus parser, compiler & abstract reducer
# ===========================================================================

def _build_go_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: markkurossi/hm (MIT) ---
    repo1 = "markkurossi/hm"
    mhm_go = read_repo_file("go", repo1, "hm.go")

    def mhm_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave35hm\n\ngo 1.24\n",
            "hm.go": mhm_go,
            "main.go": main_go,
        }

    # C-go-01 (exec): Infer S/K/I combinators & arrow applications via Algorithm W
    _safe_add(train, errors, "w35_c_go_markhm_01", lambda: build_exec_row(
        task_id="w35_c_go_markhm_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["hm.go"],
        workspace_files=mhm_ws("""package main

import (
	"encoding/json"
	"fmt"
)

func inferStr(env Env, e Expr) string {
	typeVarCounter = 0
	s, t, err := infer(env, e)
	if err != nil {
		return "ERR:" + err.Error()
	}
	return s.Apply(t).String()
}

func main() {
	// K: \\x.\\y.x
	k := Lam{param: "x", body: Lam{param: "y", body: Var{name: "x"}}}
	// Compose: \\f.\\g.\\x. f (g x)
	comp := Lam{param: "f", body: Lam{param: "g", body: Lam{param: "x",
		body: App{fn: Var{name: "f"}, arg: App{fn: Var{name: "g"}, arg: Var{name: "x"}}}}}}
	// Application: (\\x. x) 1  with env {"1": int}
	app := App{fn: Lam{param: "x", body: Var{name: "x"}}, arg: Var{name: "one"}}
	out, _ := json.Marshal(map[string]any{
		"k":       inferStr(Env{}, k),
		"compose": inferStr(Env{}, comp),
		"app_int": inferStr(Env{"one": TypeConst{name: "int"}}, app),
	})
	fmt.Println(string(out))
}
"""),
        run_config={"go_pkg": "."},
        schema_description='JSON object with type strings `k`, `compose`, `app_int`.',
        subtopic="markhm_combinator_infer",
    ))

    # C-go-02 (exec): Occurs-check rejection, unbound var error & substitution composition
    _safe_add(train, errors, "w35_c_go_markhm_02", lambda: build_exec_row(
        task_id="w35_c_go_markhm_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["hm.go"],
        workspace_files=mhm_ws("""package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	// Self-application: \\x. x x -> occurs check failure
	selfApp := Lam{param: "x", body: App{fn: Var{name: "x"}, arg: Var{name: "x"}}}
	_, _, errSelf := infer(Env{}, selfApp)

	// Type mismatch: f y where f: int -> bool, y: bool
	env := Env{
		"f": TypeArrow{left: TypeConst{name: "int"}, right: TypeConst{name: "bool"}},
		"y": TypeConst{name: "bool"},
	}
	_, _, errMis := infer(env, App{fn: Var{name: "f"}, arg: Var{name: "y"}})

	// Unbound variable
	_, _, errUnb := infer(Env{}, Var{name: "missing"})

	out, _ := json.Marshal(map[string]any{
		"self_err":     errSelf != nil,
		"mismatch_err": errMis != nil,
		"unbound_err":  errUnb != nil,
	})
	fmt.Println(string(out))
}
"""),
        run_config={"go_pkg": "."},
        schema_description='JSON object with bools `self_err`, `mismatch_err`, `unbound_err`.',
        subtopic="markhm_occurs_and_mismatch",
    ))

    # C-go-03 (bugfix): Fix `occurs` check in `markkurossi/hm/hm.go`
    _safe_add(train, errors, "w35_c_go_markhm_03", lambda: build_bugfix_row(
        task_id="w35_c_go_markhm_03",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["hm.go"],
        clean_workspace_files=mhm_ws("""package main

import (
	"fmt"
	"os"
)

func main() {
	selfApp := Lam{param: "x", body: App{fn: Var{name: "x"}, arg: Var{name: "x"}}}
	if _, _, err := infer(Env{}, selfApp); err == nil {
		fmt.Fprintln(os.Stderr, "FAIL self-application accepted")
		os.Exit(1)
	}
	id := Lam{param: "x", body: Var{name: "x"}}
	if _, _, err := infer(Env{}, id); err != nil {
		fmt.Fprintln(os.Stderr, "FAIL valid identity rejected:", err)
		os.Exit(1)
	}
	fmt.Println("WAVE35_PASS")
}
"""),
        bug_file="hm.go",
        bug_old="case TypeArrow:\n\t\treturn occurs(tv, t.left) || occurs(tv, t.right)",
        bug_new="case TypeArrow:\n\t\treturn occurs(tv, t.left) && occurs(tv, t.right)",
        run_config={"go_pkg": "."},
        subtopic="markhm_occurs_arrow_bugfix",
    ))

    # C-go-04 (bugfix): Fix `TypeConst` equality check in `markkurossi/hm/hm.go`
    _safe_add(train, errors, "w35_c_go_markhm_04", lambda: build_bugfix_row(
        task_id="w35_c_go_markhm_04",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["hm.go"],
        clean_workspace_files=mhm_ws("""package main

import (
	"fmt"
	"os"
)

func main() {
	if _, err := unify(TypeConst{name: "int"}, TypeConst{name: "int"}); err != nil {
		fmt.Fprintln(os.Stderr, "FAIL int==int failed:", err)
		os.Exit(1)
	}
	if _, err := unify(TypeConst{name: "int"}, TypeConst{name: "bool"}); err == nil {
		fmt.Fprintln(os.Stderr, "FAIL int==bool accepted")
		os.Exit(1)
	}
	fmt.Println("WAVE35_PASS")
}
"""),
        bug_file="hm.go",
        bug_old="if t2, ok := t2.(TypeConst); ok && t1.name == t2.name {",
        bug_new="if t2, ok := t2.(TypeConst); ok && t1.name != t2.name {",
        run_config={"go_pkg": "."},
        subtopic="markhm_const_unify_bugfix",
    ))

    # --- Train Repo 2: kuba--/ut (MIT) — Unification Table (MGU) ---
    repo2 = "kuba--/ut"
    ut_files = {
        "go.mod": "module wave35ut\n\ngo 1.24\n",
        "ut/token.go": read_repo_file("go", repo2, "token.go"),
        "ut/ut.go": read_repo_file("go", repo2, "ut.go"),
    }

    def ut_ws(main_go: str) -> dict[str, str]:
        ws = dict(ut_files)
        ws["cmd/main.go"] = main_go
        return ws

    # C-go-05 (exec): First-order term MGU computation with chained variable dereferencing
    _safe_add(train, errors, "w35_c_go_ut_01", lambda: build_exec_row(
        task_id="w35_c_go_ut_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["token.go", "ut.go"],
        workspace_files=ut_ws("""package main

import (
	"encoding/json"
	"fmt"
	"wave35ut/ut"
)

func main() {
	x := "p(Z,h(Z,W),f(W))"
	y := "p(f(X),h(Y,f(a)),Y)"
	mgu := ut.Unify(x, y)
	out, _ := json.Marshal(map[string]any{
		"unifiable": mgu != nil,
		"W":         mgu["W"],
		"X":         mgu["X"],
		"Y":         mgu["Y"],
		"Z":         mgu["Z"],
	})
	fmt.Println(string(out))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with bool `unifiable` and MGU term strings `W`, `X`, `Y`, `Z`.',
        subtopic="ut_mgu_chained_vars",
    ))

    # C-go-06 (exec): Non-unifiable functor clash, arity mismatch & nested list/compound MGU
    _safe_add(train, errors, "w35_c_go_ut_02", lambda: build_exec_row(
        task_id="w35_c_go_ut_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["token.go", "ut.go"],
        workspace_files=ut_ws("""package main

import (
	"encoding/json"
	"fmt"
	"wave35ut/ut"
)

func main() {
	clash := ut.Unify("f(X,a)", "g(b,Y)")
	arity := ut.Unify("f(X,Y)", "f(a)")
	ok := ut.Unify("node(X,pair(Y,3))", "node(leaf(7),pair(X,Z))")
	out, _ := json.Marshal(map[string]any{
		"clash_nil": clash == nil,
		"arity_nil": arity == nil,
		"ok_X":      ok["X"],
		"ok_Y":      ok["Y"],
		"ok_Z":      ok["Z"],
	})
	fmt.Println(string(out))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with bools `clash_nil`, `arity_nil` and MGU strings `ok_X`, `ok_Y`, `ok_Z`.',
        subtopic="ut_clash_arity_compound",
    ))

    # C-go-07 (bugfix): Fix functor/arity equality check in `kuba--/ut/ut.go`
    _safe_add(train, errors, "w35_c_go_ut_03", lambda: build_bugfix_row(
        task_id="w35_c_go_ut_03",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["token.go", "ut.go"],
        clean_workspace_files=ut_ws("""package main

import (
	"fmt"
	"os"
	"wave35ut/ut"
)

func main() {
	if m := ut.Unify("f(a)", "g(a)"); m != nil {
		fmt.Fprintf(os.Stderr, "FAIL f(a) unified with g(a): %v\\n", m)
		os.Exit(1)
	}
	if m := ut.Unify("f(X)", "f(a)"); m == nil || m["X"] != "a" {
		fmt.Fprintf(os.Stderr, "FAIL f(X) vs f(a): %v\\n", m)
		os.Exit(1)
	}
	fmt.Println("WAVE35_PASS")
}
"""),
        bug_file="ut/ut.go",
        bug_old="if ex.Functor != ey.Functor || ax != ay {\n\t\t\t\treturn false",
        bug_new="if ex.Functor == ey.Functor && ax != ay {\n\t\t\t\treturn false",
        run_config={"go_pkg": "./cmd"},
        subtopic="ut_functor_clash_bugfix",
    ))

    # C-go-08 (bugfix): Fix `dereference` chain loop in `kuba--/ut/ut.go`
    _safe_add(train, errors, "w35_c_go_ut_04", lambda: build_bugfix_row(
        task_id="w35_c_go_ut_04",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["token.go", "ut.go"],
        clean_workspace_files=ut_ws("""package main

import (
	"fmt"
	"os"
	"wave35ut/ut"
)

func main() {
	// 3-hop chain: A -> B -> C -> a (requires looping dereference, not single-step!)
	m := ut.Unify("q(A,B,C)", "q(B,C,a)")
	if m == nil || m["A"] != "a" || m["B"] != "a" || m["C"] != "a" {
		fmt.Fprintf(os.Stderr, "FAIL got=%v\\n", m)
		os.Exit(1)
	}
	fmt.Println("WAVE35_PASS")
}
"""),
        bug_file="ut/ut.go",
        bug_old="for ok {\n\t\ti, ok = ut.Bindings[i]\n\t\tif ok {\n\t\t\tidx = i\n\t\t}\n\t}",
        bug_new="if i, ok = ut.Bindings[i]; ok {\n\t\tidx = i\n\t}",
        run_config={"go_pkg": "./cmd"},
        subtopic="ut_deref_chain_bugfix",
    ))

    # --- Eval Repo: faiface/lambda (MIT) — Lambda-calculus parser, compiler & abstract reducer ---
    repo_ev = "faiface/lambda"
    fl_files = {
        "go.mod": "module github.com/faiface/lambda\n\ngo 1.24\n",
        "ast/lambda.go": read_repo_file("go", repo_ev, "ast/lambda.go"),
        "parse/parse.go": read_repo_file("go", repo_ev, "parse/parse.go"),
        "machine/bool.go": read_repo_file("go", repo_ev, "machine/bool.go"),
        "machine/int.go": read_repo_file("go", repo_ev, "machine/int.go"),
        "machine/lambda.go": read_repo_file("go", repo_ev, "machine/lambda.go"),
        "machine/show.go": read_repo_file("go", repo_ev, "machine/show.go"),
    }
    fl_oss = [
        "ast/lambda.go", "parse/parse.go",
        "machine/bool.go", "machine/int.go", "machine/lambda.go", "machine/show.go",
    ]

    def fl_ws(main_go: str) -> dict[str, str]:
        ws = dict(fl_files)
        ws["cmd/driver/main.go"] = main_go
        return ws

    # C-go-eval-01 (exec): Compile & reduce recursive Y-combinator factorial + arithmetic in abstract machine
    _safe_add(eval_, errors, "w35_c_go_flambda_eval_01", lambda: build_exec_row(
        task_id="w35_c_go_flambda_eval_01",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=fl_oss,
        workspace_files=fl_ws("""package main

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/faiface/lambda/ast"
	"github.com/faiface/lambda/machine"
	"github.com/faiface/lambda/parse"
)

func main() {
	src := `
		Y = \\f (\\x f (x x)) (\\x f (x x))
		fact = Y (\\self \\n (== n 0) 1 (* n (self (- n 1))))
		res1 = fact 6
		res2 = (+ (* 7 6) (- 20 11))
	`
	nodes := map[string]ast.Node{
		"+":  &ast.Const{Value: &machine.IntBinOp{Type: machine.IntAdd}},
		"-":  &ast.Const{Value: &machine.IntBinOp{Type: machine.IntSub}},
		"*":  &ast.Const{Value: &machine.IntBinOp{Type: machine.IntMul}},
		"==": &ast.Const{Value: &machine.IntCmpOp{Type: machine.IntEq}},
	}
	parsed, err := parse.Definitions("prog.lam", strings.NewReader(src))
	if err != nil {
		panic(err)
	}
	for k, v := range parsed {
		nodes[k] = v
	}
	globals, err := ast.CompileAll(nodes)
	if err != nil {
		panic(err)
	}
	evalExpr := func(e machine.Expr) (string, int) {
		steps := 0
		for !e.IsNormal() {
			e = e.Reduce()
			steps++
		}
		return machine.ShowExpr(func(interface{}) string { return "" }, e), steps
	}
	v1, s1 := evalExpr(globals["res1"])
	v2, s2 := evalExpr(globals["res2"])
	out, _ := json.Marshal(map[string]any{
		"fact6":       v1,
		"fact6_steps": s1,
		"arith":       v2,
		"arith_steps": s2,
	})
	fmt.Println(string(out))
}
"""),
        run_config={"go_pkg": "./cmd/driver"},
        schema_description='JSON object with strings `fact6`, `arith` and ints `fact6_steps`, `arith_steps`.',
        subtopic="flambda_ycomb_and_arith",
    ))

    # C-go-eval-02 (bugfix): Fix `IntSub` operand order in `faiface/lambda/machine/int.go`
    _safe_add(eval_, errors, "w35_c_go_flambda_eval_02", lambda: build_bugfix_row(
        task_id="w35_c_go_flambda_eval_02",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=fl_oss,
        clean_workspace_files=fl_ws("""package main

import (
	"fmt"
	"os"
	"strings"

	"github.com/faiface/lambda/ast"
	"github.com/faiface/lambda/machine"
	"github.com/faiface/lambda/parse"
)

func main() {
	nodes := map[string]ast.Node{
		"-": &ast.Const{Value: &machine.IntBinOp{Type: machine.IntSub}},
	}
	parsed, err := parse.Definitions("p.lam", strings.NewReader("ans = - 35 12\\n"))
	if err != nil {
		panic(err)
	}
	for k, v := range parsed {
		nodes[k] = v
	}
	globals, err := ast.CompileAll(nodes)
	if err != nil {
		panic(err)
	}
	e := globals["ans"]
	for !e.IsNormal() {
		e = e.Reduce()
	}
	if got := machine.ShowExpr(func(interface{}) string { return "" }, e); got != "23" {
		fmt.Fprintf(os.Stderr, "FAIL got=%s want=23\\n", got)
		os.Exit(1)
	}
	fmt.Println("WAVE35_PASS")
}
"""),
        bug_file="machine/int.go",
        bug_old="case IntSub:\n\t\tresult.Sub(ib.First.Value, i.Value)",
        bug_new="case IntSub:\n\t\tresult.Sub(i.Value, ib.First.Value)",
        run_config={"go_pkg": "./cmd/driver"},
        subtopic="flambda_intsub_bugfix",
    ))


# ===========================================================================
# Track C Public Entrypoint
# ===========================================================================

def build_track_c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Build Track C (`wave35-typecheckers-unification-ir`): 56 train / 14 eval across 21 OSS repos."""
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    _build_ocaml_track_c(train, eval_, errors)
    _build_prolog_track_c(train, eval_, errors)
    _build_erlang_track_c(train, eval_, errors)
    _build_python_track_c(train, eval_, errors)
    _build_ts_track_c(train, eval_, errors)
    _build_rust_track_c(train, eval_, errors)
    _build_go_track_c(train, eval_, errors)

    return train, eval_, errors


if __name__ == "__main__":
    tr, ev, errs = build_track_c_rows()
    print(f"Track C built: train={len(tr)} eval={len(ev)} errors={len(errs)}")
    for e in errs:
        print(f"  ERROR {e['task_id']}: {e['error'][:300]}")
