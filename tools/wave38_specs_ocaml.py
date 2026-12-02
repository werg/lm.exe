#!/usr/bin/env python3
"""Wave 38 OCaml real-OSS task specifications (28 train + 6 eval).

Strictly disjoint permissive-licensed OCaml repositories compiled and executed
natively via `ocamlc` (OCaml 5.5.2, pure stdlib), emphasizing stateful &
algorithmic execution (`exec_json`: 20 train + 4 eval) alongside realistic
localized semantic bugfixes (`native_bugfix`: 8 train + 2 eval, covering both
`full_file` and `json_patch` modes):

Train repos (7, 28 rows = 20 exec_json + 8 native_bugfix):
  1. tomprimozic/type-systems (Unlicense) — Algorithm W, extensible rows, gradual typing
  2. brendanzab/language-garden (MIT) — arithmetic/conditional stack VM & ANF compilers + file I/O
  3. ocaml-multicore/ocaml-effects-tutorial (MIT) — OCaml 5 algebraic effects state/fringe/generators + file I/O
  4. yallop/ocaml-re-nfa (MIT) — Glushkov NFA, subset-construction DFA, Brzozowski minimization, DOT + file I/O
  5. c-cube/printbox (BSD-2-Clause) — 2D box grids, trees, transposition, alignment + file I/O
  6. mirage/digestif (MIT) — stateful mutable Bytes/Int32 SHA-256, MD5, BLAKE2s + file I/O
  7. dbuenzli/cmdliner (ISC) — prefix trie, Levenshtein edit distance, CLI diagnostics + file I/O

Eval repos (3, 6 rows = 4 exec_json + 2 native_bugfix):
  8. ocaml-community/sedlex (MIT) — Unicode interval Cset algebra & regex IR analysis
  9. ocaml-community/yojson (BSD-3-Clause) — stateful `mucppo` preprocessor with `#include` & file I/O
 10. aantron/markup.ml (MIT) — mutable array-backed prefix trie & file I/O
"""

from __future__ import annotations

from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
    strict_json_loads,
)


def _ml_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"OCaml exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty OCaml stdout")
        parsed = strict_json_loads(lines[-1])
        out: dict[str, Any] = {
            "exit_code": int(res["returncode"]),
            "result": parsed,
        }
        if watch_files:
            out["final_files"] = {
                wf: res["final_files"].get(wf) for wf in watch_files
            }
        return out

    return _extract


def _add_exec(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    *,
    task_id: str,
    split: str,
    oss_repo: str,
    repo_files: list[tuple[str, str]],
    driver_code: str,
    schema_description: str,
    subtopic: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
    args: list[str] | None = None,
    libs: list[str] | None = None,
    expected_builder: Any = None,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        compile_sources: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("ocaml", oss_repo, repo_rel)
            oss_list.append(repo_rel)
            if ws_name.endswith(".ml") or ws_name.endswith(".mli"):
                compile_sources.append(ws_name)
        if driver_code.strip():
            ws["driver.ml"] = driver_code.lstrip("\n")
            compile_sources.append("driver.ml")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "ocaml_mode": "ocamlc",
            "compile_sources": compile_sources,
            "entry": compile_sources[-1],
            "watch_files": list(watch_files or []),
            "timeout_s": 20,
        }
        if args:
            run_cfg["args"] = list(args)
        if libs:
            run_cfg["libs"] = list(libs)
        row = build_exec_row(
            task_id=task_id,
            split=split,
            language="ocaml",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            expected_builder=expected_builder or _ml_json_extractor(watch_files),
            initial_input_files=init_names,
            subtopic=subtopic,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def _add_bugfix(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    *,
    task_id: str,
    split: str,
    oss_repo: str,
    repo_files: list[tuple[str, str]],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    test_driver: str,
    subtopic: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
    args: list[str] | None = None,
    repair_mode: str = "auto",
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        compile_sources: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("ocaml", oss_repo, repo_rel)
            oss_list.append(repo_rel)
            if ws_name.endswith(".ml") or ws_name.endswith(".mli"):
                compile_sources.append(ws_name)
        ws["test_driver.ml"] = test_driver.lstrip("\n")
        compile_sources.append("test_driver.ml")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "ocaml_mode": "ocamlc",
            "compile_sources": compile_sources,
            "entry": "test_driver.ml",
            "watch_files": list(watch_files or []),
            "timeout_s": 20,
        }
        if args:
            run_cfg["args"] = list(args)
        row = build_bugfix_row(
            task_id=task_id,
            split=split,
            language="ocaml",
            oss_repo=oss_repo,
            oss_files=oss_list,
            clean_workspace_files=ws,
            bug_file=bug_file,
            bug_old=bug_old,
            bug_new=bug_new,
            run_config=run_cfg,
            pass_marker="WAVE38_PASS",
            initial_input_files=init_names,
            subtopic=subtopic,
            require_buggy_compile_ok=True,
            repair_mode=repair_mode,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def build_ocaml_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errs: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: tomprimozic/type-systems (Unlicense) — 3 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_typesys_algw_01",
        split="train",
        oss_repo="tomprimozic/type-systems",
        repo_files=[
            ("algorithm_w/expr.ml", "expr.ml"),
            ("algorithm_w/infer.ml", "infer.ml"),
        ],
        driver_code=r"""
open Expr
open Infer

let json_str s = Printf.sprintf "%S" s

let infer_str env e =
  reset_id ();
  let ty = generalize (-1) (infer env 0 e) in
  string_of_ty ty

let () =
  let a = new_gen_var () in
  let b = new_gen_var () in
  let ext k v e = Env.extend e k v in
  let env =
    Env.empty
    |> ext "one" (TConst "int")
    |> ext "succ" (TArrow ([TConst "int"], TConst "int"))
    |> ext "pair" (TArrow ([a; b], TApp (TConst "pair", [a; b])))
    |> ext "flag" (TConst "bool")
  in
  let e_compose =
    Fun (["f"; "g"; "x"], Call (Var "f", [Call (Var "g", [Var "x"])]))
  in
  let e_let_poly =
    Let ("id", Fun (["x"], Var "x"),
      Call (Var "pair", [
        Call (Var "id", [Var "one"]);
        Call (Var "id", [Var "flag"])
      ]))
  in
  let e_apply_twice =
    Let ("twice", Fun (["f"; "x"], Call (Var "f", [Call (Var "f", [Var "x"])])),
      Call (Var "twice", [Var "succ"; Var "one"]))
  in
  let occurs_err =
    try
      ignore (infer_str env (Fun (["x"], Call (Var "x", [Var "x"]))));
      "none"
    with Error msg -> msg
  in
  Printf.printf
    "{\"compose\":%s,\"let_poly\":%s,\"apply_twice\":%s,\"occurs_error\":%s}\n"
    (json_str (infer_str env e_compose))
    (json_str (infer_str env e_let_poly))
    (json_str (infer_str env e_apply_twice))
    (json_str occurs_err)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"compose"`, `"let_poly"`, `"apply_twice"`, `"occurs_error"`).'
        ),
        subtopic="hindley_milner_algorithm_w",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_typesys_rows_02",
        split="train",
        oss_repo="tomprimozic/type-systems",
        repo_files=[
            ("extensible_rows/expr.ml", "expr.ml"),
            ("extensible_rows/infer.ml", "infer.ml"),
        ],
        driver_code=r"""
open Expr
open Infer

let json_str s = Printf.sprintf "%S" s

let infer_str env e =
  reset_id ();
  string_of_ty (generalize (-1) (infer env 0 e))

let () =
  let ext k v e = Env.extend e k v in
  let env =
    Env.empty
    |> ext "one" (TConst "int")
    |> ext "ok" (TConst "bool")
    |> ext "add" (TArrow ([TConst "int"; TConst "int"], TConst "int"))
  in
  let e_get_x = Fun (["r"], RecordSelect (Var "r", "x")) in
  let e_sum_xy =
    Fun (["r"], Call (Var "add", [RecordSelect (Var "r", "x"); RecordSelect (Var "r", "y")]))
  in
  let e_ext_rest =
    Let ("r", RecordExtend ("x", Var "one", RecordExtend ("y", Var "ok", RecordEmpty)),
      RecordRestrict (Var "r", "x"))
  in
  let e_poly_ext = Fun (["r"], RecordExtend ("tag", Var "ok", Var "r")) in
  Printf.printf
    "{\"get_x\":%s,\"sum_xy\":%s,\"ext_rest\":%s,\"poly_ext\":%s}\n"
    (json_str (infer_str env e_get_x))
    (json_str (infer_str env e_sum_xy))
    (json_str (infer_str env e_ext_rest))
    (json_str (infer_str env e_poly_ext))
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"get_x"`, `"sum_xy"`, `"ext_rest"`, `"poly_ext"`).'
        ),
        subtopic="extensible_row_polymorphism",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_typesys_gradual_03",
        split="train",
        oss_repo="tomprimozic/type-systems",
        repo_files=[
            ("gradual_typing/expr.ml", "expr.ml"),
            ("gradual_typing/infer.ml", "infer.ml"),
        ],
        driver_code=r"""
open Expr
open Infer

let json_str s = Printf.sprintf "%S" s

let infer_str env e =
  reset_id ();
  string_of_ty (generalize (-1) (infer env 0 e))

let () =
  let ext k v e = Env.extend e k v in
  let env =
    Env.empty
    |> ext "one" (TConst "int")
    |> ext "succ" (TArrow ([TConst "int"], TConst "int"))
    |> ext "dyn" TDynamic
  in
  let e1 = Fun ([("x", Some TDynamic)], Call (Var "succ", [Var "x"])) in
  let e2 = Fun ([("f", Some TDynamic)], Call (Var "f", [Var "one"])) in
  let e3 = Let ("id", Some (TArrow ([TDynamic], TDynamic)), Fun ([("x", None)], Var "x"),
                Call (Var "id", [Var "one"])) in
  let e4 = Ann (Call (Var "dyn", [Var "one"]), TConst "bool") in
  let mismatch =
    try
      ignore (infer_str env (Call (Var "succ", [Ann (Var "one", TConst "bool")])));
      "ok"
    with Error msg -> msg
  in
  Printf.printf
    "{\"dyn_arg\":%s,\"dyn_call\":%s,\"let_dyn_id\":%s,\"ann_dyn\":%s,\"mismatch\":%s}\n"
    (json_str (infer_str env e1))
    (json_str (infer_str env e2))
    (json_str (infer_str env e3))
    (json_str (infer_str env e4))
    (json_str mismatch)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"dyn_arg"`, `"dyn_call"`, `"let_dyn_id"`, `"ann_dyn"`, `"mismatch"`).'
        ),
        subtopic="gradual_typing_inference",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_typesys_bugfix_04",
        split="train",
        oss_repo="tomprimozic/type-systems",
        repo_files=[
            ("algorithm_w/expr.ml", "expr.ml"),
            ("algorithm_w/infer.ml", "infer.ml"),
        ],
        bug_file="infer.ml",
        bug_old="| TVar {contents = Unbound(id, other_level)} when other_level > level ->",
        bug_new="| TVar {contents = Unbound(id, other_level)} when other_level >= level ->",
        subtopic="hindley_milner_level_generalization",
        test_driver=r"""
open Expr
open Infer

let () =
  let ext k v e = Env.extend e k v in
  let env =
    Env.empty
    |> ext "one" (TConst "int")
    |> ext "flag" (TConst "bool")
    |> ext "pair" (
         let a = new_gen_var () in
         let b = new_gen_var () in
         TArrow ([a; b], TApp (TConst "pair", [a; b])))
  in
  (* fun x -> let y = x in pair(y, x) MUST have type forall[a] a -> pair[a, a],
     NOT forall[a b] a -> pair[b, a] *)
  reset_id ();
  let e1 = Fun (["x"], Let ("y", Var "x", Call (Var "pair", [Var "y"; Var "x"]))) in
  let t1 = string_of_ty (generalize (-1) (infer env 0 e1)) in
  if t1 <> "forall[a] a -> pair[a, a]" then begin
    Printf.eprintf "FAIL e1: expected 'forall[a] a -> pair[a, a]', got %S\n" t1;
    exit 1
  end;
  (* fun x -> let y = fun z -> x in pair(y(one), y(flag)) must keep x monomorphic *)
  reset_id ();
  let e2 =
    Fun (["x"],
      Let ("y", Fun (["z"], Var "x"),
        Call (Var "pair", [Call (Var "y", [Var "one"]); Call (Var "y", [Var "flag"])])))
  in
  let t2 = string_of_ty (generalize (-1) (infer env 0 e2)) in
  if t2 <> "forall[a] a -> pair[a, a]" then begin
    Printf.eprintf "FAIL e2: expected 'forall[a] a -> pair[a, a]', got %S\n" t2;
    exit 1
  end;
  (* fun x -> let f = fun y -> x in f(x) must NOT generalize x *)
  reset_id ();
  let e3 = Fun (["x"], Let ("f", Fun (["y"], Var "x"), Call (Var "f", [Var "one"]))) in
  let t3 = string_of_ty (generalize (-1) (infer env 0 e3)) in
  if t3 <> "forall[a] a -> a" then begin
    Printf.eprintf "FAIL e3: expected 'forall[a] a -> a', got %S\n" t3;
    exit 1
  end;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 2: brendanzab/language-garden (MIT) — 3 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_langgarden_stack_01",
        split="train",
        oss_repo="brendanzab/language-garden",
        repo_files=[
            ("compile-arith/lib/tree_lang.ml", "tree_lang.ml"),
            ("compile-arith/lib/stack_lang.ml", "stack_lang.ml"),
            ("compile-arith/lib/tree_to_stack.ml", "tree_to_stack.ml"),
        ],
        driver_code=r"""
let () =
  let open Tree_lang in
  let e1 = sub (mul (add (int 7) (int 3)) (int 4)) (div (int 18) (neg (int 3))) in
  let e2 = div (sub (int 100) (mul (int 6) (int 7))) (add (int 1) (int 3)) in
  let c1 = Tree_to_stack.translate e1 in
  let c2 = Tree_to_stack.translate e2 in
  let v1_tree = Tree_lang.Semantics.eval e1 in
  let v1_stack = Stack_lang.Semantics.eval (c1, []) in
  let v2_tree = Tree_lang.Semantics.eval e2 in
  let v2_stack = Stack_lang.Semantics.eval (c2, []) in
  let s1 = Format.asprintf "%t" (Stack_lang.pp_code c1) in
  let rec count_steps st n =
    match st with
    | [], _ -> n
    | _ -> count_steps (Stack_lang.Semantics.step st) (n + 1)
  in
  let fmt_list xs = "[" ^ String.concat "," (List.map string_of_int xs) ^ "]" in
  Printf.printf
    "{\"e1_tree\":%d,\"e1_stack\":%s,\"e1_steps\":%d,\"e1_code\":%S,\"e2_tree\":%d,\"e2_stack\":%s}\n"
    v1_tree (fmt_list v1_stack) (count_steps (c1, []) 0) s1 v2_tree (fmt_list v2_stack)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"e1_tree"` (int), '
            '`"e1_stack"` (list of ints), `"e1_steps"` (int), `"e1_code"` (string), `"e2_tree"` (int), '
            '`"e2_stack"` (list of ints)).'
        ),
        subtopic="arith_tree_to_stack_vm",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_langgarden_anf_02",
        split="train",
        oss_repo="brendanzab/language-garden",
        repo_files=[
            ("compile-arith/lib/tree_lang.ml", "tree_lang.ml"),
            ("compile-arith/lib/anf_lang.ml", "anf_lang.ml"),
            ("compile-arith/lib/tree_to_anf.ml", "tree_to_anf.ml"),
        ],
        driver_code=r"""
let rec count_lets = function
  | Anf_lang.Let (_, _, body) -> 1 + count_lets body
  | Anf_lang.Comp _ -> 0

let () =
  let open Tree_lang in
  let e1 = add (mul (int 3) (int 4)) (sub (int 20) (div (int 15) (int 3))) in
  let e2 = neg (mul (add (int 2) (int 5)) (sub (int 9) (int 4))) in
  let a1 = Tree_to_anf.translate e1 in
  let a2 = Tree_to_anf.translate e2 in
  let v1 = Anf_lang.Semantics.eval Anf_lang.Semantics.Env.empty a1 in
  let v2 = Anf_lang.Semantics.eval Anf_lang.Semantics.Env.empty a2 in
  let pp1 = Format.asprintf "@[<h>%t@]" (Anf_lang.pp_expr a1) in
  let pp2 = Format.asprintf "@[<h>%t@]" (Anf_lang.pp_expr a2) in
  Printf.printf
    "{\"v1\":%d,\"lets1\":%d,\"anf1\":%S,\"v2\":%d,\"lets2\":%d,\"anf2\":%S}\n"
    v1 (count_lets a1) pp1 v2 (count_lets a2) pp2
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"v1"`, `"lets1"`, '
            '`"v2"`, `"lets2"` (ints) and `"anf1"`, `"anf2"` (strings)).'
        ),
        subtopic="anf_continuation_lowering",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_langgarden_cond_io_03",
        split="train",
        oss_repo="brendanzab/language-garden",
        repo_files=[
            ("compile-arithcond/lib/tree_lang.ml", "tree_lang.ml"),
            ("compile-arithcond/lib/stack_lang.ml", "stack_lang.ml"),
            ("compile-arithcond/lib/tree_to_stack.ml", "tree_to_stack.ml"),
        ],
        extra_input_files={
            "inputs.txt": "5 5 10\n4 7 10\n9 9 3\n",
        },
        watch_files=["vm_report.txt"],
        driver_code=r"""
let () =
  let open Tree_lang in
  let ic = open_in "inputs.txt" in
  let oc = open_out "vm_report.txt" in
  let results = ref [] in
  let rec loop () =
    match input_line ic with
    | line ->
        let a, b, c = Scanf.sscanf line "%d %d %d" (fun a b c -> (a, b, c)) in
        (* let x = a + b in if x = (a * 2) then x * c else x - c *)
        let expr =
          let_ "x" (add (int a) (int b))
            (if_then_else
               (eq (var 0) (mul (int a) (int 2)))
               (mul (var 0) (int c))
               (sub (var 0) (int c)))
        in
        let ty = Tree_lang.Validation.synth [] expr in
        let code = Tree_to_stack.translate expr in
        let stack = Stack_lang.Semantics.eval (code, [], []) in
        let res_int =
          match stack with
          | [Stack_lang.Semantics.Int n] -> n
          | _ -> failwith "unexpected stack"
        in
        let tree_int =
          match Tree_lang.Semantics.eval [] expr with
          | Tree_lang.Semantics.Int n -> n
          | _ -> failwith "unexpected tree val"
        in
        assert (res_int = tree_int);
        Printf.fprintf oc "%d,%d,%d -> ty=%s val=%d insts=%d\n"
          a b c (Format.asprintf "%t" (Tree_lang.pp_ty ty)) res_int (List.length code);
        results := res_int :: !results;
        loop ()
    | exception End_of_file -> ()
  in
  loop ();
  close_in ic;
  close_out oc;
  let rs = List.rev !results in
  let sum = List.fold_left ( + ) 0 rs in
  let fmt xs = "[" ^ String.concat "," (List.map string_of_int xs) ^ "]" in
  Printf.printf "{\"count\":%d,\"values\":%s,\"sum\":%d}\n" (List.length rs) (fmt rs) sum
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"count"` (int), '
            '`"values"` (list of ints), `"sum"` (int)), and `"final_files"` (object mapping '
            '`"vm_report.txt"` to its exact written string contents).'
        ),
        subtopic="secd_conditional_compiler_file_io",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_langgarden_bugfix_04",
        split="train",
        oss_repo="brendanzab/language-garden",
        repo_files=[
            ("compile-arith/lib/tree_lang.ml", "tree_lang.ml"),
            ("compile-arith/lib/stack_lang.ml", "stack_lang.ml"),
            ("compile-arith/lib/tree_to_stack.ml", "tree_to_stack.ml"),
        ],
        bug_file="stack_lang.ml",
        bug_old="| Sub :: code, i2 :: i1 :: stack -> code, i1 - i2 :: stack",
        bug_new="| Sub :: code, i2 :: i1 :: stack -> code, i2 - i1 :: stack",
        subtopic="stack_vm_operand_order",
        test_driver=r"""
let () =
  let open Tree_lang in
  let cases = [
    sub (int 10) (int 3);
    sub (mul (int 8) (int 2)) (add (int 3) (int 2));
    div (sub (int 50) (int 14)) (sub (int 10) (int 4));
    neg (sub (int 4) (int 11));
  ] in
  List.iteri (fun idx e ->
    let expected = Tree_lang.Semantics.eval e in
    let code = Tree_to_stack.translate e in
    match Stack_lang.Semantics.eval (code, []) with
    | [got] when got = expected -> ()
    | got ->
        Printf.eprintf "Case %d failed: expected [%d], got [%s]\n"
          idx expected (String.concat ";" (List.map string_of_int got));
        exit 1
  ) cases;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 3: ocaml-multicore/ocaml-effects-tutorial (MIT) — 3 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_effects_state_01",
        split="train",
        oss_repo="ocaml-multicore/ocaml-effects-tutorial",
        repo_files=[("sources/solved/state2.ml", "state2.ml")],
        driver_code=r"""
module IntS = State2.State (struct type t = int end)
module StrS = State2.State (struct type t = string end)

let () =
  let int_final = ref 0 in
  let int_hist = ref [] in
  let str_final = ref "" in
  let str_hist = ref [] in
  IntS.run ~init:10 (fun () ->
    StrS.run ~init:"start" (fun () ->
      let x0 = IntS.get () in
      IntS.put (x0 + 5);
      StrS.put ("v" ^ string_of_int (IntS.get ()));
      IntS.put (IntS.get () * 2);
      StrS.put (StrS.get () ^ "->ok");
      IntS.put (IntS.get () - 7);
      int_final := IntS.get ();
      int_hist := IntS.history ();
      str_final := StrS.get ();
      str_hist := StrS.history ()
    )
  );
  let fmt_is xs = "[" ^ String.concat "," (List.map string_of_int xs) ^ "]" in
  let fmt_ss xs = "[" ^ String.concat "," (List.map (Printf.sprintf "%S") xs) ^ "]" in
  Printf.printf
    "{\"int_final\":%d,\"int_history\":%s,\"str_final\":%S,\"str_history\":%s}\n"
    !int_final (fmt_is !int_hist) !str_final (fmt_ss !str_hist)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"int_final"` (int), '
            '`"int_history"` (list of ints), `"str_final"` (string), `"str_history"` (list of strings)).'
        ),
        subtopic="algebraic_effects_state_handler",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_effects_fringe_02",
        split="train",
        oss_repo="ocaml-multicore/ocaml-effects-tutorial",
        repo_files=[("sources/solved/fringe.ml", "fringe.ml")],
        driver_code=r"""
open Fringe

let drain_tree t =
  let g = generate iter t in
  let rec go acc =
    match g () with
    | None -> List.rev acc
    | Some x -> go (x :: acc)
  in
  go []

let () =
  let a = Node (Node (Leaf 10, Leaf 20), Node (Leaf 30, Leaf 40)) in
  let b = Node (Leaf 10, Node (Leaf 20, Node (Leaf 30, Leaf 40))) in
  let c = Node (Node (Leaf 10, Leaf 25), Node (Leaf 30, Leaf 40)) in
  let d = Node (Leaf 10, Node (Leaf 20, Leaf 30)) in
  let eq_ab = same_fringe a b in
  let eq_ac = same_fringe a c in
  let eq_ad = same_fringe a d in
  let leaves_b = drain_tree b in
  let g = generate iter c in
  let first_two =
    match (g (), g ()) with
    | Some x, Some y -> [x; y]
    | _ -> []
  in
  let fmt xs = "[" ^ String.concat "," (List.map string_of_int xs) ^ "]" in
  Printf.printf
    "{\"eq_ab\":%b,\"eq_ac\":%b,\"eq_ad\":%b,\"leaves_b\":%s,\"c_first_two\":%s}\n"
    eq_ab eq_ac eq_ad (fmt leaves_b) (fmt first_two)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"eq_ab"`, `"eq_ac"`, '
            '`"eq_ad"` (bools) and `"leaves_b"`, `"c_first_two"` (lists of ints)).'
        ),
        subtopic="algebraic_effects_same_fringe_coroutine",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_effects_gen_io_03",
        split="train",
        oss_repo="ocaml-multicore/ocaml-effects-tutorial",
        repo_files=[("sources/solved/generator.ml", "generator.ml")],
        extra_input_files={
            "params.txt": "6 10\n",
        },
        watch_files=["stream_out.txt"],
        driver_code=r"""
let take n s =
  let rec go k acc =
    if k <= 0 then List.rev acc else go (k - 1) (s () :: acc)
  in
  go n []

let () =
  let ic = open_in "params.txt" in
  let n_primes, start_val = Scanf.sscanf (input_line ic) "%d %d" (fun a b -> (a, b)) in
  close_in ic;
  (* Generator.gen_primes already consumed first 11 primes (2..31) at module init *)
  let next_primes = take n_primes Generator.gen_primes in
  let s = Generator.inf (Generator.generate (Generator.nats start_val) ()) in
  let s_filt = Generator.filter s (fun x -> x mod 3 = 1) in
  let s_mapped = Generator.map s_filt (fun x -> x * x) in
  let squares = take 5 s_mapped in
  let oc = open_out "stream_out.txt" in
  Printf.fprintf oc "primes=%s\n" (String.concat "," (List.map string_of_int next_primes));
  Printf.fprintf oc "squares=%s\n" (String.concat "," (List.map string_of_int squares));
  close_out oc;
  let fmt xs = "[" ^ String.concat "," (List.map string_of_int xs) ^ "]" in
  Printf.printf "{\"next_primes\":%s,\"squares\":%s,\"prime_sum\":%d}\n"
    (fmt next_primes) (fmt squares) (List.fold_left ( + ) 0 next_primes)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"next_primes"` '
            '(list of ints), `"squares"` (list of ints), `"prime_sum"` (int)), and `"final_files"` '
            '(object mapping `"stream_out.txt"` to its exact written contents).'
        ),
        subtopic="algebraic_effects_generators_file_io",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_effects_bugfix_04",
        split="train",
        oss_repo="ocaml-multicore/ocaml-effects-tutorial",
        repo_files=[("sources/solved/state2.ml", "state2.ml")],
        bug_file="state2.ml",
        bug_old="let result = List.rev state in",
        bug_new="let result = state in",
        subtopic="algebraic_effects_history_order",
        test_driver=r"""
module S = State2.State (struct type t = int end)

let () =
  let ok = ref true in
  S.run ~init:(-1) (fun () ->
    if S.get () <> -1 then ok := false;
    S.put 10;
    S.put 20;
    S.put 30;
    if S.history () <> [10; 20; 30] then ok := false;
    if S.get () <> 30 then ok := false
  );
  if not !ok then begin
    Printf.eprintf "State2 history order mismatch\n";
    exit 1
  end;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 4: yallop/ocaml-re-nfa (MIT) — 2 exec + 2 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_renfa_compile_01",
        split="train",
        oss_repo="yallop/ocaml-re-nfa",
        repo_files=[
            ("lib/nfa.ml", "nfa.ml"),
            ("lib/dfa.ml", "dfa.ml"),
            ("lib/regex.ml", "regex.ml"),
        ],
        driver_code=r"""
let chars_of_string s = List.init (String.length s) (String.get s)

let () =
  let re = Regex.parse "(a|b)*abb" in
  let nfa = Regex.compile re in
  let dfa = Dfa.determinize nfa in
  let min_dfa = Dfa.minimize dfa in
  let dfa_states = Dfa.fold_states (fun _ n -> n + 1) dfa 0 in
  let min_states = Dfa.fold_states (fun _ n -> n + 1) min_dfa 0 in
  let min_trans = Dfa.fold_transitions (fun _ n -> n + 1) min_dfa 0 in
  let samples = ["abb"; "aabb"; "bababb"; "aba"; "ab"; ""] in
  let results =
    List.map (fun s ->
      let cs = chars_of_string s in
      let m_nfa = Nfa.accept nfa cs in
      let m_dfa = Dfa.accept dfa cs in
      let m_min = Dfa.accept min_dfa cs in
      assert (m_nfa = m_dfa && m_dfa = m_min);
      m_min
    ) samples
  in
  let fmt_bs xs = "[" ^ String.concat "," (List.map string_of_bool xs) ^ "]" in
  Printf.printf
    "{\"dfa_states\":%d,\"min_states\":%d,\"min_transitions\":%d,\"matches\":%s}\n"
    dfa_states min_states min_trans (fmt_bs results)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"dfa_states"`, '
            '`"min_states"`, `"min_transitions"` (ints) and `"matches"` (list of 6 bools)).'
        ),
        subtopic="glushkov_nfa_dfa_brzozowski",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_renfa_dot_io_02",
        split="train",
        oss_repo="yallop/ocaml-re-nfa",
        repo_files=[
            ("lib/nfa.ml", "nfa.ml"),
            ("lib/dfa.ml", "dfa.ml"),
            ("lib/nfa_dot.ml", "nfa_dot.ml"),
            ("lib/regex.ml", "regex.ml"),
        ],
        extra_input_files={
            "words.txt": "ab\naab\nac\nabb\nb\n",
        },
        watch_files=["accept_log.txt"],
        driver_code=r"""
let chars_of_string s = List.init (String.length s) (String.get s)

let () =
  let re = Regex.parse "a+(b|c)" in
  let nfa = Regex.compile re in
  let dfa = Dfa.minimize (Dfa.determinize nfa) in
  let dg = Nfa_dot.digraph_of_nfa (Dfa.inject dfa) in
  let dot_str = Format.asprintf "%a" Nfa_dot.format_digraph dg in
  let dot_lines = List.length (String.split_on_char '\n' dot_str) in
  let has_doublecircle =
    let sub = "doublecircle" in
    let sl = String.length sub and dl = String.length dot_str in
    let rec find i =
      if i + sl > dl then false
      else if String.sub dot_str i sl = sub then true
      else find (i + 1)
    in
    find 0
  in
  let ic = open_in "words.txt" in
  let oc = open_out "accept_log.txt" in
  let accepted = ref [] in
  let rec loop () =
    match input_line ic with
    | w ->
        let ok = Dfa.accept dfa (chars_of_string w) in
        Printf.fprintf oc "%s:%b\n" w ok;
        if ok then accepted := w :: !accepted;
        loop ()
    | exception End_of_file -> ()
  in
  loop ();
  close_in ic;
  close_out oc;
  let acc = List.rev !accepted in
  let fmt_ss xs = "[" ^ String.concat "," (List.map (Printf.sprintf "%S") xs) ^ "]" in
  Printf.printf
    "{\"accepted\":%s,\"accepted_count\":%d,\"dot_lines\":%d,\"has_doublecircle\":%b}\n"
    (fmt_ss acc) (List.length acc) dot_lines has_doublecircle
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"accepted"` '
            '(list of strings), `"accepted_count"` (int), `"dot_lines"` (int), `"has_doublecircle"` '
            '(bool)), and `"final_files"` (object mapping `"accept_log.txt"` to its written contents).'
        ),
        subtopic="automata_dot_file_io",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_renfa_bugfix_dfa_03",
        split="train",
        oss_repo="yallop/ocaml-re-nfa",
        repo_files=[
            ("lib/nfa.ml", "nfa.ml"),
            ("lib/dfa.ml", "dfa.ml"),
            ("lib/regex.ml", "regex.ml"),
        ],
        bug_file="dfa.ml",
        bug_old="fold_transitions (fun (s, c, t) -> add_transition' (t, c,s)) dfa StateMap.empty",
        bug_new="fold_transitions (fun (s, c, t) -> add_transition' (s, c, t)) dfa StateMap.empty",
        subtopic="dfa_reverse_brzozowski_minimization",
        test_driver=r"""
let chars s = List.init (String.length s) (String.get s)

let () =
  let re = Regex.parse "ab+c" in
  let nfa = Regex.compile re in
  let dfa = Dfa.determinize nfa in
  let rev_nfa = Dfa.reverse dfa in
  if not (Nfa.accept rev_nfa (chars "cba")) then begin
    Printf.eprintf "FAIL: reversed NFA rejected 'cba'\n";
    exit 1
  end;
  if not (Nfa.accept rev_nfa (chars "cbbba")) then begin
    Printf.eprintf "FAIL: reversed NFA rejected 'cbbba'\n";
    exit 1
  end;
  if Nfa.accept rev_nfa (chars "abc") then begin
    Printf.eprintf "FAIL: reversed NFA accepted 'abc'\n";
    exit 1
  end;
  let min_dfa = Dfa.minimize dfa in
  List.iter (fun (w, exp) ->
    let got = Dfa.accept min_dfa (chars w) in
    if got <> exp then begin
      Printf.eprintf "FAIL min_dfa on %S: expected %b got %b\n" w exp got;
      exit 1
    end
  ) [("abc", true); ("abbbc", true); ("ac", false); ("cba", false); ("abbc", true)];
  print_endline "WAVE38_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_renfa_bugfix_nfa_04",
        split="train",
        oss_repo="yallop/ocaml-re-nfa",
        repo_files=[
            ("lib/nfa.ml", "nfa.ml"),
            ("lib/dfa.ml", "dfa.ml"),
            ("lib/regex.ml", "regex.ml"),
        ],
        bug_file="nfa.ml",
        bug_old="| [] -> StateSet.(not (is_empty (inter cur nfa.finals)))",
        bug_new="| [] -> StateSet.(subset nfa.finals cur)",
        subtopic="nfa_acceptance_condition",
        test_driver=r"""
let chars s = List.init (String.length s) (String.get s)

let () =
  let re = Regex.parse "ab|cd" in
  let nfa = Regex.compile re in
  List.iter (fun (w, exp) ->
    let got = Nfa.accept nfa (chars w) in
    if got <> exp then begin
      Printf.eprintf "FAIL nfa on %S: expected %b got %b\n" w exp got;
      exit 1
    end
  ) [("ab", true); ("cd", true); ("ac", false); ("bd", false); ("", false)];
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 5: c-cube/printbox (BSD-2-Clause) — 3 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_printbox_grid_01",
        split="train",
        oss_repo="c-cube/printbox",
        repo_files=[("src/PrintBox.ml", "PrintBox.ml")],
        driver_code=r"""
let rec collect_texts b =
  match PrintBox.view b with
  | PrintBox.Empty -> []
  | PrintBox.Text { l; _ } -> l
  | PrintBox.Frame { sub; _ } | PrintBox.Pad (_, sub) | PrintBox.Align { inner = sub; _ }
  | PrintBox.Link { inner = sub; _ } | PrintBox.Anchor { inner = sub; _ } -> collect_texts sub
  | PrintBox.Grid (_, m) ->
      Array.to_list m |> List.concat_map (fun row -> Array.to_list row |> List.concat_map collect_texts)
  | PrintBox.Tree (_, node, kids) ->
      collect_texts node @ (Array.to_list kids |> List.concat_map collect_texts)
  | PrintBox.Ext _ -> []

let () =
  let m = [| [| "a"; "b"; "c" |]; [| "d"; "e"; "f" |] |] in
  let d_orig = PrintBox.dim_matrix m in
  let mt = PrintBox.transpose m in
  let d_trans = PrintBox.dim_matrix mt in
  let b_grid = PrintBox.grid_text ~pad:PrintBox.pad mt in
  let b_rec = PrintBox.v_record [("x", PrintBox.int 42); ("ok", PrintBox.bool true)] in
  let b_framed = PrintBox.frame ~stretch:true (PrintBox.center_hv b_rec) in
  let t_grid = collect_texts b_grid in
  let t_rec = collect_texts b_framed in
  let fmt_ss xs = "[" ^ String.concat "," (List.map (Printf.sprintf "%S") xs) ^ "]" in
  Printf.printf
    "{\"orig_x\":%d,\"orig_y\":%d,\"trans_x\":%d,\"trans_y\":%d,\"grid_cells\":%s,\"rec_cells\":%s}\n"
    d_orig.x d_orig.y d_trans.x d_trans.y (fmt_ss t_grid) (fmt_ss t_rec)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"orig_x"`, `"orig_y"`, '
            '`"trans_x"`, `"trans_y"` (ints) and `"grid_cells"`, `"rec_cells"` (lists of strings)).'
        ),
        subtopic="printbox_grid_transpose_ast",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_printbox_tree_02",
        split="train",
        oss_repo="c-cube/printbox",
        repo_files=[("src/PrintBox.ml", "PrintBox.ml")],
        driver_code=r"""
let rec stats b =
  match PrintBox.view b with
  | PrintBox.Empty -> (0, 0, 0)
  | PrintBox.Text { l; _ } -> (1, 1, List.length l)
  | PrintBox.Tree (_, node, kids) ->
      let n0, _, l0 = stats node in
      Array.fold_left (fun (tn, md, tl) k ->
        let kn, kd, kl = stats k in
        (tn + kn, max md (1 + kd), tl + kl)
      ) (n0, 1, l0) kids
  | PrintBox.Pad (_, sub) | PrintBox.Frame { sub; _ } | PrintBox.Align { inner = sub; _ } ->
      stats sub
  | PrintBox.Grid (_, m) ->
      Array.fold_left (fun acc row ->
        Array.fold_left (fun (tn, md, tl) cell ->
          let cn, cd, cl = stats cell in
          (tn + cn, max md cd, tl + cl)
        ) acc row
      ) (0, 0, 0) m
  | _ -> (1, 1, 0)

let () =
  let kt () =
    `Node ("root", [
      (fun () -> `Node ("L1", [(fun () -> `Nil); (fun () -> `Node ("L1a", []))]));
      (fun () -> `Nil);
      (fun () -> `Node ("R1", [(fun () -> `Node ("R1a", [])); (fun () -> `Node ("R1b", []))]));
    ])
  in
  let simple = PrintBox.Simple.map_ktree (fun s -> `Text ("<" ^ s ^ ">")) kt in
  let box = PrintBox.Simple.to_box simple in
  let nodes, depth, lines = stats box in
  let pruned =
    PrintBox.tree (PrintBox.text "solo") [PrintBox.empty; PrintBox.empty]
  in
  let is_text_only =
    match PrintBox.view pruned with
    | PrintBox.Text { l = ["solo"]; _ } -> true
    | _ -> false
  in
  Printf.printf
    "{\"nodes\":%d,\"depth\":%d,\"text_lines\":%d,\"empty_children_pruned\":%b}\n"
    nodes depth lines is_text_only
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"nodes"`, '
            '`"depth"`, `"text_lines"` (ints) and `"empty_children_pruned"` (bool)).'
        ),
        subtopic="printbox_ktree_pruning",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_printbox_io_03",
        split="train",
        oss_repo="c-cube/printbox",
        repo_files=[("src/PrintBox.ml", "PrintBox.ml")],
        extra_input_files={
            "matrix.csv": "k,v1,v2\nalpha,10,20\nbeta,30,40\n",
        },
        watch_files=["transposed.tsv"],
        driver_code=r"""
let () =
  let ic = open_in "matrix.csv" in
  let rows = ref [] in
  let rec rd () =
    match input_line ic with
    | ln ->
        rows := Array.of_list (String.split_on_char ',' ln) :: !rows;
        rd ()
    | exception End_of_file -> ()
  in
  rd ();
  close_in ic;
  let mat = Array.of_list (List.rev !rows) in
  let trans = PrintBox.transpose mat in
  let box = PrintBox.grid_text ~bars:true trans in
  let oc = open_out "transposed.tsv" in
  let row_count = ref 0 in
  begin match PrintBox.view box with
  | PrintBox.Grid (`Bars, m) ->
      row_count := Array.length m;
      Array.iter (fun row ->
        let vals =
          Array.to_list row
          |> List.map (fun cell ->
              match PrintBox.view cell with
              | PrintBox.Text { l; _ } -> String.concat "|" l
              | _ -> "")
        in
        output_string oc (String.concat "\t" vals ^ "\n")
      ) m
  | _ -> failwith "expected grid"
  end;
  close_out oc;
  let dim = PrintBox.dim_matrix trans in
  Printf.printf "{\"rows\":%d,\"cols\":%d,\"grid_rows\":%d}\n" dim.y dim.x !row_count
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"rows"`, `"cols"`, '
            '`"grid_rows"` (ints)), and `"final_files"` (object mapping `"transposed.tsv"` to its exact '
            'written contents).'
        ),
        subtopic="printbox_csv_transpose_file_io",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_printbox_bugfix_04",
        split="train",
        oss_repo="c-cube/printbox",
        repo_files=[("src/PrintBox.ml", "PrintBox.ml")],
        bug_file="PrintBox.ml",
        bug_old="Array.init dim.x (fun i -> Array.init dim.y (fun j -> m.(j).(i)))",
        bug_new="Array.init dim.y (fun i -> Array.init dim.x (fun j -> m.(i).(j)))",
        subtopic="printbox_matrix_transpose",
        test_driver=r"""
let () =
  let m = [| [| 1; 2; 3 |]; [| 4; 5; 6 |] |] in
  let t = PrintBox.transpose m in
  let expected = [| [| 1; 4 |]; [| 2; 5 |]; [| 3; 6 |] |] in
  if t <> expected then begin
    Printf.eprintf "FAIL: transpose produced wrong dimensions or elements\n";
    exit 1
  end;
  let d = PrintBox.dim_matrix t in
  if d.x <> 2 || d.y <> 3 then begin
    Printf.eprintf "FAIL: dim expected (2,3) got (%d,%d)\n" d.x d.y;
    exit 1
  end;
  let m2 = PrintBox.transpose t in
  if m2 <> m then begin
    Printf.eprintf "FAIL: double transpose did not recover original\n";
    exit 1
  end;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 6: mirage/digestif (MIT) — 3 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_digestif_sha256_io_01",
        split="train",
        oss_repo="mirage/digestif",
        repo_files=[
            ("src/digestif_by.ml", "digestif_by.ml"),
            ("src/digestif_bi.ml", "digestif_bi.ml"),
            ("src-ocaml/baijiu_sha256.ml", "baijiu_sha256.ml"),
        ],
        extra_input_files={
            "payload.txt": "wave38-ocaml-digestif-stateful-sha256-test-payload-0123456789abcdef",
        },
        watch_files=["sha256_report.txt"],
        driver_code=r"""
let hex_of_bytes b =
  let buf = Buffer.create (Bytes.length b * 2) in
  for i = 0 to Bytes.length b - 1 do
    Buffer.add_string buf (Printf.sprintf "%02x" (Char.code (Bytes.get b i)))
  done;
  Buffer.contents buf

let () =
  let ic = open_in "payload.txt" in
  let data = input_line ic in
  close_in ic;
  let raw = Bytes.of_string data in
  let n = Bytes.length raw in
  (* Single-shot hash *)
  let c1 = Baijiu_sha256.Unsafe.init () in
  Baijiu_sha256.Unsafe.unsafe_feed_bytes c1 raw 0 n;
  let h_full = hex_of_bytes (Baijiu_sha256.Unsafe.unsafe_get c1) in
  (* Streaming chunks + dup midpoint *)
  let c2 = Baijiu_sha256.Unsafe.init () in
  Baijiu_sha256.Unsafe.unsafe_feed_bytes c2 raw 0 20;
  let c_mid = Baijiu_sha256.Unsafe.dup c2 in
  let h_prefix = hex_of_bytes (Baijiu_sha256.Unsafe.unsafe_get c_mid) in
  Baijiu_sha256.Unsafe.unsafe_feed_bytes c2 raw 20 (n - 20);
  let h_stream = hex_of_bytes (Baijiu_sha256.Unsafe.unsafe_get c2) in
  assert (h_full = h_stream);
  let oc = open_out "sha256_report.txt" in
  Printf.fprintf oc "len=%d\nprefix20=%s\nfull=%s\n" n h_prefix h_full;
  close_out oc;
  Printf.printf
    "{\"len\":%d,\"stream_matches_full\":%b,\"prefix20\":%S,\"full\":%S}\n"
    n (h_full = h_stream) h_prefix h_full
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"len"` (int), '
            '`"stream_matches_full"` (bool), `"prefix20"` (string), `"full"` (string)), and '
            '`"final_files"` (object mapping `"sha256_report.txt"` to its written contents).'
        ),
        subtopic="stateful_sha256_streaming_file_io",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_digestif_md5_02",
        split="train",
        oss_repo="mirage/digestif",
        repo_files=[
            ("src/digestif_by.ml", "digestif_by.ml"),
            ("src/digestif_bi.ml", "digestif_bi.ml"),
            ("src-ocaml/baijiu_md5.ml", "baijiu_md5.ml"),
        ],
        driver_code=r"""
let hex_of_bytes b =
  let buf = Buffer.create (Bytes.length b * 2) in
  for i = 0 to Bytes.length b - 1 do
    Buffer.add_string buf (Printf.sprintf "%02x" (Char.code (Bytes.get b i)))
  done;
  Buffer.contents buf

let md5_chunks chunks =
  let ctx = Baijiu_md5.Unsafe.init () in
  List.iter (fun s ->
    let b = Bytes.of_string s in
    Baijiu_md5.Unsafe.unsafe_feed_bytes ctx b 0 (Bytes.length b)
  ) chunks;
  hex_of_bytes (Baijiu_md5.Unsafe.unsafe_get ctx)

let () =
  let h_empty = md5_chunks [] in
  let h_abc = md5_chunks ["a"; "b"; "c"] in
  let h_64 = md5_chunks [String.make 64 'A'] in
  let h_64_split = md5_chunks [String.make 25 'A'; String.make 39 'A'] in
  assert (h_64 = h_64_split);
  Printf.printf
    "{\"empty\":%S,\"abc\":%S,\"block64\":%S,\"split_matches\":%b}\n"
    h_empty h_abc h_64 (h_64 = h_64_split)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"empty"`, '
            '`"abc"`, `"block64"` (hex strings) and `"split_matches"` (bool)).'
        ),
        subtopic="stateful_md5_block_boundary",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_digestif_blake2s_03",
        split="train",
        oss_repo="mirage/digestif",
        repo_files=[
            ("src/digestif_by.ml", "digestif_by.ml"),
            ("src/digestif_bi.ml", "digestif_bi.ml"),
            ("src-ocaml/baijiu_blake2s.ml", "baijiu_blake2s.ml"),
        ],
        driver_code=r"""
let hex_of_bytes b =
  let buf = Buffer.create (Bytes.length b * 2) in
  for i = 0 to Bytes.length b - 1 do
    Buffer.add_string buf (Printf.sprintf "%02x" (Char.code (Bytes.get b i)))
  done;
  Buffer.contents buf

let () =
  let c1 = Baijiu_blake2s.Unsafe.init () in
  let msg = Bytes.of_string "abc" in
  Baijiu_blake2s.Unsafe.unsafe_feed_bytes c1 msg 0 (Bytes.length msg);
  let h_unkeyed = hex_of_bytes (Baijiu_blake2s.Unsafe.unsafe_get c1) in
  let key = Bytes.of_string "secret-key-16b!!" in
  let c2 = Baijiu_blake2s.Unsafe.with_outlen_and_bytes_key 16 key 0 (Bytes.length key) in
  let m1 = Bytes.of_string "hello " in
  let m2 = Bytes.of_string "blake2s" in
  Baijiu_blake2s.Unsafe.unsafe_feed_bytes c2 m1 0 (Bytes.length m1);
  let c2_dup = Baijiu_blake2s.Unsafe.dup c2 in
  Baijiu_blake2s.Unsafe.unsafe_feed_bytes c2 m2 0 (Bytes.length m2);
  let h_keyed_full = hex_of_bytes (Baijiu_blake2s.Unsafe.unsafe_get c2) in
  let h_keyed_prefix = hex_of_bytes (Baijiu_blake2s.Unsafe.unsafe_get c2_dup) in
  Printf.printf
    "{\"unkeyed_abc\":%S,\"keyed_prefix\":%S,\"keyed_full\":%S,\"max_outlen\":%d}\n"
    h_unkeyed h_keyed_prefix h_keyed_full Baijiu_blake2s.Unsafe.max_outlen
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"unkeyed_abc"`, '
            '`"keyed_prefix"`, `"keyed_full"` (hex strings) and `"max_outlen"` (int)).'
        ),
        subtopic="stateful_blake2s_keyed_hashing",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_digestif_bugfix_04",
        split="train",
        oss_repo="mirage/digestif",
        repo_files=[
            ("src/digestif_by.ml", "digestif_by.ml"),
            ("src/digestif_bi.ml", "digestif_bi.ml"),
            ("src-ocaml/baijiu_sha256.ml", "baijiu_sha256.ml"),
        ],
        bug_file="baijiu_sha256.ml",
        bug_old="while !len >= 64 do",
        bug_new="while !len > 64 do",
        subtopic="sha256_exact_block_boundary",
        test_driver=r"""
let hex_of_bytes b =
  let buf = Buffer.create (Bytes.length b * 2) in
  for i = 0 to Bytes.length b - 1 do
    Buffer.add_string buf (Printf.sprintf "%02x" (Char.code (Bytes.get b i)))
  done;
  Buffer.contents buf

let sha256_str s =
  let ctx = Baijiu_sha256.Unsafe.init () in
  let b = Bytes.of_string s in
  Baijiu_sha256.Unsafe.unsafe_feed_bytes ctx b 0 (Bytes.length b);
  hex_of_bytes (Baijiu_sha256.Unsafe.unsafe_get ctx)

let () =
  (* Known NIST SHA-256 vectors *)
  let v_abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" in
  let v_64a = "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb" in
  let got_abc = sha256_str "abc" in
  let got_64a = sha256_str (String.make 64 'a') in
  if got_abc <> v_abc then begin
    Printf.eprintf "FAIL abc: got %s\n" got_abc;
    exit 1
  end;
  if got_64a <> v_64a then begin
    Printf.eprintf "FAIL 64x'a': expected %s got %s\n" v_64a got_64a;
    exit 1
  end;
  (* Also check feeding 64 bytes followed by 1 byte *)
  let ctx = Baijiu_sha256.Unsafe.init () in
  let b64 = Bytes.make 64 'a' in
  let b1 = Bytes.make 1 'b' in
  Baijiu_sha256.Unsafe.unsafe_feed_bytes ctx b64 0 64;
  Baijiu_sha256.Unsafe.unsafe_feed_bytes ctx b1 0 1;
  let h_split = hex_of_bytes (Baijiu_sha256.Unsafe.unsafe_get ctx) in
  let h_whole = sha256_str (String.make 64 'a' ^ "b") in
  if h_split <> h_whole then begin
    Printf.eprintf "FAIL split 64+1: %s <> %s\n" h_split h_whole;
    exit 1
  end;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 7: dbuenzli/cmdliner (ISC) — 3 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_ml_tr_cmdliner_trie_01",
        split="train",
        oss_repo="dbuenzli/cmdliner",
        repo_files=[("src/cmdliner_trie.ml", "cmdliner_trie.ml")],
        driver_code=r"""
let show_res = function
  | Ok v -> "ok:" ^ v
  | Error `Not_found -> "not_found"
  | Error `Ambiguous -> "ambiguous"

let () =
  let t = Cmdliner_trie.of_list [
    ("build", "B"); ("bench", "N"); ("clean", "C"); ("check", "K"); ("status", "S")
  ] in
  let replaced =
    match Cmdliner_trie.add t "clean" "C2" with
    | `Replaced (old_v, _) -> old_v
    | `New _ -> "none"
  in
  let q_strict_st = show_res (Cmdliner_trie.find ~legacy_prefixes:false t "st") in
  let q_legacy_st = show_res (Cmdliner_trie.find ~legacy_prefixes:true t "st") in
  let q_legacy_b = show_res (Cmdliner_trie.find ~legacy_prefixes:true t "b") in
  let q_exact_build = show_res (Cmdliner_trie.find ~legacy_prefixes:false t "build") in
  let ambs_b = List.sort String.compare (Cmdliner_trie.ambiguities t "b") in
  let ambs_c = List.sort String.compare (Cmdliner_trie.ambiguities t "c") in
  let fmt_ss xs = "[" ^ String.concat "," (List.map (Printf.sprintf "%S") xs) ^ "]" in
  Printf.printf
    "{\"replaced\":%S,\"strict_st\":%S,\"legacy_st\":%S,\"legacy_b\":%S,\"exact_build\":%S,\"ambs_b\":%s,\"ambs_c\":%s}\n"
    replaced q_strict_st q_legacy_st q_legacy_b q_exact_build (fmt_ss ambs_b) (fmt_ss ambs_c)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"replaced"`, '
            '`"strict_st"`, `"legacy_st"`, `"legacy_b"`, `"exact_build"` (strings) and `"ambs_b"`, '
            '`"ambs_c"` (sorted lists of strings)).'
        ),
        subtopic="prefix_trie_ambiguity_resolution",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_cmdliner_base_02",
        split="train",
        oss_repo="dbuenzli/cmdliner",
        repo_files=[("src/cmdliner_base.ml", "cmdliner_base.ml")],
        driver_code=r"""
let () =
  Cmdliner_base.Fmt.set_styler Cmdliner_base.Fmt.Plain;
  let d1 = Cmdliner_base.edit_distance "kitten" "sitting" in
  let d2 = Cmdliner_base.edit_distance "build" "biuld" in
  let cands = ["build"; "bench"; "clean"; "check"; "status"; "install"] in
  let s_buld = List.sort String.compare (Cmdliner_base.suggest "buld" cands) in
  let s_clen = List.sort String.compare (Cmdliner_base.suggest "clen" cands) in
  let s_far = Cmdliner_base.suggest "zzzzzz" cands in
  let err_u = Cmdliner_base.err_unknown ~hints:s_buld ~kind:"command" "buld" in
  let err_a = Cmdliner_base.err_ambiguous ~kind:"command" "b" ~ambs:["bench"; "build"] in
  let toks = Cmdliner_base.Fmt.str "%a" (Cmdliner_base.Fmt.tokens ~spaces:false) "  alpha\t\nbeta   gamma  " in
  let fmt_ss xs = "[" ^ String.concat "," (List.map (Printf.sprintf "%S") xs) ^ "]" in
  Printf.printf
    "{\"d_kitten_sitting\":%d,\"d_build_biuld\":%d,\"s_buld\":%s,\"s_clen\":%s,\"s_far\":%s,\"err_u\":%S,\"err_a\":%S,\"toks\":%S}\n"
    d1 d2 (fmt_ss s_buld) (fmt_ss s_clen) (fmt_ss s_far) err_u err_a toks
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"d_kitten_sitting"`, '
            '`"d_build_biuld"` (ints), `"s_buld"`, `"s_clen"`, `"s_far"` (lists of strings), '
            '`"err_u"`, `"err_a"`, `"toks"` (strings)).'
        ),
        subtopic="levenshtein_edit_distance_cli_diagnostics",
    )

    _add_exec(
        train, errs,
        task_id="w38_ml_tr_cmdliner_io_03",
        split="train",
        oss_repo="dbuenzli/cmdliner",
        repo_files=[
            ("src/cmdliner_trie.ml", "cmdliner_trie.ml"),
            ("src/cmdliner_base.ml", "cmdliner_base.ml"),
        ],
        extra_input_files={
            "queries.txt": "dep\nstat\nclen\nxyz\n",
        },
        watch_files=["diag_out.txt"],
        driver_code=r"""
let () =
  Cmdliner_base.Fmt.set_styler Cmdliner_base.Fmt.Plain;
  let cmds = ["deploy"; "describe"; "status"; "clean"; "check"] in
  let trie = Cmdliner_trie.of_list (List.map (fun s -> (s, s)) cmds) in
  let ic = open_in "queries.txt" in
  let oc = open_out "diag_out.txt" in
  let resolved = ref 0 in
  let ambiguous = ref 0 in
  let suggested = ref 0 in
  let rec loop () =
    match input_line ic with
    | q ->
        begin match Cmdliner_trie.find ~legacy_prefixes:true trie q with
        | Ok v ->
            incr resolved;
            Printf.fprintf oc "%s => OK %s\n" q v
        | Error `Ambiguous ->
            incr ambiguous;
            let ambs = List.sort String.compare (Cmdliner_trie.ambiguities trie q) in
            Printf.fprintf oc "%s => %s\n" q (Cmdliner_base.err_ambiguous ~kind:"cmd" q ~ambs)
        | Error `Not_found ->
            let hints = List.sort String.compare (Cmdliner_base.suggest q cmds) in
            if hints <> [] then incr suggested;
            Printf.fprintf oc "%s => %s\n" q (Cmdliner_base.err_unknown ~hints ~kind:"cmd" q)
        end;
        loop ()
    | exception End_of_file -> ()
  in
  loop ();
  close_in ic;
  close_out oc;
  Printf.printf "{\"resolved\":%d,\"ambiguous\":%d,\"suggested\":%d}\n"
    !resolved !ambiguous !suggested
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"resolved"`, '
            '`"ambiguous"`, `"suggested"` (ints)), and `"final_files"` (object mapping '
            '`"diag_out.txt"` to its exact written contents).'
        ),
        subtopic="trie_suggest_cli_file_io",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_ml_tr_cmdliner_bugfix_04",
        split="train",
        oss_repo="dbuenzli/cmdliner",
        repo_files=[("src/cmdliner_trie.ml", "cmdliner_trie.ml")],
        bug_file="cmdliner_trie.ml",
        bug_old="| Amb | Pre _ -> Amb | Key _ as v -> v | Nil -> pre_d",
        bug_new="| Amb | Pre _ -> pre_d | Key _ as v -> v | Nil -> pre_d",
        subtopic="prefix_trie_ambiguous_marker",
        test_driver=r"""
let () =
  let t = Cmdliner_trie.of_list [("build", 1); ("bench", 2); ("status", 3)] in
  begin match Cmdliner_trie.find ~legacy_prefixes:true t "b" with
  | Error `Ambiguous -> ()
  | _ ->
      Printf.eprintf "FAIL: expected Error `Ambiguous for prefix 'b'\n";
      exit 1
  end;
  let ambs = List.sort String.compare (Cmdliner_trie.ambiguities t "b") in
  if ambs <> ["bench"; "build"] then begin
    Printf.eprintf "FAIL: expected ambiguities [bench; build], got [%s]\n"
      (String.concat "; " ambs);
    exit 1
  end;
  begin match Cmdliner_trie.find ~legacy_prefixes:true t "st" with
  | Ok 3 -> ()
  | _ ->
      Printf.eprintf "FAIL: expected Ok 3 for unique prefix 'st'\n";
      exit 1
  end;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 1: ocaml-community/sedlex (MIT) — 1 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w38_ml_ev_sedlex_ir_01",
        split="eval",
        oss_repo="ocaml-community/sedlex",
        repo_files=[
            ("src/compiler/cset.ml", "cset.ml"),
            ("src/compiler/ir.ml", "ir.ml"),
        ],
        driver_code=r"""
let ok_exn = function Ok x -> x | Error e -> failwith e

let () =
  let c_az = Cset.interval (Char.code 'a') (Char.code 'f') in
  let c_dj = Cset.interval (Char.code 'd') (Char.code 'j') in
  let c_u = Cset.union c_az c_dj in
  let c_i = Cset.intersection c_az c_dj in
  let c_d = Cset.difference c_az c_dj in
  let fmt_cset cs =
    "[" ^ String.concat ","
      (List.map (fun (a, b) -> Printf.sprintf "[%d,%d]" a b) (Cset.to_list cs))
    ^ "]"
  in
  let r_dig = Ir.chars (Cset.interval (Char.code '0') (Char.code '9')) in
  let r_let = Ir.chars (Cset.interval (Char.code 'a') (Char.code 'z')) in
  let r_year = ok_exn (Ir.rep r_dig 4 4) in
  let r_tag = ok_exn (Ir.capture "yr" r_year) in
  let r_seq = ok_exn (Ir.seq r_tag (ok_exn (Ir.seq r_let r_dig))) in
  Ir.check_invariant r_seq;
  let fl_seq = match Ir.fixed_length r_seq with Some n -> n | None -> -1 in
  let r_var = ok_exn (Ir.alt r_year (ok_exn (Ir.plus r_dig))) in
  let fl_var = match Ir.fixed_length r_var with Some n -> n | None -> -1 in
  let shadow_err =
    match Ir.capture "yr" r_tag with
    | Ok _ -> "none"
    | Error msg -> msg
  in
  let star_cap_err =
    match Ir.star r_tag with
    | Ok _ -> "none"
    | Error msg -> msg
  in
  Printf.printf
    "{\"union\":%s,\"inter\":%s,\"diff\":%s,\"mem_e_inter\":%b,\"mem_b_inter\":%b,\"fl_seq\":%d,\"fl_var\":%d,\"shown\":%S,\"shadow_err\":%S,\"star_cap_err\":%S}\n"
    (fmt_cset c_u) (fmt_cset c_i) (fmt_cset c_d)
    (Cset.mem (Char.code 'e') c_i) (Cset.mem (Char.code 'b') c_i)
    fl_seq fl_var (Ir.show r_seq) shadow_err star_cap_err
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"union"`, '
            '`"inter"`, `"diff"` (lists of `[lo,hi]` int pairs), `"mem_e_inter"`, `"mem_b_inter"` '
            '(bools), `"fl_seq"`, `"fl_var"` (ints), `"shown"`, `"shadow_err"`, `"star_cap_err"` (strings)).'
        ),
        subtopic="unicode_interval_cset_regex_ir",
    )

    _add_bugfix(
        ev, errs,
        task_id="w38_ml_ev_sedlex_bugfix_02",
        split="eval",
        oss_repo="ocaml-community/sedlex",
        repo_files=[("src/compiler/cset.ml", "cset.ml")],
        bug_file="cset.ml",
        bug_old="if j1 + 1 < i2 then s1 :: union r1 c2",
        bug_new="if j1 < i2 then s1 :: union r1 c2",
        subtopic="interval_coalescing_adjacent_ranges",
        test_driver=r"""
let () =
  let a = Cset.interval 65 67 in
  let b = Cset.interval 68 70 in
  let u = Cset.union a b in
  if Cset.to_list u <> [(65, 70)] then begin
    Printf.eprintf "FAIL: adjacent intervals were not coalesced\n";
    exit 1
  end;
  (* Check round-trip invariant with Cset.of_list *)
  ignore (Cset.of_list (Cset.to_list u));
  let u2 = Cset.union_list [Cset.singleton 10; Cset.singleton 11; Cset.singleton 12; Cset.singleton 20] in
  if Cset.to_list u2 <> [(10, 12); (20, 20)] then begin
    Printf.eprintf "FAIL: union_list failed to coalesce consecutive singletons\n";
    exit 1
  end;
  ignore (Cset.of_list (Cset.to_list u2));
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 2: ocaml-community/yojson (BSD-3-Clause) — 1 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w38_ml_ev_yojson_mucppo_io_01",
        split="eval",
        oss_repo="ocaml-community/yojson",
        repo_files=[("lib/mucppo/mucppo.ml", "mucppo.ml")],
        extra_input_files={
            "defs.cppo.ml": "#define FEATURE_A\n#define FEATURE_B\nlet included_tag = \"defs\"\n",
            "main.cppo.ml": (
                "#include \"defs.cppo.ml\"\n"
                "#ifdef FEATURE_A\n"
                "let a = 1\n"
                "#elif defined FEATURE_B\n"
                "let a = 2\n"
                "#else\n"
                "let a = 3\n"
                "#endif\n"
                "#undef FEATURE_A\n"
                "#ifdef FEATURE_A\n"
                "let b = 10\n"
                "#elif defined FEATURE_B\n"
                "let b = 20\n"
                "#else\n"
                "let b = 30\n"
                "#endif\n"
            ),
        },
        watch_files=["out.ml"],
        args=["-o", "out.ml", "main.cppo.ml"],
        driver_code=r"""
let () =
  let ic = open_in "out.ml" in
  let lines = ref [] in
  let rec rd () =
    match input_line ic with
    | ln -> lines := ln :: !lines; rd ()
    | exception End_of_file -> ()
  in
  rd ();
  close_in ic;
  let ls = List.rev !lines in
  let fmt_ss xs = "[" ^ String.concat "," (List.map (Printf.sprintf "%S") xs) ^ "]" in
  Printf.printf "{\"line_count\":%d,\"lines\":%s}\n" (List.length ls) (fmt_ss ls)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"line_count"` (int) '
            'and `"lines"` (list of preprocessed output lines)), and `"final_files"` (object mapping '
            '`"out.ml"` to its exact written contents).'
        ),
        subtopic="stateful_cppo_preprocessor_file_io",
    )

    _add_bugfix(
        ev, errs,
        task_id="w38_ml_ev_yojson_bugfix_02",
        split="eval",
        oss_repo="ocaml-community/yojson",
        repo_files=[("lib/mucppo/mucppo.ml", "mucppo.ml")],
        bug_file="mucppo.ml",
        bug_old="| x :: xs -> { state = not x.state; was_true = true } :: xs",
        bug_new="| x :: xs -> { state = not x.state; was_true = x.was_true } :: xs",
        extra_input_files={
            "in.cppo.ml": (
                "#define BETA\n"
                "#define GAMMA\n"
                "#ifdef ALPHA\n"
                "branch_alpha\n"
                "#elif defined BETA\n"
                "branch_beta\n"
                "#elif defined GAMMA\n"
                "branch_gamma\n"
                "#else\n"
                "branch_else\n"
                "#endif\n"
            ),
        },
        watch_files=["out.ml"],
        args=["-o", "out.ml", "in.cppo.ml"],
        subtopic="preprocessor_elif_else_state_machine",
        test_driver=r"""
let () =
  let ic = open_in "out.ml" in
  let lines = ref [] in
  let rec rd () =
    match input_line ic with
    | ln -> lines := ln :: !lines; rd ()
    | exception End_of_file -> ()
  in
  rd ();
  close_in ic;
  let got = List.rev !lines in
  if got <> ["branch_beta"] then begin
    Printf.eprintf "FAIL: expected [\"branch_beta\"], got [%s]\n"
      (String.concat "; " (List.map (Printf.sprintf "%S") got));
    exit 1
  end;
  print_endline "WAVE38_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 3: aantron/markup.ml (MIT) — 2 exec
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w38_ml_ev_markup_trie_01",
        split="eval",
        oss_repo="aantron/markup.ml",
        repo_files=[("src/trie.ml", "trie.ml")],
        driver_code=r"""
let lookup trie s =
  let rec step i t =
    if i = String.length s then t
    else step (i + 1) (Trie.advance (Char.code s.[i]) t)
  in
  match Trie.matches (step 0 trie) with
  | Trie.No -> "no"
  | Trie.Prefix -> "prefix"
  | Trie.Yes v -> "yes:" ^ v
  | Trie.Multiple v -> "multiple:" ^ v

let () =
  let t =
    Trie.create ()
    |> Trie.add "amp" "&"
    |> Trie.add "amp;" "&"
    |> Trie.add "lt" "<"
    |> Trie.add "gt" ">"
    |> Trie.add "quot" "\""
  in
  let r_amp = lookup t "amp" in
  let r_lt = lookup t "lt" in
  let r_qu = lookup t "qu" in
  let r_z = lookup t "z" in
  let r_oob = lookup t "!" in
  let mem_words = Trie.guess_memory_usage t in
  Printf.printf
    "{\"amp\":%S,\"lt\":%S,\"qu\":%S,\"z\":%S,\"oob\":%S,\"mem_words\":%d}\n"
    r_amp r_lt r_qu r_z r_oob mem_words
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"amp"`, `"lt"`, '
            '`"qu"`, `"z"`, `"oob"` (strings) and `"mem_words"` (int)).'
        ),
        subtopic="mutable_array_prefix_trie",
    )

    _add_exec(
        ev, errs,
        task_id="w38_ml_ev_markup_trie_io_02",
        split="eval",
        oss_repo="aantron/markup.ml",
        repo_files=[("src/trie.ml", "trie.ml")],
        extra_input_files={
            "dict.txt": "cat=1\ncar=2\ncard=3\ndog=4\n",
            "probes.txt": "ca\ncar\ncard\ncat\ndog\ndo\nbird\n",
        },
        watch_files=["trie_results.txt"],
        driver_code=r"""
let lookup trie s =
  let rec step i t =
    if i = String.length s then t
    else step (i + 1) (Trie.advance (Char.code s.[i]) t)
  in
  match Trie.matches (step 0 trie) with
  | Trie.No -> "no"
  | Trie.Prefix -> "prefix"
  | Trie.Yes v -> Printf.sprintf "yes:%d" v
  | Trie.Multiple v -> Printf.sprintf "multiple:%d" v

let () =
  let ic1 = open_in "dict.txt" in
  let t = ref (Trie.create ()) in
  let rec load () =
    match input_line ic1 with
    | ln ->
        let k, v = Scanf.sscanf ln "%[^=]=%d" (fun k v -> (k, v)) in
        t := Trie.add k v !t;
        load ()
    | exception End_of_file -> ()
  in
  load ();
  close_in ic1;
  let ic2 = open_in "probes.txt" in
  let oc = open_out "trie_results.txt" in
  let hits = ref 0 in
  let prefixes = ref 0 in
  let rec query () =
    match input_line ic2 with
    | q ->
        let res = lookup !t q in
        if String.length res >= 3 && (String.sub res 0 3 = "yes" || String.sub res 0 3 = "mul") then incr hits
        else if res = "prefix" then incr prefixes;
        Printf.fprintf oc "%s -> %s\n" q res;
        query ()
    | exception End_of_file -> ()
  in
  query ();
  close_in ic2;
  close_out oc;
  Printf.printf "{\"hits\":%d,\"prefixes\":%d,\"mem_words\":%d}\n"
    !hits !prefixes (Trie.guess_memory_usage !t)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"hits"`, '
            '`"prefixes"`, `"mem_words"` (ints)), and `"final_files"` (object mapping '
            '`"trie_results.txt"` to its exact written contents).'
        ),
        subtopic="mutable_array_trie_file_io",
    )

    return train, ev, errs
