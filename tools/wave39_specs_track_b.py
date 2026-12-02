#!/usr/bin/env python3
"""Track B specs for Wave 39: Real-OSS Formal Verification & Constraint Repair.

56 train + 12 eval = 68 rows across 4 native formal verification / solver engines
(Lean 4.36, Dafny 4.11, Z3 5.4 SMT-LIB2, Clingo 5.8 ASP) and 22 strictly disjoint
permissive OSS repositories.

Mix of:
  - `wave39_native_bugfix`: repair realistic broken lemmas, loop invariants,
    proof steps, SMT constraints, or ASP rules verified LIVE by native `lean`,
    `dafny verify`, `z3`, or `clingo` with strict anti-cheat and verbatim
    signature/contract preservation!
  - `wave39_exec_json`: live `#eval` / `dafny run` / `z3` / `clingo` execution
    predicting exact semantic JSON (SAT/UNSAT, models, unsat-cores, answer sets,
    optimal costs, verified function outputs).
"""

from __future__ import annotations

import json
import re
from typing import Any

from wave39_boundary_trace_formal_web import (
    TRACK_FORMAL,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _run_safely(
    tasks: list[tuple[str, str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for task_id, split, fn in tasks:
        try:
            row = fn()
            if split == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})
    return train_rows, eval_rows, errors


def _parse_z3_summary(res: dict[str, Any]) -> dict[str, Any]:
    lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip() and ln.strip() != "success"]
    status = "unknown"
    for ln in lines:
        if ln in ("sat", "unsat", "unknown"):
            status = ln
            break
    rest = [ln for ln in lines if ln not in ("sat", "unsat", "unknown")]
    out: dict[str, Any] = {"status": status}
    if rest:
        out["extra"] = " ".join(rest)
    return out


def _parse_clingo_summary(res: dict[str, Any], *, include_sets: bool = True, max_sets: int = 8) -> dict[str, Any]:
    data = json.loads(res["stdout"])
    result = str(data.get("Result") or "")
    models_info = data.get("Models") or {}
    num_models = int(models_info.get("Number", 0))
    calls = data.get("Call") or []
    wits = (calls[0].get("Witnesses") or []) if calls else []
    out: dict[str, Any] = {
        "result": result,
        "models": num_models,
    }
    if "Costs" in models_info:
        out["optimum"] = models_info["Costs"]
    elif wits and "Costs" in wits[-1]:
        out["optimum"] = wits[-1]["Costs"]
    if include_sets and wits:
        if result == "OPTIMUM FOUND":
            # Take optimal witness(es)
            opt_wits = [w for w in wits if w.get("Costs") == out.get("optimum")] or [wits[-1]]
            sets = sorted(sorted(w.get("Value") or []) for w in opt_wits)
        else:
            sets = sorted(sorted(w.get("Value") or []) for w in wits)
        out["answer_sets"] = sets[:max_sets]
    return out


def _strip_smt_exit(src: str) -> str:
    return re.sub(r"\(\s*exit\s*\)\s*$", "", src.strip()).strip() + "\n"


# ---------------------------------------------------------------------------
# 1. LEAN 4 (14 train [10 bugfix + 4 exec] / 3 eval [2 bugfix + 1 exec])
# ---------------------------------------------------------------------------

def _lean_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: leanprover/human-eval-lean (5 bugfix + 2 exec) ----
    repo_he = "leanprover/human-eval-lean"
    he_bugfixes = [
        (
            "w39_b_lean_he23_bf",
            "HumanEvalLean/HumanEval23.lean",
            "theorem strlen_eq {s : String} : strlen s = s.toList.length := by\n  simp [strlen, ← Std.Iter.length_toList_eq_length]",
            "theorem strlen_eq {s : String} : strlen s = s.toList.length := by\n  rfl",
            ["theorem strlen_eq {s : String} : strlen s = s.toList.length := by"],
            "lean_string_len_proof",
        ),
        (
            "w39_b_lean_he35_bf",
            "HumanEvalLean/HumanEval35.lean",
            "theorem maxElement_le_iff {xs : Array Int} {y : Int} (h : xs ≠ #[]) :\n    maxElement xs ≤ y ↔ ∀ x ∈ xs, x ≤ y := by\n  simp [maxElement, Array.max?_eq_some_max h, Array.max_le_iff]",
            "theorem maxElement_le_iff {xs : Array Int} {y : Int} (h : xs ≠ #[]) :\n    maxElement xs ≤ y ↔ ∀ x ∈ xs, x ≤ y := by\n  simp [maxElement]",
            ["theorem maxElement_le_iff {xs : Array Int} {y : Int} (h : xs ≠ #[]) :", "maxElement xs ≤ y ↔ ∀ x ∈ xs, x ≤ y := by"],
            "lean_array_max_proof",
        ),
        (
            "w39_b_lean_he42_bf",
            "HumanEvalLean/HumanEval42.lean",
            "theorem getElem_incrList {i : Nat} {h : i < (incrList xs).length} :\n    (incrList xs)[i] = xs[i]'(by grind) + 1 := by\n  grind [incrList]",
            "theorem getElem_incrList {i : Nat} {h : i < (incrList xs).length} :\n    (incrList xs)[i] = xs[i]'(by grind) + 1 := by\n  rfl",
            ["theorem getElem_incrList {i : Nat} {h : i < (incrList xs).length} :", "(incrList xs)[i] = xs[i]'(by grind) + 1 := by"],
            "lean_list_map_index_proof",
        ),
        (
            "w39_b_lean_he13_bf",
            "HumanEvalLean/HumanEval13.lean",
            "theorem Int.gcd_le_of_dvd {a b : Int} {c : Nat}\n    (h : (c : Int) ∣ a ∧ (c : Int) ∣ b) (hpos : 0 < a ∨ 0 < b) :\n    c ≤ a.gcd b := by\n  apply Nat.le_of_dvd <;> grind [Int.dvd_gcd_iff]",
            "theorem Int.gcd_le_of_dvd {a b : Int} {c : Nat}\n    (h : (c : Int) ∣ a ∧ (c : Int) ∣ b) (hpos : 0 < a ∨ 0 < b) :\n    c ≤ a.gcd b := by\n  omega",
            ["theorem Int.gcd_le_of_dvd {a b : Int} {c : Nat}", "c ≤ a.gcd b := by"],
            "lean_gcd_divisibility_proof",
        ),
        (
            "w39_b_lean_he27_bf",
            "HumanEvalLean/HumanEval27.lean",
            "theorem isUpper_flipCase {c : Char} : c.flipCase.isUpper ↔ c.isLower := by\n  grind [flipCase, isUpper, isLower, toUpper, toLower]",
            "theorem isUpper_flipCase {c : Char} : c.flipCase.isUpper ↔ c.isLower := by\n  simp [flipCase]",
            ["theorem isUpper_flipCase {c : Char} : c.flipCase.isUpper ↔ c.isLower := by"],
            "lean_char_case_proof",
        ),
    ]
    for tid, rel, old, new, reqs, sub in he_bugfixes:
        def _make(tid=tid, rel=rel, old=old, new=new, reqs=reqs, sub=sub):
            src = read_repo_file("B_lean", repo_he, rel)
            fname = rel.split("/")[-1]
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="lean",
                bucket="B_lean",
                oss_repo=repo_he,
                oss_files=[rel],
                clean_workspace_files={fname: src},
                bug_file=fname,
                bug_old=old,
                bug_new=new,
                run_config={"entry": fname},
                expected_stdout_mode="verify_only",
                required_substrings=reqs,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # 2 Lean exec_json rows from human-eval-lean (#eval JSON!)
    def _he101_exec():
        src = read_repo_file("B_lean", repo_he, "HumanEvalLean/HumanEval101.lean")
        drv = """module
import all HumanEval101
def jsonArr (xs : Array String) : String :=
  "[" ++ String.intercalate "," (xs.toList.map fun s => "\\"" ++ s ++ "\\"") ++ "]"
#eval IO.println ("{\\"c1\\":" ++ jsonArr (wordsString "Hi, my name is John") ++
  ",\\"c2\\":" ++ jsonArr (wordsString "One, two, three, four") ++
  ",\\"c3\\":" ++ jsonArr (wordsString "  ,  alpha,,beta ") ++ "}")
"""
        return build_exec_row(
            task_id="w39_b_lean_he101_exec",
            split="train",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_he,
            oss_files=["HumanEvalLean/HumanEval101.lean"],
            workspace_files={"HumanEval101.lean": src, "Driver.lean": drv},
            run_config={"entry": "Driver.lean"},
            schema_description='JSON object `{"c1": list[str], "c2": list[str], "c3": list[str]}`.',
            subtopic="lean_eval_words_string",
        )
    tasks.append(("w39_b_lean_he101_exec", "train", _he101_exec))

    def _he102_exec():
        src = read_repo_file("B_lean", repo_he, "HumanEvalLean/HumanEval102.lean")
        drv = """module
import all HumanEval102
#eval IO.println ("{\\"r1\\":" ++ toString (chooseNum 12 15) ++
  ",\\"r2\\":" ++ toString (chooseNum 13 12) ++
  ",\\"r3\\":" ++ toString (chooseNum 7 7) ++
  ",\\"r4\\":" ++ toString (chooseNum 8 8) ++
  ",\\"r5\\":" ++ toString (chooseNum 33 12354) ++ "}")
"""
        return build_exec_row(
            task_id="w39_b_lean_he102_exec",
            split="train",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_he,
            oss_files=["HumanEvalLean/HumanEval102.lean"],
            workspace_files={"HumanEval102.lean": src, "Driver.lean": drv},
            run_config={"entry": "Driver.lean"},
            schema_description='JSON object `{"r1": int, "r2": int, "r3": int, "r4": int, "r5": int}`.',
            subtopic="lean_eval_choose_num",
        )
    tasks.append(("w39_b_lean_he102_exec", "train", _he102_exec))

    # ---- Train Repo 2: marcusrossel/verified-compiler (3 bugfix + 1 exec) ----
    repo_vc = "marcusrossel/verified-compiler"
    vc_src = read_repo_file("B_lean", repo_vc, "VerifiedCompiler.lean")
    vc_bugfixes = [
        (
            "w39_b_lean_vc_ite_bf",
            "theorem ite_congr (hc : c₁ ~ c₂) (hp : p₁ ~ p₂) (hn : n₁ ~ n₂) : ite c₁ p₁ n₁ ~ ite c₂ p₂ n₂ := by\n  rw [Equiv, eval, eval, hc, hp, hn]",
            "theorem ite_congr (hc : c₁ ~ c₂) (hp : p₁ ~ p₂) (hn : n₁ ~ n₂) : ite c₁ p₁ n₁ ~ ite c₂ p₂ n₂ := by\n  rw [Equiv, eval, hc]",
            ["theorem ite_congr (hc : c₁ ~ c₂) (hp : p₁ ~ p₂) (hn : n₁ ~ n₂) : ite c₁ p₁ n₁ ~ ite c₂ p₂ n₂ := by"],
            "lean_compiler_ite_congr",
        ),
        (
            "w39_b_lean_vc_cf_bf",
            "theorem constFold_equiv (t : Term τ) : t ~ constFold t := by\n  induction t\n  case val v => rfl\n  case ite hc hp hn => exact Equiv.ite_congr hc hp hn\n  case and lhs rhs hl hr =>\n    unfold constFold\n    cases lhs <;> cases rhs\n    case val.val v₁ v₂ => cases v₁; cases v₂; cases ‹Bool› <;> cases ‹Bool› <;> simp\n    all_goals simp only [Equiv.and_congr hl hr]",
            "theorem constFold_equiv (t : Term τ) : t ~ constFold t := by\n  induction t\n  case val v => rfl\n  case ite hc hp hn => exact Equiv.ite_congr hc hp hn\n  case and lhs rhs hl hr =>\n    simp only [constFold]",
            ["theorem constFold_equiv (t : Term τ) : t ~ constFold t := by"],
            "lean_compiler_constfold_equiv",
        ),
        (
            "w39_b_lean_vc_goto_bf",
            "theorem goto_decreasing {p : Program} (h : p.goto offset = some p') : p'.length ≤ p.length := by\n  induction p generalizing offset <;> cases offset <;> simp_all [goto]\n  case cons.succ hi _ => exact Nat.le_succ_of_le (hi h)",
            "theorem goto_decreasing {p : Program} (h : p.goto offset = some p') : p'.length ≤ p.length := by\n  cases offset <;> simp_all [goto]",
            ["theorem goto_decreasing {p : Program} (h : p.goto offset = some p') : p'.length ≤ p.length := by"],
            "lean_compiler_goto_decreasing",
        ),
    ]
    for tid, old, new, reqs, sub in vc_bugfixes:
        def _make(tid=tid, old=old, new=new, reqs=reqs, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="lean",
                bucket="B_lean",
                oss_repo=repo_vc,
                oss_files=["VerifiedCompiler.lean"],
                clean_workspace_files={"VerifiedCompiler.lean": vc_src},
                bug_file="VerifiedCompiler.lean",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "VerifiedCompiler.lean"},
                expected_stdout_mode="verify_only",
                required_substrings=reqs,
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "train", _make))

    def _vc_exec():
        drv = """import VerifiedCompiler
def t1 : Term .nat := .ite (.and (.val (.bool true)) (.val (.bool false))) (.val (.nat 10)) (.val (.nat 42))
def t2 : Term .nat := .ite (.and (.val (.bool true)) (.val (.bool true))) (.val (.nat 99)) (.val (.nat 7))
def p1 : Program := t1.lower
def p2 : Program := t2.lower
def showOptStack : Option Stack → String
  | none => "null"
  | some xs => "[" ++ String.intercalate "," (xs.map toString) ++ "]"
#eval IO.println ("{\\"eval1\\":" ++ toString (Term.eval t1).toNat ++
  ",\\"eval2\\":" ++ toString (Term.eval t2).toNat ++
  ",\\"prog1_len\\":" ++ toString p1.length ++
  ",\\"exec1\\":" ++ showOptStack (Program.exec p1 []) ++
  ",\\"exec2\\":" ++ showOptStack (Program.exec p2 []) ++ "}")
"""
        return build_exec_row(
            task_id="w39_b_lean_vc_exec",
            split="train",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_vc,
            oss_files=["VerifiedCompiler.lean"],
            workspace_files={"VerifiedCompiler.lean": vc_src, "Driver.lean": drv},
            run_config={"entry": "Driver.lean"},
            schema_description='JSON object `{"eval1": int, "eval2": int, "prog1_len": int, "exec1": list[int], "exec2": list[int]}`.',
            subtopic="lean_eval_verified_compiler",
        )
    tasks.append(("w39_b_lean_vc_exec", "train", _vc_exec))

    # ---- Train Repo 3: MichaelMMacLeod/SortingNetworkTools (1 bugfix + 1 exec) ----
    repo_snt = "MichaelMMacLeod/SortingNetworkTools"
    def _snt_bf():
        src = read_repo_file("B_lean", repo_snt, "SortingNetworkTools/ExtraTheorems.lean")
        return build_bugfix_row(
            task_id="w39_b_lean_snt_bf",
            split="train",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_snt,
            oss_files=["SortingNetworkTools/ExtraTheorems.lean"],
            clean_workspace_files={"ExtraTheorems.lean": src},
            bug_file="ExtraTheorems.lean",
            bug_old="  refine (USize.lt_ofNat_iff ?_).mp h₂\n  exact h₁",
            bug_new="  exact h₂",
            run_config={"entry": "ExtraTheorems.lean"},
            expected_stdout_mode="verify_only",
            required_substrings=[
                "theorem toNat_lt_size_of_lt_usize_of_lt_size_USize",
                ": i.toNat < xs.size := by",
            ],
            subtopic="lean_usize_bounds_proof",
        )
    tasks.append(("w39_b_lean_snt_bf", "train", _snt_bf))

    def _snt_exec():
        src = read_repo_file("B_lean", repo_snt, "SortingNetworkTools/LFSR.lean")
        drv = """import LFSR
def s0 : UInt64 := 0x1
def s1 := LFSR.rand 4 s0
def s2 := LFSR.rand 4 s1
def s3 := LFSR.rand 4 s2
def s4 := LFSR.rand 4 s3
#eval IO.println ("{\\"seq\\":[" ++ String.intercalate "," ([s1, s2, s3, s4].map (fun x => toString x.toNat)) ++
  "],\\"coeffs_count\\":" ++ toString coefficients.size ++ "}")
"""
        return build_exec_row(
            task_id="w39_b_lean_snt_exec",
            split="train",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_snt,
            oss_files=["SortingNetworkTools/LFSR.lean"],
            workspace_files={"LFSR.lean": src, "Driver.lean": drv},
            run_config={"entry": "Driver.lean"},
            schema_description='JSON object `{"seq": list[int], "coeffs_count": int}`.',
            subtopic="lean_eval_lfsr",
        )
    tasks.append(("w39_b_lean_snt_exec", "train", _snt_exec))

    # ---- Train Repo 4: janmasrovira/prim-parser (1 bugfix) ----
    repo_pp = "janmasrovira/prim-parser"
    def _pp_bf():
        src = read_repo_file("B_lean", repo_pp, "PrimParser/BytesWindow.lean")
        return build_bugfix_row(
            task_id="w39_b_lean_primparser_bf",
            split="train",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_pp,
            oss_files=["PrimParser/BytesWindow.lean"],
            clean_workspace_files={"BytesWindow.lean": src},
            bug_file="BytesWindow.lean",
            bug_old="  rw [← ByteArray.extract_add_one (i := b.start) (by omega), ByteArray.extract_append_extract]\n  congr <;> omega",
            bug_new="  congr <;> omega",
            run_config={"entry": "BytesWindow.lean"},
            expected_stdout_mode="verify_only",
            required_substrings=[
                "theorem BytesWindow.toByteArray_succ (b : BytesWindow (w + 1))",
                ": b.toByteArray = [b[0]].toByteArray ++ (b.narrow 1 w).toByteArray := by",
            ],
            subtopic="lean_bytearray_window_proof",
        )
    tasks.append(("w39_b_lean_primparser_bf", "train", _pp_bf))

    # ---- Eval Repo 1: jlebar/vir (2 bugfix) ----
    repo_vir = "jlebar/vir"
    vir_src = read_repo_file("B_lean", repo_vir, "Vir/Data/FiniteMeasure.lean")
    vir_bugfixes = [
        (
            "w39_b_lean_eval_vir_foldl_bf",
            "theorem foldl_and_true_eq_all (items : List α) (p : α → Bool) :\n    items.foldl (fun acc item => acc && p item) true = items.all p := by\n  induction items with\n  | nil => rfl\n  | cons hd tl ih =>\n    simp [List.foldl, List.all]\n    by_cases hp : p hd = true\n    · simp [hp, ih]\n    · simp [hp, foldl_and_false]",
            "theorem foldl_and_true_eq_all (items : List α) (p : α → Bool) :\n    items.foldl (fun acc item => acc && p item) true = items.all p := by\n  induction items with\n  | nil => rfl\n  | cons hd tl ih =>\n    simp [List.foldl, List.all, ih]",
            [
                "theorem foldl_and_true_eq_all (items : List α) (p : α → Bool) :",
                "items.foldl (fun acc item => acc && p item) true = items.all p := by",
            ],
            "lean_eval_vir_foldl_induction",
        ),
        (
            "w39_b_lean_eval_vir_filter_bf",
            "theorem length_filter_lt_of_beq_false {α : Type} [BEq α] [LawfulBEq α]\n    {p : α → Bool} {items : List α}\n    (h : (items == items.filter p) ≠ true) :\n    (items.filter p).length < items.length := by\n  apply Nat.lt_of_le_of_ne (List.length_filter_le p items)\n  intro hlen\n  apply h\n  rw [beq_iff_eq, eq_comm, List.filter_eq_self]\n  exact List.length_filter_eq_length_iff.mp hlen",
            "theorem length_filter_lt_of_beq_false {α : Type} [BEq α] [LawfulBEq α]\n    {p : α → Bool} {items : List α}\n    (h : (items == items.filter p) ≠ true) :\n    (items.filter p).length < items.length := by\n  apply Nat.lt_of_le_of_ne (List.length_filter_le p items)\n  intro hlen\n  exact h rfl",
            [
                "theorem length_filter_lt_of_beq_false {α : Type} [BEq α] [LawfulBEq α]",
                "(items.filter p).length < items.length := by",
            ],
            "lean_eval_vir_filter_measure",
        ),
    ]
    for tid, old, new, reqs, sub in vir_bugfixes:
        def _make(tid=tid, old=old, new=new, reqs=reqs, sub=sub):
            return build_bugfix_row(
                task_id=tid,
                split="eval",
                track=TRACK_FORMAL,
                language="lean",
                bucket="B_lean",
                oss_repo=repo_vir,
                oss_files=["Vir/Data/FiniteMeasure.lean"],
                clean_workspace_files={"FiniteMeasure.lean": vir_src},
                bug_file="FiniteMeasure.lean",
                bug_old=old,
                bug_new=new,
                run_config={"entry": "FiniteMeasure.lean"},
                expected_stdout_mode="verify_only",
                required_substrings=reqs,
                subtopic=sub,
                repair_mode="json_patch",
            )
        tasks.append((tid, "eval", _make))

    # ---- Eval Repo 2: Volland/agent.lean (1 exec_json) ----
    repo_ag = "Volland/agent.lean"
    def _ag_exec():
        src = read_repo_file("B_lean", repo_ag, "AgentLean/Sha256.lean")
        drv = """import Sha256
open AgentLean.Sha256
def hEmpty := hexOf ""
def hAbc := hexOf "abc"
#eval IO.println ("{\\"empty_prefix\\":\\"" ++ (hEmpty.take 16) ++
  "\\",\\"abc_prefix\\":\\"" ++ (hAbc.take 16) ++
  "\\",\\"digest_len\\":" ++ toString hEmpty.length ++
  ",\\"rotr_test\\":" ++ toString (rotr 0x80000001 1).toNat ++ "}")
"""
        return build_exec_row(
            task_id="w39_b_lean_eval_sha256_exec",
            split="eval",
            track=TRACK_FORMAL,
            language="lean",
            bucket="B_lean",
            oss_repo=repo_ag,
            oss_files=["AgentLean/Sha256.lean"],
            workspace_files={"Sha256.lean": src, "Driver.lean": drv},
            run_config={"entry": "Driver.lean"},
            schema_description='JSON object `{"empty_prefix": str, "abc_prefix": str, "digest_len": int, "rotr_test": int}`.',
            subtopic="lean_eval_sha256",
        )
    tasks.append(("w39_b_lean_eval_sha256_exec", "eval", _ag_exec))

    return tasks


# ---------------------------------------------------------------------------
# 2. DAFNY 4 (14 train [10 bugfix + 4 exec] / 3 eval [2 bugfix + 1 exec])
# ---------------------------------------------------------------------------

def _dafny_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: Maokami/dafny-hoare-intro (4 bugfix) ----
    repo_mh = "Maokami/dafny-hoare-intro"
    mh_bugfixes = [
        (
            "w39_b_dfy_arraysum_bf",
            "ArraySum.dfy",
            "    invariant sum == PrefixSum(a, i)\n    decreases a.Length - i",
            "    decreases a.Length - i",
            ["method ArraySum(a: array<int>) returns (sum: int)", "ensures sum == PrefixSum(a, a.Length)"],
            "dafny_loop_invariant_sum",
        ),
        (
            "w39_b_dfy_bsearch_bf",
            "BinarySearch.dfy",
            "    invariant forall k :: (0 <= k < lo || hi <= k < a.Length) ==> a[k] != target",
            "    invariant forall k :: 0 <= k < lo ==> a[k] != target",
            [
                "method BinarySearch(a: array<int>, target: int) returns (index: int)",
                "ensures index == -1 || (0 <= index < a.Length && a[index] == target)",
                "ensures index == -1 ==> forall k :: 0 <= k < a.Length ==> a[k] != target",
            ],
            "dafny_bsearch_invariant",
        ),
        (
            "w39_b_dfy_fact_bf",
            "Factorial.dfy",
            "  if n == 0 then 1 else n * Factorial(n - 1)",
            "  if n == 0 then 0 else n * Factorial(n - 1)",
            ["lemma FactorialPositive(n: nat)", "ensures Factorial(n) > 0"],
            "dafny_recursive_lemma",
        ),
        (
            "w39_b_dfy_countto_bf",
            "CountTo.dfy",
            "    invariant 0 <= i <= n\n    decreases n - i",
            "    invariant i >= 0\n    decreases n - i",
            ["method CountTo(n: nat) returns (i: nat)", "ensures i == n"],
            "dafny_upper_bound_invariant",
        ),
    ]
    for tid, fname, old, new, reqs, sub in mh_bugfixes:
        def _make(tid=tid, fname=fname, old=old, new=new, reqs=reqs, sub=sub):
            src = read_repo_file("B_dafny", repo_mh, fname)
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="dafny",
                bucket="B_dafny",
                oss_repo=repo_mh,
                oss_files=[fname],
                clean_workspace_files={fname: src},
                bug_file=fname,
                bug_old=old,
                bug_new=new,
                run_config={"entry": fname, "dafny_mode": "verify"},
                expected_stdout_mode="verify_only",
                required_substrings=reqs,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 2: sun-wendy/DafnyBench (3 bugfix + 1 exec) ----
    repo_db = "sun-wendy/DafnyBench"
    db_bugfixes = [
        (
            "w39_b_dfy_db_bsearch_bf",
            "DafnyBench/dataset/ground_truth/630-dafny_tmp_tmpz2kokaiq_Solution.dfy",
            "Solution.dfy",
            "        invariant x !in a[..low] && x !in a[high + 1..]",
            "        invariant x !in a[..low]",
            [
                "method BinarySearch(a: array<int>, x: int) returns (index: int)",
                "ensures 0 <= index < a.Length ==> a[index] == x",
                "ensures index == -1 ==> forall i : int :: 0 <= i < a.Length ==> a[i] != x",
            ],
            "dafny_db_bsearch_slice_inv",
        ),
        (
            "w39_b_dfy_db_bubble_bf",
            "DafnyBench/dataset/ground_truth/CS494-final-project_tmp_tmp7nof55uq_bubblesort.dfy",
            "bubblesort.dfy",
            "      invariant sorted(a, j, i+1); // then makes sure from a[j] - a[i+1] is sorted\n      invariant pivot(a, i+1, j); // important for ensuring that each computation is correct after swapping",
            "      invariant sorted(a, j, i+1); // then makes sure from a[j] - a[i+1] is sorted",
            [
                "method BubbleSort (a: array<int>)",
                "ensures sorted(a, 0, a.Length);",
                "ensures multiset(a[..]) == multiset(old(a[..]));",
            ],
            "dafny_db_bubblesort_pivot_inv",
        ),
        (
            "w39_b_dfy_db_fromarr_bf",
            "DafnyBench/dataset/ground_truth/CVS-handout1_tmp_tmptm52no3k_2.dfy",
            "list_from_array.dfy",
            "    invariant forall j: int :: i < j < a.Length ==> at(l,j-i-1) == a[j]\n    invariant forall x :: mem(l, x) ==> exists k: int :: i < k < a.Length && a[k] == x",
            "    invariant forall j: int :: i < j < a.Length ==> at(l,j-i-1) == a[j]",
            [
                "method from_array<T>(a: array<T>) returns (l: List<T>)",
                "ensures length(l) == a.Length",
                "ensures forall x :: mem(l, x) ==> exists i: int :: 0 <= i < length(l) && a[i] == x",
            ],
            "dafny_db_list_membership_inv",
        ),
    ]
    for tid, rel, fname, old, new, reqs, sub in db_bugfixes:
        def _make(tid=tid, rel=rel, fname=fname, old=old, new=new, reqs=reqs, sub=sub):
            src = read_repo_file("B_dafny", repo_db, rel)
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="dafny",
                bucket="B_dafny",
                oss_repo=repo_db,
                oss_files=[rel],
                clean_workspace_files={fname: src},
                bug_file=fname,
                bug_old=old,
                bug_new=new,
                run_config={"entry": fname, "dafny_mode": "verify"},
                expected_stdout_mode="verify_only",
                required_substrings=reqs,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    def _db_exec():
        rel = "DafnyBench/dataset/ground_truth/630-dafny_tmp_tmpz2kokaiq_Solution.dfy"
        src = read_repo_file("B_dafny", repo_db, rel)
        drv = """include "Solution.dfy"
method Main() {
  var a := new int[6] [2, 5, 9, 14, 21, 30];
  var r1 := BinarySearch(a, 14);
  var r2 := BinarySearch(a, 2);
  var r3 := BinarySearch(a, 30);
  var r4 := BinarySearch(a, 10);
  print "{\\"r1\\":", r1, ",\\"r2\\":", r2, ",\\"r3\\":", r3, ",\\"r4\\":", r4, "}\\n";
}
"""
        return build_exec_row(
            task_id="w39_b_dfy_db_bsearch_exec",
            split="train",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_db,
            oss_files=[rel],
            workspace_files={"Solution.dfy": src, "Driver.dfy": drv},
            run_config={"entry": "Driver.dfy", "dafny_mode": "run"},
            schema_description='JSON object `{"r1": int, "r2": int, "r3": int, "r4": int}`.',
            subtopic="dafny_run_bsearch",
        )
    tasks.append(("w39_b_dfy_db_bsearch_exec", "train", _db_exec))

    # ---- Train Repo 3: dafny-lang/miniF2F (2 bugfix) ----
    repo_m2f = "dafny-lang/miniF2F"
    m2f_defs = read_repo_file("B_dafny", repo_m2f, "dataset/definitions.dfy")
    m2f_cs = read_repo_file("B_dafny", repo_m2f, "dataset/example_solutions/cauchy_schwarz.dfy").replace('include "../library.dfy"\n', '')
    m2f_func = read_repo_file("B_dafny", repo_m2f, "dataset/example_solutions/functional.dfy").replace('include "../library.dfy"\n', '')

    def _m2f_cs_bf():
        return build_bugfix_row(
            task_id="w39_b_dfy_m2f_cauchy_bf",
            split="train",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_m2f,
            oss_files=["dataset/definitions.dfy", "dataset/example_solutions/cauchy_schwarz.dfy"],
            clean_workspace_files={
                "definitions.dfy": m2f_defs,
                "solutions/cauchy_schwarz.dfy": m2f_cs,
            },
            bug_file="solutions/cauchy_schwarz.dfy",
            bug_old="  assert sum_of_squares >= 0.0;",
            bug_new="  assert sum_of_squares <= 0.0;",
            run_config={"entry": "solutions/cauchy_schwarz.dfy", "dafny_mode": "verify"},
            expected_stdout_mode="verify_only",
            required_substrings=[
                "lemma cauchy_schwarz_four_terms(x1: real, x2: real, x3: real, x4: real, y1: real, y2: real, y3: real, y4: real)",
                "lemma algebra_amgm_sumasqdivbgeqsuma(a: real, b: real, c: real, d: real)",
            ],
            subtopic="dafny_minif2f_cauchy_schwarz",
            repair_mode="json_patch",
        )
    tasks.append(("w39_b_dfy_m2f_cauchy_bf", "train", _m2f_cs_bf))

    def _m2f_func_bf():
        target_line = next(ln for ln in m2f_func.splitlines() if "assert " in ln and ";" in ln)
        return build_bugfix_row(
            task_id="w39_b_dfy_m2f_functional_bf",
            split="train",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_m2f,
            oss_files=["dataset/definitions.dfy", "dataset/example_solutions/functional.dfy"],
            clean_workspace_files={
                "definitions.dfy": m2f_defs,
                "solutions/functional.dfy": m2f_func,
            },
            bug_file="solutions/functional.dfy",
            bug_old=target_line,
            bug_new="  assert f(1, 1) == 1.0;",
            run_config={"entry": "solutions/functional.dfy", "dafny_mode": "verify"},
            expected_stdout_mode="verify_only",
            required_substrings=["lemma aime_1988_p8(f: nat -> nat -> real)"],
            subtopic="dafny_minif2f_functional",
            repair_mode="json_patch",
        )
    tasks.append(("w39_b_dfy_m2f_functional_bf", "train", _m2f_func_bf))

    # ---- Train Repo 4: hath995/ramdaf (1 bugfix + 3 exec) ----
    repo_ram = "hath995/ramdaf"
    ram_str = read_repo_file("B_dafny", repo_ram, "src/String.dfy")
    def _ram_bf():
        return build_bugfix_row(
            task_id="w39_b_dfy_ramdaf_split_bf",
            split="train",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_ram,
            oss_files=["src/String.dfy"],
            clean_workspace_files={"String.dfy": ram_str},
            bug_file="String.dfy",
            bug_old="      assert forall j :: 1 <= j <= |s| ==> s[j..] == s[1..][j - 1..];",
            bug_new="      // removed slice-shift lemma assertion",
            run_config={"entry": "String.dfy", "dafny_mode": "verify"},
            expected_stdout_mode="verify_only",
            required_substrings=[
                "function split(sep: string, s: string): seq<string>",
                "ensures |sep| > 0 && |split(sep, s)| == 1 ==> forall j :: 0 <= j <= |s| ==> !(sep <= s[j..])",
            ],
            subtopic="dafny_ramdaf_string_split_proof",
            repair_mode="json_patch",
        )
    tasks.append(("w39_b_dfy_ramdaf_split_bf", "train", _ram_bf))

    ram_exec_cases = [
        (
            "w39_b_dfy_ramdaf_exec_01",
            "dafny_run_ramdaf_case_trim",
            """include "String.dfy"
method Main() {
  var u := Ramdaf.String.toUpper("Abc-123!xyz");
  var l := Ramdaf.String.toLower("HeLLo_W39");
  var t := Ramdaf.String.trim("  \\t trimmed \\n ");
  print "{\\"upper\\":\\"", u, "\\",\\"lower\\":\\"", l, "\\",\\"trim\\":\\"", t, "\\"}\\n";
}
""",
        ),
        (
            "w39_b_dfy_ramdaf_exec_02",
            "dafny_run_ramdaf_replace",
            """include "String.dfy"
method Main() {
  var r1 := Ramdaf.String.replace("foo", "bar", "foo foo foo");
  var r2 := Ramdaf.String.replace("ab", "[$&]", "xxabyyab");
  var r3 := Ramdaf.String.replace("z", "Z", "hello");
  print "{\\"r1\\":\\"", r1, "\\",\\"r2\\":\\"", r2, "\\",\\"r3\\":\\"", r3, "\\"}\\n";
}
""",
        ),
        (
            "w39_b_dfy_ramdaf_exec_03",
            "dafny_run_ramdaf_split",
            """include "String.dfy"
method Main() {
  var p1 := Ramdaf.String.split(",", "a,bb,ccc");
  var p2 := Ramdaf.String.split("--", "x--y----z");
  var p3 := Ramdaf.String.split(":", "nosep");
  print "{\\"n1\\":", |p1|, ",\\"p1_1\\":\\"", p1[1], "\\",\\"n2\\":", |p2|, ",\\"p2_2\\":\\"", p2[2], "\\",\\"n3\\":", |p3|, "}\\n";
}
""",
        ),
    ]
    for tid, sub, drv in ram_exec_cases:
        def _make(tid=tid, sub=sub, drv=drv):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="dafny",
                bucket="B_dafny",
                oss_repo=repo_ram,
                oss_files=["src/String.dfy"],
                workspace_files={"String.dfy": ram_str, "Driver.dfy": drv},
                run_config={"entry": "Driver.dfy", "dafny_mode": "run"},
                schema_description="Exact flat JSON object printed by `Driver.dfy`.",
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Eval Repo 1: Nicols0Mart/sorting-algorithms-dafny (1 bugfix + 1 exec) ----
    repo_ns = "Nicols0Mart/sorting-algorithms-dafny"
    ns_props = read_repo_file("B_dafny", repo_ns, "SortingProperties.dfy")
    ns_bubble = read_repo_file("B_dafny", repo_ns, "BubbleSort.dfy")
    ns_select = read_repo_file("B_dafny", repo_ns, "SelectionSort.dfy")

    def _ns_eval_bf():
        return build_bugfix_row(
            task_id="w39_b_dfy_eval_bubble_bf",
            split="eval",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_ns,
            oss_files=["SortingProperties.dfy", "BubbleSort.dfy"],
            clean_workspace_files={"SortingProperties.dfy": ns_props, "BubbleSort.dfy": ns_bubble},
            bug_file="BubbleSort.dfy",
            bug_old="            invariant isMaxOf(a[..], 0, j, j-1)",
            bug_new="            invariant j >= 1",
            run_config={"entry": "BubbleSort.dfy", "dafny_mode": "verify"},
            expected_stdout_mode="verify_only",
            required_substrings=[
                "method BubbleSort(a: array<int>)",
                "ensures isPermutation(a[..], old(a[..]))",
                "ensures isSorted(a[..])",
            ],
            subtopic="dafny_eval_bubblesort_max_inv",
            repair_mode="json_patch",
        )
    tasks.append(("w39_b_dfy_eval_bubble_bf", "eval", _ns_eval_bf))

    def _ns_eval_exec():
        drv = """include "SelectionSort.dfy"
method Main() {
  var a := new int[5] [9, 3, 7, 1, 5];
  SelectionSort(a);
  print "{\\"sorted\\":[", a[0], ",", a[1], ",", a[2], ",", a[3], ",", a[4], "],\\"min\\":", a[0], ",\\"max\\":", a[4], "}\\n";
}
"""
        return build_exec_row(
            task_id="w39_b_dfy_eval_select_exec",
            split="eval",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_ns,
            oss_files=["SortingProperties.dfy", "SelectionSort.dfy"],
            workspace_files={"SortingProperties.dfy": ns_props, "SelectionSort.dfy": ns_select, "Driver.dfy": drv},
            run_config={"entry": "Driver.dfy", "dafny_mode": "run"},
            schema_description='JSON object `{"sorted": list[int], "min": int, "max": int}`.',
            subtopic="dafny_eval_run_selectionsort",
        )
    tasks.append(("w39_b_dfy_eval_select_exec", "eval", _ns_eval_exec))

    # ---- Eval Repo 2: fikresekhel/formal-guarantees (1 bugfix) ----
    repo_fg = "fikresekhel/formal-guarantees"
    def _fg_eval_bf():
        rel = "overflow-the-hidden-mode/03_checked_deposit.dfy"
        src = read_repo_file("B_dafny", repo_fg, rel)
        return build_bugfix_row(
            task_id="w39_b_dfy_eval_overflow_bf",
            split="eval",
            track=TRACK_FORMAL,
            language="dafny",
            bucket="B_dafny",
            oss_repo=repo_fg,
            oss_files=[rel],
            clean_workspace_files={"checked_deposit.dfy": src},
            bug_file="checked_deposit.dfy",
            bug_old="  if balance + amount >= balance {",
            bug_new="  if amount >= 0 {",
            run_config={"entry": "checked_deposit.dfy", "dafny_mode": "verify"},
            expected_stdout_mode="verify_only",
            required_substrings=[
                "method Deposit(balance: u64, amount: u64) returns (newBalance: u64, ok: bool)",
                "ensures ok ==> newBalance == balance + amount",
                "ensures ok ==> balance <= newBalance",
                "ensures !ok ==> newBalance == balance",
            ],
            subtopic="dafny_eval_bv64_overflow_proof",
        )
    tasks.append(("w39_b_dfy_eval_overflow_bf", "eval", _fg_eval_bf))

    return tasks


# ---------------------------------------------------------------------------
# 3. Z3 SMT-LIB2 (14 train [6 bugfix + 8 exec] / 3 eval [1 bugfix + 2 exec])
# ---------------------------------------------------------------------------

def _smt2_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: LLVMParty/smtlib2parser (3 exec + 2 bugfix) ----
    repo_llvm = "LLVMParty/smtlib2parser"
    for tid, fname, sub in [
        ("w39_b_smt_llvm_exec_01", "test1.smt2", "smt2_uf_push_pop"),
        ("w39_b_smt_llvm_exec_02", "test3.smt2", "smt2_unsat_core"),
        ("w39_b_smt_llvm_exec_03", "test4.smt2", "smt2_assignment"),
    ]:
        def _make(tid=tid, fname=fname, sub=sub):
            src = _strip_smt_exit(read_repo_file("B_smt2", repo_llvm, fname))
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="smt2",
                bucket="B_smt2",
                oss_repo=repo_llvm,
                oss_files=[fname],
                workspace_files={fname: src},
                run_config={"entry": fname},
                schema_description='JSON object `{"status": "sat"|"unsat"|"unknown", "extra"?: str}`.',
                expected_builder=_parse_z3_summary,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    llvm_bfs = [
        (
            "w39_b_smt_llvm_bf_01",
            "test1.smt2",
            "(assert (not A))",
            "(assert A)",
            ["(declare-fun A () Bool)", "(assert (= A (B x)))", "(check-sat)"],
            "smt2_uf_unsat_repair",
        ),
        (
            "w39_b_smt_llvm_bf_02",
            "test3.smt2",
            "(assert (= A B))",
            "(assert (not (= A B)))",
            ["(set-option :produce-unsat-cores true)", "(assert (! A :named AA))", "(check-sat)", "(get-unsat-core)"],
            "smt2_unsat_core_repair",
        ),
    ]
    for tid, fname, old, new, reqs, sub in llvm_bfs:
        def _make(tid=tid, fname=fname, old=old, new=new, reqs=reqs, sub=sub):
            src = _strip_smt_exit(read_repo_file("B_smt2", repo_llvm, fname))
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="smt2",
                bucket="B_smt2",
                oss_repo=repo_llvm,
                oss_files=[fname],
                clean_workspace_files={fname: src},
                bug_file=fname,
                bug_old=old,
                bug_new=new,
                run_config={"entry": fname},
                expected_stdout_mode="exact",
                required_substrings=reqs,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 2: namin/clpsmt-miniKanren (3 exec + 2 bugfix) ----
    repo_clp = "namin/clpsmt-miniKanren"
    for tid, fname, sub in [
        ("w39_b_smt_clp_exec_01", "ex-sat.smt", "smt2_lia_sat"),
        ("w39_b_smt_clp_exec_02", "ex-unsat.smt", "smt2_lia_unsat"),
        ("w39_b_smt_clp_exec_03", "soft.smt", "smt2_maxsmt_soft"),
    ]:
        def _make(tid=tid, fname=fname, sub=sub):
            src = _strip_smt_exit(read_repo_file("B_smt2", repo_clp, fname))
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="smt2",
                bucket="B_smt2",
                oss_repo=repo_clp,
                oss_files=[fname],
                workspace_files={fname: src},
                run_config={"entry": fname},
                schema_description='JSON object `{"status": "sat"|"unsat"|"unknown", "extra"?: str}`.',
                expected_builder=_parse_z3_summary,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    clp_bfs = [
        (
            "w39_b_smt_clp_bf_01",
            "ex-unsat.smt",
            "(assert (>= (* 2 x) (+ y z)))",
            "(assert (<= (* 2 x) (+ y z)))",
            ["(declare-fun x () Int)", "(assert (= x 0))", "(assert (= y 1))", "(assert (= z 1))", "(check-sat)"],
            "smt2_lia_bound_repair",
        ),
        (
            "w39_b_smt_clp_bf_02",
            "ex-sat.smt",
            "(assert (>= (* 2 x) (+ y z)))",
            "(assert (and (> x 0) (< x 0)))",
            ["(declare-fun x () Int)", "(declare-fun y () Int)", "(declare-fun z () Int)", "(check-sat)"],
            "smt2_lia_sat_repair",
        ),
    ]
    for tid, fname, old, new, reqs, sub in clp_bfs:
        def _make(tid=tid, fname=fname, old=old, new=new, reqs=reqs, sub=sub):
            src = _strip_smt_exit(read_repo_file("B_smt2", repo_clp, fname))
            return build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="smt2",
                bucket="B_smt2",
                oss_repo=repo_clp,
                oss_files=[fname],
                clean_workspace_files={fname: src},
                bug_file=fname,
                bug_old=old,
                bug_new=new,
                run_config={"entry": fname},
                expected_stdout_mode="exact",
                required_substrings=reqs,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    # ---- Train Repo 3: regb/scala-smtlib (2 exec + 2 bugfix) ----
    repo_regb = "regb/scala-smtlib"
    for tid, rel, sub in [
        ("w39_b_smt_regb_exec_01", "src/it/resources/regression/smtlib/solving/all/define_fun1.smt2", "smt2_define_fun_uf"),
        ("w39_b_smt_regb_exec_02", "src/it/resources/regression/smtlib/solving/all/eq_diamond2.smt2", "smt2_qf_uf_eq_diamond2"),
    ]:
        def _make(tid=tid, rel=rel, sub=sub):
            src = _strip_smt_exit(read_repo_file("B_smt2", repo_regb, rel))
            fname = rel.split("/")[-1]
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="smt2",
                bucket="B_smt2",
                oss_repo=repo_regb,
                oss_files=[rel],
                workspace_files={fname: src},
                run_config={"entry": fname},
                schema_description='JSON object `{"status": "sat"|"unsat"|"unknown"}`.',
                expected_builder=_parse_z3_summary,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    regb_bfs = [
        (
            "w39_b_smt_regb_bf_01",
            "src/it/resources/regression/smtlib/solving/all/define_fun1.smt2",
            "(assert (not (= x1 y1)))",
            "(assert (and (= x1 y1) (not (= x1 y1))))",
            ["(set-logic QF_UF)", "(define-fun x1 () U x0)", "(check-sat)"],
            "smt2_define_fun_repair",
        ),
        (
            "w39_b_smt_regb_bf_02",
            "src/it/resources/regression/smtlib/solving/all/PEQ012_size3.smt2",
            "(set-option :print-success true)",
            "(set-option :print-success false)",
            ["(set-logic QF_UF)", "(check-sat)"],
            "smt2_peq012_check",
        ),
    ]
    # Better semantic bug for regb_bf_02: flip an assertion equality in SEQ004_size5.smt2 or PEQ012_size3.smt2
    def _regb_bf_01():
        rel = "src/it/resources/regression/smtlib/solving/all/define_fun1.smt2"
        src = _strip_smt_exit(read_repo_file("B_smt2", repo_regb, rel))
        return build_bugfix_row(
            task_id="w39_b_smt_regb_bf_01",
            split="train",
            track=TRACK_FORMAL,
            language="smt2",
            bucket="B_smt2",
            oss_repo=repo_regb,
            oss_files=[rel],
            clean_workspace_files={"define_fun1.smt2": src},
            bug_file="define_fun1.smt2",
            bug_old="(assert (not (= x1 y1)))",
            bug_new="(assert (and (= x1 y1) (not (= x1 y1))))",
            run_config={"entry": "define_fun1.smt2"},
            expected_stdout_mode="exact",
            required_substrings=["(set-logic QF_UF)", "(define-fun x1 () U x0)", "(check-sat)"],
            subtopic="smt2_define_fun_repair",
        )
    tasks.append(("w39_b_smt_regb_bf_01", "train", _regb_bf_01))

    def _regb_bf_02():
        rel = "src/it/resources/regression/smtlib/solving/all/PEQ012_size3.smt2"
        src = _strip_smt_exit(read_repo_file("B_smt2", repo_regb, rel))
        # Replace `(not (= c_0 c_1))` or `(= c_0 c_0)` -> flip top-level `(assert (let` to `(assert (not (let`
        return build_bugfix_row(
            task_id="w39_b_smt_regb_bf_02",
            split="train",
            track=TRACK_FORMAL,
            language="smt2",
            bucket="B_smt2",
            oss_repo=repo_regb,
            oss_files=[rel],
            clean_workspace_files={"PEQ012_size3.smt2": src},
            bug_file="PEQ012_size3.smt2",
            bug_old="(assert (let ",
            bug_new="(assert (not (let ",
            run_config={"entry": "PEQ012_size3.smt2"},
            expected_stdout_mode="exact",
            required_substrings=["(set-logic QF_UF)", "(check-sat)"],
            subtopic="smt2_qf_uf_syntax_balance",
        )
    tasks.append(("w39_b_smt_regb_bf_02", "train", _regb_bf_02))

    # ---- Eval Repo 1: julianthome/smtlibv2-grammar (1 exec + 1 bugfix) ----
    repo_jt = "julianthome/smtlibv2-grammar"
    def _jt_eval_exec():
        rel = "src/main/resources/examples/pisa-000.smt2"
        # Strip (get-model) so exec_json is purely deterministic status JSON across Z3 versions
        src = read_repo_file("B_smt2", repo_jt, rel).replace("(get-model)", "").strip() + "\n"
        return build_exec_row(
            task_id="w39_b_smt_eval_pisa_exec",
            split="eval",
            track=TRACK_FORMAL,
            language="smt2",
            bucket="B_smt2",
            oss_repo=repo_jt,
            oss_files=[rel],
            workspace_files={"pisa-000.smt2": src},
            run_config={"entry": "pisa-000.smt2"},
            schema_description='JSON object `{"status": "sat"|"unsat"|"unknown"}`.',
            expected_builder=_parse_z3_summary,
            subtopic="smt2_eval_qf_s_xss_pisa",
        )
    tasks.append(("w39_b_smt_eval_pisa_exec", "eval", _jt_eval_exec))

    def _jt_eval_bf():
        rel = "src/main/resources/examples/pisa-001.smt2"
        clean = read_repo_file("B_smt2", repo_jt, rel).replace("(get-model)", "").strip() + "\n"
        return build_bugfix_row(
            task_id="w39_b_smt_eval_pisa_bf",
            split="eval",
            track=TRACK_FORMAL,
            language="smt2",
            bucket="B_smt2",
            oss_repo=repo_jt,
            oss_files=[rel],
            clean_workspace_files={"pisa-001.smt2": clean},
            bug_file="pisa-001.smt2",
            bug_old='(assert (= v2 "<") )',
            bug_new='(assert (and (= v2 "<") (= v2 ">")) )',
            run_config={"entry": "pisa-001.smt2"},
            expected_stdout_mode="exact",
            required_substrings=['(set-logic QF_S)', '(declare-fun v1 () String)', '(check-sat)'],
            subtopic="smt2_eval_qf_s_contradiction_repair",
        )
    tasks.append(("w39_b_smt_eval_pisa_bf", "eval", _jt_eval_bf))

    # ---- Eval Repo 2: kino-mc/rsmt2 (1 exec) ----
    repo_rsmt = "kino-mc/rsmt2"
    def _rsmt_eval_exec():
        rel = "rsc/test.smt2"
        src = _strip_smt_exit(read_repo_file("B_smt2", repo_rsmt, rel))
        return build_exec_row(
            task_id="w39_b_smt_eval_rsmt2_exec",
            split="eval",
            track=TRACK_FORMAL,
            language="smt2",
            bucket="B_smt2",
            oss_repo=repo_rsmt,
            oss_files=[rel],
            workspace_files={"test.smt2": src},
            run_config={"entry": "test.smt2"},
            schema_description='JSON object `{"status": "sat"|"unsat"|"unknown"}`.',
            expected_builder=_parse_z3_summary,
            subtopic="smt2_eval_bool_contradiction",
        )
    tasks.append(("w39_b_smt_eval_rsmt2_exec", "eval", _rsmt_eval_exec))

    return tasks


# ---------------------------------------------------------------------------
# 4. CLINGO ASP (14 train [6 bugfix + 8 exec] / 3 eval [1 bugfix + 2 exec])
# ---------------------------------------------------------------------------

def _clingo_tasks() -> list[tuple[str, str, Any]]:
    tasks: list[tuple[str, str, Any]] = []

    # ---- Train Repo 1: potassco/clingo-explaid (4 exec + 2 bugfix) ----
    repo_ce = "potassco/clingo-explaid"
    for tid, rel, sub in [
        ("w39_b_asp_ce_exec_01", "examples/misc/sat_simple.lp", "asp_sat_simple_models"),
        ("w39_b_asp_ce_exec_02", "examples/misc/test2.lp", "asp_choice_unsat_guard"),
        ("w39_b_asp_ce_exec_03", "examples/misc/test4.lp", "asp_heuristic_constraints"),
    ]:
        def _make(tid=tid, rel=rel, sub=sub):
            src = read_repo_file("B_clingo", repo_ce, rel)
            fname = rel.split("/")[-1]
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="clingo",
                bucket="B_clingo",
                oss_repo=repo_ce,
                oss_files=[rel],
                workspace_files={fname: src},
                run_config={"clingo_files": [fname], "clingo_args": ["--outf=2", "0"]},
                schema_description='JSON object `{"result": str, "models": int, "answer_sets": list[list[str]]}`.',
                expected_builder=_parse_clingo_summary,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    def _ce_gc_exec():
        enc = read_repo_file("B_clingo", repo_ce, "examples/graph_coloring/encoding.lp")
        inst = read_repo_file("B_clingo", repo_ce, "examples/graph_coloring/instance.lp")
        return build_exec_row(
            task_id="w39_b_asp_ce_gc_exec_04",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_ce,
            oss_files=["examples/graph_coloring/encoding.lp", "examples/graph_coloring/instance.lp"],
            workspace_files={"encoding.lp": enc, "instance.lp": inst},
            run_config={"clingo_files": ["encoding.lp", "instance.lp"], "clingo_args": ["--outf=2", "0"]},
            schema_description='JSON object `{"result": str, "models": int, "answer_sets"?: list[list[str]]}`.',
            expected_builder=lambda r: _parse_clingo_summary(r, include_sets=True, max_sets=4),
            subtopic="asp_graph_coloring_exec",
        )
    tasks.append(("w39_b_asp_ce_gc_exec_04", "train", _ce_gc_exec))

    def _ce_gc_bf():
        enc = read_repo_file("B_clingo", repo_ce, "examples/graph_coloring/encoding.lp")
        # Small 4-node satisfiable instance with 1 unique 3-coloring once nodes 1,2,3 are pinned
        inst = (
            "node(1..4).\n"
            "edge(1,2). edge(2,3). edge(3,4). edge(1,3). edge(2,4).\n"
            "color(red; green; blue).\n"
            "assign(1,red). assign(2,green).\n"
        )
        return build_bugfix_row(
            task_id="w39_b_asp_ce_gc_bf_01",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_ce,
            oss_files=["examples/graph_coloring/encoding.lp"],
            clean_workspace_files={"encoding.lp": enc, "instance.lp": inst},
            bug_file="encoding.lp",
            bug_old=":- edge(N1, N2), assign(N1, C), assign(N2, C).",
            bug_new=":- edge(N1, N2), assign(N1, C1), assign(N2, C2), C1 != C2.",
            run_config={"clingo_files": ["encoding.lp", "instance.lp"], "clingo_args": ["--outf=2", "0"]},
            expected_clingo_check={
                "result": "SATISFIABLE",
                "models": 1,
                "must_contain_atoms": ["assign(1,red)", "assign(2,green)", "assign(3,blue)", "assign(4,red)"],
            },
            required_substrings=["{assign(N, C): color(C)}=1 :- node(N).", "#show assign/2."],
            subtopic="asp_graph_coloring_constraint_bug",
        )
    tasks.append(("w39_b_asp_ce_gc_bf_01", "train", _ce_gc_bf))

    def _ce_sat_bf():
        src = read_repo_file("B_clingo", repo_ce, "examples/misc/sat_simple.lp")
        return build_bugfix_row(
            task_id="w39_b_asp_ce_sat_bf_02",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_ce,
            oss_files=["examples/misc/sat_simple.lp"],
            clean_workspace_files={"sat_simple.lp": src},
            bug_file="sat_simple.lp",
            bug_old=":- a(X), a(X+1).",
            bug_new=":- a(X), b(X+1).",
            run_config={"clingo_files": ["sat_simple.lp"], "clingo_args": ["--outf=2", "0"]},
            expected_clingo_check={"result": "SATISFIABLE", "models": 5},
            required_substrings=["num(1..4).", "{a(1..4)}.", ":- not b(4)."],
            subtopic="asp_adjacency_constraint_bug",
        )
    tasks.append(("w39_b_asp_ce_sat_bf_02", "train", _ce_sat_bf))

    # ---- Train Repo 2: atreyasha/clingo-solvers (2 exec + 2 bugfix) ----
    repo_cs = "atreyasha/clingo-solvers"
    sudoku_lp = read_repo_file("B_clingo", repo_cs, "src/sudoku.lp")
    # 4x4 Sudoku with n=2 (unique solution!)
    sudoku_inst_1 = (
        "initial(1,1,1). initial(1,2,2). initial(1,3,3).\n"
        "initial(2,1,3). initial(2,2,4).\n"
        "initial(3,1,2). initial(3,3,4). initial(3,4,3).\n"
        "initial(4,2,3). initial(4,4,2).\n"
        "#show sudoku/4.\n"
    )
    sudoku_inst_2 = (
        "initial(1,1,4). initial(1,4,1).\n"
        "initial(2,2,1). initial(2,3,2).\n"
        "initial(3,2,2). initial(3,3,1).\n"
        "initial(4,1,1). initial(4,4,4).\n"
        "#show sudoku/4.\n"
    )
    for tid, inst, sub in [
        ("w39_b_asp_sudoku_exec_01", sudoku_inst_1, "asp_sudoku_4x4_unique"),
        ("w39_b_asp_sudoku_exec_02", sudoku_inst_2, "asp_sudoku_4x4_count"),
    ]:
        def _make(tid=tid, inst=inst, sub=sub):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="clingo",
                bucket="B_clingo",
                oss_repo=repo_cs,
                oss_files=["src/sudoku.lp"],
                workspace_files={"sudoku.lp": sudoku_lp, "instance.lp": inst},
                run_config={"clingo_files": ["sudoku.lp", "instance.lp"], "clingo_args": ["--outf=2", "-c", "n=2", "0"]},
                schema_description='JSON object `{"result": str, "models": int, "answer_sets": list[list[str]]}`.',
                expected_builder=lambda r: _parse_clingo_summary(r, include_sets=(tid.endswith("01")), max_sets=2),
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    def _sudoku_bf_01():
        return build_bugfix_row(
            task_id="w39_b_asp_sudoku_bf_01",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_cs,
            oss_files=["src/sudoku.lp"],
            clean_workspace_files={"sudoku.lp": sudoku_lp, "instance.lp": sudoku_inst_1},
            bug_file="sudoku.lp",
            bug_old=":-#sum{1,X,V:sudoku(X,Y,S,V)} != n*n, X=(1..n*n).",
            bug_new=":-#sum{1,X,V:sudoku(X,Y,S,V)} != n, X=(1..n*n).",
            run_config={"clingo_files": ["sudoku.lp", "instance.lp"], "clingo_args": ["--outf=2", "-c", "n=2", "0"]},
            expected_clingo_check={"result": "SATISFIABLE", "models": 1},
            required_substrings=["grid(1..n*n,1..n*n).", "v(1..n*n)."],
            subtopic="asp_sudoku_row_sum_bug",
        )
    tasks.append(("w39_b_asp_sudoku_bf_01", "train", _sudoku_bf_01))

    def _sudoku_bf_02():
        return build_bugfix_row(
            task_id="w39_b_asp_sudoku_bf_02",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_cs,
            oss_files=["src/sudoku.lp"],
            clean_workspace_files={"sudoku.lp": sudoku_lp, "instance.lp": sudoku_inst_1},
            bug_file="sudoku.lp",
            bug_old=":-#sum{1,Y,V:sudoku(X,Y,S,V)} != n*n, Y=(1..n*n).",
            bug_new=":-#sum{1,Y,V:sudoku(X,Y,S,V)} = n*n, Y=(1..n*n).",
            run_config={"clingo_files": ["sudoku.lp", "instance.lp"], "clingo_args": ["--outf=2", "-c", "n=2", "0"]},
            expected_clingo_check={"result": "SATISFIABLE", "models": 1},
            required_substrings=["grid(1..n*n,1..n*n).", "v(1..n*n)."],
            subtopic="asp_sudoku_col_sum_bug",
        )
    tasks.append(("w39_b_asp_sudoku_bf_02", "train", _sudoku_bf_02))

    # ---- Train Repo 3: potassco/asprilo-encodings (2 exec + 2 bugfix) ----
    repo_ap = "potassco/asprilo-encodings"
    ap_input = read_repo_file("B_clingo", repo_ap, "input.lp")
    ap_act = read_repo_file("B_clingo", repo_ap, "abc/action-MPP.lp")
    # Small 1x3 grid robotic move problem with horizon=2
    ap_inst_ok = """init(object(node,1),value(at,(1,1))).
init(object(node,2),value(at,(2,1))).
init(object(node,3),value(at,(3,1))).
init(object(robot,1),value(at,(1,1))).
:- not position(robot(1),(3,1),horizon).
#show move/3.
"""
    ap_inst_unsat = """init(object(node,1),value(at,(1,1))).
init(object(node,2),value(at,(2,1))).
init(object(node,3),value(at,(3,1))).
init(object(robot,1),value(at,(1,1))).
:- not position(robot(1),(3,1),horizon).
#show move/3.
"""
    for tid, horizon, sub in [
        ("w39_b_asp_asprilo_exec_01", 2, "asp_asprilo_mpp_reachable"),
        ("w39_b_asp_asprilo_exec_02", 1, "asp_asprilo_mpp_unreachable"),
    ]:
        def _make(tid=tid, horizon=horizon, sub=sub):
            return build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_FORMAL,
                language="clingo",
                bucket="B_clingo",
                oss_repo=repo_ap,
                oss_files=["input.lp", "abc/action-MPP.lp"],
                workspace_files={"input.lp": ap_input, "abc/action-MPP.lp": ap_act, "instance.lp": ap_inst_ok},
                run_config={"clingo_files": ["abc/action-MPP.lp", "instance.lp"], "clingo_args": ["--outf=2", "-c", f"horizon={horizon}", "0"]},
                schema_description='JSON object `{"result": str, "models": int, "answer_sets"?: list[list[str]]}`.',
                expected_builder=_parse_clingo_summary,
                subtopic=sub,
            )
        tasks.append((tid, "train", _make))

    def _ap_bf_01():
        return build_bugfix_row(
            task_id="w39_b_asp_asprilo_bf_01",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_ap,
            oss_files=["input.lp", "abc/action-MPP.lp"],
            clean_workspace_files={"input.lp": ap_input, "abc/action-MPP.lp": ap_act, "instance.lp": ap_inst_ok},
            bug_file="abc/action-MPP.lp",
            bug_old="direction((X,Y)) :- X=-1..1, Y=-1..1, |X+Y|=1.",
            bug_new="direction((X,Y)) :- X=-1..1, Y=-1..1, |X+Y|=2.",
            run_config={"clingo_files": ["abc/action-MPP.lp", "instance.lp"], "clingo_args": ["--outf=2", "-c", "horizon=2", "0"]},
            expected_clingo_check={
                "result": "SATISFIABLE",
                "models": 1,
                "must_contain_atoms": ["move(robot(1),(1,0),1)", "move(robot(1),(1,0),2)"],
            },
            required_substrings=["time(1..horizon).", "nextto((X,Y),(DX,DY),(X',Y')) :-"],
            subtopic="asp_asprilo_direction_bug",
            repair_mode="json_patch",
        )
    tasks.append(("w39_b_asp_asprilo_bf_01", "train", _ap_bf_01))

    def _ap_bf_02():
        return build_bugfix_row(
            task_id="w39_b_asp_asprilo_bf_02",
            split="train",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_ap,
            oss_files=["input.lp", "abc/action-MPP.lp"],
            clean_workspace_files={"input.lp": ap_input, "abc/action-MPP.lp": ap_act, "instance.lp": ap_inst_ok},
            bug_file="abc/action-MPP.lp",
            bug_old="position(R,C,T) :- move(R,D,T),    position(R,C',T-1),     nextto(C',D,C).",
            bug_new="position(R,C',T) :- move(R,D,T),    position(R,C',T-1),     nextto(C',D,C).",
            run_config={"clingo_files": ["abc/action-MPP.lp", "instance.lp"], "clingo_args": ["--outf=2", "-c", "horizon=2", "0"]},
            expected_clingo_check={
                "result": "SATISFIABLE",
                "models": 1,
                "must_contain_atoms": ["move(robot(1),(1,0),1)", "move(robot(1),(1,0),2)"],
            },
            required_substrings=["time(1..horizon).", "direction((X,Y)) :-"],
            subtopic="asp_asprilo_move_transition_bug",
            repair_mode="json_patch",
        )
    tasks.append(("w39_b_asp_asprilo_bf_02", "train", _ap_bf_02))

    # ---- Eval Repo 1: fzakaria/grail (1 exec + 1 bugfix) ----
    repo_gr = "fzakaria/grail"
    grail_lp = read_repo_file("B_clingo", repo_gr, "asp/solve.lp")
    grail_inst = """spec(s0). spec(s1).
group(g0, s0). group(g0, s1).
allowed(s0, v1, 1). allowed(s0, v2, 2).
allowed(s1, v1, 1). allowed(s1, v2, 2).
run(s0, v1, 1, 5). run(s0, v2, 4, 10).
run(s1, v1, 1, 6). run(s1, v2, 7, 10).
"""
    def _grail_eval_exec():
        return build_exec_row(
            task_id="w39_b_asp_eval_grail_exec",
            split="eval",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_gr,
            oss_files=["asp/solve.lp"],
            workspace_files={"solve.lp": grail_lp, "instance.lp": grail_inst},
            run_config={"clingo_files": ["solve.lp", "instance.lp"], "clingo_args": ["--outf=2", "--opt-mode=optN", "0"]},
            schema_description='JSON object `{"result": str, "models": int, "optimum": list[int], "answer_sets": list[list[str]]}`.',
            expected_builder=_parse_clingo_summary,
            subtopic="asp_eval_grail_lexicographic_opt",
        )
    tasks.append(("w39_b_asp_eval_grail_exec", "eval", _grail_eval_exec))

    def _grail_eval_bf():
        return build_bugfix_row(
            task_id="w39_b_asp_eval_grail_bf",
            split="eval",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_gr,
            oss_files=["asp/solve.lp"],
            clean_workspace_files={"solve.lp": grail_lp, "instance.lp": grail_inst},
            bug_file="solve.lp",
            bug_old=":- at(G, R), group(G, S), pick(S, V), not alive(S, V, R).",
            bug_new=":- at(G, R), group(G, S), pick(S, V), alive(S, V, R).",
            run_config={"clingo_files": ["solve.lp", "instance.lp"], "clingo_args": ["--outf=2", "--opt-mode=optN", "0"]},
            expected_clingo_check={
                "result": "OPTIMUM FOUND",
                "must_contain_atoms": ["at(g0,10)", "pick(s0,v2)", "pick(s1,v2)"],
            },
            required_substrings=[
                "1 { pick(S, V) : allowed(S, V, _) } 1 :- spec(S).",
                "#show pick/2.",
                "#show at/2.",
            ],
            subtopic="asp_eval_grail_alive_constraint_bug",
        )
    tasks.append(("w39_b_asp_eval_grail_bf", "eval", _grail_eval_bf))

    # ---- Eval Repo 2: Adamouization/ASP-Timetable (1 exec) ----
    repo_tt = "Adamouization/ASP-Timetable"
    def _tt_eval_exec():
        tt_lp = read_repo_file("B_clingo", repo_tt, "src/asp/timetable.lp")
        tc_fail = read_repo_file("B_clingo", repo_tt, "src/asp/test_cases/test-basic-constraint1-fail.lp")
        return build_exec_row(
            task_id="w39_b_asp_eval_timetable_exec",
            split="eval",
            track=TRACK_FORMAL,
            language="clingo",
            bucket="B_clingo",
            oss_repo=repo_tt,
            oss_files=["src/asp/timetable.lp", "src/asp/test_cases/test-basic-constraint1-fail.lp"],
            workspace_files={"timetable.lp": tt_lp, "test_case.lp": tc_fail},
            run_config={"clingo_files": ["timetable.lp", "test_case.lp"], "clingo_args": ["--outf=2", "0"]},
            schema_description='JSON object `{"result": str, "models": int}`.',
            expected_builder=lambda r: _parse_clingo_summary(r, include_sets=False),
            subtopic="asp_eval_timetable_unsat_check",
        )
    tasks.append(("w39_b_asp_eval_timetable_exec", "eval", _tt_eval_exec))

    return tasks


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    tasks: list[tuple[str, str, Any]] = []
    tasks.extend(_lean_tasks())
    tasks.extend(_dafny_tasks())
    tasks.extend(_smt2_tasks())
    tasks.extend(_clingo_tasks())
    return _run_safely(tasks)
