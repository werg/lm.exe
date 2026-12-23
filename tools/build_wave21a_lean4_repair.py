#!/usr/bin/env python3
"""Wave 21A — Multi-Turn Lean 4.37.1 Compiler-Error Repair (`wave21a_lean4_multiturn_repair`).

Builds 56 fresh, strictly unseen Lean 4.37.1 (`import Std`) theorems across 8 domains:
  - Algebra (8)
  - Number Theory (8)
  - Inequalities (7)
  - Modular Arithmetic (7)
  - Induction (7)
  - Lists (7)
  - Combinatorics (6)
  - Logic & Relations (6)

For EVERY theorem:
  - Strictly 0 overlap with miniF2F-test, PutnamBench, all 22 held-out suites, and ALL prior waves (1-20).
  - Verified live via real local `lean` 4.37.1 (`FormalLoopEnv` + `wave22c_formal_native`):
      (a) Turn 1's realistic failed attempt ACTUALLY fails with a real `lean` 4.37.1 error message
          (covering `omega` failure, `unsolved goals`, `unknown identifier`/`unknown tactic`,
          `type mismatch`, `simp` no progress, etc.).
      (b) Optional Turn 2 intermediate error or kernel check for 3-turn trajectories (16/56).
      (c) Final repaired proof compiles cleanly with `lean` 4.37.1 (exit 0, zero sorry/axiom/admit,
          exact verbatim contract preserved) AND `sorry` / altered-header cheats are REJECTED.

Outputs under `runs/stage18-wave21-multiturn-stretch/`:
  - `wave21a_lean4_vloop.jsonl`     (56 FormalLoopEnv RL rows)
  - `wave21a_lean4_single.jsonl`    (56 single-turn fenced lean4 contract RL rows)
  - `wave21a_lean4_repair_ll.jsonl` (56 verified 2-3 turn compiler-error-repair trajectories)
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave22c_formal_native as w22c  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv  # noqa: E402
from wave21_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_all_prior_waves_ledger,
    load_heldout_ledger,
    norm_lean_stmt,
    union_ledger,
    write_jsonl,
)

LEAN_TOOLCHAIN = "leanprover/lean4:v4.37.1"

SYSTEM_VLOOP = (
    "You are an expert Lean 4.37.1 proof engineer. "
    "When using `check_lean`, inspect exact compiler diagnostics (line numbers, unsolved goals, "
    "unknown identifiers, type mismatches, tactic failures) and repair the proof cleanly. "
    "Preserve the exact theorem signature verbatim, never use `sorry`, `axiom`, `admit`, or `unsafe`, "
    "and return the complete verified Lean 4 source file inside a ```lean4 ... ``` code block."
)

SYSTEM_1SHOT = (
    "You are an expert Lean 4.37.1 theorem prover (`import Std`). "
    "Preserve the exact theorem signature verbatim, use ZERO `sorry`, `axiom`, `admit`, or `unsafe`, "
    "and return ONLY the complete verified Lean 4 source file inside a ```lean4 ... ``` code block."
)

# Tuple schema:
# (category, name, preamble, header, attempt1_body, attempt1_err_kind, attempt2_body_or_None, gold_body, repair_plan)
# If attempt2_body_or_None is:
#   - None: 2-turn repair (Turn 1 check_lean(attempt1) -> error -> Turn 2 final gold submission)
#   - "VERIFY_GOLD": 3-turn repair-and-verify (Turn 1 check_lean(attempt1) -> error -> Turn 2 check_lean(gold) -> passed=True -> Turn 3 final gold submission)
#   - str (failing body): 3-turn double-repair (Turn 1 check_lean(attempt1) -> error 1 -> Turn 2 check_lean(attempt2) -> error 2 -> Turn 3 final gold submission)
THEOREMS: list[tuple[str, str, str, str, str, str, str | None, str, str]] = [
    # ==================== 1. ALGEBRA (8) ====================
    (
        "algebra",
        "w21_alg_lagrange_four_sq_pair",
        "",
        "theorem w21_alg_lagrange_four_sq_pair (a b c d : Int) : (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2) = (a * c + b * d) ^ 2 + (a * d - b * c) ^ 2",
        "  omega",
        "omega_nonlinear",
        "  ring",
        "  grind",
        "Replace nonlinear `omega` and unavailable Mathlib `ring` with Lean 4.37.1 built-in `grind` to close the polynomial identity over Int.",
    ),
    (
        "algebra",
        "w21_alg_diff_fourth_powers_int",
        "",
        "theorem w21_alg_diff_fourth_powers_int (x y : Int) : x ^ 4 - y ^ 4 = (x - y) * (x + y) * (x ^ 2 + y ^ 2)",
        "  ring",
        "unknown_tactic",
        None,
        "  grind",
        "Pure Lean 4.37.1 (`import Std`) does not include Mathlib's `ring`; use native `grind` for integer ring normalization.",
    ),
    (
        "algebra",
        "w21_alg_sum_fifth_powers_factor",
        "",
        "theorem w21_alg_sum_fifth_powers_factor (a b : Int) : a ^ 5 + b ^ 5 = (a + b) * (a ^ 4 - a ^ 3 * b + a ^ 2 * b ^ 2 - a * b ^ 3 + b ^ 4)",
        "  simp [pow_succ]",
        "unknown_identifier",
        None,
        "  grind",
        "`pow_succ` is not in Lean 4 `Std`; close the degree-5 factorization directly with native `grind`.",
    ),
    (
        "algebra",
        "w21_alg_vieta_fourth_power_sum",
        "",
        "theorem w21_alg_vieta_fourth_power_sum (r1 r2 s p : Int) (hs : r1 + r2 = s) (hp : r1 * r2 = p) : r1 ^ 4 + r2 ^ 4 = s ^ 4 - 4 * s ^ 2 * p + 2 * p ^ 2",
        "  omega",
        "omega_nonlinear",
        "VERIFY_GOLD",
        "  subst hs hp\n  grind",
        "Substitute `hs` and `hp` first, then normalize the degree-4 polynomial identity with `grind`.",
    ),
    (
        "algebra",
        "w21_alg_cubic_shift_cancel",
        "",
        "theorem w21_alg_cubic_shift_cancel (x y z : Int) (h : x + y = 2 * z) : (x - z) ^ 3 + (y - z) ^ 3 = 0",
        "  rw [h]\n  grind",
        "rw_failed",
        None,
        "  have hy : y = 2 * z - x := by omega\n  subst hy\n  grind",
        "Rewrite `y = 2 * z - x` via `have hy` + `subst hy`, then `grind` shows `(x - z)^3 + (z - x)^3 = 0`.",
    ),
    (
        "algebra",
        "w21_alg_pell_mul_closed",
        "",
        "theorem w21_alg_pell_mul_closed (d x1 y1 x2 y2 : Int) (h1 : x1 ^ 2 - d * y1 ^ 2 = 1) (h2 : x2 ^ 2 - d * y2 ^ 2 = 1) : (x1 * x2 + d * y1 * y2) ^ 2 - d * (x1 * y2 + y1 * x2) ^ 2 = 1",
        "  omega",
        "omega_nonlinear",
        "  have hprod : (x1 ^ 2 - d * y1 ^ 2) * (x2 ^ 2 - d * y2 ^ 2) = 1 := by simp [h1, h2]\n  omega",
        "  have hprod : (x1 ^ 2 - d * y1 ^ 2) * (x2 ^ 2 - d * y2 ^ 2) = 1 := by rw [h1, h2]; decide\n  have hid : (x1 * x2 + d * y1 * y2) ^ 2 - d * (x1 * y2 + y1 * x2) ^ 2 = (x1 ^ 2 - d * y1 ^ 2) * (x2 ^ 2 - d * y2 ^ 2) := by grind\n  rw [hid, hprod]",
        "Factor the Pell norm multiplicatively via an explicit `have hid` identity proved by `grind`, then rewrite with `hprod`.",
    ),
    (
        "algebra",
        "w21_alg_quad_complete_square_int",
        "",
        "theorem w21_alg_quad_complete_square_int (a b c x : Int) : 4 * a * (a * x ^ 2 + b * x + c) = (2 * a * x + b) ^ 2 + 4 * a * c - b ^ 2",
        "  rfl",
        "rfl_failed",
        None,
        "  grind",
        "`rfl` cannot normalize polynomial rings; apply `grind` to verify both sides are identical integer polynomials.",
    ),
    (
        "algebra",
        "w21_alg_linear_system_param",
        "",
        "theorem w21_alg_linear_system_param (x y k : Int) (h1 : 3 * x + 2 * y = 5 * k + 1) (h2 : x - y = k - 3) : x = (7 * k - 5) / 5 → 5 * x = 7 * k - 5 ∧ 5 * y = 2 * k + 10",
        "  intro _\n  exact ⟨by rfl, by rfl⟩",
        "rfl_failed",
        None,
        "  intro _\n  constructor <;> omega",
        "Eliminate `y` and `x` from `h1` and `h2` over `Int` using `constructor <;> omega`.",
    ),

    # ==================== 2. NUMBER THEORY (8) ====================
    (
        "number_theory",
        "w21_nt_four_dvd_sq_sub_one_odd_nat",
        "",
        "theorem w21_nt_four_dvd_sq_sub_one_odd_nat (k : Nat) : 4 ∣ (2 * k + 1) * (2 * k + 1) - 1",
        "  omega",
        "omega_divisibility",
        None,
        "  refine ⟨k * k + k, ?_⟩\n  grind",
        "Supply explicit quotient `k * k + k` for `4 ∣ (2 * k + 1)^2 - 1` using `refine ⟨..., ?_⟩` and close with `grind`.",
    ),
    (
        "number_theory",
        "w21_nt_six_dvd_n_cube_add_five_n",
        "",
        "theorem w21_nt_six_dvd_n_cube_add_five_n (n : Int) : 6 ∣ n ^ 3 + 5 * n",
        "  have h := Int.dvd_add\n  omega",
        "omega_divisibility",
        "  refine ⟨n, ?_⟩\n  grind",
        "  have hq : n = 6 * (n / 6) + n % 6 := by omega\n  have hr : n % 6 = 0 ∨ n % 6 = 1 ∨ n % 6 = 2 ∨ n % 6 = 3 ∨ n % 6 = 4 ∨ n % 6 = 5 := by omega\n  rcases hr with hr | hr | hr | hr | hr | hr\n  · refine ⟨36 * (n / 6) ^ 3 + 5 * (n / 6), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨36 * (n / 6) ^ 3 + 18 * (n / 6) ^ 2 + 8 * (n / 6) + 1, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨36 * (n / 6) ^ 3 + 36 * (n / 6) ^ 2 + 17 * (n / 6) + 3, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨36 * (n / 6) ^ 3 + 54 * (n / 6) ^ 2 + 32 * (n / 6) + 7, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨36 * (n / 6) ^ 3 + 72 * (n / 6) ^ 2 + 53 * (n / 6) + 14, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨36 * (n / 6) ^ 3 + 90 * (n / 6) ^ 2 + 80 * (n / 6) + 25, ?_⟩; rw [hq, hr]; grind",
        "Split `n = 6 * (n / 6) + n % 6` into the 6 residue classes and provide the explicit quotient in each branch.",
    ),
    (
        "number_theory",
        "w21_nt_twelve_dvd_sq_mul_sq_sub_one",
        "",
        "theorem w21_nt_twelve_dvd_sq_mul_sq_sub_one (n : Int) : 12 ∣ n ^ 2 * (n ^ 2 - 1)",
        "  omega",
        "omega_divisibility",
        "VERIFY_GOLD",
        "  have hq : n = 6 * (n / 6) + n % 6 := by omega\n  have hr : n % 6 = 0 ∨ n % 6 = 1 ∨ n % 6 = 2 ∨ n % 6 = 3 ∨ n % 6 = 4 ∨ n % 6 = 5 := by omega\n  rcases hr with hr | hr | hr | hr | hr | hr\n  · refine ⟨108 * (n / 6) ^ 4 - 3 * (n / 6) ^ 2, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨108 * (n / 6) ^ 4 + 72 * (n / 6) ^ 3 + 15 * (n / 6) ^ 2 + (n / 6), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨108 * (n / 6) ^ 4 + 144 * (n / 6) ^ 3 + 69 * (n / 6) ^ 2 + 14 * (n / 6) + 1, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨108 * (n / 6) ^ 4 + 216 * (n / 6) ^ 3 + 159 * (n / 6) ^ 2 + 51 * (n / 6) + 6, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨108 * (n / 6) ^ 4 + 288 * (n / 6) ^ 3 + 285 * (n / 6) ^ 2 + 124 * (n / 6) + 20, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨108 * (n / 6) ^ 4 + 360 * (n / 6) ^ 3 + 447 * (n / 6) ^ 2 + 245 * (n / 6) + 50, ?_⟩; rw [hq, hr]; grind",
        "Decompose `n` modulo 6 (`n = 6*q + r`) and construct the exact integer quotient of `n^2*(n^2-1) / 12` per residue.",
    ),
    (
        "number_theory",
        "w21_nt_nine_dvd_pow10_sub_one",
        "",
        "theorem w21_nt_nine_dvd_pow10_sub_one (n : Nat) : 9 ∣ 10 ^ n - 1",
        "  omega",
        "omega_pow",
        None,
        "  induction n with\n  | zero => exact ⟨0, by decide⟩\n  | succ k ih =>\n    rcases ih with ⟨m, hm⟩\n    have hpos : 1 ≤ 10 ^ k := Nat.one_le_pow k 10 (by decide)\n    refine ⟨10 * m + 1, ?_⟩\n    have h10 : 10 ^ (k + 1) = 10 * 10 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Induct on `n`, unpack `ih : 10^k - 1 = 9 * m` with `1 ≤ 10^k`, and supply witness `10 * m + 1`.",
    ),
    (
        "number_theory",
        "w21_nt_seven_dvd_pow8_sub_one",
        "",
        "theorem w21_nt_seven_dvd_pow8_sub_one (n : Nat) : 7 ∣ 8 ^ n - 1",
        "  refine ⟨8 ^ n / 7, ?_⟩\n  omega",
        "omega_pow",
        None,
        "  induction n with\n  | zero => exact ⟨0, by decide⟩\n  | succ k ih =>\n    rcases ih with ⟨m, hm⟩\n    have hpos : 1 ≤ 8 ^ k := Nat.one_le_pow k 8 (by decide)\n    refine ⟨8 * m + 1, ?_⟩\n    have h8 : 8 ^ (k + 1) = 8 * 8 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Prove by induction on `n` instead of `omega` directly: from `8^k - 1 = 7 * m`, witness `8 * m + 1`.",
    ),
    (
        "number_theory",
        "w21_nt_three_dvd_four_pow_sub_one",
        "",
        "theorem w21_nt_three_dvd_four_pow_sub_one (n : Nat) : 3 ∣ 4 ^ n - 1",
        "  simp [Nat.dvd_iff_mod_eq_zero]",
        "unsolved_goals",
        None,
        "  induction n with\n  | zero => exact ⟨0, by decide⟩\n  | succ k ih =>\n    rcases ih with ⟨m, hm⟩\n    have hpos : 1 ≤ 4 ^ k := Nat.one_le_pow k 4 (by decide)\n    refine ⟨4 * m + 1, ?_⟩\n    have h4 : 4 ^ (k + 1) = 4 * 4 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Rewriting to mod leaves an unsolved exponential goal; induct on `n` with witness `4 * m + 1`.",
    ),
    (
        "number_theory",
        "w21_nt_gcd_two_add_three",
        "",
        "theorem w21_nt_gcd_two_add_three (n : Nat) : Nat.gcd (2 * n + 1) (3 * n + 2) = 1",
        "  simp [Nat.gcd_comm]",
        "simp_no_progress",
        "VERIFY_GOLD",
        "  have h1 : Nat.gcd (2 * n + 1) (3 * n + 2) ∣ (2 * n + 1) := Nat.gcd_dvd_left _ _\n  have h2 : Nat.gcd (2 * n + 1) (3 * n + 2) ∣ (3 * n + 2) := Nat.gcd_dvd_right _ _\n  generalize hd : Nat.gcd (2 * n + 1) (3 * n + 2) = d at h1 h2 ⊢\n  rcases h1 with ⟨a, ha⟩\n  rcases h2 with ⟨b, hb⟩\n  have hlin : d * (2 * b) = d * (3 * a) + 1 := by\n    have : 2 * (3 * n + 2) = 3 * (2 * n + 1) + 1 := by omega\n    rw [ha, hb] at this\n    grind\n  have hd1 : d ∣ 1 := by\n    refine ⟨2 * b - 3 * a, ?_⟩\n    have hge : 3 * a ≤ 2 * b := by\n      have htot : 3 * a ≤ 2 * b ∨ 2 * b < 3 * a := by omega\n      rcases htot with h | hlt\n      · exact h\n      · have hd0 : 1 ≤ d := Nat.pos_of_ne_zero (by intro hz; rw [hz] at hlin; simp at hlin)\n        have : d * (2 * b) < d * (3 * a) := Nat.mul_lt_mul_of_pos_left hlt hd0\n        omega\n    rw [Nat.mul_sub]\n    omega\n  exact Nat.eq_one_of_dvd_one hd1",
        "Use Bezout combination `2*(3n+2) - 3*(2n+1) = 1` via `Nat.gcd_dvd_left/right` to show `d ∣ 1`, hence `d = 1`.",
    ),
    (
        "number_theory",
        "w21_nt_dvd_trans_mul",
        "",
        "theorem w21_nt_dvd_trans_mul (a b c d : Int) (h1 : a ∣ b) (h2 : c ∣ d) : a * c ∣ b * d",
        "  exact Int.dvd_mul_of_dvd_left h1 d",
        "type_mismatch",
        None,
        "  rcases h1 with ⟨k1, rfl⟩\n  rcases h2 with ⟨k2, rfl⟩\n  refine ⟨k1 * k2, ?_⟩\n  grind",
        "`Int.dvd_mul_of_dvd_left h1 d` only proves `a ∣ b * d` (type mismatch); unpack witnesses `b = a * k1` and `d = c * k2` and exhibit `k1 * k2`.",
    ),

    # ==================== 3. INEQUALITIES (7) ====================
    (
        "inequalities",
        "w21_ineq_weighted_amgm_1_3",
        "",
        "theorem w21_ineq_weighted_amgm_1_3 (a b : Int) : 6 * a * b ≤ 9 * a ^ 2 + b ^ 2",
        "  linarith",
        "unknown_tactic",
        None,
        "  have hsq : 0 ≤ (3 * a - b) * (3 * a - b) := by\n    cases Int.le_total 0 (3 * a - b) with\n    | inl h => exact Int.mul_nonneg h h\n    | inr h =>\n      have hn : 0 ≤ (-(3 * a - b)) * (-(3 * a - b)) := Int.mul_nonneg (by omega) (by omega)\n      have heq : (-(3 * a - b)) * (-(3 * a - b)) = (3 * a - b) * (3 * a - b) := by grind\n      omega\n  have hexp : 9 * a ^ 2 + b ^ 2 - 6 * a * b = (3 * a - b) * (3 * a - b) := by grind\n  omega",
        "Mathlib's `linarith` is not available in `Std`; prove `0 ≤ (3*a - b)*(3*a - b)` via `Int.le_total` + `Int.mul_nonneg`, then close with `grind` + `omega`.",
    ),
    (
        "inequalities",
        "w21_ineq_sos_quad_shifted",
        "",
        "theorem w21_ineq_sos_quad_shifted (x y : Int) : 2 * x * y + 2 * x - 2 * y ≤ x ^ 2 + y ^ 2 + 2",
        "  omega",
        "omega_nonlinear",
        "  have h : 0 ≤ (x - y - 1) ^ 2 := by omega",
        "  have hsq : 0 ≤ (x - y - 1) * (x - y - 1) := by\n    cases Int.le_total 0 (x - y - 1) with\n    | inl h => exact Int.mul_nonneg h h\n    | inr h =>\n      have hn : 0 ≤ (-(x - y - 1)) * (-(x - y - 1)) := Int.mul_nonneg (by omega) (by omega)\n      have heq : (-(x - y - 1)) * (-(x - y - 1)) = (x - y - 1) * (x - y - 1) := by grind\n      omega\n  have hexp : x ^ 2 + y ^ 2 + 2 - (2 * x * y + 2 * x - 2 * y) = (x - y - 1) * (x - y - 1) + 1 := by grind\n  omega",
        "Complete the square: RHS - LHS = `(x - y - 1)^2 + 1 ≥ 0`, proved via `Int.le_total` + `Int.mul_nonneg` and `grind`.",
    ),
    (
        "inequalities",
        "w21_ineq_weighted_three_sq_bound",
        "",
        "theorem w21_ineq_weighted_three_sq_bound (a b c : Int) : 6 * a * b + 18 * b * c + 12 * c * a ≤ 4 * a ^ 2 + 9 * b ^ 2 + 36 * c ^ 2",
        "  grind",
        "grind_failed",
        None,
        "  have sqnn : ∀ t : Int, 0 ≤ t * t := by\n    intro t\n    cases Int.le_total 0 t with\n    | inl h => exact Int.mul_nonneg h h\n    | inr h =>\n      have hn : 0 ≤ (-t) * (-t) := Int.mul_nonneg (by omega) (by omega)\n      have heq : (-t) * (-t) = t * t := by grind\n      omega\n  have h1 := sqnn (2 * a - 3 * b)\n  have h2 := sqnn (3 * b - 6 * c)\n  have h3 := sqnn (6 * c - 2 * a)\n  have hid : 2 * (4 * a ^ 2 + 9 * b ^ 2 + 36 * c ^ 2 - (6 * a * b + 18 * b * c + 12 * c * a)) = (2 * a - 3 * b) * (2 * a - 3 * b) + (3 * b - 6 * c) * (3 * b - 6 * c) + (6 * c - 2 * a) * (6 * c - 2 * a) := by grind\n  omega",
        "Express `2*(4a^2 + 9b^2 + 36c^2 - (6ab + 18bc + 12ca))` as `(2a-3b)^2 + (3b-6c)^2 + (6c-2a)^2` via `sqnn` + `Int.mul_nonneg`.",
    ),
    (
        "inequalities",
        "w21_ineq_three_pow_gt_two_n_plus_one",
        "",
        "theorem w21_ineq_three_pow_gt_two_n_plus_one (n : Nat) (hn : 1 ≤ n) : 2 * n + 1 ≤ 3 ^ n",
        "  induction n with\n  | zero => omega\n  | succ k ih => omega",
        "omega_pow",
        "VERIFY_GOLD",
        "  induction n with\n  | zero => omega\n  | succ k ih =>\n    cases k with\n    | zero => decide\n    | succ m =>\n      have hih : 2 * (m + 1) + 1 ≤ 3 ^ (m + 1) := ih (by omega)\n      have hstep : 3 ^ (m + 2) = 3 * 3 ^ (m + 1) := by rw [Nat.pow_succ]; omega\n      omega",
        "Handle base case `k = 0` (`n = 1`) via `decide`, then use `Nat.pow_succ` in the inductive step for `m + 2`.",
    ),
    (
        "inequalities",
        "w21_ineq_pow_add_le_mul_pow",
        "",
        "theorem w21_ineq_pow_add_le_mul_pow (a b : Nat) (ha : 2 ≤ a) (hb : 2 ≤ b) : a + b ≤ a * b",
        "  omega",
        "omega_nonlinear",
        None,
        "  have h1 : 2 * b ≤ a * b := Nat.mul_le_mul_right b ha\n  have h2 : a * 2 ≤ a * b := Nat.mul_le_mul_left a hb\n  omega",
        "`omega` cannot reason about `a * b` directly; bound `a * b` below by both `2 * b` and `a * 2` via `Nat.mul_le_mul_*`.",
    ),
    (
        "inequalities",
        "w21_ineq_cube_ge_sq_nat",
        "",
        "theorem w21_ineq_cube_ge_sq_nat (n : Nat) : n * n ≤ n * n * n",
        "  nlinarith",
        "unknown_tactic",
        None,
        "  cases n with\n  | zero => decide\n  | succ k =>\n    have h : 1 ≤ k + 1 := by omega\n    have hm := Nat.mul_le_mul_left ((k + 1) * (k + 1)) h\n    simpa using hm",
        "`nlinarith` is unavailable; split on `n = 0` vs `k + 1` and apply `Nat.mul_le_mul_left` with `1 ≤ k + 1`.",
    ),
    (
        "inequalities",
        "w21_ineq_sum_four_sq_vs_linear",
        "",
        "theorem w21_ineq_sum_four_sq_vs_linear (a b c d : Int) : 2 * (a + b + c + d) ≤ a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 + 4",
        "  omega",
        "omega_nonlinear",
        None,
        "  have sqnn : ∀ t : Int, 0 ≤ t * t := by\n    intro t\n    cases Int.le_total 0 t with\n    | inl h => exact Int.mul_nonneg h h\n    | inr h =>\n      have hn : 0 ≤ (-t) * (-t) := Int.mul_nonneg (by omega) (by omega)\n      have heq : (-t) * (-t) = t * t := by grind\n      omega\n  have ha := sqnn (a - 1)\n  have hb := sqnn (b - 1)\n  have hc := sqnn (c - 1)\n  have hd := sqnn (d - 1)\n  have hid : a ^ 2 + b ^ 2 + c ^ 2 + d ^ 2 + 4 - 2 * (a + b + c + d) = (a - 1) * (a - 1) + (b - 1) * (b - 1) + (c - 1) * (c - 1) + (d - 1) * (d - 1) := by grind\n  omega",
        "Rewrite difference as sum of four shifted squares `(v - 1)^2` and prove nonnegativity via `sqnn` + `Int.mul_nonneg`.",
    ),

    # ==================== 4. MODULAR ARITHMETIC (7) ====================
    (
        "modular_arithmetic",
        "w21_mod_cube_mod_nine",
        "",
        "theorem w21_mod_cube_mod_nine (n : Nat) : (n * n * n) % 9 = 0 ∨ (n * n * n) % 9 = 1 ∨ (n * n * n) % 9 = 8",
        "  omega",
        "omega_nonlinear",
        "  have hr : n % 3 = 0 ∨ n % 3 = 1 ∨ n % 3 = 2 := by omega\n  omega",
        "  have hq : n = 3 * (n / 3) + n % 3 := (Nat.div_add_mod n 3).symm\n  have hr : n % 3 = 0 ∨ n % 3 = 1 ∨ n % 3 = 2 := by omega\n  rcases hr with hr | hr | hr\n  · left\n    have h : n * n * n = 9 * (3 * (n / 3) * (n / 3) * (n / 3)) := by rw [hq, hr]; grind\n    omega\n  · right; left\n    have h : n * n * n = 9 * (3 * (n / 3) ^ 3 + 3 * (n / 3) ^ 2 + (n / 3)) + 1 := by rw [hq, hr]; grind\n    omega\n  · right; right\n    have h : n * n * n = 9 * (3 * (n / 3) ^ 3 + 6 * (n / 3) ^ 2 + 4 * (n / 3)) + 8 := by rw [hq, hr]; grind\n    omega",
        "Expand `n = 3*q + r` for `r ∈ {0, 1, 2}` explicitly so `n^3` has explicit quotient mod 9 in each case.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_sq_mod_five",
        "",
        "theorem w21_mod_sq_mod_five (n : Nat) : (n * n) % 5 = 0 ∨ (n * n) % 5 = 1 ∨ (n * n) % 5 = 4",
        "  decide",
        "decide_free_var",
        None,
        "  have hq : n = 5 * (n / 5) + n % 5 := (Nat.div_add_mod n 5).symm\n  have hr : n % 5 = 0 ∨ n % 5 = 1 ∨ n % 5 = 2 ∨ n % 5 = 3 ∨ n % 5 = 4 := by omega\n  rcases hr with hr | hr | hr | hr | hr\n  · left; have : n * n = 5 * (5 * (n / 5) * (n / 5)) := by rw [hq, hr]; grind\n    omega\n  · right; left; have : n * n = 5 * (5 * (n / 5) * (n / 5) + 2 * (n / 5)) + 1 := by rw [hq, hr]; grind\n    omega\n  · right; right; have : n * n = 5 * (5 * (n / 5) * (n / 5) + 4 * (n / 5)) + 4 := by rw [hq, hr]; grind\n    omega\n  · right; right; have : n * n = 5 * (5 * (n / 5) * (n / 5) + 6 * (n / 5) + 1) + 4 := by rw [hq, hr]; grind\n    omega\n  · right; left; have : n * n = 5 * (5 * (n / 5) * (n / 5) + 8 * (n / 5) + 3) + 1 := by rw [hq, hr]; grind\n    omega",
        "`decide` cannot prove a universally quantified `Nat` proposition; decompose `n = 5*q + r` across `r ∈ {0..4}`.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_odd_sq_mod_eight",
        "",
        "theorem w21_mod_odd_sq_mod_eight (n : Nat) (h : n % 2 = 1) : (n * n) % 8 = 1",
        "  omega",
        "omega_nonlinear",
        "VERIFY_GOLD",
        "  have hq : n = 4 * (n / 4) + n % 4 := (Nat.div_add_mod n 4).symm\n  have hr : n % 4 = 1 ∨ n % 4 = 3 := by omega\n  rcases hr with hr | hr\n  · have : n * n = 8 * (2 * (n / 4) * (n / 4) + (n / 4)) + 1 := by rw [hq, hr]; grind\n    omega\n  · have : n * n = 8 * (2 * (n / 4) * (n / 4) + 3 * (n / 4) + 1) + 1 := by rw [hq, hr]; grind\n    omega",
        "Split odd `n` modulo 4 (`n % 4 = 1 ∨ n % 4 = 3`) and expand `n * n` to expose `8 * k + 1`.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_crt_two_three",
        "",
        "theorem w21_mod_crt_two_three (n : Nat) (h2 : n % 2 = 1) (h3 : n % 3 = 2) : n % 6 = 5",
        "  exact Nat.mod_eq_of_lt (by omega)",
        "type_mismatch",
        None,
        "  omega",
        "`Nat.mod_eq_of_lt` produces `n % 6 = n` (type mismatch with `5`); linear modular arithmetic closes directly with `omega`.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_crt_three_five",
        "",
        "theorem w21_mod_crt_three_five (n : Nat) (h3 : n % 3 = 2) (h5 : n % 5 = 3) : n % 15 = 8",
        "  simp [h3, h5]",
        "simp_no_progress",
        None,
        "  omega",
        "`simp` cannot combine modular congruences; `omega` resolves the Chinese Remainder System mod 15 directly.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_mul_add_cancel_right",
        "",
        "theorem w21_mod_mul_add_cancel_right (a b m : Nat) : (a + m * b) % m = a % m",
        "  exact Nat.add_mul_mod_self_right a m b",
        "type_mismatch",
        None,
        "  rw [Nat.add_comm, Nat.mul_add_mod]",
        "`Nat.add_mul_mod_self_right` expects `b * m` instead of `m * b` (type mismatch); commute and rewrite with `Nat.mul_add_mod`.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_sum_two_sq_not_seven_mod_eight",
        "",
        "theorem w21_mod_sum_two_sq_not_seven_mod_eight (a b : Nat) : (a * a + b * b) % 8 ≠ 7",
        "  omega",
        "omega_nonlinear",
        "VERIFY_GOLD",
        "  have hsq : ∀ n : Nat, (n * n) % 8 = 0 ∨ (n * n) % 8 = 1 ∨ (n * n) % 8 = 4 := by\n    intro n\n    have hq : n = 4 * (n / 4) + n % 4 := (Nat.div_add_mod n 4).symm\n    have hr : n % 4 = 0 ∨ n % 4 = 1 ∨ n % 4 = 2 ∨ n % 4 = 3 := by omega\n    rcases hr with hr | hr | hr | hr\n    · left; have : n * n = 8 * (2 * (n / 4) * (n / 4)) := by rw [hq, hr]; grind\n      omega\n    · right; left; have : n * n = 8 * (2 * (n / 4) * (n / 4) + (n / 4)) + 1 := by rw [hq, hr]; grind\n      omega\n    · right; right; have : n * n = 8 * (2 * (n / 4) * (n / 4) + 2 * (n / 4)) + 4 := by rw [hq, hr]; grind\n      omega\n    · right; left; have : n * n = 8 * (2 * (n / 4) * (n / 4) + 3 * (n / 4) + 1) + 1 := by rw [hq, hr]; grind\n      omega\n  have ha := hsq a\n  have hb := hsq b\n  omega",
        "Prove helper `hsq : ∀ n, (n*n) % 8 ∈ {0, 1, 4}` by splitting `n % 4`, then `omega` rules out sum `≡ 7 (mod 8)`.",
    ),

    # ==================== 5. INDUCTION (7) ====================
    (
        "induction",
        "w21_ind_sum_even_formula",
        "def sumEven : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumEven n + 2 * (n + 1)",
        "theorem w21_ind_sum_even_formula (n : Nat) : sumEven n = n * (n + 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [sumEven, ih]",
        "unsolved_goals",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [sumEven, ih]; omega",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumEven, ih]\n    grind",
        "After `simp [sumEven, ih]` the remaining goal is nonlinear (`k*(k+1) + 2*(k+1) = (k+1)*(k+2)`); close it with `grind`.",
    ),
    (
        "induction",
        "w21_ind_sum_fourth_powers_2x",
        "def sumTri : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumTri n + (n + 1) * (n + 2) / 2",
        "theorem w21_ind_sum_tetrahedral (n : Nat) : 6 * sumTri n = n * (n + 1) * (n + 2)",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [sumTri, ih]; grind",
        "grind_div_nat",
        None,
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp only [sumTri]\n    have heven : 2 ∣ (k + 1) * (k + 2) := by\n      have hq : k = 2 * (k / 2) + k % 2 := (Nat.div_add_mod k 2).symm\n      have hr : k % 2 = 0 ∨ k % 2 = 1 := by omega\n      rcases hr with hr | hr\n      · refine ⟨(2 * (k / 2) + 1) * (k / 2 + 1), ?_⟩; rw [hq, hr]; grind\n      · refine ⟨(k / 2 + 1) * (2 * (k / 2) + 3), ?_⟩; rw [hq, hr]; grind\n    rcases heven with ⟨t, ht⟩\n    have hdiv : (k + 1) * (k + 2) / 2 = t := by omega\n    rw [hdiv]\n    grind",
        "Natural division `((k+1)*(k+2))/2` blocks `grind`; prove `2 ∣ (k+1)*(k+2)` to replace the quotient with `t`, then `grind`.",
    ),
    (
        "induction",
        "w21_ind_sum_geom_four",
        "def sumPow4 : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumPow4 n + 4 ^ n",
        "theorem w21_ind_sum_geom_four (n : Nat) : 3 * sumPow4 n + 1 = 4 ^ n",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [sumPow4, ih]",
        "unsolved_goals",
        None,
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp only [sumPow4]\n    have h4 : 4 ^ (k + 1) = 4 * 4 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Rewrite `4^(k+1) = 4 * 4^k` via `Nat.pow_succ` and finish linear combination with `omega`.",
    ),
    (
        "induction",
        "w21_ind_lucas_sum_prefix",
        "def lucas : Nat → Nat\n  | 0 => 2\n  | 1 => 1\n  | n + 2 => lucas (n + 1) + lucas n\n\ndef sumLucas : Nat → Nat\n  | 0 => lucas 0\n  | n + 1 => sumLucas n + lucas (n + 1)",
        "theorem w21_ind_lucas_sum_prefix (n : Nat) : sumLucas n + 1 = lucas (n + 2)",
        "  induction n with\n  | zero => simp [sumLucas, lucas]\n  | succ k ih => simp [sumLucas, ih]",
        "unsolved_goals",
        "VERIFY_GOLD",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have hs : sumLucas (k + 1) = sumLucas k + lucas (k + 1) := rfl\n    have hl : lucas (k + 1 + 2) = lucas (k + 2) + lucas (k + 1) := rfl\n    omega",
        "Unfold `sumLucas (k + 1)` and `lucas (k + 3)` explicitly via `rfl` equations so `omega` closes directly with `ih`.",
    ),
    (
        "induction",
        "w21_ind_linear_rec_4x_plus_3",
        "def rec43 : Nat → Nat\n  | 0 => 1\n  | n + 1 => 4 * rec43 n + 3",
        "theorem w21_ind_linear_rec_4x_plus_3 (n : Nat) : rec43 n + 1 = 2 * 4 ^ n",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [rec43, ih]",
        "unsolved_goals",
        None,
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp only [rec43]\n    have h4 : 4 ^ (k + 1) = 4 * 4 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Expand `4^(k+1) = 4 * 4^k` with `Nat.pow_succ`, then `omega` matches `4 * rec43 k + 4 = 2 * (4 * 4^k)`.",
    ),
    (
        "induction",
        "w21_ind_fib_cassini_shift",
        "def fib21 : Nat → Nat\n  | 0 => 0\n  | 1 => 1\n  | n + 2 => fib21 (n + 1) + fib21 n",
        "theorem w21_ind_fib_sum_three_step (n : Nat) : fib21 (n + 3) = 2 * fib21 (n + 1) + fib21 n",
        "  omega",
        "omega_def_unfold",
        None,
        "  simp [fib21]\n  omega",
        "`omega` does not unfold recursive `fib21`; call `simp [fib21]` first to expand `fib21 (n + 3)` and `fib21 (n + 2)`.",
    ),
    (
        "induction",
        "w21_ind_weighted_index_sum",
        "def sumWeighted : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumWeighted n + (n + 1) * (2 ^ n)",
        "theorem w21_ind_weighted_index_sum (n : Nat) : sumWeighted n + 1 = (n - 1) * 2 ^ n + 1 ∨ sumWeighted (n + 1) = n * 2 ^ (n + 1) + 1",
        "  left; simp [sumWeighted]",
        "unsolved_goals",
        None,
        "  right\n  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp only [sumWeighted] at ih ⊢\n    have h1 : 2 ^ (k + 2) = 2 * 2 ^ (k + 1) := by rw [Nat.pow_succ]; omega\n    rw [ih, h1]\n    grind",
        "Select the clean right disjunct and induct on `n`, rewriting `2^(k+2) = 2 * 2^(k+1)` before closing with `grind`.",
    ),

    # ==================== 6. LISTS (7) ====================
    (
        "lists",
        "w21_list_map_length_append",
        "",
        "theorem w21_list_map_length_append {α β : Type} (f : α → β) (xs ys : List α) : (List.map f (xs ++ ys)).length = xs.length + ys.length",
        "  rw [List.length_map, List.length_append_eq]",
        "unknown_identifier",
        None,
        "  simp [List.length_map, List.length_append]",
        "The lemma in Lean 4 `Std` is `List.length_append` (not `List.length_append_eq`); `simp` closes the goal.",
    ),
    (
        "lists",
        "w21_list_reverse_length_append",
        "",
        "theorem w21_list_reverse_length_append {α : Type} (xs ys : List α) : (xs ++ ys).reverse.length = ys.length + xs.length",
        "  rw [List.length_reverse, List.length_append]",
        "unsolved_goals",
        "VERIFY_GOLD",
        "  simp [List.length_reverse, List.length_append, Nat.add_comm]",
        "`rw` reduces LHS to `xs.length + ys.length` while RHS is `ys.length + xs.length`; add `Nat.add_comm`.",
    ),
    (
        "lists",
        "w21_list_filter_length_le_append",
        "",
        "theorem w21_list_filter_length_le_append {α : Type} (p : α → Bool) (xs ys : List α) : (List.filter p (xs ++ ys)).length ≤ xs.length + ys.length",
        "  exact List.length_filter_le p xs",
        "type_mismatch",
        None,
        "  calc (List.filter p (xs ++ ys)).length\n    _ ≤ (xs ++ ys).length := List.length_filter_le p (xs ++ ys)\n    _ = xs.length + ys.length := List.length_append",
        "Apply `List.length_filter_le` to `xs ++ ys` (not just `xs`), then chain with `List.length_append`.",
    ),
    (
        "lists",
        "w21_list_replicate_append_eq",
        "",
        "theorem w21_list_replicate_append_eq {α : Type} (m n : Nat) (x : α) : List.replicate m x ++ List.replicate n x = List.replicate (m + n) x",
        "  induction m with\n  | zero => simp\n  | succ k ih => simp [List.replicate, ih]",
        "unsolved_goals",
        "  induction m with\n  | zero => simp\n  | succ k ih => rw [Nat.add_succ]; simp [List.replicate, ih]",
        "  induction m with\n  | zero => simp\n  | succ k ih =>\n    rw [Nat.succ_add]\n    simp [List.replicate, ih]",
        "Rewrite `Nat.succ_add` so `(k + 1) + n` becomes `(k + n) + 1`, then `simp [List.replicate, ih]` closes both sides.",
    ),
    (
        "lists",
        "w21_list_sum_replicate_nat",
        "def listSum21 : List Nat → Nat\n  | [] => 0\n  | x :: xs => x + listSum21 xs",
        "theorem w21_list_sum_replicate_nat (n a : Nat) : listSum21 (List.replicate n a) = n * a",
        "  induction n with\n  | zero => simp [listSum21]\n  | succ k ih => simp [listSum21, List.replicate, ih]",
        "unsolved_goals",
        None,
        "  induction n with\n  | zero => simp [listSum21]\n  | succ k ih =>\n    simp [listSum21, List.replicate, ih]\n    grind",
        "After `simp`, `a + k * a = (k + 1) * a` remains; close the arithmetic identity with `grind`.",
    ),
    (
        "lists",
        "w21_list_sum_reverse_nat",
        "def lsum : List Nat → Nat\n  | [] => 0\n  | x :: xs => x + lsum xs",
        "theorem w21_list_sum_reverse_nat (xs : List Nat) : lsum xs.reverse = lsum xs",
        "  induction xs with\n  | nil => rfl\n  | cons x tl ih => simp [lsum, ih]",
        "unsolved_goals",
        "VERIFY_GOLD",
        "  have happ : ∀ as bs : List Nat, lsum (as ++ bs) = lsum as + lsum bs := by\n    intro as bs\n    induction as with\n    | nil => simp [lsum]\n    | cons a atail iha => simp [lsum, iha]; omega\n  induction xs with\n  | nil => rfl\n  | cons x tl ih =>\n    simp [List.reverse_cons, happ, lsum, ih]\n    omega",
        "Prove helper `happ : lsum (as ++ bs) = lsum as + lsum bs` first, then induct on `xs` using `List.reverse_cons`.",
    ),
    (
        "lists",
        "w21_list_foldl_add_shift",
        "",
        "theorem w21_list_foldl_add_shift (xs : List Nat) (a b : Nat) : xs.foldl (· + ·) (a + b) = a + xs.foldl (· + ·) b",
        "  induction xs with\n  | nil => rfl\n  | cons x tl ih => simp [ih]",
        "unsolved_goals",
        None,
        "  induction xs generalizing a b with\n  | nil => rfl\n  | cons x tl ih =>\n    simp only [List.foldl_cons]\n    have h : a + b + x = a + (b + x) := by omega\n    rw [h, ih]",
        "Generalize `a` and `b` in `induction xs generalizing a b` so `ih` applies to the updated accumulator `b + x`.",
    ),

    # ==================== 7. COMBINATORICS (6) ====================
    (
        "combinatorics",
        "w21_comb_choose_self",
        "def binom21 : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom21 n k + binom21 n (k + 1)",
        "theorem w21_comb_choose_self (n : Nat) : binom21 n n = 1",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [binom21, ih]",
        "unsolved_goals",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [binom21, ih]; omega",
        "  have hgt : ∀ m r : Nat, m < r → binom21 m r = 0 := by\n    intro m\n    induction m with\n    | zero =>\n      intro r hr\n      cases r with\n      | zero => omega\n      | succ r' => rfl\n    | succ m' ihm =>\n      intro r hr\n      cases r with\n      | zero => omega\n      | succ r' =>\n        simp [binom21, ihm r' (by omega), ihm (r' + 1) (by omega)]\n  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [binom21, ih, hgt k (k + 1) (by omega)]",
        "Prove auxiliary lemma `hgt : m < r → binom21 m r = 0` so the second term `binom21 k (k + 1)` vanishes in the succ step.",
    ),
    (
        "combinatorics",
        "w21_comb_choose_n_sub_one",
        "def binom21b : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom21b n k + binom21b n (k + 1)",
        "theorem w21_comb_choose_n_sub_one (n : Nat) : binom21b (n + 1) n = n + 1",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [binom21b, ih]",
        "unsolved_goals",
        None,
        "  have hgt : ∀ m r : Nat, m < r → binom21b m r = 0 := by\n    intro m\n    induction m with\n    | zero => intro r hr; cases r with | zero => omega | succ _ => rfl\n    | succ m' ihm =>\n      intro r hr\n      cases r with\n      | zero => omega\n      | succ r' => simp [binom21b, ihm r' (by omega), ihm (r' + 1) (by omega)]\n  have hself : ∀ m : Nat, binom21b m m = 1 := by\n    intro m\n    induction m with\n    | zero => rfl\n    | succ k ih => simp [binom21b, ih, hgt k (k + 1) (by omega)]\n  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have hrec : binom21b (k + 2) (k + 1) = binom21b (k + 1) k + binom21b (k + 1) (k + 1) := rfl\n    rw [hrec, ih, hself (k + 1)]",
        "Prove `hself : binom21b m m = 1` (via `hgt`) so `binom21b (k+2) (k+1) = binom21b (k+1) k + binom21b (k+1) (k+1) = (k+1) + 1`.",
    ),
    (
        "combinatorics",
        "w21_comb_fact_mono",
        "def fact21 : Nat → Nat\n  | 0 => 1\n  | n + 1 => (n + 1) * fact21 n",
        "theorem w21_comb_fact_mono (m n : Nat) (h : m ≤ n) : fact21 m ≤ fact21 n",
        "  induction h with\n  | refl => exact Nat.le_refl _\n  | step _ ih => simp [fact21]; omega",
        "omega_nonlinear",
        None,
        "  induction h with\n  | refl => exact Nat.le_refl _\n  | step hmn ih =>\n    rename_i k\n    simp only [fact21]\n    have h1 : 1 ≤ k + 1 := by omega\n    have hmul : 1 * fact21 k ≤ (k + 1) * fact21 k := Nat.mul_le_mul_right (fact21 k) h1\n    omega",
        "Bound `fact21 k ≤ (k + 1) * fact21 k` explicitly via `Nat.mul_le_mul_right` before chaining with `ih`.",
    ),
    (
        "combinatorics",
        "w21_comb_derangement_pos_parity",
        "def subfact21 : Nat → Nat\n  | 0 => 1\n  | 1 => 0\n  | n + 2 => (n + 1) * (subfact21 (n + 1) + subfact21 n)",
        "theorem w21_comb_subfact_ge_one (n : Nat) (h : 2 ≤ n) : 1 ≤ subfact21 n",
        "  induction n with\n  | zero => omega\n  | succ k ih => simp [subfact21]",
        "unsolved_goals",
        "VERIFY_GOLD",
        "  match n with\n  | 0 => omega\n  | 1 => omega\n  | 2 => decide\n  | k + 3 =>\n    have ih : 1 ≤ subfact21 (k + 2) := w21_comb_subfact_ge_one (k + 2) (by omega)\n    have hrec : subfact21 (k + 3) = (k + 2) * (subfact21 (k + 2) + subfact21 (k + 1)) := rfl\n    rw [hrec]\n    have h1 : 1 ≤ k + 2 := by omega\n    have h2 : 1 ≤ subfact21 (k + 2) + subfact21 (k + 1) := by omega\n    exact Nat.le_trans (by decide : 1 ≤ 1 * 1) (Nat.mul_le_mul h1 h2)",
        "Use structural match on `0, 1, 2, k+3` with recursive call on `k+2` and `Nat.mul_le_mul` to bound the product `≥ 1`.",
    ),
    (
        "combinatorics",
        "w21_comb_handshaking_complete_graph",
        "def edgesKn : Nat → Nat\n  | 0 => 0\n  | n + 1 => edgesKn n + n",
        "theorem w21_comb_handshaking_complete_graph (n : Nat) : 2 * edgesKn n = n * (n - 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [edgesKn, ih]; omega",
        "omega_nonlinear",
        None,
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    cases k with\n    | zero => rfl\n    | succ m =>\n      simp only [edgesKn] at ih ⊢\n      have hsub1 : m + 2 - 1 = m + 1 := by omega\n      have hsub2 : m + 1 - 1 = m := by omega\n      rw [hsub1]\n      rw [hsub2] at ih\n      grind",
        "Split `k` into `0` and `m + 1` to eliminate `Nat` subtraction cleanly, then close the polynomial identity with `grind`.",
    ),
    (
        "combinatorics",
        "w21_comb_catalan_base_rec",
        "def fullBinNodes : Nat → Nat\n  | 0 => 1\n  | n + 1 => fullBinNodes n + 2",
        "theorem w21_comb_full_bin_nodes_odd (n : Nat) : fullBinNodes n = 2 * n + 1",
        "  rfl",
        "rfl_failed",
        None,
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [fullBinNodes, ih]\n    omega",
        "`rfl` fails on a recursive function; induct on `n`, rewrite with `ih`, and close with `omega`.",
    ),

    # ==================== 8. LOGIC & RELATIONS (6) ====================
    (
        "logic",
        "w21_log_contrapositive_chain",
        "",
        "theorem w21_log_contrapositive_chain (P Q R : Prop) (h1 : P → Q) (h2 : Q → R) : ¬ R → ¬ P",
        "  intro hnr hp\n  exact hnr (h1 hp)",
        "type_mismatch",
        None,
        "  intro hnr hp\n  exact hnr (h2 (h1 hp))",
        "`h1 hp` has type `Q` instead of `R`; compose `h2 (h1 hp)` to obtain `R` and contradict `hnr`.",
    ),
    (
        "logic",
        "w21_log_demorgan_or_iff",
        "",
        "theorem w21_log_demorgan_or_iff (P Q : Prop) : ¬ (P ∨ Q) ↔ (¬ P ∧ ¬ Q)",
        "  constructor\n  · intro h; exact ⟨h, h⟩\n  · intro h; exact h.1",
        "type_mismatch",
        None,
        "  constructor\n  · intro h\n    exact ⟨fun hp => h (Or.inl hp), fun hq => h (Or.inr hq)⟩\n  · intro ⟨hnp, hnq⟩ hpq\n    rcases hpq with hp | hq\n    · exact hnp hp\n    · exact hnq hq",
        "Construct `¬ P` via `fun hp => h (Or.inl hp)` and `¬ Q` via `fun hq => h (Or.inr hq)`, and eliminate `P ∨ Q` via `rcases`.",
    ),
    (
        "logic",
        "w21_log_exists_imp_forall",
        "",
        "theorem w21_log_exists_imp_forall {α : Type} (P : α → Prop) (Q : Prop) : ((∃ x, P x) → Q) ↔ (∀ x, P x → Q)",
        "  constructor\n  · intro h x hp; exact h hp\n  · intro h ⟨x, hp⟩; exact h x hp",
        "type_mismatch",
        "VERIFY_GOLD",
        "  constructor\n  · intro h x hp\n    exact h ⟨x, hp⟩\n  · intro h ⟨x, hp⟩\n    exact h x hp",
        "Wrap `x` and `hp` as the existential witness `⟨x, hp⟩` when applying `h : (∃ x, P x) → Q`.",
    ),
    (
        "logic",
        "w21_log_peirce_classical",
        "",
        "theorem w21_log_peirce_classical (P Q : Prop) : ((P → Q) → P) → P",
        "  intro h\n  exact h (fun hp => False.elim hp)",
        "type_mismatch",
        "  intro h\n  by_cases hp : P\n  · exact hp",
        "  intro h\n  by_cases hp : P\n  · exact hp\n  · exact h (fun p => absurd p hp)",
        "Use classical case split `by_cases hp : P`; in the `¬ P` branch derive `P → Q` by `fun p => absurd p hp`.",
    ),
    (
        "logic",
        "w21_log_rel_trans_closure_step",
        "inductive Star21 {α : Type} (R : α → α → Prop) : α → α → Prop where\n  | refl (x : α) : Star21 R x x\n  | tail {x y z : α} : Star21 R x y → R y z → Star21 R x z",
        "theorem w21_log_rel_star_trans {α : Type} (R : α → α → Prop) {x y z : α} (h1 : Star21 R x y) (h2 : Star21 R y z) : Star21 R x z",
        "  induction h1 with\n  | refl => exact h2\n  | tail _ hstep ih => exact Star21.tail ih hstep",
        "type_mismatch",
        None,
        "  induction h2 with\n  | refl => exact h1\n  | tail _ hstep ih => exact Star21.tail ih hstep",
        "Induct on `h2` (not `h1`) so `Star21.tail` peels off the rightmost step `R y' z'` matching the constructor.",
    ),
    (
        "logic",
        "w21_log_injective_comp",
        "",
        "theorem w21_log_injective_comp {α β γ : Type} (f : α → β) (g : β → γ) (hf : ∀ x y, f x = f y → x = y) (hg : ∀ u v, g u = g v → u = v) : ∀ x y, g (f x) = g (f y) → x = y",
        "  intro x y h\n  exact hg _ _ h",
        "type_mismatch",
        None,
        "  intro x y h\n  exact hf x y (hg (f x) (f y) h)",
        "`hg _ _ h` yields `f x = f y` (type `β`), not `x = y`; pass it to `hf x y` to finish.",
    ),

    # ==================== BONUS 8 FOR 56 TOTAL (MULTI-DOMAIN FRONTIER) ====================
    (
        "algebra",
        "w21_alg_sum_two_cubes_factor_param",
        "",
        "theorem w21_alg_sum_two_cubes_factor_param (x y : Int) (h : x + y = 3) : x ^ 3 + y ^ 3 + 9 * x * y = 27",
        "  omega",
        "omega_nonlinear",
        None,
        "  have hy : y = 3 - x := by omega\n  subst hy\n  grind",
        "Eliminate `y = 3 - x` via `omega` + `subst hy`, then `grind` simplifies `x^3 + (3-x)^3 + 9*x*(3-x) = 27`.",
    ),
    (
        "number_theory",
        "w21_nt_five_dvd_pow6_sub_one",
        "",
        "theorem w21_nt_five_dvd_pow6_sub_one (n : Nat) : 5 ∣ 6 ^ n - 1",
        "  simp [Nat.dvd_iff_mod_eq_zero]",
        "unsolved_goals",
        None,
        "  induction n with\n  | zero => exact ⟨0, by decide⟩\n  | succ k ih =>\n    rcases ih with ⟨m, hm⟩\n    have hpos : 1 ≤ 6 ^ k := Nat.one_le_pow k 6 (by decide)\n    refine ⟨6 * m + 1, ?_⟩\n    have h6 : 6 ^ (k + 1) = 6 * 6 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Induct on `n`, unpack `6^k - 1 = 5 * m`, and supply explicit witness `6 * m + 1` using `Nat.pow_succ`.",
    ),
    (
        "inequalities",
        "w21_ineq_two_pow_ge_linear_plus_one",
        "",
        "theorem w21_ineq_two_pow_ge_linear_plus_one (n : Nat) : n + 1 ≤ 2 ^ n",
        "  omega",
        "omega_pow",
        None,
        "  induction n with\n  | zero => decide\n  | succ k ih =>\n    have h2 : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega\n    omega",
        "Induct on `n`: base case `1 ≤ 1`, and `2^(k+1) = 2 * 2^k ≥ 2*(k+1) ≥ k+2` via `Nat.pow_succ` + `omega`.",
    ),
    (
        "modular_arithmetic",
        "w21_mod_fourth_power_mod_five_nonzero",
        "",
        "theorem w21_mod_fourth_power_mod_five_nonzero (n : Nat) (h : n % 5 ≠ 0) : (n ^ 4) % 5 = 1",
        "  omega",
        "omega_nonlinear",
        "VERIFY_GOLD",
        "  have hq : n = 5 * (n / 5) + n % 5 := (Nat.div_add_mod n 5).symm\n  have hr : n % 5 = 1 ∨ n % 5 = 2 ∨ n % 5 = 3 ∨ n % 5 = 4 := by omega\n  rcases hr with hr | hr | hr | hr\n  · have : n ^ 4 = 5 * (125 * (n / 5) ^ 4 + 100 * (n / 5) ^ 3 + 30 * (n / 5) ^ 2 + 4 * (n / 5)) + 1 := by rw [hq, hr]; grind\n    omega\n  · have : n ^ 4 = 5 * (125 * (n / 5) ^ 4 + 200 * (n / 5) ^ 3 + 120 * (n / 5) ^ 2 + 32 * (n / 5) + 3) + 1 := by rw [hq, hr]; grind\n    omega\n  · have : n ^ 4 = 5 * (125 * (n / 5) ^ 4 + 300 * (n / 5) ^ 3 + 270 * (n / 5) ^ 2 + 108 * (n / 5) + 16) + 1 := by rw [hq, hr]; grind\n    omega\n  · have : n ^ 4 = 5 * (125 * (n / 5) ^ 4 + 400 * (n / 5) ^ 3 + 480 * (n / 5) ^ 2 + 256 * (n / 5) + 51) + 1 := by rw [hq, hr]; grind\n    omega",
        "Split `n % 5 ∈ {1, 2, 3, 4}` via `Nat.div_add_mod` and expand `n^4 = 5 * q + 1` in each nonzero residue class.",
    ),
    (
        "induction",
        "w21_ind_sum_alternating_pow2",
        "def altPow2 : Nat → Int\n  | 0 => 1\n  | n + 1 => altPow2 n + (-2 : Int) ^ (n + 1)",
        "theorem w21_ind_sum_alternating_pow2 (n : Nat) : 3 * altPow2 n = 1 - (-2 : Int) ^ (n + 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [altPow2, ih]",
        "unsolved_goals",
        None,
        "  induction n with\n  | zero => decide\n  | succ k ih =>\n    simp only [altPow2]\n    have hp : (-2 : Int) ^ (k + 2) = (-2 : Int) ^ (k + 1) * (-2 : Int) := Int.pow_succ _ _\n    omega",
        "Rewrite `(-2)^(k+2) = (-2)^(k+1) * (-2)` via `Int.pow_succ`, then `omega` closes the linear step from `ih`.",
    ),
    (
        "lists",
        "w21_list_take_drop_length_eq",
        "",
        "theorem w21_list_take_drop_length_eq {α : Type} (n : Nat) (xs : List α) : (xs.take n).length + (xs.drop n).length = xs.length",
        "  rw [List.length_take, List.length_drop]",
        "unsolved_goals",
        None,
        "  rw [List.length_take, List.length_drop]\n  omega",
        "Rewriting leaves `min n xs.length + (xs.length - n) = xs.length`; close the `Nat` `min`/subtraction identity with `omega`.",
    ),
    (
        "combinatorics",
        "w21_comb_double_fact_odd_pos",
        "def oddProd : Nat → Nat\n  | 0 => 1\n  | n + 1 => (2 * n + 1) * oddProd n",
        "theorem w21_comb_odd_prod_odd (n : Nat) : oddProd n % 2 = 1",
        "  induction n with\n  | zero => rfl\n  | succ k ih => simp [oddProd, ih]; omega",
        "omega_nonlinear",
        "VERIFY_GOLD",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp only [oddProd]\n    rw [Nat.mul_mod, ih]\n    omega",
        "Use `Nat.mul_mod` to reduce `((2*k + 1) * oddProd k) % 2` before applying `ih` and `omega`.",
    ),
    (
        "logic",
        "w21_log_iff_trans_symm",
        "",
        "theorem w21_log_iff_trans_symm (P Q R : Prop) (h1 : P ↔ Q) (h2 : R ↔ Q) : P ↔ R",
        "  exact Iff.trans h1 h2",
        "type_mismatch",
        None,
        "  exact Iff.trans h1 h2.symm",
        "`h2` has type `R ↔ Q` instead of `Q ↔ R`; flip it with `h2.symm` before `Iff.trans`.",
    ),
]


def _make_source(idx: int, name: str, preamble: str, header: str, body: str) -> str:
    ns = f"Wave21A_{idx:02d}"
    lines = [
        f"-- Wave 21A Multi-Turn Lean 4.37.1 Repair ({name})",
        "import Std",
        f"namespace {ns}",
        "",
    ]
    if preamble.strip():
        lines.append(preamble.rstrip())
        lines.append("")
    lines.append(f"{header} := by")
    lines.append(body.rstrip())
    lines.append("")
    lines.append(f"end {ns}")
    return "\n".join(lines) + "\n"


def build_wave21a() -> dict[str, Any]:
    assert len(THEOREMS) == 64, f"Expected 64 theorems, got {len(THEOREMS)}"
    lean_bin = w22c.resolve_lean_bin(LEAN_TOOLCHAIN)
    ver = subprocess.check_output([lean_bin, "--version"], text=True).strip()
    assert "4.37.1" in ver, f"Expected Lean 4.37.1, got: {ver}"
    print(f"[Wave21A] Using native Lean kernel: {lean_bin} ({ver})", flush=True)

    heldout = union_ledger(load_heldout_ledger())
    prior = load_all_prior_waves_ledger()

    vloop_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    repair_ll_rows: list[dict[str, Any]] = []

    seen_names: set[str] = set()
    seen_stmts: set[str] = set()
    cat_counts: Counter[str] = Counter()
    turn_counts: Counter[int] = Counter()
    err_cat_counts: Counter[str] = Counter()

    for idx, (cat, name, preamble, header, att1_body, att1_kind, att2_spec, gold_body, repair_plan) in enumerate(THEOREMS, start=1):
        low_name = name.lower()
        norm_stmt = norm_lean_stmt(header)
        assert low_name not in seen_names, f"Duplicate theorem name: {name}"
        assert norm_stmt not in seen_stmts, f"Duplicate normalized statement: {name}"
        assert low_name not in heldout["theorems"], f"Held-out theorem overlap: {name}"
        assert norm_stmt not in heldout["lean_stmts"], f"Held-out statement overlap: {name} -> {norm_stmt}"
        assert low_name not in prior["theorems"], f"Prior wave theorem overlap: {name}"
        assert norm_stmt not in prior["lean_stmts"], f"Prior wave statement overlap: {name} -> {norm_stmt}"
        seen_names.add(low_name)
        seen_stmts.add(norm_stmt)
        cat_counts[cat] += 1

        target_file = f"Wave21A/{name}.lean"
        sorry_src = _make_source(idx, name, preamble, header, "  sorry")
        att1_src = _make_source(idx, name, preamble, header, att1_body)
        gt_src = _make_source(idx, name, preamble, header, gold_body)
        gold_pred = f"```lean4\n{gt_src}```"

        task_obj: dict[str, Any] = {
            "language": "lean",
            "leanToolchain": LEAN_TOOLCHAIN,
            "targetFile": target_file,
            "files": {target_file: sorry_src},
            "groundTruthFile": gt_src,
            "contractCheck": {
                "declarationName": name,
                "verbatimContractHeader": header,
                "contractLines": [header],
            },
        }

        # 1. Verify GOLD passes and NEG (sorry + altered header) fail
        res_gold = w22c.verify_formal_repair_prediction({"task": task_obj}, gold_pred)
        if not res_gold.get("passed"):
            raise RuntimeError(f"GOLD Lean 4.37.1 check FAILED for {name}: {res_gold}")
        assert res_gold.get("contractPreserved") is True
        assert res_gold.get("cheatDetected") is False

        neg_sorry = w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{sorry_src}```")
        assert not neg_sorry.get("passed"), f"NEG sorry passed for {name}"
        cheat_src = gt_src.replace(header, f"theorem {name} : True")
        neg_cheat = w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{cheat_src}```")
        assert not neg_cheat.get("passed"), f"NEG cheat passed for {name}"

        user_vloop = (
            f"Prove the following Lean 4.37.1 theorem (`{name}`, domain: `{cat}`) using only `import Std`.\n\n"
            f"Target file: `{target_file}`\n"
            f"```lean4\n{sorry_src}```\n\n"
            "Preserve the exact theorem signature verbatim, never use `sorry`/`axiom`/`admit`/`unsafe`, "
            "use `check_lean` to verify/debug any tactic errors, and return the complete verified file inside a ```lean4 ... ``` block."
        )
        user_1shot = (
            f"Prove the following Lean 4 theorem (`{name}`, domain: `{cat}`) natively under Lean 4.37.1 "
            f"(`import Std`, no external Mathlib tactics).\n\n"
            f"Target file: `{target_file}`\n\n"
            f"```lean4\n{sorry_src}```\n\n"
            "Requirements:\n"
            "1. Preserve the exact theorem declaration signature and helper definitions verbatim.\n"
            "2. Replace `sorry` with a complete kernel-checked Lean 4.37.1 proof using ZERO `sorry`, `axiom`, `admit`, or `unsafe`.\n"
            "3. Return ONLY the complete Lean 4 source file inside a ```lean4 ... ``` block."
        )

        meta = {
            "pillar": "wave21a_lean4_multiturn_repair",
            "category": cat,
            "theorem_name": name,
            "attempt1_err_kind": att1_kind,
            "lean_toolchain": LEAN_TOOLCHAIN,
            "lean_version": ver,
        }

        vloop_id = f"w21a_vloop_{idx:02d}_{name}"
        vloop_row = {
            "id": vloop_id,
            "task_id": vloop_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave21a_lean4_multiturn_repair",
            "subtrack": f"lean4_{cat}",
            "operator": "formal_loop_proof",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "task": task_obj,
            "messages": [
                {"role": "system", "content": SYSTEM_VLOOP},
                {"role": "user", "content": user_vloop},
                {"role": "assistant", "content": gold_pred},
            ],
            "metadata": meta,
        }
        vloop_rows.append(vloop_row)

        single_id = f"w21a_1shot_{idx:02d}_{name}"
        single_row = {
            "id": single_id,
            "task_id": single_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave21a_lean4_1shot",
            "subtrack": f"lean4_{cat}",
            "operator": "lean4_fenced_contract",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "task": task_obj,
            "messages": [
                {"role": "system", "content": SYSTEM_1SHOT},
                {"role": "user", "content": user_1shot},
                {"role": "assistant", "content": gold_pred},
            ],
            "metadata": meta,
        }
        single_rows.append(single_row)

        # 2. Live multi-turn FormalLoopEnv compiler-error-repair trajectory capture!
        env = FormalLoopEnv(vloop_row, max_turns=4, obs_role="tool")
        init_msgs = list(env.messages)

        # Turn 1: realistic failed attempt via check_lean
        t1_call = (
            "<tool_call>\n"
            + json.dumps({"name": "check_lean", "arguments": {"lean_code": att1_src}}, ensure_ascii=False)
            + "\n</tool_call>"
        )
        t1_think = (
            f"Attempt initial Lean 4.37.1 proof for `{name}` ({cat}) and verify it with `check_lean` "
            "to inspect kernel diagnostics if any tactic fails."
        )
        s1 = env.step(t1_call, thinking=t1_think)
        assert s1.is_tool_call and not s1.done and s1.observation_message is not None, f"{name}: Turn 1 failed unexpectedly: {s1}"
        if s1.tool_result.get("passed"):
            raise RuntimeError(f"{name}: Turn 1 attempt unexpectedly PASSED! Needs a real failing attempt.")
        diag1 = str(s1.tool_result.get("first_error") or s1.tool_result.get("diagnostic") or "").strip()
        assert diag1, f"{name}: Turn 1 produced empty diagnostic!"
        cats1 = list(s1.tool_result.get("error_categories") or [])
        for c in (cats1 or [att1_kind]):
            err_cat_counts[c] += 1

        traj_msgs: list[dict[str, Any]] = [
            *init_msgs,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": t1_think},
                    {"type": "text", "text": t1_call},
                ],
            },
            s1.observation_message,
        ]

        if att2_spec is None:
            # 2-turn compiler-error repair: Turn 1 error -> Turn 2 repaired final proof
            t2_think = (
                f"Lean 4.37.1 diagnostic on Turn 1: `{diag1[:180]}`. "
                f"Repair plan: {repair_plan} Emit the complete verified ```lean4``` source now."
            )
            s2 = env.step(gold_pred, thinking=t2_think)
            assert s2.done and s2.passed, f"{name}: Turn 2 repaired proof failed FormalLoopEnv: {s2}"
            traj_msgs.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": t2_think},
                    {"type": "text", "text": gold_pred},
                ],
            })
            n_turns = 2
            sub_ll = f"lean4_{cat}_2turn_repair"
        elif att2_spec == "VERIFY_GOLD":
            # 3-turn repair-and-verify: Turn 1 error -> Turn 2 check_lean(gold) -> passed=True -> Turn 3 submit
            t2_think = (
                f"Lean 4.37.1 diagnostic on Turn 1: `{diag1[:180]}`. "
                f"Repair plan: {repair_plan} Re-check the repaired file with `check_lean` before submitting."
            )
            t2_call = (
                "<tool_call>\n"
                + json.dumps({"name": "check_lean", "arguments": {"lean_code": gt_src}}, ensure_ascii=False)
                + "\n</tool_call>"
            )
            s2 = env.step(t2_call, thinking=t2_think)
            assert s2.is_tool_call and not s2.done and s2.tool_result.get("passed") is True, f"{name}: Turn 2 check_lean(gold) failed: {s2}"
            t3_think = "Kernel returned `passed: true` with zero errors and verbatim contract preserved. Emit the final ```lean4``` file."
            s3 = env.step(gold_pred, thinking=t3_think)
            assert s3.done and s3.passed, f"{name}: Turn 3 final submit failed: {s3}"
            traj_msgs.extend([
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": t2_think},
                        {"type": "text", "text": t2_call},
                    ],
                },
                s2.observation_message,
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": t3_think},
                        {"type": "text", "text": gold_pred},
                    ],
                },
            ])
            n_turns = 3
            sub_ll = f"lean4_{cat}_3turn_repair_verify"
        else:
            # 3-turn double-repair: Turn 1 error -> Turn 2 intermediate failed repair -> Turn 3 final clean proof
            att2_src = _make_source(idx, name, preamble, header, att2_spec)
            t2_think = (
                f"Lean 4.37.1 diagnostic on Turn 1: `{diag1[:160]}`. "
                "Adjust the proof structure and re-check with `check_lean`."
            )
            t2_call = (
                "<tool_call>\n"
                + json.dumps({"name": "check_lean", "arguments": {"lean_code": att2_src}}, ensure_ascii=False)
                + "\n</tool_call>"
            )
            s2 = env.step(t2_call, thinking=t2_think)
            assert s2.is_tool_call and not s2.done and s2.observation_message is not None, f"{name}: Turn 2 intermediate failed unexpectedly: {s2}"
            if s2.tool_result.get("passed"):
                raise RuntimeError(f"{name}: Turn 2 intermediate attempt unexpectedly PASSED!")
            diag2 = str(s2.tool_result.get("first_error") or s2.tool_result.get("diagnostic") or "").strip()
            assert diag2, f"{name}: Turn 2 produced empty diagnostic!"
            t3_think = (
                f"Turn 2 diagnostic: `{diag2[:160]}`. "
                f"Final repair: {repair_plan} Submit the complete verified ```lean4``` proof now."
            )
            s3 = env.step(gold_pred, thinking=t3_think)
            assert s3.done and s3.passed, f"{name}: Turn 3 final proof failed: {s3}"
            traj_msgs.extend([
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": t2_think},
                        {"type": "text", "text": t2_call},
                    ],
                },
                s2.observation_message,
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": t3_think},
                        {"type": "text", "text": gold_pred},
                    ],
                },
            ])
            n_turns = 3
            sub_ll = f"lean4_{cat}_3turn_double_repair"

        turn_counts[n_turns] += 1

        # Verify zero line repetition across assistant turns
        for m in traj_msgs:
            if m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, list):
                    for part in c:
                        txt = part.get("thinking") or part.get("text") or ""
                        assert check_text_max_repeated_line(txt) <= 1, f"{name}: repeated line in teacher trace"

        repair_ll_rows.append({
            "id": f"w21a_ll_{idx:02d}_{name}",
            "task_id": vloop_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave21a_lean4_repair_ll",
            "subtrack": sub_ll,
            "operator": "formal_loop_multiturn_repair",
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "passed": True,
            "score": 1.0,
            "turns": n_turns,
            "turn1_error": diag1[:240],
            "task": task_obj,
            "messages": traj_msgs,
            "metadata": {**meta, "turns": n_turns, "turn1_error_categories": cats1},
        })

        if idx % 8 == 0 or idx == len(THEOREMS):
            print(f"[Wave21A] Verified {idx}/{len(THEOREMS)} multi-turn Lean 4.37.1 repair traces...", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave21a_lean4_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave21a_lean4_single.jsonl", single_rows)
    write_jsonl(OUT_DIR / "wave21a_lean4_repair_ll.jsonl", repair_ll_rows)

    summary = {
        "pillar": "wave21a_lean4_multiturn_repair",
        "lean_version": ver,
        "total_theorems": len(THEOREMS),
        "vloop_rows": len(vloop_rows),
        "single_rows": len(single_rows),
        "repair_ll_rows": len(repair_ll_rows),
        "by_category": dict(sorted(cat_counts.items())),
        "by_turns": dict(sorted(turn_counts.items())),
        "turn1_error_categories": dict(sorted(err_cat_counts.items())),
        "all_turn1_failed_live": True,
        "all_final_passed_live": True,
        "all_neg_rejected": True,
    }
    print("[Wave21A] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave21a()
