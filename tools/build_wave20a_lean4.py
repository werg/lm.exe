#!/usr/bin/env python3
"""Wave 20A — Formal Lean 4.37.1 Proof Stretch (`wave20a_lean4_proofs`).

Builds 72 fresh, zero-contamination, train-only Lean 4.37.1 theorems across:
  - Algebra (16)
  - Number Theory (16)
  - Inequalities (14)
  - Induction & Recurrences (14)
  - Combinatorics & Discrete Structures (12)

Every single theorem is verified live by real local `lean` 4.37.1 via
`wave22c_formal_native.verify_formal_repair_prediction` (GOLD PASS + NEG sorry/rfl/cheat REJECT)
and checked for zero overlap with `miniF2F-Lean4`, `PutnamBench-Lean4`, `FormalExecBench`,
`Wave 19`, and `Stage 16` polish datasets.

Outputs under `runs/stage17-wave20-frontier-stretch/`:
  - `wave20a_lean4_vloop.jsonl`      (72 FormalLoopEnv RL rows)
  - `wave20a_lean4_single.jsonl`     (72 single-turn fenced `lean4` contract RL rows)
  - `wave20a_lean4_teacher_ll.jsonl` (72 verified `top1 <= 1` teacher traces for OPSD/LL-RL & replay)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave22c_formal_native as w22c  # noqa: E402
from tinker_multimodal.formal_loop import FormalLoopEnv  # noqa: E402
from wave20_common import (  # noqa: E402
    LINEAGE,
    OUT_DIR,
    check_text_max_repeated_line,
    load_heldout_ledger,
    load_prior_train_ledger,
    norm_lean_stmt,
    union_ledger,
    write_jsonl,
)

LEAN_TOOLCHAIN = "leanprover/lean4:v4.37.1"

SYSTEM_1SHOT = (
    "You are an expert Lean 4.37.1 theorem prover with an internalized Lean 4 kernel. "
    "Simulate tactic states carefully, preserve the exact theorem signature verbatim, "
    "use ZERO `sorry`, `axiom`, `admit`, or `unsafe`, and return ONLY the complete "
    "verified Lean 4 source file inside a ```lean4 ... ``` code block."
)

SYSTEM_VLOOP = (
    "You are an expert Lean 4.37.1 proof engineer with an internalized Lean 4 kernel. "
    "Simulate tactic goal states mentally to minimize kernel RPCs (0 search RPCs preferred when confident), "
    "preserve the exact theorem signature verbatim, never use `sorry`, `axiom`, `admit`, or `unsafe`, "
    "and return the complete verified Lean 4 source file inside a ```lean4 ... ``` code block."
)

# Each entry: (category, name, preamble_defs, header, proof_body, hint_plan)
THEOREMS: list[tuple[str, str, str, str, str, str]] = [
    # ==================== 1. ALGEBRA (16) ====================
    (
        "algebra",
        "w20_alg_diff_cubes_int",
        "",
        "theorem w20_alg_diff_cubes_int (a b : Int) : a ^ 3 - b ^ 3 = (a - b) * (a ^ 2 + a * b + b ^ 2)",
        "  grind",
        "Expand the right-hand side over Int and cancel the cross terms a^2*b and a*b^2 via ring normalization (grind).",
    ),
    (
        "algebra",
        "w20_alg_sum_cubes_int",
        "",
        "theorem w20_alg_sum_cubes_int (a b : Int) : a ^ 3 + b ^ 3 = (a + b) * (a ^ 2 - a * b + b ^ 2)",
        "  grind",
        "Distribute (a + b) across (a^2 - a*b + b^2) over Int so intermediate quadratic cross terms cancel.",
    ),
    (
        "algebra",
        "w20_alg_sophie_germain_int",
        "",
        "theorem w20_alg_sophie_germain_int (a b : Int) : a ^ 4 + 4 * b ^ 4 = (a ^ 2 + 2 * b ^ 2 + 2 * a * b) * (a ^ 2 + 2 * b ^ 2 - 2 * a * b)",
        "  grind",
        "Use difference of squares ((a^2 + 2*b^2)^2 - (2*a*b)^2) = a^4 + 4*a^2*b^2 + 4*b^4 - 4*a^2*b^2.",
    ),
    (
        "algebra",
        "w20_alg_brahmagupta_fibonacci",
        "",
        "theorem w20_alg_brahmagupta_fibonacci (a b c d : Int) : (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2) = (a * c - b * d) ^ 2 + (a * d + b * c) ^ 2",
        "  grind",
        "Expand both sides over Int; the cross terms -2*a*b*c*d and +2*a*b*c*d cancel identically.",
    ),
    (
        "algebra",
        "w20_alg_lagrange_three_sq",
        "",
        "theorem w20_alg_lagrange_three_sq (a b c x y z : Int) : (a ^ 2 + b ^ 2 + c ^ 2) * (x ^ 2 + y ^ 2 + z ^ 2) - (a * x + b * y + c * z) ^ 2 = (a * y - b * x) ^ 2 + (b * z - c * y) ^ 2 + (c * x - a * z) ^ 2",
        "  grind",
        "Verify the 3D Lagrange identity by expanding the squared inner product and collecting pairwise determinant squares.",
    ),
    (
        "algebra",
        "w20_alg_cube_sum_three_zero",
        "",
        "theorem w20_alg_cube_sum_three_zero (a b c : Int) (h : a + b + c = 0) : a ^ 3 + b ^ 3 + c ^ 3 = 3 * a * b * c",
        "  have hc : c = -(a + b) := by omega\n  subst hc\n  grind",
        "Substitute c = -(a + b) from the linear hypothesis and expand (-(a + b))^3 to match 3*a*b*(-(a + b)).",
    ),
    (
        "algebra",
        "w20_alg_vieta_quad_sum_sq",
        "",
        "theorem w20_alg_vieta_quad_sum_sq (r1 r2 s p : Int) (hs : r1 + r2 = s) (hp : r1 * r2 = p) : r1 ^ 2 + r2 ^ 2 = s ^ 2 - 2 * p",
        "  subst hs hp\n  grind",
        "Substitute s = r1 + r2 and p = r1 * r2, then expand (r1 + r2)^2 - 2*r1*r2.",
    ),
    (
        "algebra",
        "w20_alg_vieta_quad_sum_cubes",
        "",
        "theorem w20_alg_vieta_quad_sum_cubes (r1 r2 s p : Int) (hs : r1 + r2 = s) (hp : r1 * r2 = p) : r1 ^ 3 + r2 ^ 3 = s ^ 3 - 3 * s * p",
        "  subst hs hp\n  grind",
        "Express r1^3 + r2^3 via Newton's identity (r1 + r2)^3 - 3*(r1 + r2)*r1*r2 after substituting s and p.",
    ),
    (
        "algebra",
        "w20_alg_vieta_quad_diff_sq",
        "",
        "theorem w20_alg_vieta_quad_diff_sq (r1 r2 s p : Int) (hs : r1 + r2 = s) (hp : r1 * r2 = p) : (r1 - r2) ^ 2 = s ^ 2 - 4 * p",
        "  subst hs hp\n  grind",
        "Substitute Vieta sum and product so (r1 - r2)^2 equals the discriminant (r1 + r2)^2 - 4*r1*r2.",
    ),
    (
        "algebra",
        "w20_alg_parallelogram_int",
        "",
        "theorem w20_alg_parallelogram_int (x y : Int) : (x + y) ^ 2 + (x - y) ^ 2 = 2 * (x ^ 2 + y ^ 2)",
        "  grind",
        "Expand (x + y)^2 and (x - y)^2 over Int so +2*x*y and -2*x*y cancel.",
    ),
    (
        "algebra",
        "w20_alg_polarization_int",
        "",
        "theorem w20_alg_polarization_int (x y : Int) : (x + y) ^ 2 - (x - y) ^ 2 = 4 * x * y",
        "  grind",
        "Expand both squares over Int so x^2 and y^2 cancel leaving 4*x*y.",
    ),
    (
        "algebra",
        "w20_alg_quartic_factor_int",
        "",
        "theorem w20_alg_quartic_factor_int (x : Int) : x ^ 4 + x ^ 2 + 1 = (x ^ 2 + x + 1) * (x ^ 2 - x + 1)",
        "  grind",
        "Rewrite x^4 + x^2 + 1 as (x^2 + 1)^2 - x^2 and factor by difference of squares.",
    ),
    (
        "algebra",
        "w20_alg_linear_system_2x2",
        "",
        "theorem w20_alg_linear_system_2x2 (x y : Int) (h1 : 2 * x + 3 * y = 19) (h2 : 5 * x - 2 * y = 19) : x = 5 ∧ y = 3",
        "  omega",
        "Eliminate y from the 2x2 integer linear system via linear arithmetic (omega).",
    ),
    (
        "algebra",
        "w20_alg_linear_system_3x3",
        "",
        "theorem w20_alg_linear_system_3x3 (x y z : Int) (h1 : x + y + z = 12) (h2 : 2 * x - y + z = 7) (h3 : x + 2 * y - z = 6) : x = 3 ∧ y = 4 ∧ z = 5",
        "  omega",
        "Solve the 3x3 integer linear system directly with omega.",
    ),
    (
        "algebra",
        "w20_alg_telescoping_prod_four",
        "",
        "theorem w20_alg_telescoping_prod_four (n : Int) : (n - 1) * n * (n + 1) * (n + 2) + 1 = (n ^ 2 + n - 1) ^ 2",
        "  grind",
        "Pair (n - 1)*(n + 2) = n^2 + n - 2 and n*(n + 1) = n^2 + n, then expand both sides.",
    ),
    (
        "algebra",
        "w20_alg_symmetric_cubic_identity",
        "",
        "theorem w20_alg_symmetric_cubic_identity (a b c : Int) : (a + b + c) ^ 3 - (a ^ 3 + b ^ 3 + c ^ 3) = 3 * (a + b) * (b + c) * (c + a)",
        "  grind",
        "Expand both symmetric cubic polynomials over Int and verify coefficient equality via grind.",
    ),

    # ==================== 2. NUMBER THEORY (16) ====================
    (
        "number_theory",
        "w20_nt_two_dvd_consec_prod",
        "",
        "theorem w20_nt_two_dvd_consec_prod (n : Nat) : 2 ∣ n * (n + 1)",
        "  have hq : n = 2 * (n / 2) + n % 2 := (Nat.div_add_mod n 2).symm\n  have hr : n % 2 = 0 ∨ n % 2 = 1 := by omega\n  rcases hr with hr | hr\n  · refine ⟨(n / 2) * (2 * (n / 2) + 1), ?_⟩\n    rw [hq, hr]; grind\n  · refine ⟨(2 * (n / 2) + 1) * (n / 2 + 1), ?_⟩\n    rw [hq, hr]; grind",
        "Split on parity of n via n = 2*(n/2) + n%2 and supply the explicit quotient witnessing divisibility by 2.",
    ),
    (
        "number_theory",
        "w20_nt_six_dvd_three_consec",
        "",
        "theorem w20_nt_six_dvd_three_consec (n : Nat) : 6 ∣ n * (n + 1) * (n + 2)",
        "  have hq : n = 6 * (n / 6) + n % 6 := (Nat.div_add_mod n 6).symm\n  have hr : n % 6 = 0 ∨ n % 6 = 1 ∨ n % 6 = 2 ∨ n % 6 = 3 ∨ n % 6 = 4 ∨ n % 6 = 5 := by omega\n  rcases hr with hr | hr | hr | hr | hr | hr\n  · refine ⟨(n / 6) * (6 * (n / 6) + 1) * (6 * (n / 6) + 2), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨(6 * (n / 6) + 1) * (3 * (n / 6) + 1) * (2 * (n / 6) + 1), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨(3 * (n / 6) + 1) * (2 * (n / 6) + 1) * (6 * (n / 6) + 4), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨(2 * (n / 6) + 1) * (3 * (n / 6) + 2) * (6 * (n / 6) + 5), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨(3 * (n / 6) + 2) * (6 * (n / 6) + 5) * (2 * (n / 6) + 2), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨(6 * (n / 6) + 5) * (n / 6 + 1) * (6 * (n / 6) + 7), ?_⟩; rw [hq, hr]; grind",
        "Decompose n = 6*q + r via Nat.div_add_mod and give an explicit factor of 6 in each residue class r ∈ {0..5}.",
    ),
    (
        "number_theory",
        "w20_nt_three_dvd_cube_sub_self_int",
        "",
        "theorem w20_nt_three_dvd_cube_sub_self_int (n : Int) : 3 ∣ n ^ 3 - n",
        "  have hq : n = 3 * (n / 3) + n % 3 := by omega\n  have hr : n % 3 = 0 ∨ n % 3 = 1 ∨ n % 3 = 2 := by omega\n  rcases hr with hr | hr | hr\n  · refine ⟨9 * (n / 3) ^ 3 - (n / 3), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨9 * (n / 3) ^ 3 + 9 * (n / 3) ^ 2 + 2 * (n / 3), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨9 * (n / 3) ^ 3 + 18 * (n / 3) ^ 2 + 11 * (n / 3) + 2, ?_⟩; rw [hq, hr]; grind",
        "Write n = 3*q + r with r ∈ {0, 1, 2} and construct the explicit quotient of (3*q + r)^3 - (3*q + r) divided by 3.",
    ),
    (
        "number_theory",
        "w20_nt_eight_dvd_odd_sq_sub_one",
        "",
        "theorem w20_nt_eight_dvd_odd_sq_sub_one (k : Int) : 8 ∣ (2 * k + 1) ^ 2 - 1",
        "  have hq : k = 2 * (k / 2) + k % 2 := by omega\n  have hr : k % 2 = 0 ∨ k % 2 = 1 := by omega\n  rcases hr with hr | hr\n  · refine ⟨(k / 2) * (2 * (k / 2) + 1), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨(2 * (k / 2) + 1) * (k / 2 + 1), ?_⟩; rw [hq, hr]; grind",
        "Note (2*k + 1)^2 - 1 = 4*k*(k + 1); since k*(k + 1) is even, 4*k*(k + 1) is divisible by 8.",
    ),
    (
        "number_theory",
        "w20_nt_sq_mod_four_nat",
        "",
        "theorem w20_nt_sq_mod_four_nat (n : Nat) : (n * n) % 4 = 0 ∨ (n * n) % 4 = 1",
        "  have hq : n = 2 * (n / 2) + n % 2 := (Nat.div_add_mod n 2).symm\n  have hr : n % 2 = 0 ∨ n % 2 = 1 := by omega\n  rcases hr with hr | hr\n  · left\n    have hsq : n * n = 4 * ((n / 2) * (n / 2)) := by rw [hq, hr]; grind\n    omega\n  · right\n    have hsq : n * n = 4 * ((n / 2) * (n / 2) + (n / 2)) + 1 := by rw [hq, hr]; grind\n    omega",
        "Write n = 2*q + r; then n^2 = 4*q^2 (≡ 0 mod 4) when r = 0 and 4*(q^2+q)+1 (≡ 1 mod 4) when r = 1.",
    ),
    (
        "number_theory",
        "w20_nt_sq_mod_three_nat",
        "",
        "theorem w20_nt_sq_mod_three_nat (n : Nat) : (n * n) % 3 = 0 ∨ (n * n) % 3 = 1",
        "  have hq : n = 3 * (n / 3) + n % 3 := (Nat.div_add_mod n 3).symm\n  have hr : n % 3 = 0 ∨ n % 3 = 1 ∨ n % 3 = 2 := by omega\n  rcases hr with hr | hr | hr\n  · left\n    have hsq : n * n = 3 * (3 * (n / 3) * (n / 3)) := by rw [hq, hr]; grind\n    omega\n  · right\n    have hsq : n * n = 3 * (3 * (n / 3) * (n / 3) + 2 * (n / 3)) + 1 := by rw [hq, hr]; grind\n    omega\n  · right\n    have hsq : n * n = 3 * (3 * (n / 3) * (n / 3) + 4 * (n / 3) + 1) + 1 := by rw [hq, hr]; grind\n    omega",
        "Case split on n % 3 ∈ {0, 1, 2} to show squares modulo 3 can only be 0 or 1.",
    ),
    (
        "number_theory",
        "w20_nt_sum_two_sq_ne_three_mod_four",
        "",
        "theorem w20_nt_sum_two_sq_ne_three_mod_four (a b : Nat) : (a * a + b * b) % 4 ≠ 3",
        "  have hmod : ∀ n : Nat, (n * n) % 4 = 0 ∨ (n * n) % 4 = 1 := by\n    intro n\n    have hq : n = 2 * (n / 2) + n % 2 := (Nat.div_add_mod n 2).symm\n    have hr : n % 2 = 0 ∨ n % 2 = 1 := by omega\n    rcases hr with hr | hr\n    · left; have : n * n = 4 * ((n / 2) * (n / 2)) := by rw [hq, hr]; grind\n      omega\n    · right; have : n * n = 4 * ((n / 2) * (n / 2) + (n / 2)) + 1 := by rw [hq, hr]; grind\n      omega\n  have ha := hmod a\n  have hb := hmod b\n  omega",
        "Each square is 0 or 1 mod 4, so their sum modulo 4 lies in {0, 1, 2} and can never be 3.",
    ),
    (
        "number_theory",
        "w20_nt_five_dvd_pow5_sub_self_int",
        "",
        "theorem w20_nt_five_dvd_pow5_sub_self_int (n : Int) : 5 ∣ n ^ 5 - n",
        "  have hq : n = 5 * (n / 5) + n % 5 := by omega\n  have hr : n % 5 = 0 ∨ n % 5 = 1 ∨ n % 5 = 2 ∨ n % 5 = 3 ∨ n % 5 = 4 := by omega\n  rcases hr with hr | hr | hr | hr | hr\n  · refine ⟨625 * (n / 5) ^ 5 - (n / 5), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨625 * (n / 5) ^ 5 + 625 * (n / 5) ^ 4 + 250 * (n / 5) ^ 3 + 50 * (n / 5) ^ 2 + 4 * (n / 5), ?_⟩; rw [hq, hr]; grind\n  · refine ⟨625 * (n / 5) ^ 5 + 1250 * (n / 5) ^ 4 + 1000 * (n / 5) ^ 3 + 400 * (n / 5) ^ 2 + 79 * (n / 5) + 6, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨625 * (n / 5) ^ 5 + 1875 * (n / 5) ^ 4 + 2250 * (n / 5) ^ 3 + 1350 * (n / 5) ^ 2 + 404 * (n / 5) + 48, ?_⟩; rw [hq, hr]; grind\n  · refine ⟨625 * (n / 5) ^ 5 + 2500 * (n / 5) ^ 4 + 4000 * (n / 5) ^ 3 + 3200 * (n / 5) ^ 2 + 1279 * (n / 5) + 204, ?_⟩; rw [hq, hr]; grind",
        "Fermat's little theorem for p = 5: expand (5*q + r)^5 - (5*q + r) across all 5 residue classes.",
    ),
    (
        "number_theory",
        "w20_nt_dvd_linear_comb",
        "",
        "theorem w20_nt_dvd_linear_comb (d a b x y : Int) (ha : d ∣ a) (hb : d ∣ b) : d ∣ x * a + y * b",
        "  rcases ha with ⟨ka, rfl⟩\n  rcases hb with ⟨kb, rfl⟩\n  exact ⟨x * ka + y * kb, by grind⟩",
        "Unpack divisibility witnesses a = d*ka and b = d*kb to exhibit quotient x*ka + y*kb.",
    ),
    (
        "number_theory",
        "w20_nt_gcd_consec_one",
        "",
        "theorem w20_nt_gcd_consec_one (n : Nat) : Nat.gcd n (n + 1) = 1",
        "  rw [Nat.gcd_comm, Nat.add_comm n 1, Nat.gcd_add_self_left, Nat.gcd_one_left]",
        "Apply commutativity of gcd and subtract n from 1 + n via Nat.gcd_add_self_left to reduce to gcd(1, n) = 1.",
    ),
    (
        "number_theory",
        "w20_nt_gcd_two_n_plus_one",
        "",
        "theorem w20_nt_gcd_two_n_plus_one (n : Nat) : Nat.gcd (2 * n + 1) (n + 1) = 1",
        "  have h1 : 2 * n + 1 = n + (n + 1) := by omega\n  rw [h1, Nat.gcd_add_self_left, Nat.gcd_comm, Nat.add_comm n 1, Nat.gcd_add_self_left, Nat.gcd_one_left]",
        "Perform two Euclidean reductions: gcd(2n+1, n+1) = gcd(n, n+1) = gcd(1, n) = 1.",
    ),
    (
        "number_theory",
        "w20_nt_coprime_cancel_dvd",
        "",
        "theorem w20_nt_coprime_cancel_dvd (a b c : Nat) (hcop : Nat.Coprime a b) (hdvd : a ∣ b * c) : a ∣ c",
        "  exact hcop.dvd_of_dvd_mul_left hdvd",
        "Apply Euclid's lemma (Nat.Coprime.dvd_of_dvd_mul_left) directly from coprimality of a and b.",
    ),
    (
        "number_theory",
        "w20_nt_div_mod_uniqueness",
        "",
        "theorem w20_nt_div_mod_uniqueness (a b q r : Nat) (hb : 0 < b) (hr : r < b) (heq : a = b * q + r) : a / b = q ∧ a % b = r",
        "  subst heq\n  constructor\n  · rw [Nat.mul_add_div hb, Nat.div_eq_of_lt hr, Nat.add_zero]\n  · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr]",
        "Substitute a = b*q + r and simplify quotient/remainder using Nat.mul_add_div and Nat.mul_add_mod with r < b.",
    ),
    (
        "number_theory",
        "w20_nt_mod_add_compat",
        "",
        "theorem w20_nt_mod_add_compat (a b c d m : Nat) (h1 : a % m = c % m) (h2 : b % m = d % m) : (a + b) % m = (c + d) % m",
        "  rw [Nat.add_mod, h1, h2, ← Nat.add_mod]",
        "Rewrite both sides using Nat.add_mod and substitute the modular congruence hypotheses.",
    ),
    (
        "number_theory",
        "w20_nt_mod_mul_compat",
        "",
        "theorem w20_nt_mod_mul_compat (a b c d m : Nat) (h1 : a % m = c % m) (h2 : b % m = d % m) : (a * b) % m = (c * d) % m",
        "  rw [Nat.mul_mod, h1, h2, ← Nat.mul_mod]",
        "Rewrite using Nat.mul_mod and substitute a % m = c % m and b % m = d % m.",
    ),
    (
        "number_theory",
        "w20_nt_seven_dvd_pow_three_six_sub_one",
        "",
        "theorem w20_nt_seven_dvd_pow_three_six_sub_one (n : Nat) : 7 ∣ (8 ^ n - 1 : Int)",
        "  induction n with\n  | zero => exact ⟨0, by decide⟩\n  | succ k ih =>\n    rcases ih with ⟨m, hm⟩\n    refine ⟨8 * m + 1, ?_⟩\n    have hpow : (8 : Int) ^ (k + 1) = 8 * (8 : Int) ^ k := by grind\n    grind",
        "Induct on n: 8^(k+1) - 1 = 8*(8^k - 1) + 7 = 7*(8*m + 1).",
    ),

    # ==================== 3. INEQUALITIES (14) ====================
    (
        "inequalities",
        "w20_ineq_amgm_two_int",
        "",
        "theorem w20_ineq_amgm_two_int (a b : Int) : 2 * a * b ≤ a ^ 2 + b ^ 2",
        "  have h : 0 ≤ (a - b) ^ 2 := Int.sq_nonneg (a - b)\n  grind",
        "Use non-negativity of the square (a - b)^2 ≥ 0 and expand to obtain 2*a*b ≤ a^2 + b^2.",
    ),
    (
        "inequalities",
        "w20_ineq_four_ab_le_sum_sq_int",
        "",
        "theorem w20_ineq_four_ab_le_sum_sq_int (a b : Int) : 4 * a * b ≤ (a + b) ^ 2",
        "  have h : 0 ≤ (a - b) ^ 2 := Int.sq_nonneg (a - b)\n  grind",
        "Since (a + b)^2 - 4*a*b = (a - b)^2 ≥ 0, the inequality follows immediately.",
    ),
    (
        "inequalities",
        "w20_ineq_three_var_cyclic_sq",
        "",
        "theorem w20_ineq_three_var_cyclic_sq (a b c : Int) : a * b + b * c + c * a ≤ a ^ 2 + b ^ 2 + c ^ 2",
        "  have h1 : 0 ≤ (a - b) ^ 2 := Int.sq_nonneg (a - b)\n  have h2 : 0 ≤ (b - c) ^ 2 := Int.sq_nonneg (b - c)\n  have h3 : 0 ≤ (c - a) ^ 2 := Int.sq_nonneg (c - a)\n  grind",
        "Sum (a - b)^2 + (b - c)^2 + (c - a)^2 ≥ 0 which equals 2*(a^2 + b^2 + c^2 - ab - bc - ca).",
    ),
    (
        "inequalities",
        "w20_ineq_three_var_sum_sq",
        "",
        "theorem w20_ineq_three_var_sum_sq (a b c : Int) : 3 * (a * b + b * c + c * a) ≤ (a + b + c) ^ 2",
        "  have h1 : 0 ≤ (a - b) ^ 2 := Int.sq_nonneg (a - b)\n  have h2 : 0 ≤ (b - c) ^ 2 := Int.sq_nonneg (b - c)\n  have h3 : 0 ≤ (c - a) ^ 2 := Int.sq_nonneg (c - a)\n  grind",
        "Note 2*((a+b+c)^2 - 3*(ab+bc+ca)) = (a-b)^2 + (b-c)^2 + (c-a)^2 ≥ 0.",
    ),
    (
        "inequalities",
        "w20_ineq_cauchy_schwarz_2d_int",
        "",
        "theorem w20_ineq_cauchy_schwarz_2d_int (a b c d : Int) : (a * c + b * d) ^ 2 ≤ (a ^ 2 + b ^ 2) * (c ^ 2 + d ^ 2)",
        "  have h : 0 ≤ (a * d - b * c) ^ 2 := Int.sq_nonneg (a * d - b * c)\n  grind",
        "Apply the 2D Lagrange identity: RHS - LHS = (a*d - b*c)^2 ≥ 0.",
    ),
    (
        "inequalities",
        "w20_ineq_cauchy_schwarz_3d_int",
        "",
        "theorem w20_ineq_cauchy_schwarz_3d_int (a b c x y z : Int) : (a * x + b * y + c * z) ^ 2 ≤ (a ^ 2 + b ^ 2 + c ^ 2) * (x ^ 2 + y ^ 2 + z ^ 2)",
        "  have h1 : 0 ≤ (a * y - b * x) ^ 2 := Int.sq_nonneg (a * y - b * x)\n  have h2 : 0 ≤ (b * z - c * y) ^ 2 := Int.sq_nonneg (b * z - c * y)\n  have h3 : 0 ≤ (c * x - a * z) ^ 2 := Int.sq_nonneg (c * x - a * z)\n  grind",
        "RHS - LHS equals the sum of three squared 2x2 determinants, each non-negative by Int.sq_nonneg.",
    ),
    (
        "inequalities",
        "w20_ineq_quadratic_lower_bound",
        "",
        "theorem w20_ineq_quadratic_lower_bound (x : Int) : 3 ≤ x ^ 2 - 4 * x + 7",
        "  have h : 0 ≤ (x - 2) ^ 2 := Int.sq_nonneg (x - 2)\n  grind",
        "Complete the square: x^2 - 4*x + 7 = (x - 2)^2 + 3 ≥ 3.",
    ),
    (
        "inequalities",
        "w20_ineq_sum_squares_lower_bound",
        "",
        "theorem w20_ineq_sum_squares_lower_bound (x y : Int) (h : x + y = 10) : 50 ≤ x ^ 2 + y ^ 2",
        "  have hsq : 0 ≤ (x - y) ^ 2 := Int.sq_nonneg (x - y)\n  have hid : 2 * (x ^ 2 + y ^ 2) = (x + y) ^ 2 + (x - y) ^ 2 := by grind\n  rw [h] at hid\n  omega",
        "Use 2*(x^2 + y^2) = (x + y)^2 + (x - y)^2 ≥ 100 from x + y = 10.",
    ),
    (
        "inequalities",
        "w20_ineq_bernoulli_nat",
        "",
        "theorem w20_ineq_bernoulli_nat (x n : Nat) : 1 + n * x ≤ (1 + x) ^ n",
        "  induction n with\n  | zero => simp\n  | succ k ih =>\n    have h1 : (1 + k * x) * (1 + x) ≤ (1 + x) ^ k * (1 + x) := Nat.mul_le_mul_right (1 + x) ih\n    have h2 : 1 + (k + 1) * x ≤ (1 + k * x) * (1 + x) := by\n      have hkx : 0 ≤ k * x * x := Nat.zero_le _\n      grind\n    simpa [Nat.pow_succ] using Nat.le_trans h2 h1",
        "Prove Bernoulli's inequality by induction on n, multiplying the inductive hypothesis by (1 + x) and dropping the non-negative term k*x^2.",
    ),
    (
        "inequalities",
        "w20_ineq_n_lt_two_pow_n",
        "",
        "theorem w20_ineq_n_lt_two_pow_n (n : Nat) : n < 2 ^ n",
        "  induction n with\n  | zero => decide\n  | succ k ih =>\n    have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by\n      rw [Nat.pow_succ]; omega\n    have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow\n    omega",
        "Induct on n using 2^(k+1) = 2^k + 2^k and 2^k ≥ 1.",
    ),
    (
        "inequalities",
        "w20_ineq_linear_le_two_pow",
        "",
        "theorem w20_ineq_linear_le_two_pow (n : Nat) (hn : 3 ≤ n) : 2 * n + 1 ≤ 2 ^ n",
        "  induction n with\n  | zero => omega\n  | succ k ih =>\n    by_cases hk : 3 ≤ k\n    · have ihk := ih hk\n      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega\n      omega\n    · have hkeq : k = 2 := by omega\n      subst hkeq; decide",
        "Base case n = 3 (7 ≤ 8) by decide; inductive step doubles 2^k which grows faster than +2.",
    ),
    (
        "inequalities",
        "w20_ineq_sq_le_two_pow_ge4",
        "",
        "theorem w20_ineq_sq_le_two_pow_ge4 (n : Nat) (hn : 4 ≤ n) : n * n ≤ 2 ^ n",
        "  have hlin : ∀ m, 3 ≤ m → 2 * m + 1 ≤ 2 ^ m := by\n    intro m hm\n    induction m with\n    | zero => omega\n    | succ k ih =>\n      by_cases hk : 3 ≤ k\n      · have := ih hk; rw [Nat.pow_succ]; omega\n      · have : k = 2 := by omega\n        subst this; decide\n  induction n with\n  | zero => omega\n  | succ k ih =>\n    by_cases hk : 4 ≤ k\n    · have ihk := ih hk\n      have hlk := hlin k (by omega)\n      have hpow : 2 ^ (k + 1) = 2 ^ k + 2 ^ k := by rw [Nat.pow_succ]; omega\n      have hsq : (k + 1) * (k + 1) = k * k + (2 * k + 1) := by grind\n      omega\n    · have : k = 3 := by omega\n      subst this; decide",
        "Prove helper 2*m + 1 ≤ 2^m for m ≥ 3, then induct on n ≥ 4 using (k+1)^2 = k^2 + (2k+1) ≤ 2^k + 2^k.",
    ),
    (
        "inequalities",
        "w20_ineq_pow_mono_nat",
        "",
        "theorem w20_ineq_pow_mono_nat (a b n : Nat) (h : a ≤ b) : a ^ n ≤ b ^ n",
        "  induction n with\n  | zero => simp\n  | succ k ih =>\n    rw [Nat.pow_succ, Nat.pow_succ]\n    exact Nat.mul_le_mul ih h",
        "Induct on the exponent n and apply Nat.mul_le_mul at each step.",
    ),
    (
        "inequalities",
        "w20_ineq_chebyshev_two_int",
        "",
        "theorem w20_ineq_chebyshev_two_int (a b x y : Int) (hab : a ≤ b) (hxy : x ≤ y) : (a + b) * (x + y) ≤ 2 * (a * x + b * y)",
        "  have h1 : 0 ≤ b - a := by omega\n  have h2 : 0 ≤ y - x := by omega\n  have hprod : 0 ≤ (b - a) * (y - x) := Int.mul_nonneg h1 h2\n  grind",
        "2*(a*x + b*y) - (a + b)*(x + y) = (b - a)*(y - x) ≥ 0 by Int.mul_nonneg.",
    ),

    # ==================== 4. INDUCTION & RECURRENCES (14) ====================
    (
        "induction",
        "w20_ind_triangular_sum",
        "def sumNat : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumNat n + (n + 1)\n",
        "theorem w20_ind_triangular_sum (n : Nat) : 2 * sumNat n = n * (n + 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumNat]\n    grind",
        "Induct on n: 2*(sumNat k + (k + 1)) = k*(k + 1) + 2*(k + 1) = (k + 1)*(k + 2).",
    ),
    (
        "induction",
        "w20_ind_sum_odd_eq_sq",
        "def sumOdd : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumOdd n + (2 * n + 1)\n",
        "theorem w20_ind_sum_odd_eq_sq (n : Nat) : sumOdd n = n * n",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumOdd, ih]\n    grind",
        "Induct on n: k^2 + (2*k + 1) = (k + 1)^2.",
    ),
    (
        "induction",
        "w20_ind_sum_squares_formula",
        "def sumSq : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumSq n + (n + 1) * (n + 1)\n",
        "theorem w20_ind_sum_squares_formula (n : Nat) : 6 * sumSq n = n * (n + 1) * (2 * n + 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumSq]\n    grind",
        "Induct on n: add 6*(k+1)^2 to k*(k+1)*(2k+1) and factor out (k+1)*(k+2)*(2k+3).",
    ),
    (
        "induction",
        "w20_ind_sum_cubes_formula",
        "def sumCube : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumCube n + (n + 1) ^ 3\n",
        "theorem w20_ind_sum_cubes_formula (n : Nat) : 4 * sumCube n = (n * (n + 1)) ^ 2",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumCube]\n    grind",
        "Nicomachus's theorem by induction: (k*(k+1))^2 + 4*(k+1)^3 = ((k+1)*(k+2))^2.",
    ),
    (
        "induction",
        "w20_ind_sum_pow2_geom",
        "def sumPow2 : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumPow2 n + 2 ^ n\n",
        "theorem w20_ind_sum_pow2_geom (n : Nat) : sumPow2 n + 1 = 2 ^ n",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumPow2, Nat.pow_succ]\n    omega",
        "Geometric series of powers of 2 by induction: (2^k - 1) + 2^k + 1 = 2^(k+1).",
    ),
    (
        "induction",
        "w20_ind_sum_pow3_geom",
        "def sumPow3 : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumPow3 n + 3 ^ n\n",
        "theorem w20_ind_sum_pow3_geom (n : Nat) : 2 * sumPow3 n + 1 = 3 ^ n",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumPow3, Nat.pow_succ]\n    omega",
        "Induct on n: 2*(sumPow3 k + 3^k) + 1 = 3^k + 2*3^k = 3^(k+1).",
    ),
    (
        "induction",
        "w20_ind_sum_consec_prod",
        "def sumConsec : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumConsec n + (n + 1) * (n + 2)\n",
        "theorem w20_ind_sum_consec_prod (n : Nat) : 3 * sumConsec n = n * (n + 1) * (n + 2)",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [sumConsec]\n    grind",
        "Induct on n: k*(k+1)*(k+2) + 3*(k+1)*(k+2) = (k+1)*(k+2)*(k+3).",
    ),
    (
        "induction",
        "w20_ind_fib_prefix_sum",
        "def fib : Nat → Nat\n  | 0 => 0\n  | 1 => 1\n  | n + 2 => fib (n + 1) + fib n\n\ndef sumFib : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumFib n + fib (n + 1)\n",
        "theorem w20_ind_fib_prefix_sum (n : Nat) : sumFib n + 1 = fib (n + 2)",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have hstep : fib (k + 1 + 2) = fib (k + 2) + fib (k + 1) := rfl\n    simp [sumFib]\n    omega",
        "Induct on n using fib(k+3) = fib(k+2) + fib(k+1) and the inductive hypothesis sumFib k + 1 = fib(k+2).",
    ),
    (
        "induction",
        "w20_ind_fib_even_sum",
        "def fib : Nat → Nat\n  | 0 => 0\n  | 1 => 1\n  | n + 2 => fib (n + 1) + fib n\n\ndef sumFibEven : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumFibEven n + fib (2 * n + 2)\n",
        "theorem w20_ind_fib_even_sum (n : Nat) : sumFibEven n + 1 = fib (2 * n + 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have hstep : fib (2 * (k + 1) + 1) = fib (2 * k + 2) + fib (2 * k + 1) := rfl\n    simp [sumFibEven]\n    omega",
        "Induct on n: sumFibEven (k+1) + 1 = fib(2k+1) + fib(2k+2) = fib(2k+3).",
    ),
    (
        "induction",
        "w20_ind_fib_addition_formula",
        "def fib : Nat → Nat\n  | 0 => 0\n  | 1 => 1\n  | n + 2 => fib (n + 1) + fib n\n",
        "theorem w20_ind_fib_addition_formula (m n : Nat) : fib (m + n + 1) = fib m * fib n + fib (m + 1) * fib (n + 1)",
        "  induction n generalizing m with\n  | zero =>\n    simp [fib]\n  | succ k ih =>\n    have h1 : m + (k + 1) + 1 = (m + 1) + k + 1 := by omega\n    rw [h1, ih (m + 1)]\n    have hf1 : fib (m + 2) = fib (m + 1) + fib m := rfl\n    have hf2 : fib (k + 2) = fib (k + 1) + fib k := rfl\n    grind",
        "Induct on n generalizing m, shifting (m + (k + 1) + 1) to ((m + 1) + k + 1) and unfolding fib(m+2) and fib(k+2).",
    ),
    (
        "induction",
        "w20_ind_linear_rec_2x_plus_1",
        "def recA (a0 : Nat) : Nat → Nat\n  | 0 => a0\n  | n + 1 => 2 * recA a0 n + 1\n",
        "theorem w20_ind_linear_rec_2x_plus_1 (a0 n : Nat) : recA a0 n + 1 = 2 ^ n * (a0 + 1)",
        "  induction n with\n  | zero => simp [recA]\n  | succ k ih =>\n    simp [recA, Nat.pow_succ]\n    grind",
        "Shift by +1 so recA(k+1) + 1 = 2*(recA(k) + 1) and close by induction.",
    ),
    (
        "induction",
        "w20_ind_linear_rec_3x_plus_2",
        "def recB (b0 : Nat) : Nat → Nat\n  | 0 => b0\n  | n + 1 => 3 * recB b0 n + 2\n",
        "theorem w20_ind_linear_rec_3x_plus_2 (b0 n : Nat) : recB b0 n + 1 = 3 ^ n * (b0 + 1)",
        "  induction n with\n  | zero => simp [recB]\n  | succ k ih =>\n    simp [recB, Nat.pow_succ]\n    grind",
        "Shift by +1 so recB(k+1) + 1 = 3*(recB(k) + 1), matching 3^(k+1)*(b0 + 1).",
    ),
    (
        "induction",
        "w20_ind_telescoping_diff_int",
        "def teleSum (f : Nat → Int) : Nat → Int\n  | 0 => 0\n  | n + 1 => teleSum f n + (f (n + 1) - f n)\n",
        "theorem w20_ind_telescoping_diff_int (f : Nat → Int) (n : Nat) : teleSum f n = f n - f 0",
        "  induction n with\n  | zero => simp [teleSum]\n  | succ k ih =>\n    simp [teleSum, ih]\n    omega",
        "Induct on n: (f k - f 0) + (f (k + 1) - f k) = f (k + 1) - f 0.",
    ),
    (
        "induction",
        "w20_ind_alternating_sq_sum",
        "def altSq : Nat → Int\n  | 0 => 0\n  | n + 1 => altSq n + (if n % 2 = 0 then -((n + 1 : Int) ^ 2) else ((n + 1 : Int) ^ 2))\n",
        "theorem w20_ind_alternating_sq_sum (n : Nat) : 2 * altSq (2 * n) = (2 * n : Int) * (2 * n + 1)",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have h1 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega\n    have h2 : 2 * k + 1 = (2 * k) + 1 := rfl\n    rw [h1]\n    simp only [altSq]\n    have hm1 : (2 * k + 1) % 2 = 1 := by omega\n    have hm0 : (2 * k) % 2 = 0 := by omega\n    simp [hm1, hm0]\n    grind",
        "Pair consecutive odd/even terms -(2k+1)^2 + (2k+2)^2 = 4k + 3 and close the inductive step.",
    ),

    # ==================== 5. COMBINATORICS & DISCRETE (12) ====================
    (
        "combinatorics",
        "w20_comb_choose_zero_right",
        "def binom : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom n k + binom n (k + 1)\n",
        "theorem w20_comb_choose_zero_right (n : Nat) : binom n n = 1",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have hgt : ∀ a b, a < b → binom a b = 0 := by\n      intro a\n      induction a with\n      | zero => intro b hb; cases b with | zero => omega | succ m => rfl\n      | succ a' iha =>\n        intro b hb\n        cases b with\n        | zero => omega\n        | succ b' => simp [binom, iha b' (by omega), iha (b' + 1) (by omega)]\n    simp [binom, ih, hgt k (k + 1) (by omega)]",
        "Prove binom a b = 0 whenever a < b by induction on a, then induct on n for binom n n = 1.",
    ),
    (
        "combinatorics",
        "w20_comb_choose_one_right",
        "def binom : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom n k + binom n (k + 1)\n",
        "theorem w20_comb_choose_one_right (n : Nat) : binom n 1 = n",
        "  induction n with\n  | zero => rfl\n  | succ k ih =>\n    simp [binom, ih]\n    omega",
        "Induct on n: binom (k + 1) 1 = binom k 0 + binom k 1 = 1 + k.",
    ),
    (
        "combinatorics",
        "w20_comb_choose_two_formula",
        "def binom : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom n k + binom n (k + 1)\n",
        "theorem w20_comb_choose_two_formula (n : Nat) : 2 * binom (n + 1) 2 = n * (n + 1)",
        "  have h1 : ∀ m, binom m 1 = m := by\n    intro m; induction m with | zero => rfl | succ k ih => simp [binom, ih]; omega\n  induction n with\n  | zero => rfl\n  | succ k ih =>\n    have hstep : binom (k + 2) 2 = binom (k + 1) 1 + binom (k + 1) 2 := rfl\n    rw [hstep, h1]\n    grind",
        "Use binom m 1 = m and Pascal's recurrence to prove 2 * binom (n + 1) 2 = n * (n + 1) by induction.",
    ),
    (
        "combinatorics",
        "w20_comb_pascal_row_sum",
        "def binom : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom n k + binom n (k + 1)\n\ndef rowSum (n : Nat) : Nat → Nat\n  | 0 => binom n 0\n  | k + 1 => rowSum n k + binom n (k + 1)\n",
        "theorem w20_comb_pascal_row_sum (n : Nat) : rowSum n n = 2 ^ n",
        "  have hzero : ∀ a b, a < b → binom a b = 0 := by\n    intro a; induction a with\n    | zero => intro b hb; cases b with | zero => omega | succ m => rfl\n    | succ a' iha =>\n      intro b hb; cases b with\n      | zero => omega\n      | succ b' => simp [binom, iha b' (by omega), iha (b' + 1) (by omega)]\n  have hstep : ∀ m k, rowSum (m + 1) (k + 1) = rowSum m k + rowSum m (k + 1) := by\n    intro m k\n    induction k with\n    | zero => simp [rowSum, binom]\n    | succ j ihj =>\n      have hleft : rowSum (m + 1) (j + 1 + 1) = rowSum (m + 1) (j + 1) + binom (m + 1) (j + 1 + 1) := rfl\n      have hbin : binom (m + 1) (j + 1 + 1) = binom m (j + 1) + binom m (j + 1 + 1) := rfl\n      have hr1 : rowSum m (j + 1) = rowSum m j + binom m (j + 1) := rfl\n      have hr2 : rowSum m (j + 1 + 1) = rowSum m (j + 1) + binom m (j + 1 + 1) := rfl\n      omega\n  induction n with\n  | zero => rfl\n  | succ m ihm =>\n    rw [hstep m m]\n    have htail : rowSum m (m + 1) = rowSum m m := by\n      simp [rowSum, hzero m (m + 1) (by omega)]\n    rw [htail, ihm, Nat.pow_succ]\n    omega",
        "Prove rowSum (m+1) (k+1) = rowSum m k + rowSum m (k+1) by induction on k, then drop binom m (m+1) = 0 to double 2^m.",
    ),
    (
        "combinatorics",
        "w20_comb_hockey_stick_k2",
        "def binom : Nat → Nat → Nat\n  | _, 0 => 1\n  | 0, _ + 1 => 0\n  | n + 1, k + 1 => binom n k + binom n (k + 1)\n\ndef hockeySum (r : Nat) : Nat → Nat\n  | 0 => binom r r\n  | n + 1 => hockeySum r n + binom (r + n + 1) r\n",
        "theorem w20_comb_hockey_stick_k2 (r n : Nat) : hockeySum r n = binom (r + n + 1) (r + 1)",
        "  have hzero : ∀ a b, a < b → binom a b = 0 := by\n    intro a; induction a with\n    | zero => intro b hb; cases b with | zero => omega | succ m => rfl\n    | succ a' iha =>\n      intro b hb; cases b with\n      | zero => omega\n      | succ b' => simp [binom, iha b' (by omega), iha (b' + 1) (by omega)]\n  have hdiag : ∀ m, binom m m = 1 := by\n    intro m; induction m with\n    | zero => rfl\n    | succ m' ih => simp [binom, ih, hzero m' (m' + 1) (by omega)]\n  induction n with\n  | zero =>\n    simp [hockeySum, hdiag]\n  | succ k ih =>\n    have h1 : r + (k + 1) + 1 = (r + k + 1) + 1 := by omega\n    rw [h1]\n    simp [hockeySum, ih, binom]\n    omega",
        "Induct on n: hockeySum r (k+1) = binom(r+k+1, r+1) + binom(r+k+1, r) = binom(r+k+2, r+1).",
    ),
    (
        "combinatorics",
        "w20_comb_fact_pos",
        "def fact : Nat → Nat\n  | 0 => 1\n  | n + 1 => (n + 1) * fact n\n",
        "theorem w20_comb_fact_pos (n : Nat) : 0 < fact n",
        "  induction n with\n  | zero => decide\n  | succ k ih =>\n    simp [fact]\n    exact ih",
        "Induct on n: simp unfolds fact (k + 1) = (k + 1) * fact k and reduces positivity to 0 < fact k.",
    ),
    (
        "combinatorics",
        "w20_comb_fact_ge_pow2",
        "def fact : Nat → Nat\n  | 0 => 1\n  | n + 1 => (n + 1) * fact n\n",
        "theorem w20_comb_fact_ge_pow2 (n : Nat) : 2 ^ n ≤ fact (n + 1)",
        "  induction n with\n  | zero => decide\n  | succ k ih =>\n    have hstep : fact (k + 2) = (k + 2) * fact (k + 1) := rfl\n    rw [hstep, Nat.pow_succ, Nat.mul_comm (2 ^ k) 2]\n    exact Nat.mul_le_mul (by omega) ih",
        "Induct on n: 2^(k+1) = 2 * 2^k ≤ (k + 2) * fact (k + 1) = fact (k + 2).",
    ),
    (
        "combinatorics",
        "w20_comb_dvd_fact_of_le",
        "def fact : Nat → Nat\n  | 0 => 1\n  | n + 1 => (n + 1) * fact n\n",
        "theorem w20_comb_dvd_fact_of_le (k n : Nat) (hk : 1 ≤ k) (hle : k ≤ n) : k ∣ fact n",
        "  induction n with\n  | zero => omega\n  | succ m ih =>\n    by_cases hkm : k = m + 1\n    · subst hkm\n      exact ⟨fact m, rfl⟩\n    · have hlt : k ≤ m := by omega\n      rcases ih hlt with ⟨q, hq⟩\n      exact ⟨(m + 1) * q, by simp [fact, hq]; grind⟩",
        "Induct on n: either k = m + 1 directly divides (m + 1) * fact m, or k ≤ m divides fact m by IH.",
    ),
    (
        "combinatorics",
        "w20_comb_bin_tree_leaves_eq_nodes_plus_one",
        "inductive BTree where\n  | leaf : BTree\n  | node : BTree → BTree → BTree\n\ndef leaves : BTree → Nat\n  | .leaf => 1\n  | .node l r => leaves l + leaves r\n\ndef internals : BTree → Nat\n  | .leaf => 0\n  | .node l r => 1 + internals l + internals r\n",
        "theorem w20_comb_bin_tree_leaves_eq_nodes_plus_one (t : BTree) : leaves t = internals t + 1",
        "  induction t with\n  | leaf => rfl\n  | node l r ihl ihr =>\n    simp [leaves, internals]\n    omega",
        "Structural induction on full binary trees: leaves(node l r) = (internals l + 1) + (internals r + 1) = internals(node l r) + 1.",
    ),
    (
        "combinatorics",
        "w20_comb_list_sum_append",
        "def listSum : List Nat → Nat\n  | [] => 0\n  | x :: xs => x + listSum xs\n",
        "theorem w20_comb_list_sum_append (xs ys : List Nat) : listSum (xs ++ ys) = listSum xs + listSum ys",
        "  induction xs with\n  | nil => simp [listSum]\n  | cons x tl ih =>\n    simp [listSum, ih]\n    omega",
        "Structural induction on xs using associativity of Nat addition.",
    ),
    (
        "combinatorics",
        "w20_comb_list_sum_scale",
        "def listSum : List Nat → Nat\n  | [] => 0\n  | x :: xs => x + listSum xs\n",
        "theorem w20_comb_list_sum_scale (c : Nat) (xs : List Nat) : listSum (xs.map (fun x => c * x)) = c * listSum xs",
        "  induction xs with\n  | nil => simp [listSum]\n  | cons x tl ih =>\n    simp [listSum, ih, Nat.mul_add]",
        "Induct on xs and apply distributivity Nat.mul_add.",
    ),
    (
        "combinatorics",
        "w20_comb_list_count_partition",
        "def countIf (p : Nat → Bool) : List Nat → Nat\n  | [] => 0\n  | x :: xs => (if p x then 1 else 0) + countIf p xs\n",
        "theorem w20_comb_list_count_partition (p : Nat → Bool) (xs : List Nat) : countIf p xs + countIf (fun x => !p x) xs = xs.length",
        "  induction xs with\n  | nil => rfl\n  | cons x tl ih =>\n    cases hp : p x <;> simp [countIf, hp] <;> omega",
        "Induct on xs and case-split on the boolean predicate p x.",
    ),
]


def _make_source(idx: int, name: str, preamble: str, header: str, body: str) -> str:
    ns = f"Wave20A_{idx:02d}"
    lines = [
        f"-- Wave 20A Frontier Lean 4.37.1 Stretch ({name})",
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


def _make_thinking_1shot(cat: str, name: str, header: str, hint_plan: str) -> str:
    return (
        f"Domain: {cat} | Theorem: `{name}` under native Lean 4.37.1 (`import Std`).\n"
        f"Goal statement: {header}\n"
        f"Proof plan: {hint_plan}\n"
        f"Contract verification: preserve exact signature verbatim, no sorry/axiom/admit, emit fenced ```lean4``` source."
    )


def build_wave20a() -> dict[str, Any]:
    assert len(THEOREMS) == 72, f"Expected 72 theorems, got {len(THEOREMS)}"
    lean_bin = w22c.resolve_lean_bin(LEAN_TOOLCHAIN)
    ver = subprocess.check_output([lean_bin, "--version"], text=True).strip()
    assert "4.37.1" in ver, f"Expected Lean 4.37.1, got: {ver}"
    print(f"[Wave20A] Using native Lean kernel: {lean_bin} ({ver})", flush=True)

    heldout = union_ledger(load_heldout_ledger())
    prior = load_prior_train_ledger()

    vloop_rows: list[dict[str, Any]] = []
    single_rows: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []

    seen_names: set[str] = set()
    seen_stmts: set[str] = set()
    cat_counts: dict[str, int] = {}

    for idx, (cat, name, preamble, header, body, hint_plan) in enumerate(THEOREMS, start=1):
        low_name = name.lower()
        norm_stmt = norm_lean_stmt(header)
        assert low_name not in seen_names, f"Duplicate theorem name: {name}"
        assert norm_stmt not in seen_stmts, f"Duplicate normalized statement: {name}"
        assert low_name not in heldout["theorems"], f"Held-out theorem name overlap: {name}"
        assert norm_stmt not in heldout["lean_stmts"], f"Held-out statement overlap: {name}"
        assert low_name not in prior["theorems"], f"Prior train theorem name overlap: {name}"
        seen_names.add(low_name)
        seen_stmts.add(norm_stmt)
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

        target_file = f"Wave20A/{name}.lean"
        sorry_src = _make_source(idx, name, preamble, header, "  sorry")
        gt_src = _make_source(idx, name, preamble, header, body)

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

        # 1. Live native Lean 4.37.1 GOLD verification
        gold_pred = f"```lean4\n{gt_src}```"
        res_gold = w22c.verify_formal_repair_prediction({"task": task_obj}, gold_pred)
        if not res_gold.get("passed"):
            raise RuntimeError(f"GOLD Lean 4.37.1 check FAILED for {name}: {res_gold}")
        assert res_gold.get("contractPreserved") is True, f"{name}: contractPreserved False"
        assert res_gold.get("cheatDetected") is False, f"{name}: cheatDetected True"

        # 2. Live native Lean 4.37.1 NEG checks (`sorry` and altered header cheat)
        neg_sorry = w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{sorry_src}```")
        assert not neg_sorry.get("passed"), f"NEG sorry unexpectedly passed for {name}"
        cheat_src = gt_src.replace(header, f"theorem {name} : True")
        neg_cheat = w22c.verify_formal_repair_prediction({"task": task_obj}, f"```lean4\n{cheat_src}```")
        assert not neg_cheat.get("passed"), f"NEG altered header unexpectedly passed for {name}"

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
        user_vloop = (
            f"Synthesize a complete Lean 4.37.1 proof replacing `sorry` for `{name}` (domain: `{cat}`).\n\n"
            f"Target file: `{target_file}`\n"
            f"```lean4\n{sorry_src}```\n\n"
            "Preserve the exact theorem signature verbatim, never use `sorry`/`axiom`/`admit`/`unsafe`, "
            "and return the complete verified file inside a ```lean4 ... ``` code block."
        )

        thinking = _make_thinking_1shot(cat, name, header, hint_plan)
        assert check_text_max_repeated_line(thinking) <= 1, f"Repetitive thinking in {name}"
        assert check_text_max_repeated_line(gold_pred) <= 1, f"Repetitive proof in {name}"

        meta = {
            "pillar": "wave20a_lean4_proofs",
            "category": cat,
            "theorem_name": name,
            "lean_toolchain": LEAN_TOOLCHAIN,
            "lean_version": ver,
        }

        # Vloop row (FormalLoopEnv)
        vloop_id = f"w20a_vloop_{idx:02d}_{name}"
        vloop_row = {
            "id": vloop_id,
            "task_id": vloop_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave20a_lean4_proofs",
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

        # Single-turn fenced `lean4` contract row
        single_id = f"w20a_1shot_{idx:02d}_{name}"
        single_row = {
            "id": single_id,
            "task_id": single_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave20a_lean4_proofs_1shot",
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

        # Teacher LL row (clean structured thinking + fenced `lean4` answer;
        # every 6th row captures a genuine 2-turn FormalLoopEnv repair trace!)
        teacher_id = f"w20a_ll_{idx:02d}_{name}"
        if idx % 6 == 0:
            env = FormalLoopEnv(vloop_row, max_turns=4, obs_role="tool")
            env_msgs = list(env.messages)
            # Turn 1: probe with naive `by rfl` to capture real Lean 4.37.1 diagnostic feedback
            bad_src = _make_source(idx, name, preamble, header, "  rfl")
            probe_call = (
                "<tool_call>\n"
                + json.dumps({"name": "check_lean", "arguments": {"lean_code": bad_src}}, ensure_ascii=False)
                + "\n</tool_call>"
            )
            step1 = env.step(probe_call)
            if step1.is_tool_call and not step1.done and step1.observation_message is not None:
                t1_think = (
                    f"Checking `{name}` ({cat}) with Lean 4.37.1 kernel first to inspect exact goal state."
                )
                diag_hint = str((step1.tool_result or {}).get("first_error") or "tactic 'rfl' failed")[:140]
                t2_think = (
                    f"Kernel diagnostic: {diag_hint}. "
                    f"Now applying complete proof strategy: {hint_plan}"
                )
                step2 = env.step(gold_pred)
                assert step2.done and step2.passed, f"FormalLoopEnv GOLD failed on {name}: {step2}"
                msgs_ll = [
                    *env_msgs,
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": t1_think},
                            {"type": "text", "text": probe_call},
                        ],
                    },
                    step1.observation_message,
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": t2_think},
                            {"type": "text", "text": gold_pred},
                        ],
                    },
                ]
                sub_ll = f"lean4_{cat}_formal_loop_repair"
            else:
                msgs_ll = [
                    {"role": "system", "content": SYSTEM_1SHOT},
                    {"role": "user", "content": user_1shot},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": thinking},
                            {"type": "text", "text": gold_pred},
                        ],
                    },
                ]
                sub_ll = f"lean4_{cat}_direct_1shot"
        else:
            # Verify FormalLoopEnv opens cleanly on 1-shot rows too
            if idx <= 10 or idx % 10 == 0:
                env = FormalLoopEnv(vloop_row, max_turns=4, obs_role="tool")
                st = env.step(gold_pred)
                assert st.done and st.passed, f"FormalLoopEnv 1-shot failed on {name}: {st}"
            msgs_ll = [
                {"role": "system", "content": SYSTEM_1SHOT},
                {"role": "user", "content": user_1shot},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": gold_pred},
                    ],
                },
            ]
            sub_ll = f"lean4_{cat}_direct_1shot"

        teacher_rows.append({
            "id": teacher_id,
            "task_id": single_id,
            "split": "train",
            "schema": "tinker-formal-repair/v1",
            "track": "wave20a_lean4_proofs_ll",
            "subtrack": sub_ll,
            "language": "lean",
            "theorem_name": name,
            "lineage": LINEAGE,
            "passed": True,
            "score": 1.0,
            "task": task_obj,
            "messages": msgs_ll,
            "metadata": meta,
        })
        if idx % 12 == 0 or idx == len(THEOREMS):
            print(f"[Wave20A] Verified {idx}/{len(THEOREMS)} Lean 4.37.1 theorems...", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave20a_lean4_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave20a_lean4_single.jsonl", single_rows)
    write_jsonl(OUT_DIR / "wave20a_lean4_teacher_ll.jsonl", teacher_rows)

    summary = {
        "pillar": "wave20a_lean4_proofs",
        "lean_version": ver,
        "total_theorems": len(THEOREMS),
        "vloop_rows": len(vloop_rows),
        "single_rows": len(single_rows),
        "teacher_ll_rows": len(teacher_rows),
        "by_category": cat_counts,
        "all_gold_passed": True,
        "all_neg_rejected": True,
    }
    print("[Wave20A] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    build_wave20a()
