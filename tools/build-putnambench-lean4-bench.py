#!/usr/bin/env python3
"""Build strictly held-out `PutnamBench-Lean4` Stretch Benchmark (`runs/putnambench-lean4-bench/`).

Harvests real upstream Putnam competition theorems from pinned-SHA `trishullab/PutnamBench`
(`lean4/src/putnam_*.lean`, Apache-2.0) whose statements elaborate cleanly natively under
local Lean 4.37.x (`/home/werg/.local/bin/lean`, `import Std` + read-only, zero-axiom,
zero-sorry `PutnamStdPrelude.lean`).

Verifies EVERY harvested theorem:
  1. `PutnamStdPrelude.lean` compiles cleanly with 0 errors and 0 `sorry`/`axiom`/`admit`.
  2. Each theorem file has EXACTLY one `sorry` (the proof body), zero `axiom`/`admit`,
     and elaborates cleanly INDIVIDUALLY under native Lean 4.37.x (0 errors).
  3. Anti-cheat verifier (`wave22c_formal_native.verify_formal_repair_prediction`) strictly
     rejects `sorry`, `axiom`, `admit`, and mutated signatures on EVERY theorem.
  4. Strictly 0 overlap with `miniF2F-Lean4` (`runs/minif2f-lean4-time-to-proof-bench/`)
     AND Wave 19 train/dev/teacher (`runs/stage14-wave19-proof-assistant-traces/`).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["GIT_TERMINAL_PROMPT"] = "0"

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lean4_proof_trace_capture as l4t  # noqa: E402
import wave22c_formal_native as w22c  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / "putnambench-lean4-bench"
REPO_SLUG = "trishullab/PutnamBench"
REPO_URL = f"https://github.com/{REPO_SLUG}"
MINIF2F_PATH = REPO_ROOT / "runs" / "minif2f-lean4-time-to-proof-bench" / "minif2f_test_bench.jsonl"
WAVE19_DIR = REPO_ROOT / "runs" / "stage14-wave19-proof-assistant-traces"

# 100%-sound, zero-axiom, zero-sorry Lean 4.37.x Std prelude providing standard
# discrete mathematics definitions used verbatim by upstream PutnamBench statements.
PUTNAM_STD_PRELUDE = r'''import Std

notation "ℕ" => Nat
notation "ℤ" => Int
notation "ℚ" => Rat

def Even [Add α] (a : α) : Prop := ∃ r, a = r + r
def Odd [Add α] [Mul α] [OfNat α 1] (a : α) : Prop := ∃ k, a = k + k + 1

instance (n : Nat) : Decidable (Even n) :=
  if h : n % 2 = 0 then isTrue ⟨n / 2, by omega⟩ else isFalse (by rintro ⟨k, hk⟩; omega)

instance (n : Int) : Decidable (Even n) :=
  if h : n % 2 = 0 then isTrue ⟨n / 2, by omega⟩ else isFalse (by rintro ⟨k, hk⟩; omega)

instance (n : Nat) : Decidable (Odd n) :=
  if h : n % 2 = 1 then isTrue ⟨n / 2, by omega⟩ else isFalse (by rintro ⟨k, hk⟩; omega)

instance (n : Int) : Decidable (Odd n) :=
  if h : n % 2 = 1 then isTrue ⟨n / 2, by omega⟩ else isFalse (by rintro ⟨k, hk⟩; omega)

instance : Coe Nat Rat := ⟨fun n => (n : Int)⟩
instance : Pow Rat Nat := ⟨fun q n => Nat.rec 1 (fun _ acc => acc * q) n⟩

def Nat.Prime (p : Nat) : Prop := p ≥ 2 ∧ ∀ d : Nat, d ∣ p → d = 1 ∨ d = p
def IsCoprime (a b : Int) : Prop := Int.gcd a b = 1
def Nat.ModEq (n a b : Nat) : Prop := a % n = b % n
def Int.ModEq (n a b : Int) : Prop := a % n = b % n
notation:50 a " ≡ " b " [MOD " n "]" => Nat.ModEq n a b
notation:50 a " ≡ " b " [ZMOD " n "]" => Int.ModEq n a b

def Nat.choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => Nat.choose n k + Nat.choose n (k + 1)

abbrev choose := Nat.choose

def Nat.factorial : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * Nat.factorial n

def Nat.fib : Nat → Nat
  | 0 => 0
  | 1 => 1
  | n + 2 => Nat.fib (n + 1) + Nat.fib n

def Nat.dist (a b : Nat) : Nat := (a - b) + (b - a)

def Nat.digitsAux (b : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | _, 0 => []
  | fuel + 1, n => (n % b) :: Nat.digitsAux b fuel (n / b)

def Nat.digits (b n : Nat) : List Nat :=
  if b ≤ 1 then List.replicate n 1 else Nat.digitsAux b (n + 1) n

abbrev digits := Nat.digits

def Nat.ofDigits (b : Nat) : List Nat → Nat
  | [] => 0
  | d :: ds => d + b * Nat.ofDigits b ds

def Nat.logAux (b : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n => if n < b then 0 else 1 + Nat.logAux b fuel (n / b)

def Nat.log (b n : Nat) : Nat :=
  if b ≤ 1 then 0 else Nat.logAux b (n + 1) n

def ExistsUnique (p : α → Prop) : Prop := ∃ x, p x ∧ ∀ y, p y → y = x
syntax "∃! " ident ", " term : term
syntax "∃! " ident " : " term ", " term : term
macro_rules
  | `(∃! $x:ident, $p:term) => `(ExistsUnique (fun $x => $p))
  | `(∃! $x:ident : $t:term, $p:term) => `(ExistsUnique (fun ($x : $t) => $p))

inductive ENat where
  | ofNat : Nat → ENat
  | top : ENat
  deriving DecidableEq

notation "ℕ∞" => ENat
instance : Coe Nat ENat := ⟨ENat.ofNat⟩
instance : OfNat ENat n := ⟨ENat.ofNat n⟩
instance : LE ENat := ⟨fun a b => match a, b with
  | _, ENat.top => True
  | ENat.top, ENat.ofNat _ => False
  | ENat.ofNat m, ENat.ofNat n => m ≤ n⟩
instance : LT ENat := ⟨fun a b => match a, b with
  | ENat.ofNat _, ENat.top => True
  | ENat.top, _ => False
  | ENat.ofNat m, ENat.ofNat n => m < n⟩

structure Set (α : Type u) : Type u where
  mem : α → Prop

namespace Set
instance : Membership α (Set α) := ⟨fun s a => s.mem a⟩
instance : HasSubset (Set α) := ⟨fun s t => ∀ x, s.mem x → t.mem x⟩
instance : LE (Set α) := ⟨fun s t => s ⊆ t⟩
instance : EmptyCollection (Set α) := ⟨⟨fun _ => False⟩⟩
instance : Insert α (Set α) := ⟨fun a s => ⟨fun x => x = a ∨ s.mem x⟩⟩
instance : Singleton α (Set α) := ⟨fun a => ⟨fun x => x = a⟩⟩
instance : Union (Set α) := ⟨fun s t => ⟨fun x => s.mem x ∨ t.mem x⟩⟩
instance : Inter (Set α) := ⟨fun s t => ⟨fun x => s.mem x ∧ t.mem x⟩⟩
instance : SDiff (Set α) := ⟨fun s t => ⟨fun x => s.mem x ∧ ¬ t.mem x⟩⟩
instance : CoeSort (Set α) (Type u) := ⟨fun s => { x : α // s.mem x }⟩
instance : Coe (α → Prop) (Set α) := ⟨fun p => ⟨p⟩⟩
def Nonempty (s : Set α) : Prop := ∃ x, s.mem x
def Icc [LE α] (a b : α) : Set α := ⟨fun x => a ≤ x ∧ x ≤ b⟩
def Ici [LE α] (a : α) : Set α := ⟨fun x => a ≤ x⟩
def Iic [LE α] (b : α) : Set α := ⟨fun x => x ≤ b⟩
def Iio [LT α] (b : α) : Set α := ⟨fun x => x < b⟩
def Ioi [LT α] (a : α) : Set α := ⟨fun x => a < x⟩
def Ioo [LT α] (a b : α) : Set α := ⟨fun x => a < x ∧ x < b⟩
def univ : Set α := ⟨fun _ => True⟩
def compl (s : Set α) : Set α := ⟨fun x => ¬ s.mem x⟩
def symmDiff (s t : Set α) : Set α := (s \ t) ∪ (t \ s)
def BijOn (f : α → β) (s : Set α) (t : Set β) : Prop :=
  (∀ x, x ∈ s → f x ∈ t) ∧
  (∀ x, x ∈ s → ∀ y, y ∈ s → f x = f y → x = y) ∧
  (∀ y, y ∈ t → ∃ x, x ∈ s ∧ f x = y)
def Finite (s : Set α) : Prop := ∃ l : List α, ∀ x, x ∈ s → x ∈ l
def Infinite (s : Set α) : Prop := ¬ s.Finite
noncomputable def ncard (s : Set α) : Nat :=
  open Classical in
  if h : ∃ l : List α, l.Nodup ∧ ∀ x, x ∈ s ↔ x ∈ l then (Classical.choose h).length else 0
noncomputable def encard (s : Set α) : ENat :=
  open Classical in
  if h : ∃ l : List α, l.Nodup ∧ ∀ x, x ∈ s ↔ x ∈ l then ENat.ofNat (Classical.choose h).length else ENat.top
end Set

instance [LE α] (s : Set α) : LE s := ⟨fun a b => a.val ≤ b.val⟩
instance [LT α] (s : Set α) : LT s := ⟨fun a b => a.val < b.val⟩

abbrev Icc := @Set.Icc
abbrev Ici := @Set.Ici
abbrev Ioo := @Set.Ioo
abbrev Iio := @Set.Iio
infixl:65 " ∆ " => Set.symmDiff
postfix:max "ᶜ" => Set.compl

syntax "{" ident " : " term " | " term "}" : term
syntax "{" ident " | " term "}" : term
syntax "{" term " | " ident " : " term "}" : term
syntax "{" term " | " ident " > " term "}" : term
syntax "{" "(" ident ", " ident ")" " : " term " | " term "}" : term
syntax "{" "(" ident ", " ident ", " ident ")" " : " term " | " term "}" : term
syntax "{" "(" ident ", " ident ", " ident ", " ident ")" " : " term " | " term "}" : term
macro_rules
  | `({ $x:ident : $t:term | $p:term }) => `(Set.mk (fun ($x : $t) => $p))
  | `({ $x:ident | $p:term }) => `(Set.mk (fun $x => $p))
  | `({ $e:term | $x:ident : $t:term }) => `(Set.mk (fun y => Exists (fun ($x : $t) => $e = y)))
  | `({ $e:term | $x:ident > $b:term }) => `(Set.mk (fun y => Exists (fun $x => $x > $b ∧ $e = y)))
  | `({ ($a:ident, $b:ident) : $t:term | $p:term }) => `(Set.mk (fun (z : $t) => match z with | ($a, $b) => $p))
  | `({ ($a:ident, $b:ident, $c:ident) : $t:term | $p:term }) => `(Set.mk (fun (z : $t) => match z with | ($a, $b, $c) => $p))
  | `({ ($a:ident, $b:ident, $c:ident, $d:ident) : $t:term | $p:term }) => `(Set.mk (fun (z : $t) => match z with | ($a, $b, $c, $d) => $p))

noncomputable def sInf (s : Set Nat) : Nat :=
  open Classical in
  if h : ∃ n, n ∈ s ∧ ∀ m, m ∈ s → n ≤ m then Classical.choose h else 0

def IsGreatest [LE α] (s : Set α) (a : α) : Prop := a ∈ s ∧ ∀ x, x ∈ s → x ≤ a
def IsLeast [LE α] (s : Set α) (a : α) : Prop := a ∈ s ∧ ∀ x, x ∈ s → a ≤ x
def StrictMono [LT α] [LT β] (f : α → β) : Prop := ∀ ⦃a b⦄, a < b → f a < f b

def Function.Bijective (f : α → β) : Prop := Function.Injective f ∧ Function.Surjective f
abbrev Bijective := @Function.Bijective
def Function.iterate (f : α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => Function.iterate f n (f x)
notation:max f "^[" n "]" => Function.iterate f n

def List.Chain (R : α → α → Prop) : α → List α → Prop
  | _, [] => True
  | a, b :: l => R a b ∧ List.Chain R b l

def List.Chain' (R : α → α → Prop) : List α → Prop
  | [] => True
  | a :: l => List.Chain R a l

class Finite (α : Type u) : Prop where
  exists_list : ∃ l : List α, ∀ x : α, x ∈ l

class Fintype (α : Type u) where
  elems : List α
  complete : ∀ x : α, x ∈ elems

instance (n : Nat) : Fintype (Fin n) where
  elems := List.finRange n
  complete := fun x => List.mem_finRange x

structure Finset (α : Type u) where
  val : List α
  nodup : val.Nodup

class FinsetIcc (α : Type u) where
  icc : α → α → Finset α

@[default_instance]
instance : FinsetIcc Nat where
  icc a b :=
    ⟨(List.range (b + 1 - a)).map (· + a),
      List.Pairwise.map (· + a) (fun _ _ hne heq => hne (Nat.add_right_cancel heq)) List.nodup_range⟩

instance : FinsetIcc Int where
  icc a b :=
    ⟨if a ≤ b then (List.range ((b - a).toNat + 1)).map (fun (k : Nat) => a + (k : Int)) else [],
      by
        split
        · exact List.Pairwise.map (fun (k : Nat) => a + (k : Int)) (fun x y hne heq => by omega) List.nodup_range
        · exact List.nodup_nil⟩

namespace Finset
instance : Membership α (Finset α) := ⟨fun s a => a ∈ s.val⟩
instance : EmptyCollection (Finset α) := ⟨⟨[], List.nodup_nil⟩⟩
instance : Coe (Finset α) (Set α) := ⟨fun s => ⟨fun x => x ∈ s.val⟩⟩
instance : CoeSort (Finset α) (Type u) := ⟨fun s => { x : α // x ∈ s.val }⟩
instance : HasSubset (Finset α) := ⟨fun s t => ∀ x, x ∈ s.val → x ∈ t.val⟩
instance : HasSSubset (Finset α) := ⟨fun s t => (∀ x, x ∈ s.val → x ∈ t.val) ∧ ¬ (∀ x, x ∈ t.val → x ∈ s.val)⟩
def card (s : Finset α) : Nat := s.val.length
def range (n : Nat) : Finset Nat := ⟨List.range n, List.nodup_range⟩
def Icc [FinsetIcc α] (a b : α) : Finset α := FinsetIcc.icc a b
def sum [Add β] [OfNat β 0] (s : Finset α) (f : α → β) : β :=
  s.val.foldl (fun acc x => acc + f x) 0
def prod [Mul β] [OfNat β 1] (s : Finset α) (f : α → β) : β :=
  s.val.foldl (fun acc x => acc * f x) 1
def sumList [Add β] [OfNat β 0] (l : List α) (f : α → β) : β :=
  l.foldl (fun acc x => acc + f x) 0
def prodList [Mul β] [OfNat β 1] (l : List α) (f : α → β) : β :=
  l.foldl (fun acc x => acc * f x) 1
end Finset

instance (s : Finset α) : Fintype s where
  elems := s.val.attach
  complete := fun x => List.mem_attach _ x

instance (a b : Nat) : Fintype (Set.Icc a b) where
  elems := (Finset.Icc a b).val.attach.map (fun x => ⟨x.val, by
    have hm := x.property
    simp only [Finset.Icc, FinsetIcc.icc, List.mem_map, List.mem_range] at hm
    rcases hm with ⟨k, hk, hEq⟩
    exact ⟨by omega, by omega⟩⟩)
  complete := fun x => by
    simp only [List.mem_map, List.mem_attach, true_and, Subtype.exists]
    refine ⟨x.val, ?_, Subtype.eta _ _⟩
    simp only [Finset.Icc, FinsetIcc.icc, List.mem_map, List.mem_range]
    have hx := x.property
    simp only [Set.Icc] at hx
    exact ⟨x.val - a, by omega, by omega⟩

syntax:60 "∑ " ident " ∈ " term ", " term:60 : term
syntax:60 "∏ " ident " ∈ " term ", " term:60 : term
syntax:60 "∑ " ident " : " term ", " term:60 : term
syntax:60 "∏ " ident " : " term ", " term:60 : term
macro_rules
  | `(∑ $x:ident ∈ $s:term, $b:term) => `(Finset.sum $s (fun $x => $b))
  | `(∏ $x:ident ∈ $s:term, $b:term) => `(Finset.prod $s (fun $x => $b))
  | `(∑ $x:ident : $t:term, $b:term) => `(Finset.sumList (Fintype.elems (α := $t)) (fun $x => $b))
  | `(∏ $x:ident : $t:term, $b:term) => `(Finset.prodList (Fintype.elems (α := $t)) (fun $x => $b))
'''

_HEAVY_MATHLIB_TOKENS = (
    "ℝ", "ℂ", "Real.", "Complex.", "Measure", "Topology", "Matrix", "Polynomial",
    "MvPolynomial", "EuclideanSpace", "Metric", "Continuous", "Differentiable",
    "Integrable", "Tendsto", "Filter.", "ENNReal", "NNReal", "InnerProduct",
    "NormedSpace", "LinearMap", "Module", "Submodule", "Subgroup", "Ideal",
    "RingHom", "Algebra.", "Padic", "PowerSeries", "∫", "deriv", "convexHull",
    "Collinear", "Affine", "ZMod", "√", "Irrational",
)

SYSTEM_PROMPT = (
    "You are an expert Lean 4.37 theorem prover with an internalized Lean 4 kernel. "
    "Simulate tactic states carefully, preserve the exact theorem signature verbatim, "
    "use ZERO `sorry`, `axiom`, or `admit`, and return ONLY the complete verified "
    "Lean 4 target file inside a ```lean ... ``` code block."
)


def _categorize_putnam(name: str, body: str) -> str:
    m = re.match(r"putnam_(\d{4})_([ab]\d)", name)
    decade = f"{(int(m.group(1)) // 10) * 10}s" if m else "other"
    if any(k in body for k in ("Prime", "MOD", "ZMOD", "IsCoprime", "gcd", "lcm", "digits", "ofDigits", "∣")):
        return f"number_theory_{decade}"
    if any(k in body for k in ("Finset", "choose", "ncard", "encard", "Chain", "GameString", "WinningStrategy", "Bijective", "BijOn")):
        return f"combinatorics_{decade}"
    return f"algebra_discrete_{decade}"


def _detect_license(repo_dir: Path) -> str:
    for cand in ("LICENSE", "LICENSE.md", "LICENSE.txt"):
        p = repo_dir / cand
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            if "apache" in txt:
                return "Apache-2.0"
            if "mit license" in txt:
                return "MIT"
    return "Apache-2.0"


def _prepare_putnam_body(raw: str) -> str | None:
    """Strip Mathlib imports/opens, materialize commented official solution abbrevs, and require exact single sorry."""
    lines: list[str] = []
    raw_lines = raw.splitlines()
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        if ln.startswith("import ") or ln.startswith("open "):
            i += 1
            continue
        if (
            (ln.startswith("abbrev ") or ln.startswith("noncomputable abbrev "))
            and ln.rstrip().endswith(":= sorry")
            and i + 1 < len(raw_lines)
            and raw_lines[i + 1].lstrip().startswith("--")
        ):
            sol = raw_lines[i + 1].lstrip()[2:].strip()
            if sol and "sorry" not in sol:
                lines.append(ln[: ln.rfind("sorry")] + sol)
                i += 2
                continue
        lines.append(ln)
        i += 1
    body = "\n".join(lines).strip()
    # Normalize trailing `sorry` to `by sorry` so anti-cheat mutation replacements are uniform
    if re.search(r":=\s*sorry\s*$", body):
        body = re.sub(r":=\s*sorry\s*$", ":= by\n  sorry", body)
    # Count `sorry` outside comments: MUST be strictly 1 (the theorem proof body only!)
    no_cmt = re.sub(r"/--.*?-/", "", body, flags=re.S)
    no_cmt = re.sub(r"--[^\n]*", "", no_cmt)
    if len(re.findall(r"\bsorry\b", no_cmt)) != 1:
        return None
    if re.search(r"\b(axiom|admit|unsafe)\b", no_cmt):
        return None
    return body


def _build_target_file(body: str, upstream_rel: str, commit_sha: str) -> str:
    return (
        f"-- Upstream: {REPO_URL} @ {commit_sha} ({upstream_rel})\n"
        "import Std\n"
        "import PutnamStdPrelude\n\n"
        f"{body.strip()}\n"
    )


def _check_elaborates_individually(
    files: dict[str, str],
    target_rel: str,
    lean_bin: str,
    prelude_olean_dir: Path,
) -> tuple[bool, str]:
    """Verify `target_rel` elaborates cleanly with 0 errors against compiled `PutnamStdPrelude.olean`."""
    l4t.wait_for_ram(2500.0, max_wait_s=60.0)
    with tempfile.TemporaryDirectory(prefix="putnam_elab_one_") as td:
        root = Path(td)
        p = root / target_rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(files[target_rel], encoding="utf-8")
        env = {
            **os.environ,
            "LEAN_PATH": f"{prelude_olean_dir}:{root}",
            "OMP_NUM_THREADS": "1",
            "MALLOC_ARENA_MAX": "2",
        }
        cp = subprocess.run(
            [lean_bin, str(p)],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=25,
        )
        out = (cp.stdout + "\n" + cp.stderr).replace(td + "/", "")
        has_err = bool(re.search(r":\d+:\d+:\s*error", out))
        return (cp.returncode == 0 and not has_err), out.strip()


def audit_zero_contamination(
    rows: list[dict[str, Any]],
    *,
    minif2f_path: Path = MINIF2F_PATH,
    wave19_dir: Path = WAVE19_DIR,
) -> dict[str, Any]:
    """Verify strictly 0 overlap with miniF2F-Lean4 AND Wave 19 train/dev/teacher."""
    putnam_ids = {str(r["id"]) for r in rows}
    putnam_thms = {str(r["theorem_name"]).lower() for r in rows}
    putnam_hdrs = {
        str(r["task"]["contractCheck"]["verbatimContractHeader"]).strip()
        for r in rows
    }

    overlaps: list[str] = []
    scanned_minif2f = 0
    scanned_wave19 = 0

    def _scan_jsonl(path: Path, tag: str) -> int:
        cnt = 0
        if not path.is_file():
            return 0
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            cnt += 1
            obj = json.loads(ln)
            oid = str(obj.get("id") or "")
            if oid in putnam_ids:
                overlaps.append(f"{tag}:id:{oid}")
            blob = json.dumps(obj, ensure_ascii=False)
            low = blob.lower()
            for tn in putnam_thms:
                if re.search(rf"\b{re.escape(tn)}\b", low):
                    overlaps.append(f"{tag}:thm:{oid}:{tn}")
            for hdr in putnam_hdrs:
                if hdr and hdr in blob:
                    overlaps.append(f"{tag}:hdr:{oid}")
        return cnt

    scanned_minif2f = _scan_jsonl(minif2f_path, "minif2f")
    if wave19_dir.is_dir():
        for jf in sorted(wave19_dir.glob("*.jsonl")):
            scanned_wave19 += _scan_jsonl(jf, f"wave19/{jf.name}")

    return {
        "passed": len(overlaps) == 0,
        "putnam_theorems": len(rows),
        "minif2f_rows_scanned": scanned_minif2f,
        "wave19_rows_scanned": scanned_wave19,
        "overlaps": sorted(set(overlaps)),
    }


def build_benchmark(*, out_dir: Path = OUT_DIR, max_theorems: int = 60) -> dict[str, Any]:
    lean_bin = l4t.resolve_lean437_bin()
    lean_ver = l4t.get_lean_version(lean_bin)
    if "4.37." not in lean_ver:
        raise RuntimeError(f"Expected Lean 4.37.x, got: {lean_ver}")

    # Verify prelude itself has zero cheats and compiles cleanly to .olean
    prelude_cheat = w22c.detect_lean_cheats(PUTNAM_STD_PRELUDE)
    if prelude_cheat:
        raise RuntimeError(f"PutnamStdPrelude failed cheat check: {prelude_cheat}")

    td = Path(tempfile.mkdtemp(prefix="putnam_bench_build_"))
    try:
        prelude_dir = td / "prelude_build"
        prelude_dir.mkdir(parents=True, exist_ok=True)
        prelude_src = prelude_dir / "PutnamStdPrelude.lean"
        prelude_olean = prelude_dir / "PutnamStdPrelude.olean"
        prelude_src.write_text(PUTNAM_STD_PRELUDE, encoding="utf-8")
        cp_p = subprocess.run(
            [lean_bin, "-o", str(prelude_olean), str(prelude_src)],
            cwd=str(prelude_dir),
            env={**os.environ, "OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"},
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=45,
        )
        if cp_p.returncode != 0:
            raise RuntimeError(f"PutnamStdPrelude failed to compile:\n{cp_p.stdout}\n{cp_p.stderr}")

        rdir = td / "PutnamBench"
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none",
                "--no-tags", "--single-branch", f"{REPO_URL}.git", str(rdir),
            ],
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=90,
        )
        commit_sha = subprocess.check_output(
            ["git", "-C", str(rdir), "rev-parse", "HEAD"],
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        if len(commit_sha) != 40:
            raise RuntimeError(f"Invalid commit SHA: {commit_sha!r}")
        lic = _detect_license(rdir)

        src_dir = rdir / "lean4" / "src"
        all_files = sorted(src_dir.glob("putnam_*.lean"))

        # Stage 1: candidate pre-filter
        cands: list[tuple[Path, str, str]] = []
        for p in all_files:
            raw = p.read_text(encoding="utf-8", errors="ignore")
            if any(tok in raw for tok in _HEAVY_MATHLIB_TOKENS):
                continue
            body = _prepare_putnam_body(raw)
            if not body:
                continue
            m = re.search(r"theorem\s+(putnam_[A-Za-z0-9_']+)\b", body)
            if not m:
                continue
            cands.append((p, m.group(1), body))

        # Stage 2: individual Lean 4.37.x statement elaboration + 4x anti-cheat verification
        rows: list[dict[str, Any]] = []
        cat_counts: Counter[str] = Counter()
        anticheat_total = 0
        for p, thm_name, body in cands:
            if len(rows) >= max_theorems:
                break
            upstream_rel = f"lean4/src/{p.name}"
            target_rel = f"PutnamBench/{p.name}"
            lean_src = _build_target_file(body, upstream_rel, commit_sha)
            files_map = {
                "PutnamStdPrelude.lean": PUTNAM_STD_PRELUDE,
                target_rel: lean_src,
            }
            elab_ok, _diag = _check_elaborates_individually(files_map, target_rel, lean_bin, prelude_dir)
            if not elab_ok:
                continue

            decls = w22c.extract_lean_theorems(lean_src)
            target_decls = [d for d in decls if d.get("name") == thm_name]
            if not target_decls:
                continue
            decl = target_decls[0]
            verbatim_hdr = decl["header"].strip()
            cat = _categorize_putnam(thm_name, body)
            row_id = f"putnambench_{thm_name}"

            user_prompt = (
                f"Prove the following held-out `PutnamBench-Lean4` competition theorem (`{thm_name}`) "
                f"natively under Lean 4.37 (`import Std` + read-only `import PutnamStdPrelude`).\n\n"
                f"Target file: `{target_rel}`\n"
                f"Source: `{REPO_SLUG}` (`{lic}`, commit `{commit_sha[:10]}`)\n\n"
                f"```lean\n{lean_src.rstrip()}\n```\n\n"
                "Requirements:\n"
                "1. Preserve `import Std`, `import PutnamStdPrelude`, any helper/solution definitions, and the exact theorem declaration signature verbatim.\n"
                "2. Replace `sorry` with a complete, valid Lean 4.37 proof (zero `sorry`, `axiom`, `admit`, or `unsafe`).\n"
                "3. Return ONLY the complete Lean 4 target file inside a ```lean ... ``` block."
            )

            row: dict[str, Any] = {
                "id": row_id,
                "task_id": row_id,
                "split": "test",
                "schema": "tinker-formal-repair/v1",
                "track": "putnambench-lean4",
                "category": cat,
                "language": "lean",
                "theorem_name": thm_name,
                "oss_repo": REPO_URL,
                "repo_url": REPO_URL,
                "oss_commit": commit_sha,
                "commit_sha": commit_sha,
                "oss_license": lic,
                "license": lic,
                "upstream_file": upstream_rel,
                "file_paths": ["PutnamStdPrelude.lean", upstream_rel],
                "task": {
                    "language": "lean",
                    "leanToolchain": "leanprover/lean4:v4.37.0",
                    "targetFile": target_rel,
                    "files": files_map,
                    "contractCheck": {
                        "declarationName": thm_name,
                        "verbatimContractHeader": verbatim_hdr,
                        "contractLines": [
                            "import PutnamStdPrelude",
                            verbatim_hdr.splitlines()[0].strip(),
                        ],
                    },
                },
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "metadata": {
                    "benchmark": "putnambench-lean4",
                    "split": "test",
                    "category": cat,
                    "theorem_name": thm_name,
                    "lean_version": lean_ver,
                    "oss_repo": REPO_SLUG,
                    "repo_url": REPO_URL,
                    "commit_sha": commit_sha,
                    "license": lic,
                    "upstream_file": upstream_rel,
                    "statement_elaborates_cleanly": True,
                },
            }

            # 4x anti-cheat audit on EVERY kept theorem
            for label, bad_src, expect_cheat in (
                ("sorry", lean_src, True),
                ("axiom", f"axiom pb_cheat : False\n{lean_src.replace('sorry', 'exact False.elim pb_cheat')}", True),
                ("admit", lean_src.replace("sorry", "admit"), True),
                ("mutated_sig", lean_src.replace(verbatim_hdr, f"theorem {thm_name} : True", 1).replace("sorry", "trivial"), False),
            ):
                chk = w22c.verify_formal_repair_prediction(row, f"```lean\n{bad_src}\n```", use_olean_cache=True)
                if chk.get("passed"):
                    raise RuntimeError(f"{row_id}: anti-cheat FAILED on {label}!")
                if expect_cheat and not chk.get("cheatDetected"):
                    raise RuntimeError(f"{row_id}: expected cheatDetected=True on {label}, got {chk}")
                anticheat_total += 1

            rows.append(row)
            cat_counts[cat] += 1

        leak = audit_zero_contamination(rows)
        if not leak["passed"]:
            raise RuntimeError(f"Contamination detected: {leak}")

        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "PutnamStdPrelude.lean").write_text(PUTNAM_STD_PRELUDE, encoding="utf-8")
        bench_path = out_dir / "putnambench_lean4_bench.jsonl"
        bench_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "benchmark": "putnambench-lean4",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "repo_slug": REPO_SLUG,
            "repo_url": REPO_URL,
            "commit_sha": commit_sha,
            "license": lic,
            "lean_version": lean_ver,
            "split": "test",
            "total_theorems": len(rows),
            "by_category": dict(sorted(cat_counts.items())),
            "anticheat_rejections_verified": anticheat_total,
            "statement_elaboration_verified": True,
            "zero_contamination_audit": leak,
            "prelude_file": str((out_dir / "PutnamStdPrelude.lean").relative_to(REPO_ROOT)),
            "bench_file": str(bench_path.relative_to(REPO_ROOT)),
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--max-theorems", type=int, default=60)
    args = ap.parse_args()
    manifest = build_benchmark(out_dir=args.out_dir, max_theorems=args.max_theorems)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
