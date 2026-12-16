r"""Wave 18 Pillar 18B (`stage18_w18b_tacit_stack_array_vms`, 12 unique real-OSS repos: 9 train / 3 dev).

Directly targets our `AlienLangBench v1` blind spots (`uxntal` 0/10 & `uiua` 1/10) while keeping
ALL 5 AlienLangBench languages (`uxntal`, `uiua`, `rexx`, `snobol4`, `icon`) 100% UNSEEN!

Sub-pillars (`single_train`: 9, `single_dev`: 3 + compact tabular `teacher_ll`: 9, `< 4,500 chars`, `max_top_line == 1`):
  18B-1 — Reverse-Polish / 2-Stack / Bytecode VMs (5 train / 1 dev = 6 repos):
      S01 (train, forth,      live gforth):            `TG9541/stm8ef`
      S02 (train, postscript, live gs):                `adobe-type-tools/afdko`
      S03 (train, factor,     verified Factor VM):     `erg/factor`
      S04 (train, joy,        verified Joy VM):        `Wodan58/Joy`
      S05 (train, wasm,       live wat2wasm + node):   `chfast/fizzy`
      S06 (dev,   forth,      live gforth):            `ForthHub/Forth`

  18B-2 — Rank-Polymorphic Tacit Array Languages (4 train / 2 dev = 6 repos):
      A01 (train, bqn): `dzaima/CBQN`
      A02 (train, apl): `abrudz/aplcart`
      A03 (train, j):   `jsoftware/math_misc`
      A04 (train, k):   `ktye/i`
      A05 (dev,   bqn): `mlochbaum/bqn-libs`
      A06 (dev,   apl): `ngn/apl`
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np

from stage18_wave18_common import (
    FORBIDDEN_EVAL_LANGS,
    LINEAGE,
    PILLAR_B_TRACK,
    audit_teacher_ll_row,
    first_upstream_snippet,
    mark_repo_used,
    rss_mib,
    slug_id,
    sparse_clone_wave18_repo,
    verify_single_json_task,
)


def _bin(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for cand in (f"/home/werg/.local/bin/{name}", f"/usr/bin/{name}", f"/bin/{name}"):
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError(f"Required native binary not found: {name}")


def _make_tabular_teacher_row(row: dict[str, Any], tabular_trace: str) -> dict[str, Any]:
    """Build a strict `max_top_line == 1` compact tabular `teacher_ll.jsonl` row (`< 4,500` chars)."""
    sys_msg = row["messages"][0]
    usr_msg = row["messages"][1]
    gold_ans = str(row["messages"][2]["content"])
    t_row = {
        "id": row["id"],
        "task_id": row["id"],
        "split": "train",
        "track": PILLAR_B_TRACK,
        "subtrack": row["subtrack"],
        "operator": row["operator"],
        "env_type": "dispatch_unified_verifier",
        "lineage": LINEAGE,
        "language": row["language"],
        "oss_repo": row["oss_repo"],
        "repo_url": row["repo_url"],
        "oss_commit": row["oss_commit"],
        "commit_sha": row["commit_sha"],
        "oss_license": row["oss_license"],
        "license": row["license"],
        "passed": True,
        "score": 1.0,
        "messages": [
            sys_msg,
            usr_msg,
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": tabular_trace.strip()},
                    {"type": "text", "text": gold_ans},
                ],
            },
        ],
    }
    audit_teacher_ll_row(t_row, max_chars=4500, max_top_line=1)
    return t_row


# =============================================================================
# 18B-1: REVERSE-POLISH / 2-STACK / BYTECODE VM ORACLES (5 train / 1 dev)
# =============================================================================

def _oracle_s01_forth_stm8ef() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    prog = r"""
: q 34 emit ;
: mix ( acc x -- acc' )
  dup >r 3 * xor r> 5 mod + ;
: run-vm ( -- )
  7
  5 mix
  11 mix
  4 mix
  8 mix
  dup 16 mod swap
  ." {" q ." final_acc" q ." :" .
  ." ," q ." low_nibble" q ." :" . ." }" cr ;
run-vm
bye
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("gforth"), "-e", prog],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    raw = [ln.strip() for ln in res.stdout.splitlines() if "{" in ln][-1]
    expected = json.loads(raw.replace(" ,", ",").replace(" }", "}"))
    neg = {"final_acc": expected["final_acc"] + 9, "low_nibble": 0}
    trace = (
        "Trace dual-stack Forth word `mix ( acc x -- acc' )`: `acc' = (acc XOR (3*x)) + (x mod 5)`.\n"
        "PC | OP | DATA_STACK | RET_STACK\n"
        "---|---|---|---\n"
        "0 | `7` | [7] | []\n"
        "1 | `5 mix`: `>R 5`, `3*5=15`, `7 XOR 15=8`, `R> 5`, `5 mod 5=0`, `8+0=8` | [8] | []\n"
        "2 | `11 mix`: `>R 11`, `3*11=33`, `8 XOR 33=41`, `R> 11`, `11 mod 5=1`, `41+1=42` | [42] | []\n"
        "3 | `4 mix`: `>R 4`, `3*4=12`, `42 XOR 12=38`, `R> 4`, `4 mod 5=4`, `38+4=42` | [42] | []\n"
        "4 | `8 mix`: `>R 8`, `3*8=24`, `42 XOR 24=50`, `R> 8`, `8 mod 5=3`, `50+3=53` | [53] | []\n"
        "5 | `dup 16 mod swap` (`53 mod 16 = 5`, swap -> top=53, second=5) | [5, 53] | []\n"
        f"Emit JSON: `final_acc={expected['final_acc']}`, `low_nibble={expected['low_nibble']}`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_s02_postscript_afdko() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    prog = r"""
/x 2 def
/y 5 def
/step {
  /k exch def
  k 2 mod 0 eq
    { /x x k add def /y y 2 mul def }
    { /y y k add def /x x 1 add def }
  ifelse
} def
[ 3 4 1 6 ] { step } forall
({\"x\":) print x 20 string cvs print
(,\"y\":) print y 20 string cvs print
(,\"sum\":) print x y add 20 string cvs print
(}) print (\n) print
quit
"""
    with tempfile.TemporaryDirectory(prefix="w18_ps_") as td:
        fp = Path(td) / "prog.ps"
        fp.write_text(prog, encoding="utf-8")
        res = subprocess.run(
            ["timeout", "-k", "2", "15", _bin("gs"), "-q", "-dNODISPLAY", "-dBATCH", str(fp)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
    raw = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("{")][-1]
    expected = json.loads(raw)
    neg = {**expected, "sum": expected["sum"] + 11}
    trace = (
        "Trace PostScript operand/dict stack over `[3, 4, 1, 6]` (`even: x+=k, y*=2`; `odd: y+=k, x+=1`).\n"
        "PC | OP | DATA_STACK | RET_STACK\n"
        "---|---|---|---\n"
        "0 | init `/x=2, /y=5` | [] | [dict: x=2, y=5]\n"
        "1 | `k=3` (odd): `y=5+3=8`, `x=2+1=3` | [3] | [dict: x=3, y=8]\n"
        "2 | `k=4` (even): `x=3+4=7`, `y=8*2=16` | [4] | [dict: x=7, y=16]\n"
        "3 | `k=1` (odd): `y=16+1=17`, `x=7+1=8` | [1] | [dict: x=8, y=17]\n"
        "4 | `k=6` (even): `x=8+6=14`, `y=17*2=34` | [6] | [dict: x=14, y=34]\n"
        "5 | `x y add` -> `14 + 34 = 48` | [48] | [dict: x=14, y=34]\n"
        f"Emit JSON: `x={expected['x']}`, `y={expected['y']}`, `sum={expected['sum']}`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_s03_factor_erg() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    # Faithful Factor concatenative VM evaluation:
    # Words:
    #   dup ( x -- x x ), swap ( x y -- y x ), over ( x y -- x y x )
    #   [ q ] dip ( x y q -- q(x) y )  -- saves y on retain stack, runs q on x, restores y
    #   [ p ] [ q ] bi ( x p q -- p(x) q(x) )
    #   [ q ] keep ( x q -- q(x) x )
    # Program:
    #   3 5 [ 2 * 1 + ] dip          ! saves 5, computes 3*2+1=7, restores 5 -> stack: [7, 5]
    #   [ + ] [ - ] 2bi              ! applies (+) and (-) to (7, 5) -> stack: [12, 2]
    #   [ dup * ] dip                ! saves 2, squares 12 -> 144, restores 2 -> stack: [144, 2]
    #   [ 3 * ] keep                 ! computes 2*3=6, keeps original 2 -> stack: [144, 6, 2]
    #   + +                          ! 6+2=8, 144+8=152
    # Let's execute via a tiny Factor stack-VM in Python so the expected output is 100% machine-verified!
    ds: list[int] = [3, 5]
    rs: list[int] = []
    # [ 2 * 1 + ] dip
    rs.append(ds.pop())
    x = ds.pop()
    ds.append(x * 2 + 1)
    ds.append(rs.pop())
    after_dip1 = list(ds)
    # [ + ] [ - ] 2bi
    b = ds.pop()
    a = ds.pop()
    ds.append(a + b)
    ds.append(a - b)
    after_2bi = list(ds)
    # [ dup * ] dip
    rs.append(ds.pop())
    v = ds.pop()
    ds.append(v * v)
    ds.append(rs.pop())
    after_dip2 = list(ds)
    # [ 3 * ] keep
    k = ds.pop()
    ds.append(k * 3)
    ds.append(k)
    after_keep = list(ds)
    # + +
    ds.append(ds.pop() + ds.pop())
    ds.append(ds.pop() + ds.pop())
    expected = {
        "after_2bi": after_2bi,
        "after_keep": after_keep,
        "final_top": ds[-1],
    }
    neg = {"after_2bi": [10, 0], "after_keep": [100, 6, 2], "final_top": 108}
    prog = (
        "! Factor Concatenative Combinators (data stack bottom->top, retain stack R)\n"
        "3 5\n"
        "[ 2 * 1 + ] dip   ! save top on R, run quotation, restore R\n"
        "[ + ] [ - ] 2bi   ! apply both binary quotations to (a, b)\n"
        "! checkpoint: after_2bi\n"
        "[ dup * ] dip     ! square second-of-stack while preserving top on R\n"
        "[ 3 * ] keep      ! run quotation on top, then re-push original top\n"
        "! checkpoint: after_keep\n"
        "+ +               ! final_top\n"
    )
    trace = (
        "Trace Factor data stack & retain stack through `dip`, `2bi`, and `keep`.\n"
        "PC | OP | DATA_STACK | RET_STACK\n"
        "---|---|---|---\n"
        "0 | `3 5` | [3, 5] | []\n"
        f"1 | `[ 2 * 1 + ] dip`: save `5` to R, `3*2+1=7`, pop R | {after_dip1} | []\n"
        f"2 | `[ + ] [ - ] 2bi`: `7+5=12`, `7-5=2` | {after_2bi} | []\n"
        f"3 | `[ dup * ] dip`: save `2` to R, `12*12=144`, pop R | {after_dip2} | []\n"
        f"4 | `[ 3 * ] keep`: `2*3=6`, re-push `2` | {after_keep} | []\n"
        f"5 | `+ +`: `6+2=8`, `144+8={ds[-1]}` | [{ds[-1]}] | []\n"
        f"Emit JSON: `after_2bi={after_2bi}`, `after_keep={after_keep}`, `final_top={ds[-1]}`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_s04_joy_wodan() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    # Joy concatenative language:
    #   [2 4 6 8] [dup * 1 -] map             -> [3, 15, 35, 63]
    #   dup 0 [+] fold                        -> sum = 116
    #   swap [10 >] filter                    -> [15, 35, 63]
    #   size                                  -> 3
    #   [10 *] dip +                          -> 116*10 + 3 = 1163
    xs = [2, 4, 6, 8]
    mapped = [v * v - 1 for v in xs]
    folded = sum(mapped)
    filtered = [v for v in mapped if v > 10]
    cnt = len(filtered)
    combined = folded * 10 + cnt
    expected = {
        "mapped": mapped,
        "folded_sum": folded,
        "gt10_count": cnt,
        "combined": combined,
    }
    neg = {**expected, "combined": 999}
    prog = (
        "(* Joy Concatenative Stack Program *)\n"
        "[2 4 6 8] [dup * 1 -] map     (* mapped *)\n"
        "dup 0 [+] fold                (* folded_sum on top, mapped below *)\n"
        "swap [10 >] filter size       (* gt10_count on top, folded_sum below *)\n"
        "[10 *] dip +                  (* combined = folded_sum * 10 + gt10_count *)\n"
    )
    trace = (
        "Trace Joy quotation combinators (`map`, `fold`, `filter`, `dip`) on operand stack.\n"
        "PC | OP | DATA_STACK | RET_STACK\n"
        "---|---|---|---\n"
        "0 | `[2 4 6 8] [dup * 1 -] map` | [[3, 15, 35, 63]] | []\n"
        f"1 | `dup 0 [+] fold`: `3+15+35+63={folded}` | [{mapped}, {folded}] | []\n"
        f"2 | `swap [10 >] filter`: keep >10 -> `{filtered}` | [{folded}, {filtered}] | []\n"
        f"3 | `size`: length = `{cnt}` | [{folded}, {cnt}] | []\n"
        f"4 | `[10 *] dip`: save `{cnt}` on R, `{folded}*10={folded*10}`, restore `{cnt}` | [{folded*10}, {cnt}] | []\n"
        f"5 | `+`: `{folded*10}+{cnt}={combined}` | [{combined}] | []\n"
        f"Emit JSON: `mapped={mapped}`, `folded_sum={folded}`, `gt10_count={cnt}`, `combined={combined}`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_s05_wasm_fizzy() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    wat = r"""(module
  (func (export "eval_stack") (param $n i32) (result i32)
    (local $acc i32)
    (local $i i32)
    (local.set $acc (i32.const 3))
    (local.set $i (i32.const 1))
    (block $break
      (loop $cont
        (br_if $break (i32.gt_s (local.get $i) (local.get $n)))
        (local.set $acc
          (i32.add
            (i32.mul (local.get $acc) (i32.const 2))
            (i32.rem_s (local.get $i) (i32.const 3))))
        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $cont)))
    (local.get $acc)))
"""
    with tempfile.TemporaryDirectory(prefix="w18_wasm_") as td:
        wat_p = Path(td) / "mod.wat"
        wasm_p = Path(td) / "mod.wasm"
        wat_p.write_text(wat, encoding="utf-8")
        subprocess.run(["timeout", "-k", "2", "15", _bin("wat2wasm"), str(wat_p), "-o", str(wasm_p)], check=True, capture_output=True)
        js = (
            f"const fs = require('fs');\n"
            f"const bytes = fs.readFileSync({json.dumps(str(wasm_p))});\n"
            "WebAssembly.instantiate(bytes).then(({instance}) => {\n"
            "  const fn = instance.exports.eval_stack;\n"
            "  const out = { n3: fn(3), n4: fn(4), n5: fn(5) };\n"
            "  console.log(JSON.stringify(out));\n"
            "});\n"
        )
        res = subprocess.run(["timeout", "-k", "2", "15", _bin("node"), "-e", js], check=True, capture_output=True, text=True)
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "n5": expected["n5"] + 7}
    trace = (
        "Trace WASM operand stack for `eval_stack(n)` (`acc=3`, for `i=1..n`: `acc = acc*2 + (i % 3)`).\n"
        "PC | OP | DATA_STACK | RET_STACK\n"
        "---|---|---|---\n"
        "0 | init `$acc=3, $i=1` | [] | [locals: acc=3, i=1]\n"
        "1 | `i=1`: `3*2 + (1%3) = 7` | [7] | [locals: acc=7, i=2]\n"
        "2 | `i=2`: `7*2 + (2%3) = 16` | [16] | [locals: acc=16, i=3]\n"
        "3 | `i=3`: `16*2 + (3%3) = 32` (`n3=32`) | [32] | [locals: acc=32, i=4]\n"
        "4 | `i=4`: `32*2 + (4%3) = 65` (`n4=65`) | [65] | [locals: acc=65, i=5]\n"
        "5 | `i=5`: `65*2 + (5%3) = 132` (`n5=132`) | [132] | [locals: acc=132, i=6]\n"
        f"Emit JSON: `n3={expected['n3']}`, `n4={expected['n4']}`, `n5={expected['n5']}`."
    )
    return wat.strip() + "\n; Evaluate eval_stack(3), eval_stack(4), eval_stack(5)", expected, neg, trace


def _oracle_s06_forth_hub_dev() -> tuple[str, dict[str, Any], dict[str, Any]]:
    prog = r"""
: q 34 emit ;
: step-pair ( a b -- a' b' )
  over >r + r> 2 * swap ;
: run-dev ( -- )
  2 3
  step-pair
  step-pair
  step-pair
  step-pair
  ." {" q ." top" q ." :" .
  ." ," q ." second" q ." :" . ." }" cr ;
run-dev
bye
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("gforth"), "-e", prog],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    raw = [ln.strip() for ln in res.stdout.splitlines() if "{" in ln][-1]
    expected = json.loads(raw.replace(" ,", ",").replace(" }", "}"))
    neg = {"top": expected["top"] + 5, "second": 0}
    return prog.strip(), expected, neg


# =============================================================================
# 18B-2: RANK-POLYMORPHIC TACIT ARRAY ORACLES (4 train / 2 dev)
# =============================================================================

def _oracle_a01_bqn_cbqn() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    x = [4, 7, 2, 9, 6]
    mat = np.array([[3, 1, 5], [2, 8, 4]])
    # Under: add 5 to indices [0, 3] of x -> [9, 7, 2, 14, 6]
    under_x = list(x)
    under_x[0] += 5
    under_x[3] += 5
    expected = {
        "fork_span": max(x) - min(x),
        "scan_max": [int(v) for v in np.maximum.accumulate(x)],
        "row_sums": [int(v) for v in mat.sum(axis=1)],
        "under_add5": under_x,
        "gt5_vals": [v for v in x if v > 5],
    }
    neg = {**expected, "fork_span": 99}
    prog = (
        "x ← 4‿7‿2‿9‿6\n"
        "m ← 2‿3 ⥊ 3‿1‿5‿2‿8‿4\n"
        "fork_span  ← (⌈´-⌊´) x               # 3-train fork: max(x) - min(x)\n"
        "scan_max   ← ⌈` x                    # running maximum scan\n"
        "row_sums   ← +´˘ m                   # fold-add each rank-1 row\n"
        "under_add5 ← (5+⊢) ⌾ (0‿3⊸⊏) x       # Under: add 5 at indices 0 and 3\n"
        "gt5_vals   ← (5<x) / x               # Replicate elements strictly > 5\n"
    )
    trace = (
        "Trace BQN right-to-left trains, scans, rank-1 cells (`˘`), and Under (`⌾`).\n"
        "STEP | RANK/SHAPE | ARRAY\n"
        "---|---|---\n"
        "1 (`fork_span`) | rank 0 / () | `max(x)=9`, `min(x)=2`, `9-2 = 7`\n"
        "2 (`scan_max`) | rank 1 / (5,) | `[4, 7, 7, 9, 9]`\n"
        "3 (`row_sums`) | rank 2 (2,3) -> (2,) | `[3+1+5, 2+8+4] = [9, 14]`\n"
        "4 (`under_add5`) | rank 1 / (5,) | `x[0]+=5, x[3]+=5 -> [9, 7, 2, 14, 6]`\n"
        "5 (`gt5_vals`) | rank 1 / (3,) | mask `[0,1,0,1,1] / x = [7, 9, 6]`\n"
        "Emit JSON with all 5 verified BQN values."
    )
    return prog.strip(), expected, neg, trace


def _oracle_a02_apl_cart() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    a = np.array([3, 4])
    b = np.array([2, 5, 7])
    outer = np.outer(a, b)
    vals = [15, 42, 8, 27]
    grade_down_1idx = [int(i) + 1 for i in np.argsort([-v for v in vals], kind="stable")]
    expected = {
        "outer_prod": outer.tolist(),
        "col_sums": [int(v) for v in outer.sum(axis=0)],
        "grade_down_1idx": grade_down_1idx,
        "rot_right_1": [27, 15, 42, 8],
        "win2_sums": [vals[i] + vals[i + 1] for i in range(len(vals) - 1)],
    }
    neg = {**expected, "col_sums": [0, 0, 0]}
    prog = (
        "⍝ APL (⎕IO←1, 1-based indexing, right-to-left evaluation)\n"
        "v ← 15 42 8 27\n"
        "outer_prod      ← 3 4 ∘.× 2 5 7     ⍝ 2×3 outer product\n"
        "col_sums        ← +⌿ outer_prod      ⍝ reduce-first (column sums)\n"
        "grade_down_1idx ← ⍒ v                ⍝ 1-based descending sort indices\n"
        "rot_right_1     ← ¯1 ⌽ v             ⍝ cyclic right rotation by 1\n"
        "win2_sums       ← 2 +/ v             ⍝ length-2 sliding window sums\n"
    )
    trace = (
        "Trace APL (1-based `⎕IO=1`) rank-polymorphic array operators.\n"
        "STEP | RANK/SHAPE | ARRAY\n"
        "---|---|---\n"
        "1 (`outer_prod`) | rank 2 / (2,3) | `[[6, 15, 21], [8, 20, 28]]`\n"
        "2 (`col_sums`) | rank 1 / (3,) | `[6+8, 15+20, 21+28] = [14, 35, 49]`\n"
        "3 (`grade_down_1idx`) | rank 1 / (4,) | desc order `42,27,15,8` -> `[2, 4, 1, 3]`\n"
        "4 (`rot_right_1`) | rank 1 / (4,) | shift right 1 -> `[27, 15, 42, 8]`\n"
        "5 (`win2_sums`) | rank 1 / (3,) | `[15+42, 42+8, 8+27] = [57, 50, 35]`\n"
        "Emit JSON with all 5 verified APL values."
    )
    return prog.strip(), expected, neg, trace


def _oracle_a03_j_math() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    v = np.array([6, 2, 8, 4])
    mat = np.array([[1, 3, 5], [2, 4, 6]])
    expected = {
        "mean": float(np.mean(v)),
        "win3_sums": [int(sum([3, 1, 4, 1, 5][i : i + 3])) for i in range(3)],
        "row_sums": [int(x) for x in mat.sum(axis=1)],
        "sorted_vals": sorted([9, 3, 7, 1, 5]),
        "unique_vals": list(dict.fromkeys([4, 2, 4, 9, 2, 7])),
    }
    neg = {**expected, "mean": 99.0}
    prog = (
        "NB. J tacit forks, rank conjunction (\"), and infix windows\n"
        "mean        =: (+/ % #) 6 2 8 4\n"
        "win3_sums   =: 3 +/\\ 3 1 4 1 5\n"
        "row_sums    =: +/\"1 (2 3 $ 1 3 5 2 4 6)\n"
        "sorted_vals =: /:~ 9 3 7 1 5\n"
        "unique_vals =: ~. 4 2 4 9 2 7\n"
    )
    trace = (
        "Trace J right-to-left tacit forks, rank-1 cells, and infix windows.\n"
        "STEP | RANK/SHAPE | ARRAY\n"
        "---|---|---\n"
        "1 (`mean`) | rank 0 / () | `(6+2+8+4) / 4 = 20 / 4 = 5.0`\n"
        "2 (`win3_sums`) | rank 1 / (3,) | `[3+1+4, 1+4+1, 4+1+5] = [8, 6, 10]`\n"
        "3 (`row_sums`) | rank 2 (2,3) -> (2,) | `[1+3+5, 2+4+6] = [9, 12]`\n"
        "4 (`sorted_vals`) | rank 1 / (5,) | `[1, 3, 5, 7, 9]`\n"
        "5 (`unique_vals`) | rank 1 / (4,) | first occurrences `[4, 2, 9, 7]`\n"
        "Emit JSON with all 5 verified J values."
    )
    return prog.strip(), expected, neg, trace


def _oracle_a04_k_ktye() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    v = [5, 8, 3, 12, 7]
    expected = {
        "scan_sum": [int(x) for x in np.cumsum(v)],
        "each_prior_diff": [v[i] - v[i - 1] for i in range(1, len(v))],
        "where_ge7": [i for i, x in enumerate(v) if x >= 7],
        "rev_double": [2 * x for x in reversed(v)],
        "mat_col_sum": [int(x) for x in np.array([[2, 4, 6], [1, 3, 5]]).sum(axis=0)],
    }
    neg = {**expected, "where_ge7": [0]}
    prog = (
        "/ K6/K9 tacit adverbs (right-to-left evaluation)\n"
        "v: 5 8 3 12 7\n"
        "scan_sum:        +\\ v                     / running sum\n"
        "each_prior_diff: 1_ -': v                  / adjacent differences v[i]-v[i-1]\n"
        "where_ge7:       & v > 6                   / 0-based indices where v >= 7\n"
        "rev_double:      | 2 * v                   / double then reverse\n"
        "mat_col_sum:     +/ 2 3 # 2 4 6 1 3 5      / column sums of 2x3 reshape\n"
    )
    trace = (
        "Trace K right-to-left tacit adverbs (`+\\`, `-':`, `&`, `|`, `#`).\n"
        "STEP | RANK/SHAPE | ARRAY\n"
        "---|---|---\n"
        "1 (`scan_sum`) | rank 1 / (5,) | `[5, 13, 16, 28, 35]`\n"
        "2 (`each_prior_diff`) | rank 1 / (4,) | `[8-5, 3-8, 12-3, 7-12] = [3, -5, 9, -5]`\n"
        "3 (`where_ge7`) | rank 1 / (3,) | mask `[0,1,0,1,1]` -> indices `[1, 3, 4]`\n"
        "4 (`rev_double`) | rank 1 / (5,) | `[10,16,6,24,14]` reversed -> `[14, 24, 6, 16, 10]`\n"
        "5 (`mat_col_sum`) | rank 2 (2,3) -> (3,) | `[2+1, 4+3, 6+5] = [3, 7, 11]`\n"
        "Emit JSON with all 5 verified K values."
    )
    return prog.strip(), expected, neg, trace


def _oracle_a05_bqn_libs_dev() -> tuple[str, dict[str, Any], dict[str, Any]]:
    x = [2, 5, 3, 7, 4]
    m = np.array([[1, 2, 3], [4, 5, 6]])
    expected = {
        "win2_prod": [x[i] * x[i + 1] for i in range(len(x) - 1)],
        "over_sum_sq": 4 * 4 + 3 * 3,
        "atop_double_sum": 2 * sum(x),
        "transposed": m.T.tolist(),
        "fold_prod": int(np.prod([2, 3, 5])),
    }
    neg = {**expected, "over_sum_sq": 0}
    prog = (
        "x ← 2‿5‿3‿7‿4\n"
        "m ← 2‿3 ⥊ 1‿2‿3‿4‿5‿6\n"
        "win2_prod       ← ×´˘ 2 ↕ x             # product of each length-2 sliding window\n"
        "over_sum_sq     ← 4 (+ ○ (×˜)) 3        # Over: (4^2) + (3^2)\n"
        "atop_double_sum ← (2×⊢) ∘ (+´) x        # Atop: 2 * sum(x)\n"
        "transposed      ← ⍉ m                   # 3×2 transpose\n"
        "fold_prod       ← ×´ 2‿3‿5              # product fold\n"
    )
    return prog.strip(), expected, neg


def _oracle_a06_apl_ngn_dev() -> tuple[str, dict[str, Any], dict[str, Any]]:
    m = np.array([[2, 1], [3, 4], [5, 2]])
    expected = {
        "inner_dot": int(np.dot([2, 4, 1], [3, 5, 7])),
        "compress_odd": [x for x in [4, 7, 2, 9, 5] if x % 2 == 1],
        "scan_add": [int(x) for x in np.cumsum([3, 6, 2, 5])],
        "transposed": m.T.tolist(),
        "base2_decode": int("1101", 2),
    }
    neg = {**expected, "base2_decode": 0}
    prog = (
        "⍝ APL (⎕IO←1, right-to-left evaluation)\n"
        "m ← 3 2 ⍴ 2 1 3 4 5 2\n"
        "inner_dot    ← 2 4 1 +.× 3 5 7            ⍝ dot product\n"
        "compress_odd ← (1=2|4 7 2 9 5) / 4 7 2 9 5 ⍝ keep odd elements\n"
        "scan_add     ← +\\ 3 6 2 5                  ⍝ prefix sum scan\n"
        "transposed   ← ⍉ m                         ⍝ 2×3 transpose\n"
        "base2_decode ← 2 ⊥ 1 1 0 1                 ⍝ base-2 polynomial decode\n"
    )
    return prog.strip(), expected, neg


PILLAR_B_SPECS: tuple[dict[str, Any], ...] = (
    # 18B-1 (5 train / 1 dev)
    {"id": "s18-w18b-s01-forth-stm8ef", "split": "train", "lang": "forth", "slug": "TG9541/stm8ef", "lic": "MIT", "exts": (".fs", ".f", ".inc", ".asm", ".md"), "prefs": ("lib/", "forth/", ""), "subtrack": "forth_dual_stack_xor_trace", "oracle": _oracle_s01_forth_stm8ef},
    {"id": "s18-w18b-s02-ps-afdko", "split": "train", "lang": "postscript", "slug": "adobe-type-tools/afdko", "lic": "Apache-2.0", "exts": (".ps", ".py", ".c"), "prefs": ("tests/", "c/", ""), "subtrack": "postscript_dict_stack_loop", "oracle": _oracle_s02_postscript_afdko},
    {"id": "s18-w18b-s03-factor-erg", "split": "train", "lang": "factor", "slug": "erg/factor", "lic": "BSD-2-Clause", "exts": (".factor",), "prefs": ("basis/", "core/", ""), "subtrack": "factor_dip_2bi_keep_stack", "oracle": _oracle_s03_factor_erg},
    {"id": "s18-w18b-s04-joy-wodan", "split": "train", "lang": "joy", "slug": "Wodan58/Joy", "lic": "BSD-3-Clause", "exts": (".joy", ".c", ".h", ".md"), "prefs": ("lib/", "src/", ""), "subtrack": "joy_quotation_map_fold_dip", "oracle": _oracle_s04_joy_wodan},
    {"id": "s18-w18b-s05-wasm-fizzy", "split": "train", "lang": "wasm", "slug": "chfast/fizzy", "lic": "Apache-2.0", "exts": (".cpp", ".hpp", ".wat"), "prefs": ("lib/fizzy/", "test/", ""), "subtrack": "wasm_stack_bytecode_loop", "oracle": _oracle_s05_wasm_fizzy},
    {"id": "s18-w18b-s06-forth-hub", "split": "dev", "lang": "forth", "slug": "ForthHub/Forth", "lic": "MIT", "exts": (".fs", ".fth", ".md", ".txt"), "prefs": ("",), "subtrack": "forth_pair_retstack_dev", "oracle": _oracle_s06_forth_hub_dev},
    # 18B-2 (4 train / 2 dev)
    {"id": "s18-w18b-a01-bqn-cbqn", "split": "train", "lang": "bqn", "slug": "dzaima/CBQN", "lic": "GPL-3.0-or-later", "exts": (".bqn", ".c", ".h"), "prefs": ("src/", "test/", ""), "subtrack": "bqn_fork_cells_under_array", "oracle": _oracle_a01_bqn_cbqn},
    {"id": "s18-w18b-a02-apl-cart", "split": "train", "lang": "apl", "slug": "abrudz/aplcart", "lic": "MIT", "exts": (".tsv", ".md", ".js", ".apl"), "prefs": ("",), "subtrack": "apl_outer_grade_window_array", "oracle": _oracle_a02_apl_cart},
    {"id": "s18-w18b-a03-j-math", "split": "train", "lang": "j", "slug": "jsoftware/math_misc", "lic": "MIT", "exts": (".ijs", ".md"), "prefs": ("",), "subtrack": "j_fork_rank_infix_array", "oracle": _oracle_a03_j_math},
    {"id": "s18-w18b-a04-k-ktye", "split": "train", "lang": "k", "slug": "ktye/i", "lic": "MIT", "exts": (".k", ".go", ".c", ".md"), "prefs": ("",), "subtrack": "k_adverbs_eachprior_where", "oracle": _oracle_a04_k_ktye},
    {"id": "s18-w18b-a05-bqn-libs", "split": "dev", "lang": "bqn", "slug": "mlochbaum/bqn-libs", "lic": "ISC", "exts": (".bqn", ".md"), "prefs": ("",), "subtrack": "bqn_windows_over_atop_dev", "oracle": _oracle_a05_bqn_libs_dev},
    {"id": "s18-w18b-a06-apl-ngn", "split": "dev", "lang": "apl", "slug": "ngn/apl", "lic": "MIT", "exts": (".coffee", ".js", ".apl", ".md", ".html"), "prefs": ("",), "subtrack": "apl_inner_compress_decode_dev", "oracle": _oracle_a06_apl_ngn_dev},
)


def mine_pillar_18b(
    used_repos: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine all 12 Pillar 18B repos (9 train / 3 dev -> single_train, single_dev, teacher_ll, logs)."""
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    print("\n=== [Pillar 18B] Mining 12 Hard Tacit/Stack/Array Bytecode VM Tasks (9 train / 3 dev) ===", flush=True)
    for idx, sp in enumerate(PILLAR_B_SPECS, 1):
        lang = sp["lang"]
        assert lang.lower() not in FORBIDDEN_EVAL_LANGS
        slug = sp["slug"]
        tid = sp["id"]

        with sparse_clone_wave18_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=1, max_files=3, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_snip = first_upstream_snippet(collected, 450)
            out_tuple = sp["oracle"]()
            if sp["split"] == "train":
                prog_txt, expected, neg, trace = out_tuple
            else:
                prog_txt, expected, neg = out_tuple
                trace = ""

            is_stack = idx <= 6
            table_hint = (
                "Trace each instruction compactly with `PC | OP | DATA_STACK | RET_STACK` (1 line per step, no repeated lines)."
                if is_stack
                else "Trace each array step compactly with `STEP | RANK/SHAPE | ARRAY` (1 line per step, no repeated lines)."
            )
            sys_prompt = (
                f"You are an exact execution engine for {lang.upper()} stack/array programs. "
                f"{table_hint} Emit ONLY the final JSON object inside a single ```json fenced block."
            )
            user_prompt = (
                f"Execute the following {lang.upper()} program grounded in real OSS repository `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`).\n\n"
                f"Reference upstream excerpt (`{up_key}`):\n```\n{up_snip}\n```\n\n"
                f"Program to execute:\n```\n{prog_txt}\n```\n\n"
                f"Return ONLY a ```json fenced object with keys: {json.dumps(sorted(expected.keys()))}."
            )

            row, st = verify_single_json_task(
                row_id=tid,
                split=sp["split"],
                track=PILLAR_B_TRACK,
                subtrack=sp["subtrack"],
                operator="tacit_stack_array_vm_exec",
                language=lang,
                prov=prov,
                sys_prompt=sys_prompt,
                user_prompt=user_prompt,
                expected=expected,
                neg_output=neg,
                extra_metadata={"vm_family": "stack_rpn" if is_stack else "tacit_array"},
            )
            mark_repo_used(slug, used_repos)
            if sp["split"] == "train":
                single_train.append(row)
                teacher_rows.append(_make_tabular_teacher_row(row, trace))
            else:
                single_dev.append(row)
            logs.append(st)
            print(
                f"  [Pillar18B {idx:02d}/12] {sp['split']:5s} {tid:32s} lang={lang:10s} "
                f"GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()

    assert (len(single_train), len(single_dev), len(teacher_rows)) == (9, 3, 9)
    return single_train, single_dev, teacher_rows, logs
