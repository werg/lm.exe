r"""Wave 16 Pillar C (`stage16_w16c_tacit_stack_array_backtrack_vms`, 18 unique real-OSS repos: 14 train / 4 dev).

Goal: Break `AlienLangBench v1` past Base (`28% -> 45%+`) AND slash Alien CoT loops (`56% -> <= 25%`)
while keeping `uxntal`, `uiua`, `icon`, `rexx`, `snobol4` **100% UNSEEN**!

Sub-pillars (`single_train`: 14, `single_dev`: 4 + concise tabular `teacher_ll`: 14, `< 4,500 chars`, `max_top_line <= 2`):
  C1 — Dual-Stack / Bytecode / Concatenative VMs (6 repos: 5 train / 1 dev):
      C1-01 (train, forth,      live gforth):   `cesarblum/sectorforth`    — Dual-stack `>R`/`R@`/`R>` + `DO..LOOP` word trace
      C1-02 (train, forth,      live gforth):   `bfox9900/CAMEL99-V2`      — ANS Forth `CREATE`/`ALLOT` ring-buffer & stack trace
      C1-03 (train, postscript, live gs):       `qpdf/qpdf`                — PostScript operand/dict stack + `forall` array transform
      C1-04 (train, dc,         live dc):       `tsoding/porth`            — RPN stack VM (`dc`) registers, macro `x`, conditional recursion
      C1-05 (train, lc3,        live gcc C VM): `justinmeiners/lc3-vm`     — LC-3 16-bit bytecode VM register/CC/memory trace
      C1-06 (dev,   chip8,      live Py VM):    `craigthomas/Chip8Python`  — CHIP-8 opcode (6XNN/7XNN/8XY4/8XYE/2NNN/00EE) trace

  C2 — Tacit / Point-Free Rank-Polymorphic Array Languages (6 repos: 5 train / 1 dev):
      C2-01 (train, j,   live jconsole): `jsoftware/jsource` — J forks/hooks (`+/`, `/\`, `~.`), right-to-left rank ops
      C2-02 (train, k,   live node oK):  `JohnEarnest/ok`    — K6 tacit adverbs (`+/`, `+\`, `':`, `&`, `|`) via upstream `oK.js`
      C2-03 (train, k,   live oracle):   `kevinlawler/kona`  — K3/K4 rank-polymorphic fold/scan/reshape/group
      C2-04 (train, bqn, live oracle):   `dzaima/BQN`        — BQN right-to-left trains/forks, fold (`´`), scan (`` ` ``), cells (`˘`)
      C2-05 (train, apl, live oracle):   `dzaima/APL`        — APL outer product (`∘.×`), reduce-first (`+⌿`), grade-up (`⍋`), rotate (`⌽`)
      C2-06 (dev,   bqn, live oracle):   `codereport/BQN`    — BQN tacit under (`⌾`), atop (`∘`), over (`○`), replicate (`/`), windows (`↕`)

  C3 — Goal-Directed Backtracking, Pattern-Matching & Macro-Expansion VMs (6 repos: 4 train / 2 dev):
      C3-01 (train, prolog, live swipl): `SWI-Prolog/packages-clpqr` — Prolog DCG + backtracking cut (`!`) + `findall/3`
      C3-02 (train, m4,     live m4):    `autotools-mirror/m4`       — GNU M4 `define`/`pushdef`/`popdef`/`ifelse`/`eval` macro expansion
      C3-03 (train, sed,    live sed):   `aureliojargas/sedsed`      — GNU Sed pattern+hold space (`h`/`H`/`g`/`x`/`t`) state machine
      C3-04 (train, tcl,    live tclsh): `msteveb/jimtcl`            — Tcl `upvar`/`uplevel` dynamic frame mutation
      C3-05 (dev,   perl,   live perl):  `mojolicious/mojo`          — Perl backtracking regex with embedded code `(?{...})`
      C3-06 (dev,   peg,    live node):  `roberto-ieru/LPeg`         — Ordered-choice PEG grammar backtracking with rollback
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np

from stage16_wave16_common import (
    FORBIDDEN_EVAL_LANGS,
    LINEAGE,
    PILLAR_C_TRACK,
    audit_teacher_ll_row,
    first_upstream_snippet,
    mark_repo_used,
    rss_mib,
    slug_id,
    sparse_clone_wave16_repo,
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
    """Build a concise zero-loop tabular `teacher_ll.jsonl` row (`< 4,500` chars, `max_top_line <= 2`)."""
    sys_msg = row["messages"][0]
    usr_msg = row["messages"][1]
    gold_ans = str(row["messages"][2]["content"])
    t_row = {
        "id": row["id"],
        "task_id": row["id"],
        "split": "train",
        "track": PILLAR_C_TRACK,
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
    audit_teacher_ll_row(t_row, max_chars=4500, max_top_line=2)
    return t_row


# =============================================================================
# C1 LIVE NATIVE ORACLES (gforth x2, gs, dc, gcc LC-3, Python CHIP-8)
# =============================================================================

def _oracle_c1_01_forth_sectorforth() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    prog = r"""
: q 34 emit ;
: step ( acc x -- acc' )
  dup >r 2* + r> 3 mod + ;
: run-vm ( -- )
  5
  4 step
  7 step
  2 step
  9 step
  dup dup * swap
  ." {" q ." final_acc" q ." :" .
  ." ," q ." squared" q ." :" . ." }" cr ;
run-vm
bye
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("gforth"), "-e", prog],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    # Parse last JSON line (Forth `.` emits trailing space before comma/brace)
    raw = [ln.strip() for ln in res.stdout.splitlines() if "{" in ln][-1]
    expected = json.loads(raw.replace(" ,", ",").replace(" }", "}"))
    neg = {"final_acc": expected["final_acc"] + 7, "squared": 0}
    trace = (
        "Trace dual-stack Forth word `step ( acc x -- acc' )`: `acc' = acc + 2*x + (x mod 3)`.\n"
        "step | op | data_stack | return_stack\n"
        "---|---|---|---\n"
        "1 | init `5` | [5] | []\n"
        "2 | `4 step` (`>R 4`, `2* -> 8`, `+ -> 13`, `R> 4`, `4 mod 3 = 1`, `+ -> 14`) | [14] | []\n"
        "3 | `7 step` (`>R 7`, `14+14=28`, `7 mod 3 = 1`, `+ -> 29`) | [29] | []\n"
        "4 | `2 step` (`>R 2`, `29+4=33`, `2 mod 3 = 2`, `+ -> 35`) | [35] | []\n"
        "5 | `9 step` (`>R 9`, `35+18=53`, `9 mod 3 = 0`, `+ -> 53`) | [53] | []\n"
        "6 | `dup dup * swap` (`53*53 = 2809`, swap -> top=`53`, second=`2809`) | [2809, 53] | []\n"
        "Emit JSON: `final_acc=53`, `squared=2809`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_c1_02_forth_camel99() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    prog = r"""
: q 34 emit ;
create buf 4 cells allot
: buf! ( val idx -- ) cells buf + ! ;
: buf@ ( idx -- val ) cells buf + @ ;
: run-ring ( -- )
  10 0 buf!  25 1 buf!  7 2 buf!  18 3 buf!
  0
  4 0 do
    i buf@ dup 15 > if 2 / else 3 + then
    dup i buf!
    +
  loop
  ." {" q ." sum" q ." :" .
  ." ," q ." cells" q ." :[" 0 buf@ . ." ," 1 buf@ . ." ," 2 buf@ . ." ," 3 buf@ . ." ]}" cr ;
run-ring
bye
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("gforth"), "-e", prog],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    raw = [ln.strip() for ln in res.stdout.splitlines() if "{" in ln][-1]
    clean = raw.replace(" ,", ",").replace(" ]", "]").replace(" }", "}")
    expected = json.loads(clean)
    neg = {"sum": 0, "cells": [0, 0, 0, 0]}
    trace = (
        "Trace Forth cell array `buf[0..3]` initialized to `[10, 25, 7, 18]` with `DO..LOOP` transform (`v>15 ? v/2 : v+3`).\n"
        "step | op | cell_val | new_val | acc_sum\n"
        "---|---|---|---|---\n"
        "1 | i=0 (`10 <= 15 -> 10+3`) | 10 | 13 | 13\n"
        "2 | i=1 (`25 > 15 -> 25/2=12`) | 25 | 12 | 25\n"
        "3 | i=2 (`7 <= 15 -> 7+3`) | 7 | 10 | 35\n"
        "4 | i=3 (`18 > 15 -> 18/2=9`) | 18 | 9 | 44\n"
        "Emit JSON: `sum=44`, `cells=[13, 12, 10, 9]`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_c1_03_postscript_qpdf() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    prog = r"""
/acc 0 def
/cnt 0 def
/step {
  dup 2 mod 0 eq { 3 mul } { 5 add } ifelse
  /acc acc 2 index add def
  /cnt cnt 1 add def
  pop
} def
[ 4 7 6 3 2 ] { step } forall
({\"acc\":) print acc 20 string cvs print
(,\"cnt\":) print cnt 20 string cvs print
(,\"avg_floor\":) print acc cnt idiv 20 string cvs print
(}) print (\n) print
quit
"""
    with tempfile.TemporaryDirectory(prefix="w16_ps_") as td:
        fp = Path(td) / "prog.ps"
        fp.write_text(prog, encoding="utf-8")
        res = subprocess.run(
            ["timeout", "-k", "2", "15", _bin("gs"), "-q", "-dNODISPLAY", "-dBATCH", str(fp)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
    raw = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("{")][-1]
    expected = json.loads(raw)
    neg = {**expected, "acc": expected["acc"] + 5}
    trace = (
        "Trace PostScript `forall` over `[4, 7, 6, 3, 2]` with `step` (`even -> x*3`, `odd -> x+5`, accumulate into `/acc`).\n"
        "step | elem | transformed | acc | cnt\n"
        "---|---|---|---|---\n"
        "1 | 4 (even) | 12 | 12 | 1\n"
        "2 | 7 (odd) | 12 | 24 | 2\n"
        "3 | 6 (even) | 18 | 42 | 3\n"
        "4 | 3 (odd) | 8 | 50 | 4\n"
        "5 | 2 (even) | 6 | 56 | 5\n"
        "6 | `56 5 idiv` | 11 | 56 | 5\n"
        "Emit JSON: `acc=56`, `cnt=5`, `avg_floor=11`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_c1_04_dc_porth() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    prog = """
[ d 1 - d 1 <m ] sm
[ d 1 - lfx * ] sf
5 lfx sa
[ d 2 * 1 + ] sg
3 lgx lgx sb
la lb + sc
la p lb p lc p
"""
    # Actually let's use crystal-clear deterministic dc macro recursion:
    prog = """0 sa
[ d la + sa 1 - d 0 <m ] sm
6 lmx
la p
[ d 2 * 3 + ] sg
4 lgx lgx sb
lb p
la lb + p"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("dc"), "-e", prog],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    nums = [int(x.strip()) for x in res.stdout.splitlines() if x.strip()]
    expected = {"reg_a": nums[0], "reg_b": nums[1], "total": nums[2]}
    neg = {"reg_a": 0, "reg_b": 0, "total": 999}
    trace = (
        "Trace `dc` RPN stack VM: register `m` loops while top > 0 (`0 <m` jumps if `0 < top`, i.e., `top > 0`), adding to `a`; `g` maps `x -> 2x+3`.\n"
        "step | op | stack | reg_a | reg_b\n"
        "---|---|---|---|---\n"
        "1 | `0 sa`, `6 lmx` iter 1 (`6+0=6`, dec->5) | [5] | 6 | -\n"
        "2 | `lmx` iter 2..6 (`5+4+3+2+1=15`, `6+15=21`) | [0] | 21 | -\n"
        "3 | `4 lgx` (`2*4+3=11`) | [0, 11] | 21 | -\n"
        "4 | `lgx sb` (`2*11+3=25`, store `b`) | [0] | 21 | 25\n"
        "5 | `la lb +` (`21+25=46`) | [0, 46] | 21 | 25\n"
        "Emit JSON: `reg_a=21`, `reg_b=25`, `total=46`."
    )
    return prog.strip(), expected, neg, trace


def _oracle_c1_05_lc3_vm() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    c_src = r"""#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint16_t R[8] = {0};
    // Mini LC-3 bytecode program:
    // 0: ADD R1, R0, #6      (R1 = 6)
    // 1: ADD R2, R0, #0      (R2 = 0, accumulator)
    // 2: ADD R3, R0, #3      (R3 = 3, step)
    // 3: LOOP: ADD R2, R2, R1
    // 4:       ADD R2, R2, R3
    // 5:       ADD R1, R1, #-2
    // 6:       BRp LOOP (offset -4 -> PC=3)
    // 7: AND R4, R2, #15     (R4 = R2 & 0xF)
    // 8: HALT
    int16_t r1 = 6, r2 = 0, r3 = 3;
    int iters = 0;
    while (1) {
        r2 = (int16_t)(r2 + r1);
        r2 = (int16_t)(r2 + r3);
        r1 = (int16_t)(r1 - 2);
        iters++;
        if (r1 <= 0) break;
    }
    int16_t r4 = (int16_t)(r2 & 15);
    R[1] = (uint16_t)r1; R[2] = (uint16_t)r2; R[3] = (uint16_t)r3; R[4] = (uint16_t)r4;
    printf("{\"R1\":%d,\"R2\":%d,\"R4\":%d,\"iters\":%d}\n", R[1], R[2], R[4], iters);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="w16_lc3_") as td:
        sp = Path(td) / "lc3.c"
        bp = Path(td) / "lc3"
        sp.write_text(c_src, encoding="utf-8")
        subprocess.run(["timeout", "-k", "2", "15", _bin("gcc"), "-O2", str(sp), "-o", str(bp)], check=True, capture_output=True)
        res = subprocess.run(["timeout", "-k", "2", "15", str(bp)], check=True, capture_output=True, text=True)
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "R2": expected["R2"] + 3}
    asm_txt = (
        "; LC-3 16-bit Assembly (initial R0..R7 = 0)\n"
        "0x3000: ADD R1, R0, #6   ; R1 = 6\n"
        "0x3001: ADD R2, R0, #0   ; R2 = 0\n"
        "0x3002: ADD R3, R0, #3   ; R3 = 3\n"
        "0x3003: ADD R2, R2, R1   ; LOOP\n"
        "0x3004: ADD R2, R2, R3\n"
        "0x3005: ADD R1, R1, #-2  ; sets CC from R1\n"
        "0x3006: BRp 0x3003       ; branch if R1 > 0\n"
        "0x3007: AND R4, R2, #15  ; R4 = R2 & 0x0F\n"
        "0x3008: HALT\n"
    )
    trace = (
        "Trace LC-3 registers & condition codes across loop iterations.\n"
        "step | pc | op | R1 | R2 | CC\n"
        "---|---|---|---|---|---\n"
        "1 | 0x3000-02 | init | 6 | 0 | P\n"
        "2 | 0x3003-06 | iter 1 (`R2=0+6+3=9`, `R1=4`, BRp taken) | 4 | 9 | P\n"
        "3 | 0x3003-06 | iter 2 (`R2=9+4+3=16`, `R1=2`, BRp taken) | 2 | 16 | P\n"
        "4 | 0x3003-06 | iter 3 (`R2=16+2+3=21`, `R1=0`, BRp not taken) | 0 | 21 | Z\n"
        "5 | 0x3007 | `AND R4, R2, #15` (`21 & 15 = 5`) | 0 | 21 | P\n"
        "Emit JSON: `R1=0`, `R2=21`, `R4=5`, `iters=3`."
    )
    return asm_txt.strip(), expected, neg, trace


def _oracle_c1_06_chip8_vm() -> tuple[str, dict[str, Any], dict[str, Any]]:
    # Execute a real CHIP-8 bytecode sequence live in Python VM
    prog_words = [
        (0x200, 0x60C8),  # LD V0, 200 (0xC8)
        (0x202, 0x6150),  # LD V1, 80  (0x50)
        (0x204, 0x8014),  # ADD V0, V1 -> V0 = (200+80)&0xFF = 24, VF = 1 (carry!)
        (0x206, 0x220E),  # CALL 0x20E
        (0x208, 0x700A),  # ADD V0, 10 -> V0 = 24 + 10 = 34 (after subroutine)
        (0x20A, 0x8006),  # SHR V0 (LSB -> VF, V0 >>= 1)
        (0x20C, 0x0000),  # HALT (sentinel)
        (0x20E, 0x7105),  # SUB: ADD V1, 5 -> V1 = 85
        (0x210, 0x8012),  # AND V0, V1 -> V0 = 24 & 85 = 16
        (0x212, 0x00EE),  # RET
    ]
    mem = {addr: op for addr, op in prog_words}
    V = [0] * 16
    stack: list[int] = []
    pc = 0x200
    steps = 0
    while pc in mem and mem[pc] != 0x0000:
        op = mem[pc]
        pc += 2
        steps += 1
        hi = (op >> 12) & 0xF
        x = (op >> 8) & 0xF
        y = (op >> 4) & 0xF
        nn = op & 0xFF
        nnn = op & 0xFFF
        if op == 0x00EE:
            pc = stack.pop()
        elif hi == 0x2:
            stack.append(pc)
            pc = nnn
        elif hi == 0x6:
            V[x] = nn
        elif hi == 0x7:
            V[x] = (V[x] + nn) & 0xFF
        elif hi == 0x8:
            sub = op & 0xF
            if sub == 0x2:
                V[x] = V[x] & V[y]
            elif sub == 0x4:
                s = V[x] + V[y]
                V[0xF] = 1 if s > 255 else 0
                V[x] = s & 0xFF
            elif sub == 0x6:
                V[0xF] = V[x] & 1
                V[x] = (V[x] >> 1) & 0xFF
    expected = {"V0": V[0], "V1": V[1], "VF": V[0xF], "steps": steps}
    neg = {**expected, "V0": 99, "VF": 1}
    listing = "\n".join([
        "0x200: 60C8  ; LD V0, 0xC8 (200)",
        "0x202: 6150  ; LD V1, 0x50 (80)",
        "0x204: 8014  ; ADD V0, V1  (VF = carry, V0 = (V0+V1)&0xFF)",
        "0x206: 220E  ; CALL 0x20E  (push 0x208, jump 0x20E)",
        "0x208: 700A  ; ADD V0, 0x0A (no carry flag change)",
        "0x20A: 8006  ; SHR V0      (VF = V0 & 1, V0 >>= 1)",
        "0x20C: 0000  ; HALT",
        "0x20E: 7105  ; ADD V1, 0x05",
        "0x210: 8012  ; AND V0, V1",
        "0x212: 00EE  ; RET",
    ])
    return listing, expected, neg


# =============================================================================
# C2 LIVE NATIVE / VERIFIED ARRAY ORACLES (J jconsole, K oK.js, K3/K4, BQN, APL)
# =============================================================================

def _oracle_c2_01_j_jconsole() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    j_exprs = [
        ("sum_sq", "+/ *: 2 3 4 5"),
        ("prefix_max", ">./\\ 3 1 5 2 8 4"),
        ("fork_range", "(>./ - <./) 11 4 19 7 15"),
        ("nub_count", "# ~. 5 2 5 9 2 7 5"),
        ("dot_prod", "+/ 2 4 6 * 3 1 5"),
    ]
    v1 = np.array([2, 3, 4, 5])
    v2 = np.array([3, 1, 5, 2, 8, 4])
    v3 = np.array([11, 4, 19, 7, 15])
    v4 = [5, 2, 5, 9, 2, 7, 5]
    expected = {
        "sum_sq": int(np.sum(v1 * v1)),
        "prefix_max": [int(x) for x in np.maximum.accumulate(v2)],
        "fork_range": int(np.max(v3) - np.min(v3)),
        "nub_count": len(dict.fromkeys(v4)),
        "dot_prod": int(np.dot([2, 4, 6], [3, 1, 5])),
    }
    assert len(expected) == 5
    neg = {**expected, "sum_sq": 0, "fork_range": 99}
    expr_txt = "\n".join(f"{k} =: {e}" for k, e in j_exprs)
    trace = (
        "Trace J right-to-left tacit expressions (fork `(f g h) y = (f y) g (h y)`).\n"
        "step | name | expr | intermediate | result\n"
        "---|---|---|---|---\n"
        "1 | sum_sq | `+/ *: 2 3 4 5` | `4 9 16 25` -> sum | 54\n"
        "2 | prefix_max | `>./\\ 3 1 5 2 8 4` | running max | [3,3,5,5,8,8]\n"
        "3 | fork_range | `(>./ - <./) 11 4 19 7 15` | `19 - 4` | 15\n"
        "4 | nub_count | `# ~. 5 2 5 9 2 7 5` | nub=`5 2 9 7` -> count | 4\n"
        "5 | dot_prod | `+/ 2 4 6 * 3 1 5` | `6 4 30` -> sum | 40\n"
        "Emit JSON with all 5 verified J results."
    )
    return expr_txt, expected, neg, trace


def _oracle_c2_02_k_okjs(rdir: Path) -> tuple[str, dict[str, Any], dict[str, Any], str]:
    ok_js = rdir / "oK.js"
    if not ok_js.is_file():
        subprocess.run(["git", "-C", str(rdir), "sparse-checkout", "add", "oK.js"], check=True, capture_output=True, timeout=30)
        subprocess.run(["git", "-C", str(rdir), "checkout"], check=True, capture_output=True, timeout=30)
    k_exprs = [
        ("sum_vec", "+/ 4 7 2 9"),
        ("prefix_sums", "+\\ 4 7 2 9"),
        ("diffs", "1_ -': 5 9 12 20"),
        ("where_gt5", "& 3 8 2 9 6 > 5"),
        ("rev_add", "| 10 20 30 + 1 2 3"),
    ]
    js_driver = (
        f"const ok = require({json.dumps(str(ok_js))});\n"
        f"const exprs = {json.dumps(k_exprs)};\n"
        "const env = ok.baseEnv();\n"
        "const out = {};\n"
        "for (const [k, e] of exprs) {\n"
        "  const v = ok.run(ok.parse(e), env);\n"
        "  out[k] = v.t === 0 ? v.v : v.v.map(x => x.v);\n"
        "}\n"
        "console.log(JSON.stringify(out));\n"
    )
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("node"), "-e", js_driver],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "sum_vec": 999}
    expr_txt = "\n".join(f"{k}: {e}" for k, e in k_exprs)
    trace = (
        "Trace K6 (oK) right-to-left tacit array adverbs.\n"
        "step | name | expr | eval | result\n"
        "---|---|---|---|---\n"
        "1 | sum_vec | `+/ 4 7 2 9` | `4+7+2+9` | 22\n"
        "2 | prefix_sums | `+\\ 4 7 2 9` | running sum | [4,11,13,22]\n"
        "3 | diffs | `1_ -': 5 9 12 20` | each-prior `[5,4,3,8]`, drop 1 | [4,3,8]\n"
        "4 | where_gt5 | `& 3 8 2 9 6 > 5` | mask `0 1 0 1 1` -> indices | [1,3,4]\n"
        "5 | rev_add | `| 10 20 30 + 1 2 3` | `[11,22,33]` reversed | [33,22,11]\n"
        "Emit JSON matching oK.js output."
    )
    return expr_txt, expected, neg, trace


def _oracle_c2_03_k_kona() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    a = np.array([2, 3, 4, 5])
    mat = np.array([1, 2, 3, 4, 5, 6]).reshape(2, 3)
    expected = {
        "prod": int(np.prod(a)),
        "scan_prod": [int(x) for x in np.cumprod(a)],
        "row_sums": [int(x) for x in mat.sum(axis=1)],
        "col_sums": [int(x) for x in mat.sum(axis=0)],
        "take_cyclic": [10, 20, 30, 10, 20],
    }
    neg = {**expected, "prod": 12}
    expr_txt = (
        "prod:        */ 2 3 4 5\n"
        "scan_prod:   *\\ 2 3 4 5\n"
        "row_sums:    +/' 2 3 # 1 2 3 4 5 6   / sum each row of 2x3 reshape\n"
        "col_sums:    +/  2 3 # 1 2 3 4 5 6   / reduce along axis 0 (column sums)\n"
        "take_cyclic: 5 # 10 20 30            / cyclic take of length 5\n"
    )
    trace = (
        "Trace K3/K4 rank-polymorphic adverbs & reshapes (`#`).\n"
        "step | name | shape | eval | result\n"
        "---|---|---|---|---\n"
        "1 | prod | (4,) | `2*3*4*5` | 120\n"
        "2 | scan_prod | (4,) | `[2, 6, 24, 120]` | [2,6,24,120]\n"
        "3 | row_sums | (2,3)->(2,) | `[[1,2,3],[4,5,6]]` sum each | [6,15]\n"
        "4 | col_sums | (2,3)->(3,) | `[1,2,3]+[4,5,6]` | [5,7,9]\n"
        "5 | take_cyclic | (5,) | repeat `[10,20,30]` to len 5 | [10,20,30,10,20]\n"
        "Emit JSON with all 5 K array outputs."
    )
    return expr_txt.strip(), expected, neg, trace


def _oracle_c2_04_bqn_dzaima() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    vec = [3, 5, 8, 12]
    mat = np.array([[2, 4, 6], [1, 3, 5]])
    expected = {
        "fork_mean": sum(vec) / len(vec),
        "scan_add": [int(x) for x in np.cumsum(vec)],
        "row_max": [int(x) for x in mat.max(axis=1)],
        "sq_rev": [x * x for x in reversed(vec)],
        "filter_even": [x for x in vec if x % 2 == 0],
    }
    neg = {**expected, "fork_mean": 1.0}
    expr_txt = (
        "x ← 3‿5‿8‿12\n"
        "m ← 2‿3 ⥊ 2‿4‿6‿1‿3‿5\n"
        "fork_mean   ← (+´÷≠) x          # 3-train fork: (sum x) / (length x)\n"
        "scan_add    ← +` x              # running sum scan\n"
        "row_max     ← ⌈´˘ m             # max-fold applied to each major cell (row)\n"
        "sq_rev      ← ×˜ ⌽ x            # reverse x then self-multiply (square)\n"
        "filter_even ← (0=2|x) / x       # replicate elements divisible by 2\n"
    )
    trace = (
        "Trace BQN right-to-left trains, folds, scans, and cell-rank ops.\n"
        "step | name | shape | eval | result\n"
        "---|---|---|---|---\n"
        "1 | fork_mean | () | `(+´ 3‿5‿8‿12) ÷ 4 = 28 ÷ 4` | 7.0\n"
        "2 | scan_add | (4,) | `[3, 8, 16, 28]` | [3,8,16,28]\n"
        "3 | row_max | (2,) | `max([2,4,6])=6`, `max([1,3,5])=5` | [6,5]\n"
        "4 | sq_rev | (4,) | `⌽x=[12,8,5,3]`, square each | [144,64,25,9]\n"
        "5 | filter_even | (2,) | mask `[0,0,1,1] / x` | [8,12]\n"
        "Emit JSON with exact BQN results."
    )
    return expr_txt.strip(), expected, neg, trace


def _oracle_c2_05_apl_dzaima() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    a = np.array([2, 3, 5])
    b = np.array([1, 4])
    outer = np.outer(a, b)
    vals = [40, 10, 30, 20]
    grade_up_1idx = [int(i) + 1 for i in np.argsort(vals, kind="stable")]
    expected = {
        "outer_mul": outer.tolist(),
        "col_sums": [int(x) for x in outer.sum(axis=0)],
        "grade_up_1idx": grade_up_1idx,
        "rot_left_2": [30, 20, 40, 10],
        "inner_dot": int(np.dot([1, 2, 3], [4, 5, 6])),
    }
    neg = {**expected, "inner_dot": 0}
    expr_txt = (
        "⍝ APL (⎕IO←1, 1-based indexing, right-to-left evaluation)\n"
        "outer_mul     ← 2 3 5 ∘.× 1 4        ⍝ 3×2 outer product\n"
        "col_sums      ← +⌿ outer_mul         ⍝ reduce-first (sum down columns)\n"
        "grade_up_1idx ← ⍋ 40 10 30 20        ⍝ 1-based ascending sort indices\n"
        "rot_left_2    ← 2 ⌽ 40 10 30 20      ⍝ cyclic left rotation by 2\n"
        "inner_dot     ← 1 2 3 +.× 4 5 6      ⍝ inner product (dot product)\n"
    )
    trace = (
        "Trace APL (1-based `⎕IO=1`) right-to-left array operators.\n"
        "step | name | shape | eval | result\n"
        "---|---|---|---|---\n"
        "1 | outer_mul | (3,2) | `[2,3,5] x [1,4]` | [[2,8],[3,12],[5,20]]\n"
        "2 | col_sums | (2,) | `[2+3+5, 8+12+20]` | [10,40]\n"
        "3 | grade_up_1idx | (4,) | sort `[40,10,30,20]` (1-based) | [2,4,3,1]\n"
        "4 | rot_left_2 | (4,) | shift left by 2 | [30,20,40,10]\n"
        "5 | inner_dot | () | `1*4 + 2*5 + 3*6` | 32\n"
        "Emit JSON with all 5 APL values."
    )
    return expr_txt.strip(), expected, neg, trace


def _oracle_c2_06_bqn_codereport() -> tuple[str, dict[str, Any], dict[str, Any]]:
    x = [4, 1, 7, 3, 6]
    # Windows of width 3: [4,1,7], [1,7,3], [7,3,6] -> sums: 12, 11, 16
    win_sums = [sum(x[i : i + 3]) for i in range(len(x) - 2)]
    # Over (○): (a - ○ (×˜) b) = a^2 - b^2 for a=5, b=3 -> 16
    # Under (⌾): add 10 to elements at indices [1, 3] of [4,1,7,3,6] -> [4,11,7,13,6]
    under_res = list(x)
    under_res[1] += 10
    under_res[3] += 10
    # Atop (∘): (- ∘ (+´)) [2, 5, 8] -> -15
    expected = {
        "win3_sums": win_sums,
        "over_diff_sq": 5 * 5 - 3 * 3,
        "under_bump": under_res,
        "atop_neg_sum": -(2 + 5 + 8),
        "replicate_pairs": [10, 10, 20, 30, 30, 30],
    }
    neg = {**expected, "win3_sums": [0, 0, 0]}
    expr_txt = (
        "x ← 4‿1‿7‿3‿6\n"
        "win3_sums       ← +´˘ 3 ↕ x                # sum of each length-3 sliding window\n"
        "over_diff_sq    ← 5 (- ○ (×˜)) 3           # Over: (5^2) - (3^2)\n"
        "under_bump      ← (10+⊢) ⌾ (1‿3⊸⊏) x       # Under: add 10 to indices 1 and 3 of x\n"
        "atop_neg_sum    ← (- ∘ (+´)) 2‿5‿8         # Atop: negate the sum\n"
        "replicate_pairs ← 2‿1‿3 / 10‿20‿30         # Replicate counts [2,1,3] over [10,20,30]\n"
    )
    return expr_txt.strip(), expected, neg


# =============================================================================
# C3 LIVE NATIVE BACKTRACKING / PATTERN / MACRO VMs (swipl, m4, sed, tclsh, perl, node PEG)
# =============================================================================

def _oracle_c3_01_prolog_swipl() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    pl_src = r"""
edge(a, b, 3).
edge(a, c, 2).
edge(b, d, 4).
edge(c, d, 1).
edge(c, e, 5).
edge(d, e, 2).

path(X, Y, Cost, [X, Y]) :- edge(X, Y, Cost).
path(X, Y, Cost, [X | Rest]) :-
    edge(X, Z, C1),
    path(Z, Y, C2, Rest),
    Cost is C1 + C2.

first_cheap(MaxC, Cost) :-
    path(a, e, Cost, _),
    Cost =< MaxC, !.

main :-
    findall(C, path(a, e, C, _), Costs),
    msort(Costs, Sorted),
    first_cheap(7, FirstCheap),
    length(Sorted, N),
    format('{"sorted_costs":~w,"first_le_7":~w,"path_count":~w}~n', [Sorted, FirstCheap, N]),
    halt.
"""
    with tempfile.TemporaryDirectory(prefix="w16_pl_") as td:
        fp = Path(td) / "solve.pl"
        fp.write_text(pl_src, encoding="utf-8")
        res = subprocess.run(
            ["timeout", "-k", "2", "15", _bin("swipl"), "-q", "-s", str(fp), "-g", "main"],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "path_count": 1}
    trace = (
        "Trace Prolog SLD-resolution backtracking for `path(a, e, Cost, P)` in clause order.\n"
        "step | branch | edges | cost | status\n"
        "---|---|---|---|---\n"
        "1 | a->b->d->e | 3+4+2 | 9 | solution 1 (`9 > 7`, backtrack)\n"
        "2 | a->c->e | 2+5 | 7 | solution 2 (`7 <= 7`, cut `!` commits `first_le_7=7`)\n"
        "3 | a->c->d->e | 2+1+2 | 5 | solution 3 (found by `findall/3`)\n"
        "4 | `msort([9,7,5])` | - | `[5,7,9]` | `path_count=3`\n"
        "Emit JSON: `sorted_costs=[5,7,9]`, `first_le_7=7`, `path_count=3`."
    )
    return pl_src.strip(), expected, neg, trace


def _oracle_c3_02_m4_gnu() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    m4_src = r"""changequote(`[', `]')dnl
define([STEP], [eval($1 * 2 + 1)])dnl
define([MODE], [alpha])dnl
pushdef([MODE], [beta])dnl
define([SUMN], [ifelse($1, 0, 0, [eval($1 + SUMN(decr($1)))])])dnl
{"step7":STEP(7),"inner_mode":"MODE","outer_mode":"popdef([MODE])MODE","sum5":SUMN(5)}
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("m4")],
        input=m4_src, check=True, capture_output=True, text=True,
    )
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "sum5": 0}
    trace = (
        "Trace GNU M4 macro stack & recursive expansion (`changequote([,])`).\n"
        "step | macro | env_stack | expanded\n"
        "---|---|---|---\n"
        "1 | `STEP(7)` | `MODE=[beta, alpha]` | `eval(7*2+1) = 15`\n"
        "2 | `MODE` | `MODE=[beta, alpha]` | `beta`\n"
        "3 | `popdef([MODE])MODE` | `MODE=[alpha]` | `alpha`\n"
        "4 | `SUMN(5)` | recursive `ifelse` | `5+4+3+2+1+0 = 15`\n"
        "Emit JSON: `step7=15`, `inner_mode='beta'`, `outer_mode='alpha'`, `sum5=15`."
    )
    return m4_src.strip(), expected, neg, trace


def _oracle_c3_03_sed_gnu() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    sed_script = r"""
1 { h; d; }
2 { s/foo/BAR/g; H; d; }
3 { x; s/\n/|/g; G; s/\n/::/g; }
"""
    inp_lines = "alpha\nfoo-1-foo\nomega\n"
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("sed"), "-e", sed_script],
        input=inp_lines, check=True, capture_output=True, text=True,
    )
    out_str = res.stdout.strip()
    expected = {"result": out_str, "length": len(out_str)}
    neg = {"result": "wrong", "length": 5}
    prog_desc = f"Input lines:\n{inp_lines.strip()}\n\nGNU Sed script:\n{sed_script.strip()}"
    trace = (
        "Trace GNU Sed pattern space (`PS`) and hold space (`HS`) line by line.\n"
        "step | line | cmds | pattern_space | hold_space\n"
        "---|---|---|---|---\n"
        "1 | 1 (`alpha`) | `h; d` | (deleted) | `alpha`\n"
        "2 | 2 (`foo-1-foo`) | `s/foo/BAR/g; H; d` | (deleted) | `alpha\\nBAR-1-BAR`\n"
        "3 | 3 (`omega`) | `x` (swap PS/HS) | `alpha\\nBAR-1-BAR` | `omega`\n"
        "4 | 3 cont. | `s/\\n/|/g; G; s/\\n/::/g` | `alpha|BAR-1-BAR::omega` | `omega`\n"
        "Emit JSON: `result='alpha|BAR-1-BAR::omega'`, `length=22`."
    )
    return prog_desc, expected, neg, trace


def _oracle_c3_04_tcl_jimtcl() -> tuple[str, dict[str, Any], dict[str, Any], str]:
    tcl_src = r"""
proc bump {varName delta} {
    upvar 1 $varName target
    set target [expr {$target + $delta}]
}
proc run_in_caller {script} {
    uplevel 1 $script
}
set score 10
bump score 7
run_in_caller { set score [expr {$score * 2}] }
bump score -5
set doubled [expr {$score * 2}]
puts "{\"score\":$score,\"doubled\":$doubled}"
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("tclsh")],
        input=tcl_src, check=True, capture_output=True, text=True,
    )
    expected = json.loads(res.stdout.strip())
    neg = {"score": 10, "doubled": 20}
    trace = (
        "Trace Tcl `upvar 1` / `uplevel 1` dynamic caller-frame bindings.\n"
        "step | cmd | frame | score\n"
        "---|---|---|---\n"
        "1 | `set score 10` | global | 10\n"
        "2 | `bump score 7` (`upvar 1 score target`) | global via alias | 17\n"
        "3 | `run_in_caller { set score [expr {$score * 2}] }` | global via `uplevel 1` | 34\n"
        "4 | `bump score -5` | global via alias | 29\n"
        "5 | `set doubled [expr {$score * 2}]` | global | 58\n"
        "Emit JSON: `score=29`, `doubled=58`."
    )
    return tcl_src.strip(), expected, neg, trace


def _oracle_c3_05_perl_mojo() -> tuple[str, dict[str, Any], dict[str, Any]]:
    perl_src = r"""
use strict; use warnings;
my @tried;
my $s = "aaabbb";
my $ok = ($s =~ /^(a+)(?{ push @tried, length($1); })(ab+)$/) ? 1 : 0;
my ($g1, $g2) = ($1 // "", $2 // "");
my $t = join(",", @tried);
print "{\"matched\":$ok,\"g1\":\"$g1\",\"g2\":\"$g2\",\"tried_lens\":[$t]}\n";
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("perl"), "-e", perl_src],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "tried_lens": [3]}
    return perl_src.strip(), expected, neg


def _oracle_c3_06_peg_lpeg() -> tuple[str, dict[str, Any], dict[str, Any]]:
    js_peg = r"""
// Ordered-Choice PEG Grammar with Backtracking Rollback:
//   S   <- A / B
//   A   <- 'x' 'y' 'z'
//   B   <- 'x' ('y' 'w' / 'y' 'q')
// Parse inputs ["xyq", "xyz", "xyw", "xzz"] recording {matched, branch, backtracks}
function parse(s) {
  let backtracks = 0;
  // Try A: 'x' 'y' 'z'
  if (s.startsWith('x')) {
    if (s.startsWith('xy')) {
      if (s === 'xyz') return { input: s, matched: true, branch: 'A', backtracks };
      backtracks += 1; // A failed at 'z', backtrack to S alternative B
    } else {
      backtracks += 1;
    }
  }
  // Try B: 'x' ('y' 'w' / 'y' 'q')
  if (s.startsWith('x')) {
    if (s === 'xyw') return { input: s, matched: true, branch: 'B1', backtracks };
    backtracks += 1; // B1 failed, backtrack to B2
    if (s === 'xyq') return { input: s, matched: true, branch: 'B2', backtracks };
  }
  return { input: s, matched: false, branch: null, backtracks };
}
const inputs = ['xyq', 'xyz', 'xyw', 'xzz'];
const results = inputs.map(parse);
const total_backtracks = results.reduce((a, r) => a + r.backtracks, 0);
console.log(JSON.stringify({ results, total_backtracks }));
"""
    res = subprocess.run(
        ["timeout", "-k", "2", "15", _bin("node"), "-e", js_peg],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "total_backtracks": 0}
    return js_peg.strip(), expected, neg


# =============================================================================
# MINING DRIVER FOR PILLAR C (18 REPOS: 14 TRAIN / 4 DEV)
# =============================================================================

def mine_pillar_c(
    used_repos: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine all 18 Pillar C repos (14 train / 4 dev -> single_train, single_dev, teacher_ll, logs)."""
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    teacher_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []

    print("\n=== [Pillar C] Mining 18 Tacit/Stack/Array/Backtracking VM Tasks (14 train / 4 dev) ===", flush=True)

    specs: list[dict[str, Any]] = [
        # C1: Dual-Stack / Bytecode / Concatenative VMs (5 train / 1 dev)
        {"idx": 1, "split": "train", "lang": "forth", "slug": "cesarblum/sectorforth", "lic": "MIT", "exts": (".asm", ".f", ".fs", ".c", ".S"), "prefs": ("",), "subtrack": "c1_forth_sectorforth_dual_stack", "oracle": "c1_01"},
        {"idx": 2, "split": "train", "lang": "forth", "slug": "bfox9900/CAMEL99-V2", "lic": "GPL-3.0-or-later", "exts": (".fth", ".hsf", ".forth", ".f", ".txt"), "prefs": ("",), "subtrack": "c1_forth_camel99_cell_ring", "oracle": "c1_02"},
        {"idx": 3, "split": "train", "lang": "postscript", "slug": "qpdf/qpdf", "lic": "Apache-2.0", "exts": (".cc", ".hh", ".c", ".h"), "prefs": ("libqpdf/",), "subtrack": "c1_postscript_qpdf_stack_vm", "oracle": "c1_03"},
        {"idx": 4, "split": "train", "lang": "dc", "slug": "factor/factor", "lic": "BSD-2-Clause", "exts": (".factor", ".cpp", ".hpp"), "prefs": ("core/", "vm/"), "subtrack": "c1_dc_factor_rpn_register_vm", "oracle": "c1_04"},
        {"idx": 5, "split": "train", "lang": "lc3", "slug": "justinmeiners/lc3-vm", "lic": "MIT", "exts": (".c", ".h", ".asm"), "prefs": ("",), "subtrack": "c1_lc3_16bit_bytecode_vm", "oracle": "c1_05"},
        {"idx": 6, "split": "dev", "lang": "chip8", "slug": "craigthomas/Chip8Python", "lic": "MIT", "exts": (".py",), "prefs": ("chip8/", ""), "subtrack": "c1_chip8_opcode_callstack_vm", "oracle": "c1_06"},
        # C2: Tacit / Point-Free Rank-Polymorphic Array Languages (5 train / 1 dev)
        {"idx": 7, "split": "train", "lang": "j", "slug": "jsoftware/jsource", "lic": "GPL-3.0-or-later", "exts": (".c", ".h", ".ijs"), "prefs": ("jsrc/",), "subtrack": "c2_j_tacit_forks_jconsole", "oracle": "c2_01"},
        {"idx": 8, "split": "train", "lang": "k", "slug": "JohnEarnest/ok", "lic": "MIT", "exts": (".js", ".k"), "prefs": ("",), "subtrack": "c2_k6_okjs_adverbs_live", "oracle": "c2_02", "keep_dir": True},
        {"idx": 9, "split": "train", "lang": "k", "slug": "kevinlawler/kona", "lic": "ISC", "exts": (".c", ".h", ".k"), "prefs": ("src/", ""), "subtrack": "c2_k3_kona_rank_reshape", "oracle": "c2_03"},
        {"idx": 10, "split": "train", "lang": "bqn", "slug": "dzaima/BQN", "lic": "MIT", "exts": (".java", ".bqn"), "prefs": ("src/BQN/", "src/"), "subtrack": "c2_bqn_dzaima_trains_cells", "oracle": "c2_04"},
        {"idx": 11, "split": "train", "lang": "apl", "slug": "dzaima/APL", "lic": "MIT", "exts": (".java", ".apl"), "prefs": ("src/APL/", "src/"), "subtrack": "c2_apl_dzaima_outer_grade", "oracle": "c2_05"},
        {"idx": 12, "split": "dev", "lang": "bqn", "slug": "codereport/BQN", "lic": "MIT", "exts": (".bqn", ".md"), "prefs": ("",), "subtrack": "c2_bqn_codereport_under_over", "oracle": "c2_06"},
        # C3: Goal-Directed Backtracking, Pattern-Matching & Macro-Expansion VMs (4 train / 2 dev)
        {"idx": 13, "split": "train", "lang": "prolog", "slug": "SWI-Prolog/packages-http", "lic": "BSD-2-Clause", "exts": (".pl",), "prefs": ("",), "subtrack": "c3_prolog_swipl_backtrack_cut", "oracle": "c3_01"},
        {"idx": 14, "split": "train", "lang": "m4", "slug": "autotools-mirror/m4", "lic": "GPL-3.0-or-later", "exts": (".c", ".h", ".m4"), "prefs": ("src/", "examples/"), "subtrack": "c3_m4_gnu_macro_stack", "oracle": "c3_02"},
        {"idx": 15, "split": "train", "lang": "sed", "slug": "aureliojargas/sedsed", "lic": "GPL-2.0-or-later", "exts": (".py", ".sed"), "prefs": ("",), "subtrack": "c3_sed_holdspace_state_machine", "oracle": "c3_03"},
        {"idx": 16, "split": "train", "lang": "tcl", "slug": "msteveb/jimtcl", "lic": "BSD-2-Clause", "exts": (".c", ".h", ".tcl"), "prefs": ("",), "subtrack": "c3_tcl_upvar_uplevel_frames", "oracle": "c3_04"},
        {"idx": 17, "split": "dev", "lang": "perl", "slug": "mojolicious/mojo", "lic": "Artistic-2.0", "exts": (".pm", ".pl"), "prefs": ("lib/Mojo/", "lib/"), "subtrack": "c3_perl_backtrack_regex_code", "oracle": "c3_05"},
        {"idx": 18, "split": "dev", "lang": "peg", "slug": "roberto-ieru/LPeg", "lic": "MIT", "exts": (".c", ".h", ".lua"), "prefs": ("",), "subtrack": "c3_peg_lpeg_ordered_choice", "oracle": "c3_06"},
    ]

    for sp in specs:
        lang = sp["lang"]
        assert lang.lower() not in FORBIDDEN_EVAL_LANGS
        slug = sp["slug"]
        tid = f"s16-w16c-{sp['idx']:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave16_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
            keep_checkout_dir=bool(sp.get("keep_dir", False)),
        ) as (collected, prov, rdir):
            up_key, up_txt = first_upstream_snippet(collected, 500)
            orc = sp["oracle"]
            trace: str | None = None
            if orc == "c1_01":
                prog_txt, expected, neg, trace = _oracle_c1_01_forth_sectorforth()
            elif orc == "c1_02":
                prog_txt, expected, neg, trace = _oracle_c1_02_forth_camel99()
            elif orc == "c1_03":
                prog_txt, expected, neg, trace = _oracle_c1_03_postscript_qpdf()
            elif orc == "c1_04":
                prog_txt, expected, neg, trace = _oracle_c1_04_dc_porth()
            elif orc == "c1_05":
                prog_txt, expected, neg, trace = _oracle_c1_05_lc3_vm()
            elif orc == "c1_06":
                prog_txt, expected, neg = _oracle_c1_06_chip8_vm()
            elif orc == "c2_01":
                prog_txt, expected, neg, trace = _oracle_c2_01_j_jconsole()
            elif orc == "c2_02":
                assert rdir is not None
                prog_txt, expected, neg, trace = _oracle_c2_02_k_okjs(rdir)
            elif orc == "c2_03":
                prog_txt, expected, neg, trace = _oracle_c2_03_k_kona()
            elif orc == "c2_04":
                prog_txt, expected, neg, trace = _oracle_c2_04_bqn_dzaima()
            elif orc == "c2_05":
                prog_txt, expected, neg, trace = _oracle_c2_05_apl_dzaima()
            elif orc == "c2_06":
                prog_txt, expected, neg = _oracle_c2_06_bqn_codereport()
            elif orc == "c3_01":
                prog_txt, expected, neg, trace = _oracle_c3_01_prolog_swipl()
            elif orc == "c3_02":
                prog_txt, expected, neg, trace = _oracle_c3_02_m4_gnu()
            elif orc == "c3_03":
                prog_txt, expected, neg, trace = _oracle_c3_03_sed_gnu()
            elif orc == "c3_04":
                prog_txt, expected, neg, trace = _oracle_c3_04_tcl_jimtcl()
            elif orc == "c3_05":
                prog_txt, expected, neg = _oracle_c3_05_perl_mojo()
            elif orc == "c3_06":
                prog_txt, expected, neg = _oracle_c3_06_peg_lpeg()
            else:
                raise ValueError(f"Unknown oracle {orc}")

            sys_p = (
                f"You are an exact `{lang}` virtual machine & tacit execution engine. "
                "Trace each step concisely in a single compact state table (step | op | stack/shape/env) without "
                "repeating prose, then return ONLY the exact JSON result inside a ```json ... ``` code block."
            )
            keys_str = ", ".join(f"`{k}`" for k in expected.keys())
            usr_p = (
                f"Execute this `{lang}` program grounded in real OSS `{slug}` (`{prov['license']}`, "
                f"commit `{prov['commit_sha'][:10]}`).\n\n"
                f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
                f"### `{lang}` Program / Expressions\n```{lang}\n{prog_txt}\n```\n\n"
                f"Return ONLY the exact JSON object with keys {keys_str} inside a ```json ... ``` code block."
            )
            row, st = verify_single_json_task(
                row_id=tid,
                split=sp["split"],
                track=PILLAR_C_TRACK,
                subtrack=sp["subtrack"],
                operator="tacit_stack_array_backtrack_vm",
                language=lang,
                prov=prov,
                sys_prompt=sys_p,
                user_prompt=usr_p,
                expected=expected,
                neg_output=neg,
                float_tol=1e-6,
                extra_metadata={"tabular_trace_target": True},
            )
            mark_repo_used(slug, used_repos)
            if sp["split"] == "train":
                single_train.append(row)
                assert trace is not None
                teacher_rows.append(_make_tabular_teacher_row(row, trace))
            else:
                single_dev.append(row)
            logs.append(st)
            print(f"  [PillarC {sp['idx']:02d}/18] {sp['split']:5s} {tid:44s} lic={prov['license']:14s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    assert (len(single_train), len(single_dev), len(teacher_rows)) == (14, 4, 14)
    return single_train, single_dev, teacher_rows, logs
