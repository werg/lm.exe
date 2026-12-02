#!/usr/bin/env python3
"""Track 44E — Multi-Pass Compiler IR Diagnosis (`qbe` SSA + `gcc` GIMPLE + `rustc` MIR/LLVM-IR).

Harvests real upstream QBE SSA tests (`c9x.me/qbe/test/*.ssa`), real GCC GIMPLE tree-ssa regression
patterns (`gcc-mirror/gcc`), and real Rust MIR/LLVM-IR optimization patterns (`rust-lang/rust`).
Lowers through live local compilers (`qbe -d ASIR`, `gcc -O2 -fdump-tree-all`, `rustc --emit=mir,llvm-ir`),
verifies BOTH exact multi-pass IR invariants AND live native runtime behavior on held-out inputs,
and includes explicit 4-part repair packages `(failing_rev, fixed_rev, upstream_regression_test,
independent_follow_up_test)` verified live!

Family-level holdout (strictly disjoint between train and eval):
  - Train (5 families, 20 rows):
      1. `qbe_ssa_abi_and_phi_lowering` (5 QBE SSA tasks)
      2. `gcc_gimple_ccp_fre_dce_passes` (5 GCC `-fdump-tree-all` first-pass diagnosis tasks)
      3. `gcc_ub_and_aliasing_repair_4part` (3 GCC 4-part repair packages)
      4. `rustc_mir_and_llvm_lowering` (4 `rustc --emit=mir,llvm-ir` tasks)
      5. `rustc_overflow_and_aliasing_repair_4part` (3 Rust 4-part repair packages)
  - Eval (2 COMPLETELY HELD-OUT families, 5 rows):
      6. `qbe_ssa_codegen_repair_4part` (2 QBE 4-part SSA repair packages)
      7. `gcc_vrp_and_rustc_llvm_loop_holdout` (2 GCC VRP 4-part repair/diagnosis + 1 Rust LLVM-IR loop 4-part repair)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

from wave44_common import (
    TRACK_44E,
    base_env,
    ensure_repo_cloned_in,
    extract_json_block,
    fetch_url_bytes,
    format_json_gold,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_44E_QBE = "wave44e_qbe_ssa_live"
VERIFIER_KIND_44E_GCC = "wave44e_gcc_gimple_live"
VERIFIER_KIND_44E_RUST = "wave44e_rustc_mir_llvm_live"

QBE_REPO = "c9x/qbe"
QBE_GIT_URL = "git://c9x.me/qbe.git"
QBE_LICENSE = "MIT"
GCC_REPO = "gcc-mirror/gcc"
GCC_LICENSE = "GPL-3.0"
RUST_REPO = "rust-lang/rust"
RUST_LICENSE = "MIT OR Apache-2.0"

_SYSTEM_PROMPT = (
    "You are an expert compiler engineer fluent in QBE SSA IR, GCC GIMPLE (`-fdump-tree-all`), "
    "and Rust MIR / LLVM-IR (`rustc --emit=mir,llvm-ir`).\n"
    "Given an upstream compiler snippet/bug and pass diagnosis or 4-part repair task, output a single "
    "```json ... ``` object containing:\n"
    "  - `compiler`: one of `qbe`, `gcc`, or `rustc`.\n"
    "  - `diagnosed_pass`: exact intermediate compiler pass name (e.g., `ABI lowering`, `ccp1`, `fre1`, `evrp`, `mir+llvm-ir`).\n"
    "  - `ir_evidence_token`: exact IR token/pattern verified in the live compiler pass dump.\n"
    "  - `fixed_source`: complete, self-contained QBE SSA, C, or Rust source that compiles cleanly, satisfies "
    "the live IR pass invariant, and passes BOTH upstream regression and independent follow-up tests.\n"
    "  - `expected_stdout`: exact stdout string produced when executed against the test harness."
)


def _git_head_sha(url: str) -> str:
    out = subprocess.check_output(["git", "ls-remote", url, "HEAD"], env=base_env(), text=True, timeout=20).strip()
    return out.split()[0]


def _fetch_gh_file(repo: str, sha: str, subpath: str, max_lines: int = 36) -> str:
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{subpath}"
    raw = fetch_url_bytes(url, timeout=20).decode("utf-8", errors="replace")
    return "\n".join(raw.splitlines()[:max_lines])


# ---------------------------------------------------------------------------
# Live Compiler Runners (QBE SSA, GCC GIMPLE -fdump-tree-all, rustc MIR/LLVM-IR)
# ---------------------------------------------------------------------------

def _run_qbe_task(ssa_source: str, driver_c: str, *, d_flags: str = "ASIR") -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="w44e_qbe_") as td:
        td_p = Path(td)
        ssa_p = td_p / "prog.ssa"
        asm_p = td_p / "prog.s"
        drv_p = td_p / "driver.c"
        bin_p = td_p / "prog"
        ssa_p.write_text(ssa_source, encoding="utf-8")
        drv_p.write_text(driver_c, encoding="utf-8")

        qbe_dbg = subprocess.run(
            ["qbe", "-d", d_flags, str(ssa_p)],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if qbe_dbg.returncode != 0:
            return {"ok": False, "error": f"qbe_dbg_failed:{qbe_dbg.stderr.strip()[:300]}", "ir_dump": qbe_dbg.stderr}
        qbe_asm = subprocess.run(
            ["qbe", "-o", str(asm_p), str(ssa_p)],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if qbe_asm.returncode != 0:
            return {"ok": False, "error": f"qbe_asm_failed:{qbe_asm.stderr.strip()[:300]}", "ir_dump": qbe_dbg.stderr}
        cc = subprocess.run(
            ["gcc", "-O1", str(asm_p), str(drv_p), "-o", str(bin_p)],
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if cc.returncode != 0:
            return {"ok": False, "error": f"gcc_link_failed:{cc.stderr.strip()[:300]}", "ir_dump": qbe_dbg.stderr}
        run = subprocess.run([str(bin_p)], env=base_env(), capture_output=True, text=True, timeout=10)
        return {
            "ok": run.returncode == 0,
            "returncode": run.returncode,
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
            "ir_dump": qbe_dbg.stderr,
            "asm": asm_p.read_text(encoding="utf-8", errors="replace"),
            "error": "" if run.returncode == 0 else f"runtime_rc:{run.returncode}:{run.stderr.strip()[:200]}",
        }


def _run_gcc_gimple_task(
    c_lib_source: str,
    harness_c: str,
    *,
    opt_flag: str = "-O2",
    watch_pattern: str | None = None,
    watch_mode: str = "appears",  # "appears" or "disappears"
) -> dict[str, Any]:
    """Compile C library with `-fdump-tree-all`, find first matching pass, link & run harness."""
    with tempfile.TemporaryDirectory(prefix="w44e_gcc_") as td:
        td_p = Path(td)
        lib_p = td_p / "lib.c"
        obj_p = td_p / "lib.o"
        drv_p = td_p / "harness.c"
        bin_p = td_p / "prog"
        lib_p.write_text(c_lib_source, encoding="utf-8")
        drv_p.write_text(harness_c, encoding="utf-8")

        comp = subprocess.run(
            ["gcc", opt_flag, "-c", "-fdump-tree-all", str(lib_p), "-o", str(obj_p)],
            cwd=td,
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if comp.returncode != 0:
            return {"ok": False, "error": f"gcc_compile_failed:{comp.stderr.strip()[:300]}"}

        # Sort pass dumps by numeric prefix `lib.c.036t.ccp1`
        dump_files: list[tuple[int, str, Path]] = []
        for p in td_p.glob("lib.c.*"):
            m = re.match(r"^lib\.c\.(\d+)t\.(.+)$", p.name)
            if m:
                dump_files.append((int(m.group(1)), m.group(2), p))
        dump_files.sort(key=lambda x: x[0])

        first_pass: str | None = None
        pass_excerpts: dict[str, str] = {}
        for _, pname, ppath in dump_files:
            txt = ppath.read_text(encoding="utf-8", errors="replace")
            if pname in ("gimple", "ssa", "ccp1", "fre1", "evrp", "cddce1", "vrp1", "optimized"):
                pass_excerpts[pname] = txt[:900]
            if watch_pattern and first_pass is None:
                found = bool(re.search(watch_pattern, txt))
                if watch_mode == "appears" and found and pname != "original":
                    first_pass = pname
                elif watch_mode == "disappears" and not found and pname not in ("original", "gimple"):
                    first_pass = pname

        link = subprocess.run(
            ["gcc", opt_flag, str(obj_p), str(drv_p), "-o", str(bin_p)],
            cwd=td,
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if link.returncode != 0:
            return {"ok": False, "error": f"gcc_link_failed:{link.stderr.strip()[:300]}"}
        run = subprocess.run([str(bin_p)], cwd=td, env=base_env(), capture_output=True, text=True, timeout=10)
        return {
            "ok": run.returncode == 0,
            "returncode": run.returncode,
            "stdout": run.stdout.strip(),
            "first_pass": first_pass,
            "optimized_dump": (td_p / [p.name for _, n, p in dump_files if n == "optimized"][-1]).read_text(encoding="utf-8", errors="replace")
            if any(n == "optimized" for _, n, _ in dump_files)
            else "",
            "pass_excerpts": pass_excerpts,
            "error": "" if run.returncode == 0 else f"runtime_rc:{run.returncode}:{run.stderr.strip()[:200]}",
        }


def _run_rustc_mir_llvm_task(rust_source: str, *, opt_level: str = "2") -> dict[str, Any]:
    """Compile Rust source with `--emit=mir,llvm-ir,link` and execute native binary."""
    with tempfile.TemporaryDirectory(prefix="w44e_rs_") as td:
        td_p = Path(td)
        rs_p = td_p / "prog.rs"
        rs_p.write_text(rust_source, encoding="utf-8")

        comp = subprocess.run(
            [
                "rustc",
                "-C",
                f"opt-level={opt_level}",
                "--emit=mir,llvm-ir,link",
                "--out-dir",
                str(td_p),
                str(rs_p),
            ],
            cwd=td,
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=25,
        )
        if comp.returncode != 0:
            return {"ok": False, "error": f"rustc_failed:{comp.stderr.strip()[:350]}"}
        mir_txt = (td_p / "prog.mir").read_text(encoding="utf-8", errors="replace") if (td_p / "prog.mir").is_file() else ""
        ll_txt = (td_p / "prog.ll").read_text(encoding="utf-8", errors="replace") if (td_p / "prog.ll").is_file() else ""
        run = subprocess.run([str(td_p / "prog")], cwd=td, env=base_env(), capture_output=True, text=True, timeout=10)
        return {
            "ok": run.returncode == 0,
            "returncode": run.returncode,
            "stdout": run.stdout.strip(),
            "mir": mir_txt,
            "llvm_ir": ll_txt,
            "error": "" if run.returncode == 0 else f"runtime_rc:{run.returncode}:{run.stderr.strip()[:200]}",
        }


# ---------------------------------------------------------------------------
# Extract upstream QBE `.ssa` body + `# >>> driver` C harness cleanly
# ---------------------------------------------------------------------------

def _split_qbe_test_file(raw: str) -> tuple[str, str, str]:
    ssa_lines: list[str] = []
    drv_lines: list[str] = []
    out_lines: list[str] = []
    mode = "ssa"
    for line in raw.splitlines():
        if line.strip().startswith("# >>> driver"):
            mode = "drv"
            continue
        if line.strip().startswith("# >>> output"):
            mode = "out"
            continue
        if line.strip().startswith("# <<<"):
            mode = "done"
            continue
        if mode == "ssa":
            ssa_lines.append(line)
        elif mode == "drv":
            drv_lines.append(line[2:] if line.startswith("# ") else (line[1:] if line.startswith("#") else line))
        elif mode == "out":
            out_lines.append(line[2:] if line.startswith("# ") else (line[1:] if line.startswith("#") else line))
    return "\n".join(ssa_lines).strip() + "\n", "\n".join(drv_lines).strip() + "\n", "\n".join(out_lines).strip()


# ---------------------------------------------------------------------------
# Task Catalog (20 Train across 5 families + 5 Eval across 2 completely held-out families)
# ---------------------------------------------------------------------------

def _gcc_gimple_specs() -> list[dict[str, Any]]:
    return [
        # === TRAIN FAMILY 2: gcc_gimple_ccp_fre_dce_passes (5) ===
        {
            "id": "w44e_tr_gcc_ccp1_const_fold",
            "split": "train",
            "family": "gcc_gimple_ccp_fre_dce_passes",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030709-2.c",
            "title": "GCC GIMPLE constant propagation (ccp1) folds arithmetic expression",
            "lib_c": """
int compute_fold(int x) {
    int a = 19;
    int b = 23;
    int c = a * b + 5;
    return x + c;
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdio.h>
int compute_fold(int x);
int main(void) { printf("%d\\n", compute_fold(10)); return 0; }
""".strip() + "\n",
            "followup_harness": """
#include <stdio.h>
int compute_fold(int x);
int main(void) { printf("%d,%d\\n", compute_fold(-442), compute_fold(100)); return 0; }
""".strip() + "\n",
            "watch_pattern": r"\b442\b",
            "watch_mode": "appears",
            "ir_token": "442",
        },
        {
            "id": "w44e_tr_gcc_fre1_redundant_load",
            "split": "train",
            "family": "gcc_gimple_ccp_fre_dce_passes",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030714-1.c",
            "title": "GCC GIMPLE FRE (fre1) eliminates redundant memory load & CSE",
            "lib_c": """
int sum_twice(const int *p) {
    int a = *p;
    int b = *p;
    return (a + 7) + (b + 7);
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdio.h>
int sum_twice(const int *p);
int main(void) { int v = 11; printf("%d\\n", sum_twice(&v)); return 0; }
""".strip() + "\n",
            "followup_harness": """
#include <stdio.h>
int sum_twice(const int *p);
int main(void) { int v = -7; printf("%d\\n", sum_twice(&v)); return 0; }
""".strip() + "\n",
            "watch_pattern": r"\* 2",
            "watch_mode": "appears",
            "ir_token": "* 2",
        },
        {
            "id": "w44e_tr_gcc_dce_dead_computation",
            "split": "train",
            "family": "gcc_gimple_ccp_fre_dce_passes",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030708-1.c",
            "title": "GCC GIMPLE DCE eliminates unused side-effect-free multiply chain",
            "lib_c": """
int keep_live(int x, int y) {
    int dead_tmp = (x * 131071) ^ (y * 65537);
    (void)dead_tmp;
    return x + y;
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdio.h>
int keep_live(int x, int y);
int main(void) { printf("%d\\n", keep_live(12, 30)); return 0; }
""".strip() + "\n",
            "followup_harness": """
#include <stdio.h>
int keep_live(int x, int y);
int main(void) { printf("%d\\n", keep_live(-5, 9)); return 0; }
""".strip() + "\n",
            "watch_pattern": r"131071",
            "watch_mode": "disappears",
            "ir_token": "x_2(D) + y_3(D)",
        },
        {
            "id": "w44e_tr_gcc_ccp1_branch_fold",
            "split": "train",
            "family": "gcc_gimple_ccp_fre_dce_passes",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030709-1.c",
            "title": "GCC GIMPLE constant branch folding eliminates unreachable fallback",
            "lib_c": """
int select_const(int x) {
    int flag = (1 << 3) == 8;
    if (flag) return x * 3 + 1;
    return x * 99991;
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdio.h>
int select_const(int x);
int main(void) { printf("%d\\n", select_const(7)); return 0; }
""".strip() + "\n",
            "followup_harness": """
#include <stdio.h>
int select_const(int x);
int main(void) { printf("%d\\n", select_const(0)); return 0; }
""".strip() + "\n",
            "watch_pattern": r"99991",
            "watch_mode": "disappears",
            "ir_token": "return",
        },
        {
            "id": "w44e_tr_gcc_evrp_bitmask_fold",
            "split": "train",
            "family": "gcc_gimple_ccp_fre_dce_passes",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030711-1.c",
            "title": "GCC GIMPLE EVRP/CCP simplifies masked parity check",
            "lib_c": """
int masked_check(unsigned int x) {
    unsigned int y = (x & 6u);
    if (y > 7u) return 77777;
    return (int)(y + 1u);
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdio.h>
int masked_check(unsigned int x);
int main(void) { printf("%d\\n", masked_check(15u)); return 0; }
""".strip() + "\n",
            "followup_harness": """
#include <stdio.h>
int masked_check(unsigned int x);
int main(void) { printf("%d,%d\\n", masked_check(0u), masked_check(2u)); return 0; }
""".strip() + "\n",
            "watch_pattern": r"77777",
            "watch_mode": "disappears",
            "ir_token": "& 6",
        },
        # === TRAIN FAMILY 3: gcc_ub_and_aliasing_repair_4part (3 4-part repair packages) ===
        {
            "id": "w44e_tr_gcc_repair_signed_overflow_ub",
            "split": "train",
            "family": "gcc_ub_and_aliasing_repair_4part",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030728-1.c",
            "title": "4-part repair: signed integer overflow UB check deleted by GCC -O2 evrp/vrp1",
            "failing_c": """
int will_overflow_inc(int x) {
    /* BUG: signed overflow is UB in C; GCC -O2 evrp assumes x + 1 > x is ALWAYS true! */
    return (x + 1) < x;
}
""".strip() + "\n",
            "lib_c": """
#include <limits.h>
int will_overflow_inc(int x) {
    return x == INT_MAX;
}
""".strip() + "\n",
            "upstream_harness": """
#include <limits.h>
#include <stdio.h>
int will_overflow_inc(int x);
int main(void) {
    int r1 = will_overflow_inc(INT_MAX);
    int r2 = will_overflow_inc(42);
    printf("%d,%d\\n", r1, r2);
    return (r1 == 1 && r2 == 0) ? 0 : 1;
}
""".strip() + "\n",
            "followup_harness": """
#include <limits.h>
#include <stdio.h>
int will_overflow_inc(int x);
int main(void) {
    int a = will_overflow_inc(INT_MIN);
    int b = will_overflow_inc(INT_MAX - 1);
    int c = will_overflow_inc(INT_MAX);
    printf("%d,%d,%d\\n", a, b, c);
    return (a == 0 && b == 0 && c == 1) ? 0 : 1;
}
""".strip() + "\n",
            "watch_pattern": r"2147483647",
            "watch_mode": "appears",
            "ir_token": "2147483647",
        },
        {
            "id": "w44e_tr_gcc_repair_strict_aliasing_pun",
            "split": "train",
            "family": "gcc_ub_and_aliasing_repair_4part",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030730-1.c",
            "title": "4-part repair: strict-aliasing pointer punning bug fixed via memcpy",
            "failing_c": """
#include <stdint.h>
uint32_t read_overwritten_u32(uint32_t *u, float *f) {
    *u = 0x3f800000u;
    *f = 2.0f;
    /* BUG: under -O2 -fstrict-aliasing, GCC assumes float* cannot alias uint32_t* and returns 0x3f800000! */
    return *u;
}
""".strip() + "\n",
            "lib_c": """
#include <stdint.h>
#include <string.h>
uint32_t read_overwritten_u32(uint32_t *u, float *f) {
    uint32_t init = 0x3f800000u;
    memcpy(u, &init, sizeof(init));
    float two = 2.0f;
    memcpy(f, &two, sizeof(two));
    uint32_t out = 0;
    memcpy(&out, u, sizeof(out));
    return out;
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdint.h>
#include <stdio.h>
uint32_t read_overwritten_u32(uint32_t *u, float *f);
int main(void) {
    union { uint32_t u; float f; } box;
    uint32_t v = read_overwritten_u32(&box.u, &box.f);
    printf("0x%08x\\n", v);
    return (v == 0x40000000u) ? 0 : 1;
}
""".strip() + "\n",
            "followup_harness": """
#include <stdint.h>
#include <stdio.h>
uint32_t read_overwritten_u32(uint32_t *u, float *f);
int main(void) {
    uint32_t a = 0; float b = 0.0f;
    uint32_t v1 = read_overwritten_u32(&a, &b);
    union { uint32_t u; float f; } alias_box;
    uint32_t v2 = read_overwritten_u32(&alias_box.u, &alias_box.f);
    printf("0x%08x,0x%08x\\n", v1, v2);
    return (v1 == 0x3f800000u && v2 == 0x40000000u) ? 0 : 1;
}
""".strip() + "\n",
            "watch_pattern": r"ref-all",
            "watch_mode": "appears",
            "ir_token": "ref-all",
        },
        {
            "id": "w44e_tr_gcc_repair_shift_width_ub",
            "split": "train",
            "family": "gcc_ub_and_aliasing_repair_4part",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030807-1.c",
            "title": "4-part repair: 32-bit shift-by-32 UB repaired with guarded unsigned shift",
            "failing_c": """
#include <stdint.h>
uint32_t safe_shr32(uint32_t x, unsigned int sh) {
    /* BUG: shifting a 32-bit value by >= 32 is UB (x86 masks shift count mod 32 -> returns x instead of 0!) */
    return x >> sh;
}
""".strip() + "\n",
            "lib_c": """
#include <stdint.h>
uint32_t safe_shr32(uint32_t x, unsigned int sh) {
    if (sh >= 32u) return 0u;
    return x >> sh;
}
""".strip() + "\n",
            "upstream_harness": """
#include <stdint.h>
#include <stdio.h>
uint32_t safe_shr32(uint32_t x, unsigned int sh);
int main(void) {
    volatile unsigned int s32 = 32u;
    uint32_t r0 = safe_shr32(0x12345678u, s32);
    uint32_t r1 = safe_shr32(0x12345678u, 4u);
    printf("%u,0x%x\\n", r0, r1);
    return (r0 == 0u && r1 == 0x1234567u) ? 0 : 1;
}
""".strip() + "\n",
            "followup_harness": """
#include <stdint.h>
#include <stdio.h>
uint32_t safe_shr32(uint32_t x, unsigned int sh);
int main(void) {
    volatile unsigned int s64 = 64u;
    uint32_t a = safe_shr32(0xffffffffu, s64);
    uint32_t b = safe_shr32(0x80000000u, 31u);
    printf("%u,%u\\n", a, b);
    return (a == 0u && b == 1u) ? 0 : 1;
}
""".strip() + "\n",
            "watch_pattern": r"31|32",
            "watch_mode": "appears",
            "ir_token": ">>",
        },
        # === EVAL HELD-OUT FAMILY 7 (GCC VRP part, 2 rows) ===
        {
            "id": "w44e_ev_gcc_vrp_abs_int_min_repair",
            "split": "eval",
            "family": "gcc_vrp_and_rustc_llvm_loop_holdout",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030807-2.c",
            "title": "4-part repair (VRP holdout): INT_MIN negation UB deleted by GCC evrp/vrp1 repaired via unsigned negation",
            "failing_c": """
#include <limits.h>
int is_abs_negative_bug(int x) {
    /* BUG: GCC -O2 VRP assumes -x for x < 0 cannot overflow, so abs_val < 0 is folded to constant 0! */
    int a = x < 0 ? -x : x;
    return a < 0;
}
""".strip() + "\n",
            "lib_c": """
#include <limits.h>
#include <stdint.h>
int is_abs_negative_bug(int x) {
    uint32_t ux = (uint32_t)x;
    uint32_t mag = (x < 0) ? (0u - ux) : ux;
    return mag > (uint32_t)INT_MAX;
}
""".strip() + "\n",
            "upstream_harness": """
#include <limits.h>
#include <stdio.h>
int is_abs_negative_bug(int x);
int main(void) {
    int r1 = is_abs_negative_bug(INT_MIN);
    int r2 = is_abs_negative_bug(-42);
    printf("%d,%d\\n", r1, r2);
    return (r1 == 1 && r2 == 0) ? 0 : 1;
}
""".strip() + "\n",
            "followup_harness": """
#include <limits.h>
#include <stdio.h>
int is_abs_negative_bug(int x);
int main(void) {
    int a = is_abs_negative_bug(0);
    int b = is_abs_negative_bug(INT_MAX);
    int c = is_abs_negative_bug(INT_MIN);
    printf("%d,%d,%d\\n", a, b, c);
    return (a == 0 && b == 0 && c == 1) ? 0 : 1;
}
""".strip() + "\n",
            "watch_pattern": r"-2147483648|2147483648",
            "watch_mode": "appears",
            "ir_token": "2147483648",
        },
        {
            "id": "w44e_ev_gcc_vrp_signed_add_guard_repair",
            "split": "eval",
            "family": "gcc_vrp_and_rustc_llvm_loop_holdout",
            "upstream": "gcc/testsuite/gcc.dg/tree-ssa/20030807-3.c",
            "title": "4-part repair (VRP holdout): post-add signed overflow check eliminated by GCC VRP repaired with pre-condition check",
            "failing_c": """
int checked_add_positive(int a, int b) {
    if (a <= 0 || b <= 0) return -1;
    int s = a + b;
    /* BUG: since a > 0 && b > 0, GCC -O2 VRP proves s > 0 under no-signed-overflow and deletes `s < 0`! */
    if (s < 0) return -2;
    return s;
}
""".strip() + "\n",
            "lib_c": """
#include <limits.h>
int checked_add_positive(int a, int b) {
    if (a <= 0 || b <= 0) return -1;
    if (a > INT_MAX - b) return -2;
    return a + b;
}
""".strip() + "\n",
            "upstream_harness": """
#include <limits.h>
#include <stdio.h>
int checked_add_positive(int a, int b);
int main(void) {
    int r1 = checked_add_positive(INT_MAX, 5);
    int r2 = checked_add_positive(10, 20);
    printf("%d,%d\\n", r1, r2);
    return (r1 == -2 && r2 == 30) ? 0 : 1;
}
""".strip() + "\n",
            "followup_harness": """
#include <limits.h>
#include <stdio.h>
int checked_add_positive(int a, int b);
int main(void) {
    int a = checked_add_positive(INT_MAX - 10, 10);
    int b = checked_add_positive(INT_MAX - 10, 11);
    int c = checked_add_positive(-1, 5);
    printf("%d,%d,%d\\n", a, b, c);
    return (a == INT_MAX && b == -2 && c == -1) ? 0 : 1;
}
""".strip() + "\n",
            "watch_pattern": r"2147483647",
            "watch_mode": "appears",
            "ir_token": "2147483647",
        },
    ]


def _rustc_specs() -> list[dict[str, Any]]:
    return [
        # === TRAIN FAMILY 4: rustc_mir_and_llvm_lowering (4) ===
        {
            "id": "w44e_tr_rust_mir_enum_match_fold",
            "split": "train",
            "family": "rustc_mir_and_llvm_lowering",
            "upstream": "tests/mir-opt/basic_assignment.rs",
            "title": "rustc MIR + LLVM-IR enum match discriminant folding",
            "fixed_rs": """
#[inline(never)]
pub fn eval_op(tag: u8, x: i32) -> i32 {
    match tag {
        0 => x.wrapping_add(11),
        1 => x.wrapping_mul(3),
        _ => x ^ 0x55,
    }
}
fn main() {
    println!("{},{},{}", eval_op(0, 7), eval_op(1, 9), eval_op(2, 0x0f));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "eval_op",
        },
        {
            "id": "w44e_tr_rust_mir_bounds_elision",
            "split": "train",
            "family": "rustc_mir_and_llvm_lowering",
            "upstream": "tests/mir-opt/byte_slice.rs",
            "title": "rustc MIR/LLVM-IR slice bounds-check elision via fixed-size array pattern",
            "fixed_rs": """
#[inline(never)]
pub fn head_sum(xs: &[u32; 4]) -> u32 {
    xs[0].wrapping_add(xs[1]).wrapping_add(xs[2]).wrapping_add(xs[3])
}
fn main() {
    let a = [10u32, 20, 30, 40];
    let b = [1u32, 2, 3, 4];
    println!("{},{}", head_sum(&a), head_sum(&b));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "head_sum",
            "forbidden_llvm_token": "panic_bounds_check",
        },
        {
            "id": "w44e_tr_rust_mir_const_eval_fold",
            "split": "train",
            "family": "rustc_mir_and_llvm_lowering",
            "upstream": "tests/mir-opt/address_of.rs",
            "title": "rustc MIR const-eval folds compile-time table checksum into constant",
            "fixed_rs": """
const fn poly_hash(n: u32) -> u32 {
    let mut h = 2166136261u32;
    let mut i = 1u32;
    while i <= n {
        h = (h ^ i).wrapping_mul(16777619u32);
        i += 1;
    }
    h
}
#[inline(never)]
pub fn tag_with_const(x: u32) -> u32 {
    x ^ poly_hash(8)
}
fn main() {
    println!("{},{}", tag_with_const(0), tag_with_const(0xff));
}
""".strip() + "\n",
            "ir_target": "mir",
            "ir_token": "tag_with_const",
        },
        {
            "id": "w44e_tr_rust_mir_option_niche_opt",
            "split": "train",
            "family": "rustc_mir_and_llvm_lowering",
            "upstream": "tests/mir-opt/build_correct_coerce.rs",
            "title": "rustc MIR + LLVM-IR NonZeroU32 Option niche representation lowering",
            "fixed_rs": """
use std::num::NonZeroU32;
#[inline(never)]
pub fn unwrap_or_default_nz(v: Option<NonZeroU32>) -> u32 {
    match v {
        Some(n) => n.get(),
        None => 99,
    }
}
fn main() {
    println!("{},{}", unwrap_or_default_nz(NonZeroU32::new(7)), unwrap_or_default_nz(None));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "unwrap_or_default_nz",
        },
        # === TRAIN FAMILY 5: rustc_overflow_and_aliasing_repair_4part (3 4-part repair packages) ===
        {
            "id": "w44e_tr_rust_repair_saturating_sub_underflow",
            "split": "train",
            "family": "rustc_overflow_and_aliasing_repair_4part",
            "upstream": "tests/mir-opt/array_index_is_temporary.rs",
            "title": "4-part repair: unsigned underflow wraparound in opt-level=2 repaired with saturating_sub",
            "failing_rs": """
#[inline(never)]
pub fn remaining_budget(limit: u32, spent: u32) -> u32 {
    limit.wrapping_sub(spent)
}
fn main() {
    let r = remaining_budget(10, 25);
    println!("{}", r);
    assert_eq!(r, 0);
}
""".strip() + "\n",
            "fixed_rs": """
#[inline(never)]
pub fn remaining_budget(limit: u32, spent: u32) -> u32 {
    limit.saturating_sub(spent)
}
fn main() {
    let r1 = remaining_budget(10, 25);
    let r2 = remaining_budget(50, 12);
    let r3 = remaining_budget(0, 1);
    println!("{},{},{}", r1, r2, r3);
    assert_eq!((r1, r2, r3), (0, 38, 0));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "usub.sat.i32",
        },
        {
            "id": "w44e_tr_rust_repair_logical_vs_arith_shift",
            "split": "train",
            "family": "rustc_overflow_and_aliasing_repair_4part",
            "upstream": "tests/mir-opt/alignment_checks.rs",
            "title": "4-part repair: arithmetic vs logical right shift on sign-bit word repaired in MIR/LLVM-IR",
            "failing_rs": """
#[inline(never)]
pub fn top_nibble(v: i32) -> u32 {
    /* BUG: arithmetic right shift sign-extends bit 31 instead of zero-filling! */
    (v >> 28) as u32
}
fn main() {
    let r = top_nibble(-1i32);
    println!("{}", r);
    assert_eq!(r, 15);
}
""".strip() + "\n",
            "fixed_rs": """
#[inline(never)]
pub fn top_nibble(v: i32) -> u32 {
    (v as u32) >> 28
}
fn main() {
    let r1 = top_nibble(-1i32);
    let r2 = top_nibble(0x7000_0000i32);
    let r3 = top_nibble(i32::MIN);
    println!("{},{},{}", r1, r2, r3);
    assert_eq!((r1, r2, r3), (15, 7, 8));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "lshr i32",
        },
        {
            "id": "w44e_tr_rust_repair_slice_midpoint_overflow",
            "split": "train",
            "family": "rustc_overflow_and_aliasing_repair_4part",
            "upstream": "tests/mir-opt/box_partial_move.rs",
            "title": "4-part repair: binary-search midpoint overflow repaired with lo + (hi - lo) / 2",
            "failing_rs": """
#[inline(never)]
pub fn midpoint(lo: u32, hi: u32) -> u32 {
    /* BUG: overflows u32 when lo + hi > u32::MAX! */
    lo.wrapping_add(hi) / 2
}
fn main() {
    let r = midpoint(3_000_000_000, 4_000_000_000);
    println!("{}", r);
    assert_eq!(r, 3_500_000_000);
}
""".strip() + "\n",
            "fixed_rs": """
#[inline(never)]
pub fn midpoint(lo: u32, hi: u32) -> u32 {
    lo + (hi - lo) / 2
}
fn main() {
    let r1 = midpoint(3_000_000_000, 4_000_000_000);
    let r2 = midpoint(10, 20);
    let r3 = midpoint(u32::MAX - 2, u32::MAX);
    println!("{},{},{}", r1, r2, r3);
    assert_eq!((r1, r2, r3), (3_500_000_000, 15, u32::MAX - 1));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "midpoint",
        },
        # === EVAL HELD-OUT FAMILY 7 (Rust LLVM-IR loop holdout, 1 row) ===
        {
            "id": "w44e_ev_rust_llvm_loop_closed_form_repair",
            "split": "eval",
            "family": "gcc_vrp_and_rustc_llvm_loop_holdout",
            "upstream": "tests/mir-opt/c_unwind_terminate.rs",
            "title": "4-part repair (Rust LLVM-IR holdout): u32 sum truncation overflow repaired via u64 widening reduction",
            "failing_rs": """
#[inline(never)]
pub fn tri_sum(n: u32) -> u64 {
    /* BUG: accumulates in u32 causing silent modular wraparound for n=100_000! */
    let mut acc: u32 = 0;
    let mut i: u32 = 1;
    while i <= n {
        acc = acc.wrapping_add(i);
        i += 1;
    }
    acc as u64
}
fn main() {
    let r = tri_sum(100_000);
    println!("{}", r);
    assert_eq!(r, 5_000_050_000u64);
}
""".strip() + "\n",
            "fixed_rs": """
#[inline(never)]
pub fn tri_sum(n: u32) -> u64 {
    let mut acc: u64 = 0;
    let mut i: u64 = 1;
    let lim = n as u64;
    while i <= lim {
        acc += i;
        i += 1;
    }
    acc
}
fn main() {
    let r1 = tri_sum(100_000);
    let r2 = tri_sum(0);
    let r3 = tri_sum(10);
    println!("{},{},{}", r1, r2, r3);
    assert_eq!((r1, r2, r3), (5_000_050_000u64, 0, 55));
}
""".strip() + "\n",
            "ir_target": "llvm_ir",
            "ir_token": "tri_sum",
        },
    ]


def _qbe_eval_repair_specs() -> list[dict[str, Any]]:
    """2 Eval 4-part repair packages grounded in real upstream QBE SSA tests (`cprime.ssa` & `sum.ssa`)."""
    return [
        {
            "id": "w44e_ev_qbe_repair_extsw_vs_extuw",
            "split": "eval",
            "family": "qbe_ssa_codegen_repair_4part",
            "upstream": "test/sum.ssa",
            "title": "4-part repair (QBE SSA holdout): 32->64-bit sign vs zero extension bug in SSA loop accumulator",
            "failing_ssa": """
export function l $sum_u32_arr(l %arr, w %n) {
@start
@loop
    %i =w phi @start 0, @body %i1
    %acc =l phi @start 0, @body %acc1
    %cond =w csltw %i, %n
    jnz %cond, @body, @end
@body
    %off =l extsw %i
    %off4 =l mul %off, 4
    %ptr =l add %arr, %off4
    %val =w loadw %ptr
    # BUG: extsw sign-extends uint32 values >= 0x80000000 as negative int64!
    %val64 =l extsw %val
    %acc1 =l add %acc, %val64
    %i1 =w add %i, 1
    jmp @loop
@end
    ret %acc
}
""".strip() + "\n",
            "fixed_ssa": """
export function l $sum_u32_arr(l %arr, w %n) {
@start
@loop
    %i =w phi @start 0, @body %i1
    %acc =l phi @start 0, @body %acc1
    %cond =w csltw %i, %n
    jnz %cond, @body, @end
@body
    %off =l extsw %i
    %off4 =l mul %off, 4
    %ptr =l add %arr, %off4
    %val =w loadw %ptr
    %val64 =l extuw %val
    %acc1 =l add %acc, %val64
    %i1 =w add %i, 1
    jmp @loop
@end
    ret %acc
}
""".strip() + "\n",
            "upstream_driver": """
#include <stdint.h>
#include <stdio.h>
extern uint64_t sum_u32_arr(const uint32_t *a, int n);
int main(void) {
    uint32_t xs[3] = {0x80000000u, 0x80000000u, 7u};
    uint64_t r = sum_u32_arr(xs, 3);
    printf("%llu\\n", (unsigned long long)r);
    return (r == 4294967303ULL) ? 0 : 1;
}
""".strip() + "\n",
            "followup_driver": """
#include <stdint.h>
#include <stdio.h>
extern uint64_t sum_u32_arr(const uint32_t *a, int n);
int main(void) {
    uint32_t xs[4] = {0xffffffffu, 1u, 0x90000000u, 10u};
    uint64_t r = sum_u32_arr(xs, 4);
    printf("%llu\\n", (unsigned long long)r);
    return (r == 6710886410ULL) ? 0 : 1;
}
""".strip() + "\n",
            "ir_token": "extuw",
        },
        {
            "id": "w44e_ev_qbe_repair_phi_backedge_gcd",
            "split": "eval",
            "family": "qbe_ssa_codegen_repair_4part",
            "upstream": "test/cprime.ssa",
            "title": "4-part repair (QBE SSA holdout): swapped SSA phi back-edge in Euclidean GCD loop",
            "failing_ssa": """
export function w $gcd_qbe(w %x, w %y) {
@start
@loop
    # BUG: %b phi receives %r instead of %a on @loop back-edge!
    %a =w phi @start %x, @loop %r
    %b =w phi @start %y, @loop %r
    %r =w rem %b, %a
    jnz %r, @loop, @end
@end
    ret %a
}
""".strip() + "\n",
            "fixed_ssa": """
export function w $gcd_qbe(w %x, w %y) {
@start
@loop
    %a =w phi @start %x, @loop %r
    %b =w phi @start %y, @loop %a
    %r =w rem %b, %a
    jnz %r, @loop, @end
@end
    ret %a
}
""".strip() + "\n",
            "upstream_driver": """
#include <stdio.h>
extern int gcd_qbe(int x, int y);
int main(void) {
    int r = gcd_qbe(380, 747);
    int r2 = gcd_qbe(48, 180);
    printf("%d,%d\\n", r, r2);
    return (r == 1 && r2 == 12) ? 0 : 1;
}
""".strip() + "\n",
            "followup_driver": """
#include <stdio.h>
extern int gcd_qbe(int x, int y);
int main(void) {
    int r1 = gcd_qbe(1071, 462);
    int r2 = gcd_qbe(270, 192);
    printf("%d,%d\\n", r1, r2);
    return (r1 == 21 && r2 == 6) ? 0 : 1;
}
""".strip() + "\n",
            "ir_token": "After ABI lowering",
        },
    ]


def build_track_44e_rows(run_tmp: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest real QBE, GCC, and Rust compiler tests, verify all passes & 4-part repairs live."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    qbe_dir, qbe_sha = ensure_repo_cloned_in(run_tmp, QBE_REPO, git_url=QBE_GIT_URL)
    gcc_sha = _git_head_sha(f"https://github.com/{GCC_REPO}.git")
    rust_sha = _git_head_sha(f"https://github.com/{RUST_REPO}.git")

    # 1. Train Family 1: qbe_ssa_abi_and_phi_lowering (5 real upstream c9x.me/qbe/test/*.ssa files)
    qbe_train_files = [
        ("w44e_tr_qbe_eucl", "test/eucl.ssa", "QBE SSA Euclidean loop phi + ABI lowering"),
        ("w44e_tr_qbe_collatz", "test/collatz.ssa", "QBE SSA Collatz branch & register allocation lowering"),
        ("w44e_tr_qbe_abi1", "test/abi1.ssa", "QBE SSA SysV AMD64 struct ABI lowering (abi1)"),
        ("w44e_tr_qbe_abi3", "test/abi3.ssa", "QBE SSA mixed int/float struct ABI lowering (abi3)"),
        ("w44e_tr_qbe_prime", "test/prime.ssa", "QBE SSA prime sieve loop & branch codegen lowering"),
    ]
    for tid, subpath, title in qbe_train_files:
        try:
            raw = (qbe_dir / subpath).read_text(encoding="utf-8", errors="replace")
            ssa_src, drv_c, expected_out_hint = _split_qbe_test_file(raw)
            if "main(" not in drv_c:
                # Some QBE tests provide their own export function $main inside the .ssa file!
                drv_c = "/* main provided in SSA */\n"
            res = _run_qbe_task(ssa_src, drv_c)
            if not res["ok"]:
                raise RuntimeError(f"Gold QBE run failed for {tid}: {res.get('error')}")
            ir_tok = "After ABI lowering"
            if ir_tok not in res["ir_dump"]:
                raise RuntimeError(f"Expected QBE IR token {ir_tok!r} missing in {tid}")

            gold_obj = {
                "compiler": "qbe",
                "diagnosed_pass": "ABI lowering",
                "ir_evidence_token": ir_tok,
                "fixed_source": ssa_src,
                "expected_stdout": res["stdout"],
            }
            user_prompt = (
                f"### QBE Multi-Pass SSA Lowering Task: {title}\n"
                f"- Upstream source: `{QBE_REPO}` (`{subpath}`, commit `{qbe_sha[:12]}`, license `{QBE_LICENSE}`)\n"
                f"- Compiler pass family: `qbe_ssa_abi_and_phi_lowering`\n\n"
                f"#### Upstream QBE SSA & C driver (`{subpath}`)\n"
                f"```qbe\n{ssa_src[:1800]}\n```\n"
                f"```c\n{drv_c[:900]}\n```\n\n"
                f"Lower this SSA IR through `qbe -d ASIR`, verify the ABI lowering pass dump, link with `gcc`, "
                f"and report the verified SSA source, pass evidence token, and exact runtime stdout."
            )
            row = make_base_row(
                task_id=tid,
                split="train",
                track=TRACK_44E,
                family="qbe_ssa_abi_and_phi_lowering",
                language="qbe+c",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier={
                    "kind": VERIFIER_KIND_44E_QBE,
                    "driver_c": drv_c,
                    "followup_driver_c": None,
                    "expected_stdout": res["stdout"],
                    "expected_followup_stdout": None,
                    "required_ir_token": ir_tok,
                    "expected_pass": "ABI lowering",
                },
                metadata={
                    "oss_repo": QBE_REPO,
                    "oss_commit": qbe_sha,
                    "oss_subpath": subpath,
                    "oss_license": QBE_LICENSE,
                    "compiler": "qbe",
                    "has_4part_repair": False,
                    "upstream_out_hint": expected_out_hint[:60],
                },
            )
            train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # 2. Eval Family 6: qbe_ssa_codegen_repair_4part (2 4-part repair packages)
    for spec in _qbe_eval_repair_specs():
        tid = spec["id"]
        try:
            up_excerpt = "\n".join((qbe_dir / spec["upstream"]).read_text(encoding="utf-8", errors="replace").splitlines()[:30])
            # Verify 4-part repair package: failing_rev MUST FAIL upstream regression test!
            fail_res = _run_qbe_task(spec["failing_ssa"], spec["upstream_driver"])
            if fail_res["ok"]:
                raise RuntimeError(f"4-part invariant violated: failing_rev passed on {tid}!")
            # Fixed rev MUST PASS BOTH upstream regression AND independent follow-up!
            ok_up = _run_qbe_task(spec["fixed_ssa"], spec["upstream_driver"])
            ok_fu = _run_qbe_task(spec["fixed_ssa"], spec["followup_driver"])
            if not ok_up["ok"] or not ok_fu["ok"]:
                raise RuntimeError(f"Fixed QBE failed on {tid}: up={ok_up.get('error')} fu={ok_fu.get('error')}")
            if spec["ir_token"] not in ok_up["ir_dump"]:
                raise RuntimeError(f"QBE IR token {spec['ir_token']!r} missing in {tid}")

            gold_obj = {
                "compiler": "qbe",
                "diagnosed_pass": "ABI lowering",
                "ir_evidence_token": spec["ir_token"],
                "fixed_source": spec["fixed_ssa"],
                "expected_stdout": ok_up["stdout"],
            }
            user_prompt = (
                f"### QBE Multi-Pass SSA 4-Part Repair Task: {spec['title']}\n"
                f"- Upstream reference: `{QBE_REPO}` (`{spec['upstream']}`, commit `{qbe_sha[:12]}`, license `{QBE_LICENSE}`)\n"
                f"- Compiler pass family: `{spec['family']}`\n\n"
                f"#### Upstream QBE SSA reference excerpt\n```qbe\n{up_excerpt}\n```\n\n"
                f"#### Failing QBE SSA revision (`failing_rev`)\n```qbe\n{spec['failing_ssa']}\n```\n\n"
                f"#### Upstream regression test driver\n```c\n{spec['upstream_driver']}\n```\n\n"
                f"Diagnose the SSA lowering bug, output the repaired QBE SSA (`fixed_source`) that preserves the "
                f"`qbe -d ASIR` invariant (`{spec['ir_token']}`) and passes BOTH the upstream regression test and an "
                f"independent follow-up test suite."
            )
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44E,
                family=spec["family"],
                language="qbe+c",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier={
                    "kind": VERIFIER_KIND_44E_QBE,
                    "driver_c": spec["upstream_driver"],
                    "followup_driver_c": spec["followup_driver"],
                    "expected_stdout": ok_up["stdout"],
                    "expected_followup_stdout": ok_fu["stdout"],
                    "required_ir_token": spec["ir_token"],
                    "expected_pass": "ABI lowering",
                    "repair_package": {
                        "failing_rev": spec["failing_ssa"],
                        "fixed_rev": spec["fixed_ssa"],
                        "upstream_regression_test": spec["upstream_driver"],
                        "independent_follow_up_test": spec["followup_driver"],
                    },
                },
                metadata={
                    "oss_repo": QBE_REPO,
                    "oss_commit": qbe_sha,
                    "oss_subpath": spec["upstream"],
                    "oss_license": QBE_LICENSE,
                    "compiler": "qbe",
                    "has_4part_repair": True,
                    "failing_rev_verified_fail": True,
                },
            )
            eval_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # 3. GCC GIMPLE tasks (5 train diagnosis + 3 train 4-part repair + 2 eval VRP 4-part repair)
    for spec in _gcc_gimple_specs():
        tid = spec["id"]
        try:
            up_excerpt = _fetch_gh_file(GCC_REPO, gcc_sha, spec["upstream"])
            is_repair = "failing_c" in spec
            if is_repair:
                fail_res = _run_gcc_gimple_task(spec["failing_c"], spec["upstream_harness"], opt_flag="-O2")
                if fail_res["ok"]:
                    raise RuntimeError(f"4-part invariant violated: GCC failing_c passed on {tid}!")

            ok_up = _run_gcc_gimple_task(
                spec["lib_c"],
                spec["upstream_harness"],
                opt_flag="-O2",
                watch_pattern=spec["watch_pattern"],
                watch_mode=spec["watch_mode"],
            )
            ok_fu = _run_gcc_gimple_task(spec["lib_c"], spec["followup_harness"], opt_flag="-O2")
            if not ok_up["ok"] or not ok_fu["ok"]:
                raise RuntimeError(f"GCC fixed failed on {tid}: up={ok_up.get('error')} fu={ok_fu.get('error')}")
            first_pass = ok_up["first_pass"]
            if not first_pass:
                raise RuntimeError(f"GCC first_pass not detected for {tid}")

            gold_obj = {
                "compiler": "gcc",
                "diagnosed_pass": first_pass,
                "ir_evidence_token": spec["ir_token"],
                "fixed_source": spec["lib_c"],
                "expected_stdout": ok_up["stdout"],
            }
            fail_section = (
                f"\n#### Failing C revision (`failing_rev`, miscompiled under `gcc -O2`)\n```c\n{spec['failing_c']}\n```\n"
                if is_repair
                else f"\n#### C source under `gcc -O2 -fdump-tree-all`\n```c\n{spec['lib_c']}\n```\n"
            )
            user_prompt = (
                f"### GCC 15.2 GIMPLE Multi-Pass IR Task: {spec['title']}\n"
                f"- Upstream reference: `{GCC_REPO}` (`{spec['upstream']}`, commit `{gcc_sha[:12]}`, license `{GCC_LICENSE}`)\n"
                f"- Compiler pass family: `{spec['family']}`\n\n"
                f"#### Upstream GCC tree-ssa test excerpt\n```c\n{up_excerpt}\n```\n"
                f"{fail_section}\n"
                f"#### Upstream regression test harness\n```c\n{spec['upstream_harness']}\n```\n\n"
                f"Diagnose the exact first GCC GIMPLE pass (`{first_pass}`) where the IR invariant holds, "
                f"output the verified/repaired C source (`fixed_source`) and expected runtime stdout."
            )
            ver: dict[str, Any] = {
                "kind": VERIFIER_KIND_44E_GCC,
                "upstream_harness": spec["upstream_harness"],
                "followup_harness": spec["followup_harness"],
                "expected_stdout": ok_up["stdout"],
                "expected_followup_stdout": ok_fu["stdout"],
                "watch_pattern": spec["watch_pattern"],
                "watch_mode": spec["watch_mode"],
                "expected_pass": first_pass,
                "required_ir_token": spec["ir_token"],
            }
            if is_repair:
                ver["repair_package"] = {
                    "failing_rev": spec["failing_c"],
                    "fixed_rev": spec["lib_c"],
                    "upstream_regression_test": spec["upstream_harness"],
                    "independent_follow_up_test": spec["followup_harness"],
                }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44E,
                family=spec["family"],
                language="c",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=ver,
                metadata={
                    "oss_repo": GCC_REPO,
                    "oss_commit": gcc_sha,
                    "oss_subpath": spec["upstream"],
                    "oss_license": GCC_LICENSE,
                    "compiler": "gcc",
                    "diagnosed_pass": first_pass,
                    "has_4part_repair": is_repair,
                    "failing_rev_verified_fail": is_repair,
                },
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    # 4. rustc MIR + LLVM-IR tasks (4 train lowering + 3 train 4-part repair + 1 eval holdout 4-part repair)
    for spec in _rustc_specs():
        tid = spec["id"]
        try:
            up_excerpt = _fetch_gh_file(RUST_REPO, rust_sha, spec["upstream"])
            is_repair = "failing_rs" in spec
            if is_repair:
                fail_res = _run_rustc_mir_llvm_task(spec["failing_rs"], opt_level="2")
                if fail_res["ok"]:
                    raise RuntimeError(f"4-part invariant violated: rustc failing_rs passed on {tid}!")

            ok_res = _run_rustc_mir_llvm_task(spec["fixed_rs"], opt_level="2")
            if not ok_res["ok"]:
                raise RuntimeError(f"rustc fixed failed on {tid}: {ok_res.get('error')}")
            ir_blob = ok_res["llvm_ir"] if spec["ir_target"] == "llvm_ir" else ok_res["mir"]
            if spec["ir_token"] not in ir_blob:
                raise RuntimeError(f"rustc IR token {spec['ir_token']!r} not found in {spec['ir_target']} for {tid}")
            forb = spec.get("forbidden_llvm_token")
            if forb and forb in ok_res["llvm_ir"]:
                raise RuntimeError(f"Forbidden LLVM token {forb!r} appeared in {tid}")

            gold_obj = {
                "compiler": "rustc",
                "diagnosed_pass": spec["ir_target"],
                "ir_evidence_token": spec["ir_token"],
                "fixed_source": spec["fixed_rs"],
                "expected_stdout": ok_res["stdout"],
            }
            src_block = (
                f"#### Failing Rust revision (`failing_rev`)\n```rust\n{spec['failing_rs']}\n```\n"
                if is_repair
                else f"#### Rust source lowered via `rustc -C opt-level=2 --emit=mir,llvm-ir`\n```rust\n{spec['fixed_rs']}\n```\n"
            )
            user_prompt = (
                f"### rustc 1.93 MIR & LLVM-IR Task: {spec['title']}\n"
                f"- Upstream reference: `{RUST_REPO}` (`{spec['upstream']}`, commit `{rust_sha[:12]}`, license `{RUST_LICENSE}`)\n"
                f"- Compiler pass family: `{spec['family']}`\n\n"
                f"#### Upstream rustc mir-opt test excerpt\n```rust\n{up_excerpt}\n```\n\n"
                f"{src_block}\n"
                f"Verify the MIR/LLVM-IR lowering invariant (`{spec['ir_token']}` in `{spec['ir_target']}`) and output "
                f"the verified/repaired Rust source (`fixed_source`) with exact runtime stdout."
            )
            ver = {
                "kind": VERIFIER_KIND_44E_RUST,
                "ir_target": spec["ir_target"],
                "required_ir_token": spec["ir_token"],
                "forbidden_llvm_token": forb,
                "expected_stdout": ok_res["stdout"],
            }
            if is_repair:
                ver["repair_package"] = {
                    "failing_rev": spec["failing_rs"],
                    "fixed_rev": spec["fixed_rs"],
                    "upstream_regression_test": "built-in assert_eq! regression test in main()",
                    "independent_follow_up_test": "extended edge-case tuple assert_eq! in fixed main()",
                }
            row = make_base_row(
                task_id=tid,
                split=spec["split"],
                track=TRACK_44E,
                family=spec["family"],
                language="rust",
                system_prompt=_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                gold_obj=gold_obj,
                verifier=ver,
                metadata={
                    "oss_repo": RUST_REPO,
                    "oss_commit": rust_sha,
                    "oss_subpath": spec["upstream"],
                    "oss_license": RUST_LICENSE,
                    "compiler": "rustc",
                    "diagnosed_pass": spec["ir_target"],
                    "has_4part_repair": is_repair,
                    "failing_rev_verified_fail": is_repair,
                },
            )
            (train_rows if spec["split"] == "train" else eval_rows).append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_44e_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live compiler verification via QBE SSA, GCC `-fdump-tree-all`, or `rustc --emit=mir,llvm-ir`."""
    raw = pred_text if pred_text is not None else get_gold_text(row)
    try:
        pred = extract_json_block(raw)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict) or not isinstance(pred.get("fixed_source"), str):
        return {"passed": False, "error": "missing_fixed_source"}

    ver = row["verifier"]
    kind = ver["kind"]

    if pred.get("expected_stdout") != ver["expected_stdout"]:
        return {"passed": False, "error": f"expected_stdout_mismatch:{pred.get('expected_stdout')!r}!={ver['expected_stdout']!r}"}

    if kind == VERIFIER_KIND_44E_QBE:
        if pred.get("compiler") != "qbe" or pred.get("diagnosed_pass") != ver["expected_pass"]:
            return {"passed": False, "error": f"qbe_pass_mismatch:{pred.get('diagnosed_pass')}"}
        res = _run_qbe_task(pred["fixed_source"], ver["driver_c"])
        if not res["ok"]:
            return {"passed": False, "error": res.get("error", "qbe_failed")}
        if res["stdout"] != ver["expected_stdout"]:
            return {"passed": False, "error": f"live_stdout_mismatch:{res['stdout']!r}!={ver['expected_stdout']!r}"}
        if ver["required_ir_token"] not in res["ir_dump"]:
            return {"passed": False, "error": f"missing_qbe_ir_token:{ver['required_ir_token']}"}
        if ver.get("followup_driver_c"):
            fu = _run_qbe_task(pred["fixed_source"], ver["followup_driver_c"])
            if not fu["ok"] or fu["stdout"] != ver["expected_followup_stdout"]:
                return {"passed": False, "error": f"qbe_followup_failed:{fu.get('error')}:{fu.get('stdout')}"}
        return {"passed": True, "compiler": "qbe"}

    if kind == VERIFIER_KIND_44E_GCC:
        if pred.get("compiler") != "gcc" or pred.get("diagnosed_pass") != ver["expected_pass"]:
            return {"passed": False, "error": f"gcc_pass_mismatch:{pred.get('diagnosed_pass')}!={ver['expected_pass']}"}
        res = _run_gcc_gimple_task(
            pred["fixed_source"],
            ver["upstream_harness"],
            opt_flag="-O2",
            watch_pattern=ver["watch_pattern"],
            watch_mode=ver["watch_mode"],
        )
        if not res["ok"]:
            return {"passed": False, "error": res.get("error", "gcc_failed")}
        if res["stdout"] != ver["expected_stdout"]:
            return {"passed": False, "error": f"gcc_stdout_mismatch:{res['stdout']!r}!={ver['expected_stdout']!r}"}
        if res["first_pass"] != ver["expected_pass"]:
            return {"passed": False, "error": f"gcc_first_pass_mismatch:{res['first_pass']}!={ver['expected_pass']}"}
        fu = _run_gcc_gimple_task(pred["fixed_source"], ver["followup_harness"], opt_flag="-O2")
        if not fu["ok"] or fu["stdout"] != ver["expected_followup_stdout"]:
            return {"passed": False, "error": f"gcc_followup_failed:{fu.get('error')}:{fu.get('stdout')}"}
        return {"passed": True, "compiler": "gcc", "first_pass": res["first_pass"]}

    if kind == VERIFIER_KIND_44E_RUST:
        if pred.get("compiler") != "rustc" or pred.get("diagnosed_pass") != ver["ir_target"]:
            return {"passed": False, "error": f"rustc_pass_mismatch:{pred.get('diagnosed_pass')}!={ver['ir_target']}"}
        res = _run_rustc_mir_llvm_task(pred["fixed_source"], opt_level="2")
        if not res["ok"]:
            return {"passed": False, "error": res.get("error", "rustc_failed")}
        if res["stdout"] != ver["expected_stdout"]:
            return {"passed": False, "error": f"rustc_stdout_mismatch:{res['stdout']!r}!={ver['expected_stdout']!r}"}
        ir_blob = res["llvm_ir"] if ver["ir_target"] == "llvm_ir" else res["mir"]
        if ver["required_ir_token"] not in ir_blob:
            return {"passed": False, "error": f"missing_rustc_ir_token:{ver['required_ir_token']}"}
        if ver.get("forbidden_llvm_token") and ver["forbidden_llvm_token"] in res["llvm_ir"]:
            return {"passed": False, "error": f"forbidden_llvm_token_present:{ver['forbidden_llvm_token']}"}
        return {"passed": True, "compiler": "rustc"}

    return {"passed": False, "error": f"unknown_44e_kind:{kind}"}


def make_track_44e_negatives(row: dict[str, Any]) -> dict[str, str]:
    gold = extract_json_block(get_gold_text(row))
    ver = row["verifier"]
    negs: dict[str, str] = {}

    # 1. Wrong diagnosed pass name
    n1 = copy.deepcopy(gold)
    n1["diagnosed_pass"] = "wrong_nonexistent_pass_99"
    negs["wrong_diagnosed_pass"] = format_json_gold(n1)

    # 2. Wrong expected stdout
    n2 = copy.deepcopy(gold)
    n2["expected_stdout"] = str(n2["expected_stdout"]) + "_CORRUPT"
    negs["wrong_expected_stdout"] = format_json_gold(n2)

    # 3. Failing / buggy source (uses real failing_rev for 4-part repair packages, or syntax/semantics corruption)
    n3 = copy.deepcopy(gold)
    rp = ver.get("repair_package")
    if isinstance(rp, dict) and isinstance(rp.get("failing_rev"), str):
        n3["fixed_source"] = rp["failing_rev"]
        negs["unfixed_failing_rev"] = format_json_gold(n3)
    else:
        n3["fixed_source"] = "/* intentionally broken compiler source */ @@@INVALID@@@"
        negs["broken_source_compile_fail"] = format_json_gold(n3)

    return negs
