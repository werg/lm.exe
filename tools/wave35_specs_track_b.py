#!/usr/bin/env python3
"""Track B specs for Wave 35 (`wave35-bytecode-vm-compilers`):
Real-OSS Bytecode VMs, Stack Machines & Mini-Compilers across 6 languages
(C, Rust, Go, Python, TypeScript, Forth/gforth) — 54 train / 12 eval = 66 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave35_compilers_interpreters_vms import (
    TRACK_B_NAME,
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
# C (9 train + 2 eval):
#   Train 1: dmatlack/chip8 (MIT) — CHIP-8 bytecode VM
#   Train 2: anh-dong223/VM-machine-in-C (MIT) — 16-bit LC-3 VM
#   Eval:    sayon/dwarf-vm (MIT) — Stack bytecode VM
# ===========================================================================

def _build_c_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: dmatlack/chip8 (MIT) ---
    repo1 = "dmatlack/chip8"
    c8_h = read_repo_file("c", repo1, "chip8.h")
    c8_c = read_repo_file("c", repo1, "chip8.c")

    def c8_ws(main_c: str) -> dict[str, str]:
        return {"chip8.h": c8_h, "chip8.c": c8_c, "main.c": main_c}

    # B-c-01 (exec): CHIP-8 register arithmetic, carry flag VF, shift, and BCD memory store (FX33)
    _safe_add(train, errors, "w35_b_c_chip8_01", lambda: build_exec_row(
        task_id="w35_b_c_chip8_01",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["chip8.h", "chip8.c"],
        workspace_files=c8_ws("""#include <stdio.h>
#include "chip8.h"

extern uint8_t memory[MEM_SIZE];
extern uint8_t V[16];
extern uint16_t I;
extern uint16_t PC;

static void emit(uint16_t addr, uint16_t op) {
    memory[addr] = (uint8_t)(op >> 8);
    memory[addr + 1] = (uint8_t)(op & 0xFF);
}

int main(void) {
    chip8_initialize();
    uint16_t prog[] = {
        0x60C8, // LD V0, 200
        0x6150, // LD V1, 80
        0x8014, // ADD V0, V1 -> V0 = 24, VF = 1 (280 > 255)
        0x62EA, // LD V2, 234
        0xA300, // LD I, 0x300
        0xF233, // BCD V2 -> mem[0x300..0x302] = {2, 3, 4}
        0xF265, // LD V0..V2, [I] -> V0=2, V1=3, V2=4
    };
    for (int k = 0; k < 7; k++) emit(0x200 + k * 2, prog[k]);
    for (int k = 0; k < 3; k++) chip8_emulatecycle();
    int v0_after_add = V[0], vf_after_add = V[0xF];
    for (int k = 0; k < 4; k++) chip8_emulatecycle();
    printf("{\\"v0_add\\":%d,\\"vf_carry\\":%d,\\"bcd\\":[%d,%d,%d],\\"reloaded\\":[%d,%d,%d],\\"pc\\":%d}\\n",
           v0_after_add, vf_after_add,
           memory[0x300], memory[0x301], memory[0x302],
           V[0], V[1], V[2], PC);
    return 0;
}
"""),
        run_config={"c_sources": ["chip8.c", "main.c"]},
        schema_description='JSON object with ints `v0_add`, `vf_carry`, `pc` and 3-int lists `bcd`, `reloaded`.',
        subtopic="chip8_alu_bcd_trace",
    ))

    # B-c-02 (exec): CHIP-8 subroutine CALL/RET stack discipline & conditional skip loop
    _safe_add(train, errors, "w35_b_c_chip8_02", lambda: build_exec_row(
        task_id="w35_b_c_chip8_02",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["chip8.h", "chip8.c"],
        workspace_files=c8_ws("""#include <stdio.h>
#include "chip8.h"

extern uint8_t memory[MEM_SIZE];
extern uint8_t V[16];
extern uint16_t PC, SP;

static void emit(uint16_t addr, uint16_t op) {
    memory[addr] = (uint8_t)(op >> 8);
    memory[addr + 1] = (uint8_t)(op & 0xFF);
}

int main(void) {
    chip8_initialize();
    // Main at 0x200: V0 = 0 (sum), V1 = 5 (counter), loop calling sub at 0x220
    emit(0x200, 0x6000); // V0 = 0
    emit(0x202, 0x6105); // V1 = 5
    emit(0x204, 0x2220); // CALL 0x220
    emit(0x206, 0x3100); // SE V1, 0 (skip jump if done)
    emit(0x208, 0x1204); // JP 0x204
    emit(0x20A, 0x6277); // V2 = 0x77 (done sentinel)
    // Sub at 0x220: V0 += V1; V1 += 0xFF (-1); RET
    emit(0x220, 0x8014); // V0 += V1
    emit(0x222, 0x71FF); // V1 -= 1
    emit(0x224, 0x00EE); // RET

    int steps = 0;
    while (PC != 0x20C && steps < 100) {
        chip8_emulatecycle();
        steps++;
    }
    printf("{\\"sum\\":%d,\\"counter\\":%d,\\"sentinel\\":%d,\\"sp\\":%d,\\"steps\\":%d}\\n",
           V[0], V[1], V[2], SP, steps);
    return 0;
}
"""),
        run_config={"c_sources": ["chip8.c", "main.c"]},
        schema_description='JSON object with ints `sum`, `counter`, `sentinel`, `sp`, `steps`.',
        subtopic="chip8_call_ret_loop",
    ))

    # B-c-03 (exec): CHIP-8 sprite XOR drawing & pixel collision detection (DXYN)
    _safe_add(train, errors, "w35_b_c_chip8_03", lambda: build_exec_row(
        task_id="w35_b_c_chip8_03",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["chip8.h", "chip8.c"],
        workspace_files=c8_ws("""#include <stdio.h>
#include "chip8.h"

extern uint8_t memory[MEM_SIZE];
extern uint8_t V[16];
extern uint8_t gfx[GFX_ROWS][GFX_COLS];

static void emit(uint16_t addr, uint16_t op) {
    memory[addr] = (uint8_t)(op >> 8);
    memory[addr + 1] = (uint8_t)(op & 0xFF);
}

static int count_pixels(void) {
    int c = 0;
    for (int r = 0; r < GFX_ROWS; r++)
        for (int k = 0; k < GFX_COLS; k++)
            if (gfx[r][k]) c++;
    return c;
}

int main(void) {
    chip8_initialize();
    memory[0x300] = 0xF0; // 4 bits on
    memory[0x301] = 0x90; // 2 bits on
    emit(0x200, 0xA300); // I = 0x300
    emit(0x202, 0x6004); // V0 = 4
    emit(0x204, 0x6102); // V1 = 2
    emit(0x206, 0xD012); // DRW V0, V1, 2 -> 6 pixels on, VF=0
    emit(0x208, 0xD012); // DRW V0, V1, 2 again -> XOR erases all, VF=1
    for (int i = 0; i < 4; i++) chip8_emulatecycle();
    int px1 = count_pixels(), col1 = V[0xF];
    chip8_emulatecycle();
    int px2 = count_pixels(), col2 = V[0xF];
    printf("{\\"px_after_1\\":%d,\\"col1\\":%d,\\"px_after_2\\":%d,\\"col2\\":%d}\\n",
           px1, col1, px2, col2);
    return 0;
}
"""),
        run_config={"c_sources": ["chip8.c", "main.c"]},
        schema_description='JSON object with ints `px_after_1`, `col1`, `px_after_2`, `col2`.',
        subtopic="chip8_sprite_xor_collision",
    ))

    # B-c-04 (bugfix): Fix `0x8XY4` carry-flag threshold bug in `dmatlack/chip8/chip8.c`
    _safe_add(train, errors, "w35_b_c_chip8_04", lambda: build_bugfix_row(
        task_id="w35_b_c_chip8_04",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["chip8.h", "chip8.c"],
        clean_workspace_files=c8_ws("""#include <stdio.h>
#include "chip8.h"

extern uint8_t memory[MEM_SIZE];
extern uint8_t V[16];

static void emit(uint16_t a, uint16_t op) { memory[a] = op >> 8; memory[a+1] = op & 0xFF; }

int main(void) {
    chip8_initialize();
    emit(0x200, 0x60FA); // V0 = 250
    emit(0x202, 0x6105); // V1 = 5 -> sum 255, NO carry (VF=0)
    emit(0x204, 0x8014);
    for (int i = 0; i < 3; i++) chip8_emulatecycle();
    if (V[0] != 255 || V[0xF] != 0) {
        fprintf(stderr, "FAIL 250+5: V0=%d VF=%d want 255,0\\n", V[0], V[0xF]);
        return 1;
    }
    emit(0x206, 0x6101); // V1 = 1 -> sum 256, carry (VF=1)
    emit(0x208, 0x8014);
    for (int i = 0; i < 2; i++) chip8_emulatecycle();
    if (V[0] != 0 || V[0xF] != 1) {
        fprintf(stderr, "FAIL 255+1: V0=%d VF=%d want 0,1\\n", V[0], V[0xF]);
        return 1;
    }
    printf("WAVE35_PASS\\n");
    return 0;
}
"""),
        bug_file="chip8.c",
        bug_old="V[0xF] = ((int) V[x] + (int) V[y]) > 255 ? 1 : 0;",
        bug_new="V[0xF] = ((int) V[x] + (int) V[y]) >= 255 ? 1 : 0;",
        run_config={"c_sources": ["chip8.c", "main.c"]},
        subtopic="chip8_carry_boundary_bugfix",
    ))

    # B-c-05 (bugfix): Fix `0x3XKK` skip-if-equal PC advance bug in `dmatlack/chip8/chip8.c`
    _safe_add(train, errors, "w35_b_c_chip8_05", lambda: build_bugfix_row(
        task_id="w35_b_c_chip8_05",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["chip8.h", "chip8.c"],
        clean_workspace_files=c8_ws("""#include <stdio.h>
#include "chip8.h"

extern uint8_t memory[MEM_SIZE];
extern uint8_t V[16];

static void emit(uint16_t a, uint16_t op) { memory[a] = op >> 8; memory[a+1] = op & 0xFF; }

int main(void) {
    chip8_initialize();
    emit(0x200, 0x602A); // V0 = 42
    emit(0x202, 0x302A); // SE V0, 42 -> skip next
    emit(0x204, 0x6199); // skipped!
    emit(0x206, 0x6111); // executed!
    for (int i = 0; i < 3; i++) chip8_emulatecycle();
    if (V[1] != 0x11) {
        fprintf(stderr, "FAIL V1=0x%x want 0x11\\n", V[1]);
        return 1;
    }
    printf("WAVE35_PASS\\n");
    return 0;
}
"""),
        bug_file="chip8.c",
        bug_old="case 0x3000: // 3xkk: skip next instr if V[x] = kk\n            p(\"Skip next instruction if 0x%x == 0x%x\\n\", V[x], kk);\n            PC += (V[x] == kk) ? 4 : 2;",
        bug_new="case 0x3000: // 3xkk: skip next instr if V[x] = kk\n            p(\"Skip next instruction if 0x%x == 0x%x\\n\", V[x], kk);\n            PC += (V[x] != kk) ? 4 : 2;",
        run_config={"c_sources": ["chip8.c", "main.c"]},
        subtopic="chip8_skip_equal_bugfix",
    ))

    # --- Train Repo 2: anh-dong223/VM-machine-in-C (MIT) — 16-bit LC-3 VM ---
    repo2 = "anh-dong223/VM-machine-in-C"
    lc3_h = read_repo_file("c", repo2, "include/lc3.h")
    lc3_vm_c = read_repo_file("c", repo2, "src/vm.c")
    term_stub = "int terminal_key_ready(void) { return 0; }\nvoid terminal_setup(void) {}\nvoid terminal_restore(void) {}\n"

    def lc3_ws(main_c: str) -> dict[str, str]:
        return {
            "include/lc3.h": lc3_h,
            "src/vm.c": lc3_vm_c,
            "src/term_stub.c": term_stub,
            "src/main.c": main_c,
        }

    lc3_run = {"c_sources": ["src/vm.c", "src/term_stub.c", "src/main.c"], "c_include_dirs": ["include"]}

    # B-c-06 (exec): LC-3 ADD/AND/NOT/BR countdown loop & HALT register checkpoint
    _safe_add(train, errors, "w35_b_c_lc3_01", lambda: build_exec_row(
        task_id="w35_b_c_lc3_01",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/lc3.h", "src/vm.c"],
        workspace_files=lc3_ws("""#include <stdio.h>
#include "lc3.h"

int main(void) {
    lc3_vm vm;
    lc3_init(&vm);
    // Sum 1..6 into R1 using R0 as counter, R2 = ~R1
    uint16_t prog[] = {
        0x5020, // AND R0, R0, #0        (R0 = 0)
        0x1026, // ADD R0, R0, #6        (R0 = 6)
        0x5260, // AND R1, R1, #0        (R1 = 0)
        0x1240, // ADD R1, R1, R0        (R1 += R0)   @0x3003
        0x103F, // ADD R0, R0, #-1       (R0 -= 1)
        0x03FD, // BRp -3                (if pos -> 0x3003)
        0x947F, // NOT R2, R1
        0xF025, // TRAP HALT
    };
    for (int i = 0; i < 8; i++) vm.memory[0x3000 + i] = prog[i];
    lc3_run(&vm);
    printf("{\\"r0\\":%u,\\"r1\\":%u,\\"r2_hex\\":\\"%04x\\",\\"cond\\":%u,\\"pc_hex\\":\\"%04x\\"}\\n",
           vm.reg[R_R0], vm.reg[R_R1], vm.reg[R_R2], vm.reg[R_COND], vm.reg[R_PC]);
    return 0;
}
"""),
        run_config=lc3_run,
        schema_description='JSON object with ints `r0`, `r1`, `cond` and 4-hex strings `r2_hex`, `pc_hex`.',
        subtopic="lc3_alu_branch_loop",
    ))

    # B-c-07 (exec): LC-3 LEA, ST/LD memory roundtrip, JSR subroutine call & RET (JMP R7)
    _safe_add(train, errors, "w35_b_c_lc3_02", lambda: build_exec_row(
        task_id="w35_b_c_lc3_02",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/lc3.h", "src/vm.c"],
        workspace_files=lc3_ws("""#include <stdio.h>
#include "lc3.h"

int main(void) {
    lc3_vm vm;
    lc3_init(&vm);
    // 0x3000: R0 = 9, JSR sub (+3 -> 0x3005), ST R0 -> mem[0x3008], LD R3 <- mem[0x3008], HALT
    uint16_t prog[] = {
        0x1029, // 0x3000: ADD R0, R0, #9
        0x4803, // 0x3001: JSR +3 (PC=0x3002 -> 0x3005), R7=0x3002
        0x3005, // 0x3002: ST R0, +5 (PC=0x3003 -> 0x3008)
        0x2604, // 0x3003: LD R3, +4 (PC=0x3004 -> 0x3008)
        0xF025, // 0x3004: HALT
        // sub at 0x3005: double R0, add 5, RET
        0x1000, // 0x3005: ADD R0, R0, R0 (18)
        0x1025, // 0x3006: ADD R0, R0, #5 (23)
        0xC1C0, // 0x3007: JMP R7 (RET)
    };
    for (int i = 0; i < 8; i++) vm.memory[0x3000 + i] = prog[i];
    lc3_run(&vm);
    printf("{\\"r0\\":%u,\\"r3\\":%u,\\"mem_3008\\":%u,\\"r7_hex\\":\\"%04x\\"}\\n",
           vm.reg[R_R0], vm.reg[R_R3], vm.memory[0x3008], vm.reg[R_R7]);
    return 0;
}
"""),
        run_config=lc3_run,
        schema_description='JSON object with ints `r0`, `r3`, `mem_3008` and hex string `r7_hex`.',
        subtopic="lc3_jsr_ret_memory",
    ))

    # B-c-08 (bugfix): Fix `sext` sign-extension mask bug in `anh-dong223/VM-machine-in-C/src/vm.c`
    _safe_add(train, errors, "w35_b_c_lc3_03", lambda: build_bugfix_row(
        task_id="w35_b_c_lc3_03",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/lc3.h", "src/vm.c"],
        clean_workspace_files=lc3_ws("""#include <stdio.h>
#include "lc3.h"

int main(void) {
    lc3_vm vm;
    lc3_init(&vm);
    // R0 = 10; R0 = R0 + (-3) = 7; HALT
    vm.memory[0x3000] = 0x102A; // ADD R0, R0, #10
    vm.memory[0x3001] = 0x103D; // ADD R0, R0, #-3 (imm5 = 0x1D)
    vm.memory[0x3002] = 0xF025; // HALT
    lc3_run(&vm);
    if (vm.reg[R_R0] != 7) {
        fprintf(stderr, "FAIL R0=%u want 7\\n", vm.reg[R_R0]);
        return 1;
    }
    printf("WAVE35_PASS\\n");
    return 0;
}
"""),
        bug_file="src/vm.c",
        bug_old="if ((x >> (bits - 1)) & 1u) x |= (uint16_t)(0xffffu << bits);",
        bug_new="if ((x >> bits) & 1u) x |= (uint16_t)(0xffffu << bits);",
        run_config=lc3_run,
        subtopic="lc3_sext_bugfix",
    ))

    # B-c-09 (bugfix): Fix `set_flags` negative/positive flag bug in `anh-dong223/VM-machine-in-C/src/vm.c`
    _safe_add(train, errors, "w35_b_c_lc3_04", lambda: build_bugfix_row(
        task_id="w35_b_c_lc3_04",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/lc3.h", "src/vm.c"],
        clean_workspace_files=lc3_ws("""#include <stdio.h>
#include "lc3.h"

int main(void) {
    lc3_vm vm;
    lc3_init(&vm);
    // R0 = -2 -> should set FL_NEG (4), so BRn skips next instruction!
    vm.memory[0x3000] = 0x103E; // ADD R0, R0, #-2
    vm.memory[0x3001] = 0x0801; // BRn +1 (skip 0x3002)
    vm.memory[0x3002] = 0x122F; // ADD R1, R0, #15 (should be skipped)
    vm.memory[0x3003] = 0x1425; // ADD R2, R0, #5 -> R2 = 3
    vm.memory[0x3004] = 0xF025; // HALT
    lc3_run(&vm);
    if (vm.reg[R_R1] != 0 || vm.reg[R_R2] != 3) {
        fprintf(stderr, "FAIL R1=%u R2=%u cond=%u\\n", vm.reg[R_R1], vm.reg[R_R2], vm.reg[R_COND]);
        return 1;
    }
    printf("WAVE35_PASS\\n");
    return 0;
}
"""),
        bug_file="src/vm.c",
        bug_old="vm->reg[R_COND] = value == 0 ? FL_ZRO : (value >> 15 ? FL_NEG : FL_POS);",
        bug_new="vm->reg[R_COND] = value == 0 ? FL_ZRO : (value >> 15 ? FL_POS : FL_NEG);",
        run_config=lc3_run,
        subtopic="lc3_flags_bugfix",
    ))

    # --- Eval Repo: sayon/dwarf-vm (MIT) — Stack Bytecode VM ---
    repo_ev = "sayon/dwarf-vm"
    dw_files = {
        "include/common.h": read_repo_file("c", repo_ev, "include/common.h"),
        "include/util.h": read_repo_file("c", repo_ev, "include/util.h"),
        "include/const_pool.h": read_repo_file("c", repo_ev, "include/const_pool.h"),
        "include/function.h": read_repo_file("c", repo_ev, "include/function.h"),
        "include/instructions.h": read_repo_file("c", repo_ev, "include/instructions.h"),
        "include/code_visitor.h": read_repo_file("c", repo_ev, "include/code_visitor.h"),
        "include/code_reloc.h": read_repo_file("c", repo_ev, "include/code_reloc.h"),
        "include/vm.h": read_repo_file("c", repo_ev, "include/vm.h"),
        "src/util.c": read_repo_file("c", repo_ev, "src/util.c"),
        "src/const_pool.c": read_repo_file("c", repo_ev, "src/const_pool.c"),
        "src/code_visitor.c": read_repo_file("c", repo_ev, "src/code_visitor.c"),
        "src/code_reloc.c": read_repo_file("c", repo_ev, "src/code_reloc.c"),
        "src/function.c": read_repo_file("c", repo_ev, "src/function.c"),
        "src/vm.c": read_repo_file("c", repo_ev, "src/vm.c"),
        "src/interpreter.c": read_repo_file("c", repo_ev, "src/interpreter.c"),
    }
    dw_run = {
        "c_sources": [
            "src/util.c", "src/const_pool.c", "src/code_visitor.c", "src/code_reloc.c",
            "src/function.c", "src/vm.c", "src/interpreter.c", "src/main.c",
        ],
        "c_include_dirs": ["include"],
    }

    def dw_ws(main_c: str) -> dict[str, str]:
        ws = dict(dw_files)
        ws["src/main.c"] = main_c
        return ws

    # B-c-eval-01 (exec): Dwarf-VM stack bytecode assembly (LOAD, IADD, IMUL, ISUB, IDIV, STOP) & TOS checkpoint
    _safe_add(eval_, errors, "w35_b_c_dwarfvm_eval_01", lambda: build_exec_row(
        task_id="w35_b_c_dwarfvm_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=sorted(dw_files.keys()),
        workspace_files=dw_ws("""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vm.h>
#include <instructions.h>

static struct vm_machine g_vm;
static size_t g_n;

static size_t li(uint8_t *b, size_t o, int64_t v) { b[o] = BC_LOAD; memcpy(b + o + 1, &v, 8); return o + 9; }
static void on_stop(void) { printf("{\\"code_bytes\\":%zu,\\"tos\\":%ld}\\n", g_n, (long)g_vm.data_stack_ptr->as_int); fflush(stdout); }

int main(void) {
    uint8_t c[128]; size_t n = 0;
    n = li(c, n, 6); n = li(c, n, 15); c[n++] = BC_ISUB;
    n = li(c, n, 8); c[n++] = BC_IMUL;
    n = li(c, n, 12); c[n++] = BC_IADD;
    n = li(c, n, 6); c[n++] = BC_SWAP; c[n++] = BC_IDIV; c[n++] = BC_STOP;
    g_n = n;
    const char *names[] = {"main"};
    struct vm_fun f = {0}; f.code_sz = n; f.code = c;
    struct vm_prog prog = {0}; prog.funs.count = 1; prog.funs.by_id = &f; prog.consts.count = 1; prog.consts.by_id = names;
    vm_init(&g_vm, 4096, 4096, prog);
    atexit(on_stop);
    interpret(&g_vm, 0, fopen("/dev/null", "w"));
    return 0;
}
"""),
        run_config=dw_run,
        schema_description='JSON object with ints `code_bytes` and `tos`.',
        subtopic="dwarfvm_stack_arith",
    ))

    # B-c-eval-02 (bugfix): Fix `ISUB` operator bug in `sayon/dwarf-vm/src/interpreter.c`
    _safe_add(eval_, errors, "w35_b_c_dwarfvm_eval_02", lambda: build_bugfix_row(
        task_id="w35_b_c_dwarfvm_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=sorted(dw_files.keys()),
        clean_workspace_files=dw_ws("""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vm.h>
#include <instructions.h>

static struct vm_machine g_vm;

static size_t emit_load_i(uint8_t *b, size_t o, int64_t v) {
    b[o] = BC_LOAD; memcpy(b + o + 1, &v, 8); return o + 9;
}

static void on_vm_stop(void) {
    long tos = (long)g_vm.data_stack_ptr->as_int;
    if (tos != 13) {
        fprintf(stderr, "FAIL tos=%ld want 13\\n", tos);
        fflush(stderr);
        _exit(1);
    }
    printf("WAVE35_PASS\\n");
    fflush(stdout);
}

int main(void) {
    // LOAD 7; LOAD 20; ISUB -> 20 - 7 = 13
    uint8_t code[64];
    size_t n = 0;
    n = emit_load_i(code, n, 7);
    n = emit_load_i(code, n, 20);
    code[n++] = BC_ISUB;
    code[n++] = BC_STOP;
    const char *names[] = {"main"};
    struct vm_fun f = {0};
    f.code_sz = n; f.code = code;
    struct vm_prog prog = {0};
    prog.funs.count = 1; prog.funs.by_id = &f;
    prog.consts.count = 1; prog.consts.by_id = names;
    vm_init(&g_vm, 4096, 4096, prog);
    atexit(on_vm_stop);
    FILE *dn = fopen("/dev/null", "w");
    interpret(&g_vm, 0, dn);
    return 0;
}
"""),
        bug_file="src/interpreter.c",
        bug_old="DEFINE_BINOP( ISUB, int,  - )",
        bug_new="DEFINE_BINOP( ISUB, int,  + )",
        run_config=dw_run,
        subtopic="dwarfvm_isub_bugfix",
    ))


# ===========================================================================
# RUST (9 train + 2 eval):
#   Train 1: sunjay/brainfuck (MIT) — Brainfuck optimizer & bytecode VM
#   Train 2: Overv/bf (MIT) — Brainfuck lexer, AST loop compiler & tape VM
#   Eval:    azenla/tinyvm (MIT) — Bytecode assembler, binary encoder & disassembler
# ===========================================================================

def _build_rust_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: sunjay/brainfuck (MIT) ---
    repo1 = "sunjay/brainfuck"
    sbf_files = {
        "src/lib.rs": read_repo_file("rust", repo1, "src/lib.rs"),
        "src/instruction.rs": read_repo_file("rust", repo1, "src/instruction.rs"),
        "src/optlevel.rs": read_repo_file("rust", repo1, "src/optlevel.rs"),
        "src/precompiler.rs": read_repo_file("rust", repo1, "src/precompiler.rs"),
        "src/interpreter.rs": read_repo_file("rust", repo1, "src/interpreter.rs"),
        "src/debug_format.rs": read_repo_file("rust", repo1, "src/debug_format.rs"),
    }
    sbf_run = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "brainfuck",
    }

    def sbf_ws(main_rs: str) -> dict[str, str]:
        ws = dict(sbf_files)
        ws["src/main.rs"] = main_rs
        return ws

    # B-rs-01 (exec): Brainfuck precompiler Off vs Speed instruction compression & execution trace
    _safe_add(train, errors, "w35_b_rs_sunjaybf_01", lambda: build_exec_row(
        task_id="w35_b_rs_sunjaybf_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=sorted(sbf_files.keys()),
        workspace_files=sbf_ws("""extern crate brainfuck;
use brainfuck::{OptimizationLevel, interpret, precompile};

fn main() {
    // Outputs "HI" (72='H', 73='I'): 8*9=72, +1=73
    let src = b"++++++++[>+++++++++<-]>.+.";
    let p0 = precompile(src, OptimizationLevel::Off);
    let p1 = precompile(src, OptimizationLevel::Speed);
    let mut out = Vec::new();
    let mut steps = 0usize;
    let mut final_mem = Vec::new();
    interpret(&b""[..], &mut out, p1.clone(), |st| {
        steps += 1;
        final_mem = st.memory.iter().copied().collect();
    });
    println!(
        r#"{{"len_off":{},"len_speed":{},"steps_speed":{},"output":"{}","mem":{:?}}}"#,
        p0.len(), p1.len(), steps, String::from_utf8(out).unwrap(), final_mem
    );
}
"""),
        run_config=sbf_run,
        schema_description='JSON object with ints `len_off`, `len_speed`, `steps_speed`, string `output`, and list of ints `mem`.',
        subtopic="bf_precompiler_opt_levels",
    ))

    # B-rs-02 (exec): Brainfuck stdin cipher (increment each byte by +3) & dynamic negative pointer shift
    _safe_add(train, errors, "w35_b_rs_sunjaybf_02", lambda: build_exec_row(
        task_id="w35_b_rs_sunjaybf_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=sorted(sbf_files.keys()),
        workspace_files=sbf_ws("""extern crate brainfuck;
use brainfuck::{OptimizationLevel, interpret, precompile};

fn main() {
    // Read 4 bytes, add 3 to each, write out
    let src = b",+++.,+++.,+++.,+++.";
    let prog = precompile(src, OptimizationLevel::Speed);
    let mut out = Vec::new();
    interpret(&b"ABCD"[..], &mut out, prog, |_| {});

    // Test left-shift past index 0 (dynamic VecDeque growth)
    let src2 = b"++++<++++++";
    let prog2 = precompile(src2, OptimizationLevel::Speed);
    let mut mem = Vec::new();
    let mut ptr = 0usize;
    interpret(&b""[..], Vec::new(), prog2, |st| {
        ptr = st.current_pointer;
        mem = st.memory.iter().copied().collect();
    });
    println!(
        r#"{{"cipher":"{}","left_ptr":{},"left_mem":{:?}}}"#,
        String::from_utf8(out).unwrap(), ptr, mem
    );
}
"""),
        run_config=sbf_run,
        schema_description='JSON object with string `cipher`, int `left_ptr`, and list of ints `left_mem`.',
        subtopic="bf_io_and_tape_growth",
    ))

    # B-rs-03 (exec): Brainfuck nested multiply loop (6 * 7 = 42 -> '*') & wrapping byte arithmetic
    _safe_add(train, errors, "w35_b_rs_sunjaybf_03", lambda: build_exec_row(
        task_id="w35_b_rs_sunjaybf_03",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=sorted(sbf_files.keys()),
        workspace_files=sbf_ws("""extern crate brainfuck;
use brainfuck::{OptimizationLevel, interpret, precompile};

fn main() {
    // cell0=6, loop adds 7 to cell1 -> cell1=42 ('*'), then cell2 wraps 0-1=255
    let src = b"++++++[>+++++++<-]>.>-";
    let prog = precompile(src, OptimizationLevel::Speed);
    let mut out = Vec::new();
    let mut mem = Vec::new();
    interpret(&b""[..], &mut out, prog, |st| {
        mem = st.memory.iter().copied().collect();
    });
    println!(
        r#"{{"output":"{}","mem":{:?}}}"#,
        String::from_utf8(out).unwrap(), mem
    );
}
"""),
        run_config=sbf_run,
        schema_description='JSON object with string `output` and list of ints `mem`.',
        subtopic="bf_multiply_and_wrap",
    ))

    # B-rs-04 (bugfix): Fix `Instruction::Increment` wrapping_add vs wrapping_sub bug in `sunjay/brainfuck/src/interpreter.rs`
    _safe_add(train, errors, "w35_b_rs_sunjaybf_04", lambda: build_bugfix_row(
        task_id="w35_b_rs_sunjaybf_04",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=sorted(sbf_files.keys()),
        clean_workspace_files=sbf_ws("""extern crate brainfuck;
use brainfuck::{OptimizationLevel, interpret, precompile};

fn main() {
    let prog = precompile(b"++++++++[>++++++++<-]>+.", OptimizationLevel::Speed);
    let mut out = Vec::new();
    interpret(&b""[..], &mut out, prog, |_| {});
    if out != b"A" {
        eprintln!("FAIL got={:?} want b\\"A\\"", out);
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/interpreter.rs",
        bug_old="Instruction::Increment(amount) => buffer[pointer] = buffer[pointer].wrapping_add(amount as u8),",
        bug_new="Instruction::Increment(amount) => buffer[pointer] = buffer[pointer].wrapping_sub(amount as u8),",
        run_config=sbf_run,
        subtopic="sunjaybf_inc_bugfix",
    ))

    # B-rs-05 (bugfix): Fix `JumpBackwardUnlessZero` condition bug in `sunjay/brainfuck/src/interpreter.rs`
    _safe_add(train, errors, "w35_b_rs_sunjaybf_05", lambda: build_bugfix_row(
        task_id="w35_b_rs_sunjaybf_05",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=sorted(sbf_files.keys()),
        clean_workspace_files=sbf_ws("""extern crate brainfuck;
use brainfuck::{OptimizationLevel, interpret, precompile};

fn main() {
    let prog = precompile(b"+++++[>+++++++++++++<-]>.", OptimizationLevel::Speed);
    let mut out = Vec::new();
    interpret(&b""[..], &mut out, prog, |_| {});
    if out != b"A" {
        eprintln!("FAIL got={:?} want b\\"A\\"", out);
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/interpreter.rs",
        bug_old="if buffer[pointer] != 0 {\n                    next_instruction = matching;\n                }",
        bug_new="if buffer[pointer] == 0 {\n                    next_instruction = matching;\n                }",
        run_config=sbf_run,
        subtopic="sunjaybf_loop_jump_bugfix",
    ))

    # --- Train Repo 2: Overv/bf (MIT) — Brainfuck lexer, AST loop compiler & tape VM ---
    repo2 = "Overv/bf"
    overv_rs = read_repo_file("rust", repo2, "src/main.rs")

    def overv_ws(prog_bf: str) -> dict[str, str]:
        return {"src/main.rs": overv_rs, "prog.bf": prog_bf}

    # B-rs-06 (exec): Execute Brainfuck program computing "OK!" from nested loops
    _safe_add(train, errors, "w35_b_rs_overvbf_01", lambda: build_exec_row(
        task_id="w35_b_rs_overvbf_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/main.rs"],
        workspace_files=overv_ws("++++++++[>++++++++++<-]>- . ---- . >++++[>++++++++<-]>+."),
        run_config={"entry": "src/main.rs", "args": ["prog.bf"]},
        initial_input_files=["prog.bf"],
        expected_builder=lambda res: {"stdout": res["stdout"], "len": len(res["stdout"])},
        schema_description='JSON object with `stdout` (string) and `len` (int).',
        subtopic="overvbf_nested_loop_exec",
    ))

    # B-rs-07 (exec): Execute Brainfuck stdin transform (ROT-1 uppercase over 5 bytes)
    _safe_add(train, errors, "w35_b_rs_overvbf_02", lambda: build_exec_row(
        task_id="w35_b_rs_overvbf_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/main.rs"],
        workspace_files=overv_ws(",+.,+.,+.,+.,+."),
        run_config={"entry": "src/main.rs", "args": ["prog.bf"], "stdin": "HAL90"},
        initial_input_files=["prog.bf"],
        expected_builder=lambda res: {"stdout": res["stdout"], "len": len(res["stdout"])},
        schema_description='JSON object with `stdout` (string) and `len` (int).',
        subtopic="overvbf_stdin_filter",
    ))

    # B-rs-08 (bugfix): Fix loop slice start offset bug in `Overv/bf/src/main.rs`
    _safe_add(train, errors, "w35_b_rs_overvbf_03", lambda: build_bugfix_row(
        task_id="w35_b_rs_overvbf_03",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/main.rs"],
        clean_workspace_files=overv_ws("+++++++++[>+++++++++<-]>++++++. >++++++[>+++++++++++<-]>-. ."),
        bug_file="src/main.rs",
        bug_old="program.push(Instruction::Loop(parse(opcodes[loop_start+1..i].to_vec())));",
        bug_new="program.push(Instruction::Loop(parse(opcodes[loop_start+2..i].to_vec())));",
        run_config={"entry": "src/main.rs", "args": ["prog.bf"]},
        pass_marker="WAA",
        initial_input_files=["prog.bf"],
        subtopic="overvbf_loop_slice_bugfix",
    ))

    # B-rs-09 (bugfix): Fix `DecrementPointer` direction bug in `Overv/bf/src/main.rs`
    _safe_add(train, errors, "w35_b_rs_overvbf_04", lambda: build_bugfix_row(
        task_id="w35_b_rs_overvbf_04",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/main.rs"],
        clean_workspace_files=overv_ws("++++++++[>++++++++<-]>+."),
        bug_file="src/main.rs",
        bug_old="Instruction::DecrementPointer => *data_pointer -= 1,",
        bug_new="Instruction::DecrementPointer => *data_pointer += 1,",
        run_config={"entry": "src/main.rs", "args": ["prog.bf"]},
        pass_marker="A",
        initial_input_files=["prog.bf"],
        subtopic="overvbf_dec_ptr_bugfix",
    ))

    # --- Eval Repo: azenla/tinyvm (MIT) — Bytecode assembler, binary encoder & disassembler ---
    repo_ev = "azenla/tinyvm"
    tvm_files = {
        "src/lib.rs": "pub mod op;\npub mod program;\n",
        "src/op.rs": read_repo_file("rust", repo_ev, "src/op.rs"),
        "src/op/encoded.rs": read_repo_file("rust", repo_ev, "src/op/encoded.rs"),
        "src/op/textual.rs": read_repo_file("rust", repo_ev, "src/op/textual.rs"),
        "src/program.rs": read_repo_file("rust", repo_ev, "src/program.rs"),
        "src/program/textual.rs": read_repo_file("rust", repo_ev, "src/program/textual.rs"),
    }
    tvm_run = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "tinyvm",
    }

    def tvm_ws(main_rs: str) -> dict[str, str]:
        ws = dict(tvm_files)
        ws["src/main.rs"] = main_rs
        return ws

    # B-rs-eval-01 (exec): Assemble textual bytecode, encode to binary, decode back, verify source-map lines
    _safe_add(eval_, errors, "w35_b_rs_tinyvm_eval_01", lambda: build_exec_row(
        task_id="w35_b_rs_tinyvm_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/op.rs", "src/op/encoded.rs", "src/op/textual.rs", "src/program.rs", "src/program/textual.rs"],
        workspace_files=tvm_ws("""extern crate tinyvm;
use tinyvm::op::Op;
use tinyvm::program::RawProgram;

fn main() {
    let asm = "# demo program\npush 10i64\npush 32i64\nadd\n\njiz 6p\npush 1i64\nsub\nexit\n";
    let (prog, lines) = RawProgram::parse_with_lines(asm).unwrap();
    let bytes = prog.encode();
    let decoded = RawProgram::decode(&bytes).unwrap();
    let roundtrip = decoded == prog;
    let mnemonics: Vec<String> = decoded.ops().iter().map(|op| op.code.as_str().to_string()).collect();
    println!(
        r#"{{"op_count":{},"byte_len":{},"op_size":{},"lines":{:?},"roundtrip":{},"mnemonics":{:?}}}"#,
        prog.ops().len(),
        bytes.len(),
        Op::encoded_len(),
        lines,
        roundtrip,
        mnemonics
    );
}
"""),
        run_config=tvm_run,
        schema_description='JSON object with ints `op_count`, `byte_len`, `op_size`, list of ints `lines`, bool `roundtrip`, list of strings `mnemonics`.',
        subtopic="tinyvm_asm_encode_decode",
    ))

    # B-rs-eval-02 (bugfix): Fix opcode decode table mismatch in `azenla/tinyvm/src/op/encoded.rs`
    _safe_add(eval_, errors, "w35_b_rs_tinyvm_eval_02", lambda: build_bugfix_row(
        task_id="w35_b_rs_tinyvm_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/op.rs", "src/op/encoded.rs", "src/op/textual.rs", "src/program.rs", "src/program/textual.rs"],
        clean_workspace_files=tvm_ws("""extern crate tinyvm;
use tinyvm::program::RawProgram;

fn main() {
    let asm = "push 7i64\npush 5i64\nsub\nmul\nexit\n";
    let (prog, _) = RawProgram::parse_with_lines(asm).unwrap();
    let bytes = prog.encode();
    let dec = RawProgram::decode(&bytes).unwrap();
    if dec != prog {
        eprintln!("FAIL roundtrip mismatch: got={:?} want={:?}", dec.ops(), prog.ops());
        std::process::exit(1);
    }
    println!("WAVE35_PASS");
}
"""),
        bug_file="src/op/encoded.rs",
        bug_old="3 => Some(OpCode::Subtract),\n            4 => Some(OpCode::Multiply),",
        bug_new="3 => Some(OpCode::Multiply),\n            4 => Some(OpCode::Subtract),",
        run_config=tvm_run,
        subtopic="tinyvm_decode_opcode_bugfix",
    ))


# ===========================================================================
# GO (9 train + 2 eval):
#   Train 1: mrnugget/virtual_brainfuck_machine (MIT) — BF bytecode compiler + VM
#   Train 2: ravener/chip8 (MIT) — CHIP-8 CPU VM
#   Eval:    jmptrader/govm (MIT) — Float64 register/stack bytecode VM + assembler
# ===========================================================================

def _build_go_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: mrnugget/virtual_brainfuck_machine (MIT) ---
    repo1 = "mrnugget/virtual_brainfuck_machine"
    vbf_ins = read_repo_file("go", repo1, "virtualmachine/instruction.go")
    vbf_cmp = read_repo_file("go", repo1, "virtualmachine/compiler.go")
    vbf_mch = read_repo_file("go", repo1, "virtualmachine/machine.go")
    go_mod1 = "module wave35vbf\n\ngo 1.24\n"

    def vbf_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": go_mod1,
            "instruction.go": vbf_ins,
            "compiler.go": vbf_cmp,
            "machine.go": vbf_mch,
            "main.go": main_go,
        }

    # B-go-01 (exec): Folded bytecode instruction compilation & VM execution ("GO!")
    _safe_add(train, errors, "w35_b_go_vbf_01", lambda: build_exec_row(
        task_id="w35_b_go_vbf_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["virtualmachine/instruction.go", "virtualmachine/compiler.go", "virtualmachine/machine.go"],
        workspace_files=vbf_ws("""package main

import (
\t"bytes"
\t"encoding/json"
\t"fmt"
)

func main() {
\tsrc := "++++++++[>+++++++++<-]>-.++++++++.>++++[>++++++++<-]>+."
\tins := NewCompiler(src).Compile()
\tvar out bytes.Buffer
\tm := NewMachine(ins, bytes.NewReader(nil), &out)
\tm.Execute()
\tops := []string{}
\tfor _, i := range ins {
\t\tops = append(ops, fmt.Sprintf("%c:%d", i.Type, i.Argument))
\t}
\tb, _ := json.Marshal(map[string]any{
\t\t"raw_len":  len(src),
\t\t"ir_len":   len(ins),
\t\t"first3":   ops[:3],
\t\t"output":   out.String(),
\t\t"final_dp": m.dp,
\t})
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "."},
        schema_description='JSON object with ints `raw_len`, `ir_len`, `final_dp`, list `first3`, and string `output`.',
        subtopic="vbf_compile_and_exec",
    ))

    # B-go-02 (exec): Loop jump-target patching inspection & memory cell arithmetic
    _safe_add(train, errors, "w35_b_go_vbf_02", lambda: build_exec_row(
        task_id="w35_b_go_vbf_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["virtualmachine/instruction.go", "virtualmachine/compiler.go", "virtualmachine/machine.go"],
        workspace_files=vbf_ws("""package main

import (
\t"bytes"
\t"encoding/json"
\t"fmt"
)

func main() {
\t// Copy cell0 (7) into cell1 and double into cell2: cell1=7, cell2=14
\tsrc := "+++++++[>+>++<<-]"
\tins := NewCompiler(src).Compile()
\tvar out bytes.Buffer
\tm := NewMachine(ins, bytes.NewReader(nil), &out)
\tm.Execute()
\tb, _ := json.Marshal(map[string]any{
\t\t"jz_target":  ins[1].Argument,
\t\t"jnz_target": ins[len(ins)-1].Argument,
\t\t"cells":      []int{m.memory[0], m.memory[1], m.memory[2]},
\t\t"dp":         m.dp,
\t})
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "."},
        schema_description='JSON object with ints `jz_target`, `jnz_target`, `dp` and 3-int list `cells`.',
        subtopic="vbf_jump_patching",
    ))

    # B-go-03 (exec): Stdin read/transform loop in virtual Brainfuck machine
    _safe_add(train, errors, "w35_b_go_vbf_03", lambda: build_exec_row(
        task_id="w35_b_go_vbf_03",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["virtualmachine/instruction.go", "virtualmachine/compiler.go", "virtualmachine/machine.go"],
        workspace_files=vbf_ws("""package main

import (
\t"bytes"
\t"encoding/json"
\t"fmt"
\t"strings"
)

func main() {
\t// Read 4 ASCII uppercase chars, convert to lowercase (+32) and print
\tsrc := ",++++++++++++++++++++++++++++++++.,++++++++++++++++++++++++++++++++.,++++++++++++++++++++++++++++++++.,++++++++++++++++++++++++++++++++."
\tins := NewCompiler(src).Compile()
\tvar out bytes.Buffer
\tm := NewMachine(ins, strings.NewReader("CODE"), &out)
\tm.Execute()
\tb, _ := json.Marshal(map[string]any{
\t\t"ir_len": len(ins),
\t\t"output": out.String(),
\t})
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "."},
        schema_description='JSON object with int `ir_len` and string `output`.',
        subtopic="vbf_stdin_lowercase",
    ))

    # B-go-04 (bugfix): Fix `JumpIfZero` patch offset bug in `mrnugget/virtual_brainfuck_machine/virtualmachine/compiler.go`
    _safe_add(train, errors, "w35_b_go_vbf_04", lambda: build_bugfix_row(
        task_id="w35_b_go_vbf_04",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["virtualmachine/instruction.go", "virtualmachine/compiler.go", "virtualmachine/machine.go"],
        clean_workspace_files=vbf_ws("""package main

import (
\t"bytes"
\t"fmt"
\t"os"
)

func main() {
\t// First loop should be skipped because cell0 == 0!
\tsrc := "[++++++]++++++++[>++++++++<-]>+."
\tins := NewCompiler(src).Compile()
\tvar out bytes.Buffer
\tm := NewMachine(ins, bytes.NewReader(nil), &out)
\tm.Execute()
\tif out.String() != "A" {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%q want=\\"A\\"\\n", out.String())
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="compiler.go",
        bug_old="c.instructions[openInstruction].Argument = closeInstructionPos",
        bug_new="c.instructions[openInstruction].Argument = closeInstructionPos + 2",
        run_config={"go_pkg": "."},
        subtopic="vbf_patch_jz_bugfix",
    ))

    # B-go-05 (bugfix): Fix foldable instruction count bug in `mrnugget/virtual_brainfuck_machine/virtualmachine/compiler.go`
    _safe_add(train, errors, "w35_b_go_vbf_05", lambda: build_bugfix_row(
        task_id="w35_b_go_vbf_05",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["virtualmachine/instruction.go", "virtualmachine/compiler.go", "virtualmachine/machine.go"],
        clean_workspace_files=vbf_ws("""package main

import (
\t"bytes"
\t"fmt"
\t"os"
)

func main() {
\tins := NewCompiler("++++++[>+++++++++++<-]>.").Compile()
\tvar out bytes.Buffer
\tm := NewMachine(ins, bytes.NewReader(nil), &out)
\tm.Execute()
\tif out.String() != "B" {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%q want=\\"B\\"\\n", out.String())
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="compiler.go",
        bug_old="for c.position < c.codeLength-1 && c.code[c.position+1] == char {\n\t\tcount++\n\t\tc.position++\n\t}",
        bug_new="for c.position < c.codeLength-1 && c.code[c.position+1] == char {\n\t\tc.position++\n\t}",
        run_config={"go_pkg": "."},
        subtopic="vbf_fold_count_bugfix",
    ))

    # --- Train Repo 2: ravener/chip8 (MIT) ---
    repo2 = "ravener/chip8"
    rc8_cpu = read_repo_file("go", repo2, "chip8/cpu.go")
    rc8_fnt = read_repo_file("go", repo2, "chip8/font.go")
    rc8_key = read_repo_file("go", repo2, "chip8/keys.go")
    rc8_mem = read_repo_file("go", repo2, "chip8/memory.go")
    go_mod2 = "module wave35rc8\n\ngo 1.24\n"

    def rc8_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": go_mod2,
            "chip8/cpu.go": rc8_cpu,
            "chip8/font.go": rc8_fnt,
            "chip8/keys.go": rc8_key,
            "chip8/memory.go": rc8_mem,
            "cmd/main.go": main_go,
        }

    # B-go-06 (exec): CHIP-8 bitwise, shift (8XY6/8XYE), borrow (8XY5) & register checkpoints
    _safe_add(train, errors, "w35_b_go_chip8_01", lambda: build_exec_row(
        task_id="w35_b_go_chip8_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["chip8/cpu.go", "chip8/font.go", "chip8/keys.go", "chip8/memory.go"],
        workspace_files=rc8_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35rc8/chip8"
)

func main() {
\tmem := chip8.NewMemory()
\tprog := []byte{
\t\t0x60, 0x2B, // V0 = 43 (0b00101011)
\t\t0x61, 0x0F, // V1 = 15
\t\t0x80, 0x13, // V0 ^= V1 -> 36 (0b00100100)
\t\t0x80, 0x06, // SHR V0 -> V0=18, VF=0
\t\t0x81, 0x06, // SHR V1 -> V1=7, VF=1
\t\t0x80, 0x15, // V0 -= V1 -> V0=11, VF=1 (no borrow)
\t}
\tmem.LoadROM(prog)
\tcpu := chip8.NewCPU(mem)
\tfor range 6 {
\t\tcpu.Execute()
\t}
\tb, _ := json.Marshal(map[string]any{
\t\t"v0": int(cpu.V[0]),
\t\t"v1": int(cpu.V[1]),
\t\t"vf": int(cpu.V[0xF]),
\t\t"pc": int(cpu.PC),
\t})
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with ints `v0`, `v1`, `vf`, `pc`.',
        subtopic="go_chip8_bitwise_shift",
    ))

    # B-go-07 (exec): CHIP-8 subroutine CALL/RET, conditional skip (4XNN), and key-press skip (EX9E)
    _safe_add(train, errors, "w35_b_go_chip8_02", lambda: build_exec_row(
        task_id="w35_b_go_chip8_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["chip8/cpu.go", "chip8/font.go", "chip8/keys.go", "chip8/memory.go"],
        workspace_files=rc8_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave35rc8/chip8"
)

func main() {
\tmem := chip8.NewMemory()
\tprog := []byte{
\t\t0x60, 0x05, // 0x200: V0 = 5
\t\t0xE0, 0x9E, // 0x202: SKP V0 (key 5 is pressed -> skip next)
\t\t0x61, 0x99, // 0x204: skipped
\t\t0x22, 0x0C, // 0x206: CALL 0x20C
\t\t0x62, 0x7F, // 0x208: V2 = 127
\t\t0x12, 0x0A, // 0x20A: idle loop
\t\t0x61, 0x2A, // 0x20C: V1 = 42
\t\t0x00, 0xEE, // 0x20E: RET
\t}
\tmem.LoadROM(prog)
\tcpu := chip8.NewCPU(mem)
\tcpu.Keys.Press(5)
\tfor range 6 {
\t\tcpu.Execute()
\t}
\tb, _ := json.Marshal(map[string]any{
\t\t"v0": int(cpu.V[0]),
\t\t"v1": int(cpu.V[1]),
\t\t"v2": int(cpu.V[2]),
\t\t"sp": int(cpu.SP),
\t\t"pc": int(cpu.PC),
\t})
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with ints `v0`, `v1`, `v2`, `sp`, `pc`.',
        subtopic="go_chip8_key_and_call",
    ))

    # B-go-08 (bugfix): Fix `8XY6` right-shift LSB/VF bug in `ravener/chip8/chip8/cpu.go`
    _safe_add(train, errors, "w35_b_go_chip8_03", lambda: build_bugfix_row(
        task_id="w35_b_go_chip8_03",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["chip8/cpu.go", "chip8/font.go", "chip8/keys.go", "chip8/memory.go"],
        clean_workspace_files=rc8_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave35rc8/chip8"
)

func main() {
\tmem := chip8.NewMemory()
\tmem.LoadROM([]byte{0x60, 0x0D, 0x80, 0x06}) // V0 = 13 -> SHR -> V0=6, VF=1
\tcpu := chip8.NewCPU(mem)
\tcpu.Execute()
\tcpu.Execute()
\tif cpu.V[0] != 6 || cpu.V[0xF] != 1 {
\t\tfmt.Fprintf(os.Stderr, "FAIL V0=%d VF=%d want 6,1\\n", cpu.V[0], cpu.V[0xF])
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="chip8/cpu.go",
        bug_old="cpu.V[0xF] = cpu.V[X] & 0x1\n\t\tcpu.V[X] >>= 1",
        bug_new="cpu.V[X] >>= 1\n\t\tcpu.V[0xF] = cpu.V[X] & 0x1",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_chip8_shr_order_bugfix",
    ))

    # B-go-09 (bugfix): Fix `00EE` RET stack-pointer decrement bug in `ravener/chip8/chip8/cpu.go`
    _safe_add(train, errors, "w35_b_go_chip8_04", lambda: build_bugfix_row(
        task_id="w35_b_go_chip8_04",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["chip8/cpu.go", "chip8/font.go", "chip8/keys.go", "chip8/memory.go"],
        clean_workspace_files=rc8_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave35rc8/chip8"
)

func main() {
\tmem := chip8.NewMemory()
\tmem.LoadROM([]byte{
\t\t0x22, 0x06, // 0x200: CALL 0x206
\t\t0x61, 0x55, // 0x202: V1 = 0x55
\t\t0x12, 0x04, // 0x204: loop
\t\t0x60, 0x22, // 0x206: V0 = 0x22
\t\t0x00, 0xEE, // 0x208: RET
\t})
\tcpu := chip8.NewCPU(mem)
\tfor range 4 {
\t\tcpu.Execute()
\t}
\tif cpu.V[0] != 0x22 || cpu.V[1] != 0x55 || cpu.SP != 0 {
\t\tfmt.Fprintf(os.Stderr, "FAIL V0=%x V1=%x SP=%d\\n", cpu.V[0], cpu.V[1], cpu.SP)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
"""),
        bug_file="chip8/cpu.go",
        bug_old="case op == 0x00EE: // 00EE: Return from subroutine\n\t\tcpu.SP--\n\t\tcpu.PC = cpu.stack[cpu.SP]",
        bug_new="case op == 0x00EE: // 00EE: Return from subroutine\n\t\tcpu.PC = cpu.stack[cpu.SP]\n\t\tcpu.SP--",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_chip8_ret_sp_bugfix",
    ))

    # --- Eval Repo: jmptrader/govm (MIT) — Float64 register/stack bytecode VM ---
    repo_ev = "jmptrader/govm"
    gv_ins = read_repo_file("go", repo_ev, "instructions.go")
    gv_cmp = read_repo_file("go", repo_ev, "compiler.go")
    gv_run = read_repo_file("go", repo_ev, "run.go")
    go_mod_ev = "module wave35govm\n\ngo 1.24\n"

    # B-go-eval-01 (exec): Assemble & execute GoVM register/stack factorial loop (`cll`, `ret`, `psh`, `pop`, `cmp`, `jgt`)
    _safe_add(eval_, errors, "w35_b_go_govm_eval_01", lambda: build_exec_row(
        task_id="w35_b_go_govm_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["instructions.go", "compiler.go", "run.go"],
        workspace_files={
            "go.mod": go_mod_ev,
            "instructions.go": gv_ins,
            "compiler.go": gv_cmp,
            "run.go": gv_run,
            "driver.go": """package main

import (
\t"encoding/json"
\t"fmt"
\t"os"
)

const (
\tregCount      = 16
\tstackSize     = 256
\tcallStackSize = 64
)

func exit(msg string) {
\tfmt.Fprintln(os.Stderr, msg)
\tos.Exit(1)
}

func main() {
\tf, err := os.Open("prog.asm")
\tif err != nil { panic(err) }
\tcode, _ := parser(f, "prog.asm", 0)
\tf.Close()
\tevaluateLabels(code)
\toldOut := os.Stdout
\tr, w, _ := os.Pipe()
\tos.Stdout = w
\trun(code)
\tw.Close()
\tos.Stdout = oldOut
\tbuf := make([]byte, 256)
\tn, _ := r.Read(buf)
\tb, _ := json.Marshal(map[string]any{
\t\t"bytecode_len": len(code),
\t\t"vm_stdout":    string(buf[:n]),
\t})
\tfmt.Println(string(b))
}
""",
            "prog.asm": """val 6 r0
val 1 r1
val 1 r2
val 1 r3
loop:
mul r0 r1
sub r2 r0
cmp r0 r3
jgt loop
shw r1
hlt
""",
        },
        run_config={"go_pkg": "."},
        initial_input_files=["prog.asm"],
        schema_description='JSON object with int `bytecode_len` and string `vm_stdout`.',
        subtopic="govm_asm_factorial_loop",
    ))

    # B-go-eval-02 (bugfix): Fix `swp` register-swap instruction bug in `jmptrader/govm/run.go`
    _safe_add(eval_, errors, "w35_b_go_govm_eval_02", lambda: build_bugfix_row(
        task_id="w35_b_go_govm_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["instructions.go", "compiler.go", "run.go"],
        clean_workspace_files={
            "go.mod": go_mod_ev,
            "instructions.go": gv_ins,
            "compiler.go": gv_cmp,
            "run.go": gv_run,
            "driver.go": """package main

import (
\t"fmt"
\t"os"
\t"strings"
)

const (
\tregCount      = 16
\tstackSize     = 256
\tcallStackSize = 64
)

func exit(msg string) {
\tfmt.Fprintln(os.Stderr, msg)
\tos.Exit(1)
}

func main() {
\tf, _ := os.Open("prog.asm")
\tcode, _ := parser(f, "prog.asm", 0)
\tf.Close()
\tevaluateLabels(code)
\toldOut := os.Stdout
\tr, w, _ := os.Pipe()
\tos.Stdout = w
\trun(code)
\tw.Close()
\tos.Stdout = oldOut
\tbuf := make([]byte, 256)
\tn, _ := r.Read(buf)
\tgot := strings.TrimSpace(string(buf[:n]))
\tif got != "13" {
\t\tfmt.Fprintf(os.Stderr, "FAIL got=%q want=\\"13\\"\\n", got)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE35_PASS")
}
""",
            "prog.asm": """val 7 r0
val 20 r1
swp r0 r1
sub r1 r0
shw r0
hlt
""",
        },
        bug_file="run.go",
        bug_old="case swp:\n\t\t\ttmp := reg[int(code[count+2])]\n\t\t\treg[int(code[count+2])] = reg[int(code[count+1])]\n\t\t\treg[int(code[count+1])] = tmp",
        bug_new="case swp:\n\t\t\ttmp := reg[int(code[count+1])]\n\t\t\treg[int(code[count+2])] = reg[int(code[count+1])]\n\t\t\treg[int(code[count+1])] = tmp",
        run_config={"go_pkg": "."},
        initial_input_files=["prog.asm"],
        subtopic="govm_swp_bugfix",
    ))


# ===========================================================================
# PYTHON (9 train + 2 eval):
#   Train 1: timpitman/snakeforth (MIT) — Forth stack machine & branch compiler
#   Train 2: Ccode-archives/CHex (MIT) — Bytecode compiler + VM
#   Eval:    adriannoes/compiler-mini-python (MIT) — Mini-C bytecode VM & optimizer
# ===========================================================================

def _build_python_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: timpitman/snakeforth (MIT) ---
    repo1 = "timpitman/snakeforth"
    sf_py = read_repo_file("python", repo1, "snakeforth/snakeforth.py")

    def sf_ws(driver_py: str) -> dict[str, str]:
        return {"snakeforth.py": sf_py, "driver.py": driver_py}

    # B-py-01 (exec): Compile Forth colon-words (`IF`/`ELSE`/`THEN`, `BEGIN`/`WHILE`/`REPEAT`) & inspect bytecode
    _safe_add(train, errors, "w35_b_py_snakeforth_01", lambda: build_exec_row(
        task_id="w35_b_py_snakeforth_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["snakeforth/snakeforth.py"],
        workspace_files=sf_ws("""import json
from snakeforth import ForthInterpreter

f = ForthInterpreter()
f.parse('''
: factorial
   DUP 2 < IF DROP 1 EXIT THEN
   DUP
   BEGIN DUP 2 > WHILE
   1- SWAP OVER * SWAP
   REPEAT DROP
;
6 factorial
''')
print(json.dumps({
    "stack": f.stack,
    "compiled_len": len(f.words["factorial"]),
    "compiled_ops": f.words["factorial"],
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `stack` (list of ints), `compiled_len` (int), and `compiled_ops` (list of tokens/offsets).',
        subtopic="snakeforth_compile_and_exec",
    ))

    # B-py-02 (exec): Forth `VARIABLE`, `CONSTANT`, `@`, `!`, and `BEGIN`/`UNTIL` countdown loop
    _safe_add(train, errors, "w35_b_py_snakeforth_02", lambda: build_exec_row(
        task_id="w35_b_py_snakeforth_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["snakeforth/snakeforth.py"],
        workspace_files=sf_ws("""import json
from snakeforth import ForthInterpreter

f = ForthInterpreter()
f.parse('''
10 constant step
variable acc
0 acc !
: sum-down
  BEGIN
    DUP acc @ + acc !
    1- DUP 0 =
  UNTIL
  DROP
;
5 sum-down
acc @ step +
''')
print(json.dumps({
    "stack": f.stack,
    "variables": f.variables,
    "step_const": f.words["step"],
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `stack` (list of ints), `variables` (list of ints), `step_const` (int).',
        subtopic="snakeforth_vars_and_until",
    ))

    # B-py-03 (exec): Nested `IF ... ELSE ... THEN` branch patching & stack manipulation (`ROT`, `OVER`, `SWAP`)
    _safe_add(train, errors, "w35_b_py_snakeforth_03", lambda: build_exec_row(
        task_id="w35_b_py_snakeforth_03",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["snakeforth/snakeforth.py"],
        workspace_files=sf_ws("""import json
from snakeforth import ForthInterpreter

f = ForthInterpreter()
f.parse('''
: classify
  DUP 0 < IF DROP -1 ELSE
    DUP 0 = IF DROP 0 ELSE DROP 1 THEN
  THEN
;
-7 classify 0 classify 19 classify
''')
print(json.dumps({
    "stack": f.stack,
    "compiled": f.words["classify"],
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `stack` (list of ints) and `compiled` (list of tokens/offsets).',
        subtopic="snakeforth_nested_if_else",
    ))

    # B-py-04 (bugfix): Fix `THEN` branch offset patching bug in `timpitman/snakeforth/snakeforth/snakeforth.py`
    _safe_add(train, errors, "w35_b_py_snakeforth_04", lambda: build_bugfix_row(
        task_id="w35_b_py_snakeforth_04",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["snakeforth/snakeforth.py"],
        clean_workspace_files=sf_ws("""import sys
from snakeforth import ForthInterpreter

f = ForthInterpreter()
f.parse('''
: bump DUP 0 < IF -1 * THEN 10 + ;
-12 bump 9 bump
''')
if f.stack != [22, 19]:
    print(f"FAIL stack={f.stack} want=[22, 19]", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="snakeforth.py",
        bug_old='elif t == "then":\n                    update_pos = self.stack.pop()\n                    jump = len(self.function_definition) - update_pos - 1',
        bug_new='elif t == "then":\n                    update_pos = self.stack.pop()\n                    jump = len(self.function_definition) - update_pos',
        run_config={"entry": "driver.py"},
        subtopic="snakeforth_then_offset_bugfix",
    ))

    # B-py-05 (bugfix): Fix `UNTIL` backward jump offset bug in `timpitman/snakeforth/snakeforth/snakeforth.py`
    _safe_add(train, errors, "w35_b_py_snakeforth_05", lambda: build_bugfix_row(
        task_id="w35_b_py_snakeforth_05",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["snakeforth/snakeforth.py"],
        clean_workspace_files=sf_ws("""import sys
from snakeforth import ForthInterpreter

f = ForthInterpreter()
f.parse('''
: count4 0 BEGIN 1+ DUP 4 = UNTIL ;
count4
''')
if f.stack != [4]:
    print(f"FAIL stack={f.stack} want=[4]", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="snakeforth.py",
        bug_old='elif t == "until":\n                    self.function_definition.append("0branch")\n                    jump = self.stack.pop() - len(self.function_definition) - 1',
        bug_new='elif t == "until":\n                    self.function_definition.append("0branch")\n                    jump = self.stack.pop() - len(self.function_definition)',
        run_config={"entry": "driver.py"},
        subtopic="snakeforth_until_offset_bugfix",
    ))

    # --- Train Repo 2: Ccode-archives/CHex (MIT) — Bytecode compiler + VM ---
    repo2 = "Ccode-archives/CHex"
    ch_comp = read_repo_file("python", repo2, "chexcomp.py")
    ch_vm = read_repo_file("python", repo2, "vm.py")

    def chex_ws(driver_py: str, prog_chex: str) -> dict[str, str]:
        return {
            "chexcomp.py": ch_comp,
            "vm.py": ch_vm,
            "prog.chex": prog_chex,
            "driver.py": driver_py,
        }

    # B-py-06 (exec): Compile CHex assembly to binary `.chexc` bytecode & execute in CHex VM
    _safe_add(train, errors, "w35_b_py_chex_01", lambda: build_exec_row(
        task_id="w35_b_py_chex_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["chexcomp.py", "vm.py"],
        workspace_files=chex_ws("""import json, subprocess, sys

c = subprocess.run([sys.executable, "chexcomp.py", "prog.chex"], capture_output=True, text=True, check=True)
raw = open("out.chexc", "rb").read()
r = subprocess.run([sys.executable, "vm.py", "out.chexc"], capture_output=True, text=True, check=True)
print(json.dumps({
    "magic_hex": raw[:2].hex(),
    "bytecode_len": len(raw),
    "bytecode_hex": raw.hex(),
    "vm_out": r.stdout,
}))
""", """str 0 86
str 1 77
str 2 33
pr 0
pr 1
pr 2
"""),
        run_config={"entry": "driver.py"},
        initial_input_files=["prog.chex"],
        schema_description='JSON object with `magic_hex` (string), `bytecode_len` (int), `bytecode_hex` (string), `vm_out` (string).',
        subtopic="chex_compile_and_exec",
    ))

    # B-py-07 (exec): CHex conditional jump-if-equal (`jeq`) & indirect memory jump (`jmpmem`)
    _safe_add(train, errors, "w35_b_py_chex_02", lambda: build_exec_row(
        task_id="w35_b_py_chex_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["chexcomp.py", "vm.py"],
        workspace_files=chex_ws("""import json, subprocess, sys

subprocess.run([sys.executable, "chexcomp.py", "prog.chex"], check=True)
raw = open("out.chexc", "rb").read()
r = subprocess.run([sys.executable, "vm.py", "out.chexc"], capture_output=True, text=True, check=True)
print(json.dumps({
    "bytecode_len": len(raw),
    "vm_out": r.stdout,
}))
""", """; bytes 0..1: magic 'hi'
; byte 2..4: str 0 65 ('A')
str 0 65
; byte 5..7: str 1 65 ('A')
str 1 65
; byte 8..10: str 2 88 ('X')
str 2 88
; byte 11..14: jmpeq 0 1 17 (jump over pr 2!)
jmpeq 0 1 17
; byte 15..16: pr 2 (skipped!)
pr 2
; byte 17..18: pr 0
pr 0
"""),
        run_config={"entry": "driver.py"},
        initial_input_files=["prog.chex"],
        schema_description='JSON object with `bytecode_len` (int) and `vm_out` (string).',
        subtopic="chex_jeq_branch",
    ))

    # B-py-08 (bugfix): Fix `jeq` (0x5) equality condition inversion in `Ccode-archives/CHex/vm.py`
    _safe_add(train, errors, "w35_b_py_chex_03", lambda: build_bugfix_row(
        task_id="w35_b_py_chex_03",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["chexcomp.py", "vm.py"],
        clean_workspace_files=chex_ws("""import subprocess, sys

subprocess.run([sys.executable, "chexcomp.py", "prog.chex"], check=True)
r = subprocess.run([sys.executable, "vm.py", "out.chexc"], capture_output=True, text=True, check=True)
if r.stdout != "OK":
    print(f"FAIL got={r.stdout!r} want='OK'", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
""", """str 0 79
str 1 79
str 2 75
str 3 88
jmpeq 0 1 20
pr 3
pr 0
pr 2
"""),
        bug_file="vm.py",
        bug_old='if int(memory[int(hexcode[offset + 1], 16)], 16) == int(memory[int(hexcode[offset + 2], 16)], 16):',
        bug_new='if int(memory[int(hexcode[offset + 1], 16)], 16) != int(memory[int(hexcode[offset + 2], 16)], 16):',
        run_config={"entry": "driver.py"},
        initial_input_files=["prog.chex"],
        subtopic="chex_jeq_bugfix",
    ))

    # B-py-09 (bugfix): Fix `str` (0x3) instruction pointer stride bug in `Ccode-archives/CHex/vm.py`
    _safe_add(train, errors, "w35_b_py_chex_04", lambda: build_bugfix_row(
        task_id="w35_b_py_chex_04",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["chexcomp.py", "vm.py"],
        clean_workspace_files=chex_ws("""import subprocess, sys

subprocess.run([sys.executable, "chexcomp.py", "prog.chex"], check=True)
r = subprocess.run([sys.executable, "vm.py", "out.chexc"], capture_output=True, text=True, check=True)
if r.stdout != "HI":
    print(f"FAIL got={r.stdout!r} want='HI'", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
""", """str 0 72
str 1 73
pr 0
pr 1
"""),
        bug_file="vm.py",
        bug_old='memory[int(hexcode[offset + 1], 16)] = hexcode[offset + 2]\n        offset += 3',
        bug_new='memory[int(hexcode[offset + 1], 16)] = hexcode[offset + 2]\n        offset += 2',
        run_config={"entry": "driver.py"},
        initial_input_files=["prog.chex"],
        subtopic="chex_store_stride_bugfix",
    ))

    # --- Eval Repo: Dentosal/StackVM (MIT) — Two-Pass Assembler & 64-bit Stack Bytecode VM ---
    repo_ev = "Dentosal/StackVM"
    dsvm_files = {
        "assembler/__init__.py": "",
        "assembler/scanner.py": read_repo_file("python", repo_ev, "assembler/scanner.py"),
        "assembler/assembler.py": read_repo_file("python", repo_ev, "assembler/assembler.py"),
        "stackvm/__init__.py": "",
        "stackvm/byteutil.py": read_repo_file("python", repo_ev, "stackvm/byteutil.py"),
        "stackvm/device.py": read_repo_file("python", repo_ev, "stackvm/device.py"),
        "stackvm/devcodes.py": read_repo_file("python", repo_ev, "stackvm/devcodes.py"),
        "stackvm/devices/__init__.py": "",
        "stackvm/devices/stdio.py": read_repo_file("python", repo_ev, "stackvm/devices/stdio.py"),
        "stackvm/heap.py": read_repo_file("python", repo_ev, "stackvm/heap.py"),
        "stackvm/image.py": read_repo_file("python", repo_ev, "stackvm/image.py"),
        "stackvm/opcodes.py": read_repo_file("python", repo_ev, "stackvm/opcodes.py"),
        "stackvm/operations.py": read_repo_file("python", repo_ev, "stackvm/operations.py"),
        "stackvm/stack.py": read_repo_file("python", repo_ev, "stackvm/stack.py"),
        "stackvm/vm.py": read_repo_file("python", repo_ev, "stackvm/vm.py"),
    }

    def dsvm_ws(driver_py: str) -> dict[str, str]:
        ws = dict(dsvm_files)
        ws["driver.py"] = driver_py
        return ws

    # B-py-eval-01 (exec): Assemble & run factorial(6) subroutine with call/return & stack checkpoint
    _safe_add(eval_, errors, "w35_b_py_stackvm_eval_01", lambda: build_exec_row(
        task_id="w35_b_py_stackvm_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=[k for k in sorted(dsvm_files.keys()) if not k.endswith("__init__.py")],
        workspace_files=dsvm_ws("""import json
from assembler.assembler import Assembler
from stackvm.image import Image
from stackvm.vm import MachineState

src = '''
start:
    push 6
    push :factorial call
    exit

factorial:
    .init:
        dup
    .body:
        dup push 2 lt push :.over jnz
        push 1 sub
        dup rot mul
        swap
        push :.body jmp
    .over:
        drop
        return
'''
data, code = Assembler().assemble(src.strip().split("\\n"))
img = Image.from_sections(data, code)
st = MachineState(img)
steps = 0
try:
    while steps < 500:
        st.step()
        steps += 1
except SystemExit:
    pass
print(json.dumps({
    "code_bytes": len(code),
    "steps": steps,
    "result": st.data_stack.pop(),
    "stack_empty": st.data_stack.empty,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with ints `code_bytes`, `steps`, `result` and bool `stack_empty`.',
        subtopic="dsvm_factorial_call_ret",
    ))

    # B-py-eval-02 (bugfix): Fix `sub` operand order bug in `Dentosal/StackVM/stackvm/operations.py`
    _safe_add(eval_, errors, "w35_b_py_stackvm_eval_02", lambda: build_bugfix_row(
        task_id="w35_b_py_stackvm_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=[k for k in sorted(dsvm_files.keys()) if not k.endswith("__init__.py")],
        clean_workspace_files=dsvm_ws("""import sys
from assembler.assembler import Assembler
from stackvm.image import Image
from stackvm.vm import MachineState

src = '''
start:
    push 30
    push 11
    sub
    exit
'''
data, code = Assembler().assemble(src.strip().split("\\n"))
st = MachineState(Image.from_sections(data, code))
try:
    for _ in range(20):
        st.step()
except SystemExit:
    pass
val = st.data_stack.pop()
if val != 19:
    print(f"FAIL got={val} want=19", file=sys.stderr)
    sys.exit(1)
print("WAVE35_PASS")
"""),
        bug_file="stackvm/operations.py",
        bug_old='self._simple_bin_op("sub",  lambda b, a: (2**64 + b - a) % 2**64)',
        bug_new='self._simple_bin_op("sub",  lambda b, a: (2**64 + a - b) % 2**64)',
        run_config={"entry": "driver.py"},
        subtopic="dsvm_sub_order_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (9 train + 2 eval):
#   Train 1: chirank25/StackVM (MIT) — Stack bytecode VM + two-pass assembler
#   Train 2: YamanQD/Chip8-Emulator (MIT) — CHIP-8 CPU VM
#   Eval:    Amertos/gascage (MIT) — Gas-bounded bytecode VM & assembler
# ===========================================================================

def _build_ts_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: chirank25/StackVM (MIT) ---
    repo1 = "chirank25/StackVM"
    svm_files = {
        "src/vm/opcodes.ts": read_repo_file("typescript", repo1, "src/vm/opcodes.ts"),
        "src/vm/value.ts": read_repo_file("typescript", repo1, "src/vm/value.ts"),
        "src/vm/assembler.ts": read_repo_file("typescript", repo1, "src/vm/assembler.ts"),
        "src/vm/vm.ts": read_repo_file("typescript", repo1, "src/vm/vm.ts"),
    }

    def svm_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(svm_files)
        ws["driver.ts"] = driver_ts
        return ws

    # B-ts-01 (exec): Assemble & execute StackVM loop computing sum 1..6 + step trace count
    _safe_add(train, errors, "w35_b_ts_stackvm_01", lambda: build_exec_row(
        task_id="w35_b_ts_stackvm_01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(svm_files.keys()),
        workspace_files=svm_ws("""import { VM } from "./src/vm/vm.js";

const prog = `
  push 0
  store sum
  push 6
  store n
loop:
  load n
  push 0
  gt
  jz done
  load sum
  load n
  add
  store sum
  load n
  push 1
  sub
  store n
  jmp loop
done:
  load sum
  print
  halt
`;
const vm = new VM(prog);
const res = vm.run(true);
console.log(JSON.stringify({
  output: res.state.output,
  steps: res.steps.length,
  halted: res.state.halted,
  error: res.state.error,
  code_bytes: res.code.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `output` (list of strings), `steps` (int), `halted` (bool), `error` (null/string), `code_bytes` (int).',
        subtopic="stackvm_loop_and_trace",
    ))

    # B-ts-02 (exec): StackVM `call`/`ret` subroutine dispatch & global state checkpoints
    _safe_add(train, errors, "w35_b_ts_stackvm_02", lambda: build_exec_row(
        task_id="w35_b_ts_stackvm_02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(svm_files.keys()),
        workspace_files=svm_ws("""import { VM } from "./src/vm/vm.js";

const prog = `
  push 7
  store x
  push square
  call 0
  load res
  push 11
  add
  print
  halt
square:
  load x
  load x
  mul
  store res
  push 0
  ret
`;
const vm = new VM(prog);
const res = vm.run(false);
console.log(JSON.stringify({
  output: res.state.output,
  final_x: (res.state.globals.get("x") as any)?.val,
  final_res: (res.state.globals.get("res") as any)?.val,
  frames_left: res.state.frames.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `output` (list of strings) and ints `final_x`, `final_res`, `frames_left`.',
        subtopic="stackvm_call_ret",
    ))

    # B-ts-03 (exec): StackVM arithmetic, negation, comparison & division-by-zero trap
    _safe_add(train, errors, "w35_b_ts_stackvm_03", lambda: build_exec_row(
        task_id="w35_b_ts_stackvm_03",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(svm_files.keys()),
        workspace_files=svm_ws("""import { VM } from "./src/vm/vm.js";

const r1 = new VM(`push 15
neg
push 40
add
push 5
div
print
halt`).run(false);
const r2 = new VM(`push 10
push 0
div
halt`).run(false);
console.log(JSON.stringify({
  ok_out: r1.state.output,
  ok_halted: r1.state.halted,
  div0_err: r2.state.error !== null,
  div0_halted: r2.state.halted,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `ok_out` (list of strings), `ok_halted` (bool), `div0_err` (bool), `div0_halted` (bool).',
        subtopic="stackvm_arith_and_trap",
    ))

    # B-ts-04 (bugfix): Fix `SUB` operand order bug in `chirank25/StackVM/src/vm/vm.ts`
    _safe_add(train, errors, "w35_b_ts_stackvm_04", lambda: build_bugfix_row(
        task_id="w35_b_ts_stackvm_04",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(svm_files.keys()),
        clean_workspace_files=svm_ws("""import { VM } from "./src/vm/vm.js";

const res = new VM(`push 25
push 9
sub
print
halt`).run(false);
if (res.state.output[0] !== "16") {
  console.error(`FAIL got=${res.state.output[0]} want=16`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/vm/vm.ts",
        bug_old="if (op === Opcode.SUB) r = x - y;",
        bug_new="if (op === Opcode.SUB) r = y - x;",
        run_config={"entry": "driver.ts"},
        subtopic="stackvm_sub_order_bugfix",
    ))

    # B-ts-05 (bugfix): Fix `JMP_IF_FALSE` jump condition inversion in `chirank25/StackVM/src/vm/vm.ts`
    _safe_add(train, errors, "w35_b_ts_stackvm_05", lambda: build_bugfix_row(
        task_id="w35_b_ts_stackvm_05",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=sorted(svm_files.keys()),
        clean_workspace_files=svm_ws("""import { VM } from "./src/vm/vm.js";

const prog = `
  push 3
  push 9
  gt
  jz skipped
  push 99
  print
  halt
skipped:
  push 42
  print
  halt
`;
const res = new VM(prog).run(false);
if (res.state.output[0] !== "42") {
  console.error(`FAIL got=${res.state.output[0]} want=42`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/vm/vm.ts",
        bug_old="if (!isTruthy(v)) {\n            this.state.pc = addr;",
        bug_new="if (isTruthy(v)) {\n            this.state.pc = addr;",
        run_config={"entry": "driver.ts"},
        subtopic="stackvm_jz_bugfix",
    ))

    # --- Train Repo 2: YamanQD/Chip8-Emulator (MIT) ---
    repo2 = "YamanQD/Chip8-Emulator"
    yc8_cpu = read_repo_file("typescript", repo2, "src/cpu.ts")

    def yc8_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/cpu.ts": yc8_cpu,
            "src/renderer.ts": "export default class Renderer { pixels: number[] = new Array(64*32).fill(0); setPixel(x: number, y: number) { const i = (x & 63) + (y & 31) * 64; this.pixels[i] ^= 1; return !this.pixels[i]; } clear() { this.pixels.fill(0); } render() {} }\n",
            "src/keyboard.ts": "export default class Keyboard { pressed = new Set<number>(); onNextKeyPress: any = null; isKeyPressed(k: number) { return this.pressed.has(k); } }\n",
            "src/speaker.ts": "export default class Speaker { play(_f: number) {} stop() {} }\n",
            "driver.ts": driver_ts,
        }

    # B-ts-06 (exec): CHIP-8 register ALU (`8XY4` carry, `8XY5` borrow, `8XY7` reverse sub, `8XYE` shl)
    _safe_add(train, errors, "w35_b_ts_chip8_01", lambda: build_exec_row(
        task_id="w35_b_ts_chip8_01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/cpu.ts"],
        workspace_files=yc8_ws("""import CPU from "./src/cpu";
import Renderer from "./src/renderer";
import Keyboard from "./src/keyboard";
import Speaker from "./src/speaker";

const cpu: any = new CPU(new Renderer() as any, new Keyboard() as any, new Speaker() as any);
cpu.executeInstruction(0x60C8); // V0 = 200
cpu.executeInstruction(0x6164); // V1 = 100
cpu.executeInstruction(0x8014); // V0 += V1 -> V0 = 44, VF = 1
const addRes = [cpu.v[0], cpu.v[0xF]];
cpu.executeInstruction(0x8017); // V0 = V1 - V0 -> 56, VF = 1 (V1 > V0)
const subnRes = [cpu.v[0], cpu.v[0xF]];
cpu.executeInstruction(0x800E); // SHL V0 -> 112, VF = 0
console.log(JSON.stringify({
  add_res: addRes,
  subn_res: subnRes,
  shl_v0: cpu.v[0],
  shl_vf: cpu.v[0xF],
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with 2-int lists `add_res`, `subn_res` and ints `shl_v0`, `shl_vf`.',
        subtopic="ts_chip8_alu_flags",
    ))

    # B-ts-07 (exec): CHIP-8 CALL/RET, skip-if-not-equal (4XNN), and BCD/memory load-store (FX33/FX55/FX65)
    _safe_add(train, errors, "w35_b_ts_chip8_02", lambda: build_exec_row(
        task_id="w35_b_ts_chip8_02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/cpu.ts"],
        workspace_files=yc8_ws("""import CPU from "./src/cpu";
import Renderer from "./src/renderer";
import Keyboard from "./src/keyboard";
import Speaker from "./src/speaker";

const cpu: any = new CPU(new Renderer() as any, new Keyboard() as any, new Speaker() as any);
cpu.executeInstruction(0x6095); // V0 = 149
cpu.executeInstruction(0xA300); // I = 0x300
cpu.executeInstruction(0xF033); // BCD(149) -> mem[0x300..0x302] = [1, 4, 9]
cpu.executeInstruction(0x2250); // CALL 0x250
const pcAfterCall = cpu.pc;
cpu.executeInstruction(0x00EE); // RET
console.log(JSON.stringify({
  bcd: [cpu.memory[0x300], cpu.memory[0x301], cpu.memory[0x302]],
  pc_after_call: pcAfterCall,
  pc_after_ret: cpu.pc,
  stack_len: cpu.stack.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with 3-int list `bcd` and ints `pc_after_call`, `pc_after_ret`, `stack_len`.',
        subtopic="ts_chip8_bcd_call_ret",
    ))

    # B-ts-08 (bugfix): Fix `8XY5` borrow-flag condition bug in `YamanQD/Chip8-Emulator/src/cpu.ts`
    _safe_add(train, errors, "w35_b_ts_chip8_03", lambda: build_bugfix_row(
        task_id="w35_b_ts_chip8_03",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/cpu.ts"],
        clean_workspace_files=yc8_ws("""import CPU from "./src/cpu";
import Renderer from "./src/renderer";
import Keyboard from "./src/keyboard";
import Speaker from "./src/speaker";

const cpu: any = new CPU(new Renderer() as any, new Keyboard() as any, new Speaker() as any);
cpu.executeInstruction(0x6032); // V0 = 50
cpu.executeInstruction(0x6114); // V1 = 20
cpu.executeInstruction(0x8015); // V0 -= V1 -> 30, VF = 1
if (cpu.v[0] !== 30 || cpu.v[0xF] !== 1) {
  console.error(`FAIL V0=${cpu.v[0]} VF=${cpu.v[0xF]}`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/cpu.ts",
        bug_old="case 0x5:\n\t\t\t\t\t\tthis.v[0xF] = 0;\n\t\t\t\t\t\tif (this.v[x] > this.v[y]) {\n\t\t\t\t\t\t\tthis.v[0xF] = 1;\n\t\t\t\t\t\t}",
        bug_new="case 0x5:\n\t\t\t\t\t\tthis.v[0xF] = 0;\n\t\t\t\t\t\tif (this.v[x] < this.v[y]) {\n\t\t\t\t\t\t\tthis.v[0xF] = 1;\n\t\t\t\t\t\t}",
        run_config={"entry": "driver.ts"},
        subtopic="ts_chip8_sub_borrow_bugfix",
    ))

    # B-ts-09 (bugfix): Fix `4XNN` skip-if-not-equal bug in `YamanQD/Chip8-Emulator/src/cpu.ts`
    _safe_add(train, errors, "w35_b_ts_chip8_04", lambda: build_bugfix_row(
        task_id="w35_b_ts_chip8_04",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/cpu.ts"],
        clean_workspace_files=yc8_ws("""import CPU from "./src/cpu";
import Renderer from "./src/renderer";
import Keyboard from "./src/keyboard";
import Speaker from "./src/speaker";

const cpu: any = new CPU(new Renderer() as any, new Keyboard() as any, new Speaker() as any);
cpu.executeInstruction(0x600A); // V0 = 10, PC = 0x202
const before = cpu.pc;
cpu.executeInstruction(0x4005); // SNE V0, 5 -> must skip (+4 total)
if (cpu.pc !== before + 4) {
  console.error(`FAIL PC=${cpu.pc} want=${before + 4}`);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/cpu.ts",
        bug_old="case 0x4000:\n\t\t\t\tif (this.v[x] !== (opcode & 0x00FF)) {\n\t\t\t\t\tthis.pc += 2;\n\t\t\t\t}",
        bug_new="case 0x4000:\n\t\t\t\tif (this.v[x] === (opcode & 0x00FF)) {\n\t\t\t\t\tthis.pc += 2;\n\t\t\t\t}",
        run_config={"entry": "driver.ts"},
        subtopic="ts_chip8_sne_bugfix",
    ))

    # --- Eval Repo: Amertos/gascage (MIT) — Gas-bounded bytecode VM & assembler ---
    repo_ev = "Amertos/gascage"
    gc_files = {
        "src/core/isa.ts": read_repo_file("typescript", repo_ev, "src/core/isa.ts"),
        "src/core/program.ts": read_repo_file("typescript", repo_ev, "src/core/program.ts"),
        "src/core/vm.ts": read_repo_file("typescript", repo_ev, "src/core/vm.ts"),
    }

    def gc_ws(driver_ts: str) -> dict[str, str]:
        ws = dict(gc_files)
        ws["driver.ts"] = driver_ts
        return ws

    # B-ts-eval-01 (exec): Gas-metered basic-block bytecode execution, loop gas accounting & OutOfGas trap
    _safe_add(eval_, errors, "w35_b_ts_gascage_eval_01", lambda: build_exec_row(
        task_id="w35_b_ts_gascage_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=sorted(gc_files.keys()),
        workspace_files=gc_ws("""import { Builder } from "./src/core/program";
import { run } from "./src/core/vm";

// Compute 1 + 2 + ... + 5 using local 0 (i) and local 1 (sum)
const b = new Builder();
const fb = b.fn("main", 0, 2);
fb.const(5).store(0).const(0).store(1).jmp("loop")
  .block("loop")
  .load(0).const(0).igt().jz("done")
  .load(1).load(0).iadd(32).store(1)
  .load(0).const(1).isub(32).store(0)
  .jmp("loop")
  .block("done")
  .load(1).halt();

const prog = b.assemble();
const rOk = run(prog, [], { gasLimit: 500 });
const rOog = run(prog, [], { gasLimit: 20 });
console.log(JSON.stringify({
  ok_kind: rOk.kind,
  ok_val: rOk.kind === "ok" ? rOk.value : -1,
  ok_gas: rOk.gasUsed,
  ok_blocks: rOk.blocks,
  oog_kind: rOog.kind,
  oog_trap: rOog.kind === "trap" ? rOog.trap : "",
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `ok_kind` (string), `ok_val` (int), `ok_gas` (int), `ok_blocks` (int), `oog_kind` (string), `oog_trap` (string).',
        subtopic="gascage_metered_vm_loop",
    ))

    # B-ts-eval-02 (bugfix): Fix `IDIV` division-by-zero trap check in `Amertos/gascage/src/core/vm.ts`
    _safe_add(eval_, errors, "w35_b_ts_gascage_eval_02", lambda: build_bugfix_row(
        task_id="w35_b_ts_gascage_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=sorted(gc_files.keys()),
        clean_workspace_files=gc_ws("""import { Builder } from "./src/core/program";
import { run, Trap } from "./src/core/vm";

const b1 = new Builder();
b1.fn("main", 0, 0).const(42).const(6).idiv().halt();
const r1 = run(b1.assemble(), [], { gasLimit: 100 });

const b2 = new Builder();
b2.fn("main", 0, 0).const(42).const(0).idiv().halt();
const r2 = run(b2.assemble(), [], { gasLimit: 100 });

if (r1.kind !== "ok" || r1.value !== 7 || r2.kind !== "trap" || r2.trap !== Trap.DivByZero) {
  console.error("FAIL", r1, r2);
  process.exit(1);
}
console.log("WAVE35_PASS");
"""),
        bug_file="src/core/vm.ts",
        bug_old="case 8: {\n        const b = stack[--sp] ?? 0;\n        const a = stack[sp - 1] ?? 0;\n        if (b === 0) return fail(Trap.DivByZero);",
        bug_new="case 8: {\n        const b = stack[--sp] ?? 0;\n        const a = stack[sp - 1] ?? 0;\n        if (b !== 0) return fail(Trap.DivByZero);",
        run_config={"entry": "driver.ts"},
        subtopic="gascage_idiv_trap_bugfix",
    ))


# ===========================================================================
# FORTH (`gforth`) (9 train + 2 eval):
#   Train 1: AshleyF/Forthkit (MIT) — 16-bit Register Bytecode VM & Assembler in Forth
#   Train 2: urlysses/1991 (Unlicense) — Forth view-template compiler & route matcher
#   Eval:    susam/may4 (MIT) — Run-length bytecode decoder/renderer in Forth
# ===========================================================================

def _build_forth_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: AshleyF/Forthkit (MIT) — 16-bit Register VM + Assembler in Forth ---
    repo1 = "AshleyF/Forthkit"
    fk_mem = read_repo_file("forth", repo1, "hardware/shared/memory.fs")
    fk_mach = read_repo_file("forth", repo1, "hardware/register/machine.fs")
    fk_asm = read_repo_file("forth", repo1, "hardware/register/assembler.fs")

    def fk_ws(driver_fs: str) -> dict[str, str]:
        return {
            "shared/memory.fs": fk_mem,
            "register/machine.fs": fk_mach,
            "register/assembler.fs": fk_asm,
            "register/driver.fs": driver_fs,
        }

    # B-forth-01 (exec): Assemble & step 16-bit register VM instructions (lit8, add, mul, shl, nand)
    _safe_add(train, errors, "w35_b_fs_forthkit_01", lambda: build_exec_row(
        task_id="w35_b_fs_forthkit_01",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo1,
        oss_files=["hardware/shared/memory.fs", "hardware/register/machine.fs", "hardware/register/assembler.fs"],
        workspace_files=fk_ws("""require machine.fs
require assembler.fs

2 constant rA
3 constant rB
4 constant rC
5 constant rD

hard-reset
  7 rA lit8,
  6 rB lit8,
  rC rB rA mul,
  3 rD lit8,
  rC rC rD add,
  2 rD lit8,
  rD rC rD shl,
  7 steps

s\\" {\\"rC\\":" type rC reg @ 0 .r
s\\" ,\\"rD\\":" type rD reg @ 0 .r
s\\" ,\\"pc\\":" type pc reg @ 0 .r
." }" cr
bye
"""),
        run_config={"entry": "register/driver.fs"},
        schema_description='JSON object with ints `rC`, `rD`, `pc`.',
        subtopic="forthkit_register_vm_alu",
    ))

    # B-forth-02 (exec): Forthkit conditional move (`cp?,`), memory `st16+,`/`ld16+,` auto-increment
    _safe_add(train, errors, "w35_b_fs_forthkit_02", lambda: build_exec_row(
        task_id="w35_b_fs_forthkit_02",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo1,
        oss_files=["hardware/shared/memory.fs", "hardware/register/machine.fs", "hardware/register/assembler.fs"],
        workspace_files=fk_ws("""require machine.fs
require assembler.fs

2 constant rX
3 constant rY
4 constant rZ
5 constant rW

hard-reset
  4 rX lit8,
  120 rY lit8,
  99 rZ lit8,
  rZ rY rX st16+,
  120 rY lit8,
  rW rY rX ld16+,
  0 rX lit8,
  55 rY lit8,
  rZ rY rX cp?,
  9 steps

s\\" {\\"mem120\\":" type 120 s@ 0 .r
s\\" ,\\"rW\\":" type rW reg @ 0 .r
s\\" ,\\"rY_after\\":" type rY reg @ 0 .r
s\\" ,\\"rZ_cp\\":" type rZ reg @ 0 .r
." }" cr
bye
"""),
        run_config={"entry": "register/driver.fs"},
        schema_description='JSON object with ints `mem120`, `rW`, `rY_after`, `rZ_cp`.',
        subtopic="forthkit_mem_and_cond_cp",
    ))

    # B-forth-03 (exec): Forthkit assembler `skip,`/`start,` forward jump patching & bitwise `and,`/`or,` macros
    _safe_add(train, errors, "w35_b_fs_forthkit_03", lambda: build_exec_row(
        task_id="w35_b_fs_forthkit_03",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo1,
        oss_files=["hardware/shared/memory.fs", "hardware/register/machine.fs", "hardware/register/assembler.fs"],
        workspace_files=fk_ws("""require machine.fs
require assembler.fs

2 constant rA
3 constant rB
4 constant rC

hard-reset
  skip,
    99 rA lit8,
  start,
  $3C rA lit8,
  $0F rB lit8,
  rC rB rA and,
  5 steps

s\\" {\\"rA\\":" type rA reg @ 0 .r
s\\" ,\\"rC\\":" type rC reg @ 0 .r
s\\" ,\\"bytes_emitted\\":" type here 0 .r
." }" cr
bye
"""),
        run_config={"entry": "register/driver.fs"},
        schema_description='JSON object with ints `rA`, `rC`, `bytes_emitted`.',
        subtopic="forthkit_jump_patch_and_logic",
    ))

    # B-forth-04 (bugfix): Fix `shr` shift direction bug in `AshleyF/Forthkit/hardware/register/machine.fs`
    _safe_add(train, errors, "w35_b_fs_forthkit_04", lambda: build_bugfix_row(
        task_id="w35_b_fs_forthkit_04",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo1,
        oss_files=["hardware/shared/memory.fs", "hardware/register/machine.fs", "hardware/register/assembler.fs"],
        clean_workspace_files=fk_ws("""require machine.fs
require assembler.fs

2 constant rX
3 constant rY
4 constant rZ

: check-shr
  hard-reset
    3 rX lit8,
    80 rY lit8,
    rZ rY rX shr,
    3 steps
  rZ reg @ 10 = if ." WAVE35_PASS" cr else ." FAIL got=" rZ reg @ . cr 1 (bye) then ;
check-shr
bye
"""),
        bug_file="register/machine.fs",
        bug_old=": shr swap 16bit swap rshift ;",
        bug_new=": shr swap 16bit swap lshift ;",
        run_config={"entry": "register/driver.fs"},
        subtopic="forthkit_shr_bugfix",
    ))

    # B-forth-05 (bugfix): Fix `2nybbles,` packing shift bug in `AshleyF/Forthkit/hardware/register/assembler.fs`
    _safe_add(train, errors, "w35_b_fs_forthkit_05", lambda: build_bugfix_row(
        task_id="w35_b_fs_forthkit_05",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo1,
        oss_files=["hardware/shared/memory.fs", "hardware/register/machine.fs", "hardware/register/assembler.fs"],
        clean_workspace_files=fk_ws("""require machine.fs
require assembler.fs

2 constant rX
3 constant rY
4 constant rZ

: check-add
  hard-reset
    11 rX lit8,
    31 rY lit8,
    rZ rY rX add,
    3 steps
  rZ reg @ 42 = if ." WAVE35_PASS" cr else ." FAIL got=" rZ reg @ . cr 1 (bye) then ;
check-add
bye
"""),
        bug_file="register/assembler.fs",
        bug_old=": 2nybbles, ( x i -- ) 4 lshift or c, ;",
        bug_new=": 2nybbles, ( x i -- ) 2 lshift or c, ;",
        run_config={"entry": "register/driver.fs"},
        subtopic="forthkit_nybble_encode_bugfix",
    ))

    # --- Train Repo 2: urlysses/1991 (Unlicense) — Forth view-template compiler & route matcher ---
    repo2 = "urlysses/1991"
    f1991 = read_repo_file("forth", repo2, "1991.fs")

    def f1991_ws(driver_fs: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        ws = {"1991.fs": f1991, "driver.fs": driver_fs}
        if extra:
            ws.update(extra)
        return ws

    # B-forth-06 (exec): Forth embedded template compilation (`<$ ... $>` evaluation via `parse-view`/`render-view`)
    _safe_add(train, errors, "w35_b_fs_1991_01", lambda: build_exec_row(
        task_id="w35_b_fs_1991_01",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo2,
        oss_files=["1991.fs"],
        workspace_files=f1991_ws("""include 1991.fs
s" views" set-view-path
: emit-sum ( -- ) 6 7 * 0 <# #s #> $type ;
s" page.html" render-view
s\\" {\\"rendered\\":\\"" type type s\\" \\"}" type cr
bye
""", {"views/page.html": "ans=<$ emit-sum $>!"}),
        run_config={"entry": "driver.fs"},
        initial_input_files=["views/page.html"],
        schema_description='JSON object with string `rendered`.',
        subtopic="forth_1991_template_eval",
    ))

    # B-forth-07 (exec): Forth string primitives (`str-count`, `trim`, `reverse`, `store-query-string`)
    _safe_add(train, errors, "w35_b_fs_1991_02", lambda: build_exec_row(
        task_id="w35_b_fs_1991_02",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo2,
        oss_files=["1991.fs"],
        workspace_files=f1991_ws("""include 1991.fs
create buf 5 allot
s" FORTH" buf swap move
buf 5 reverse
s" /api/items?tag=vm" store-query-string
s\\" {\\"path\\":\\"" type type s\\" \\"" type
s\\" ,\\"query\\":\\"" type get-query-string type s\\" \\"" type
s\\" ,\\"rev\\":\\"" type buf 5 type s\\" \\"" type
s\\" ,\\"slashes\\":" type s" /a/b/c/d" s" /" str-count 0 .r
." }" cr
bye
"""),
        run_config={"entry": "driver.fs"},
        schema_description='JSON object with strings `path`, `query`, `rev` and int `slashes`.',
        subtopic="forth_1991_string_and_query_parser",
    ))

    # B-forth-08 (bugfix): Fix `str-count` loop counter increment bug in `urlysses/1991/1991.fs`
    _safe_add(train, errors, "w35_b_fs_1991_03", lambda: build_bugfix_row(
        task_id="w35_b_fs_1991_03",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo2,
        oss_files=["1991.fs"],
        clean_workspace_files=f1991_ws("""include 1991.fs
: check-cnt
  s" a::b::c::d" s" ::" str-count 3 =
  if ." WAVE35_PASS" cr else ." FAIL" cr 1 (bye) then ;
check-cnt
bye
"""),
        bug_file="1991.fs",
        bug_old="while 2over nip /string\n        r> 1+ >r",
        bug_new="while 2over nip /string\n        r> 2 + >r",
        run_config={"entry": "driver.fs"},
        subtopic="forth_1991_str_count_bugfix",
    ))

    # B-forth-09 (bugfix): Fix `reverse` pointer stride bug in `urlysses/1991/1991.fs`
    _safe_add(train, errors, "w35_b_fs_1991_04", lambda: build_bugfix_row(
        task_id="w35_b_fs_1991_04",
        split="train",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo2,
        oss_files=["1991.fs"],
        clean_workspace_files=f1991_ws("""include 1991.fs
create b 4 allot
: check-rev
  s" ABCD" b swap move
  b 4 reverse
  b 4 s" DCBA" compare 0=
  if ." WAVE35_PASS" cr else ." FAIL got=" b 4 type cr 1 (bye) then ;
check-rev
bye
"""),
        bug_file="1991.fs",
        bug_old=": reverse ( caddr u -- )                        \\ reverse a string\n    1- bounds begin 2dup > while\n        2dup exchange\n    -1 /string\n    repeat 2drop ;",
        bug_new=": reverse ( caddr u -- )                        \\ reverse a string\n    1- bounds begin 2dup > while\n        2dup exchange\n    -2 /string\n    repeat 2drop ;",
        run_config={"entry": "driver.fs"},
        subtopic="forth_1991_reverse_bugfix",
    ))

    # --- Eval Repo: susam/may4 (MIT) — Run-length bytecode decoder in Forth ---
    repo_ev = "susam/may4"
    may4_fs = read_repo_file("forth", repo_ev, "may4.fs")

    # B-forth-eval-01 (exec): Execute Forth RLE bytecode stream & verify line/star/space counts
    _safe_add(eval_, errors, "w35_b_fs_may4_eval_01", lambda: build_exec_row(
        task_id="w35_b_fs_may4_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo_ev,
        oss_files=["may4.fs"],
        workspace_files={"may4.fs": may4_fs, "driver.fs": "include may4.fs\nbye\n"},
        run_config={"entry": "driver.fs"},
        expected_builder=lambda res: {
            "line_count": len(res["stdout"].splitlines()),
            "star_count": res["stdout"].count("*"),
            "space_count": res["stdout"].count(" "),
            "first_line_len": len(res["stdout"].splitlines()[0]) if res["stdout"].splitlines() else 0,
        },
        schema_description='JSON object with ints `line_count`, `star_count`, `space_count`, `first_line_len`.',
        subtopic="forth_may4_rle_bytecode",
    ))

    # B-forth-eval-02 (bugfix): Fix RLE space opcode threshold (`20`) in `susam/may4/may4.fs`
    _safe_add(eval_, errors, "w35_b_fs_may4_eval_02", lambda: build_bugfix_row(
        task_id="w35_b_fs_may4_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="forth",
        oss_repo=repo_ev,
        oss_files=["may4.fs"],
        clean_workspace_files={
            "may4.fs": may4_fs.split("41 11")[0],
            "driver.fs": """variable total-spaces
0 total-spaces !
: spaces ( n -- ) dup total-spaces +! spaces ;
include may4.fs
: check-rle
  25 print
  total-spaces @ 5 =
  if ." WAVE35_PASS" cr else ." FAIL got=" total-spaces @ . cr 1 (bye) then ;
check-rle
bye
""",
        },
        bug_file="may4.fs",
        bug_old="dup 20 > if  20 - spaces  else",
        bug_new="dup 20 > if  10 - spaces  else",
        run_config={"entry": "driver.fs"},
        subtopic="forth_may4_rle_opcode_bugfix",
    ))


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    _build_c_track_b(train, eval_, errors)
    _build_rust_track_b(train, eval_, errors)
    _build_go_track_b(train, eval_, errors)
    _build_python_track_b(train, eval_, errors)
    _build_ts_track_b(train, eval_, errors)
    _build_forth_track_b(train, eval_, errors)
    return train, eval_, errors
