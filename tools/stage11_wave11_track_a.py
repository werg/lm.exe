"""Track 11A — Unseen / Non-Mainstream Real-OSS Language Specs, Esoteric/Functional/Logic VMs,
Spec-to-Exec Interpreters, Stateful Paradigm Repair & CLI FS-Delta (14 tasks: 9 train / 5 dev).

Directly targets `AlienLangBench` zero-shot transfer (`22% -> 40%+`):
  - Track 11A-single (`single_train.jsonl`: 7, `single_dev.jsonl`: 4 -> 11 tasks, `dispatch_unified_verifier`):
      * 6 Distinct Unseen-Language Spec-to-Exec + Compact `<state_note>` tasks (`wave30_exec_json`, 4 train / 2 dev):
          11A-01 (train, gleam):  `gleam-lang/gleam`          — Gleam ADT Pipe-Transform & Result-Fold Spec (6w)
          11A-02 (train, nim):    `nim-lang/Nim`              — Nim Effect-Tag & Register-Macro VM Spec (7w)
          11A-03 (train, pony):   `ponylang/ponyc`            — Pony Reference-Capability (`iso`/`val`/`trn`) Actor-Mailbox VM (6w)
          11A-04 (train, prql):   `prql/prql`                 — PRQL Relational Derive/Filter/Window-Aggregate Pipeline (7w)
          11A-05 (dev,   elixir): `elixir-lang/elixir`        — Elixir GenServer/ETS Pattern-Dispatch & Accumulator Spec (7w)
          11A-06 (dev,   odin):   `odin-lang/Odin`            — Odin Explicit-Context Allocator & SOA-Lane Transform Spec (6w)
      * 3 Non-Mainstream Language Stateful Repair tasks (`wave31_native_bugfix`, 2 train / 1 dev):
          11A-07 (train, prolog): `SWI-Prolog/packages-clib`  — Stratified Reachability & Cycle-Safe Cost Minimization (`swipl`)
          11A-08 (train, forth):  `howerj/libforth`           — Forth Stack-Frame Windowed Accumulator & Saturation VM (`gforth`)
          11A-09 (dev,   ocaml):  `ocaml/dune`                — OCaml Persistent Build-Graph Cycle-Aware Topological Resolver (`ocamlc`)
      * 2 Multi-File Stateful CLI FS-Delta tasks (`neural_filesystem_delta`, live `node` oracle, 1 train / 1 dev):
          11A-10 (train, js):     `micromatch/anymatch`       — Pattern-Filtered Stale Artifact Pruner & Audit-Manifest FS-Delta
          11A-11 (dev,   js):     `sindresorhus/locate-path`  — Priority Config Resolver, Template Emitter & Lockfile FS-Delta
  - Track 11A-bridge (`bridge_train.jsonl`: 2, `bridge_dev.jsonl`: 1 -> 3 tasks, `ReactiveSession`):
      11A-12 (train, rust):       `gluon-lang/gluon`          — Gluon Static-Typed Functional VM 3-Level `coro.*` + SQLite + FS + handover
      11A-13 (train, rust):       `boa-dev/boa`               — Boa Bytecode VM 3-Level `coro.*` + `proc.exec` + FS + `coro.list`
      11A-14 (dev,   rust):       `rune-rs/rune`              — Rune Async-Stack VM 3-Level `coro.*` + `coro.fork` + SQLite + FS + handover
"""
from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from stage11_wave11_common import (
    LINEAGE,
    TRACK11A_BRIDGE_NAME,
    TRACK11A_SINGLE_NAME,
    clone_strict_oss_repo_w11,
    collect_text_snippets,
    normalize_repo_url,
    rss_mib,
    slug_id,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages
from tinker_multimodal.apply_world import world_delta


def _tool_call_msg(call_id: str, name: str, arg: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"arguments": [arg]}),
                },
            }
        ],
    }


def _complete_msg(value: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps({"type": "complete", "kind": "return", "value": value}),
    }


def _capture_fs_tree(root: Path) -> dict[str, dict[str, str]]:
    tree: dict[str, dict[str, str]] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            tree[rel] = {"kind": "directory", "mode": "0755"}
        elif p.is_file():
            tree[rel] = {"kind": "file", "mode": "0644", "content": p.read_text(encoding="utf-8")}
    return tree


def _write_fs_tree(root: Path, tree: dict[str, dict[str, str]]) -> None:
    for rel, node in sorted(tree.items()):
        p = root / rel
        if node["kind"] == "directory":
            p.mkdir(parents=True, exist_ok=True)
            os.chmod(p, int(node["mode"], 8))
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(node["content"], encoding="utf-8")
            os.chmod(p, int(node["mode"], 8))


def _verify_single_live(row: dict[str, Any], gold_pred: str, neg_pred: str) -> tuple[dict[str, Any], dict[str, Any]]:
    g = dispatch_unified_verifier(row, gold_pred)
    if not g.get("passed"):
        raise RuntimeError(f"{row['id']}: GOLD failed dispatch_unified_verifier: {g}")
    n = dispatch_unified_verifier(row, neg_pred)
    if n.get("passed"):
        raise RuntimeError(f"{row['id']}: NEGATIVE unexpectedly PASSED dispatch_unified_verifier: {n}")
    return g, n


# =============================================================================
# 6 Distinct Unseen-Language Spec-to-Exec Generators (with exact `<state_note>`)
# =============================================================================

def _spec_11a_01_gleam_adt() -> tuple[str, dict[str, Any], str]:
    """Gleam-style Algebraic ADT (`Ok(v)` / `Err(code)` / `Tagged(tag, v)`) pipe-fold spec over 6 windows."""
    MOD = 997
    slots = [17, 43, 29, 61]
    err_count = 0
    acc = 5
    h = 313
    windows = [
        [("PIPE_MAP", 0, 11), ("TRY_DIV", 1, 4), ("FOLD_XOR", 2, 0), ("GUARD_CLAMP", 3, 50)],
        [("TRY_DIV", 0, 0), ("PIPE_MAP", 2, 19), ("TAG_SWAP", 1, 3), ("FOLD_XOR", 3, 2)],
        [("PIPE_MAP", 1, 23), ("GUARD_CLAMP", 0, 40), ("TRY_DIV", 3, 5), ("FOLD_XOR", 0, 1)],
        [("TAG_SWAP", 0, 2), ("TRY_DIV", 2, 0), ("PIPE_MAP", 3, 17), ("GUARD_CLAMP", 1, 60)],
        [("FOLD_XOR", 1, 3), ("PIPE_MAP", 0, 31), ("TRY_DIV", 2, 3), ("TAG_SWAP", 2, 3)],
        [("GUARD_CLAMP", 2, 45), ("PIPE_MAP", 3, 13), ("FOLD_XOR", 2, 0), ("TRY_DIV", 1, 7)],
    ]
    snaps = []
    win_hashes = []
    for w_idx, ops in enumerate(windows, 1):
        for op, a, b in ops:
            if op == "PIPE_MAP":
                slots[a] = (slots[a] * 3 + b) % MOD
                acc = (acc + slots[a]) % MOD
            elif op == "TRY_DIV":
                if b == 0:
                    err_count += 1
                    acc = (acc + 7 * err_count) % MOD
                else:
                    slots[a] = (slots[a] // b) + (slots[a] % b)
                    acc = (acc ^ slots[a]) % MOD
            elif op == "FOLD_XOR":
                slots[a] = ((slots[a] ^ slots[b]) + w_idx * 5) % MOD
            elif op == "GUARD_CLAMP":
                if slots[a] > b:
                    slots[a] = b + (slots[a] % 11)
                else:
                    slots[a] = (slots[a] + b) % MOD
            elif op == "TAG_SWAP":
                slots[a], slots[b] = (slots[b] + 3) % MOD, (slots[a] + 5) % MOD
        for v in slots:
            h = (h * 37 + v) % 1000003
        h = (h * 37 + acc + err_count) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} s={slots} acc={acc} err={err_count} h={h}</state_note>")

    expected = {
        "final_slots": slots,
        "acc": acc,
        "err_count": err_count,
        "window_hashes": win_hashes,
        "checksum": sum(slots) + acc,
    }
    lines = [
        f"### Unseen Gleam-Style ADT Pipe-Fold Spec (6 windows, mod `{MOD}`)",
        "- **Initial State**: `slots = [17, 43, 29, 61]`, `acc = 5`, `err_count = 0`, `h = 313`.",
        "- **Semantics** (`//` integer floor division, `%` nonnegative remainder, `^` bitwise XOR):",
        "  - `PIPE_MAP(a, k)`: `slots[a] = (slots[a] * 3 + k) % 997`; `acc = (acc + slots[a]) % 997`.",
        "  - `TRY_DIV(a, d)`: if `d == 0` -> returns `Err(DivZero)`: `err_count += 1`, `acc = (acc + 7 * err_count) % 997` (`slots[a]` unchanged). Else `Ok`: `slots[a] = (slots[a] // d) + (slots[a] % d)`; `acc = (acc ^ slots[a]) % 997`.",
        "  - `FOLD_XOR(a, b)`: `slots[a] = ((slots[a] ^ slots[b]) + w * 5) % 997` (where `w` is 1-based window index).",
        "  - `GUARD_CLAMP(a, lim)`: if `slots[a] > lim` then `slots[a] = lim + (slots[a] % 11)` else `slots[a] = (slots[a] + lim) % 997`.",
        "  - `TAG_SWAP(a, b)`: simultaneously `slots[a], slots[b] = (slots[b] + 3) % 997, (slots[a] + 5) % 997`.",
        "- **End-of-Window Checkpoint** (after each window `w = 1..6`):",
        "  - For each `v` in `slots[0..3]`: `h = (h * 37 + v) % 1000003`; then `h = (h * 37 + acc + err_count) % 1000003`.",
        "  - Emit `<state_note>w=W s=[...] acc=A err=E h=H</state_note>`.",
    ]
    for w_idx, ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**: " + " |> ".join(f"{op}({a},{b})" for op, a, b in ops))
    return "\n".join(lines), expected, "\n".join(snaps)


def _spec_11a_02_nim_effects() -> tuple[str, dict[str, Any], str]:
    """Nim-style effect-tracked register & macro-pragma VM over 7 windows."""
    MOD = 1009
    reg = [12, 25, 38, 51, 64]
    eff_mask = 0  # bitmask of triggered effect tags: IO=1, ALLOC=2, PANIC_GUARD=4, GC=8
    macro_ticks = 0
    h = 419
    windows = [
        [("EMIT_ADD", 0, 1, 9), ("PRAGMA_TAG", 1, 0, 0), ("ROT_MIX", 2, 3, 5)],
        [("ALLOC_SCALE", 3, 2, 3), ("EMIT_ADD", 4, 0, 14), ("PRAGMA_TAG", 2, 0, 0)],
        [("GUARD_MOD", 1, 4, 17), ("ROT_MIX", 0, 2, 11), ("EMIT_ADD", 3, 1, 6)],
        [("PRAGMA_TAG", 4, 0, 0), ("ALLOC_SCALE", 2, 1, 2), ("GUARD_MOD", 4, 3, 23)],
        [("ROT_MIX", 1, 4, 7), ("EMIT_ADD", 0, 3, 19), ("PRAGMA_TAG", 8, 0, 0)],
        [("ALLOC_SCALE", 4, 0, 4), ("GUARD_MOD", 2, 0, 13), ("ROT_MIX", 3, 1, 8)],
        [("EMIT_ADD", 2, 4, 15), ("GUARD_MOD", 0, 1, 19), ("ALLOC_SCALE", 1, 3, 2)],
    ]
    snaps = []
    win_hashes = []
    for w_idx, ops in enumerate(windows, 1):
        for op, a, b, imm in ops:
            if op == "EMIT_ADD":
                reg[a] = (reg[a] + reg[b] + imm) % MOD
                eff_mask |= 1
            elif op == "PRAGMA_TAG":
                eff_mask |= a
                macro_ticks += 1
                reg[macro_ticks % 5] = (reg[macro_ticks % 5] + eff_mask * 3) % MOD
            elif op == "ROT_MIX":
                reg[a], reg[b] = (reg[b] ^ imm) % MOD, (reg[a] + imm * 2) % MOD
            elif op == "ALLOC_SCALE":
                reg[a] = (reg[a] * imm + reg[b]) % MOD
                eff_mask |= 2
            elif op == "GUARD_MOD":
                d = (reg[b] % imm) + 1
                reg[a] = (reg[a] // d + d * 7) % MOD
                eff_mask |= 4
        # Window GC sweep if bit 3 (8) set: halve max register and clear bit 3
        if eff_mask & 8:
            mx_i = max(range(5), key=lambda i: (reg[i], -i))
            reg[mx_i] = reg[mx_i] // 2
            eff_mask &= ~8
        for v in reg:
            h = (h * 41 + v) % 1000003
        h = (h * 41 + eff_mask + macro_ticks) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} r={reg} mask={eff_mask} mt={macro_ticks} h={h}</state_note>")

    expected = {
        "final_regs": reg,
        "effect_mask": eff_mask,
        "macro_ticks": macro_ticks,
        "window_hashes": win_hashes,
        "sum_regs": sum(reg),
    }
    lines = [
        f"### Unseen Nim-Style Effect-Tracked Register VM Spec (7 windows, mod `{MOD}`)",
        "- **Initial State**: `reg = [12, 25, 38, 51, 64]`, `eff_mask = 0`, `macro_ticks = 0`, `h = 419`.",
        "- **Operations**:",
        "  - `EMIT_ADD(a, b, imm)`: `reg[a] = (reg[a] + reg[b] + imm) % 1009`; `eff_mask |= 1`.",
        "  - `PRAGMA_TAG(bit, 0, 0)`: `eff_mask |= bit`; `macro_ticks += 1`; `idx = macro_ticks % 5`; `reg[idx] = (reg[idx] + eff_mask * 3) % 1009`.",
        "  - `ROT_MIX(a, b, imm)`: simultaneously `reg[a], reg[b] = (reg[b] ^ imm) % 1009, (reg[a] + imm * 2) % 1009`.",
        "  - `ALLOC_SCALE(a, b, imm)`: `reg[a] = (reg[a] * imm + reg[b]) % 1009`; `eff_mask |= 2`.",
        "  - `GUARD_MOD(a, b, imm)`: `d = (reg[b] % imm) + 1`; `reg[a] = (reg[a] // d + d * 7) % 1009`; `eff_mask |= 4`.",
        "- **End-of-Window Effect Sweep** (after each window `w = 1..7`):",
        "  - If `eff_mask & 8 != 0`: find index `i` with largest `reg[i]` (tie-break smallest `i`), set `reg[i] = reg[i] // 2`, clear bit 8 (`eff_mask &= ~8`).",
        "  - For `v` in `reg[0..4]`: `h = (h * 41 + v) % 1000003`; then `h = (h * 41 + eff_mask + macro_ticks) % 1000003`.",
        "  - Emit `<state_note>w=W r=[...] mask=M mt=T h=H</state_note>`.",
    ]
    for w_idx, ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**: " + "; ".join(f"{op}({a},{b},{imm})" for op, a, b, imm in ops))
    return "\n".join(lines), expected, "\n".join(snaps)


def _spec_11a_03_pony_caps() -> tuple[str, dict[str, Any], str]:
    """Pony-style reference-capability (`iso`/`trn`/`val`/`box`) actor-mailbox transfer VM over 6 windows."""
    MOD = 991
    # 4 actors (0..3): each has value and capability tag
    vals = [31, 47, 59, 73]
    caps = ["iso", "val", "trn", "box"]
    rejected = 0
    transfers = 0
    h = 521
    windows = [
        [("CONSUME_SEND", 0, 1, 13), ("FREEZE", 2, 0, 0), ("READ_FOLD", 1, 3, 7)],
        [("CONSUME_SEND", 2, 3, 19), ("MUT_ADD", 3, 0, 11), ("RECOVER_ISO", 2, 0, 29)],
        [("CONSUME_SEND", 2, 0, 17), ("MUT_ADD", 0, 1, 23), ("READ_FOLD", 0, 2, 5)],
        [("FREEZE", 0, 0, 0), ("MUT_ADD", 0, 3, 9), ("RECOVER_ISO", 3, 0, 37)],
        [("CONSUME_SEND", 3, 1, 15), ("READ_FOLD", 2, 0, 11), ("MUT_ADD", 1, 2, 13)],
        [("RECOVER_ISO", 1, 0, 41), ("CONSUME_SEND", 1, 2, 21), ("READ_FOLD", 3, 1, 9)],
    ]
    snaps = []
    win_hashes = []
    for w_idx, ops in enumerate(windows, 1):
        for op, a, b, k in ops:
            if op == "CONSUME_SEND":
                # Only `iso` can be uniquely consumed and transferred across actors
                if caps[a] == "iso":
                    vals[b] = (vals[b] + vals[a] + k) % MOD
                    vals[a] = k % MOD
                    caps[a] = "box"
                    caps[b] = "iso"
                    transfers += 1
                else:
                    rejected += 1
            elif op == "MUT_ADD":
                # Only `iso` or `trn` allows mutation
                if caps[a] in ("iso", "trn"):
                    vals[a] = (vals[a] + vals[b] + k) % MOD
                else:
                    rejected += 1
            elif op == "FREEZE":
                if caps[a] in ("iso", "trn"):
                    caps[a] = "val"
                else:
                    rejected += 1
            elif op == "RECOVER_ISO":
                vals[a] = (vals[a] + k) % MOD
                caps[a] = "iso"
            elif op == "READ_FOLD":
                # Any capability can be read; destination must be mutable or receives val only via recover;
                # here READ_FOLD writes into actor `a` ONLY if `caps[a]` in ("iso", "trn", "box"->promoted to trn)
                vals[a] = ((vals[a] ^ vals[b]) + k) % MOD
                if caps[a] == "box":
                    caps[a] = "trn"
        for i in range(4):
            c_code = {"iso": 1, "trn": 2, "val": 3, "box": 4}[caps[i]]
            h = (h * 29 + vals[i] * 5 + c_code) % 1000003
        h = (h * 29 + transfers * 7 + rejected) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} v={vals} c={caps} tx={transfers} rej={rejected} h={h}</state_note>")

    expected = {
        "final_vals": vals,
        "final_caps": caps,
        "transfers": transfers,
        "rejected": rejected,
        "window_hashes": win_hashes,
    }
    lines = [
        f"### Unseen Pony-Style Reference-Capability Actor-Mailbox VM (6 windows, mod `{MOD}`)",
        "- **Initial State**: 4 actors `0..3`, `vals = [31, 47, 59, 73]`, `caps = [\"iso\", \"val\", \"trn\", \"box\"]`, `transfers = 0`, `rejected = 0`, `h = 521`.",
        "- **Capability Rules**:",
        "  - `CONSUME_SEND(a, b, k)`: allowed ONLY if `caps[a] == \"iso\"`. If allowed: `vals[b] = (vals[b] + vals[a] + k) % 991`, `vals[a] = k % 991`, `caps[a] = \"box\"`, `caps[b] = \"iso\"`, `transfers += 1`. Otherwise: `rejected += 1` (no state change).",
        "  - `MUT_ADD(a, b, k)`: allowed ONLY if `caps[a]` is `\"iso\"` or `\"trn\"`. If allowed: `vals[a] = (vals[a] + vals[b] + k) % 991`. Else: `rejected += 1`.",
        "  - `FREEZE(a, 0, 0)`: allowed ONLY if `caps[a]` is `\"iso\"` or `\"trn\"`; sets `caps[a] = \"val\"`. Else: `rejected += 1`.",
        "  - `RECOVER_ISO(a, 0, k)`: always allowed; sets `vals[a] = (vals[a] + k) % 991` and `caps[a] = \"iso\"`.",
        "  - `READ_FOLD(a, b, k)`: always allowed; sets `vals[a] = ((vals[a] ^ vals[b]) + k) % 991`; if `caps[a] == \"box\"` then `caps[a] = \"trn\"`.",
        "- **End-of-Window Checkpoint** (capability codes: `iso=1, trn=2, val=3, box=4`):",
        "  - For `i = 0..3`: `h = (h * 29 + vals[i] * 5 + cap_code(caps[i])) % 1000003`; then `h = (h * 29 + transfers * 7 + rejected) % 1000003`.",
        "  - Emit `<state_note>w=W v=[...] c=[...] tx=T rej=R h=H</state_note>`.",
    ]
    for w_idx, ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**: " + "; ".join(f"{op}({a},{b},{k})" for op, a, b, k in ops))
    return "\n".join(lines), expected, "\n".join(snaps)


def _spec_11a_04_prql_pipeline() -> tuple[str, dict[str, Any], str]:
    """PRQL-style relational table transform & window-aggregate pipeline over 7 windows."""
    # Table of 5 rows: [id, grp, val, score]
    rows = [
        [1, 0, 14, 100],
        [2, 1, 27, 85],
        [3, 0, 9, 120],
        [4, 1, 33, 70],
        [5, 0, 21, 95],
    ]
    h = 617
    windows = [
        ("DERIVE_SHIFT", 7, 1),
        ("FILTER_BOOST", 20, 15),
        ("GROUP_NORM", 0, 5),
        ("WINDOW_LAG", 1, 3),
        ("DERIVE_SHIFT", 11, 2),
        ("FILTER_BOOST", 35, 19),
        ("GROUP_NORM", 1, 9),
    ]
    snaps = []
    win_hashes = []
    MOD = 977
    for w_idx, (op, p1, p2) in enumerate(windows, 1):
        if op == "DERIVE_SHIFT":
            for r in rows:
                r[2] = (r[2] + p1 + r[1] * p2) % MOD
                r[3] = (r[3] + r[2] // 2) % MOD
        elif op == "FILTER_BOOST":
            for r in rows:
                if r[2] >= p1:
                    r[3] = (r[3] + p2 * 3) % MOD
                else:
                    r[2] = (r[2] + p2) % MOD
        elif op == "GROUP_NORM":
            gvals = [r[2] for r in rows if r[1] == p1]
            gavg = sum(gvals) // len(gvals)
            for r in rows:
                if r[1] == p1:
                    r[3] = (r[3] + gavg + p2) % MOD
                    r[2] = (r[2] + p2) % MOD
        elif op == "WINDOW_LAG":
            prev_vals = [r[2] for r in rows]
            for i in range(len(rows)):
                lag = prev_vals[i - 1] if i > 0 else p1
                rows[i][2] = (rows[i][2] + lag // p2) % MOD
        vals_only = [r[2] for r in rows]
        scores_only = [r[3] for r in rows]
        for v, sc in zip(vals_only, scores_only):
            h = (h * 31 + v * 3 + sc) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} vals={vals_only} scores={scores_only} h={h}</state_note>")

    grp0_score = sum(r[3] for r in rows if r[1] == 0)
    grp1_score = sum(r[3] for r in rows if r[1] == 1)
    expected = {
        "final_vals": [r[2] for r in rows],
        "final_scores": [r[3] for r in rows],
        "group_score_sums": [grp0_score, grp1_score],
        "window_hashes": win_hashes,
    }
    lines = [
        f"### Unseen PRQL-Style Relational Pipeline Spec (7 windows, mod `{MOD}`)",
        "- **Initial Table** (5 rows `[id, grp, val, score]`): `[[1,0,14,100], [2,1,27,85], [3,0,9,120], [4,1,33,70], [5,0,21,95]]`, `h = 617`.",
        "- **Transform Stages** (applied to all 5 rows in order `0..4`):",
        "  - `DERIVE_SHIFT(p1, p2)`: for each row: `val = (val + p1 + grp * p2) % 977`; `score = (score + val // 2) % 977`.",
        "  - `FILTER_BOOST(thresh, delta)`: for each row: if `val >= thresh` then `score = (score + delta * 3) % 977`, else `val = (val + delta) % 977`.",
        "  - `GROUP_NORM(target_grp, k)`: compute integer mean `gavg = sum(val for rows with grp==target_grp) // count`; then for each row with `grp==target_grp`: `score = (score + gavg + k) % 977` and `val = (val + k) % 977`.",
        "  - `WINDOW_LAG(seed_lag, div)`: snapshot current `prev_vals = [r.val for r in rows]`; for `i = 0..4`: `lag = prev_vals[i-1]` if `i > 0` else `seed_lag`; `rows[i].val = (rows[i].val + lag // div) % 977`.",
        "- **End-of-Window Checkpoint**:",
        "  - For `(val, score)` of rows `0..4`: `h = (h * 31 + val * 3 + score) % 1000003`.",
        "  - Emit `<state_note>w=W vals=[...] scores=[...] h=H</state_note>`.",
    ]
    for w_idx, (op, p1, p2) in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**: `from tbl | {op}({p1}, {p2})`")
    return "\n".join(lines), expected, "\n".join(snaps)


def _spec_11a_05_elixir_genserver() -> tuple[str, dict[str, Any], str]:
    """Elixir GenServer/ETS pattern-dispatch & mailbox state machine over 7 windows (dev)."""
    MOD = 983
    ets = {"a": 19, "b": 41, "c": 63, "d": 28}
    state_rev = 0
    replies = []
    h = 701
    windows = [
        [("CALL_PUT", "a", "b", 12), ("CAST_INC", "c", "a", 5)],
        [("CALL_CAS", "b", "41", 77), ("CAST_INC", "d", "b", 9)],
        [("CALL_CAS", "b", "41", 99), ("CALL_PUT", "c", "d", 14)],
        [("CAST_SWP", "a", "d", 11), ("CALL_PUT", "b", "c", 7)],
        [("CAST_INC", "a", "b", 16), ("CALL_CAS", "d", "30", 88)],
        [("CALL_PUT", "d", "a", 13), ("CAST_SWP", "b", "c", 19)],
        [("CAST_INC", "c", "d", 21), ("CALL_PUT", "a", "c", 8)],
    ]
    snaps = []
    win_hashes = []
    keys = ("a", "b", "c", "d")
    for w_idx, ops in enumerate(windows, 1):
        for op, k1, k2, imm in ops:
            if op == "CALL_PUT":
                ets[k1] = (ets[k1] + ets[k2] + imm) % MOD
                state_rev += 1
                replies.append(ets[k1])
            elif op == "CAST_INC":
                ets[k1] = (ets[k1] + (ets[k2] // 2) + imm) % MOD
                state_rev += 1
            elif op == "CALL_CAS":
                expected_old = int(k2)
                if ets[k1] == expected_old:
                    ets[k1] = imm % MOD
                    state_rev += 1
                    replies.append(1)
                else:
                    replies.append(0)
            elif op == "CAST_SWP":
                ets[k1], ets[k2] = (ets[k2] + imm) % MOD, (ets[k1] ^ imm) % MOD
                state_rev += 1
        for k in keys:
            h = (h * 43 + ets[k]) % 1000003
        h = (h * 43 + state_rev) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} ets={[ets[k] for k in keys]} rev={state_rev} h={h}</state_note>")

    expected = {
        "final_ets": ets,
        "state_rev": state_rev,
        "replies": replies,
        "window_hashes": win_hashes,
    }
    lines = [
        f"### Unseen Elixir GenServer + ETS Dispatch Spec (7 windows, mod `{MOD}`)",
        "- **Initial State**: `ets = {\"a\": 19, \"b\": 41, \"c\": 63, \"d\": 28}`, `state_rev = 0`, `replies = []`, `h = 701`.",
        "- **Messages**:",
        "  - `CALL_PUT(k1, k2, imm)`: `ets[k1] = (ets[k1] + ets[k2] + imm) % 983`; `state_rev += 1`; append `ets[k1]` to `replies`.",
        "  - `CAST_INC(k1, k2, imm)`: `ets[k1] = (ets[k1] + (ets[k2] // 2) + imm) % 983`; `state_rev += 1` (no reply).",
        "  - `CALL_CAS(k1, expected_old, new_val)`: if `ets[k1] == expected_old`, set `ets[k1] = new_val % 983`, `state_rev += 1`, append `1` to `replies`; else append `0` to `replies` (do not increment `state_rev`).",
        "  - `CAST_SWP(k1, k2, imm)`: simultaneously `ets[k1], ets[k2] = (ets[k2] + imm) % 983, (ets[k1] ^ imm) % 983`; `state_rev += 1` (no reply).",
        "- **End-of-Window Checkpoint**:",
        "  - For `k` in `[\"a\", \"b\", \"c\", \"d\"]`: `h = (h * 43 + ets[k]) % 1000003`; then `h = (h * 43 + state_rev) % 1000003`.",
        "  - Emit `<state_note>w=W ets=[a,b,c,d] rev=R h=H</state_note>`.",
    ]
    for w_idx, ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**: " + "; ".join(f"{op}({a},{b},{imm})" for op, a, b, imm in ops))
    return "\n".join(lines), expected, "\n".join(snaps)


def _spec_11a_06_odin_soa() -> tuple[str, dict[str, Any], str]:
    """Odin-style explicit-context arena & #soa 4-lane vector transform spec over 6 windows (dev)."""
    MOD = 967
    lane_x = [11, 22, 33, 44]
    lane_y = [5, 15, 25, 35]
    arena_used = 0
    arena_resets = 0
    h = 809
    windows = [
        [("SOA_FMA", 2, 7), ("ARENA_ALLOC", 48, 0), ("SWIZZLE_ROT", 1, 0)],
        [("SOA_XOR", 13, 0), ("ARENA_ALLOC", 90, 0), ("SOA_FMA", 3, 5)],
        [("SWIZZLE_ROT", 2, 0), ("ARENA_ALLOC", 64, 0), ("SOA_XOR", 19, 0)],
        [("SOA_FMA", 2, 11), ("ARENA_ALLOC", 80, 0), ("SWIZZLE_ROT", 3, 0)],
        [("SOA_XOR", 23, 0), ("ARENA_ALLOC", 72, 0), ("SOA_FMA", 4, 3)],
        [("SWIZZLE_ROT", 1, 0), ("SOA_XOR", 29, 0), ("ARENA_ALLOC", 50, 0)],
    ]
    snaps = []
    win_hashes = []
    for w_idx, ops in enumerate(windows, 1):
        for op, a, b in ops:
            if op == "SOA_FMA":
                for i in range(4):
                    lane_x[i] = (lane_x[i] * a + lane_y[i] + b) % MOD
            elif op == "SOA_XOR":
                for i in range(4):
                    lane_y[i] = ((lane_y[i] ^ lane_x[i]) + a + i) % MOD
            elif op == "SWIZZLE_ROT":
                k = a % 4
                lane_x = lane_x[k:] + lane_x[:k]
                lane_y = lane_y[-k:] + lane_y[:-k] if k else lane_y
            elif op == "ARENA_ALLOC":
                if arena_used + a > 128:
                    arena_resets += 1
                    arena_used = a
                    lane_x[0] = (lane_x[0] + arena_resets * 17) % MOD
                else:
                    arena_used += a
        for i in range(4):
            h = (h * 31 + lane_x[i] * 7 + lane_y[i]) % 1000003
        h = (h * 31 + arena_used + arena_resets * 13) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} x={lane_x} y={lane_y} au={arena_used} ar={arena_resets} h={h}</state_note>")

    expected = {
        "lane_x": lane_x,
        "lane_y": lane_y,
        "arena_used": arena_used,
        "arena_resets": arena_resets,
        "window_hashes": win_hashes,
        "dot_mod": sum(x * y for x, y in zip(lane_x, lane_y)) % MOD,
    }
    lines = [
        f"### Unseen Odin-Style `#soa` + Context-Arena VM Spec (6 windows, mod `{MOD}`)",
        "- **Initial State**: `lane_x = [11, 22, 33, 44]`, `lane_y = [5, 15, 25, 35]`, `arena_used = 0`, `arena_resets = 0`, `h = 809`.",
        "- **Operations**:",
        "  - `SOA_FMA(a, b)`: for `i = 0..3`: `lane_x[i] = (lane_x[i] * a + lane_y[i] + b) % 967`.",
        "  - `SOA_XOR(a, 0)`: for `i = 0..3`: `lane_y[i] = ((lane_y[i] ^ lane_x[i]) + a + i) % 967`.",
        "  - `SWIZZLE_ROT(k, 0)`: left-rotate `lane_x` by `k % 4` (`lane_x[k:] + lane_x[:k]`) and right-rotate `lane_y` by `k % 4` (`lane_y[-k:] + lane_y[:-k]`).",
        "  - `ARENA_ALLOC(sz, 0)`: if `arena_used + sz > 128`, increment `arena_resets += 1`, reset `arena_used = sz`, and set `lane_x[0] = (lane_x[0] + arena_resets * 17) % 967`; else `arena_used += sz`.",
        "- **End-of-Window Checkpoint**:",
        "  - For `i = 0..3`: `h = (h * 31 + lane_x[i] * 7 + lane_y[i]) % 1000003`; then `h = (h * 31 + arena_used + arena_resets * 13) % 1000003`.",
        "  - Emit `<state_note>w=W x=[...] y=[...] au=U ar=R h=H</state_note>`.",
    ]
    for w_idx, ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**: " + "; ".join(f"{op}({a},{b})" for op, a, b in ops))
    return "\n".join(lines), expected, "\n".join(snaps)


# =============================================================================
# Bridge helper (3-level nested coro.* + ReactiveSession verification)
# =============================================================================

def _record_and_verify_bridge_11a(
    *,
    row_id: str,
    split: str,
    subtrack: str,
    language: str,
    prompt: str,
    files: dict[str, str],
    entry: str,
    declared_tools: list[str],
    initial_world: dict[str, Any],
    visible_world: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    expected_return: Any,
    neg_step_fn: Any,
    metadata: dict[str, Any],
    dag_commute_swap: list[int],
    handover_after_idx: int | None = None,
    handover_state: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    max_depth_seen = 0
    coro_list_seen = False
    try:
        for op, arg in calls:
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
                if status != "fulfilled":
                    raise RuntimeError(f"{row_id}: host call {op} rejected during recording: {value}")
            else:
                value = res
            if op in ("coro.spawn", "coro.fork") and isinstance(value, dict):
                max_depth_seen = max(max_depth_seen, int(value.get("depth", 0)))
            if op == "coro.list":
                coro_list_seen = True
            expected_effects.append({
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            })
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
    finally:
        host.close()

    if max_depth_seen < 2:
        raise RuntimeError(f"{row_id}: expected nested coroutine depth >= 2, got {max_depth_seen}")

    task: dict[str, Any] = {
        "id": row_id,
        "language": language,
        "worldMode": "reactive",
        "prompt": prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": sorted(set(declared_tools)),
        "initialWorld": initial_world,
        "expectedEffects": expected_effects,
        "expectedFinalWorld": expected_final_world,
        "expectedReturn": expected_return,
    }
    messages = verified_messages(task, entry)
    if len(messages) < 8:
        raise RuntimeError(f"{row_id}: verified_messages too short ({len(messages)})")

    handover_verified = False
    if handover_after_idx is not None:
        hsess = ReactiveSession(task)
        try:
            r_load = hsess.step(_tool_call_msg("h_load", "code.load", {"path": f"src://{entry}"}))
            if r_load["done"]:
                raise RuntimeError(f"{row_id}: handover test failed on code.load")
            for i, eff in enumerate(expected_effects):
                out = hsess.step(_tool_call_msg(f"h_{i}", eff["operation"], eff["arguments"][0]))
                if out["done"]:
                    raise RuntimeError(f"{row_id}: handover test failed at effect {i}: {out['grade']}")
                if i == handover_after_idx:
                    ho_arg = {
                        "state": handover_state or f"Completed {i + 1} effects in VM coro pipeline; resuming {entry}.",
                        "load": [{"path": f"src://{entry}", "mode": "file"}],
                        "drop_previous_code": True,
                    }
                    r_ho = hsess.step(_tool_call_msg("h_ho", "context.handover", ho_arg))
                    if r_ho["done"] or not r_ho.get("compacted") or r_ho.get("handoverCount") != 1:
                        raise RuntimeError(f"{row_id}: context.handover failed: {r_ho}")
            r_fin = hsess.step(_complete_msg(expected_return))
            if not (r_fin["done"] and r_fin["grade"]["success"] and r_fin["grade"]["handoverCount"] == 1):
                raise RuntimeError(f"{row_id}: handover gold completion failed: {r_fin['grade']}")
            handover_verified = True
        finally:
            hsess.close()

    swapped = [expected_effects[i] for i in dag_commute_swap]
    res_commute = grade_causal_effect_trace(swapped, expected_effects)
    if not res_commute["passed"]:
        raise RuntimeError(f"{row_id}: forked/sibling coro branches failed DAG commutativity: {res_commute}")
    spawn_i = next(i for i, e in enumerate(expected_effects) if e["operation"] == "coro.spawn")
    dep_i = next(
        i for i, e in enumerate(expected_effects)
        if i > spawn_i and e["operation"] in ("coro.resume", "coro.fork")
        and e["arguments"][0].get("coroId") == expected_effects[spawn_i]["arguments"][0].get("coroId")
    )
    bad_order = list(expected_effects)
    bad_order[spawn_i], bad_order[dep_i] = bad_order[dep_i], bad_order[spawn_i]
    res_bad = grade_causal_effect_trace(bad_order, expected_effects)
    if res_bad["passed"]:
        raise RuntimeError(f"{row_id}: causal violation unexpectedly passed!")

    nsess = ReactiveSession(task)
    try:
        neg_rejected = bool(neg_step_fn(nsess, task))
        if not neg_rejected:
            raise RuntimeError(f"{row_id}: negative control unexpectedly PASSED in ReactiveSession!")
    finally:
        nsess.close()

    row = {
        "id": row_id,
        "task_id": row_id,
        "language": language,
        "split": split,
        "track": TRACK11A_BRIDGE_NAME,
        "subtrack": subtrack,
        "lineage": LINEAGE,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "task": task,
        "metadata": {
            **metadata,
            "max_coro_depth": max_depth_seen,
            "coro_list_used": coro_list_seen,
            "handover_enabled": "context.handover" in task["declaredTools"],
        },
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": "11A-bridge",
        "subtrack": subtrack,
        "split": split,
        "env_type": "ReactiveSession",
        "language": language,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "gold_passed": True,
        "neg_rejected": True,
        "effects": len(expected_effects),
        "max_coro_depth": max_depth_seen,
        "coro_list_used": coro_list_seen,
        "handover_verified": handover_verified,
        "dag_commute_passed": True,
        "causal_violation_rejected": True,
    }
    return row, stats


# =============================================================================
# Main Track 11A Miner
# =============================================================================

def mine_track_11a(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 11A (11 single [7 train / 4 dev] + 3 bridge [2 train / 1 dev] = 14 tasks)."""
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 11A] Mining 14 Unseen-Language Spec-to-Exec, Repair, FS-Delta & VM Bridge Tasks ===", flush=True)

    # -------------------------------------------------------------------------
    # 11A-01..06: 6 Distinct Unseen-Language Spec-to-Exec + Compact `<state_note>` (4 train / 2 dev)
    # -------------------------------------------------------------------------
    unseen_specs = [
        (1, "train", "gleam", "gleam-lang/gleam", "Apache-2.0", (".rs", ".gleam"), ("type_", "ast", "exhaustiveness"), 6, _spec_11a_01_gleam_adt, "checksum"),
        (2, "train", "nim", "nim-lang/Nim", "MIT", (".nim",), ("vm.nim", "sem", "effects"), 7, _spec_11a_02_nim_effects, "sum_regs"),
        (3, "train", "pony", "ponylang/ponyc", "BSD-2-Clause", (".c", ".h", ".pony"), ("cap.c", "actor", "refer"), 6, _spec_11a_03_pony_caps, "transfers"),
        (4, "train", "prql", "prql/prql", "Apache-2.0", (".rs", ".prql"), ("semantic", "resolver", "pl"), 7, _spec_11a_04_prql_pipeline, "group_score_sums"),
        (5, "dev", "elixir", "elixir-lang/elixir", "Apache-2.0", (".ex", ".erl"), ("gen_server", "enum", "kernel"), 7, _spec_11a_05_elixir_genserver, "state_rev"),
        (6, "dev", "odin", "odin-lang/Odin", "BSD-3-Clause", (".cpp", ".odin"), ("check_expr", "types", "arena"), 6, _spec_11a_06_odin_soa, "dot_mod"),
    ]
    for idx, split, lang, slug, fallback_lic, exts, pref, nwin, fn, corrupt_key in unseen_specs:
        with clone_strict_oss_repo_w11(slug, fallback_lic, out_dir, used_repos) as (rdir, prov, _):
            up = collect_text_snippets(rdir, exts, max_files=2, max_chars_per_file=900, preferred_names=pref)
            up_blocks = "\n".join(f"### Upstream `{k}`\n```{lang}\n{v[:550]}\n```" for k, v in up.items())
            spec_text, expected, teacher_notes = fn()
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_obj = copy.deepcopy(expected)
            if isinstance(neg_obj[corrupt_key], list):
                neg_obj[corrupt_key][0] += 17
            else:
                neg_obj[corrupt_key] += 17
            neg_json = json.dumps(neg_obj, separators=(",", ":"))
            tid = f"s11-w11-t11a-{idx:02d}-unseen-{lang}-{slug_id(slug).replace('_', '-')}"
            sys_p = (
                f"You are a concise, zero-loop unseen-language spec-to-exec engine for `{lang}`. "
                f"Execute all {nwin} windows strictly in order, emitting one compact `<state_note>...</state_note>` checkpoint "
                "after each window, and conclude directly with ONLY the exact canonical JSON result."
            )
            usr_p = (
                f"Grounded in real-OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`):\n"
                f"{up_blocks}\n\n"
                f"{spec_text}\n\n"
                f"Return ONLY the final JSON object with keys `{list(expected.keys())}`."
            )
            row = {
                "id": tid, "task_id": tid, "split": split, "track": TRACK11A_SINGLE_NAME,
                "subtrack": f"unseen_lang_spec_{lang}_{nwin}w", "operator": "unseen_lang_spec_statenote_exec",
                "language": lang, "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "target_state_note_segments": str(nwin),
                "teacher_state_notes": teacher_notes,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
                "verifier": {"kind": "wave30_exec_json", "language": lang, "expectedOutput": expected, "float_tol": 1e-9},
            }
            g, n = _verify_single_live(row, gold_json, neg_json)
            (single_train if split == "train" else single_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid, "track": "11A-single", "subtrack": row["subtrack"], "split": split, "language": lang,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "gold_passed": g["passed"], "neg_rejected": not n["passed"], "state_note_windows": nwin,
            })
            print(f"  [11A {idx:02d}/14] {split:5s} spec{nwin}w {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # -------------------------------------------------------------------------
    # 11A-07 (train, Prolog, wave31_native_bugfix): SWI-Prolog/packages-clib
    # -------------------------------------------------------------------------
    slug = "SWI-Prolog/packages-clib"
    with clone_strict_oss_repo_w11(slug, "BSD-2-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".pl", ".c", ".md"), max_files=1, max_chars_per_file=1000, preferred_names=("process", "stream", "README"))
        up_key, up_txt = next(iter(up.items()))
        buggy_pl = r"""% Cycle-safe weighted reachability & minimum path cost
edge(s, a, 4).
edge(a, b, 3).
edge(b, a, 2).
edge(a, c, 10).
edge(b, c, 2).
edge(c, t, 5).
edge(s, d, 8).
edge(d, t, 4).

% Incomplete baseline: does not track visited nodes (loops on a<->b cycle) and picks first path
path_cost(X, X, 0).
path_cost(X, Y, C) :-
    edge(X, Z, W),
    path_cost(Z, Y, C1),
    C is W + C1.

min_cost(S, T, MinC) :-
    path_cost(S, T, MinC),
    !.
"""
        gold_pl = r"""% Cycle-safe weighted reachability & minimum path cost
edge(s, a, 4).
edge(a, b, 3).
edge(b, a, 2).
edge(a, c, 10).
edge(b, c, 2).
edge(c, t, 5).
edge(s, d, 8).
edge(d, t, 4).

path_cost(X, Y, C) :-
    path_cost_vis(X, Y, [X], C).

path_cost_vis(X, X, _, 0).
path_cost_vis(X, Y, Vis, C) :-
    edge(X, Z, W),
    \+ member(Z, Vis),
    path_cost_vis(Z, Y, [Z | Vis], C1),
    C is W + C1.

min_cost(S, T, MinC) :-
    findall(C, path_cost(S, T, C), Costs),
    Costs \= [],
    min_list(Costs, MinC).
"""
        test_pl = r""":- consult('reach.pl').

main :-
    min_cost(s, t, C1),
    C1 =:= 12,
    min_cost(a, c, C2),
    C2 =:= 5,
    min_cost(b, t, C3),
    C3 =:= 7,
    \+ min_cost(t, s, _),
    writeln('WAVE31_PASS').
"""
        tid = f"s11-w11-t11a-07-prolog-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Prolog repair engine. Return ONLY the complete repaired `reach.pl` inside a single ```prolog ... ``` code block."
        usr_p = (
            f"Repair the weighted cycle-safe graph reachability module `reach.pl` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```\n{up_txt[:600]}\n```\n\n"
            f"### `reach.pl` (current)\n```prolog\n{buggy_pl}```\n\n"
            f"### `run_tests.pl`\n```prolog\n{test_pl}```\n\n"
            "Fix `reach.pl` so `path_cost/3` avoids cycles via a visited list and `min_cost/3` returns the true minimum cost across all simple paths, printing `WAVE31_PASS`."
        )
        gold_ans = f"```prolog\n{gold_pl}```"
        neg_ans = f"```prolog\n{buggy_pl}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK11A_SINGLE_NAME, "subtrack": "prolog_cycle_mincost_repair",
            "language": "prolog", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "prolog", "bug_file": "reach.pl",
                "workspace_files": {"reach.pl": buggy_pl, "run_tests.pl": test_pl},
                "run_config": {"entry": "run_tests.pl", "goal": "main", "timeout_s": 5},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "11A-single", "subtrack": row["subtrack"], "split": "train", "language": "prolog", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [11A 07/14] train prolog {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-08 (train, Forth, wave31_native_bugfix): howerj/libforth
    # -------------------------------------------------------------------------
    slug = "howerj/libforth"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".fth", ".fs", ".c", ".md"), max_files=1, max_chars_per_file=1000, preferred_names=("forth", "core", "README"))
        up_key, up_txt = next(iter(up.items()))
        buggy_fs = r"""\ Clamped stateful accumulator VM with saturation [0..100] and peak tracking
variable vm-acc
variable vm-peak
variable vm-ovf

: vm-reset ( -- )
  0 vm-acc !
  0 vm-peak !
  0 vm-ovf ! ;

: vm-add ( x -- )
  vm-acc @ + vm-acc ! ;

: vm-sub ( x -- )
  vm-acc @ swap - vm-acc ! ;
"""
        gold_fs = r"""\ Clamped stateful accumulator VM with saturation [0..100] and peak tracking
variable vm-acc
variable vm-peak
variable vm-ovf

: vm-reset ( -- )
  0 vm-acc !
  0 vm-peak !
  0 vm-ovf ! ;

: vm-clamp ( x -- y )
  dup 100 > if
    drop 100
    1 vm-ovf +!
  else
    dup 0 < if
      drop 0
      1 vm-ovf +!
    then
  then ;

: vm-update-peak ( y -- )
  dup vm-peak @ > if
    vm-peak !
  else
    drop
  then ;

: vm-add ( x -- )
  vm-acc @ + vm-clamp dup vm-acc ! vm-update-peak ;

: vm-sub ( x -- )
  vm-acc @ swap - vm-clamp dup vm-acc ! vm-update-peak ;
"""
        test_fs = r"""include vm_acc.fs

: assert-eq ( actual expected -- )
  <> if ." FAIL" cr 1 (bye) then ;

: run-tests
  vm-reset
  40 vm-add
  vm-acc @ 40 assert-eq
  vm-peak @ 40 assert-eq
  85 vm-add
  vm-acc @ 100 assert-eq
  vm-peak @ 100 assert-eq
  vm-ovf @ 1 assert-eq
  30 vm-sub
  vm-acc @ 70 assert-eq
  vm-peak @ 100 assert-eq
  95 vm-sub
  vm-acc @ 0 assert-eq
  vm-ovf @ 2 assert-eq
  ." WAVE31_PASS" cr ;

run-tests
bye
"""
        tid = f"s11-w11-t11a-08-forth-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Forth repair engine. Return ONLY the complete repaired `vm_acc.fs` inside a single ```forth ... ``` code block."
        usr_p = (
            f"Repair the saturating stateful accumulator VM in `vm_acc.fs` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```\n{up_txt[:600]}\n```\n\n"
            f"### `vm_acc.fs` (current)\n```forth\n{buggy_fs}```\n\n"
            f"### `test_vm.fs`\n```forth\n{test_fs}```\n\n"
            "Fix `vm_acc.fs` so `vm-add` and `vm-sub` clamp `vm-acc` to `[0, 100]`, increment `vm-ovf` on any clamp event, and track the high-water mark in `vm-peak`, printing `WAVE31_PASS`."
        )
        gold_ans = f"```forth\n{gold_fs}```"
        neg_ans = f"```forth\n{buggy_fs}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK11A_SINGLE_NAME, "subtrack": "forth_saturating_vm_repair",
            "language": "forth", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "forth", "bug_file": "vm_acc.fs",
                "workspace_files": {"vm_acc.fs": buggy_fs, "test_vm.fs": test_fs},
                "run_config": {"entry": "test_vm.fs", "timeout_s": 5},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "11A-single", "subtrack": row["subtrack"], "split": "train", "language": "forth", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [11A 08/14] train forth  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-09 (dev, OCaml, wave31_native_bugfix): ocaml/dune
    # -------------------------------------------------------------------------
    slug = "ocaml/dune"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ml", ".mli"), max_files=1, max_chars_per_file=1000, preferred_names=("top_closure", "dag", "graph"))
        up_key, up_txt = next(iter(up.items()))
        buggy_ml = r"""(* Deterministic dependency-graph topological sort with cycle detection *)
type result =
  | Ok of string list
  | Cycle of string

let topo_sort (nodes : (string * string list) list) : result =
  (* Incomplete baseline: ignores dependency edges and returns input order *)
  Ok (List.map fst nodes)
"""
        gold_ml = r"""(* Deterministic dependency-graph topological sort with cycle detection *)
type result =
  | Ok of string list
  | Cycle of string

let topo_sort (nodes : (string * string list) list) : result =
  let deps_of n =
    match List.assoc_opt n nodes with
    | Some ds -> ds
    | None -> []
  in
  let state = Hashtbl.create 16 in
  let order = ref [] in
  let exception Found_cycle of string in
  let rec visit n =
    match Hashtbl.find_opt state n with
    | Some 2 -> ()
    | Some 1 -> raise (Found_cycle n)
    | _ ->
      Hashtbl.replace state n 1;
      List.iter visit (deps_of n);
      Hashtbl.replace state n 2;
      order := n :: !order
  in
  try
    List.iter (fun (n, _) -> visit n) nodes;
    Ok (List.rev !order)
  with Found_cycle c -> Cycle c
"""
        test_ml = r"""let () =
  let open Depgraph in
  let g1 = [ ("app", [ "api"; "ui" ]); ("api", [ "db" ]); ("ui", [ "core" ]); ("db", [ "core" ]); ("core", []) ] in
  (match topo_sort g1 with
   | Ok ord ->
     assert (List.length ord = 5);
     let idx x =
       let rec f i = function [] -> -1 | h :: t -> if h = x then i else f (i + 1) t in
       f 0 ord
     in
     assert (idx "core" < idx "db");
     assert (idx "db" < idx "api");
     assert (idx "core" < idx "ui");
     assert (idx "api" < idx "app");
     assert (idx "ui" < idx "app")
   | Cycle _ -> assert false);
  let g2 = [ ("a", [ "b" ]); ("b", [ "c" ]); ("c", [ "a" ]) ] in
  (match topo_sort g2 with
   | Cycle _ -> ()
   | Ok _ -> assert false);
  print_endline "WAVE31_PASS"
"""
        tid = f"s11-w11-t11a-09-ocaml-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise OCaml repair engine. Return ONLY the complete repaired `depgraph.ml` inside a single ```ocaml ... ``` code block."
        usr_p = (
            f"Repair the cycle-aware build-dependency topological sorter in `depgraph.ml` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```ocaml\n{up_txt[:600]}\n```\n\n"
            f"### `depgraph.ml` (current)\n```ocaml\n{buggy_ml}```\n\n"
            f"### `test_depgraph.ml`\n```ocaml\n{test_ml}```\n\n"
            "Fix `depgraph.ml` so every dependency appears before its dependents in `Ok order`, and cycles return `Cycle node`, printing `WAVE31_PASS`."
        )
        gold_ans = f"```ocaml\n{gold_ml}```"
        neg_ans = f"```ocaml\n{buggy_ml}```"
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK11A_SINGLE_NAME, "subtrack": "ocaml_depgraph_topo_repair",
            "language": "ocaml", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "ocaml", "bug_file": "depgraph.ml",
                "workspace_files": {"depgraph.ml": buggy_ml, "test_depgraph.ml": test_ml},
                "run_config": {"entry": "test_depgraph.ml", "mode": "ocamlc", "compile_sources": ["depgraph.ml", "test_depgraph.ml"], "timeout_s": 8},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "11A-single", "subtrack": row["subtrack"], "split": "dev", "language": "ocaml", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [11A 09/14] dev   ocaml  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-10 (train, JS/CLI, neural_filesystem_delta): micromatch/anymatch
    # -------------------------------------------------------------------------
    slug = "micromatch/anymatch"
    with clone_strict_oss_repo_w11(slug, "ISC", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js", ".ts"), max_files=1, max_chars_per_file=900, preferred_names=("index", "anymatch"))
        up_key, _ = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const policy = JSON.parse(fs.readFileSync("policy.json", "utf8"));
const kept = [];
const pruned = [];
for (const name of fs.readdirSync("artifacts").sort()) {
  const full = path.join("artifacts", name);
  const drop = policy.dropExts.some((ext) => name.endsWith(ext));
  if (drop) {
    fs.unlinkSync(full);
    pruned.push(name);
  } else {
    const body = fs.readFileSync(full, "utf8").trim();
    kept.push({ name, len: body.length });
  }
}
fs.mkdirSync("audit", { recursive: true });
fs.writeFileSync("audit/report.json", JSON.stringify({ kept, pruned }) + "\n", "utf8");
console.log(`KEPT=${kept.length} PRUNED=${pruned.length}`);
'''
        init_tree = {
            "prune.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "policy.json": {"kind": "file", "mode": "0644", "content": '{"dropExts":[".bak",".stale"]}\n'},
            "artifacts": {"kind": "directory", "mode": "0755"},
            "artifacts/core.wasm": {"kind": "file", "mode": "0644", "content": "wasm-bin-v1\n"},
            "artifacts/old.bak": {"kind": "file", "mode": "0644", "content": "trash1\n"},
            "artifacts/cache.stale": {"kind": "file", "mode": "0644", "content": "trash2\n"},
            "artifacts/meta.json": {"kind": "file", "mode": "0644", "content": '{"ok":true}\n'},
        }
        with tempfile.TemporaryDirectory(prefix="w11_fs1_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "prune.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_json = json.dumps({**exp_fields_obj, "changes": changes}, separators=(",", ":"))
        neg_json = json.dumps({**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "artifacts/old.bak"}}, separators=(",", ":"))
        tid = f"s11-w11-t11a-10-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node prune.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}`."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK11A_SINGLE_NAME, "subtrack": "fs_delta_pattern_prune",
            "language": "javascript", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {
                "kind": "neural_filesystem_delta",
                "initial_tree": init_tree, "final_tree": final_tree,
                "response_fields": ["exit", "stdout", "stderr", "changes"],
                "expected_fields": json.dumps(exp_fields_obj, separators=(",", ":")),
            },
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "11A-single", "subtrack": row["subtrack"], "split": "train", "language": "javascript", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes)})
        print(f"  [11A 10/14] train fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-11 (dev, JS/CLI, neural_filesystem_delta): sindresorhus/locate-path
    # -------------------------------------------------------------------------
    slug = "sindresorhus/locate-path"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js", ".ts"), max_files=1, max_chars_per_file=900, preferred_names=("index",))
        up_key, _ = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const order = JSON.parse(fs.readFileSync("search_order.json", "utf8"));
let chosen = null;
for (const cand of order) {
  if (fs.existsSync(cand)) {
    chosen = cand;
    break;
  }
}
const cfg = JSON.parse(fs.readFileSync(chosen, "utf8"));
fs.mkdirSync("resolved", { recursive: true });
fs.writeFileSync("resolved/active.env", `ENV=${cfg.env}\nPORT=${cfg.port}\nSOURCE=${chosen}\n`, "utf8");
fs.writeFileSync("resolved/lock.json", JSON.stringify({ chosen, env: cfg.env, port: cfg.port }) + "\n", "utf8");
console.log(`CHOSEN=${chosen}`);
'''
        init_tree = {
            "resolve.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "search_order.json": {"kind": "file", "mode": "0644", "content": '["cfg/local.json","cfg/staging.json","cfg/default.json"]\n'},
            "cfg": {"kind": "directory", "mode": "0755"},
            "cfg/staging.json": {"kind": "file", "mode": "0644", "content": '{"env":"staging","port":8443}\n'},
            "cfg/default.json": {"kind": "file", "mode": "0644", "content": '{"env":"default","port":8080}\n'},
        }
        with tempfile.TemporaryDirectory(prefix="w11_fs2_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "resolve.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_json = json.dumps({**exp_fields_obj, "changes": changes}, separators=(",", ":"))
        neg_json = json.dumps({**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "resolved/lock.json"}}, separators=(",", ":"))
        tid = f"s11-w11-t11a-11-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node resolve.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}`."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK11A_SINGLE_NAME, "subtrack": "fs_delta_priority_locate",
            "language": "javascript", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {
                "kind": "neural_filesystem_delta",
                "initial_tree": init_tree, "final_tree": final_tree,
                "response_fields": ["exit", "stdout", "stderr", "changes"],
                "expected_fields": json.dumps(exp_fields_obj, separators=(",", ":")),
            },
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "11A-single", "subtrack": row["subtrack"], "split": "dev", "language": "javascript", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes)})
        print(f"  [11A 11/14] dev   fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-12 (train, Rust, ReactiveSession): gluon-lang/gluon — Functional VM coro + SQLite + FS + handover
    # -------------------------------------------------------------------------
    slug = "gluon-lang/gluon"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1100, preferred_names=("vm", "compiler", "typecheck"))
        tid = f"s11-w11-t11a-12-vm-bridge-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "gluon_root": [
                    {"matchMessage": {"phase": "typecheck", "module": "prelude"}, "output": {"envId": 101, "typed": True}, "done": False},
                    {"matchMessage": {"phase": "seal_env", "symbols": 2}, "output": {"sealed": True, "symbols": 2}, "done": True},
                ],
                "gluon_eval": [
                    {"matchMessage": {"bind": "std.int"}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"expr": "fold_add", "args": [14, 28]}, "output": {"val": 42}, "done": True},
                    {"matchMessage": {"expr": "fold_mul", "args": [6, 7]}, "output": {"val": 42}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "vm_root", "role": "vm_driver", "program": "gluon_root", "kbFamily": "gluon_vm", "init": {"strict": True}}),
            ("coro.resume", {"coroId": "vm_root", "message": {"phase": "typecheck", "module": "prelude"}}),
            ("coro.spawn", {"coroId": "eval_grp", "parentId": "vm_root", "role": "evaluator", "program": "gluon_eval", "kbFamily": "gluon_vm", "init": {"envId": 101}}),
            ("coro.resume", {"coroId": "eval_grp", "message": {"bind": "std.int"}}),
            ("coro.fork", {"coroId": "eval_grp", "newCoroId": "eval_add"}),
            ("coro.fork", {"coroId": "eval_grp", "newCoroId": "eval_mul"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "eval_add", "message": {"expr": "fold_add", "args": [14, 28]}}),
            ("coro.resume", {"coroId": "eval_mul", "message": {"expr": "fold_mul", "args": [6, 7]}}),
            ("coro.close", {"coroId": "eval_add"}),
            ("coro.close", {"coroId": "eval_mul"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO vm_cache (sym, val) VALUES ('fold_add', 42), ('fold_mul', 42);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT COUNT(*) AS n, SUM(val) AS total FROM vm_cache;"}),
            ("coro.resume", {"coroId": "vm_root", "message": {"phase": "seal_env", "symbols": 2}}),
            ("coro.close", {"coroId": "eval_grp"}),
            ("coro.close", {"coroId": "vm_root"}),
            ("fs.writeText", {"path": "out/gluon_vm.json", "content": "{\"envId\":101,\"symbols\":2,\"total\":84}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 5, 4, 6, 8, 10, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18]
        exp_ret = {"envId": 101, "symbols": 2, "total": 84, "maxDepth": 2}
        harness = f"// Gluon VM 3-level coro + SQLite + FS grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_12(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "db.exec", {"sql": "DROP TABLE vm_cache;"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11a(
            row_id=tid, split="train", subtrack="unseen_vm_gluon_coro_db", language="rust",
            prompt=f"Execute the Gluon static-typed functional VM coroutine pipeline in `gluon_driver.rs` grounded in `{slug}` (`{prov['license']}`). Spawn 3-level nested evaluators (`vm_root -> eval_grp -> eval_add/eval_mul`), inspect active frames via `coro.list`, cache verified values into SQLite, compact context via `context.handover` if needed, close frames, write `out/gluon_vm.json`, and return the summary.",
            files={"gluon_driver.rs": harness, **up}, entry="gluon_driver.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE vm_cache (sym TEXT PRIMARY KEY, val INTEGER NOT NULL);"}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "vm": "gluon"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_12,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, handover_after_idx=10,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11A 12/14] train vmbrdg {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-13 (train, Rust, ReactiveSession): boa-dev/boa — Bytecode VM coro + proc.exec + FS + coro.list
    # -------------------------------------------------------------------------
    slug = "boa-dev/boa"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1100, preferred_names=("vm", "opcode", "bytecode"))
        tid = f"s11-w11-t11a-13-vm-bridge-{slug_id(slug).replace('_', '-')}"
        proc_cmd = {
            "cmd": "python3",
            "argv": ["-c", "import json; b=json.load(open('vm/chunk.json')); print(json.dumps({'ops': len(b['ops']), 'acc': sum(b['ops'])}))"],
            "cwd": ".",
        }
        coro_spec = {
            "scripts": {
                "boa_vm": [
                    {"matchMessage": {"cmd": "compile_chunk", "name": "main.bc"}, "output": {"chunkId": 7}, "done": False},
                    {"matchMessage": {"cmd": "commit_vm", "acc": 135}, "output": {"ok": True, "acc": 135}, "done": True},
                ],
                "boa_frame": [
                    {"matchMessage": {"cmd": "alloc_stack", "slots": 8}, "output": {"ready": True}, "done": False},
                    {"matchMessage": {"lane": "lo", "vals": [15, 30]}, "output": {"sum": 45}, "done": True},
                    {"matchMessage": {"lane": "hi", "vals": [40, 50]}, "output": {"sum": 90}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "boa_root", "role": "vm_host", "program": "boa_vm", "kbFamily": "boa_bc", "init": {"strict": True}}),
            ("coro.resume", {"coroId": "boa_root", "message": {"cmd": "compile_chunk", "name": "main.bc"}}),
            ("coro.spawn", {"coroId": "frame_0", "parentId": "boa_root", "role": "frame", "program": "boa_frame", "kbFamily": "boa_bc", "init": {"chunkId": 7}}),
            ("coro.resume", {"coroId": "frame_0", "message": {"cmd": "alloc_stack", "slots": 8}}),
            ("coro.fork", {"coroId": "frame_0", "newCoroId": "frame_lo"}),
            ("coro.fork", {"coroId": "frame_0", "newCoroId": "frame_hi"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "frame_lo", "message": {"lane": "lo", "vals": [15, 30]}}),
            ("coro.resume", {"coroId": "frame_hi", "message": {"lane": "hi", "vals": [40, 50]}}),
            ("coro.close", {"coroId": "frame_lo"}),
            ("coro.close", {"coroId": "frame_hi"}),
            ("proc.exec", proc_cmd),
            ("coro.resume", {"coroId": "boa_root", "message": {"cmd": "commit_vm", "acc": 135}}),
            ("coro.close", {"coroId": "frame_0"}),
            ("coro.close", {"coroId": "boa_root"}),
            ("fs.writeText", {"path": "out/boa_result.json", "content": "{\"chunkId\":7,\"ops\":4,\"acc\":135}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 5, 4, 6, 8, 10, 7, 9, 11, 12, 13, 14, 15]
        exp_ret = {"chunkId": 7, "ops": 4, "acc": 135, "maxDepth": 2}
        harness = f"// Boa Bytecode VM 3-level coro + proc.exec + FS grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_13(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "fs.writeText", {"path": "out/boa_result.json", "content": "bad"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11a(
            row_id=tid, split="train", subtrack="unseen_vm_boa_coro_proc", language="rust",
            prompt=f"Execute the Boa bytecode-VM nested coroutine pipeline in `boa_vm_bridge.rs` grounded in `{slug}` (`{prov['license']}`). Spawn 3-level nested bytecode frames, list active coroutines, run the chunk verifier via `proc.exec`, commit the VM accumulator, write `out/boa_result.json`, and return the summary.",
            files={"boa_vm_bridge.rs": harness, **up}, entry="boa_vm_bridge.rs",
            declared_tools=["code.load", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "proc.exec", "fs.writeText"],
            initial_world={
                "coro": coro_spec,
                "allowedProcesses": [proc_cmd],
                "fs": {"vm/chunk.json": json.dumps({"ops": [15, 30, 40, 50]}), "out/.keep": ""},
                "posixFs": True,
            },
            visible_world={"ossRepo": slug, "vm": "boa"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_13,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx,
        )
        bridge_train.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11A 13/14] train vmbrdg {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 11A-14 (dev, Rust, ReactiveSession): rune-rs/rune — Async-Stack VM coro + SQLite + FS + handover
    # -------------------------------------------------------------------------
    slug = "rune-rs/rune"
    with clone_strict_oss_repo_w11(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".rs",), max_files=2, max_chars_per_file=1100, preferred_names=("vm.rs", "inst", "runtime"))
        tid = f"s11-w11-t11a-14-vm-bridge-{slug_id(slug).replace('_', '-')}"
        coro_spec = {
            "scripts": {
                "rune_sched": [
                    {"matchMessage": {"cmd": "boot_unit", "unit": "async_calc"}, "output": {"unitId": 19}, "done": False},
                    {"matchMessage": {"cmd": "join_all", "checksum": 204}, "output": {"joined": True, "checksum": 204}, "done": True},
                ],
                "rune_task": [
                    {"matchMessage": {"cmd": "init_stack"}, "output": {"stackReady": True}, "done": False},
                    {"matchMessage": {"task": "t_alpha", "x": 68}, "output": {"res": 68}, "done": True},
                    {"matchMessage": {"task": "t_beta", "x": 136}, "output": {"res": 136}, "done": True},
                ],
            }
        }
        calls = [
            ("coro.spawn", {"coroId": "rune_root", "role": "scheduler", "program": "rune_sched", "kbFamily": "rune_async", "init": {"unit": "async_calc"}}),
            ("coro.resume", {"coroId": "rune_root", "message": {"cmd": "boot_unit", "unit": "async_calc"}}),
            ("coro.spawn", {"coroId": "task_pool", "parentId": "rune_root", "role": "pool", "program": "rune_task", "kbFamily": "rune_async", "init": {"unitId": 19}}),
            ("coro.resume", {"coroId": "task_pool", "message": {"cmd": "init_stack"}}),
            ("coro.fork", {"coroId": "task_pool", "newCoroId": "t_alpha"}),
            ("coro.fork", {"coroId": "task_pool", "newCoroId": "t_beta"}),
            ("coro.list", {"includeClosed": False}),
            ("coro.resume", {"coroId": "t_alpha", "message": {"task": "t_alpha", "x": 68}}),
            ("coro.resume", {"coroId": "t_beta", "message": {"task": "t_beta", "x": 136}}),
            ("coro.close", {"coroId": "t_alpha"}),
            ("coro.close", {"coroId": "t_beta"}),
            ("db.exec", {"sql": "BEGIN TRANSACTION;"}),
            ("db.exec", {"sql": "INSERT INTO rune_results (task, val) VALUES ('t_alpha', 68), ('t_beta', 136);"}),
            ("db.exec", {"sql": "COMMIT;"}),
            ("db.query", {"sql": "SELECT SUM(val) AS checksum FROM rune_results;"}),
            ("coro.resume", {"coroId": "rune_root", "message": {"cmd": "join_all", "checksum": 204}}),
            ("coro.close", {"coroId": "task_pool"}),
            ("coro.close", {"coroId": "rune_root"}),
            ("fs.writeText", {"path": "out/rune_summary.json", "content": "{\"unitId\":19,\"checksum\":204,\"tasks\":2}\n"}),
        ]
        swap_idx = [0, 1, 2, 3, 5, 4, 6, 8, 10, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18]
        exp_ret = {"unitId": 19, "checksum": 204, "tasks": 2, "maxDepth": 2}
        harness = f"// Rune Async-Stack VM 3-level coro + SQLite + FS + handover grounded in {slug} ({prov['license']}, {prov['revision'][:10]})\n// STEPS: {json.dumps([{'op': o, 'arg': a} for o, a in calls])}\n// EXPECTED_RETURN: {json.dumps(exp_ret)}\n"
        def _neg_14(sess: ReactiveSession, _t: dict[str, Any]) -> bool:
            sess.step(_tool_call_msg("n0", "coro.spawn", calls[0][1]))
            r = sess.step(_tool_call_msg("n1", "coro.close", {"coroId": "rune_root"}))
            return bool(r["done"] and not r["grade"]["success"])
        row, st = _record_and_verify_bridge_11a(
            row_id=tid, split="dev", subtrack="unseen_vm_rune_coro_db_handover", language="rust",
            prompt=f"Execute the Rune async-stack VM nested coroutine pipeline in `rune_async_vm.rs` grounded in `{slug}` (`{prov['license']}`). Spawn 3-level nested async tasks (`rune_root -> task_pool -> t_alpha/t_beta`), list active coroutines, persist results transactionally to SQLite, compact context via `context.handover` if needed, join and close frames, write `out/rune_summary.json`, and return the summary.",
            files={"rune_async_vm.rs": harness, **up}, entry="rune_async_vm.rs",
            declared_tools=["code.load", "context.handover", "coro.spawn", "coro.fork", "coro.resume", "coro.list", "coro.close", "db.exec", "db.query", "fs.writeText"],
            initial_world={"coro": coro_spec, "db": {"seed_sql": "CREATE TABLE rune_results (task TEXT PRIMARY KEY, val INTEGER NOT NULL);"}, "fs": {"out/.keep": ""}, "posixFs": True},
            visible_world={"ossRepo": slug, "vm": "rune"},
            calls=calls, expected_return=exp_ret, neg_step_fn=_neg_14,
            metadata={"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
            dag_commute_swap=swap_idx, handover_after_idx=10,
        )
        bridge_dev.append(row); used_repos.add(normalize_repo_url(slug)); verif_log.append(st)
        print(f"  [11A 14/14] dev   vmbrdg {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return single_train, single_dev, bridge_train, bridge_dev, verif_log
