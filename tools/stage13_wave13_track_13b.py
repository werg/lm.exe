"""Track 13B — 7 Deep 10–12 Window `<state_note>` & Intricate Multi-Round Zero-Tool Execution Tasks
(`5` train / `2` dev -> `single_train.jsonl`, `single_dev.jsonl`).

Runtime: `dispatch_unified_verifier` (`7/7 GOLD PASS`, `7/7 NEG REJECT`, ZERO tools —
pure in-weight semantic execution, strictly disjoint from `AlienLangBench v1` languages
`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`).

7 Unique Pinned-SHA Real OSS VM/Crypto/Compression/Config/Forth/Prolog/Erlang Repos:
  13B-01 (train, C,      MIT,        10w): `LuaJIT/LuaJIT`          — 10w register-VM bytecode dispatch, trace side-exit & GC-epoch trace
  13B-02 (train, C,      Apache-2.0, 11w): `Mbed-TLS/mbedtls`       — 11w TLS AEAD record wire-format, nonce/key-update & replay-window trace
  13B-03 (train, C,      0BSD,       12w): `tukaani-project/xz`     — 12w LZMA2 range-coder probability-table & sliding-dictionary trace
  13B-04 (train, Python, ISC,        10w): `ulfalizer/Kconfiglib`   — 10w Kconfig tristate (n/m/y) dependency, select/imply & choice-block trace
  13B-05 (train, Forth,  MIT,        10w): `larsbrinkhoff/lbForth`  — 10-round live `gforth` dual-stack, return-stack & ring-memory VM trace
  13B-06 (dev,   Prolog, Apache-2.0, 10w): `LogtalkDotOrg/logtalk3` — 10-round live `swipl` unification, cut (!), backtracking & state-fold trace
  13B-07 (dev,   Erlang, Apache-2.0, 12w): `vernemq/vernemq`        — 12-window live `erlc`+`escript` MQTT QoS-inflight & topic-weight router trace
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage13_wave13_common import (
    FORBIDDEN_EVAL_LANGS,
    LINEAGE,
    TRACK13B_NAME,
    normalize_repo_url,
    rss_mib,
    slug_id,
    sparse_clone_oss_repo,
    track_peak_rss,
    upstream_text_map,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from wave31_prolog_forth_ocaml_erlang import run_native_workspace

MANUAL_FORTH = """### Concise Forth (Gforth / ANS Forth) Stack-Effect Manual
- Parameter stack `( bottom ... top )` and Return stack `R:( ... )`; postfix RPN execution.
- Stack ops: `DUP ( a -- a a )`, `DROP ( a -- )`, `SWAP ( a b -- b a )`, `OVER ( a b -- a b a )`, `ROT ( a b c -- b c a )`, `NIP ( a b -- b )`.
- Return stack: `>R ( a -- ) ( R: -- a )`, `R@ ( -- a )`, `R> ( -- a ) ( R: a -- )`.
- Arithmetic & bitwise: `+ - * / MOD 1+ 1- 2* NEGATE = <> < > 0= AND OR XOR`; booleans are `-1` (true) / `0` (false).
- Memory: `VARIABLE name` pushes cell address; `@` fetch, `!` store, `+!` add-to-cell, `CREATE name n CELLS ALLOT` allocates cell array.
- Control: `flag IF ... ELSE ... THEN`; `limit start DO ... LOOP` (`I` = index)."""


def _verify_single_live(row: dict[str, Any], gold_pred: str, neg_pred: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if str(row.get("language", "")).lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench eval language: {row.get('language')}")
    # Ensure ZERO tool declarations in single-turn messages
    for m in row.get("messages") or []:
        if m.get("role") == "tool_declare" or m.get("tool_calls"):
            raise RuntimeError(f"{row['id']}: Track 13B MUST have ZERO tools!")
    g = dispatch_unified_verifier(row, gold_pred)
    if not g.get("passed"):
        raise RuntimeError(f"{row['id']}: GOLD failed dispatch_unified_verifier: {g}")
    n = dispatch_unified_verifier(row, neg_pred)
    if n.get("passed"):
        raise RuntimeError(f"{row['id']}: NEG unexpectedly PASSED dispatch_unified_verifier: {n}")
    return g, n


def _mutate_json(expected: dict[str, Any]) -> dict[str, Any]:
    bad = copy.deepcopy(expected)
    for k, v in bad.items():
        if type(v) is int:
            bad[k] = v + 19
            return bad
        if isinstance(v, list) and v and type(v[0]) is int:
            bad[k][0] += 19
            return bad
        if isinstance(v, str):
            bad[k] = v + "_ERR"
            return bad
    bad["__bad__"] = 1
    return bad


# =============================================================================
# 1. Deep 10-12 Window Register-VM / AEAD / LZMA2 Causal State-Machine Generator
# =============================================================================

def _make_deep_10w_machine(
    *,
    title: str,
    domain: str,
    mod: int,
    n_windows: int,
    init_r: list[int],
    init_ttl: list[int],
    init_h: int,
    seed: int,
) -> tuple[str, dict[str, Any], str]:
    """Deterministic 10-12 window stateful machine with register bank, TTL/epoch trigger, and rolling hash."""
    r = list(init_r)
    ttl = list(init_ttl)
    events = 0
    h = init_h
    if domain == "vm":
        ops_pool = ("BC_ADD", "BC_XOR", "BC_MUL", "BC_SWAP", "BC_SHR")
    elif domain == "aead":
        ops_pool = ("MIX_ADD", "NONCE_XOR", "POLY_MUL", "LANE_SWAP", "TAG_SHR")
    else:
        ops_pool = ("PROB_ADD", "RANGE_XOR", "DIST_MUL", "DICT_SWAP", "NORM_SHR")

    windows: list[list[tuple[str, int, int, int]]] = []
    for w in range(1, n_windows + 1):
        w_ops: list[tuple[str, int, int, int]] = []
        for s in range(3):
            op = ops_pool[(w * 2 + s + seed) % len(ops_pool)]
            a = (w + s + seed) % 5
            b = (a + s + 1) % 5
            imm = 5 + ((w * 17 + s * 11 + seed * 7) % 37)
            w_ops.append((op, a, b, imm))
        windows.append(w_ops)

    snaps: list[str] = []
    win_hashes: list[int] = []
    for w_idx, w_ops in enumerate(windows, 1):
        for op, a, b, imm in w_ops:
            if op.endswith("_ADD"):
                r[a] = (r[a] + r[b] + imm) % mod
                ttl[a] = max(ttl[a], 2)
            elif op.endswith("_XOR"):
                r[a] = ((r[a] ^ (r[b] + imm)) + 7) % mod
            elif op.endswith("_MUL"):
                r[a] = (r[a] * ((imm % 3) + 2) + r[b]) % mod
            elif op.endswith("_SWAP"):
                r[a], r[b] = r[b], (r[a] + imm) % mod
                ttl[a], ttl[b] = ttl[b], ttl[a]
            elif op.endswith("_SHR"):
                r[a] = ((r[a] // 2) + r[b] + imm) % mod
        for i in range(5):
            if ttl[i] > 0:
                ttl[i] -= 1
            if ttl[i] == 0:
                events += 1
                r[i] = (w_idx * 13 + r[(i + 1) % 5]) % mod
                ttl[i] = 2 + ((i + w_idx) % 3)
        for v in r:
            h = (h * 31 + v) % 1000003
        h = (h * 31 + events) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} r={r} ttl={ttl} ev={events} h={h}</state_note>")

    xor_all = 0
    for v in r:
        xor_all ^= v
    expected = {
        "final_regs": r,
        "final_ttl": ttl,
        "epoch_events": events,
        "window_hashes": win_hashes,
        "final_sum": sum(r),
        "final_xor": xor_all,
    }
    op_names = ops_pool
    lines = [
        f"### {n_windows}-Window Deep Stateful Execution Spec (`{title}`, modulo `{mod}`)",
        f"- **Initial State**: `r[0..4] = {init_r}`, `ttl[0..4] = {init_ttl}`, `epoch_events = 0`, `h = {init_h}`.",
        f"- **Operation Semantics** (all arithmetic mod `{mod}`, `//` is integer floor division):",
        f"  - `{op_names[0]} a, b, imm`: `r[a] = (r[a] + r[b] + imm) % {mod}`; `ttl[a] = max(ttl[a], 2)`",
        f"  - `{op_names[1]} a, b, imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 7) % {mod}`",
        f"  - `{op_names[2]} a, b, imm`: `r[a] = (r[a] * ((imm % 3) + 2) + r[b]) % {mod}`",
        f"  - `{op_names[3]} a, b, imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % {mod}` and swap `ttl[a], ttl[b]`",
        f"  - `{op_names[4]} a, b, imm`: `r[a] = ((r[a] // 2) + r[b] + imm) % {mod}`",
        f"- **End-of-Window Epoch Tick & `<state_note>` Checkpoint** (after each window `w = 1..{n_windows}`):",
        f"  1. For `i = 0..4` in order: if `ttl[i] > 0`, decrement `ttl[i] -= 1`; if `ttl[i]` reaches `0`, increment `epoch_events += 1`, set `r[i] = (w * 13 + r[(i + 1) % 5]) % {mod}`, and refill `ttl[i] = 2 + ((i + w) % 3)`.",
        "  2. Update `h`: for each `v` in `r[0..4]`, `h = (h * 31 + v) % 1000003`; then `h = (h * 31 + epoch_events) % 1000003`.",
        "  3. Emit one compact `<state_note>w=W r=[...] ttl=[...] ev=E h=H</state_note>` carrying minimal state into window `W+1`.",
    ]
    for w_idx, w_ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**:")
        for s_idx, (op, a, b, imm) in enumerate(w_ops, 1):
            lines.append(f"  {w_idx}.{s_idx} `{op} a={a}, b={b}, imm={imm}`")
    return "\n".join(lines), expected, "\n".join(snaps)


# =============================================================================
# 2. Deep 10-Window Kconfig Tristate (n=0, m=1, y=2) Dependency/Select/Imply Engine
# =============================================================================

def _make_kconfig_10w_spec() -> tuple[str, dict[str, Any], str]:
    """10-window Kconfig tristate resolution with depends_on, select (lower-bound), imply (capped by dep), and choice."""
    syms = ["NET", "CRYPTO", "TLS", "QUIC", "BPF", "AUDIT", "HW_ACCEL", "DEBUG"]
    # User requested tristate values per window (0=n, 1=m, 2=y), mutated across 10 windows
    user_req = {"NET": 2, "CRYPTO": 1, "TLS": 1, "QUIC": 0, "BPF": 1, "AUDIT": 0, "HW_ACCEL": 2, "DEBUG": 0}
    # Rules evaluated in exact order each window:
    # 1. Apply window mutation to user_req
    # 2. Compute effective values `eff` from `user_req`:
    #    - NET = user_req[NET]
    #    - CRYPTO = max(user_req[CRYPTO], eff[TLS])  (fixed-point: TLS selects CRYPTO, evaluated in two passes)
    #    Let's keep exact deterministic evaluation order per window (no ambiguity!):
    #      Pass 1 (Dependencies cap user_req):
    #        v[NET]      = req[NET]
    #        v[CRYPTO]   = req[CRYPTO]
    #        v[HW_ACCEL] = min(req[HW_ACCEL], v[CRYPTO])
    #        v[TLS]      = min(req[TLS], v[NET])
    #        v[QUIC]     = min(req[QUIC], v[TLS])
    #        v[BPF]      = min(req[BPF], v[NET])
    #        v[AUDIT]    = req[AUDIT]
    #        v[DEBUG]    = req[DEBUG]
    #      Pass 2 (select lower-bounds & imply soft defaults):
    #        - TLS selects CRYPTO:         v[CRYPTO] = max(v[CRYPTO], v[TLS])
    #        - QUIC selects HW_ACCEL:      v[HW_ACCEL] = max(v[HW_ACCEL], v[QUIC])
    #        - BPF implies AUDIT (if req[AUDIT]==0 and v[BPF]>0): v[AUDIT] = min(v[BPF], 1) if DEBUG==0 else v[BPF]
    #        - Mutual exclusion choice (if v[DEBUG]==2 and v[HW_ACCEL]>0): v[HW_ACCEL] = 1
    #      Window score: sum((i+1)*v[syms[i]]) + (10 if v[QUIC]==2 else 0), rolling hash h = (h*37 + score) % 100003
    mutations = [
        [("QUIC", 2), ("TLS", 2)],
        [("NET", 1), ("DEBUG", 2)],
        [("CRYPTO", 0), ("BPF", 2)],
        [("NET", 2), ("AUDIT", 0)],
        [("DEBUG", 0), ("HW_ACCEL", 2)],
        [("TLS", 1), ("QUIC", 2)],
        [("BPF", 0), ("AUDIT", 2)],
        [("NET", 0), ("CRYPTO", 2)],
        [("NET", 2), ("TLS", 2), ("QUIC", 2)],
        [("BPF", 2), ("AUDIT", 0), ("DEBUG", 2)],
    ]
    h = 1337
    win_scores: list[int] = []
    snaps: list[str] = []
    last_v: dict[str, int] = {}
    for w_idx, muts in enumerate(mutations, 1):
        for k, val in muts:
            user_req[k] = val
        v: dict[str, int] = {}
        v["NET"] = user_req["NET"]
        v["CRYPTO"] = user_req["CRYPTO"]
        v["HW_ACCEL"] = min(user_req["HW_ACCEL"], v["CRYPTO"])
        v["TLS"] = min(user_req["TLS"], v["NET"])
        v["QUIC"] = min(user_req["QUIC"], v["TLS"])
        v["BPF"] = min(user_req["BPF"], v["NET"])
        v["AUDIT"] = user_req["AUDIT"]
        v["DEBUG"] = user_req["DEBUG"]
        # Pass 2: select / imply / choice
        v["CRYPTO"] = max(v["CRYPTO"], v["TLS"])
        v["HW_ACCEL"] = max(v["HW_ACCEL"], v["QUIC"])
        if user_req["AUDIT"] == 0 and v["BPF"] > 0:
            v["AUDIT"] = v["BPF"] if v["DEBUG"] > 0 else min(v["BPF"], 1)
        if v["DEBUG"] == 2 and v["HW_ACCEL"] > 0:
            v["HW_ACCEL"] = 1
        score = sum((i + 1) * v[s] for i, s in enumerate(syms)) + (10 if v["QUIC"] == 2 else 0)
        h = (h * 37 + score) % 100003
        win_scores.append(score)
        last_v = dict(v)
        snaps.append(f"<state_note>w={w_idx} eff={[v[s] for s in syms]} score={score} h={h}</state_note>")

    expected = {
        "final_effective": last_v,
        "window_scores": win_scores,
        "final_hash": h,
        "total_score": sum(win_scores),
    }
    lines = [
        "### 10-Window Kconfig Tristate (`0=n, 1=m, 2=y`) Dependency, `select`/`imply` & Choice Spec",
        f"- **Symbol Order**: `{syms}`",
        "- **Initial `req` map**: `NET=2, CRYPTO=1, TLS=1, QUIC=0, BPF=1, AUDIT=0, HW_ACCEL=2, DEBUG=0`; initial `h = 1337`.",
        "- **Per-Window Evaluation Rules** (for `w = 1..10`, note `req` persists across windows and is updated by each window's edits):",
        "  1. Apply the window's `(SYM = val)` mutations to `req`.",
        "  2. **Pass 1 (Dependencies)**:",
        "     - `v[NET] = req[NET]`; `v[CRYPTO] = req[CRYPTO]`",
        "     - `v[HW_ACCEL] = min(req[HW_ACCEL], v[CRYPTO])`",
        "     - `v[TLS] = min(req[TLS], v[NET])`",
        "     - `v[QUIC] = min(req[QUIC], v[TLS])`",
        "     - `v[BPF] = min(req[BPF], v[NET])`",
        "     - `v[AUDIT] = req[AUDIT]`; `v[DEBUG] = req[DEBUG]`",
        "  3. **Pass 2 (`select`, `imply`, and choice constraint)**:",
        "     - `TLS` selects `CRYPTO`: `v[CRYPTO] = max(v[CRYPTO], v[TLS])`",
        "     - `QUIC` selects `HW_ACCEL`: `v[HW_ACCEL] = max(v[HW_ACCEL], v[QUIC])`",
        "     - `BPF` implies `AUDIT`: if `req[AUDIT] == 0` and `v[BPF] > 0`, set `v[AUDIT] = v[BPF]` if `v[DEBUG] > 0` else `min(v[BPF], 1)`",
        "     - Debug/HW cap: if `v[DEBUG] == 2` and `v[HW_ACCEL] > 0`, set `v[HW_ACCEL] = 1`",
        "  4. **Window Score & Rolling Hash**:",
        "     - `score = sum((i+1) * v[syms[i]] for i=0..7) + (10 if v[QUIC] == 2 else 0)`",
        "     - `h = (h * 37 + score) % 100003`",
        "     - Emit `<state_note>w=W eff=[...] score=S h=H</state_note>`.",
    ]
    for w_idx, muts in enumerate(mutations, 1):
        m_str = ", ".join(f"{k}={val}" for k, val in muts)
        lines.append(f"- **Window {w_idx}**: set `{m_str}`")
    return "\n".join(lines), expected, "\n".join(snaps)


def mine_track_13b(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 13B (7 zero-tool 10-12w <state_note> & native Forth/Prolog/Erlang tasks: 5 train / 2 dev)."""
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 13B] Mining 7 Deep 10-12w <state_note> & Multi-Round Zero-Tool Tasks (5 train / 2 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 13B-01..03 (train): 3 Deep 10w / 11w / 12w <state_note> VM / AEAD / LZMA2 Causal Traces
    # -------------------------------------------------------------------------
    deep_specs = [
        (1, "train", "c", "LuaJIT/LuaJIT", "MIT", (".c", ".h"), ("src/",), 10, "vm", "luajit_bc_trace_gc_10w", 997, [37, 81, 19, 64, 52], [2, 3, 2, 4, 3], 48121, 5),
        (2, "train", "c", "Mbed-TLS/mbedtls", "Apache-2.0", (".c", ".h"), ("library/",), 11, "aead", "mbedtls_aead_replay_11w", 1009, [58, 23, 91, 44, 17], [3, 2, 4, 2, 3], 61907, 9),
        (3, "train", "c", "tukaani-project/xz", "0BSD", (".c", ".h"), ("src/liblzma/lzma/", "src/liblzma/rangecoder/"), 12, "lzma", "xz_lzma2_rangecoder_12w", 1013, [73, 14, 66, 29, 85], [2, 4, 3, 2, 3], 77239, 13),
    ]
    for idx, split, lang, slug, exp_lic, exts, pref, nwin, domain, title, mod, init_r, init_ttl, init_h, seed in deep_specs:
        with sparse_clone_oss_repo(
            slug, exp_lic, exts=exts, preferred_prefixes=pref,
            min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
        ) as (collected, prov):
            up = upstream_text_map(collected, max_files=2, max_chars=700)
            up_blocks = "\n".join(f"### Upstream `{k}`\n```{lang}\n{v[:550]}\n```" for k, v in up.items())
            spec_text, expected, teacher_notes = _make_deep_10w_machine(
                title=title, domain=domain, mod=mod, n_windows=nwin,
                init_r=init_r, init_ttl=init_ttl, init_h=init_h, seed=seed,
            )
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_json = json.dumps(_mutate_json(expected), separators=(",", ":"))
            tid = f"s13-w13-t13b-{idx:02d}-statenote{nwin}w-{slug_id(slug).replace('_', '-')}"
            sys_p = (
                f"You are an exact zero-tool long-horizon semantic execution engine. "
                f"Execute all {nwin} windows sequentially in-weight with NO external tools, emitting one compact "
                f"`<state_note>...</state_note>` checkpoint after each window, and conclude with ONLY the exact canonical JSON object."
            )
            usr_p = (
                f"Grounded in real OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`):\n"
                f"{up_blocks}\n\n{spec_text}\n\n"
                f"Return ONLY the final JSON object with keys `{list(expected.keys())}`."
            )
            row = {
                "id": tid, "task_id": tid, "split": split, "track": TRACK13B_NAME,
                "subtrack": f"deep_statenote_{nwin}w_{domain}", "operator": "deep_state_note_multiphase_exec",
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
                "id": tid, "track": "13B-single", "subtrack": row["subtrack"], "split": split,
                "env_type": "dispatch_unified_verifier", "verifier_kind": "wave30_exec_json",
                "language": lang, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
                "state_note_windows": nwin, "gold_passed": g["passed"], "neg_rejected": not n["passed"],
            })
            print(f"  [13B {idx:02d}/07] {split:5s} Note{nwin:2d}w {tid:46s} lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # -------------------------------------------------------------------------
    # 13B-04 (train, Python, ISC, 10w): ulfalizer/Kconfiglib — 10-window Kconfig tristate solver
    # -------------------------------------------------------------------------
    slug = "ulfalizer/Kconfiglib"
    with sparse_clone_oss_repo(
        slug, "ISC", exts=(".py",), preferred_prefixes=("kconfiglib.py",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        spec_text, expected, teacher_notes = _make_kconfig_10w_spec()
        gold_json = json.dumps(expected, separators=(",", ":"))
        neg_json = json.dumps(_mutate_json(expected), separators=(",", ":"))
        tid = f"s13-w13-t13b-04-kconfig10w-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact zero-tool Kconfig tristate evaluation engine. "
            "Evaluate all 10 configuration windows in order, emitting one `<state_note>...</state_note>` checkpoint "
            "after each window, and conclude with ONLY the exact canonical JSON object."
        )
        usr_p = (
            f"Grounded in real OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`):\n"
            f"### Upstream `{up_key}`\n```python\n{up_txt[:600]}\n```\n\n{spec_text}\n\n"
            f"Return ONLY the final JSON object with keys `{list(expected.keys())}`."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK13B_NAME,
            "subtrack": "kconfig_tristate_10w_statenote", "operator": "deep_state_note_multiphase_exec",
            "language": "python", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "target_state_note_segments": "10",
            "teacher_state_notes": teacher_notes,
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {"kind": "wave30_exec_json", "language": "python", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "13B-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave30_exec_json",
            "language": "python", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "state_note_windows": 10, "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [13B 04/07] train Kcfg10w {tid:46s} lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13B-05 (train, Forth, MIT, 10-round live gforth): larsbrinkhoff/lbForth
    # -------------------------------------------------------------------------
    slug = "larsbrinkhoff/lbForth"
    with sparse_clone_oss_repo(
        slug, "MIT", exts=(".fth", ".fs", ".4th", ".c"), preferred_prefixes=("src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        driver_fs = r"""\ 10-round dual-stack, return-stack & ring-buffer Forth VM trace (lbForth)
CREATE slots 4 CELLS ALLOT
VARIABLE ptr
VARIABLE acc
VARIABLE wraps

: reset-vm ( -- )
  4 0 DO 0 slots I CELLS + ! LOOP
  0 ptr !
  23 acc !
  0 wraps ! ;

: step-round ( x -- )
  DUP 80 > IF
    1 wraps +!
    80 MOD 15 +
  THEN
  >R
  ptr @ CELLS slots + @
  R@ + 251 MOD
  DUP ptr @ CELLS slots + !
  ptr @ 1+ 3 AND ptr !
  acc @ 29 * + R> XOR 997 MOD acc ! ;

: fold-slots ( -- sum xorv )
  0 0
  4 0 DO
    slots I CELLS + @ >R
    SWAP R@ + SWAP
    R> XOR
  LOOP ;

: q ( -- ) 34 EMIT ;

: main ( -- )
  reset-vm
  19 step-round
  94 step-round
  41 step-round
  128 step-round
  67 step-round
  153 step-round
  38 step-round
  112 step-round
  75 step-round
  164 step-round
  fold-slots ( sum xorv )
  ." {" q ." sum" q ." :" SWAP 0 .R
  ." ," q ." xor" q ." :" 0 .R
  ." ," q ." acc" q ." :" acc @ 0 .R
  ." ," q ." ptr" q ." :" ptr @ 0 .R
  ." ," q ." wraps" q ." :" wraps @ 0 .R
  ." }" CR ;

main
bye
"""
        run_cfg = {"entry": "vm_10r.fs", "timeout_s": 10}
        res = run_native_workspace("forth", {"vm_10r.fs": driver_fs}, run_cfg)
        assert res["returncode"] == 0, f"gforth failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s13-w13-t13b-05-forth10r-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact zero-tool mental execution engine for Forth (Gforth). "
            "Trace all 10 `step-round` calls across parameter stack, return stack, and `slots[0..3]`, "
            "emitting compact `<state_note>` checkpoints, and return ONLY the exact JSON object in a ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following 10-round Forth program grounded in real OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"{MANUAL_FORTH}\n\n"
            f"### Upstream Reference `{up_key}`\n```forth\n{up_txt[:550]}\n```\n\n"
            f"### `vm_10r.fs`\n```forth\n{driver_fs}```\n\n"
            "### Exact Native Invocation\n`gforth vm_10r.fs`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK13B_NAME,
            "subtrack": "native_forth_10round_statenote", "operator": "native_oss_exec_forth",
            "language": "forth", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "target_state_note_segments": "10",
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "forth", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "13B-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "forth", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "state_note_windows": 10, "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [13B 05/07] train Frth10r {tid:46s} lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13B-06 (dev, Prolog, Apache-2.0, 10-round live swipl): LogtalkDotOrg/logtalk3
    # -------------------------------------------------------------------------
    slug = "LogtalkDotOrg/logtalk3"
    with sparse_clone_oss_repo(
        slug, "Apache-2.0", exts=(".lgt", ".pl"), preferred_prefixes=("core/", "library/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        driver_pl = r"""% 10-round Prolog cut (!), unification, priority-routing & state-fold engine
route_cost(auth, fast, 3) :- !.
route_cost(auth, _, 7).
route_cost(pay, secure, 5) :- !.
route_cost(pay, _, 11).
route_cost(log, _, 2).
route_cost(_, _, 9).

apply_round([], Acc, Cnt, Cuts, Acc, Cnt, Cuts).
apply_round([ev(Svc, Mode, Weight)|T], Acc, Cnt, Cuts, OutAcc, OutCnt, OutCuts) :-
    route_cost(Svc, Mode, C),
    (   C >= 9
    ->  Acc1 is (Acc + Weight + C) mod 997,
        Cnt1 is Cnt,
        Cuts1 is Cuts + 1
    ;   Acc1 is (Acc * 3 + Weight * C) mod 997,
        Cnt1 is Cnt + 1,
        Cuts1 is Cuts
    ),
    apply_round(T, Acc1, Cnt1, Cuts1, OutAcc, OutCnt, OutCuts).

main :-
    Events = [
        ev(auth, fast, 4),
        ev(pay, raw, 6),
        ev(log, std, 9),
        ev(auth, slow, 5),
        ev(pay, secure, 7),
        ev(metrics, raw, 8),
        ev(auth, fast, 11),
        ev(pay, secure, 3),
        ev(log, fast, 12),
        ev(search, std, 10)
    ],
    apply_round(Events, 17, 0, 0, Acc, Accepted, Rejected),
    findall(C, (member(ev(S, M, _), Events), route_cost(S, M, C)), Costs),
    sum_list(Costs, CostSum),
    format('{"acc":~w,"accepted":~w,"rejected":~w,"cost_sum":~w}~n',
           [Acc, Accepted, Rejected, CostSum]).
"""
        run_cfg = {"entry": "router_10r.pl", "goal": "main", "timeout_s": 10}
        res = run_native_workspace("prolog", {"router_10r.pl": driver_pl}, run_cfg)
        assert res["returncode"] == 0, f"swipl failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s13-w13-t13b-06-prolog10r-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact zero-tool mental execution engine for Prolog (SWI-Prolog). "
            "Trace all 10 recursive rounds across unification, green/red cuts (`!`), `findall/3`, and arithmetic, "
            "emitting compact `<state_note>` checkpoints, and return ONLY the exact JSON object in a ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following 10-round Prolog program grounded in real OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"### Upstream Reference `{up_key}`\n```prolog\n{up_txt[:550]}\n```\n\n"
            f"### `router_10r.pl`\n```prolog\n{driver_pl}```\n\n"
            "### Exact Native Invocation\n`swipl -q -f none -s router_10r.pl -g \"(main -> halt(0) ; halt(1))\" -t \"halt(1)\"`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK13B_NAME,
            "subtrack": "native_prolog_10round_statenote", "operator": "native_oss_exec_prolog",
            "language": "prolog", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "target_state_note_segments": "10",
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "prolog", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "13B-single", "subtrack": row["subtrack"], "split": "dev",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "prolog", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "state_note_windows": 10, "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [13B 06/07] dev   Prlg10r {tid:46s} lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 13B-07 (dev, Erlang, Apache-2.0, 12-window live erlc+escript): vernemq/vernemq
    # -------------------------------------------------------------------------
    slug = "vernemq/vernemq"
    with sparse_clone_oss_repo(
        slug, "Apache-2.0", exts=(".erl", ".hrl"), preferred_prefixes=("apps/vmq_server/src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        mod_erl = r"""-module(vmq_session_12w).
-export([run_windows/1]).

run_windows(Ops) ->
    Init = #{subs => #{}, inflight => 0, delivered => 0, dropped => 0, hash => 41},
    lists:foldl(fun step/2, Init, Ops).

step({sub, Topic, Qos}, St = #{subs := S, hash := H}) ->
    S1 = maps:put(Topic, Qos, S),
    H1 = (H * 31 + Qos + maps:size(S1)) rem 100003,
    St#{subs => S1, hash => H1};
step({unsub, Topic}, St = #{subs := S, hash := H}) ->
    S1 = maps:remove(Topic, S),
    H1 = (H * 31 + maps:size(S1) + 7) rem 100003,
    St#{subs => S1, hash => H1};
step({pub, Topic, Bytes}, St = #{subs := S, inflight := Inf, delivered := Del, dropped := Drp, hash := H}) ->
    case maps:find(Topic, S) of
        {ok, Qos} ->
            Inf1 = case Qos of 0 -> Inf; _ -> Inf + 1 end,
            H1 = (H * 31 + Bytes * (Qos + 1) + Inf1) rem 100003,
            St#{inflight => Inf1, delivered => Del + 1, hash => H1};
        error ->
            H1 = (H * 31 + 13) rem 100003,
            St#{dropped => Drp + 1, hash => H1}
    end;
step({ack, N}, St = #{inflight := Inf, hash := H}) ->
    Inf1 = max(0, Inf - N),
    H1 = (H * 31 + Inf1 + 3) rem 100003,
    St#{inflight => Inf1, hash => H1}.
"""
        driver_escript = r"""#!/usr/bin/env escript
main(_) ->
    Ops = [
        {sub, sensors, 1},
        {sub, alerts, 2},
        {pub, sensors, 18},
        {pub, metrics, 25},
        {pub, alerts, 12},
        {ack, 1},
        {sub, metrics, 0},
        {pub, metrics, 30},
        {unsub, sensors},
        {pub, sensors, 14},
        {pub, alerts, 20},
        {ack, 2}
    ],
    #{subs := S, inflight := Inf, delivered := Del, dropped := Drp, hash := H} = vmq_session_12w:run_windows(Ops),
    io:format("{\"active_subs\":~p,\"inflight\":~p,\"delivered\":~p,\"dropped\":~p,\"hash\":~p}~n",
              [maps:size(S), Inf, Del, Drp, H]).
"""
        run_cfg = {"compile_erls": ["vmq_session_12w.erl"], "entry": "driver.escript", "timeout_s": 10}
        res = run_native_workspace("erlang", {"vmq_session_12w.erl": mod_erl, "driver.escript": driver_escript}, run_cfg)
        assert res["returncode"] == 0, f"erlang failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s13-w13-t13b-07-erlang12w-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact zero-tool mental execution engine for Erlang (`erlc` + `escript`). "
            "Trace all 12 MQTT session windows in `lists:foldl/3` emitting compact `<state_note>` checkpoints, "
            "and return ONLY the exact JSON object inside a single ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following 12-window Erlang MQTT router grounded in real OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"### Upstream Reference `{up_key}`\n```erlang\n{up_txt[:550]}\n```\n\n"
            f"### `vmq_session_12w.erl`\n```erlang\n{mod_erl}```\n\n"
            f"### `driver.escript`\n```erlang\n{driver_escript}```\n\n"
            "### Exact Native Invocation\n`erlc -o . vmq_session_12w.erl && escript driver.escript`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK13B_NAME,
            "subtrack": "native_erlang_12window_statenote", "operator": "native_oss_exec_erlang",
            "language": "erlang", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "target_state_note_segments": "12",
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "erlang", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "13B-single", "subtrack": row["subtrack"], "split": "dev",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "erlang", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "state_note_windows": 12, "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [13B 07/07] dev   Erln12w {tid:46s} lic={prov['license']:10s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    track_peak_rss()
    return single_train, single_dev, verif_log
