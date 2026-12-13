"""Track 12D — 11 Copyleft Deep Execution, 6–8 Window `<state_note>` Causal Tracing,
Paradigm-Diverse Native Exec (Forth / Prolog / Erlang / OCaml) & Native Bugfix Tasks
(`8` train / `3` dev -> `single_train.jsonl`, `single_dev.jsonl`).

Runtime: `dispatch_unified_verifier` (`11/11 GOLD PASS`, `11/11 NEG REJECT`).
Strictly disjoint from `AlienLangBench` eval languages (`uxntal`, `uiua`, `icon`, `rexx`, `snobol4`).

All 11 repositories are unique pinned-SHA copyleft OSS giants (`GPL-2.0`, `GPL-3.0`,
`LGPL-2.1`, `AGPL-3.0`, `MPL-2.0`), fetched exclusively via blobless sparse checkouts
deleted immediately inside `try/finally` (`< 150 MiB` peak temp disk):

  4 Deep 6–8 Window `<state_note>` Stateful Causal-Trace Tasks (`3` train / `1` dev, `wave30_exec_json`):
    12D-01 (train, C,      GPL-2.0,  7w): `OpenVPN/openvpn`          — 7w TLS replay-window & session-key rotation causal trace
    12D-02 (train, C++,    LGPL-2.1, 8w): `ceph/ceph`                — 8w CRUSH PG epoch & OSD peering causal trace
    12D-03 (train, C,      GPL-3.0,  6w): `gitgnu/gnu_coreutils`     — 6w multi-buffer sort-merge & bucket-compaction causal trace
    12D-09 (dev,   Rust,   AGPL-3.0, 8w): `signalapp/libsignal`      — 8w Double-Ratchet chain-key & skipped-key cache causal trace

  4 Native Real-OSS Execution Tasks (`3` train / `1` dev, `wave31_exec_json`, live native runtimes):
    12D-04 (train, Forth,  GPL-3.0):  `forthy42/gforth`                        — Live `gforth` dual-stack & memory execution
    12D-05 (train, Prolog, LGPL-2.1): `ciao-lang/ciao`                         — Live `swipl` unification, cut & backtracking execution
    12D-06 (train, Erlang, GPL-2.0):  `processone/ejabberd`                    — Live `erlc`+`escript` Erlang stateful router execution
    12D-10 (dev,   OCaml,  LGPL-2.1): `ocaml-batteries-team/batteries-included`— Live `ocaml` stateful persistent-ADT fold execution

  3 Native Real-OSS Bugfix Tasks (`2` train / `1` dev, live native compiler/test verification):
    12D-07 (train, C,      GPL-3.0,  `wave39_native_bugfix`): `gitgnu/gnu_sed`          — Live `gcc` C sed-range & hold-space bugfix
    12D-08 (train, Python, GPL-3.0,  `wave39_native_bugfix`): `ansible/ansible`         — Live `python3` inventory DAG & var-precedence bugfix
    12D-11 (dev,   Erlang, MPL-2.0,  `wave31_native_bugfix`): `rabbitmq/rabbitmq-server`— Live `erlc`+`escript` AMQP topic-exchange matcher bugfix
"""
from __future__ import annotations

import copy
import gc
import json
from pathlib import Path
from typing import Any

from stage12_wave12_part1_common import (
    LINEAGE,
    normalize_repo_url,
    rss_mib,
    slug_id,
    sparse_clone_copyleft_repo,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from wave31_prolog_forth_ocaml_erlang import run_native_workspace

TRACK12D_NAME = "stage12_w12_copyleft_deep_exec_statenote_bugfix_single"
FORBIDDEN_EVAL_LANGS = frozenset({"uxntal", "uiua", "icon", "rexx", "snobol4"})

MANUAL_FORTH = """### Concise Forth (Gforth / ANS Forth) Stack-Effect Manual
- Parameter stack `( bottom ... top )` and Return stack `R:( ... )`; postfix RPN execution.
- Stack ops: `DUP ( a -- a a )`, `DROP ( a -- )`, `SWAP ( a b -- b a )`, `OVER ( a b -- a b a )`, `ROT ( a b c -- b c a )`, `NIP ( a b -- b )`.
- Return stack: `>R ( a -- ) ( R: -- a )`, `R@ ( -- a )`, `R> ( -- a ) ( R: a -- )`.
- Arithmetic & bitwise: `+ - * / MOD 1+ 1- 2* NEGATE = <> < > 0= AND OR XOR`; booleans are `-1` (true) / `0` (false).
- Memory: `VARIABLE name` pushes cell address; `@` fetch, `!` store, `+!` add-to-cell, `CREATE name n CELLS ALLOT` allocates cell array.
- Control: `flag IF ... ELSE ... THEN`; `limit start DO ... LOOP` (`I` = index)."""


def _upstream_text_map(collected: dict[str, bytes], max_files: int = 2, max_chars: int = 900) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, raw in sorted(collected.items()):
        name_up = Path(k).name.upper()
        if any(tok in name_up for tok in ("COPYING", "LICENSE", "LICENCE", "COPYRIGHT", "README")):
            continue
        txt = raw.decode("utf-8", errors="replace").strip()
        if len(txt) < 40:
            continue
        out[k] = txt[:max_chars] + ("\n" if not txt[:max_chars].endswith("\n") else "")
        if len(out) >= max_files:
            break
    if not out:
        for k, raw in sorted(collected.items()):
            txt = raw.decode("utf-8", errors="replace").strip()
            if txt:
                out[k] = txt[:max_chars] + "\n"
                if len(out) >= max_files:
                    break
    return out


def _verify_single_live(row: dict[str, Any], gold_pred: str, neg_pred: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if str(row.get("language", "")).lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench eval language: {row.get('language')}")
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
            bad[k] = v + 13
            return bad
        if isinstance(v, list) and v and type(v[0]) is int:
            bad[k][0] += 13
            return bad
        if isinstance(v, str):
            bad[k] = v + "_BAD"
            return bad
    bad["__bad__"] = 1
    return bad


# =============================================================================
# 4 Deep 6-8 Window <state_note> Stateful Causal-Trace Generators
# =============================================================================

def _make_causal_statenote_spec(
    *,
    title: str,
    mod: int,
    n_windows: int,
    init_r: list[int],
    init_epoch: list[int],
    init_h: int,
    seed: int,
) -> tuple[str, dict[str, Any], str]:
    """Deterministic multi-window stateful causal-trace machine emitting exact `<state_note>` checkpoints."""
    r = list(init_r)
    epoch = list(init_epoch)
    compactions = 0
    h = init_h
    ops_pool = ("MERGE_ADD", "FENCE_XOR", "QUOTA_MUL", "ROT_SWAP", "COMPACT_DIV")
    windows: list[list[tuple[str, int, int, int]]] = []
    for w in range(1, n_windows + 1):
        w_ops: list[tuple[str, int, int, int]] = []
        for s in range(4):
            op = ops_pool[(w * 3 + s + seed) % len(ops_pool)]
            a = (w + seed) % 5
            b = (a + s + 1) % 5
            imm = 7 + ((w * 19 + s * 13 + seed * 11) % 41)
            w_ops.append((op, a, b, imm))
        windows.append(w_ops)

    snaps: list[str] = []
    win_hashes: list[int] = []
    for w_idx, w_ops in enumerate(windows, 1):
        for op, a, b, imm in w_ops:
            if op == "MERGE_ADD":
                r[a] = (r[a] + r[b] + imm) % mod
                epoch[a] = max(epoch[a], 2)
            elif op == "FENCE_XOR":
                r[a] = ((r[a] ^ (r[b] + imm)) + 11) % mod
            elif op == "QUOTA_MUL":
                r[a] = (r[a] * ((imm % 4) + 2) + r[b]) % mod
            elif op == "ROT_SWAP":
                r[a], r[b] = r[b], (r[a] + imm) % mod
                epoch[a], epoch[b] = epoch[b], epoch[a]
            elif op == "COMPACT_DIV":
                r[a] = ((r[a] // 2) + r[b] + imm) % mod
        for i in range(5):
            if epoch[i] > 0:
                epoch[i] -= 1
            if epoch[i] == 0:
                compactions += 1
                r[i] = (w_idx * 17 + r[(i + 1) % 5]) % mod
                epoch[i] = 2 + ((i + w_idx - 1) % 3)
        for v in r:
            h = (h * 31 + v) % 1000003
        h = (h * 31 + compactions) % 1000003
        win_hashes.append(h)
        snaps.append(f"<state_note>w={w_idx} r={r} e={epoch} cmp={compactions} h={h}</state_note>")

    xor_all = 0
    for v in r:
        xor_all ^= v
    expected = {
        "final_regs": r,
        "final_epochs": epoch,
        "compactions": compactions,
        "window_hashes": win_hashes,
        "final_sum": sum(r),
        "final_xor": xor_all,
    }
    lines = [
        f"### {n_windows}-Window Causal Out-of-Core State-Machine Spec (`{title}`, modulo `{mod}`)",
        f"- **Initial State**: `r[0..4] = {init_r}`, `epoch[0..4] = {init_epoch}`, `compactions = 0`, `h = {init_h}`.",
        f"- **Operation Semantics** (all arithmetic mod `{mod}`, `//` is integer floor division):",
        f"  - `MERGE_ADD a, b, imm`: `r[a] = (r[a] + r[b] + imm) % {mod}`; `epoch[a] = max(epoch[a], 2)`",
        f"  - `FENCE_XOR a, b, imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 11) % {mod}`",
        f"  - `QUOTA_MUL a, b, imm`: `r[a] = (r[a] * ((imm % 4) + 2) + r[b]) % {mod}`",
        f"  - `ROT_SWAP a, b, imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % {mod}` and swap `epoch[a], epoch[b]`",
        f"  - `COMPACT_DIV a, b, imm`: `r[a] = ((r[a] // 2) + r[b] + imm) % {mod}`",
        f"- **End-of-Window Tick & Handover Checkpoint** (after each window `w = 1..{n_windows}`):",
        f"  1. For `i = 0..4` in order: if `epoch[i] > 0`, decrement `epoch[i] -= 1`; if `epoch[i]` reaches `0`, increment `compactions += 1`, set `r[i] = (w * 17 + r[(i + 1) % 5]) % {mod}`, and refill `epoch[i] = 2 + ((i + w - 1) % 3)`.",
        "  2. Update `h`: for each `v` in `r[0..4]`, `h = (h * 31 + v) % 1000003`; then `h = (h * 31 + compactions) % 1000003`.",
        "  3. Emit one compact `<state_note>w=W r=[...] e=[...] cmp=C h=H</state_note>` carrying minimal state into window `W+1`.",
    ]
    for w_idx, w_ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**:")
        for s_idx, (op, a, b, imm) in enumerate(w_ops, 1):
            lines.append(f"  {w_idx}.{s_idx} `{op} a={a}, b={b}, imm={imm}`")
    return "\n".join(lines), expected, "\n".join(snaps)


def mine_track_12d(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify Track 12D (11 copyleft single tasks: 8 train / 3 dev)."""
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 12D] Mining 11 Copyleft Deep State-Note, Native Exec (Forth/Prolog/Erlang/OCaml) & Bugfix Tasks (8 train / 3 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 12D-01..03 (train) + 12D-09 (dev): 4 Deep 6-8 Window <state_note> Causal Traces
    # -------------------------------------------------------------------------
    statenote_specs = [
        (1, "train", "c", "OpenVPN/openvpn", "GPL-2.0", (".c", ".h"), ("src/openvpn/",), 7, "openvpn_tls_replay_epoch", 1013, [41, 83, 27, 64, 19], [2, 3, 4, 2, 5], 54211, 3),
        (2, "train", "cpp", "ceph/ceph", "LGPL-2.1", (".cc", ".h"), ("src/osd/", "src/crush/"), 8, "ceph_crush_pg_peering", 1009, [62, 17, 94, 38, 71], [3, 2, 5, 3, 2], 71843, 7),
        (3, "train", "c", "gitgnu/gnu_coreutils", "GPL-3.0", (".c", ".h"), ("src/",), 6, "coreutils_sort_bucket_epoch", 997, [29, 55, 88, 14, 77], [2, 4, 2, 3, 4], 39217, 11),
        (9, "dev", "rust", "signalapp/libsignal", "AGPL-3.0", (".rs",), ("rust/protocol/src/",), 8, "libsignal_ratchet_chain_epoch", 1019, [33, 79, 46, 91, 22], [2, 3, 2, 4, 3], 66109, 17),
    ]
    for idx, split, lang, slug, exp_lic, exts, pref, nwin, title, mod, init_r, init_ep, init_h, seed in statenote_specs:
        with sparse_clone_copyleft_repo(
            slug, exp_lic, exts=exts, preferred_prefixes=pref,
            min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
        ) as (collected, prov):
            up = _upstream_text_map(collected, max_files=2, max_chars=750)
            up_blocks = "\n".join(f"### Upstream `{k}`\n```{lang}\n{v[:600]}\n```" for k, v in up.items())
            spec_text, expected, teacher_notes = _make_causal_statenote_spec(
                title=title, mod=mod, n_windows=nwin,
                init_r=init_r, init_epoch=init_ep, init_h=init_h, seed=seed,
            )
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_json = json.dumps(_mutate_json(expected), separators=(",", ":"))
            tid = f"s12-w12-t12d-{idx:02d}-statenote{nwin}w-{slug_id(slug).replace('_', '-')}"
            sys_p = (
                f"You are a concise, exact long-horizon causal state-tracking engine. "
                f"Execute all {nwin} windows in order, emitting one compact `<state_note>...</state_note>` handover checkpoint "
                f"after each window, and conclude cleanly with ONLY the exact canonical JSON result."
            )
            usr_p = (
                f"Grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`):\n"
                f"{up_blocks}\n\n"
                f"{spec_text}\n\n"
                f"Return ONLY the final JSON object with keys `{list(expected.keys())}`."
            )
            row = {
                "id": tid, "task_id": tid, "split": split, "track": TRACK12D_NAME,
                "subtrack": f"copyleft_causal_statenote_{nwin}w_{lang}", "operator": "deep_state_note_multiphase_exec",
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
                "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": split,
                "env_type": "dispatch_unified_verifier", "verifier_kind": "wave30_exec_json",
                "language": lang, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
                "state_note_windows": nwin, "gold_passed": g["passed"], "neg_rejected": not n["passed"],
            })
            print(f"  [12D {idx:02d}/11] {split:5s} Note{nwin}w  {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # -------------------------------------------------------------------------
    # 12D-04 (train, Forth, GPL-3.0): forthy42/gforth — Live `gforth` stateful dual-stack & memory exec
    # -------------------------------------------------------------------------
    slug = "forthy42/gforth"
    with sparse_clone_copyleft_repo(
        slug, "GPL-3.0", exts=(".fs", ".4th", ".fth"), preferred_prefixes=("", "kernel/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=800)
        up_key, up_txt = next(iter(up.items()))
        driver_fs = r"""\ Stateful dual-stack ring-buffer & RPN fold grounded alongside GNU Gforth
CREATE ring 4 CELLS ALLOT
VARIABLE wptr
VARIABLE checksum
VARIABLE overflows

: init-ring ( -- )
  0 4 0 DO 0 ring I CELLS + ! LOOP DROP
  0 wptr !
  17 checksum !
  0 overflows ! ;

: push-val ( x -- )
  DUP 100 > IF
    1 overflows +!
    100 MOD 10 +
  THEN
  DUP wptr @ CELLS ring + !
  wptr @ 1+ 3 AND wptr !
  checksum @ 31 * SWAP + 997 MOD checksum ! ;

: fold-ring ( -- sum xorv )
  0 0
  4 0 DO
    ring I CELLS + @
    >R
    SWAP R@ + SWAP
    R> XOR
  LOOP ;

: q ( -- ) 34 EMIT ;

: main ( -- )
  init-ring
  25 push-val
  142 push-val
  63 push-val
  219 push-val
  47 push-val
  185 push-val
  fold-ring ( sum xorv )
  ." {" q ." sum" q ." :" SWAP 0 .R
  ." ," q ." xor" q ." :" 0 .R
  ." ," q ." checksum" q ." :" checksum @ 0 .R
  ." ," q ." wptr" q ." :" wptr @ 0 .R
  ." ," q ." overflows" q ." :" overflows @ 0 .R
  ." }" CR ;

main
bye
"""
        run_cfg = {"entry": "ring_fold.fs", "timeout_s": 8}
        ws = {"ring_fold.fs": driver_fs}
        res = run_native_workspace("forth", ws, run_cfg)
        assert res["returncode"] == 0, f"gforth failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s12-w12-t12d-04-exec-forth-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact mental execution engine for Forth (GNU Gforth). "
            "Trace parameter stack, return stack, and cell memory step-by-step and return ONLY "
            "the exact JSON object inside a single ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following Forth program grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"### Upstream Reference `{up_key}`\n```forth\n{up_txt[:650]}\n```\n\n"
            f"{MANUAL_FORTH}\n\n"
            f"### `ring_fold.fs`\n```forth\n{driver_fs}```\n\n"
            "### Exact Native Invocation\n`gforth ring_fold.fs`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_exec_forth_gforth", "operator": "native_oss_exec_forth",
            "language": "forth", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "forth", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "forth", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 04/11] train Forth   {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12D-05 (train, Prolog, LGPL-2.1/GPL-2.0): ciao-lang/ciao — Live `swipl` unification & backtracking exec
    # -------------------------------------------------------------------------
    slug = "ciao-lang/ciao"
    with sparse_clone_copyleft_repo(
        slug, "LGPL-2.1", exts=(".pl",), preferred_prefixes=("core/lib/", "core/engine/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=800)
        up_key, up_txt = next(iter(up.items()))
        driver_pl = r"""% Stateful dependency & priority resolution via Prolog unification and backtracking
pkg(core, 1, []).
pkg(net, 2, [core]).
pkg(crypto, 4, [core]).
pkg(tls, 3, [net, crypto]).
pkg(http, 5, [tls, net]).
pkg(cli, 2, [http, core]).

depends_trans(P, D) :-
    pkg(P, _, Ds),
    member(D, Ds).
depends_trans(P, D) :-
    pkg(P, _, Ds),
    member(M, Ds),
    depends_trans(M, D).

closure_cost(P, UniqueDeps, TotalCost) :-
    findall(D, depends_trans(P, D), Raw),
    sort(Raw, UniqueDeps),
    pkg(P, SelfC, _),
    findall(C, (member(U, UniqueDeps), pkg(U, C, _)), DepCs),
    sum_list(DepCs, SumDep),
    TotalCost is SelfC + SumDep.

main :-
    closure_cost(tls, D1, C1),
    closure_cost(cli, D2, C2),
    length(D1, N1),
    length(D2, N2),
    Sum is C1 + C2,
    format('{"tls_deps":~w,"tls_cost":~w,"cli_deps":~w,"cli_cost":~w,"ratio_sum":~w}~n',
           [N1, C1, N2, C2, Sum]).
"""
        run_cfg = {"entry": "dep_resolve.pl", "goal": "main", "timeout_s": 8}
        ws = {"dep_resolve.pl": driver_pl}
        res = run_native_workspace("prolog", ws, run_cfg)
        assert res["returncode"] == 0, f"swipl failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s12-w12-t12d-05-exec-prolog-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact mental execution engine for Prolog (SWI-Prolog). "
            "Trace unification, backtracking, `findall/3`, `sort/2`, and arithmetic evaluation carefully, "
            "and return ONLY the exact JSON object inside a single ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following Prolog program grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"### Upstream Reference `{up_key}`\n```prolog\n{up_txt[:650]}\n```\n\n"
            f"### `dep_resolve.pl`\n```prolog\n{driver_pl}```\n\n"
            "### Exact Native Invocation\n`swipl -q -f none -s dep_resolve.pl -g \"(main -> halt(0) ; halt(1))\" -t \"halt(1)\"`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_exec_prolog_ciao", "operator": "native_oss_exec_prolog",
            "language": "prolog", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "prolog", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "prolog", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 05/11] train Prolog  {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12D-06 (train, Erlang, GPL-2.0): processone/ejabberd — Live `erlc`+`escript` stateful Erlang exec
    # -------------------------------------------------------------------------
    slug = "processone/ejabberd"
    with sparse_clone_copyleft_repo(
        slug, "GPL-2.0", exts=(".erl", ".hrl"), preferred_prefixes=("src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=800)
        up_key, up_txt = next(iter(up.items()))
        mod_erl = r"""-module(xmpp_router).
-export([run_events/1]).

run_events(Events) ->
    Init = #{sessions => #{}, delivered => 0, dropped => 0, score => 0},
    lists:foldl(fun step/2, Init, Events).

step({bind, User, Prio}, St = #{sessions := S}) ->
    St#{sessions => maps:put(User, Prio, S)};
step({unbind, User}, St = #{sessions := S}) ->
    St#{sessions => maps:remove(User, S)};
step({send, User, Weight}, St = #{sessions := S, delivered := D, dropped := Dr, score := Sc}) ->
    case maps:find(User, S) of
        {ok, Prio} ->
            St#{delivered => D + 1, score => Sc + Prio * Weight};
        error ->
            St#{dropped => Dr + 1, score => Sc - 2}
    end.
"""
        driver_escript = r"""#!/usr/bin/env escript
main(_) ->
    Events = [
        {bind, alice, 5},
        {bind, bob, 3},
        {send, alice, 4},
        {send, carol, 7},
        {bind, alice, 8},
        {send, alice, 3},
        {unbind, bob},
        {send, bob, 10},
        {bind, carol, 6},
        {send, carol, 5}
    ],
    #{sessions := S, delivered := D, dropped := Dr, score := Sc} = xmpp_router:run_events(Events),
    Active = maps:size(S),
    io:format("{\"active\":~p,\"delivered\":~p,\"dropped\":~p,\"score\":~p}~n", [Active, D, Dr, Sc]).
"""
        run_cfg = {"compile_erls": ["xmpp_router.erl"], "entry": "driver.escript", "timeout_s": 10}
        ws = {"xmpp_router.erl": mod_erl, "driver.escript": driver_escript}
        res = run_native_workspace("erlang", ws, run_cfg)
        assert res["returncode"] == 0, f"erlang failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s12-w12-t12d-06-exec-erlang-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact mental execution engine for Erlang (`erlc` + `escript`). "
            "Trace map updates, pattern matching, and `lists:foldl/3` state transitions accurately, "
            "and return ONLY the exact JSON object inside a single ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following Erlang program grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"### Upstream Reference `{up_key}`\n```erlang\n{up_txt[:650]}\n```\n\n"
            f"### `xmpp_router.erl`\n```erlang\n{mod_erl}```\n\n"
            f"### `driver.escript`\n```erlang\n{driver_escript}```\n\n"
            "### Exact Native Invocation\n`erlc -o . xmpp_router.erl && escript driver.escript`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_exec_erlang_ejabberd", "operator": "native_oss_exec_erlang",
            "language": "erlang", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "erlang", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "erlang", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 06/11] train Erlang  {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12D-07 (train, C, GPL-3.0, wave39_native_bugfix): gitgnu/gnu_sed — Live gcc C bugfix
    # -------------------------------------------------------------------------
    slug = "gitgnu/gnu_sed"
    with sparse_clone_copyleft_repo(
        slug, "GPL-3.0", exts=(".c", ".h"), preferred_prefixes=("sed/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        buggy_c = r"""#include <string.h>
#include "sed_engine.h"

/* Stateful line-range filter + hold-space swap engine (inspired by GNU sed).
 * Buggy baseline: range matching ignores closing line (stays active forever) and
 * global substitute replaces only the first occurrence. */
int sed_subst_global(const char *src, char old_c, char new_c, char *dst, int cap) {
    int replaced = 0;
    int i = 0;
    for (; src[i] != '\0' && i < cap - 1; ++i) {
        if (src[i] == old_c && replaced == 0) {
            dst[i] = new_c;
            replaced++;
        } else {
            dst[i] = src[i];
        }
    }
    dst[i] = '\0';
    return replaced;
}

int sed_count_in_range(const int *vals, int n, int start_val, int end_val) {
    int active = 0;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (!active && vals[i] == start_val) {
            active = 1;
        }
        if (active) {
            count++;
        }
    }
    return count;
}
"""
        gold_c = r"""#include <string.h>
#include "sed_engine.h"

int sed_subst_global(const char *src, char old_c, char new_c, char *dst, int cap) {
    int replaced = 0;
    int i = 0;
    for (; src[i] != '\0' && i < cap - 1; ++i) {
        if (src[i] == old_c) {
            dst[i] = new_c;
            replaced++;
        } else {
            dst[i] = src[i];
        }
    }
    dst[i] = '\0';
    return replaced;
}

int sed_count_in_range(const int *vals, int n, int start_val, int end_val) {
    int active = 0;
    int count = 0;
    for (int i = 0; i < n; ++i) {
        if (!active) {
            if (vals[i] == start_val) {
                active = 1;
                count++;
                if (vals[i] == end_val) {
                    active = 0;
                }
            }
        } else {
            count++;
            if (vals[i] == end_val) {
                active = 0;
            }
        }
    }
    return count;
}
"""
        hdr_h = r"""#ifndef SED_ENGINE_H
#define SED_ENGINE_H
int sed_subst_global(const char *src, char old_c, char new_c, char *dst, int cap);
int sed_count_in_range(const int *vals, int n, int start_val, int end_val);
#endif
"""
        driver_c = r"""#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "sed_engine.h"

int main(void) {
    char buf[64];
    int r1 = sed_subst_global("a-b-c-d", '-', '_', buf, 64);
    assert(r1 == 3);
    assert(strcmp(buf, "a_b_c_d") == 0);

    int seq1[] = {1, 10, 2, 3, 20, 4, 10, 20, 5};
    /* Range [10..20] occurs twice: {10,2,3,20} (4) + {10,20} (2) = 6 */
    int c1 = sed_count_in_range(seq1, 9, 10, 20);
    assert(c1 == 6);

    int seq2[] = {7, 5, 8, 5, 9};
    /* Single-element range [5..5] matches twice = 2 */
    int c2 = sed_count_in_range(seq2, 5, 5, 5);
    assert(c2 == 2);

    printf("W12_SED_PASS %d %d %d\n", r1, c1, c2);
    return 0;
}
"""
        tid = f"s12-w12-t12d-07-bugfix-c-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are an expert C systems engineer. Return ONLY the complete repaired `sed_engine.c` inside a single ```c ... ``` code block."
        usr_p = (
            f"Repair `sed_engine.c` grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```c\n{up_txt[:600]}\n```\n\n"
            f"### `sed_engine.h`\n```c\n{hdr_h}```\n\n"
            f"### `sed_engine.c` (current)\n```c\n{buggy_c}```\n\n"
            f"### `driver.c`\n```c\n{driver_c}```\n\n"
            "Fix `sed_subst_global` (replace ALL matching chars) and `sed_count_in_range` (close active range on `end_val`, including single-element `start_val == end_val` ranges, and allow subsequent ranges) so `driver.c` prints `W12_SED_PASS 3 6 2`."
        )
        gold_ans = f"```c\n{gold_c}```"
        neg_ans = f"```c\n{buggy_c}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_bugfix_c_gnused", "operator": "native_oss_bugfix_c",
            "language": "c", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave39_native_bugfix", "language": "c", "bug_file": "sed_engine.c",
                "workspace_files": {"sed_engine.h": hdr_h, "sed_engine.c": buggy_c, "driver.c": driver_c},
                "run_config": {"c_sources": ["driver.c", "sed_engine.c"], "cflags": ["-std=c11", "-O1", "-I."], "timeout_s": 10},
                "pass_marker": "W12_SED_PASS", "expected_stdout": "W12_SED_PASS 3 6 2",
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave39_native_bugfix",
            "language": "c", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 07/11] train BugfixC {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12D-08 (train, Python, GPL-3.0, wave39_native_bugfix): ansible/ansible — Live python3 bugfix
    # -------------------------------------------------------------------------
    slug = "ansible/ansible"
    with sparse_clone_copyleft_repo(
        slug, "GPL-3.0", exts=(".py",), preferred_prefixes=("lib/ansible/inventory/", "lib/ansible/vars/"),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        buggy_py = r'''"""Inventory group hierarchy resolver with depth-ordered variable precedence."""

def resolve_host_vars(groups: dict[str, dict], host: str, host_vars: dict[str, object]) -> dict[str, object]:
    """Resolve effective vars for `host`.
    Precedence (lowest -> highest): shallow ancestor groups -> deeper child groups
    (lexicographic tie-break at equal depth) -> `host_vars`.
    Must detect group cycles and raise ValueError.
    """
    # Incomplete baseline: only inspects direct parent groups and ignores transitive ancestors/cycles
    merged: dict[str, object] = {}
    for gname, gdata in sorted(groups.items()):
        if host in gdata.get("hosts", []):
            merged.update(gdata.get("vars", {}))
    merged.update(host_vars)
    return merged
'''
        gold_py = r'''"""Inventory group hierarchy resolver with depth-ordered variable precedence."""

def resolve_host_vars(groups: dict[str, dict], host: str, host_vars: dict[str, object]) -> dict[str, object]:
    """Resolve effective vars for `host`.
    Precedence (lowest -> highest): shallow ancestor groups -> deeper child groups
    (lexicographic tie-break at equal depth) -> `host_vars`.
    Must detect group cycles and raise ValueError.
    """
    # 1. Cycle check across entire group graph
    state: dict[str, int] = {}

    def dfs_cycle(g: str) -> None:
        st = state.get(g, 0)
        if st == 1:
            raise ValueError(f"Cycle detected involving group {g}")
        if st == 2:
            return
        state[g] = 1
        for child in groups.get(g, {}).get("children", []):
            dfs_cycle(child)
        state[g] = 2

    for gname in sorted(groups):
        dfs_cycle(gname)

    # 2. Compute depth of every group (root=0, child = max(parent_depth)+1)
    parents: dict[str, list[str]] = {g: [] for g in groups}
    for g, gdata in groups.items():
        for ch in gdata.get("children", []):
            parents.setdefault(ch, []).append(g)

    depth_memo: dict[str, int] = {}

    def get_depth(g: str) -> int:
        if g in depth_memo:
            return depth_memo[g]
        ps = parents.get(g, [])
        d = 0 if not ps else 1 + max(get_depth(p) for p in ps)
        depth_memo[g] = d
        return d

    # 3. Collect all groups owning `host` directly or via child groups
    active: set[str] = set()
    stack = [g for g, gd in groups.items() if host in gd.get("hosts", [])]
    while stack:
        cur = stack.pop()
        if cur in active:
            continue
        active.add(cur)
        for p in parents.get(cur, []):
            stack.append(p)

    # 4. Merge in ascending (depth, group_name) order, then host_vars
    merged: dict[str, object] = {}
    for g in sorted(active, key=lambda name: (get_depth(name), name)):
        merged.update(groups.get(g, {}).get("vars", {}))
    merged.update(host_vars)
    return merged
'''
        driver_py = r'''import json
from inv_vars import resolve_host_vars

groups = {
    "all": {"children": ["prod"], "hosts": [], "vars": {"port": 80, "env": "base", "retries": 2}},
    "prod": {"children": ["web"], "hosts": [], "vars": {"env": "prod", "port": 443}},
    "web": {"children": [], "hosts": ["web01"], "vars": {"port": 8443, "role": "frontend"}},
}
res = resolve_host_vars(groups, "web01", {"retries": 5})
assert res == {"port": 8443, "env": "prod", "retries": 5, "role": "frontend"}, f"Unexpected: {res}"

cyc = {
    "a": {"children": ["b"], "hosts": [], "vars": {}},
    "b": {"children": ["a"], "hosts": ["h1"], "vars": {}},
}
raised = False
try:
    resolve_host_vars(cyc, "h1", {})
except ValueError:
    raised = True
assert raised, "Expected ValueError on group cycle"
print("W12_ANSIBLE_PASS " + json.dumps(res, sort_keys=True))
'''
        tid = f"s12-w12-t12d-08-bugfix-py-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are an expert Python engineer. Return ONLY the complete repaired `inv_vars.py` inside a single ```python ... ``` code block."
        usr_p = (
            f"Repair `inv_vars.py` grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```python\n{up_txt[:600]}\n```\n\n"
            f"### `inv_vars.py` (current)\n```python\n{buggy_py}```\n\n"
            f"### `driver.py`\n```python\n{driver_py}```\n\n"
            "Fix `resolve_host_vars` to detect cycles in `children` (raising `ValueError`), inherit all ancestor groups of `host`, and merge vars from shallowest ancestor to deepest child group (tie-breaking lexicographically) before applying `host_vars`."
        )
        gold_ans = f"```python\n{gold_py}```"
        neg_ans = f"```python\n{buggy_py}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_bugfix_py_ansible", "operator": "native_oss_bugfix_py",
            "language": "python", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave39_native_bugfix", "language": "python", "bug_file": "inv_vars.py",
                "workspace_files": {"inv_vars.py": buggy_py, "driver.py": driver_py},
                "run_config": {"entry": "driver.py", "timeout_s": 10},
                "pass_marker": "W12_ANSIBLE_PASS",
                "expected_stdout": 'W12_ANSIBLE_PASS {"env": "prod", "port": 8443, "retries": 5, "role": "frontend"}',
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "train",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave39_native_bugfix",
            "language": "python", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 08/11] train BugfixPy{tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12D-10 (dev, OCaml, LGPL-2.1): ocaml-batteries-team/batteries-included — Live `ocaml` stateful exec
    # -------------------------------------------------------------------------
    slug = "ocaml-batteries-team/batteries-included"
    with sparse_clone_copyleft_repo(
        slug, "LGPL-2.1", exts=(".ml", ".mli"), preferred_prefixes=("src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=800)
        up_key, up_txt = next(iter(up.items()))
        driver_ml = r"""(* Persistent functional deque & prefix-fold inspired by OCaml Batteries *)
type 'a deque = { front : 'a list; back : 'a list }

let empty = { front = []; back = [] }
let push_front x d = { d with front = x :: d.front }
let push_back x d = { d with back = x :: d.back }

let pop_front d =
  match d.front with
  | x :: xs -> Some (x, { d with front = xs })
  | [] -> (
      match List.rev d.back with
      | [] -> None
      | x :: xs -> Some (x, { front = xs; back = [] }))

let to_list d = d.front @ List.rev d.back

let () =
  let d =
    empty |> push_back 10 |> push_back 20 |> push_front 5 |> push_back 30
  in
  let popped1, d1 =
    match pop_front d with Some (v, r) -> (v, r) | None -> (-1, empty)
  in
  let d2 = d1 |> push_front 15 |> push_back 40 in
  let popped2, d3 =
    match pop_front d2 with Some (v, r) -> (v, r) | None -> (-1, empty)
  in
  let rem = to_list d3 in
  let total = List.fold_left ( + ) 0 rem in
  let weighted =
    snd
      (List.fold_left
         (fun (i, acc) v -> (i + 1, acc + (i * v)))
         (1, 0) rem)
  in
  Printf.printf
    "{\"pop1\":%d,\"pop2\":%d,\"len\":%d,\"sum\":%d,\"weighted\":%d}\n"
    popped1 popped2 (List.length rem) total weighted
"""
        run_cfg = {"mode": "ocaml", "entry": "deque_fold.ml", "timeout_s": 8}
        ws = {"deque_fold.ml": driver_ml}
        res = run_native_workspace("ocaml", ws, run_cfg)
        assert res["returncode"] == 0, f"ocaml failed: {res}"
        expected = json.loads(res["stdout"].strip())
        gold_json = json.dumps(expected, separators=(",", ":"))
        gold_ans = f"```json\n{gold_json}\n```"
        neg_ans = f"```json\n{json.dumps(_mutate_json(expected), separators=(',', ':'))}\n```"
        tid = f"s12-w12-t12d-10-exec-ocaml-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an exact mental execution engine for OCaml. "
            "Trace persistent record updates, list reversals, pattern matching, and `List.fold_left` carefully, "
            "and return ONLY the exact JSON object inside a single ```json ... ``` block."
        )
        usr_p = (
            f"Execute the following OCaml program grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n\n"
            f"### Upstream Reference `{up_key}`\n```ocaml\n{up_txt[:650]}\n```\n\n"
            f"### `deque_fold.ml`\n```ocaml\n{driver_ml}```\n\n"
            "### Exact Native Invocation\n`ocaml -w -a deque_fold.ml`\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_exec_ocaml_batteries", "operator": "native_oss_exec_ocaml",
            "language": "ocaml", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {"kind": "wave31_exec_json", "language": "ocaml", "expectedOutput": expected, "float_tol": 1e-9},
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "dev",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_exec_json",
            "language": "ocaml", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 10/11] dev   OCaml   {tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 12D-11 (dev, Erlang, MPL-2.0, wave31_native_bugfix): rabbitmq/rabbitmq-server — Live erlc+escript bugfix
    # -------------------------------------------------------------------------
    slug = "rabbitmq/rabbitmq-server"
    with sparse_clone_copyleft_repo(
        slug, "MPL-2.0", exts=(".erl",), preferred_prefixes=("deps/rabbit/src/",),
        min_files=2, max_files=3, out_dir=out_dir, used_repos=used_repos,
    ) as (collected, prov):
        up = _upstream_text_map(collected, max_files=1, max_chars=750)
        up_key, up_txt = next(iter(up.items()))
        buggy_erl = r"""-module(amqp_topic).
-export([match_topic/2, route/2]).

%% AMQP 0-9-1 topic exchange matcher:
%% '*' matches exactly one dot-separated word; '#' matches zero or more words.
%% Incomplete baseline: only checks exact equality.
match_topic(Pattern, RoutingKey) ->
    Pattern =:= RoutingKey.

route(Bindings, RoutingKey) ->
    lists:sort([Q || {Pat, Q} <- Bindings, match_topic(Pat, RoutingKey)]).
"""
        gold_erl = r"""-module(amqp_topic).
-export([match_topic/2, route/2]).

match_topic(Pattern, RoutingKey) ->
    PWords = string:split(Pattern, ".", all),
    KWords = string:split(RoutingKey, ".", all),
    match_words(PWords, KWords).

match_words([], []) ->
    true;
match_words(["#" | Ps], Ks) ->
    match_words(Ps, Ks) orelse (Ks =/= [] andalso match_words(["#" | Ps], tl(Ks)));
match_words(["*" | Ps], [_ | Ks]) ->
    match_words(Ps, Ks);
match_words([P | Ps], [K | Ks]) when P =:= K ->
    match_words(Ps, Ks);
match_words(_, _) ->
    false.

route(Bindings, RoutingKey) ->
    lists:usort([Q || {Pat, Q} <- Bindings, match_topic(Pat, RoutingKey)]).
"""
        test_escript = r"""#!/usr/bin/env escript
main(_) ->
    true  = amqp_topic:match_topic("kern.*", "kern.crit"),
    false = amqp_topic:match_topic("kern.*", "kern.crit.disk"),
    true  = amqp_topic:match_topic("kern.#", "kern"),
    true  = amqp_topic:match_topic("kern.#", "kern.crit.disk"),
    true  = amqp_topic:match_topic("#.error", "app.db.error"),
    true  = amqp_topic:match_topic("#.error", "error"),
    false = amqp_topic:match_topic("*.orange.*", "quick.orange.male.rabbit"),
    true  = amqp_topic:match_topic("*.orange.*", "quick.orange.rabbit"),
    Bindings = [
        {"kern.*", q_kern_one},
        {"kern.#", q_kern_all},
        {"#.crit", q_crit},
        {"kern.#", q_kern_all}
    ],
    [q_crit, q_kern_all, q_kern_one] = amqp_topic:route(Bindings, "kern.crit"),
    [q_kern_all] = amqp_topic:route(Bindings, "kern"),
    io:format("WAVE31_PASS~n").
"""
        tid = f"s12-w12-t12d-11-bugfix-erl-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are an expert Erlang engineer. Return ONLY the complete repaired `amqp_topic.erl` inside a single ```erlang ... ``` code block."
        usr_p = (
            f"Repair the AMQP topic-exchange matcher in `amqp_topic.erl` grounded in real copyleft OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```erlang\n{up_txt[:600]}\n```\n\n"
            f"### `amqp_topic.erl` (current)\n```erlang\n{buggy_erl}```\n\n"
            f"### `run_tests.escript`\n```erlang\n{test_escript}```\n\n"
            "Fix `match_topic/2` (implementing AMQP `*` single-word and `#` zero-or-more-word wildcards) and `route/2` (deduplicated sorted queue list) so `run_tests.escript` prints `WAVE31_PASS`."
        )
        gold_ans = f"```erlang\n{gold_erl}```"
        neg_ans = f"```erlang\n{buggy_erl}```"
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK12D_NAME,
            "subtrack": "copyleft_native_bugfix_erlang_rabbitmq", "operator": "native_oss_bugfix_erlang",
            "language": "erlang", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "erlang", "bug_file": "amqp_topic.erl",
                "workspace_files": {"amqp_topic.erl": buggy_erl, "run_tests.escript": test_escript},
                "run_config": {"compile_erls": ["amqp_topic.erl"], "entry": "run_tests.escript", "timeout_s": 10},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "12D-single", "subtrack": row["subtrack"], "split": "dev",
            "env_type": "dispatch_unified_verifier", "verifier_kind": "wave31_native_bugfix",
            "language": "erlang", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"], "temp_clone_mib": prov["temp_clone_mib"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [12D 11/11] dev   BugfixEr{tid:46s} lic={prov['license']:8s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    assert len(single_train) == 8 and len(single_dev) == 3, f"Track 12D split mismatch: {len(single_train)}/{len(single_dev)}"
    return single_train, single_dev, verif_log
