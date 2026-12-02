#!/usr/bin/env python3
"""Wave 40 Track B (`wave40-hard-paradigms-scale`): Real-OSS Hard Bottleneck Paradigms
across 7 paradigms & 22 strictly disjoint permissive OSS repositories:

  1. SWI-Prolog (`prolog`) — unification, backtracking, DCGs, LSP edits, build utils, Brachylog tokenizer
     * Train: fnogatz/xsd2json (MIT), jamesnvc/lsp_server (BSD-2-Clause), evoldoers/biomake (BSD-3-Clause)
     * Eval:  JCumin/Brachylog (MIT)
  2. Forth (`forth`) — stack manipulation, string stacks, PRNG/bounds, interpretive semantics
     * Train: uho/stringstack (MIT), bshepherdson/fcc (Apache-2.0)
     * Eval:  uho/interpretive (MIT)
  3. OCaml (`ocaml`) — algebraic types, pattern matching, lambda-calculus evaluator, VDOM, functional iterators
     * Train: rossberg/1ml (Apache-2.0), LexiFi/ocaml-vdom (MIT)
     * Eval:  c-cube/iter (BSD-2-Clause)
  4. Erlang (`erlang`) — CLI option parsing, binary bit-syntax templates, Joe Armstrong's UBF(a) binary VM
     * Train: jcomellas/getopt (BSD-3-Clause), soranoba/bbmustache (MIT)
     * Eval:  ubf/ubf (MIT)
  5. Verilog RTL (`verilog`) — multi-cycle SPI/UART/QSPI FSMs & serial pipelines (`iverilog`/`vvp`)
     * Train: nandland/spi-slave (MIT), hell03end/verilog-uart (MIT)
     * Eval:  sergachev/spi_mem_programmer (MIT)
  6. Hard multi-stage `jq` (`jq`) — PEG grammar parsing, JSON Schema validation, utility transforms
     * Train: A4-Tacks/peg.jq (MIT), yne/schema.jq (BSD-2-Clause)
     * Eval:  cheap-glitch/jq-extra-utils (ISC)
  7. Multi-join SQLite (`sqlite`) — TPC-H 8-table schema, yt-fts relational schema + triggers, Sakila schema
     * Train: lovasoa/TPCH-sqlite (MIT), NotJoeMartinez/yt-fts (Unlicense)
     * Eval:  siara-cc/sakila_sqlite3 (BSD-2-Clause)

Target: 68 train / 19 eval = 87 rows across 22 strictly disjoint permissive OSS repos,
combining `wave40_exec_json` and `wave40_native_bugfix` (full_file + json_patch),
with 100% real native runtime trace coverage at harvest time.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from wave40_v2_effects_chaos_hard import (
    build_track_b_bugfix_row,
    build_track_b_exec_row,
    ensure_oss_repo,
    read_repo_file,
)


def _run_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if spec["kind"] == "exec":
        return build_track_b_exec_row(**spec["kwargs"])
    return build_track_b_bugfix_row(**spec["kwargs"])


# ---------------------------------------------------------------------------
# 1. SWI-Prolog (`prolog`): 3 train repos + 1 eval repo -> 12 train / 3 eval
# ---------------------------------------------------------------------------

def _prolog_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: fnogatz/xsd2json (MIT) ---
    r1 = "fnogatz/xsd2json"
    _, m1 = ensure_oss_repo("track_b", r1)
    helpers_pl = read_repo_file("track_b", r1, "lib-pl/helpers.pl")

    for idx, (lst_expr, store_expr, key_expr, label) in enumerate([
        ("['alpha', '-', 'beta', '-', '42']", "[a=1, b=2, c=3]", "b", "string_concat/2 and lookup/4 extraction"),
        ("['x', '', 'y', 'z']", "[k1=10, k2=20, k3=30]", "k3", "empty middle concat and tail lookup/4"),
        ("['prolog', '_', 'dcg', '_', 'trace']", "[mode=strict, depth=4, cut=true]", "mode", "multi-token concat and head lookup/4"),
    ], 1):
        drv = f"""\
:- use_module(helpers).
:- use_module(library(http/json)).

run_case(Out) :-
    helpers:string_concat({lst_expr}, Joined),
    helpers:lookup({key_expr}, {store_expr}, Val, Rest),
    length(Rest, RestLen),
    Out = json([joined=Joined, found=Val, rest_len=RestLen]).

main :-
    run_case(Out),
    json_write_dict(current_output, Out, [width(0)]),
    nl.
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-pl-0{idx}",
                "split": "train",
                "language": "prolog",
                "repo": r1,
                "repo_meta": m1,
                "title": f"SWI-Prolog xsd2json helpers.pl {label}",
                "workspace_files": {"helpers.pl": helpers_pl, "driver.pl": drv},
                "run_config": {"entry": "driver.pl", "goal": "main"},
            },
        })

    drv_pl_bf1 = """\
:- use_module(helpers).

main :-
    helpers:string_concat(['a', 'b', 'c'], S),
    S == "abc",
    helpers:lookup(k2, [k1=10, k2=25, k3=30], Val, Rest),
    Val == 25,
    length(Rest, 2),
    writeln('WAVE40_PASS').
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-pl-04",
            "split": "train",
            "language": "prolog",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix SWI-Prolog xsd2json string_concat/2 concatenation order",
            "bug_description": "string_concat/2 reverses the first two elements when folding lists of strings.",
            "gold_workspace_files": {"helpers.pl": helpers_pl, "driver.pl": drv_pl_bf1},
            "bug_file": "helpers.pl",
            "bug_old": "string_concat(A,B,Temp),",
            "bug_new": "string_concat(B,A,Temp),",
            "run_config": {"entry": "driver.pl", "goal": "main"},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: jamesnvc/lsp_server (BSD-2-Clause) ---
    r2 = "jamesnvc/lsp_server"
    _, m2 = ensure_oss_repo("track_b", r2)
    lsp_changes_pl = read_repo_file("track_b", r2, "prolog/lsp_changes.pl")

    for idx, (init_txt, edits_pl, label) in enumerate([
        (
            "hello world\\nsecond line\\n",
            "[_{range: _{start: _{line: 0, character: 6}, end: _{line: 0, character: 11}}, rangeLength: 5, text: \"prolog\"}]",
            "single-line incremental replacement",
        ),
        (
            "alpha\\nbeta\\ngamma\\n",
            "[_{range: _{start: _{line: 1, character: 0}, end: _{line: 1, character: 4}}, rangeLength: 4, text: \"BETA_2\"}, _{range: _{start: _{line: 2, character: 5}, end: _{line: 2, character: 5}}, rangeLength: 0, text: \"!\"}]",
            "multi-edit incremental buffer updates",
        ),
        (
            "foo(X) :- bar(X).\\n",
            "[_{text: \"baz(Y) :- qux(Y).\\n\"}]",
            "full-document sync replacement",
        ),
    ], 5):
        drv = f"""\
:- use_module(lsp_changes).
:- use_module(library(http/json)).

run_edits(Result) :-
    open('doc.pl', write, S),
    write(S, "{init_txt}"),
    close(S),
    lsp_changes:handle_doc_changes('doc.pl', {edits_pl}),
    lsp_changes:doc_text('doc.pl', Codes),
    string_codes(Final, Codes),
    length(Codes, Len),
    Result = json([text=Final, code_len=Len]).

main :-
    run_edits(Res),
    json_write_dict(current_output, Res, [width(0)]),
    nl.
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-pl-0{idx}",
                "split": "train",
                "language": "prolog",
                "repo": r2,
                "repo_meta": m2,
                "title": f"SWI-Prolog lsp_server lsp_changes.pl {label}",
                "workspace_files": {"lsp_changes.pl": lsp_changes_pl, "driver.pl": drv},
                "run_config": {"entry": "driver.pl", "goal": "main"},
            },
        })

    drv_pl_bf2 = """\
:- use_module(lsp_changes).

main :-
    open('buf.pl', write, S),
    write(S, "line0\\nline1\\nline2\\n"),
    close(S),
    lsp_changes:handle_doc_changes('buf.pl', [
        _{range: _{start: _{line: 1, character: 4}, end: _{line: 1, character: 5}},
          rangeLength: 1, text: "ONE"}
    ]),
    lsp_changes:doc_text('buf.pl', Codes),
    string_codes(Str, Codes),
    Str == "line0\\nlineONE\\nline2\\n",
    writeln('WAVE40_PASS').
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-pl-08",
            "split": "train",
            "language": "prolog",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix SWI-Prolog lsp_server DCG skip/1 counter decrement",
            "bug_description": "skip/1 fails to consume the exact replacement length in lsp_changes.pl.",
            "gold_workspace_files": {"lsp_changes.pl": lsp_changes_pl, "driver.pl": drv_pl_bf2},
            "bug_file": "lsp_changes.pl",
            "bug_old": "skip(N) --> [_], { succ(N0, N) }, skip(N0).",
            "bug_new": "skip(N) --> [_, _], { succ(N0, N) }, skip(N0).",
            "run_config": {"entry": "driver.pl", "goal": "main"},
            "repair_mode": "full_file",
        },
    })

    # --- Train 3: evoldoers/biomake (BSD-3-Clause) ---
    r3 = "evoldoers/biomake"
    _, m3 = ensure_oss_repo("track_b", r3)
    utils_pl = read_repo_file("track_b", r3, "prolog/biomake/utils.pl")

    for idx, (query_body, label) in enumerate([
        (
            "utils:concat_string_list(['src', 'core', 'main'], Joined, '/'), "
            "utils:split_spaces('  alpha   beta  gamma ', Toks), "
            "length(Toks, Count), "
            "Res = json([joined=Joined, tokens=Toks, count=Count])",
            "concat_string_list/3 and split_spaces/2",
        ),
        (
            "utils:slice(2, 4, [a, b, c, d, e], Sub), "
            "utils:nth_element(3, [x, y, z, w], Third), "
            "utils:last_element([10, 20, 30], Last), "
            "Res = json([slice=Sub, third=Third, last=Last])",
            "slice/4, nth_element/3, and last_element/2",
        ),
        (
            "utils:concat_string_list(['build', 'out', 'app'], Joined, '-'), "
            "utils:file_directory_slash('src/core', WithSlash), "
            "Res = json([joined=Joined, dir=WithSlash])",
            "concat_string_list/3 and file_directory_slash/2",
        ),
    ], 9):
        drv = f"""\
:- use_module(utils).
:- use_module(library(http/json)).

run_case(Res) :-
    {query_body}.

main :-
    run_case(Res),
    json_write_dict(current_output, Res, [width(0)]),
    nl.
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-pl-{idx:02d}",
                "split": "train",
                "language": "prolog",
                "repo": r3,
                "repo_meta": m3,
                "title": f"SWI-Prolog biomake utils.pl {label}",
                "workspace_files": {"utils.pl": utils_pl, "driver.pl": drv},
                "run_config": {"entry": "driver.pl", "goal": "main"},
            },
        })

    drv_pl_bf3 = """\
:- use_module(utils).

main :-
    utils:slice(2, 4, [a, b, c, d, e], Sub),
    Sub == [b, c, d],
    utils:nth_element(2, [p, q, r], Second),
    Second == q,
    writeln('WAVE40_PASS').
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-pl-12",
            "split": "train",
            "language": "prolog",
            "repo": r3,
            "repo_meta": m3,
            "title": "Fix SWI-Prolog biomake slice/4 inclusive end bound",
            "bug_description": "slice/4 stops one element early due to off-by-one condition E > 1 instead of E > 0.",
            "gold_workspace_files": {"utils.pl": utils_pl, "driver.pl": drv_pl_bf3},
            "bug_file": "utils.pl",
            "bug_old": "slice(1,E,[L|Ls],[L|Rs]) :- E > 0, En is E - 1, slice(1,En,Ls,Rs).",
            "bug_new": "slice(1,E,[L|Ls],[L|Rs]) :- E > 1, En is E - 1, slice(1,En,Ls,Rs).",
            "run_config": {"entry": "driver.pl", "goal": "main"},
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: JCumin/Brachylog (MIT, pure SWI-Prolog!) ---
    re1 = "JCumin/Brachylog"
    _, me1 = ensure_oss_repo("track_b", re1)
    br_tok_pl = read_repo_file("track_b", re1, "src/tokenize.pl")
    br_sym_pl = read_repo_file("track_b", re1, "src/symbols.pl")

    for idx, (src_chars, label) in enumerate([
        ("['+', '1', '2', ' ', 'A']", "predicate + integer + variable tokenization"),
        ("['\"', 'h', 'i', '\"', ' ', 'B', ',', ' ', '3']", "string literal + variable + control + number"),
    ], 1):
        drv = f"""\
:- use_module(tokenize).
:- use_module(library(http/json)).

run_case(Res) :-
    tokenize:tokenize({src_chars}, Tokens),
    length(Tokens, Count),
    maplist(term_string, Tokens, Strs),
    Res = json([count=Count, tokens=Strs]).

main :-
    run_case(Res),
    json_write_dict(current_output, Res, [width(0)]),
    nl.
"""
        specs.append({
            "kind": "exec",
            "split": "eval",
            "kwargs": {
                "task_id": f"w40-b-pl-ev0{idx}",
                "split": "eval",
                "language": "prolog",
                "repo": re1,
                "repo_meta": me1,
                "title": f"SWI-Prolog JCumin/Brachylog tokenize.pl {label}",
                "workspace_files": {"symbols.pl": br_sym_pl, "tokenize.pl": br_tok_pl, "driver.pl": drv},
                "run_config": {"entry": "driver.pl", "goal": "main"},
            },
        })

    drv_pl_bfev = """\
:- use_module(tokenize).

main :-
    tokenize:tokenize([' ', 'A', ' ', 'B'], Tokens),
    length(Tokens, 2),
    writeln('WAVE40_PASS').
"""
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-pl-ev03",
            "split": "eval",
            "language": "prolog",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix SWI-Prolog Brachylog tokenize/2 whitespace skipping clause",
            "bug_description": "tokenize/2 discards the rest of the input upon seeing a space character instead of continuing.",
            "gold_workspace_files": {"symbols.pl": br_sym_pl, "tokenize.pl": br_tok_pl, "driver.pl": drv_pl_bfev},
            "bug_file": "tokenize.pl",
            "bug_old": "tokenize([' '|T], T2) :-\n    tokenize(T, T2).",
            "bug_new": "tokenize([' '|_T], []).",
            "run_config": {"entry": "driver.pl", "goal": "main"},
            "repair_mode": "json_patch",
        },
    })

    return specs


# ---------------------------------------------------------------------------
# 2. Forth (`forth`): 2 train repos + 1 eval repo -> 10 train / 3 eval
# ---------------------------------------------------------------------------

def _forth_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: uho/stringstack (MIT) ---
    r1 = "uho/stringstack"
    _, m1 = ensure_oss_repo("track_b", r1)
    ss_fs = read_repo_file("track_b", r1, "stringstack.fs")

    for idx, (body_fs, label) in enumerate([
        (
            'S" hello" "push  S"  forth" "push  "join  "count\n'
            '  CR ." {" q ." result" q ." :" q TYPE q ." ," q ." depth" q ." :" "depth 0 .R ." }" CR',
            "push and join on string stack",
        ),
        (
            'S" alpha" "push  S" beta" "push  S" gamma" "push  "swap  "drop  "count\n'
            '  CR ." {" q ." top" q ." :" q TYPE q ." ," q ." depth" q ." :" "depth 0 .R ." }" CR',
            "string stack swap and drop",
        ),
        (
            'S" stack" "push  "dup  "join  "count\n'
            '  CR ." {" q ." doubled" q ." :" q TYPE q ." ," q ." len" q ." :" "length 0 .R ." }" CR',
            "string stack dup and self-join",
        ),
        (
            'S" one" "push  S" two" "push  "over  "join  "join  "count\n'
            '  CR ." {" q ." chained" q ." :" q TYPE q ." ," q ." depth" q ." :" "depth 0 .R ." }" CR',
            "string stack over + double join",
        ),
    ], 1):
        drv = f"""\
include stringstack.fs
: q 34 EMIT ;
: run-case
  {body_fs} ;
run-case
bye
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-fs-0{idx}",
                "split": "train",
                "language": "forth",
                "repo": r1,
                "repo_meta": m1,
                "title": f"Forth uho/stringstack {label}",
                "workspace_files": {"stringstack.fs": ss_fs, "driver.fs": drv},
                "run_config": {"entry": "driver.fs"},
            },
        })

    drv_fs_bf1 = """\
include stringstack.fs
: verify-ss
  S" ab" "push  S" cd" "push  "join
  "count S" cdab" COMPARE 0= IF
    CR ." WAVE40_PASS" CR
  ELSE
    CR ." FAIL" CR 1 (bye)
  THEN ;
verify-ss
bye
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-fs-05",
            "split": "train",
            "language": "forth",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix Forth uho/stringstack length word pointer arithmetic",
            "bug_description": "length ( a-addr1 -- a-addr2 u ) returns wrong character count from counted string header.",
            "gold_workspace_files": {"stringstack.fs": ss_fs, "driver.fs": drv_fs_bf1},
            "bug_file": "stringstack.fs",
            "bug_old": ": length ( a-addr1 -- a-addr2 u )  DUP CELL+ SWAP @ ;",
            "bug_new": ": length ( a-addr1 -- a-addr2 u )  DUP CELL+ SWAP @ 1+ ;",
            "run_config": {"entry": "driver.fs"},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: jamesbowman/j1 (BSD-3-Clause, J1 Forth CPU ALU/stack opcode assembler) ---
    r2 = "jamesbowman/j1"
    _, m2 = ensure_oss_repo("track_b", r2)
    j1_base = read_repo_file("track_b", r2, "toolchain/basewords.fs")
    h_helper = (
        ": h#\n"
        "    base @ >r 16 base !\n"
        "    0. bl parse >number throw 2drop postpone literal\n"
        "    r> base ! ; immediate\n"
        "variable last-op  variable op-cnt  0 op-cnt !\n"
        ": tw, last-op ! 1 op-cnt +! ;\n"
        "wordlist constant target-wl\n"
        ": :: get-current >r target-wl set-current : r> set-current ;\n"
    )

    for idx, (word_expr, label) in enumerate([
        ('T+N d-1 RET', "J1 ALU T+N with stack pop d-1 and RET"),
        ('N T->N d+1', "J1 ALU N with T->N push d+1"),
        ('T^N T->R r+1 d-1', "J1 ALU bitwise XOR with return-stack push"),
    ], 6):
        drv = f"""\
{h_helper}include basewords.fs
: q 34 EMIT ;
: encode-op ( -- n )
  {word_expr} ;
: run-case
  encode-op
  CR ." {{" q ." opcode" q ." :" dup 0 .R ." ," q ." ret" q ." :" dup 128 and 0<> if 1 else 0 then 0 .R ." }}" CR drop ;
run-case
bye
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-fs-0{idx}",
                "split": "train",
                "language": "forth",
                "repo": r2,
                "repo_meta": m2,
                "title": f"Forth jamesbowman/j1 basewords.fs {label}",
                "workspace_files": {"basewords.fs": j1_base, "driver.fs": drv},
                "run_config": {"entry": "driver.fs"},
            },
        })

    drv_fs_bf2 = f"""\
{h_helper}include basewords.fs
: verify-j1-add
  T+N d-1 RET
  643 = IF ." WAVE40_PASS" CR ELSE ." FAIL" CR 1 (bye) THEN ;
verify-j1-add
bye
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-fs-09",
            "split": "train",
            "language": "forth",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix Forth jamesbowman/j1 RET bitmask in basewords.fs",
            "bug_description": "RET ORs the wrong control bit instead of h# 0080.",
            "gold_workspace_files": {"basewords.fs": j1_base, "driver.fs": drv_fs_bf2},
            "bug_file": "basewords.fs",
            "bug_old": ": RET       h# 0080 or ;",
            "bug_new": ": RET       h# 0040 or ;",
            "run_config": {"entry": "driver.fs"},
            "repair_mode": "full_file",
        },
    })

    drv_fs_bf3 = f"""\
{h_helper}include basewords.fs
: verify-j1-xor
  T^N T->N
  1296 = IF ." WAVE40_PASS" CR ELSE ." FAIL" CR 1 (bye) THEN ;
verify-j1-xor
bye
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-fs-10",
            "split": "train",
            "language": "forth",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix Forth jamesbowman/j1 T^N ALU selector in basewords.fs",
            "bug_description": "T^N emits h# 0400 (OR) instead of h# 0500 (XOR).",
            "gold_workspace_files": {"basewords.fs": j1_base, "driver.fs": drv_fs_bf3},
            "bug_file": "basewords.fs",
            "bug_old": ": T^N       h# 0500 ;",
            "bug_new": ": T^N       h# 0400 ;",
            "run_config": {"entry": "driver.fs"},
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: uho/interpretive (MIT) ---
    re1 = "uho/interpretive"
    _, me1 = ensure_oss_repo("track_b", re1)
    interp_fs = read_repo_file("track_b", re1, "interpretive.fs")

    for idx, (init_v, inc_v, mul_v, label) in enumerate([
        (10, 5, 3, "interpretive Val -> and compiled ->"),
        (42, 8, 2, "compiled assignment and accumulation"),
    ], 1):
        drv = f"""\
include interpretive.fs
: q 34 EMIT ;
: Val ( x -- ) CREATE , DOES> @ ;
: -> ( <name> -- ) ' >BODY POSTPONE LITERAL POSTPONE ! ; IMMEDIATE
interpretive{{
  : -> ( x <name> -- ) ' >BODY ! ;
}}interpretive

{init_v} Val counter
: bump-counter ( n -- ) counter + -> counter ;
: run-case
  {inc_v} bump-counter
  counter {mul_v} * -> counter
  CR ." {{" q ." counter" q ." :" counter 0 .R ." }}" CR ;
run-case
bye
"""
        specs.append({
            "kind": "exec",
            "split": "eval",
            "kwargs": {
                "task_id": f"w40-b-fs-ev0{idx}",
                "split": "eval",
                "language": "forth",
                "repo": re1,
                "repo_meta": me1,
                "title": f"Forth uho/interpretive {label}",
                "workspace_files": {"interpretive.fs": interp_fs, "driver.fs": drv},
                "run_config": {"entry": "driver.fs"},
            },
        })

    drv_fs_bfev = """\
include interpretive.fs
: Val ( x -- ) CREATE , DOES> @ ;
: -> ( <name> -- ) ' >BODY POSTPONE LITERAL POSTPONE ! ; IMMEDIATE
interpretive{
  : -> ( x <name> -- ) ' >BODY ! ;
}interpretive
7 Val x
99 -> x
: set-x 123 -> x ;
: verify-interp
  x 99 = IF
    set-x
    x 123 = IF CR ." WAVE40_PASS" CR EXIT THEN
  THEN
  CR ." FAIL" CR 1 (bye) ;
verify-interp
bye
"""
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-fs-ev03",
            "split": "eval",
            "language": "forth",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix Forth uho/interpretive interpretive? flag check",
            "bug_description": "interpretive? returns the wrong boolean for whether the interpretive wordlist is active.",
            "gold_workspace_files": {"interpretive.fs": interp_fs, "driver.fs": drv_fs_bfev},
            "bug_file": "interpretive.fs",
            "bug_old": ": interpretive? ( -- f )\n    GET-ORDER DUP IF  OVER interpretive-wordlist @ = >R SET-ORDER R>  THEN ;",
            "bug_new": ": interpretive? ( -- f )\n    GET-ORDER DUP IF  OVER interpretive-wordlist @ <> >R SET-ORDER R>  THEN ;",
            "run_config": {"entry": "driver.fs"},
            "repair_mode": "json_patch",
        },
    })

    return specs


# ---------------------------------------------------------------------------
# 3. OCaml (`ocaml`): 2 train repos + 1 eval repo -> 10 train / 3 eval
# ---------------------------------------------------------------------------

def _ocaml_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: rossberg/1ml (Apache-2.0) ---
    r1 = "rossberg/1ml"
    _, m1 = ensure_oss_repo("track_b", r1)
    prim_mli = read_repo_file("track_b", r1, "prim.mli")
    prim_ml = read_repo_file("track_b", r1, "prim.ml")
    lambda_ml = read_repo_file("track_b", r1, "lambda.ml")

    for idx, (expr_ml, label) in enumerate([
        (
            'let find_p nm = List.find (fun f -> f.Prim.name = nm) Prim.funs in\n'
            '  let add = find_p "Int.+" in\n'
            '  let e = Lambda.AppE (Lambda.LamE ("x", Lambda.AppE (Lambda.PrimE (Prim.FunV add), Lambda.TupE [Lambda.VarE "x"; Lambda.PrimE (Prim.IntV 15)])), Lambda.PrimE (Prim.IntV 27)) in\n'
            '  let v = eval_expr e in\n'
            '  Printf.printf "{\\"value\\":\\"%s\\"}\\n" (Lambda.string_of_value v)',
            "beta-reduction with Int.+ primitive",
        ),
        (
            'let find_p nm = List.find (fun f -> f.Prim.name = nm) Prim.funs in\n'
            '  let mul = find_p "Int.*" in\n'
            '  let e = Lambda.LetE (Lambda.TupE [Lambda.PrimE (Prim.IntV 6); Lambda.PrimE (Prim.IntV 7)], "p", Lambda.AppE (Lambda.PrimE (Prim.FunV mul), Lambda.TupE [Lambda.DotE (Lambda.VarE "p", 0); Lambda.DotE (Lambda.VarE "p", 1)])) in\n'
            '  let v = eval_expr e in\n'
            '  Printf.printf "{\\"value\\":\\"%s\\"}\\n" (Lambda.string_of_value v)',
            "let-bound tuple projection and Int.* multiplication",
        ),
        (
            'let find_p nm = List.find (fun f -> f.Prim.name = nm) Prim.funs in\n'
            '  let eq = find_p "==" in\n'
            '  let e = Lambda.IfE (Lambda.AppE (Lambda.PrimE (Prim.FunV eq), Lambda.TupE [Lambda.PrimE (Prim.IntV 4); Lambda.PrimE (Prim.IntV 4)]), Lambda.PrimE (Prim.TextV "matched"), Lambda.PrimE (Prim.TextV "missed")) in\n'
            '  let v = eval_expr e in\n'
            '  Printf.printf "{\\"branch\\":%s}\\n" (Lambda.string_of_value v)',
            "conditional evaluation with polymorphic equality",
        ),
        (
            'let find_p nm = List.find (fun f -> f.Prim.name = nm) Prim.funs in\n'
            '  let sub = find_p "Int.-" in\n'
            '  let add = find_p "Int.+" in\n'
            '  let eq = find_p "==" in\n'
            '  let sum_rec = Lambda.RecE ("f", Lambda.LamE ("n", Lambda.IfE (Lambda.AppE (Lambda.PrimE (Prim.FunV eq), Lambda.TupE [Lambda.VarE "n"; Lambda.PrimE (Prim.IntV 0)]), Lambda.PrimE (Prim.IntV 0), Lambda.AppE (Lambda.PrimE (Prim.FunV add), Lambda.TupE [Lambda.VarE "n"; Lambda.AppE (Lambda.VarE "f", Lambda.AppE (Lambda.PrimE (Prim.FunV sub), Lambda.TupE [Lambda.VarE "n"; Lambda.PrimE (Prim.IntV 1)]))])))) in\n'
            '  let v = eval_expr (Lambda.AppE (sum_rec, Lambda.PrimE (Prim.IntV 5))) in\n'
            '  Printf.printf "{\\"sum5\\":\\"%s\\"}\\n" (Lambda.string_of_value v)',
            "recursive fixpoint summation (RecE)",
        ),
    ], 1):
        drv = f"""\
let eval_expr e =
  Lambda.eval Lambda.Env.empty e

let eval_and_print _tag =
  {expr_ml}

let () = eval_and_print 0
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-ml-0{idx}",
                "split": "train",
                "language": "ocaml",
                "repo": r1,
                "repo_meta": m1,
                "title": f"OCaml rossberg/1ml lambda.ml {label}",
                "workspace_files": {"prim.mli": prim_mli, "prim.ml": prim_ml, "lambda.ml": lambda_ml, "driver.ml": drv},
                "run_config": {"compile_files": ["prim.mli", "prim.ml", "lambda.ml", "driver.ml"]},
            },
        })

    drv_ml_bf1 = """\
let eval_if b t f =
  let e = Lambda.IfE (Lambda.PrimE (Prim.BoolV b), Lambda.PrimE (Prim.IntV t), Lambda.PrimE (Prim.IntV f)) in
  Lambda.eval Lambda.Env.empty e

let check_if _tag =
  let v = eval_if true 10 20 in
  if Lambda.string_of_value v = "10" then print_endline "WAVE40_PASS"
  else exit 1

let () = check_if 0
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-ml-05",
            "split": "train",
            "language": "ocaml",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix OCaml rossberg/1ml IfE branch selection in lambda.ml",
            "bug_description": "IfE evaluates the else-branch when the condition is true and vice versa.",
            "gold_workspace_files": {"prim.mli": prim_mli, "prim.ml": prim_ml, "lambda.ml": lambda_ml, "driver.ml": drv_ml_bf1},
            "bug_file": "lambda.ml",
            "bug_old": "| PrimV(Prim.BoolV(b)) -> eval env (if b then e2 else e3)",
            "bug_new": "| PrimV(Prim.BoolV(b)) -> eval env (if b then e3 else e2)",
            "run_config": {"compile_files": ["prim.mli", "prim.ml", "lambda.ml", "driver.ml"]},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: LexiFi/ocaml-vdom (MIT) ---
    r2 = "LexiFi/ocaml-vdom"
    _, m2 = ensure_oss_repo("track_b", r2)
    vdom_ml = read_repo_file("track_b", r2, "lib/vdom.ml")

    for idx, (body_ml, label) in enumerate([
        (
            'let attrs = [Vdom.class_ "btn"; Vdom.attr "role" "button"; Vdom.disabled true] in\n'
            '  let node = Vdom.elt "button" ~a:attrs [Vdom.text "Save"] in\n'
            '  let tag = match node with Vdom.Element { tag; _ } -> tag | _ -> "" in\n'
            '  let n_attrs = match node with Vdom.Element { attributes; _ } -> List.length attributes | _ -> 0 in\n'
            '  Printf.printf "{\\"tag\\":\\"%s\\",\\"attrs\\":%d}\\n" tag n_attrs',
            "Vdom.elt construction and pattern matching",
        ),
        (
            'let mapped = Vdom.map (fun x -> x * 10) (Vdom.elt "ul" [Vdom.elt "li" [Vdom.text "a"]; Vdom.elt "li" [Vdom.text "b"]]) in\n'
            '  let cnt = match mapped with Vdom.Element { children; _ } -> List.length children | _ -> 0 in\n'
            '  Printf.printf "{\\"children\\":%d}\\n" cnt',
            "Vdom.map functor traversal over tree",
        ),
        (
            'let app = Vdom.simple_app ~init:5 ~view:(fun n -> Vdom.text (string_of_int n)) ~update:(fun s d -> s + d) () in\n'
            '  let (s0, _) = app.Vdom.init in\n'
            '  let (s1, _) = app.Vdom.update s0 7 in\n'
            '  let (s2, _) = app.Vdom.update s1 (-3) in\n'
            '  let txt = match app.Vdom.view s2 with Vdom.Text { txt; _ } -> txt | _ -> "" in\n'
            '  Printf.printf "{\\"state\\":%d,\\"view\\":\\"%s\\"}\\n" s2 txt',
            "Vdom.simple_app state transitions and view",
        ),
    ], 6):
        drv = f"""\
let run_case () =
  {body_ml}

let () = run_case ()
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-ml-0{idx}",
                "split": "train",
                "language": "ocaml",
                "repo": r2,
                "repo_meta": m2,
                "title": f"OCaml LexiFi/ocaml-vdom {label}",
                "workspace_files": {"vdom.ml": vdom_ml, "driver.ml": drv},
                "run_config": {"compile_files": ["vdom.ml", "driver.ml"]},
            },
        })

    drv_ml_bf2 = """\
let check_ret () =
  let (_, cmd) = Vdom.return ~c:[Vdom.Cmd.echo 1; Vdom.Cmd.echo 2] 42 in
  match cmd with
  | Vdom.Cmd.Batch [_; _] -> print_endline "WAVE40_PASS"
  | _ -> exit 1

let () = check_ret ()
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-ml-09",
            "split": "train",
            "language": "ocaml",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix OCaml LexiFi/ocaml-vdom Vdom.return tuple construction",
            "bug_description": "Vdom.return ignores the supplied command list instead of batching it.",
            "gold_workspace_files": {"vdom.ml": vdom_ml, "driver.ml": drv_ml_bf2},
            "bug_file": "vdom.ml",
            "bug_old": "let return ?(c = []) model = model, Cmd.batch c",
            "bug_new": "let return ?(c = []) model = ignore c; model, Cmd.batch []",
            "run_config": {"compile_files": ["vdom.ml", "driver.ml"]},
            "repair_mode": "json_patch",
        },
    })

    drv_ml_bf3 = """\
let check_txt () =
  match Vdom.text ~key:"k1" "hello" with
  | Vdom.Text { key = "k1"; txt = "hello" } -> print_endline "WAVE40_PASS"
  | _ -> exit 1

let () = check_txt ()
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-ml-10",
            "split": "train",
            "language": "ocaml",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix OCaml LexiFi/ocaml-vdom text node key preservation",
            "bug_description": "Vdom.text drops the explicit key argument and hardcodes a default key.",
            "gold_workspace_files": {"vdom.ml": vdom_ml, "driver.ml": drv_ml_bf3},
            "bug_file": "vdom.ml",
            "bug_old": 'let text ?(key ="_txt") txt = Text {key; txt}',
            "bug_new": 'let text ?(key ="_txt") txt = ignore key; Text {key = "_txt"; txt}',
            "run_config": {"compile_files": ["vdom.ml", "driver.ml"]},
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: andrejbauer/plzoo (MIT, pure OCaml stdlib bytecode VM) ---
    re1 = "andrejbauer/plzoo"
    _, me1 = ensure_oss_repo("track_b", re1)
    machine_ml = read_repo_file("track_b", re1, "src/comm/machine.ml")

    for idx, (body_ml, label) in enumerate([
        (
            'let prog = [|\n'
            '    Machine.PUSH 1; Machine.SET 0; Machine.PUSH 5; Machine.SET 1;\n'
            '    Machine.GET 1; Machine.JMPZ 9;\n'
            '    Machine.GET 0; Machine.GET 1; Machine.MUL; Machine.SET 0;\n'
            '    Machine.GET 1; Machine.PUSH 1; Machine.SUB; Machine.SET 1;\n'
            '    Machine.JMP (-11)\n'
            '  |] in\n'
            '  let s = Machine.make prog 16 in\n'
            '  Machine.run s;\n'
            '  Printf.printf "{\\"fact5\\":%d,\\"n_left\\":%d}\\n" (Machine.read s 0) (Machine.read s 1)',
            "Comm stack-machine factorial loop with JMPZ/JMP",
        ),
        (
            'let prog = [|\n'
            '    Machine.PUSH 48; Machine.SET 0; Machine.PUSH 18; Machine.SET 1;\n'
            '    Machine.GET 1; Machine.JMPZ 9;\n'
            '    Machine.GET 0; Machine.GET 1; Machine.MOD; Machine.SET 2;\n'
            '    Machine.GET 1; Machine.SET 0;\n'
            '    Machine.GET 2; Machine.SET 1;\n'
            '    Machine.JMP (-11)\n'
            '  |] in\n'
            '  let s = Machine.make prog 16 in\n'
            '  Machine.run s;\n'
            '  Printf.printf "{\\"gcd\\":%d,\\"rem\\":%d}\\n" (Machine.read s 0) (Machine.read s 1)',
            "Comm stack-machine Euclidean GCD loop with MOD",
        ),
    ], 1):
        drv = f"""\
let run_case _tag =
  {body_ml}

let () = run_case 0
"""
        specs.append({
            "kind": "exec",
            "split": "eval",
            "kwargs": {
                "task_id": f"w40-b-ml-ev0{idx}",
                "split": "eval",
                "language": "ocaml",
                "repo": re1,
                "repo_meta": me1,
                "title": f"OCaml andrejbauer/plzoo machine.ml {label}",
                "workspace_files": {"machine.ml": machine_ml, "driver.ml": drv},
                "run_config": {"compile_files": ["machine.ml", "driver.ml"]},
            },
        })

    drv_ml_bfev = """\
let check_sub _tag =
  let prog = [| Machine.PUSH 20; Machine.PUSH 7; Machine.SUB; Machine.SET 0 |] in
  let s = Machine.make prog 16 in
  Machine.run s;
  if Machine.read s 0 = 13 then print_endline "WAVE40_PASS" else exit 1

let () = check_sub 0
"""
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-ml-ev03",
            "split": "eval",
            "language": "ocaml",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix OCaml andrejbauer/plzoo machine.ml SUB operand order",
            "bug_description": "Machine.exec reverses subtraction operands (y - x instead of x - y) for SUB.",
            "gold_workspace_files": {"machine.ml": machine_ml, "driver.ml": drv_ml_bfev},
            "bug_file": "machine.ml",
            "bug_old": "     push s (x - y)",
            "bug_new": "     push s (y - x)",
            "run_config": {"compile_files": ["machine.ml", "driver.ml"]},
            "repair_mode": "json_patch",
        },
    })

    return specs


# ---------------------------------------------------------------------------
# 4. Erlang (`erlang`): 2 train repos + 1 eval repo -> 10 train / 3 eval
# ---------------------------------------------------------------------------

def _erlang_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: erlware/Erlang-and-OTP-in-Action-Source (MIT, OTP gen_server resource discovery) ---
    r1 = "erlware/Erlang-and-OTP-in-Action-Source"
    _, m1 = ensure_oss_repo("track_b", r1)
    rd_erl = read_repo_file("track_b", r1, "chapter_08/resource_discovery.erl")

    for idx, (setup_erl, query_type, label) in enumerate([
        (
            'resource_discovery:add_target_resource_type(cache),\n'
            '    resource_discovery:add_local_resource(cache, node1),\n'
            '    resource_discovery:add_local_resource(db, pg1),',
            "cache",
            "OTP gen_server target resource filtering on trade_resources",
        ),
        (
            'resource_discovery:add_target_resource_type(worker),\n'
            '    resource_discovery:add_local_resource(worker, w1),\n'
            '    resource_discovery:add_local_resource(worker, w2),\n'
            '    resource_discovery:add_local_resource(worker, w1),',
            "worker",
            "OTP gen_server resource deduplication across local registrations",
        ),
        (
            'resource_discovery:add_target_resource_type(cache),\n'
            '    resource_discovery:add_local_resource(db, pg1),',
            "db",
            "OTP gen_server untargeted resource type stays absent",
        ),
        (
            'resource_discovery:add_target_resource_type(queue),\n'
            '    resource_discovery:add_target_resource_type(cache),\n'
            '    resource_discovery:add_local_resource(queue, q1),\n'
            '    resource_discovery:add_local_resource(queue, q2),\n'
            '    resource_discovery:add_local_resource(cache, c1),',
            "queue",
            "OTP gen_server multi-type target discovery",
        ),
    ], 1):
        drv = f"""\
#!/usr/bin/env escript
main(_) ->
    {{ok, _Pid}} = resource_discovery:start_link(),
    {setup_erl}
    resource_discovery:trade_resources(),
    timer:sleep(30),
    case resource_discovery:fetch_resources({query_type}) of
        {{ok, List}} ->
            Sorted = [atom_to_list(X) || X <- lists:sort(List)],
            Items = string:join(["\\"" ++ S ++ "\\"" || S <- Sorted], ","),
            io:format("{{\\"found\\":true,\\"count\\":~p,\\"resources\\":[~s]}}~n", [length(Sorted), Items]);
        error ->
            io:format("{{\\"found\\":false,\\"count\\":0,\\"resources\\":[]}}~n")
    end.
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-erl-0{idx}",
                "split": "train",
                "language": "erlang",
                "repo": r1,
                "repo_meta": m1,
                "title": f"Erlang erlware/OTP resource_discovery {label}",
                "workspace_files": {"resource_discovery.erl": rd_erl, "driver.escript": drv},
                "run_config": {"compile_files": ["resource_discovery.erl"], "entry": "driver.escript"},
            },
        })

    drv_erl_bf1 = """\
#!/usr/bin/env escript
main(_) ->
    {ok, _Pid} = resource_discovery:start_link(),
    resource_discovery:add_target_resource_type(cache),
    resource_discovery:add_local_resource(cache, n1),
    resource_discovery:add_local_resource(cache, n1),
    resource_discovery:trade_resources(),
    timer:sleep(30),
    case resource_discovery:fetch_resources(cache) of
        {ok, [n1]} -> io:format("WAVE40_PASS~n");
        Other -> io:format("FAIL: ~p~n", [Other]), halt(1)
    end.
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-erl-05",
            "split": "train",
            "language": "erlang",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix Erlang resource_discovery add_resource/3 deduplication",
            "bug_description": "add_resource/3 appends duplicate resource identifiers instead of deduplicating existing entries.",
            "gold_workspace_files": {"resource_discovery.erl": rd_erl, "driver.escript": drv_erl_bf1},
            "bug_file": "resource_discovery.erl",
            "bug_old": "NewList = [Resource | lists:delete(Resource, ResourceList)],",
            "bug_new": "NewList = [Resource | ResourceList],",
            "run_config": {"compile_files": ["resource_discovery.erl"], "entry": "driver.escript"},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: mojombo/mustache.erl (MIT) ---
    r2 = "mojombo/mustache.erl"
    _, m2 = ensure_oss_repo("track_b", r2)
    must_erl = read_repo_file("track_b", r2, "src/mustache.erl")
    must_ctx_erl = read_repo_file("track_b", r2, "src/mustache_ctx.erl")

    for idx, (tpl_erl, data_erl, label) in enumerate([
        ('"Hello {{name}}! Count={{n}}"', 'dict:from_list([{name, "Erlang"}, {n, 7}])', "variable interpolation"),
        ('"{{#items}}[{{k}}={{v}}]{{/items}}"', 'dict:from_list([{items, [dict:from_list([{k, "a"}, {v, 1}]), dict:from_list([{k, "b"}, {v, 2}])]}])', "section iteration"),
        ('"{{^empty}}HAS_DATA{{/empty}}|{{val}}"', 'dict:from_list([{empty, false}, {val, "<a>"}])', "inverted section and HTML escaping"),
    ], 6):
        drv = f"""\
#!/usr/bin/env escript
main(_) ->
    Ctx = {data_erl},
    Out = mustache:render({tpl_erl}, Ctx),
    io:format("{{\\"rendered\\":\\"~s\\",\\"bytes\\":~p}}~n", [Out, length(Out)]).
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-erl-0{idx}",
                "split": "train",
                "language": "erlang",
                "repo": r2,
                "repo_meta": m2,
                "title": f"Erlang mojombo/mustache.erl {label}",
                "workspace_files": {"mustache_ctx.erl": must_ctx_erl, "mustache.erl": must_erl, "driver.escript": drv},
                "run_config": {"compile_files": ["mustache_ctx.erl", "mustache.erl"], "entry": "driver.escript"},
            },
        })

    drv_erl_bf2 = """\
#!/usr/bin/env escript
main(_) ->
    Out = mustache:render("{{v}}", dict:from_list([{v, "x&y"}])),
    case Out of
        "x&amp;y" -> io:format("WAVE40_PASS~n");
        Other -> io:format("FAIL: ~p~n", [Other]), halt(1)
    end.
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-erl-09",
            "split": "train",
            "language": "erlang",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix Erlang mojombo/mustache.erl HTML ampersand escaping",
            "bug_description": "escape/2 fails to escape '&' to '&amp;'.",
            "gold_workspace_files": {"mustache_ctx.erl": must_ctx_erl, "mustache.erl": must_erl, "driver.escript": drv_erl_bf2},
            "bug_file": "mustache.erl",
            "bug_old": 'escape([$& | Rest], Acc) ->\n  escape(Rest, lists:reverse("&amp;", Acc));',
            "bug_new": 'escape([$& | Rest], Acc) ->\n  escape(Rest, lists:reverse("&", Acc));',
            "run_config": {"compile_files": ["mustache_ctx.erl", "mustache.erl"], "entry": "driver.escript"},
            "repair_mode": "json_patch",
        },
    })

    drv_erl_bf3 = """\
#!/usr/bin/env escript
main(_) ->
    Out = mustache:render("{{v}}", dict:from_list([{v, "a<b"}])),
    case Out of
        "a&lt;b" -> io:format("WAVE40_PASS~n");
        Other -> io:format("FAIL: ~p~n", [Other]), halt(1)
    end.
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-erl-10",
            "split": "train",
            "language": "erlang",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix Erlang mojombo/mustache.erl HTML less-than escaping",
            "bug_description": "escape/2 replaces '<' with '&gt;' instead of '&lt;'.",
            "gold_workspace_files": {"mustache_ctx.erl": must_ctx_erl, "mustache.erl": must_erl, "driver.escript": drv_erl_bf3},
            "bug_file": "mustache.erl",
            "bug_old": 'escape([$< | Rest], Acc) ->\n  escape(Rest, lists:reverse("&lt;", Acc));',
            "bug_new": 'escape([$< | Rest], Acc) ->\n  escape(Rest, lists:reverse("&gt;", Acc));',
            "run_config": {"compile_files": ["mustache_ctx.erl", "mustache.erl"], "entry": "driver.escript"},
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: ubf/ubf (MIT, Joe Armstrong's Universal Binary Format VM + Erlang process roundtrip) ---
    re1 = "ubf/ubf"
    _, me1 = ensure_oss_repo("track_b", re1)
    cp_erl = read_repo_file("track_b", re1, "src/contract_proto.erl")
    ubf_erl = read_repo_file("track_b", re1, "src/ubf.erl")

    for idx, (term_erl, label) in enumerate([
        ("{hello, 42, [1, 2, 3]}", "UBF(a) tuple/integer/list encode + decode via spawned worker process"),
        ("{metric, ok, [{a, 10}, {b, 20}]}", "UBF(a) nested tagged proplist encode/decode across processes"),
    ], 1):
        drv = f"""\
#!/usr/bin/env escript
main(_) ->
    Parent = self(),
    Worker = spawn(fun() ->
        receive
            {{encode, Term}} ->
                Wire = ubf:encode(Term),
                {{done, Decoded, _, _}} = ubf:decode(Wire),
                Parent ! {{result, length(Wire), Decoded =:= Term}}
        end
    end),
    Worker ! {{encode, {term_erl}}},
    receive
        {{result, WireLen, Equal}} ->
            io:format("{{\\"wire_len\\":~p,\\"roundtrip_ok\\":~p}}~n", [WireLen, Equal])
    after 2000 ->
        halt(1)
    end.
"""
        specs.append({
            "kind": "exec",
            "split": "eval",
            "kwargs": {
                "task_id": f"w40-b-erl-ev0{idx}",
                "split": "eval",
                "language": "erlang",
                "repo": re1,
                "repo_meta": me1,
                "title": f"Erlang ubf/ubf {label}",
                "workspace_files": {"contract_proto.erl": cp_erl, "ubf.erl": ubf_erl, "driver.escript": drv},
                "run_config": {"compile_files": ["contract_proto.erl", "ubf.erl"], "entry": "driver.escript"},
            },
        })

    drv_erl_bfev = """\
#!/usr/bin/env escript
main(_) ->
    Wire = ubf:encode({ok, 99}),
    case ubf:decode(Wire) of
        {done, {ok, 99}, _, _} -> io:format("WAVE40_PASS~n");
        Other -> io:format("FAIL: ~p~n", [Other]), halt(1)
    end.
"""
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-erl-ev03",
            "split": "eval",
            "language": "erlang",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix Erlang ubf/ubf encode1 end-of-message '$' framing terminator",
            "bug_description": "encode1/2 omits the UBF(a) '$' message terminator byte so decode never reaches done.",
            "gold_workspace_files": {"contract_proto.erl": cp_erl, "ubf.erl": ubf_erl, "driver.escript": drv_erl_bfev},
            "bug_file": "ubf.erl",
            "bug_old": "{flatten([L1, L,$$]), Dict1}",
            "bug_new": "{flatten([L1, L]), Dict1}",
            "run_config": {"compile_files": ["contract_proto.erl", "ubf.erl"], "entry": "driver.escript"},
            "repair_mode": "json_patch",
        },
    })

    return specs


# ---------------------------------------------------------------------------
# 5. Verilog RTL (`verilog`): 2 train repos + 1 eval repo -> 10 train / 3 eval
# ---------------------------------------------------------------------------

def _verilog_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: nandland/spi-slave (MIT) ---
    r1 = "nandland/spi-slave"
    _, m1 = ensure_oss_repo("track_b", r1)
    spi_v = read_repo_file("track_b", r1, "Verilog/source/SPI_Slave.v")

    for idx, (mosi_hex, tx_hex, mode_val, label) in enumerate([
        ("8'hA5", "8'h3C", 0, "SPI mode 0 single-byte full-duplex"),
        ("8'h5A", "8'hC3", 0, "SPI mode 0 alternating bit pattern"),
        ("8'hF0", "8'h0F", 1, "SPI mode 1 CPHA=1 transfer"),
        ("8'h7E", "8'h81", 3, "SPI mode 3 CPOL=1 CPHA=1 transfer"),
    ], 1):
        tb_v = f"""\
`timescale 1ns/1ps
module tb;
  reg i_Rst_L = 0;
  reg i_Clk = 0;
  wire o_RX_DV;
  wire [7:0] o_RX_Byte;
  reg i_TX_DV = 0;
  reg [7:0] i_TX_Byte = {tx_hex};
  reg i_SPI_Clk = {1 if mode_val >= 2 else 0};
  wire o_SPI_MISO;
  reg i_SPI_MOSI = 0;
  reg i_SPI_CS_n = 1;

  SPI_Slave #(.SPI_MODE({mode_val})) dut (
    .i_Rst_L(i_Rst_L), .i_Clk(i_Clk), .o_RX_DV(o_RX_DV), .o_RX_Byte(o_RX_Byte),
    .i_TX_DV(i_TX_DV), .i_TX_Byte(i_TX_Byte),
    .i_SPI_Clk(i_SPI_Clk), .o_SPI_MISO(o_SPI_MISO), .i_SPI_MOSI(i_SPI_MOSI), .i_SPI_CS_n(i_SPI_CS_n)
  );

  always #5 i_Clk = ~i_Clk;

  integer b;
  reg [7:0] send_b = {mosi_hex};
  reg [7:0] captured = 8'h00;
  reg dv_seen = 0;

  always @(posedge i_Clk) begin
    if (o_RX_DV) begin
      dv_seen <= 1;
      captured <= o_RX_Byte;
    end
  end

  initial begin
    i_SPI_CS_n = 0; #5; i_SPI_CS_n = 1;
    #20 i_Rst_L = 1;
    @(posedge i_Clk); i_TX_DV = 1;
    @(posedge i_Clk); i_TX_DV = 0;
    #20 i_SPI_CS_n = 0;
    for (b = 7; b >= 0; b = b - 1) begin
      if ({mode_val} == 0) begin
        i_SPI_MOSI = send_b[b]; #40;
        i_SPI_Clk = 1; #40;
        i_SPI_Clk = 0;
      end else if ({mode_val} == 1) begin
        i_SPI_Clk = 1; i_SPI_MOSI = send_b[b]; #40;
        i_SPI_Clk = 0; #40;
      end else begin
        i_SPI_Clk = 0; i_SPI_MOSI = send_b[b]; #40;
        i_SPI_Clk = 1; #40;
      end
    end
    #60 i_SPI_CS_n = 1;
    #60;
    $display("{{\\"mode\\":%0d,\\"dv\\":%0d,\\"rx\\":%0d}}", {mode_val}, dv_seen, captured);
    $finish;
  end
endmodule
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-v-0{idx}",
                "split": "train",
                "language": "verilog",
                "repo": r1,
                "repo_meta": m1,
                "title": f"Verilog nandland/spi-slave {label}",
                "workspace_files": {"SPI_Slave.v": spi_v, "tb.v": tb_v},
                "run_config": {"sources": ["SPI_Slave.v", "tb.v"]},
            },
        })

    tb_v_bf1 = """\
`timescale 1ns/1ps
module tb;
  reg i_Rst_L = 0;
  reg i_Clk = 0;
  reg i_TX_DV = 0;
  reg i_SPI_Clk = 0;
  reg i_SPI_MOSI = 0;
  reg i_SPI_CS_n = 1;
  reg [7:0] i_TX_Byte = 8'h3C;
  wire o_RX_DV;
  wire o_SPI_MISO;
  wire [7:0] o_RX_Byte;
  SPI_Slave #(.SPI_MODE(0)) dut (
    .i_Rst_L(i_Rst_L), .i_Clk(i_Clk), .o_RX_DV(o_RX_DV), .o_RX_Byte(o_RX_Byte),
    .i_TX_DV(i_TX_DV), .i_TX_Byte(i_TX_Byte),
    .i_SPI_Clk(i_SPI_Clk), .o_SPI_MISO(o_SPI_MISO), .i_SPI_MOSI(i_SPI_MOSI), .i_SPI_CS_n(i_SPI_CS_n)
  );
  always #5 i_Clk = ~i_Clk;
  integer b;
  reg [7:0] send_b = 8'hA5;
  reg [7:0] cap = 8'h00;
  reg dv_seen = 0;
  always @(posedge i_Clk) begin
    if (o_RX_DV) begin dv_seen <= 1; cap <= o_RX_Byte; end
  end
  initial begin
    i_SPI_CS_n = 0; #5; i_SPI_CS_n = 1;
    #20 i_Rst_L = 1;
    @(posedge i_Clk); i_TX_DV = 1;
    @(posedge i_Clk); i_TX_DV = 0;
    #20 i_SPI_CS_n = 0;
    for (b = 7; b >= 0; b = b - 1) begin
      i_SPI_MOSI = send_b[b]; #40; i_SPI_Clk = 1; #40; i_SPI_Clk = 0;
    end
    #60 i_SPI_CS_n = 1; #60;
    if (dv_seen && cap === 8'hA5) $display("WAVE40_PASS");
    else begin $display("FAIL dv=%b rx=%h", dv_seen, cap); $fatal(1); end
    $finish;
  end
endmodule
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-v-05",
            "split": "train",
            "language": "verilog",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix Verilog nandland/spi-slave RX shift register bit direction",
            "bug_description": "SPI_Slave shifts incoming MOSI bits into the wrong end of r_Temp_RX_Byte.",
            "gold_workspace_files": {"SPI_Slave.v": spi_v, "tb.v": tb_v_bf1},
            "bug_file": "SPI_Slave.v",
            "bug_old": "r_Temp_RX_Byte <= {r_Temp_RX_Byte[6:0], i_SPI_MOSI};",
            "bug_new": "r_Temp_RX_Byte <= {i_SPI_MOSI, r_Temp_RX_Byte[7:1]};",
            "run_config": {"sources": ["SPI_Slave.v", "tb.v"]},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: hell03end/verilog-uart (MIT) ---
    r2 = "hell03end/verilog-uart"
    _, m2 = ensure_oss_repo("track_b", r2)
    uart_states_vh = read_repo_file("track_b", r2, "uart/UartStates.vh")
    uart_tx_v = read_repo_file("track_b", r2, "uart/Uart8Transmitter.v")
    uart_baud_v = read_repo_file("track_b", r2, "uart/BaudRateGenerator.v")

    for idx, (byte_hex, label) in enumerate([
        ("8'h55", "UART8 transmitter alternating 0x55 frame"),
        ("8'hA3", "UART8 transmitter 0xA3 start/data/stop waveform"),
        ("8'h0F", "UART8 transmitter 0x0F bit sequence"),
    ], 6):
        tb_v = f"""\
`timescale 1ns/1ps
module tb;
  reg clk = 0;
  reg en = 1;
  reg start = 0;
  reg [7:0] in = {byte_hex};
  wire out;
  wire done;
  wire busy;
  Uart8Transmitter dut (.clk(clk), .en(en), .start(start), .in(in), .out(out), .done(done), .busy(busy));
  always #5 clk = ~clk;
  reg [9:0] frame = 10'b0;
  integer i;
  initial begin
    #25;
    @(negedge clk); start = 1;
    @(negedge clk); start = 0;
    for (i = 0; i < 10; i = i + 1) begin
      @(posedge clk); #1;
      frame[i] = out;
    end
    @(posedge clk); #1;
    $display("{{\\"in\\":%0d,\\"frame\\":%0d,\\"done\\":%0d}}", {byte_hex}, frame, done);
    $finish;
  end
endmodule
"""
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-v-0{idx}",
                "split": "train",
                "language": "verilog",
                "repo": r2,
                "repo_meta": m2,
                "title": f"Verilog hell03end/verilog-uart {label}",
                "workspace_files": {
                    "UartStates.vh": uart_states_vh,
                    "Uart8Transmitter.v": uart_tx_v,
                    "tb.v": tb_v,
                },
                "run_config": {"sources": ["Uart8Transmitter.v", "tb.v"]},
            },
        })

    tb_v_bf2 = """\
`timescale 1ns/1ps
module tb;
  reg clk = 0;
  reg en = 1;
  reg start = 0;
  reg [7:0] in = 8'hA5;
  wire out;
  wire done;
  wire busy;
  Uart8Transmitter dut (.clk(clk), .en(en), .start(start), .in(in), .out(out), .done(done), .busy(busy));
  always #5 clk = ~clk;
  reg [7:0] rx_bits = 8'h00;
  reg start_bit = 1;
  integer i;
  initial begin
    #25;
    @(negedge clk); start = 1;
    @(negedge clk); start = 0;
    @(posedge clk); #1; start_bit = out;
    for (i = 0; i < 8; i = i + 1) begin
      @(posedge clk); #1; rx_bits[i] = out;
    end
    if (start_bit === 1'b0 && rx_bits === 8'hA5) $display("WAVE40_PASS");
    else begin $display("FAIL start=%b rx=%h", start_bit, rx_bits); $fatal(1); end
    $finish;
  end
endmodule
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-v-09",
            "split": "train",
            "language": "verilog",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix Verilog hell03end/verilog-uart START_BIT polarity",
            "bug_description": "Uart8Transmitter drives start bit high (1'b1) instead of low (1'b0).",
            "gold_workspace_files": {
                "UartStates.vh": uart_states_vh,
                "Uart8Transmitter.v": uart_tx_v,
                "tb.v": tb_v_bf2,
            },
            "bug_file": "Uart8Transmitter.v",
            "bug_old": "out     <= 1'b0; // send start bit (low)",
            "bug_new": "out     <= 1'b1; // send start bit (low)",
            "run_config": {"sources": ["Uart8Transmitter.v", "tb.v"]},
            "repair_mode": "full_file",
        },
    })

    tb_v_bf3 = """\
`timescale 1ns/1ps
module tb;
  reg clk = 0;
  wire rxClk;
  wire txClk;
  BaudRateGenerator #(.CLOCK_RATE(6400), .BAUD_RATE(10)) dut (.clk(clk), .rxClk(rxClk), .txClk(txClk));
  always #5 clk = ~clk;
  integer rx_edges = 0, tx_edges = 0, i;
  reg prev_rx = 0, prev_tx = 0;
  always @(posedge clk) begin
    if (rxClk && !prev_rx) rx_edges <= rx_edges + 1;
    if (txClk && !prev_tx) tx_edges <= tx_edges + 1;
    prev_rx <= rxClk;
    prev_tx <= txClk;
  end
  initial begin
    for (i = 0; i < 1300; i = i + 1) @(posedge clk);
    #1;
    if (tx_edges >= 2 && rx_edges > tx_edges) $display("WAVE40_PASS");
    else begin $display("FAIL rx=%0d tx=%0d", rx_edges, tx_edges); $fatal(1); end
    $finish;
  end
endmodule
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-v-10",
            "split": "train",
            "language": "verilog",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix Verilog hell03end/verilog-uart BaudRateGenerator txClk toggle",
            "bug_description": "BaudRateGenerator fails to invert txClk when txCounter reaches MAX_RATE_TX.",
            "gold_workspace_files": {"BaudRateGenerator.v": uart_baud_v, "tb.v": tb_v_bf3},
            "bug_file": "BaudRateGenerator.v",
            "bug_old": "txClk <= ~txClk;",
            "bug_new": "txClk <= txClk;",
            "run_config": {"sources": ["BaudRateGenerator.v", "tb.v"]},
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: sergachev/spi_mem_programmer (MIT) ---
    re1 = "sergachev/spi_mem_programmer"
    _, me1 = ensure_oss_repo("track_b", re1)
    spi_cmd_v = read_repo_file("track_b", re1, "spi_cmd.v")

    for idx, (quad_val, cmd_byte, label) in enumerate([
        (0, "8'h9F", "SPI 1-bit command serialization FSM"),
        (1, "8'hEB", "QSPI 4-bit parallel command serialization FSM"),
    ], 1):
        tb_v = f"""\
`timescale 1ns/1ps
module tb;
  reg clk = 0, reset = 1, trigger = 0;
  wire busy, S;
  reg [8:0] data_in_count = 9'd1;
  reg data_out_count = 1'b0;
  reg [260*8-1:0] data_in = 0;
  wire [7:0] data_out;
  reg quad_mode = 1'b{quad_val};
  wire [3:0] DQio;

  spi_cmd dut (
    .clk(clk), .reset(reset), .trigger(trigger), .busy(busy),
    .data_in_count(data_in_count), .data_out_count(data_out_count),
    .data_in(data_in), .data_out(data_out), .quad_mode(quad_mode),
    .DQio(DQio), .S(S)
  );

  always #5 clk = ~clk;
  integer active_cycles = 0, i;
  initial begin
    data_in[260*8-1 -: 8] = {cmd_byte};
    #12 reset = 0;
    @(negedge clk); trigger = 1;
    @(negedge clk); trigger = 0;
    for (i = 0; i < 20; i = i + 1) begin
      @(posedge clk); #1;
      if (busy) active_cycles = active_cycles + 1;
    end
    $display("{{\\"quad\\":%0d,\\"active_cycles\\":%0d,\\"final_s\\":%0d}}", {quad_val}, active_cycles, S);
    $finish;
  end
endmodule
"""
        specs.append({
            "kind": "exec",
            "split": "eval",
            "kwargs": {
                "task_id": f"w40-b-v-ev0{idx}",
                "split": "eval",
                "language": "verilog",
                "repo": re1,
                "repo_meta": me1,
                "title": f"Verilog sergachev/spi_mem_programmer {label}",
                "workspace_files": {"spi_cmd.v": spi_cmd_v, "tb.v": tb_v},
                "run_config": {"sources": ["spi_cmd.v", "tb.v"]},
            },
        })

    tb_v_bfev = """\
`timescale 1ns/1ps
module tb;
  reg clk = 0, reset = 1, trigger = 0, data_out_count = 0, quad_mode = 1;
  reg [8:0] data_in_count = 9'd1;
  reg [260*8-1:0] data_in = 0;
  wire busy, S;
  wire [7:0] data_out;
  wire [3:0] DQio;
  spi_cmd dut (
    .clk(clk), .reset(reset), .trigger(trigger), .busy(busy),
    .data_in_count(data_in_count), .data_out_count(data_out_count),
    .data_in(data_in), .data_out(data_out), .quad_mode(quad_mode),
    .DQio(DQio), .S(S)
  );
  always #5 clk = ~clk;
  integer active_cycles = 0, i;
  initial begin
    data_in[260*8-1 -: 8] = 8'hEB;
    #12 reset = 0;
    @(negedge clk); trigger = 1;
    @(negedge clk); trigger = 0;
    for (i = 0; i < 16; i = i + 1) begin
      @(posedge clk); #1;
      if (busy) active_cycles = active_cycles + 1;
    end
    if (active_cycles == 2 && S === 1'b1) $display("WAVE40_PASS");
    else begin $display("FAIL active=%0d S=%b", active_cycles, S); $fatal(1); end
    $finish;
  end
endmodule
"""
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-v-ev03",
            "split": "eval",
            "language": "verilog",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix Verilog sergachev/spi_mem_programmer quad-mode parallel bit width",
            "bug_description": "n_bits_parallel uses 2 bits instead of 4 in quad_mode, doubling transaction latency.",
            "gold_workspace_files": {"spi_cmd.v": spi_cmd_v, "tb.v": tb_v_bfev},
            "bug_file": "spi_cmd.v",
            "bug_old": "wire [2:0] n_bits_parallel = quad_mode ? 4 : 1;",
            "bug_new": "wire [2:0] n_bits_parallel = quad_mode ? 2 : 1;",
            "run_config": {"sources": ["spi_cmd.v", "tb.v"]},
            "repair_mode": "json_patch",
        },
    })

    return specs


# ---------------------------------------------------------------------------
# 6. Hard Multi-Stage `jq` (`jq`): 2 train repos + 1 eval repo -> 8 train / 2 eval
# ---------------------------------------------------------------------------

def _jq_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: A4-Tacks/peg.jq (MIT) ---
    r1 = "A4-Tacks/peg.jq"
    _, m1 = ensure_oss_repo("track_b", r1)
    peg_jq = read_repo_file("track_b", r1, "peg.jq")
    grammar_json = read_repo_file("track_b", r1, "grammar.json")

    eval_helper_jq = """\
include "peg";
def eval_ast:
  . as {$name} | .members |
  if $name == "num" then
    first | if last == 0 then first | tonumber else .[1] | eval_ast end
  elif $name == "neg" then
    if first | length % 2 == 1 then last | -eval_ast else last | eval_ast end
  elif $name == "mul" then
    reduce last[] as $r (first | eval_ast; if $r[0] == "*" then . * ($r[1] | eval_ast) else . / ($r[1] | eval_ast) end)
  elif $name == "add" then
    reduce last[] as $r (first | eval_ast; if $r[0] == "+" then . + ($r[1] | eval_ast) else . - ($r[1] | eval_ast) end)
  else 0 end;
def calc_grammar:
  "num = <[0-9]+> / \\"(\\" add \\")\\"\\nneg = *\\"-\\" num\\nmul = neg *{<[*/]> neg}\\nadd = mul *{<[+-]> mul}\\n"
  | pegparse("decl-list"; pegdeclare) | pegunwrap | peggrammar;
"""
    for idx, (expr_str, label) in enumerate([
        ("2+3*4", "operator precedence mul before add"),
        ("(10-3)*5+8/2", "parenthesized grouping and division"),
        ("--6*3-4", "double unary negation and subtraction"),
    ], 1):
        drv = eval_helper_jq + (
            'calc_grammar as $grammar |\n'
            '.expr as $src |\n'
            '($src | pegparse("add"; {$grammar}) | pegunwrap | eval_ast) as $val |\n'
            '{expr: $src, value: $val}\n'
        )
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-jq-0{idx}",
                "split": "train",
                "language": "jq",
                "repo": r1,
                "repo_meta": m1,
                "title": f"jq A4-Tacks/peg.jq arithmetic PEG {label}",
                "workspace_files": {
                    "peg.jq": peg_jq,
                    "grammar.json": grammar_json,
                    "driver.jq": drv,
                    "input.json": f'{{"expr":"{expr_str}"}}',
                },
                "run_config": {"entry": "driver.jq", "input_file": "input.json", "lib_dir": "."},
            },
        })

    drv_jq_bf1 = (
        'include "peg";\n'
        '("abc\\ndef\\nghi" | srcpos(5)) as $pos |\n'
        'if $pos == [2, 2] then "WAVE40_PASS" else ("FAIL: \\($pos)" | halt_error(1)) end'
    )
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-jq-04",
            "split": "train",
            "language": "jq",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix jq A4-Tacks/peg.jq srcpos newline line-counter increment",
            "bug_description": "srcpos($index) increments line count by 2 instead of 1 after a newline.",
            "gold_workspace_files": {"peg.jq": peg_jq, "grammar.json": grammar_json, "driver.jq": drv_jq_bf1},
            "bug_file": "peg.jq",
            "bug_old": "if last then .[0] += 1 | .[1] = 1 | last = false",
            "bug_new": "if last then .[0] += 2 | .[1] = 1 | last = false",
            "run_config": {"entry": "driver.jq", "flags": ["-r", "-n"], "lib_dir": "."},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: yne/schema.jq (BSD-2-Clause) ---
    r2 = "yne/schema.jq"
    _, m2 = ensure_oss_repo("track_b", r2)
    schema_jq = read_repo_file("track_b", r2, "schema.jq")

    for idx, (schema_json_s, data_json_s, label) in enumerate([
        (
            '{"type":"object","required":["id","tags"],"properties":{"id":{"type":"integer","minimum":1},"tags":{"type":"array","minItems":2,"items":{"type":"string"}}}}',
            '{"id":7,"tags":["prod","eu"]}',
            "valid nested object + array schema validation",
        ),
        (
            '{"type":"object","required":["id","tags"],"properties":{"id":{"type":"integer","minimum":10},"tags":{"type":"array","minItems":2,"items":{"type":"string"}}}}',
            '{"id":3,"tags":["onlyone"]}',
            "multiple constraint violation reporting",
        ),
        (
            '{"oneOf":[{"type":"integer","multipleOf":3},{"type":"integer","multipleOf":5}]}',
            '15',
            "oneOf exclusive match failure on multiple of both 3 and 5",
        ),
    ], 5):
        # Invoke schema.jq directly via --argjson schema! Wrap cleanly in driver.jq?
        # Even cleaner: schema.jq is a top-level filter, so run `-f schema.jq --argjson schema ... input.json`,
        # OR wrap as an exec_json with output_extractor!
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-jq-0{idx}",
                "split": "train",
                "language": "jq",
                "repo": r2,
                "repo_meta": m2,
                "title": f"jq yne/schema.jq JSON Schema validator: {label}",
                "workspace_files": {
                    "schema.jq": schema_jq,
                    "input.json": data_json_s,
                },
                "run_config": {
                    "entry": "schema.jq",
                    "input_file": "input.json",
                    "flags": ["-c", "--argjson", "schema", schema_json_s],
                    "lib_dir": ".",
                },
                "output_extractor": lambda res: {
                    "errors": __import__("json").loads(res["stdout"].strip()),
                    "valid": len(__import__("json").loads(res["stdout"].strip())) == 0,
                },
                "extra_instructions": 'Wrap the error array returned by `schema.jq` into `{"errors": [...], "valid": <bool>}`.',
            },
        })

    # Bugfix on yne/schema.jq (oneOf count check!)
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-jq-08",
            "split": "train",
            "language": "jq",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix jq yne/schema.jq oneOf exact-match count check",
            "bug_description": "oneOf validation checks $cnt == 0 instead of $cnt != 1, allowing 2 matches to pass.",
            "gold_workspace_files": {
                "schema.jq": schema_jq,
                "input.json": "15",
            },
            "bug_file": "schema.jq",
            "bug_old": 'if $cnt != 1 then ["Exactly one of oneOf must match (matched \\($cnt))"] else [] end',
            "bug_new": 'if $cnt == 0 then ["Exactly one of oneOf must match (matched \\($cnt))"] else [] end',
            "run_config": {
                "entry": "schema.jq",
                "input_file": "input.json",
                "flags": [
                    "-c",
                    "--argjson",
                    "schema",
                    '{"oneOf":[{"type":"integer","multipleOf":3},{"type":"integer","multipleOf":5}]}',
                ],
                "lib_dir": ".",
            },
            "expected_stdout": '["Exactly one of oneOf must match (matched 2)"]',
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: cheap-glitch/jq-extra-utils (ISC) ---
    re1 = "cheap-glitch/jq-extra-utils"
    _, me1 = ensure_oss_repo("track_b", re1)
    utils_jq = read_repo_file("track_b", re1, "src/utils.jq")

    drv_jq_ev1 = (
        'include "utils";\n'
        '{last: (.items | array_last), rep: ("ab" | repeat_str(3)), chunks: (.items | repeat(2) | length)}'
    )
    specs.append({
        "kind": "exec",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-jq-ev01",
            "split": "eval",
            "language": "jq",
            "repo": re1,
            "repo_meta": me1,
            "title": "jq cheap-glitch/jq-extra-utils multi-stage pipeline",
            "workspace_files": {"utils.jq": utils_jq, "driver.jq": drv_jq_ev1, "input.json": '{"items":[10,20,30,40]}'},
            "run_config": {"entry": "driver.jq", "input_file": "input.json", "lib_dir": "."},
        },
    })

    drv_jq_bfev = (
        'include "utils";\n'
        'if ([10, 20, 30] | array_last) == 30 and ("xy" | repeat_str(3)) == "xyxyxy" '
        'then "WAVE40_PASS" else ("FAIL" | halt_error(1)) end'
    )
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-jq-ev02",
            "split": "eval",
            "language": "jq",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix jq cheap-glitch/jq-extra-utils array_last indexing",
            "bug_description": "array_last indexes length - 2 instead of length - 1.",
            "gold_workspace_files": {"utils.jq": utils_jq, "driver.jq": drv_jq_bfev},
            "bug_file": "utils.jq",
            "bug_old": "def array_last: .[length - 1];",
            "bug_new": "def array_last: .[length - 2];",
            "run_config": {"entry": "driver.jq", "flags": ["-r", "-n"], "lib_dir": "."},
            "repair_mode": "json_patch",
        },
    })

    return specs


# ---------------------------------------------------------------------------
# 7. Hard Multi-Join SQLite (`sqlite`): 2 train repos + 1 eval repo -> 8 train / 2 eval
# ---------------------------------------------------------------------------

def _sqlite_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # --- Train 1: lovasoa/TPCH-sqlite (MIT) ---
    r1 = "lovasoa/TPCH-sqlite"
    _, m1 = ensure_oss_repo("track_b", r1)
    tpch_ddl = read_repo_file("track_b", r1, "sqlite-ddl.sql")

    tpch_seed = """\
INSERT INTO REGION VALUES (1, 'EUROPE', 'eu'), (2, 'ASIA', 'as');
INSERT INTO NATION VALUES (10, 'FRANCE', 1, 'fr'), (11, 'GERMANY', 1, 'de'), (20, 'JAPAN', 2, 'jp');
INSERT INTO SUPPLIER VALUES (100, 'SupFR', 'addr1', 10, '111', 500, 'c1'), (101, 'SupDE', 'addr2', 11, '222', 800, 'c2'), (102, 'SupJP', 'addr3', 20, '333', 900, 'c3');
INSERT INTO CUSTOMER VALUES (200, 'CustA', 'addrA', 10, '444', 1000, 'BUILDING', 'c'), (201, 'CustB', 'addrB', 20, '555', 1500, 'AUTOMOBILE', 'c');
INSERT INTO PART VALUES (300, 'Bolt', 'M1', 'B1', 'STEEL', 10, 'BOX', 50, 'c'), (301, 'Gear', 'M2', 'B2', 'BRASS', 20, 'CASE', 120, 'c');
INSERT INTO PARTSUPP VALUES (300, 100, 50, 30, 'c'), (300, 101, 40, 25, 'c'), (301, 102, 20, 90, 'c');
INSERT INTO ORDERS VALUES (400, 200, 'F', 1000, '2025-01-10', '1-URGENT', 'Clerk1', 0, 'c'), (401, 201, 'O', 2400, '2025-02-15', '2-HIGH', 'Clerk2', 0, 'c'), (402, 200, 'F', 600, '2025-03-01', '1-URGENT', 'Clerk1', 0, 'c');
INSERT INTO LINEITEM VALUES
  (400, 300, 100, 1, 10, 500, 10, 5, 'N', 'O', '2025-01-12', '2025-01-11', '2025-01-15', 'NONE', 'AIR', 'c'),
  (400, 301, 102, 2, 5, 600, 0, 5, 'N', 'O', '2025-01-14', '2025-01-13', '2025-01-18', 'NONE', 'SHIP', 'c'),
  (401, 301, 102, 1, 20, 2400, 10, 5, 'R', 'F', '2025-02-20', '2025-02-18', '2025-02-22', 'NONE', 'AIR', 'c'),
  (402, 300, 101, 1, 12, 600, 5, 5, 'N', 'O', '2025-03-05', '2025-03-04', '2025-03-07', 'NONE', 'RAIL', 'c');
"""

    for idx, (query_sql, label) in enumerate([
        (
            """\
WITH reg_rev AS (
  SELECT r.R_NAME AS region,
         SUM(l.L_EXTENDEDPRICE * (100 - l.L_DISCOUNT) / 100) AS net_rev,
         COUNT(*) AS line_cnt
  FROM LINEITEM l
  JOIN SUPPLIER s ON l.L_SUPPKEY = s.S_SUPPKEY
  JOIN NATION n ON s.S_NATIONKEY = n.N_NATIONKEY
  JOIN REGION r ON n.N_REGIONKEY = r.R_REGIONKEY
  GROUP BY r.R_NAME
)
SELECT json_object(
  'top_region', (SELECT region FROM reg_rev ORDER BY net_rev DESC LIMIT 1),
  'top_rev', (SELECT net_rev FROM reg_rev ORDER BY net_rev DESC LIMIT 1),
  'total_lines', (SELECT SUM(line_cnt) FROM reg_rev)
);
""",
            "4-way TPC-H join regional net revenue CTE",
        ),
        (
            """\
WITH ranked AS (
  SELECT c.C_NAME AS cust,
         o.O_ORDERKEY AS okey,
         o.O_TOTALPRICE AS total_price,
         ROW_NUMBER() OVER (PARTITION BY c.C_CUSTKEY ORDER BY o.O_TOTALPRICE DESC) AS rn
  FROM CUSTOMER c
  JOIN ORDERS o ON c.C_CUSTKEY = o.O_CUSTKEY
)
SELECT json_object(
  'top_orders', (SELECT COUNT(*) FROM ranked WHERE rn = 1),
  'max_price', (SELECT MAX(total_price) FROM ranked WHERE rn = 1),
  'custA_best', (SELECT okey FROM ranked WHERE cust = 'CustA' AND rn = 1)
);
""",
            "TPC-H window function ROW_NUMBER per-customer top order",
        ),
        (
            """\
WITH min_cost AS (
  SELECT ps.PS_PARTKEY, MIN(ps.PS_SUPPLYCOST) AS best_cost
  FROM PARTSUPP ps
  GROUP BY ps.PS_PARTKEY
)
SELECT json_object(
  'cheapest_bolt_supplier', (
    SELECT s.S_NAME FROM PARTSUPP ps
    JOIN min_cost mc ON ps.PS_PARTKEY = mc.PS_PARTKEY AND ps.PS_SUPPLYCOST = mc.best_cost
    JOIN SUPPLIER s ON ps.PS_SUPPKEY = s.S_SUPPKEY
    JOIN PART p ON ps.PS_PARTKEY = p.P_PARTKEY
    WHERE p.P_NAME = 'Bolt'
  ),
  'total_avail', (SELECT SUM(PS_AVAILQTY) FROM PARTSUPP)
);
""",
            "TPC-H 4-table correlated minimum supply-cost join",
        ),
    ], 1):
        solve_sql = f"{tpch_ddl}\n{tpch_seed}\n{query_sql}"
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-sql-0{idx}",
                "split": "train",
                "language": "sqlite",
                "repo": r1,
                "repo_meta": m1,
                "title": f"SQLite lovasoa/TPCH-sqlite {label}",
                "workspace_files": {"solve.sql": solve_sql},
                "run_config": {"entry": "solve.sql"},
            },
        })

    tpch_bf_gold = f"""\
{tpch_ddl}
{tpch_seed}
WITH eu_rev AS (
  SELECT SUM(l.L_EXTENDEDPRICE) AS total
  FROM LINEITEM l
  JOIN SUPPLIER s ON l.L_SUPPKEY = s.S_SUPPKEY
  JOIN NATION n ON s.S_NATIONKEY = n.N_NATIONKEY
  JOIN REGION r ON n.N_REGIONKEY = r.R_REGIONKEY
  WHERE r.R_NAME = 'EUROPE'
)
SELECT CASE WHEN (SELECT total FROM eu_rev) = 1100 THEN 'WAVE40_PASS' ELSE 'FAIL' END;
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-sql-04",
            "split": "train",
            "language": "sqlite",
            "repo": r1,
            "repo_meta": m1,
            "title": "Fix SQLite lovasoa/TPCH-sqlite 4-way join filter predicate",
            "bug_description": "The regional revenue query filters on 'ASIA' instead of 'EUROPE'.",
            "gold_workspace_files": {"solve.sql": tpch_bf_gold},
            "bug_file": "solve.sql",
            "bug_old": "WHERE r.R_NAME = 'EUROPE'",
            "bug_new": "WHERE r.R_NAME = 'ASIA'",
            "run_config": {"entry": "solve.sql"},
            "repair_mode": "json_patch",
        },
    })

    # --- Train 2: NotJoeMartinez/yt-fts (Unlicense) ---
    r2 = "NotJoeMartinez/yt-fts"
    _, m2 = ensure_oss_repo("track_b", r2)
    _ = read_repo_file("track_b", r2, "src/yt_fts/db_utils.py")
    yt_schema = """\
CREATE TABLE Channels (
  channel_id TEXT PRIMARY KEY,
  channel_name TEXT NOT NULL,
  channel_url TEXT NOT NULL
);
CREATE TABLE Videos (
  video_id TEXT PRIMARY KEY,
  video_title TEXT NOT NULL,
  video_url TEXT NOT NULL,
  channel_id TEXT REFERENCES Channels(channel_id),
  video_date TEXT
);
CREATE TABLE Subtitles (
  subtitle_id INTEGER PRIMARY KEY,
  video_id TEXT REFERENCES Videos(video_id),
  start_time TEXT NOT NULL,
  stop_time TEXT,
  text TEXT NOT NULL
);
CREATE TABLE SearchIndex (
  subtitle_id INTEGER PRIMARY KEY,
  lower_text TEXT NOT NULL
);
CREATE TRIGGER Subtitles_ai AFTER INSERT ON Subtitles BEGIN
  INSERT INTO SearchIndex(subtitle_id, lower_text) VALUES (new.subtitle_id, lower(new.text));
END;
INSERT INTO Channels VALUES ('ch1', 'SystemsLab', 'https://ex/c1'), ('ch2', 'CompilerTalks', 'https://ex/c2');
INSERT INTO Videos VALUES
  ('v1', 'SQLite Internals', 'https://ex/v1', 'ch1', '2025-01-01'),
  ('v2', 'WAL & B-Trees', 'https://ex/v2', 'ch1', '2025-02-01'),
  ('v3', 'SSA Optimizations', 'https://ex/v3', 'ch2', '2025-03-01');
INSERT INTO Subtitles VALUES
  (1, 'v1', '00:00:10', '00:00:15', 'SQLite BTree page cache optimization'),
  (2, 'v1', '00:01:00', '00:01:05', 'Write ahead log checkpoint'),
  (3, 'v2', '00:00:20', '00:00:25', 'SQLite WAL frame checksums'),
  (4, 'v3', '00:00:30', '00:00:35', 'Compiler SSA dominance frontier');
"""

    for idx, (query_sql, label) in enumerate([
        (
            """\
SELECT json_object(
  'hits', (SELECT COUNT(*) FROM SearchIndex WHERE lower_text LIKE '%sqlite%'),
  'top_channel', (
    SELECT c.channel_name
    FROM SearchIndex idx
    JOIN Subtitles s ON idx.subtitle_id = s.subtitle_id
    JOIN Videos v ON s.video_id = v.video_id
    JOIN Channels c ON v.channel_id = c.channel_id
    WHERE idx.lower_text LIKE '%sqlite%'
    GROUP BY c.channel_id
    ORDER BY COUNT(*) DESC LIMIT 1
  )
);
""",
            "yt-fts trigger-maintained search index + 4-way channel ranking join",
        ),
        (
            """\
WITH per_video AS (
  SELECT v.video_id, c.channel_name, COUNT(s.subtitle_id) AS sub_cnt
  FROM Videos v
  JOIN Channels c ON v.channel_id = c.channel_id
  LEFT JOIN Subtitles s ON s.video_id = v.video_id
  GROUP BY v.video_id
)
SELECT json_object(
  'videos', (SELECT COUNT(*) FROM per_video),
  'max_subs', (SELECT MAX(sub_cnt) FROM per_video),
  'systems_subs', (SELECT SUM(sub_cnt) FROM per_video WHERE channel_name = 'SystemsLab')
);
""",
            "yt-fts multi-join video subtitle aggregation",
        ),
        (
            """\
SELECT json_object(
  'wal_video', (
    SELECT v.video_title
    FROM SearchIndex idx
    JOIN Subtitles s ON idx.subtitle_id = s.subtitle_id
    JOIN Videos v ON s.video_id = v.video_id
    WHERE idx.lower_text LIKE '%wal%'
    LIMIT 1
  ),
  'total_subtitles', (SELECT COUNT(*) FROM Subtitles)
);
""",
            "yt-fts search index joined back to Videos",
        ),
    ], 5):
        specs.append({
            "kind": "exec",
            "split": "train",
            "kwargs": {
                "task_id": f"w40-b-sql-0{idx}",
                "split": "train",
                "language": "sqlite",
                "repo": r2,
                "repo_meta": m2,
                "title": f"SQLite NotJoeMartinez/yt-fts {label}",
                "workspace_files": {"solve.sql": f"{yt_schema}\n{query_sql}"},
                "run_config": {"entry": "solve.sql"},
            },
        })

    yt_bf_gold = f"""\
{yt_schema}
SELECT CASE WHEN (
  SELECT COUNT(*) FROM SearchIndex idx
  JOIN Subtitles s ON idx.subtitle_id = s.subtitle_id
  JOIN Videos v ON s.video_id = v.video_id
  WHERE idx.lower_text LIKE '%sqlite%' AND v.channel_id = 'ch1'
) = 2 THEN 'WAVE40_PASS' ELSE 'FAIL' END;
"""
    specs.append({
        "kind": "bugfix",
        "split": "train",
        "kwargs": {
            "task_id": "w40-b-sql-08",
            "split": "train",
            "language": "sqlite",
            "repo": r2,
            "repo_meta": m2,
            "title": "Fix SQLite NotJoeMartinez/yt-fts SearchIndex join key",
            "bug_description": "The search query joins SearchIndex.subtitle_id against Subtitles.video_id instead of subtitle_id.",
            "gold_workspace_files": {"solve.sql": yt_bf_gold},
            "bug_file": "solve.sql",
            "bug_old": "JOIN Subtitles s ON idx.subtitle_id = s.subtitle_id",
            "bug_new": "JOIN Subtitles s ON idx.subtitle_id = s.video_id",
            "run_config": {"entry": "solve.sql"},
            "repair_mode": "json_patch",
        },
    })

    # --- Eval 1: siara-cc/sakila_sqlite3 (BSD-2-Clause) ---
    re1 = "siara-cc/sakila_sqlite3"
    rdir_ev, me1 = ensure_oss_repo("track_b", re1)
    conn = sqlite3.connect(str(rdir_ev / "sakila.db"))
    try:
        sakila_ddls = [
            row[0] + ";"
            for row in conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' "
                "AND name IN ('actor','film','film_actor','category','film_category') ORDER BY name"
            ).fetchall()
        ]
    finally:
        conn.close()
    sakila_schema = "\n".join(sakila_ddls) + """
INSERT INTO actor(actor_id, first_name, last_name, last_update) VALUES
  (1, 'ADA', 'LOVELACE', '2025-01-01'), (2, 'ALAN', 'TURING', '2025-01-01');
INSERT INTO category(category_id, name, last_update) VALUES
  (1, 'Sci-Fi', '2025-01-01'), (2, 'Drama', '2025-01-01');
INSERT INTO film(film_id, title, language_id, rental_duration, rental_rate, replacement_cost, last_update) VALUES
  (10, 'COMPUTE ONE', 1, 3, 4.99, 19.99, '2025-01-01'),
  (11, 'ENIGMA RUN', 1, 5, 2.99, 14.99, '2025-01-01'),
  (12, 'LOGIC GATE', 1, 4, 3.99, 12.99, '2025-01-01');
INSERT INTO film_actor VALUES (1, 10, '2025-01-01'), (1, 12, '2025-01-01'), (2, 11, '2025-01-01'), (2, 12, '2025-01-01');
INSERT INTO film_category VALUES (10, 1, '2025-01-01'), (11, 2, '2025-01-01'), (12, 1, '2025-01-01');
"""

    sakila_q1 = """\
WITH cat_stats AS (
  SELECT c.name AS cat,
         COUNT(DISTINCT fa.actor_id) AS distinct_actors,
         ROUND(SUM(f.rental_rate), 2) AS rate_sum
  FROM category c
  JOIN film_category fc ON c.category_id = fc.category_id
  JOIN film f ON fc.film_id = f.film_id
  JOIN film_actor fa ON f.film_id = fa.film_id
  GROUP BY c.name
)
SELECT json_object(
  'top_cat', (SELECT cat FROM cat_stats ORDER BY rate_sum DESC LIMIT 1),
  'top_actors', (SELECT distinct_actors FROM cat_stats ORDER BY rate_sum DESC LIMIT 1),
  'top_rate_sum', (SELECT rate_sum FROM cat_stats ORDER BY rate_sum DESC LIMIT 1)
);
"""
    specs.append({
        "kind": "exec",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-sql-ev01",
            "split": "eval",
            "language": "sqlite",
            "repo": re1,
            "repo_meta": me1,
            "title": "SQLite siara-cc/sakila_sqlite3 4-table category actor aggregation",
            "workspace_files": {"solve.sql": f"{sakila_schema}\n{sakila_q1}"},
            "run_config": {"entry": "solve.sql"},
        },
    })

    sakila_bf_gold = f"""\
{sakila_schema}
SELECT CASE WHEN (
  SELECT COUNT(*) FROM film f
  JOIN film_category fc ON f.film_id = fc.film_id
  JOIN category c ON fc.category_id = c.category_id
  WHERE c.name = 'Sci-Fi'
) = 2 THEN 'WAVE40_PASS' ELSE 'FAIL' END;
"""
    specs.append({
        "kind": "bugfix",
        "split": "eval",
        "kwargs": {
            "task_id": "w40-b-sql-ev02",
            "split": "eval",
            "language": "sqlite",
            "repo": re1,
            "repo_meta": me1,
            "title": "Fix SQLite siara-cc/sakila_sqlite3 category join condition",
            "bug_description": "The film-to-category join compares film_id against category_id.",
            "gold_workspace_files": {"solve.sql": sakila_bf_gold},
            "bug_file": "solve.sql",
            "bug_old": "JOIN category c ON fc.category_id = c.category_id",
            "bug_new": "JOIN category c ON fc.film_id = c.category_id",
            "run_config": {"entry": "solve.sql"},
            "repair_mode": "json_patch",
        },
    })

    return specs


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest all Track B hard-paradigm rows across 7 paradigms and 22 disjoint permissive OSS repos."""
    all_specs: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, fn in (
        ("prolog", _prolog_specs),
        ("forth", _forth_specs),
        ("ocaml", _ocaml_specs),
        ("erlang", _erlang_specs),
        ("verilog", _verilog_specs),
        ("jq", _jq_specs),
        ("sqlite", _sqlite_specs),
    ):
        try:
            all_specs.extend(fn())
        except Exception as exc:
            errors.append({"task_id": f"track_b:{label}", "error": f"{type(exc).__name__}: {exc}"})

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for spec in all_specs:
        tid = spec["kwargs"]["task_id"]
        try:
            row = _run_spec(spec)
            if spec["split"] == "eval":
                eval_rows.append(row)
            else:
                train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": tid, "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
