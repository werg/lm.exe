"""Track 8D — 8 Concise Wave-31/34-Style Functional/Logic/Stack & FS-Delta Tasks (6 train / 2 dev).

Runtime: `dispatch_unified_verifier` (`single_train.jsonl`: 6, `single_dev.jsonl`: 2).
Composition:
  - 8D-01 (train, Prolog,  `wave31_native_bugfix` via `swipl`):           `ichiban/prolog`
  - 8D-02 (train, Forth,   `wave31_native_bugfix` via `gforth`):          `zevv/zforth`
  - 8D-03 (train, OCaml,   `wave31_native_bugfix` via `ocamlc`):          `janestreet/stdio`
  - 8D-04 (train, Erlang,  `wave31_native_bugfix` via `erlc`+`escript`):  `seth/pooler`
  - 8D-05 (train, Prolog,  `wave31_exec_json`     via `swipl` oracle):    `tau-prolog/tau-prolog`
  - 8D-06 (train, JS/CLI,  `neural_filesystem_delta` via `node` oracle):  `cacjs/cac`
  - 8D-07 (dev,   OCaml,   `wave31_native_bugfix` via `ocamlc`):          `mirage/ocaml-cstruct`
  - 8D-08 (dev,   JS/CLI,  `neural_filesystem_delta` via `node` oracle):  `sindresorhus/del`

Every task is 100% live-verified via `dispatch_unified_verifier(row, pred_text)`:
  - 8/8 GOLD PASS + 8/8 corrupted NEG REJECT!
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from stage8b_wave8_common import (
    LINEAGE,
    TRACK8D_NAME,
    clone_strict_oss_repo,
    collect_text_snippets,
    normalize_repo_url,
    rss_mib,
    slug_id,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multimodal.apply_world import world_delta


def _capture_fs_tree(root: Path) -> dict[str, dict[str, str]]:
    """Capture normalized relative POSIX filesystem tree compatible with `apply_world._world`."""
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


def mine_track_8d(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 8 Track 8D tasks (6 train / 2 dev) via dispatch_unified_verifier."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 8D] Mining 8 Wave-31/34 Functional/Logic/Stack & FS-Delta Tasks (6 train / 2 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 8D-01 (train, Prolog, wave31_native_bugfix): ichiban/prolog
    # -------------------------------------------------------------------------
    slug = "ichiban/prolog"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".pl", ".go"), max_files=1, max_chars_per_file=1400, preferred_names=("bootstrap.pl", "engine"))
        up_key, up_txt = next(iter(up.items()))
        buggy_pl = r"""% Dependency graph reachability and cycle detector
edge(app, auth).
edge(auth, crypto).
edge(app, cache).
edge(cache, net).
edge(net, crypto).
edge(cyc_a, cyc_b).
edge(cyc_b, cyc_c).
edge(cyc_c, cyc_a).
edge(hub, cyc_b).

reachable(X, Y) :-
    reachable_acc(X, Y, [X]).

reachable_acc(X, Y, _Visited) :-
    edge(X, Y).
reachable_acc(X, Y, Visited) :-
    edge(X, Z),
    member(Z, Visited),
    reachable_acc(Z, Y, Visited).

has_cycle(Start) :-
    edge(Start, Next),
    reachable_acc(Next, Start, [Start]).

reachable_set(Start, Sorted) :-
    findall(T, reachable(Start, T), Raw),
    sort(Raw, Sorted).
"""
        gold_pl = r"""% Dependency graph reachability and cycle detector
edge(app, auth).
edge(auth, crypto).
edge(app, cache).
edge(cache, net).
edge(net, crypto).
edge(cyc_a, cyc_b).
edge(cyc_b, cyc_c).
edge(cyc_c, cyc_a).
edge(hub, cyc_b).

reachable(X, Y) :-
    reachable_acc(X, Y, [X]).

reachable_acc(X, Y, _Visited) :-
    edge(X, Y).
reachable_acc(X, Y, Visited) :-
    edge(X, Z),
    \+ member(Z, Visited),
    reachable_acc(Z, Y, [Z|Visited]).

has_cycle(Start) :-
    edge(Start, Next),
    reachable_acc(Next, Start, [Next]).

reachable_set(Start, Sorted) :-
    findall(T, reachable(Start, T), Raw),
    sort(Raw, Sorted).
"""
        test_pl = r""":- consult('resolver.pl').

main :-
    reachable_set(app, R1),
    R1 == [auth, cache, crypto, net],
    \+ has_cycle(app),
    has_cycle(cyc_a),
    has_cycle(cyc_b),
    reachable_set(cyc_a, R2),
    R2 == [cyc_a, cyc_b, cyc_c],
    reachable_set(hub, R3),
    R3 == [cyc_a, cyc_b, cyc_c],
    writeln('WAVE31_PASS').
"""
        tid = f"s8b-w8-t8d-01-prolog-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Prolog repair engine. Return ONLY the complete repaired `resolver.pl` inside a single ```prolog ... ``` code block."
        usr_p = (
            f"Repair the cyclic-graph traversal defect in `resolver.pl` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```\n{up_txt[:800]}\n```\n\n"
            f"### `resolver.pl` (current)\n```prolog\n{buggy_pl}```\n\n"
            f"### `run_tests.pl`\n```prolog\n{test_pl}```\n\n"
            "Fix `resolver.pl` so `run_tests.pl` terminates cleanly on cyclic subgraphs and prints `WAVE31_PASS`."
        )
        gold_ans = f"```prolog\n{gold_pl}```"
        neg_ans = f"```prolog\n{buggy_pl}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK8D_NAME, "subtrack": "prolog_bugfix",
            "language": "prolog", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "prolog", "bug_file": "resolver.pl",
                "workspace_files": {"resolver.pl": buggy_pl, "run_tests.pl": test_pl},
                "run_config": {"entry": "run_tests.pl", "goal": "main", "timeout_s": 5},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "prolog_bugfix", "split": "train", "language": "prolog", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [8D 01/08] train prolog {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-02 (train, Forth, wave31_native_bugfix): zevv/zforth
    # -------------------------------------------------------------------------
    slug = "zevv/zforth"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".zf", ".c", ".h"), max_files=1, max_chars_per_file=1400, preferred_names=("core.zf", "zforth"))
        up_key, up_txt = next(iter(up.items()))
        buggy_fs = r"""\ Modular exponentiation and GCD utilities
variable mp-mod

: gcd ( a b -- g )
  begin dup 0<> while
    tuck mod
  repeat drop ;

: modmul ( a b -- r )
  * mp-mod @ mod ;

: modpow ( base exp mod -- r )
  mp-mod !
  1 -rot                  ( acc base exp )
  begin dup 0> while
    dup 1 and if
      >r swap dup modmul swap r>
    then
    2/
    >r dup modmul r>
  repeat
  drop drop ;
"""
        gold_fs = r"""\ Modular exponentiation and GCD utilities
variable mp-mod

: gcd ( a b -- g )
  begin dup 0<> while
    tuck mod
  repeat drop ;

: modmul ( a b -- r )
  * mp-mod @ mod ;

: modpow ( base exp mod -- r )
  mp-mod !
  1 -rot                  ( acc base exp )
  begin dup 0> while
    dup 1 and if
      >r tuck modmul swap r>
    then
    2/
    >r dup modmul r>
  repeat
  drop drop ;
"""
        test_fs = r"""include arith.fs

: assert-eq ( actual expected -- )
  <> if ." FAIL" cr 1 (bye) then ;

: run-tests
  48 18 gcd 6 assert-eq
  1071 462 gcd 21 assert-eq
  2 10 1000 modpow 24 assert-eq
  3 13 100 modpow 23 assert-eq
  7 5 13 modpow 11 assert-eq
  5 0 7 modpow 1 assert-eq
  ." WAVE31_PASS" cr ;

run-tests
bye
"""
        tid = f"s8b-w8-t8d-02-forth-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Forth repair engine. Return ONLY the complete repaired `arith.fs` inside a single ```forth ... ``` code block."
        usr_p = (
            f"Repair `modpow ( base exp mod -- r )` in `arith.fs` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```\n{up_txt[:800]}\n```\n\n"
            f"### `arith.fs` (current)\n```forth\n{buggy_fs}```\n\n"
            f"### `test_arith.fs`\n```forth\n{test_fs}```\n\n"
            "Fix `arith.fs` so `gforth test_arith.fs` passes every assertion and prints `WAVE31_PASS`."
        )
        gold_ans = f"```forth\n{gold_fs}```"
        neg_ans = f"```forth\n{buggy_fs}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK8D_NAME, "subtrack": "forth_bugfix",
            "language": "forth", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "forth", "bug_file": "arith.fs",
                "workspace_files": {"arith.fs": buggy_fs, "test_arith.fs": test_fs},
                "run_config": {"entry": "test_arith.fs", "timeout_s": 5},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "forth_bugfix", "split": "train", "language": "forth", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [8D 02/08] train forth  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-03 (train, OCaml, wave31_native_bugfix): janestreet/stdio
    # -------------------------------------------------------------------------
    slug = "janestreet/stdio"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ml", ".mli"), max_files=1, max_chars_per_file=1400, preferred_names=("in_channel", "stdio"))
        up_key, up_txt = next(iter(up.items()))
        buggy_ml = r"""type event = { account : string; delta : int }

type summary = {
  account : string;
  balance : int;
  peak : int;
  count : int;
}

let update_map acc (ev : event) =
  let cur =
    match List.assoc_opt ev.account acc with
    | Some s -> s
    | None -> { account = ev.account; balance = 0; peak = 0; count = 0 }
  in
  let nb = cur.balance + ev.delta in
  let ns = { account = ev.account; balance = nb; peak = nb; count = cur.count + 1 } in
  (ev.account, ns) :: acc

let summarize events =
  let tbl = List.fold_left update_map [] events in
  let items = List.map snd tbl in
  List.sort (fun a b -> String.compare a.account b.account) items
"""
        gold_ml = r"""type event = { account : string; delta : int }

type summary = {
  account : string;
  balance : int;
  peak : int;
  count : int;
}

let update_map acc (ev : event) =
  let cur =
    match List.assoc_opt ev.account acc with
    | Some s -> s
    | None -> { account = ev.account; balance = 0; peak = 0; count = 0 }
  in
  let nb = cur.balance + ev.delta in
  let np = if nb > cur.peak then nb else cur.peak in
  let ns = { account = ev.account; balance = nb; peak = np; count = cur.count + 1 } in
  let rest = List.remove_assoc ev.account acc in
  (ev.account, ns) :: rest

let summarize events =
  let tbl = List.fold_left update_map [] events in
  let items = List.map snd tbl in
  List.sort (fun a b -> String.compare a.account b.account) items
"""
        test_ml = r"""let () =
  let open Ledger in
  let evs = [
    { account = "ops"; delta = 100 };
    { account = "eng"; delta = 50 };
    { account = "ops"; delta = -40 };
    { account = "eng"; delta = 30 };
    { account = "ops"; delta = 20 };
  ] in
  let res = summarize evs in
  assert (List.length res = 2);
  let eng = List.nth res 0 in
  let ops = List.nth res 1 in
  assert (eng.account = "eng" && eng.balance = 80 && eng.peak = 80 && eng.count = 2);
  assert (ops.account = "ops" && ops.balance = 80 && ops.peak = 100 && ops.count = 3);
  print_endline "WAVE31_PASS"
"""
        tid = f"s8b-w8-t8d-03-ocaml-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise OCaml repair engine. Return ONLY the complete repaired `ledger.ml` inside a single ```ocaml ... ``` code block."
        usr_p = (
            f"Repair the account ledger aggregator in `ledger.ml` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```ocaml\n{up_txt[:800]}\n```\n\n"
            f"### `ledger.ml` (current)\n```ocaml\n{buggy_ml}```\n\n"
            f"### `test_ledger.ml`\n```ocaml\n{test_ml}```\n\n"
            "Fix `ledger.ml` so `ocamlc ledger.ml test_ledger.ml` compiles cleanly and prints `WAVE31_PASS`."
        )
        gold_ans = f"```ocaml\n{gold_ml}```"
        neg_ans = f"```ocaml\n{buggy_ml}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK8D_NAME, "subtrack": "ocaml_bugfix",
            "language": "ocaml", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "ocaml", "bug_file": "ledger.ml",
                "workspace_files": {"ledger.ml": buggy_ml, "test_ledger.ml": test_ml},
                "run_config": {"entry": "test_ledger.ml", "mode": "ocamlc", "compile_sources": ["ledger.ml", "test_ledger.ml"], "timeout_s": 8},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "ocaml_bugfix", "split": "train", "language": "ocaml", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [8D 03/08] train ocaml  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-04 (train, Erlang, wave31_native_bugfix): seth/pooler
    # -------------------------------------------------------------------------
    slug = "seth/pooler"
    with clone_strict_oss_repo(slug, "Apache-2.0", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".erl", ".hrl"), max_files=1, max_chars_per_file=1400, preferred_names=("pooler.erl",))
        up_key, up_txt = next(iter(up.items()))
        buggy_erl = r"""-module(pool_fsm).
-export([new/1, checkout/1, checkin/2, stats/1]).

new(Workers) ->
    #{free => Workers, busy => []}.

checkout(#{free := []} = State) ->
    {no_members, State};
checkout(#{free := [W | Rest], busy := Busy}) ->
    {W, #{free => Rest, busy => [W | Busy]}}.

checkin(W, #{free := Free, busy := Busy} = State) ->
    case lists:member(W, Busy) of
        false ->
            {error, not_busy, State};
        true ->
            {ok, #{free => [W | Free], busy => Busy}}
    end.

stats(#{free := Free, busy := Busy}) ->
    {length(Free), length(Busy)}.
"""
        gold_erl = r"""-module(pool_fsm).
-export([new/1, checkout/1, checkin/2, stats/1]).

new(Workers) ->
    #{free => Workers, busy => []}.

checkout(#{free := []} = State) ->
    {no_members, State};
checkout(#{free := [W | Rest], busy := Busy}) ->
    {W, #{free => Rest, busy => [W | Busy]}}.

checkin(W, #{free := Free, busy := Busy} = State) ->
    case lists:member(W, Busy) of
        false ->
            {error, not_busy, State};
        true ->
            {ok, #{free => Free ++ [W], busy => lists:delete(W, Busy)}}
    end.

stats(#{free := Free, busy := Busy}) ->
    {length(Free), length(Busy)}.
"""
        test_escript = r"""#!/usr/bin/env escript
main(_) ->
    S0 = pool_fsm:new([w1, w2]),
    {w1, S1} = pool_fsm:checkout(S0),
    {1, 1} = pool_fsm:stats(S1),
    {ok, S2} = pool_fsm:checkin(w1, S1),
    {2, 0} = pool_fsm:stats(S2),
    {error, not_busy, S2} = pool_fsm:checkin(w1, S2),
    {w2, S3} = pool_fsm:checkout(S2),
    {w1, S4} = pool_fsm:checkout(S3),
    {no_members, S4} = pool_fsm:checkout(S4),
    io:format("WAVE31_PASS~n").
"""
        tid = f"s8b-w8-t8d-04-erlang-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Erlang repair engine. Return ONLY the complete repaired `pool_fsm.erl` inside a single ```erlang ... ``` code block."
        usr_p = (
            f"Repair the FIFO worker-pool state machine in `pool_fsm.erl` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```erlang\n{up_txt[:800]}\n```\n\n"
            f"### `pool_fsm.erl` (current)\n```erlang\n{buggy_erl}```\n\n"
            f"### `test_pool.escript`\n```erlang\n{test_escript}```\n\n"
            "Fix `pool_fsm.erl` so `erlc pool_fsm.erl && escript test_pool.escript` prints `WAVE31_PASS`."
        )
        gold_ans = f"```erlang\n{gold_erl}```"
        neg_ans = f"```erlang\n{buggy_erl}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK8D_NAME, "subtrack": "erlang_bugfix",
            "language": "erlang", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "erlang", "bug_file": "pool_fsm.erl",
                "workspace_files": {"pool_fsm.erl": buggy_erl, "test_pool.escript": test_escript},
                "run_config": {"entry": "test_pool.escript", "compile_erls": ["pool_fsm.erl"], "timeout_s": 8},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "erlang_bugfix", "split": "train", "language": "erlang", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [8D 04/08] train erlang {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-05 (train, Prolog, wave31_exec_json via swipl oracle): tau-prolog/tau-prolog
    # -------------------------------------------------------------------------
    slug = "tau-prolog/tau-prolog"
    with clone_strict_oss_repo(slug, "BSD-3-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js", ".pl"), max_files=1, max_chars_per_file=1200, preferred_names=("lists.js", "core.js"))
        up_key, up_txt = next(iter(up.items()))
        prolog_prog = r"""cost(a, b, 3).
cost(b, c, 4).
cost(a, d, 2).
cost(d, c, 6).
cost(c, e, 5).
cost(b, e, 11).

path(X, Y, [X, Y], C) :- cost(X, Y, C).
path(X, Y, [X | Rest], C) :-
    cost(X, Z, C1),
    path(Z, Y, Rest, C2),
    C is C1 + C2.

solve :-
    findall(C-P, path(a, e, P, C), Pairs),
    keysort(Pairs, Sorted),
    Sorted = [BestCost-BestPath | _],
    length(Sorted, NumPaths),
    findall(C, member(C-_, Sorted), AllCosts),
    sum_list(AllCosts, TotalCost),
    format('{"best_cost":~w,"best_path":~q,"num_paths":~w,"all_costs":~w,"total_cost":~w}~n',
           [BestCost, BestPath, NumPaths, AllCosts, TotalCost]).
"""
        with tempfile.TemporaryDirectory(prefix="w8_pl_") as td:
            pl_f = Path(td) / "prog.pl"
            pl_f.write_text(prolog_prog, encoding="utf-8")
            out_s = subprocess.check_output(
                ["swipl", "-q", "-f", "none", "-s", str(pl_f), "-g", "(solve -> halt(0) ; halt(1))", "-t", "halt(1)"],
                text=True, timeout=10,
            ).strip()
        # Prolog ~q prints atoms without double quotes, convert atom list cleanly
        raw_fixed = out_s.replace("[a,b,c,e]", '["a","b","c","e"]')
        expected = json.loads(raw_fixed)
        gold_json = json.dumps(expected, separators=(",", ":"))
        neg_json = json.dumps({**expected, "best_cost": expected["best_cost"] + 1}, separators=(",", ":"))
        tid = f"s8b-w8-t8d-05-pljson-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise Prolog execution engine. Trace all backtracking derivations and output ONLY the exact JSON result."
        usr_p = (
            f"Execute the Prolog program below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`) "
            "and return ONLY a JSON object with keys `best_cost`, `best_path` (array of node name strings), `num_paths`, `all_costs`, `total_cost`.\n\n"
            f"```prolog\n{prolog_prog}```\n"
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK8D_NAME, "subtrack": "prolog_exec_json",
            "language": "prolog", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {"kind": "wave31_exec_json", "language": "prolog", "expectedOutput": expected, "float_tol": 1e-6},
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "prolog_exec_json", "split": "train", "language": "prolog", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [8D 05/08] train pljson {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-06 (train, JS/CLI, neural_filesystem_delta via node oracle): cacjs/cac
    # -------------------------------------------------------------------------
    slug = "cacjs/cac"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=1, max_chars_per_file=1200, preferred_names=("CAC.ts", "Command.ts", "index"))
        up_key, up_txt = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const cfg = JSON.parse(fs.readFileSync("config/build.json", "utf8"));
const entries = fs.readdirSync("src").sort();
fs.mkdirSync("dist", { recursive: true });
const manifest = { env: cfg.env, version: cfg.version, files: [] };
for (const name of entries) {
  if (!name.endsWith(".txt")) continue;
  const body = fs.readFileSync(path.join("src", name), "utf8").trim();
  const outName = name.replace(/\.txt$/, ".out");
  const transformed = `[${cfg.env}:${cfg.version}] ${body.toUpperCase()}\n`;
  fs.writeFileSync(path.join("dist", outName), transformed, "utf8");
  manifest.files.push({ name: outName, bytes: Buffer.byteLength(transformed, "utf8") });
}
fs.writeFileSync("dist/manifest.json", JSON.stringify(manifest) + "\n", "utf8");
console.log(`BUILT ${manifest.files.length} files for ${cfg.env}`);
'''
        init_tree: dict[str, dict[str, str]] = {
            "cli.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "config": {"kind": "directory", "mode": "0755"},
            "config/build.json": {"kind": "file", "mode": "0644", "content": '{"env":"prod","version":"2.1"}\n'},
            "src": {"kind": "directory", "mode": "0755"},
            "src/alpha.txt": {"kind": "file", "mode": "0644", "content": "hello world\n"},
            "src/beta.txt": {"kind": "file", "mode": "0644", "content": "delta check\n"},
            "src/ignore.md": {"kind": "file", "mode": "0644", "content": "skip me\n"},
        }
        with tempfile.TemporaryDirectory(prefix="w8_fs1_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "cli.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_obj = {**exp_fields_obj, "changes": changes}
        gold_json = json.dumps(gold_obj, separators=(",", ":"))
        neg_obj = {**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "dist/manifest.json"}}
        neg_json = json.dumps(neg_obj, separators=(",", ":"))
        tid = f"s8b-w8-t8d-06-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node cli.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}` where `changes` contains ONLY added/modified paths "
            "(each as `{kind:\"directory\",mode:\"0755\"}` or `{kind:\"file\",mode:\"0644\",content:\"...\"}`) or `null` for deleted paths."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK8D_NAME, "subtrack": "fs_delta_cli_build",
            "language": "javascript", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {
                "kind": "neural_filesystem_delta",
                "initial_tree": init_tree,
                "final_tree": final_tree,
                "response_fields": ["exit", "stdout", "stderr", "changes"],
                "expected_fields": json.dumps(exp_fields_obj, separators=(",", ":")),
            },
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "fs_delta_cli_build", "split": "train", "language": "javascript", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes)})
        print(f"  [8D 06/08] train fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-07 (dev, OCaml, wave31_native_bugfix): mirage/ocaml-cstruct
    # -------------------------------------------------------------------------
    slug = "mirage/ocaml-cstruct"
    with clone_strict_oss_repo(slug, "ISC", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ml", ".mli"), max_files=1, max_chars_per_file=1400, preferred_names=("cstruct.ml", "cstruct.mli"))
        up_key, up_txt = next(iter(up.items()))
        buggy_ml = r"""let get_be_u16 buf off =
  let hi = Char.code (Bytes.get buf off) in
  let lo = Char.code (Bytes.get buf (off + 1)) in
  (lo lsl 8) lor hi

let set_be_u16 buf off v =
  Bytes.set buf off (Char.chr ((v lsr 8) land 0xff));
  Bytes.set buf (off + 1) (Char.chr (v land 0xff))

let checksum bytes =
  let n = Bytes.length bytes in
  let rec loop i acc =
    if i >= n then acc land 0xffff
    else
      let b = Char.code (Bytes.get bytes i) in
      loop (i + 1) (((acc lsl 1) lxor b) land 0xffff)
  in
  loop 0 0

let encode_frame ~tag ~payload =
  let plen = String.length payload in
  let buf = Bytes.create (6 + plen) in
  set_be_u16 buf 0 tag;
  set_be_u16 buf 2 plen;
  Bytes.blit_string payload 0 buf 4 plen;
  let body = Bytes.sub buf 0 (4 + plen) in
  let csum = checksum body in
  set_be_u16 buf (4 + plen) csum;
  buf

let decode_frame buf =
  let tag = get_be_u16 buf 0 in
  let plen = get_be_u16 buf 2 in
  if Bytes.length buf <> 6 + plen then Error "bad_len"
  else
    let body = Bytes.sub buf 0 (4 + plen) in
    let want = get_be_u16 buf (4 + plen) in
    if checksum body <> want then Error "bad_csum"
    else Ok (tag, Bytes.sub_string buf 4 plen)
"""
        gold_ml = r"""let get_be_u16 buf off =
  let hi = Char.code (Bytes.get buf off) in
  let lo = Char.code (Bytes.get buf (off + 1)) in
  (hi lsl 8) lor lo

let set_be_u16 buf off v =
  Bytes.set buf off (Char.chr ((v lsr 8) land 0xff));
  Bytes.set buf (off + 1) (Char.chr (v land 0xff))

let checksum bytes =
  let n = Bytes.length bytes in
  let rec loop i acc =
    if i >= n then acc land 0xffff
    else
      let b = Char.code (Bytes.get bytes i) in
      loop (i + 1) (((acc lsl 1) lxor b) land 0xffff)
  in
  loop 0 0

let encode_frame ~tag ~payload =
  let plen = String.length payload in
  let buf = Bytes.create (6 + plen) in
  set_be_u16 buf 0 tag;
  set_be_u16 buf 2 plen;
  Bytes.blit_string payload 0 buf 4 plen;
  let body = Bytes.sub buf 0 (4 + plen) in
  let csum = checksum body in
  set_be_u16 buf (4 + plen) csum;
  buf

let decode_frame buf =
  let tag = get_be_u16 buf 0 in
  let plen = get_be_u16 buf 2 in
  if Bytes.length buf <> 6 + plen then Error "bad_len"
  else
    let body = Bytes.sub buf 0 (4 + plen) in
    let want = get_be_u16 buf (4 + plen) in
    if checksum body <> want then Error "bad_csum"
    else Ok (tag, Bytes.sub_string buf 4 plen)
"""
        test_ml = r"""let () =
  let f1 = Codec.encode_frame ~tag:0x1234 ~payload:"mirage-os" in
  (match Codec.decode_frame f1 with
   | Ok (0x1234, "mirage-os") -> ()
   | _ -> failwith "f1 failed");
  let f2 = Codec.encode_frame ~tag:0x00ff ~payload:"ab" in
  (match Codec.decode_frame f2 with
   | Ok (0x00ff, "ab") -> ()
   | _ -> failwith "f2 failed");
  Bytes.set f2 4 'Z';
  (match Codec.decode_frame f2 with
   | Error "bad_csum" -> ()
   | _ -> failwith "corrupt check failed");
  print_endline "WAVE31_PASS"
"""
        tid = f"s8b-w8-t8d-07-ocaml-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise OCaml repair engine. Return ONLY the complete repaired `codec.ml` inside a single ```ocaml ... ``` code block."
        usr_p = (
            f"Repair the big-endian binary frame codec in `codec.ml` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```ocaml\n{up_txt[:800]}\n```\n\n"
            f"### `codec.ml` (current)\n```ocaml\n{buggy_ml}```\n\n"
            f"### `test_codec.ml`\n```ocaml\n{test_ml}```\n\n"
            "Fix `codec.ml` so `ocamlc codec.ml test_codec.ml` compiles cleanly and prints `WAVE31_PASS`."
        )
        gold_ans = f"```ocaml\n{gold_ml}```"
        neg_ans = f"```ocaml\n{buggy_ml}```"
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK8D_NAME, "subtrack": "ocaml_binary_codec",
            "language": "ocaml", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "ocaml", "bug_file": "codec.ml",
                "workspace_files": {"codec.ml": buggy_ml, "test_codec.ml": test_ml},
                "run_config": {"entry": "test_codec.ml", "mode": "ocamlc", "compile_sources": ["codec.ml", "test_codec.ml"], "timeout_s": 8},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "ocaml_binary_codec", "split": "dev", "language": "ocaml", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [8D 07/08] dev   ocaml  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 8D-08 (dev, JS/CLI, neural_filesystem_delta with deletions + adds): sindresorhus/del
    # -------------------------------------------------------------------------
    slug = "sindresorhus/del"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js", ".ts"), max_files=1, max_chars_per_file=1200, preferred_names=("index.js", "index.d.ts"))
        up_key, up_txt = next(iter(up.items()))
        clean_js = r'''const fs = require("fs");
const path = require("path");

const removed = [];
const kept = [];
for (const name of fs.readdirSync("work").sort()) {
  const full = path.join("work", name);
  if (name.endsWith(".tmp") || name.endsWith(".bak")) {
    fs.unlinkSync(full);
    removed.push(full);
  } else {
    kept.push(full);
  }
}
const state = JSON.parse(fs.readFileSync("work/state.json", "utf8"));
state.cleaned = true;
state.removedCount = removed.length;
fs.writeFileSync("work/state.json", JSON.stringify(state) + "\n", "utf8");
fs.mkdirSync("audit", { recursive: true });
fs.writeFileSync("audit/report.json", JSON.stringify({ removed, kept }) + "\n", "utf8");
console.log(`REMOVED=${removed.length} KEPT=${kept.length}`);
'''
        init_tree = {
            "clean.js": {"kind": "file", "mode": "0644", "content": clean_js},
            "work": {"kind": "directory", "mode": "0755"},
            "work/a.tmp": {"kind": "file", "mode": "0644", "content": "scratch1\n"},
            "work/b.bak": {"kind": "file", "mode": "0644", "content": "backup\n"},
            "work/data.csv": {"kind": "file", "mode": "0644", "content": "k,v\n1,2\n"},
            "work/state.json": {"kind": "file", "mode": "0644", "content": '{"cleaned":false,"removedCount":0}\n'},
        }
        with tempfile.TemporaryDirectory(prefix="w8_fs2_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "clean.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        assert changes.get("work/a.tmp") is None and "work/a.tmp" in changes
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_obj = {**exp_fields_obj, "changes": changes}
        gold_json = json.dumps(gold_obj, separators=(",", ":"))
        neg_changes = dict(changes)
        neg_changes.pop("work/a.tmp", None)
        neg_json = json.dumps({**exp_fields_obj, "changes": neg_changes}, separators=(",", ":"))
        tid = f"s8b-w8-t8d-08-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted (`null`) relative paths."
        usr_p = (
            f"Execute `node clean.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}` where deleted files are mapped to `null`, "
            "created directories to `{kind:\"directory\",mode:\"0755\"}`, and added/modified files to `{kind:\"file\",mode:\"0644\",content:\"...\"}`."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK8D_NAME, "subtrack": "fs_delta_cli_cleanup",
            "language": "javascript", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {
                "kind": "neural_filesystem_delta",
                "initial_tree": init_tree,
                "final_tree": final_tree,
                "response_fields": ["exit", "stdout", "stderr", "changes"],
                "expected_fields": json.dumps(exp_fields_obj, separators=(",", ":")),
            },
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "8D", "subtrack": "fs_delta_cli_cleanup", "split": "dev", "language": "javascript", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes)})
        print(f"  [8D 08/08] dev   fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return train_rows, dev_rows, verif_log
