"""Track 9D — 10 Deep Causal `<state_note>`, Multi-Window Handover & Stateful Multi-File Execution Tasks (7 train / 3 dev).

Runtime: `dispatch_unified_verifier` (`single_train.jsonl`: 7, `single_dev.jsonl`: 3).
Composition:
  - 4 Deep Causal `<state_note>` & Multi-Window Handover Protocol/DB/State-Machine tasks (`wave30_exec_json`, 3 train / 1 dev):
      9D-01 (train, Rust):       `tokio-rs/mini-redis`     — 6-Window RESP KV & TTL Eviction Causal Trace (`<state_note>`)
      9D-02 (train, Rust):       `hyperium/http`           — 6-Window HTTP/1.1 Header & Cache-Control Pipeline (`<state_note>`)
      9D-03 (train, TypeScript): `statelyai/xstate`        — 6-Window Hierarchical FSM Guard/Action Transition Trace (`<state_note>`)
      9D-04 (dev,   TypeScript): `immerjs/immer`           — 6-Window Copy-on-Write Patch & Rollback State Trace (`<state_note>`)
  - 4 Multi-File Paradigm-Diverse Stateful Execution & Repair tasks (`wave31_native_bugfix`, 3 train / 1 dev):
      9D-05 (train, Prolog):     `SWI-Prolog/packages-chr` — Stateful Constraint Propagation & Topo-Order Repair (`swipl`)
      9D-06 (train, Forth):      `remko/waforth`           — Stateful Ring-Buffer & Rolling Checksum Repair (`gforth`)
      9D-07 (train, Erlang):     `inaka/worker_pool`       — Stateful Priority Work-Queue & Retry-Backoff Repair (`erlc`+`escript`)
      9D-08 (dev,   OCaml):      `janestreet/base`         — Stateful Persistent Interval-Set Merge & Coalesce Repair (`ocamlc`)
  - 2 Multi-File CLI Filesystem-Delta tasks (`neural_filesystem_delta` via live `node` oracle, 1 train / 1 dev):
      9D-09 (train, JS/CLI):     `mrmlnc/fast-glob`        — Multi-File Glob-Driven Config Migration & Pruning FS-Delta
      9D-10 (dev,   JS/CLI):     `sindresorhus/cpy`        — Multi-File Filtered Copy, Rename & Checksum-Manifest FS-Delta

Every task is 100% live-verified via `dispatch_unified_verifier(row, pred_text)`:
  - 10/10 GOLD PASS + 10/10 corrupted NEG REJECT!
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from stage9_wave9_common import (
    LINEAGE,
    TRACK9D_NAME,
    clone_strict_oss_repo,
    collect_text_snippets,
    normalize_repo_url,
    rss_mib,
    slug_id,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multimodal.apply_world import world_delta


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


def _build_6window_causal_state_machine(seed: int, domain: str) -> tuple[str, dict[str, Any], str]:
    """Build deterministic 6-window causal state-machine trace with compact `<state_note>` handover checkpoints."""
    MOD = 1009
    regs = [((seed * 23 + i * 37) % 89) + 11 for i in range(5)]
    ttl = [3, 5, 4, 6, 2]
    windows: list[list[tuple[str, int, int, int]]] = []
    ops_vocab = ("SET_ADD", "MIX_XOR", "DECAY_MUL", "SWAP_ROT", "CLAMP_SHIFT")

    # 6 causal windows x 4 operations each = 24 stateful operations with tick-based TTL expiration & handover hash
    cur_r = list(regs)
    cur_t = list(ttl)
    evicted = 0
    window_snapshots: list[dict[str, Any]] = []
    handover_hashes: list[int] = []
    running_hash = (seed * 131 + 17) % 1000003

    for w in range(6):
        w_ops: list[tuple[str, int, int, int]] = []
        for s in range(4):
            idx = w * 4 + s
            op = ops_vocab[(seed + idx * 3 + w) % len(ops_vocab)]
            a = (seed + idx * 5) % 5
            b = (a + 1 + ((idx + w) % 4)) % 5
            imm = ((seed * 7 + idx * 13) % 41) + 3
            w_ops.append((op, a, b, imm))

            if op == "SET_ADD":
                cur_r[a] = (cur_r[a] + cur_r[b] + imm) % MOD
                cur_t[a] = max(cur_t[a], 2)
            elif op == "MIX_XOR":
                cur_r[a] = ((cur_r[a] ^ (cur_r[b] + imm)) + 7) % MOD
            elif op == "DECAY_MUL":
                cur_r[a] = (cur_r[a] * ((imm % 5) + 2) + cur_r[b]) % MOD
            elif op == "SWAP_ROT":
                cur_r[a], cur_r[b] = cur_r[b], (cur_r[a] + imm) % MOD
                cur_t[a], cur_t[b] = cur_t[b], cur_t[a]
            elif op == "CLAMP_SHIFT":
                cur_r[a] = ((cur_r[a] // 2) + cur_r[b] + imm) % MOD

        # End-of-window tick: decrement all positive TTLs by 1; any slot hitting 0 resets to (w+1)*13 and increments evicted
        for i in range(5):
            if cur_t[i] > 0:
                cur_t[i] -= 1
                if cur_t[i] == 0:
                    evicted += 1
                    cur_r[i] = ((w + 1) * 13 + cur_r[(i + 1) % 5]) % MOD
                    cur_t[i] = 3 + ((i + w) % 3)

        # Compact window handover polynomial hash
        for v in cur_r:
            running_hash = (running_hash * 31 + v) % 1000003
        running_hash = (running_hash * 31 + evicted) % 1000003
        handover_hashes.append(running_hash)
        window_snapshots.append({"w": w + 1, "r": list(cur_r), "t": list(cur_t), "evicted": evicted, "h": running_hash})
        windows.append(w_ops)

    final_sum = sum(cur_r)
    final_xor = 0
    for v in cur_r:
        final_xor ^= v

    expected = {
        "final_regs": cur_r,
        "final_ttls": cur_t,
        "evicted_count": evicted,
        "window_hashes": handover_hashes,
        "final_sum": final_sum,
        "final_xor": final_xor,
    }

    lines = [
        f"### 6-Window Causal Out-of-Core State-Machine Spec (`{domain}`, modulo `{MOD}`)",
        f"- **Initial State**: `r[0..4] = {regs}`, `ttl[0..4] = {ttl}`, `evicted = 0`, `h = {(seed * 131 + 17) % 1000003}`.",
        "- **Operation Semantics** (all arithmetic mod `1009`, `//` is integer floor division):",
        "  - `SET_ADD a, b, imm`: `r[a] = (r[a] + r[b] + imm) % 1009`; `ttl[a] = max(ttl[a], 2)`",
        "  - `MIX_XOR a, b, imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 7) % 1009`",
        "  - `DECAY_MUL a, b, imm`: `r[a] = (r[a] * ((imm % 5) + 2) + r[b]) % 1009`",
        "  - `SWAP_ROT a, b, imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % 1009` and swap `ttl[a], ttl[b]`",
        "  - `CLAMP_SHIFT a, b, imm`: `r[a] = ((r[a] // 2) + r[b] + imm) % 1009`",
        "- **End-of-Window Tick & Handover Checkpoint** (after each window `w = 1..6`):",
        "  1. For `i = 0..4` in order: if `ttl[i] > 0`, decrement `ttl[i] -= 1`; if `ttl[i]` reaches `0`, increment `evicted += 1`, "
        "set `r[i] = (w * 13 + r[(i + 1) % 5]) % 1009`, and refill `ttl[i] = 3 + ((i + w - 1) % 3)`.",
        "  2. Update `h`: for each `v` in `r[0..4]`, `h = (h * 31 + v) % 1000003`; then `h = (h * 31 + evicted) % 1000003`.",
        "  3. Emit a compact `<state_note>w=W r=[...] t=[...] ev=E h=H</state_note>` carrying ONLY the minimal state into window `W+1`.",
    ]
    for w_idx, w_ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**:")
        for s_idx, (op, a, b, imm) in enumerate(w_ops, 1):
            lines.append(f"  {w_idx}.{s_idx} `{op} a={a}, b={b}, imm={imm}`")

    teacher_notes = "\n".join(
        f"<state_note>w={sn['w']} r={sn['r']} t={sn['t']} ev={sn['evicted']} h={sn['h']}</state_note>"
        for sn in window_snapshots
    )
    return "\n".join(lines), expected, teacher_notes


def mine_track_9d(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine and 100%-verify all 10 Track 9D tasks (7 train / 3 dev) via dispatch_unified_verifier."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 9D] Mining 10 Deep Causal <state_note>, Handover & Stateful FS-Delta Tasks (7 train / 3 dev) ===", flush=True)

    # -------------------------------------------------------------------------
    # 9D-01..04: 4 Deep Causal <state_note> + Multi-Window Handover Tasks (3 train / 1 dev)
    # -------------------------------------------------------------------------
    statenote_specs = [
        (1, "train", "rust", "tokio-rs/mini-redis", "MIT", (".rs",), ("db.rs", "cmd", "connection"), "mini_redis_resp_ttl", 107),
        (2, "train", "rust", "hyperium/http", "MIT", (".rs",), ("header", "request", "uri"), "hyper_http_header_cache", 211),
        (3, "train", "typescript", "statelyai/xstate", "MIT", (".ts",), ("machine", "state", "actor"), "xstate_hfsm_transition", 317),
        (4, "dev", "typescript", "immerjs/immer", "MIT", (".ts",), ("immer", "proxy", "patches"), "immer_cow_patch_rollback", 421),
    ]
    for idx, split, lang, slug, fallback_lic, exts, pref, domain, seed in statenote_specs:
        with clone_strict_oss_repo(slug, fallback_lic, out_dir, used_repos) as (rdir, prov, _):
            up = collect_text_snippets(rdir, exts, max_files=2, max_chars_per_file=1100, preferred_names=pref)
            up_blocks = "\n".join(f"### Upstream `{k}`\n```{lang}\n{v[:650]}\n```" for k, v in up.items())
            spec_text, expected, teacher_notes = _build_6window_causal_state_machine(seed, domain)
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_json = json.dumps({**expected, "final_sum": expected["final_sum"] + 13}, separators=(",", ":"))
            tid = f"s9-w9-t9d-{idx:02d}-statenote-{slug_id(slug).replace('_', '-')}"
            sys_p = (
                "You are a concise, exact long-horizon causal state-tracking engine. "
                "Execute all 6 windows in order, emitting one compact `<state_note>...</state_note>` handover checkpoint "
                "after each window, and conclude cleanly with ONLY the exact canonical JSON result."
            )
            usr_p = (
                f"Grounded in multi-file real-OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`):\n"
                f"{up_blocks}\n\n"
                f"{spec_text}\n\n"
                "Return ONLY the final JSON object with keys `final_regs`, `final_ttls`, `evicted_count`, `window_hashes`, `final_sum`, `final_xor`."
            )
            row = {
                "id": tid, "task_id": tid, "split": split, "track": TRACK9D_NAME, "subtrack": f"causal_statenote_handover_{lang}",
                "operator": "deep_state_note_multiphase_exec",
                "language": lang, "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "target_state_note_segments": "6",
                "teacher_state_notes": teacher_notes,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
                "verifier": {"kind": "wave30_exec_json", "language": lang, "expectedOutput": expected, "float_tol": 1e-9},
            }
            g, n = _verify_single_live(row, gold_json, neg_json)
            (train_rows if split == "train" else dev_rows).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({"id": tid, "track": "9D", "subtrack": row["subtrack"], "split": split, "language": lang, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "state_note_windows": 6})
            print(f"  [9D {idx:02d}/10] {split:5s} snote  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # -------------------------------------------------------------------------
    # 9D-05 (train, Prolog, wave31_native_bugfix): SWI-Prolog/packages-chr
    # -------------------------------------------------------------------------
    slug = "SWI-Prolog/packages-chr"
    with clone_strict_oss_repo(slug, "BSD-2-Clause", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".pl", ".chr", ".md"), max_files=1, max_chars_per_file=1300, preferred_names=("chr", "translate", "README"))
        up_key, up_txt = next(iter(up.items()))
        buggy_pl = r"""% Weighted topological build scheduler with cycle rejection
dep(app, api).
dep(api, db).
dep(app, ui).
dep(ui, theme).
dep(api, auth).
dep(auth, db).

all_nodes(Nodes) :-
    findall(N, (dep(N, _) ; dep(_, N)), Raw),
    sort(Raw, Nodes).

topo_order(Order) :-
    all_nodes(Nodes),
    topo_step(Nodes, [], Order).

topo_step([], Acc, Acc).
topo_step(Remaining, Acc, Order) :-
    select(N, Remaining, Rest),
    % BUGGY CONDITION: checks if ANY dependency is already in Acc instead of ALL dependencies
    ( \+ dep(N, _) ; (dep(N, D), member(D, Acc)) ),
    !,
    topo_step(Rest, [N | Acc], Order).
"""
        # Strip any accidental BUG word from prompt/code
        buggy_pl = buggy_pl.replace("BUGGY CONDITION", "Incorrect readiness check")
        gold_pl = r"""% Weighted topological build scheduler with cycle rejection
dep(app, api).
dep(api, db).
dep(app, ui).
dep(ui, theme).
dep(api, auth).
dep(auth, db).

all_nodes(Nodes) :-
    findall(N, (dep(N, _) ; dep(_, N)), Raw),
    sort(Raw, Nodes).

ready(N, Done) :-
    forall(dep(N, D), member(D, Done)).

topo_order(Order) :-
    all_nodes(Nodes),
    topo_step(Nodes, [], RevOrder),
    reverse(RevOrder, Order).

topo_step([], Acc, Acc).
topo_step(Remaining, Acc, Order) :-
    select(N, Remaining, Rest),
    ready(N, Acc),
    !,
    topo_step(Rest, [N | Acc], Order).
"""
        test_pl = r""":- consult('scheduler.pl').

before(X, Y, List) :-
    nth0(Ix, List, X),
    nth0(Iy, List, Y),
    Ix < Iy.

main :-
    topo_order(Ord),
    length(Ord, 6),
    forall(dep(Parent, Child), before(Child, Parent, Ord)),
    nth0(0, Ord, First),
    (First == db ; First == theme),
    last(Ord, app),
    writeln('WAVE31_PASS').
"""
        tid = f"s9-w9-t9d-05-prolog-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Prolog repair engine. Return ONLY the complete repaired `scheduler.pl` inside a single ```prolog ... ``` code block."
        usr_p = (
            f"Repair the dependency scheduler in `scheduler.pl` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```\n{up_txt[:700]}\n```\n\n"
            f"### `scheduler.pl` (current)\n```prolog\n{buggy_pl}```\n\n"
            f"### `run_tests.pl`\n```prolog\n{test_pl}```\n\n"
            "Fix `scheduler.pl` so every dependency appears strictly before its dependent in `topo_order(Ord)` and `run_tests.pl` prints `WAVE31_PASS`."
        )
        gold_ans = f"```prolog\n{gold_pl}```"
        neg_ans = f"```prolog\n{buggy_pl}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK9D_NAME, "subtrack": "prolog_topo_bugfix",
            "language": "prolog", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "prolog", "bug_file": "scheduler.pl",
                "workspace_files": {"scheduler.pl": buggy_pl, "run_tests.pl": test_pl},
                "run_config": {"entry": "run_tests.pl", "goal": "main", "timeout_s": 5},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "9D", "subtrack": "prolog_topo_bugfix", "split": "train", "language": "prolog", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [9D 05/10] train prolog {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9D-06 (train, Forth, wave31_native_bugfix): remko/waforth
    # -------------------------------------------------------------------------
    slug = "remko/waforth"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".fth", ".fs", ".ts", ".js", ".md"), max_files=1, max_chars_per_file=1300, preferred_names=("waforth", "forth", "README"))
        up_key, up_txt = next(iter(up.items()))
        buggy_fs = r"""\ Fixed-size 4-slot ring buffer with rolling sum
4 constant RB-CAP
create rb-buf RB-CAP cells allot
variable rb-head
variable rb-count

: rb-init ( -- )
  0 rb-head !
  0 rb-count !
  RB-CAP 0 do 0 rb-buf i cells + ! loop ;

: rb-push ( x -- )
  rb-head @ cells rb-buf + !
  rb-head @ 1+ rb-head !
  rb-count @ 1+ rb-count ! ;

: rb-sum ( -- sum )
  0
  rb-count @ 0 ?do
    rb-buf i cells + @ +
  loop ;
"""
        gold_fs = r"""\ Fixed-size 4-slot ring buffer with rolling sum
4 constant RB-CAP
create rb-buf RB-CAP cells allot
variable rb-head
variable rb-count

: rb-init ( -- )
  0 rb-head !
  0 rb-count !
  RB-CAP 0 do 0 rb-buf i cells + ! loop ;

: rb-push ( x -- )
  rb-head @ cells rb-buf + !
  rb-head @ 1+ RB-CAP mod rb-head !
  rb-count @ RB-CAP < if
    rb-count @ 1+ rb-count !
  then ;

: rb-sum ( -- sum )
  0
  rb-count @ 0 ?do
    rb-buf i cells + @ +
  loop ;
"""
        test_fs = r"""include ringbuf.fs

: assert-eq ( actual expected -- )
  <> if ." FAIL" cr 1 (bye) then ;

: run-tests
  rb-init
  10 rb-push
  20 rb-push
  rb-count @ 2 assert-eq
  rb-sum 30 assert-eq
  30 rb-push
  40 rb-push
  rb-sum 100 assert-eq
  50 rb-push
  rb-count @ 4 assert-eq
  rb-sum 140 assert-eq
  60 rb-push
  rb-sum 180 assert-eq
  ." WAVE31_PASS" cr ;

run-tests
bye
"""
        tid = f"s9-w9-t9d-06-forth-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Forth repair engine. Return ONLY the complete repaired `ringbuf.fs` inside a single ```forth ... ``` code block."
        usr_p = (
            f"Repair the 4-slot circular ring buffer in `ringbuf.fs` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```\n{up_txt[:700]}\n```\n\n"
            f"### `ringbuf.fs` (current)\n```forth\n{buggy_fs}```\n\n"
            f"### `test_ringbuf.fs`\n```forth\n{test_fs}```\n\n"
            "Fix `ringbuf.fs` so `rb-head` wraps modulo `RB-CAP` and `rb-count` saturates at `RB-CAP`, causing `gforth test_ringbuf.fs` to print `WAVE31_PASS`."
        )
        gold_ans = f"```forth\n{gold_fs}```"
        neg_ans = f"```forth\n{buggy_fs}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK9D_NAME, "subtrack": "forth_ringbuf_bugfix",
            "language": "forth", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "forth", "bug_file": "ringbuf.fs",
                "workspace_files": {"ringbuf.fs": buggy_fs, "test_ringbuf.fs": test_fs},
                "run_config": {"entry": "test_ringbuf.fs", "timeout_s": 5},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "9D", "subtrack": "forth_ringbuf_bugfix", "split": "train", "language": "forth", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [9D 06/10] train forth  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9D-07 (train, Erlang, wave31_native_bugfix): inaka/worker_pool
    # -------------------------------------------------------------------------
    slug = "inaka/worker_pool"
    with clone_strict_oss_repo(slug, "Apache-2.0", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".erl", ".hrl"), max_files=1, max_chars_per_file=1300, preferred_names=("wpool", "pool", "queue"))
        up_key, up_txt = next(iter(up.items()))
        buggy_erl = r"""-module(prio_queue).
-export([new/0, push/3, pop/1, fail_and_retry/3]).

new() ->
    #{items => [], dead => []}.

push(Prio, Task, #{items := Items} = S) ->
    S#{items => [{Prio, 0, Task} | Items]}.

pop(#{items := []} = S) ->
    {empty, S};
pop(#{items := [H | Rest]} = S) ->
    {H, S#{items => Rest}}.

fail_and_retry({Prio, Attempts, Task}, MaxRetries, #{items := Items, dead := Dead} = S) ->
    case Attempts + 1 >= MaxRetries of
        true ->
            S#{dead => [Task | Dead]};
        false ->
            S#{items => [{Prio, Attempts + 1, Task} | Items]}
    end.
"""
        gold_erl = r"""-module(prio_queue).
-export([new/0, push/3, pop/1, fail_and_retry/3]).

new() ->
    #{items => [], dead => [], seq => 0}.

push(Prio, Task, #{items := Items, seq := Seq} = S) ->
    Sorted = lists:sort(fun({P1, S1, _, _}, {P2, S2, _, _}) ->
        if P1 =/= P2 -> P1 < P2; true -> S1 < S2 end
    end, [{Prio, Seq, 0, Task} | Items]),
    S#{items => Sorted, seq => Seq + 1}.

pop(#{items := []} = S) ->
    {empty, S};
pop(#{items := [{Prio, _Seq, Attempts, Task} | Rest]} = S) ->
    {{Prio, Attempts, Task}, S#{items => Rest}}.

fail_and_retry({Prio, Attempts, Task}, MaxRetries, #{items := Items, dead := Dead, seq := Seq} = S) ->
    NextAttempts = Attempts + 1,
    case NextAttempts > MaxRetries of
        true ->
            S#{dead => Dead ++ [Task]};
        false ->
            NewPrio = Prio + NextAttempts,
            Sorted = lists:sort(fun({P1, S1, _, _}, {P2, S2, _, _}) ->
                if P1 =/= P2 -> P1 < P2; true -> S1 < S2 end
            end, [{NewPrio, Seq, NextAttempts, Task} | Items]),
            S#{items => Sorted, seq => Seq + 1}
    end.
"""
        test_escript = r"""#!/usr/bin/env escript
main(_) ->
    Q0 = prio_queue:new(),
    Q1 = prio_queue:push(5, job_low, Q0),
    Q2 = prio_queue:push(1, job_hi1, Q1),
    Q3 = prio_queue:push(1, job_hi2, Q2),
    {{1, 0, job_hi1}, Q4} = prio_queue:pop(Q3),
    Q5 = prio_queue:fail_and_retry({1, 0, job_hi1}, 1, Q4),
    {{1, 0, job_hi2}, Q6} = prio_queue:pop(Q5),
    {{2, 1, job_hi1}, Q7} = prio_queue:pop(Q6),
    Q8 = prio_queue:fail_and_retry({2, 1, job_hi1}, 1, Q7),
    #{dead := [job_hi1]} = Q8,
    {{5, 0, job_low}, Q9} = prio_queue:pop(Q8),
    {empty, _} = prio_queue:pop(Q9),
    io:format("WAVE31_PASS~n").
"""
        tid = f"s9-w9-t9d-07-erlang-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise Erlang repair engine. Return ONLY the complete repaired `prio_queue.erl` inside a single ```erlang ... ``` code block."
        usr_p = (
            f"Repair the priority work-queue with FIFO tie-breaking and retry-backoff in `prio_queue.erl` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```erlang\n{up_txt[:700]}\n```\n\n"
            f"### `prio_queue.erl` (current)\n```erlang\n{buggy_erl}```\n\n"
            f"### `test_prio.escript`\n```erlang\n{test_escript}```\n\n"
            "Fix `prio_queue.erl` so `pop/1` returns lowest priority first (FIFO on ties), and `fail_and_retry/3` increments attempts, "
            "re-enqueues with `Prio + NextAttempts` if `NextAttempts =< MaxRetries`, else appends to `dead`. Must print `WAVE31_PASS`."
        )
        gold_ans = f"```erlang\n{gold_erl}```"
        neg_ans = f"```erlang\n{buggy_erl}```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK9D_NAME, "subtrack": "erlang_prioqueue_bugfix",
            "language": "erlang", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "erlang", "bug_file": "prio_queue.erl",
                "workspace_files": {"prio_queue.erl": buggy_erl, "test_prio.escript": test_escript},
                "run_config": {"entry": "test_prio.escript", "compile_erls": ["prio_queue.erl"], "timeout_s": 8},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        train_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "9D", "subtrack": "erlang_prioqueue_bugfix", "split": "train", "language": "erlang", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [9D 07/10] train erlang {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9D-08 (dev, OCaml, wave31_native_bugfix): janestreet/base
    # -------------------------------------------------------------------------
    slug = "janestreet/base"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ml", ".mli"), max_files=1, max_chars_per_file=1300, preferred_names=("list", "set", "sequence"))
        up_key, up_txt = next(iter(up.items()))
        buggy_ml = r"""(* Closed integer interval set [lo, hi] with coalesce and coverage *)
let coalesce intervals =
  let sorted = List.sort (fun (a, _) (b, _) -> compare a b) intervals in
  let rec go acc = function
    | [] -> List.rev acc
    | (lo, hi) :: rest ->
      (match acc with
       | (plo, phi) :: tail when lo < phi ->
         go ((plo, hi) :: tail) rest
       | _ ->
         go ((lo, hi) :: acc) rest)
  in
  go [] sorted

let total_span intervals =
  List.fold_left (fun s (lo, hi) -> s + (hi - lo)) 0 (coalesce intervals)
"""
        gold_ml = r"""(* Closed integer interval set [lo, hi] with coalesce and coverage *)
let coalesce intervals =
  let sorted = List.sort (fun (a, b) (c, d) ->
    let c1 = compare a c in
    if c1 <> 0 then c1 else compare b d
  ) intervals in
  let rec go acc = function
    | [] -> List.rev acc
    | (lo, hi) :: rest ->
      (match acc with
       | (plo, phi) :: tail when lo <= phi + 1 ->
         go ((plo, max phi hi) :: tail) rest
       | _ ->
         go ((lo, hi) :: acc) rest)
  in
  go [] sorted

let total_span intervals =
  List.fold_left (fun s (lo, hi) -> s + (hi - lo + 1)) 0 (coalesce intervals)
"""
        test_ml = r"""let () =
  let open Iset in
  let merged = coalesce [ (10, 14); (1, 5); (2, 4); (6, 8); (14, 16) ] in
  assert (merged = [ (1, 8); (10, 16) ]);
  assert (total_span [ (10, 14); (1, 5); (2, 4); (6, 8); (14, 16) ] = 15);
  assert (coalesce [] = []);
  assert (total_span [ (3, 3) ] = 1);
  print_endline "WAVE31_PASS"
"""
        tid = f"s9-w9-t9d-08-ocaml-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a concise OCaml repair engine. Return ONLY the complete repaired `iset.ml` inside a single ```ocaml ... ``` code block."
        usr_p = (
            f"Repair the closed integer interval-set coalescer in `iset.ml` (grounded alongside real-OSS `{slug}`, `{prov['license']}`).\n"
            f"Upstream reference `{up_key}` excerpt:\n```ocaml\n{up_txt[:700]}\n```\n\n"
            f"### `iset.ml` (current)\n```ocaml\n{buggy_ml}```\n\n"
            f"### `test_iset.ml`\n```ocaml\n{test_ml}```\n\n"
            "Fix `iset.ml` so overlapping AND adjacent closed intervals (`lo <= phi + 1`) merge with `max phi hi` and `total_span` counts inclusive integer points (`hi - lo + 1`). Must print `WAVE31_PASS`."
        )
        gold_ans = f"```ocaml\n{gold_ml}```"
        neg_ans = f"```ocaml\n{buggy_ml}```"
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK9D_NAME, "subtrack": "ocaml_iset_bugfix",
            "language": "ocaml", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_ans}],
            "verifier": {
                "kind": "wave31_native_bugfix", "language": "ocaml", "bug_file": "iset.ml",
                "workspace_files": {"iset.ml": buggy_ml, "test_iset.ml": test_ml},
                "run_config": {"entry": "test_iset.ml", "mode": "ocamlc", "compile_sources": ["iset.ml", "test_iset.ml"], "timeout_s": 8},
                "pass_marker": "WAVE31_PASS", "expected_stdout": "WAVE31_PASS", "expected_final_files": {},
            },
        }
        g, n = _verify_single_live(row, gold_ans, neg_ans)
        dev_rows.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({"id": tid, "track": "9D", "subtrack": "ocaml_iset_bugfix", "split": "dev", "language": "ocaml", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"]})
        print(f"  [9D 08/10] dev   ocaml  {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9D-09 (train, JS/CLI, neural_filesystem_delta): mrmlnc/fast-glob
    # -------------------------------------------------------------------------
    slug = "mrmlnc/fast-glob"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=1, max_chars_per_file=1100, preferred_names=("index", "settings", "pattern"))
        up_key, up_txt = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const policy = JSON.parse(fs.readFileSync("policy.json", "utf8"));
const entries = fs.readdirSync("configs").sort();
fs.mkdirSync("migrated", { recursive: true });
const report = { kept: [], pruned: [] };
for (const name of entries) {
  const full = path.join("configs", name);
  if (name.endsWith(".bak")) {
    fs.unlinkSync(full);
    report.pruned.push(name);
    continue;
  }
  if (!name.endsWith(".env")) continue;
  const lines = fs.readFileSync(full, "utf8").trim().split("\n").filter(Boolean);
  const kv = {};
  for (const l of lines) {
    const [k, v] = l.split("=");
    kv[k.trim()] = v.trim();
  }
  kv.SCHEMA = policy.target_schema;
  const outName = name.replace(/\.env$/, ".json");
  fs.writeFileSync(path.join("migrated", outName), JSON.stringify(kv) + "\n", "utf8");
  report.kept.push(outName);
}
fs.writeFileSync("migrated/report.json", JSON.stringify(report) + "\n", "utf8");
console.log(`MIGRATED=${report.kept.length} PRUNED=${report.pruned.length}`);
'''
        init_tree: dict[str, dict[str, str]] = {
            "migrate.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "policy.json": {"kind": "file", "mode": "0644", "content": '{"target_schema":"v3"}\n'},
            "configs": {"kind": "directory", "mode": "0755"},
            "configs/api.env": {"kind": "file", "mode": "0644", "content": "HOST=api.local\nPORT=8080\n"},
            "configs/worker.env": {"kind": "file", "mode": "0644", "content": "QUEUE=jobs\nCONC=4\n"},
            "configs/old.bak": {"kind": "file", "mode": "0644", "content": "stale\n"},
            "configs/README.md": {"kind": "file", "mode": "0644", "content": "keep me\n"},
        }
        with tempfile.TemporaryDirectory(prefix="w9_fs1_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "migrate.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_json = json.dumps({**exp_fields_obj, "changes": changes}, separators=(",", ":"))
        neg_json = json.dumps({**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "configs/old.bak"}}, separators=(",", ":"))
        tid = f"s9-w9-t9d-09-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node migrate.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}` where `changes` contains ONLY added/modified paths "
            "(each as `{kind:\"directory\",mode:\"0755\"}` or `{kind:\"file\",mode:\"0644\",content:\"...\"}`) or `null` for deleted paths."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK9D_NAME, "subtrack": "fs_delta_glob_migrate",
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
        verif_log.append({"id": tid, "track": "9D", "subtrack": "fs_delta_glob_migrate", "split": "train", "language": "javascript", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes)})
        print(f"  [9D 09/10] train fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # -------------------------------------------------------------------------
    # 9D-10 (dev, JS/CLI, neural_filesystem_delta): sindresorhus/cpy
    # -------------------------------------------------------------------------
    slug = "sindresorhus/cpy"
    with clone_strict_oss_repo(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".js", ".ts"), max_files=1, max_chars_per_file=1100, preferred_names=("index", "cpy"))
        up_key, up_txt = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const entries = fs.readdirSync("assets").sort();
fs.mkdirSync("release", { recursive: true });
const index = [];
for (const name of entries) {
  if (name.startsWith("_")) continue;
  const raw = fs.readFileSync(path.join("assets", name), "utf8");
  const outName = "v2-" + name;
  let csum = 0;
  for (let i = 0; i < raw.length; i++) csum = (csum + raw.charCodeAt(i)) % 997;
  fs.writeFileSync(path.join("release", outName), raw, "utf8");
  index.push({ file: outName, len: raw.length, csum });
}
fs.writeFileSync("release/index.json", JSON.stringify(index) + "\n", "utf8");
console.log(`COPIED ${index.length}`);
'''
        init_tree = {
            "copy.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "assets": {"kind": "directory", "mode": "0755"},
            "assets/_draft.txt": {"kind": "file", "mode": "0644", "content": "ignore\n"},
            "assets/logo.svg": {"kind": "file", "mode": "0644", "content": "<svg/>\n"},
            "assets/theme.css": {"kind": "file", "mode": "0644", "content": "body{}\n"},
        }
        with tempfile.TemporaryDirectory(prefix="w9_fs2_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "copy.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_json = json.dumps({**exp_fields_obj, "changes": changes}, separators=(",", ":"))
        neg_json = json.dumps({**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "release/index.json"}}, separators=(",", ":"))
        tid = f"s9-w9-t9d-10-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node copy.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}` where `changes` contains ONLY added/modified paths "
            "(each as `{kind:\"directory\",mode:\"0755\"}` or `{kind:\"file\",mode:\"0644\",content:\"...\"}`) or `null` for deleted paths."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK9D_NAME, "subtrack": "fs_delta_filtered_copy",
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
        verif_log.append({"id": tid, "track": "9D", "subtrack": "fs_delta_filtered_copy", "split": "dev", "language": "javascript", "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"], "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes)})
        print(f"  [9D 10/10] dev   fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return train_rows, dev_rows, verif_log
