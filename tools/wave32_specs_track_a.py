#!/usr/bin/env python3
"""Wave 32 Track A (`wave32-long-horizon-stateful`) real-OSS task specifications.

Covers 18 strictly disjoint permissive OSS repositories (12 train + 6 eval) across:
  - python: thomasquintana/declarative-fsm (train), davecan/easychain (train),
            ermanh/trieregex (eval)
  - go:     tidwall/tinylru (train), sean-public/fast-skiplist (train),
            dboslee/lru (eval)
  - bash:   damphat/kv-bash (train), ssledz/bash-fun (train),
            nk412/optparse (eval)
  - sqlite: MuhammadAbdullah80/sqlite-audit-log (train),
            Swami529796/sql-sales-analytics (train),
            Glitch-Cat-Club/graph-memory-starter (eval)
  - lua:    rxi/shash (train), unindented/lua-fsm (train),
            rxi/tick (eval)
  - tcl:    ecky-l/tclooh (train), level44/design-patterns-in-tcl (train),
            hoodiecrow/Tclook (eval)

Target yield: 96 train rows + 18 eval rows = 114 rows.
Every `exec_stateful` workload exercises 50-300 stateful transitions/records/queries
with intermediate checkpoint tracking + real workspace filesystem / SQLite DB side effects.
Every `bugfix_test` repairs a localized semantic state/boundary/transaction/persistence bug
verified LIVE in the native runtime sandbox.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave32_long_horizon_dsl import (  # noqa: E402
    TRACK_A_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    target: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        target.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# 1. PYTHON (Train: declarative-fsm, easychain | Eval: trieregex)
# ===========================================================================

def _build_python_declarative_fsm(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "thomasquintana/declarative-fsm"
    fsm_py = read_repo_file("python", repo, "fsm.py")

    scenarios = [
        ("job_pipeline_80", 80, 40, 11, 3),
        ("order_lifecycle_110", 110, 55, 19, 4),
        ("packet_fsm_140", 140, 70, 29, 5),
        ("session_guard_170", 170, 85, 37, 3),
        ("deploy_controller_200", 200, 100, 43, 6),
    ]
    for sname, n_steps, cp_step, seed, mod_guard in scenarios:
        tid = f"w32a_py_dfsm_exec_{sname}"
        driver = f'''import hashlib, json, sqlite3
from pathlib import Path
from fsm import Action, FiniteStateMachine, FiniteStateMachineError, Guard

class WorkflowFSM(FiniteStateMachine):
    initial_state = "idle"
    transitions = [
        ("idle", "queued"),
        ("queued", "running"),
        ("queued", "cancelled"),
        ("running", "paused"),
        ("running", "completed"),
        ("running", "failed"),
        ("paused", "running"),
        ("paused", "cancelled"),
        ("failed", "queued"),
        ("completed", "idle"),
        ("cancelled", "idle"),
    ]

    def __init__(self):
        super().__init__()
        self.enter_counts = {{}}
        self.exit_counts = {{}}
        self.blocked = 0
        self.pending_score = 0

    @Action(state="running", on_enter=True, on_exit=False)
    def on_enter_running(self, event=None):
        self.enter_counts["running"] = self.enter_counts.get("running", 0) + 1

    @Action(state="queued", on_enter=False, on_exit=True)
    def on_exit_queued(self, event=None):
        self.exit_counts["queued"] = self.exit_counts.get("queued", 0) + 1

    @Action(state="completed", on_enter=True, on_exit=False)
    def on_enter_completed(self, event=None):
        self.enter_counts["completed"] = self.enter_counts.get("completed", 0) + 1

    @Guard(state="completed")
    def can_complete(self):
        return (self.pending_score % {mod_guard}) != 0

def main():
    m = WorkflowFSM()
    db = sqlite3.connect("fsm_state.db")
    db.execute("CREATE TABLE transitions (step INTEGER PRIMARY KEY, src TEXT, dst TEXT, ok INTEGER, score INTEGER)")
    log_lines = []
    targets_by_state = {{
        "idle": ["queued"],
        "queued": ["running", "cancelled", "running"],
        "running": ["completed", "paused", "failed", "completed"],
        "paused": ["running", "cancelled"],
        "failed": ["queued"],
        "completed": ["idle"],
        "cancelled": ["idle"],
    }}
    cp = None
    ok_count = 0
    for step in range(1, {n_steps} + 1):
        cur = m.state()
        choices = targets_by_state[cur]
        dst = choices[(step * {seed} + ok_count) % len(choices)]
        score = (step * 7 + {seed}) % 17
        m.pending_score = score
        try:
            m.transition(to=dst, event={{"step": step, "score": score}})
            ok = 1
            ok_count += 1
        except FiniteStateMachineError:
            ok = 0
            m.blocked += 1
        db.execute("INSERT INTO transitions VALUES (?, ?, ?, ?, ?)", (step, cur, m.state(), ok, score))
        log_lines.append(f"{{step}}:{{cur}}->{{m.state()}}:{{ok}}")
        if step == {cp_step}:
            cp = {{
                "step": step,
                "state": m.state(),
                "ok_count": ok_count,
                "blocked": m.blocked,
                "running_enters": m.enter_counts.get("running", 0),
                "completed_enters": m.enter_counts.get("completed", 0),
            }}
    db.commit()
    trace_text = "\\n".join(log_lines) + "\\n"
    Path("fsm_trace.log").write_text(trace_text, encoding="utf-8")
    db_ok = db.execute("SELECT COUNT(*) FROM transitions WHERE ok = 1").fetchone()[0]
    out = {{
        "steps": {n_steps},
        "checkpoint": cp,
        "final_state": m.state(),
        "ok_transitions": ok_count,
        "blocked_transitions": m.blocked,
        "running_enters": m.enter_counts.get("running", 0),
        "queued_exits": m.exit_counts.get("queued", 0),
        "completed_enters": m.enter_counts.get("completed", 0),
        "db_ok_rows": db_ok,
        "trace_sha256_12": hashlib.sha256(trace_text.encode("utf-8")).hexdigest()[:12],
    }}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        schema = (
            'JSON object with keys: `"steps"` (int), `"checkpoint"` (object with `"step"`, `"state"`, '
            '`"ok_count"`, `"blocked"`, `"running_enters"`, `"completed_enters"`), `"final_state"` (str), '
            '`"ok_transitions"` (int), `"blocked_transitions"` (int), `"running_enters"` (int), '
            '`"queued_exits"` (int), `"completed_enters"` (int), `"db_ok_rows"` (int), `"trace_sha256_12"` (str).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_steps=n_steps: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="python",
                oss_repo=repo,
                oss_files=["fsm.py"],
                workspace_files={"fsm.py": fsm_py, "run_workload.py": driver},
                run_config={"runner": "python", "entry": "run_workload.py"},
                schema_description=schema,
                transition_steps=n_steps,
                has_sqlite_db=True,
            ),
        )

    bugs = [
        (
            "guard_inverted",
            "      if not allowed:\n        raise FiniteStateMachineError('A guard declined the transition \\",
            "      if allowed:\n        raise FiniteStateMachineError('A guard declined the transition \\",
            '''from fsm import Action, FiniteStateMachine, FiniteStateMachineError, Guard
class OrderFSM(FiniteStateMachine):
    initial_state = "draft"
    transitions = [("draft", "paid"), ("paid", "shipped"), ("shipped", "draft")]
    def __init__(self):
        super().__init__()
        self.events = []
        self.amount = 0
    @Guard(state="paid")
    def has_funds(self):
        return self.amount >= 10
    @Action(state="paid", on_enter=True, on_exit=False)
    def record_paid(self, event=None):
        self.events.append("paid")
m = OrderFSM()
for step in range(1, 61):
    m.amount = 5 if step % 3 == 0 else 25
    try:
        m.transition(to="paid")
        m.transition(to="shipped")
        m.transition(to="draft")
    except FiniteStateMachineError:
        pass
assert len(m.events) == 40, f"expected 40 paid events, got {len(m.events)}"
assert m.state() == "draft"
print("WAVE32_PASS")
''',
        ),
        (
            "missing_state_update",
            "    # Enter the new state and we're done.\n    self.__state__ = to",
            "    # Enter the new state and we're done.\n    self.__state__ = self.__state__",
            '''from fsm import FiniteStateMachine
class CounterFSM(FiniteStateMachine):
    initial_state = "s0"
    transitions = [("s0", "s1"), ("s1", "s2"), ("s2", "s0")]
m = CounterFSM()
for nxt in ["s1", "s2", "s0"] * 25:
    m.transition(to=nxt)
assert m.state() == "s0"
m.transition(to="s1")
assert m.state() == "s1", f"expected s1, got {m.state()}"
print("WAVE32_PASS")
''',
        ),
        (
            "on_exit_skipped",
            "    if 'on_exit'in transition.get('beginning_state'):",
            "    if 'on_exit_disabled' in transition.get('beginning_state'):",
            '''from fsm import Action, FiniteStateMachine
class AuditFSM(FiniteStateMachine):
    initial_state = "open"
    transitions = [("open", "closed"), ("closed", "open")]
    def __init__(self):
        super().__init__()
        self.exits = 0
        self.enters = 0
    @Action(state="open", on_enter=False, on_exit=True)
    def leave_open(self, event=None):
        self.exits += 1
    @Action(state="closed", on_enter=True, on_exit=False)
    def enter_closed(self, event=None):
        self.enters += 1
m = AuditFSM()
for _ in range(30):
    m.transition(to="closed")
    m.transition(to="open")
assert m.exits == 30 and m.enters == 30, f"exits={m.exits} enters={m.enters}"
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_src in bugs:
        tid = f"w32a_py_dfsm_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_src=test_src: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="python",
                oss_repo=repo,
                oss_files=["fsm.py"],
                clean_workspace_files={"fsm.py": fsm_py, "test_fsm.py": test_src},
                bug_file="fsm.py",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "python", "entry": "test_fsm.py"},
                transition_steps=60,
            ),
        )


def _build_python_easychain(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "davecan/easychain"
    bc_py = read_repo_file("python", repo, "blockchain.py")

    scenarios = [
        ("ledger_60", 12, 5, 6, 1001),
        ("ledger_96", 16, 6, 8, 2003),
        ("ledger_120", 20, 6, 10, 3007),
        ("ledger_150", 25, 6, 12, 4013),
        ("ledger_180", 30, 6, 15, 5021),
    ]
    for sname, n_blocks, msgs_per_blk, cp_blk, base_ts in scenarios:
        tid = f"w32a_py_chain_exec_{sname}"
        driver = f'''import hashlib, json, sqlite3, time
from pathlib import Path
import blockchain

_tick = [{base_ts}.0]
def _fixed_time():
    _tick[0] += 1.0
    return _tick[0]
time.time = _fixed_time
blockchain.time.time = _fixed_time

def main():
    chain = blockchain.Blockchain()
    db = sqlite3.connect("ledger.db")
    db.execute("CREATE TABLE blocks (idx INTEGER PRIMARY KEY, msg_count INTEGER, block_hash TEXT, prev_hash TEXT)")
    cp = None
    total_bytes = 0
    for b_idx in range(1, {n_blocks} + 1):
        blk = blockchain.Block()
        for m_idx in range(1, {msgs_per_blk} + 1):
            sender = f"acct_{{(b_idx + m_idx) % 7}}"
            receiver = f"acct_{{(b_idx * 3 + m_idx) % 7}}"
            amt = (b_idx * 17 + m_idx * 13) % 97 + 1
            msg = blockchain.Message(f"tx:{{b_idx}}:{{m_idx}}:{{amt}}", sender=sender, receiver=receiver)
            blk.add_message(msg)
            total_bytes += msg.size
        chain.add_block(blk)
        db.execute("INSERT INTO blocks VALUES (?, ?, ?, ?)", (b_idx, len(blk.messages), blk.hash, blk.prev_hash or ""))
        if b_idx == {cp_blk}:
            cp = {{
                "block_idx": b_idx,
                "block_hash_12": blk.hash[:12],
                "last_msg_hash_12": blk.messages[-1].hash[:12],
                "total_bytes": total_bytes,
            }}
    db.commit()
    valid = True
    try:
        chain.validate()
    except blockchain.InvalidBlockchain:
        valid = False
    summary_text = "\\n".join(f"{{i}}:{{b.hash[:12]}}" for i, b in enumerate(chain.blocks, 1)) + "\\n"
    Path("chain_index.txt").write_text(summary_text, encoding="utf-8")
    db_rows = db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
    out = {{
        "blocks": len(chain.blocks),
        "total_messages": len(chain.blocks) * {msgs_per_blk},
        "total_bytes": total_bytes,
        "valid": valid,
        "checkpoint": cp,
        "head_hash_12": chain.blocks[-1].hash[:12],
        "db_block_rows": db_rows,
        "index_sha256_12": hashlib.sha256(summary_text.encode("utf-8")).hexdigest()[:12],
    }}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        schema = (
            'JSON object with keys: `"blocks"` (int), `"total_messages"` (int), `"total_bytes"` (int), '
            '`"valid"` (bool), `"checkpoint"` (object with `"block_idx"`, `"block_hash_12"`, '
            '`"last_msg_hash_12"`, `"total_bytes"`), `"head_hash_12"` (str), `"db_block_rows"` (int), '
            '`"index_sha256_12"` (str).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, steps=n_blocks * msgs_per_blk: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="python",
                oss_repo=repo,
                oss_files=["blockchain.py"],
                workspace_files={"blockchain.py": bc_py, "run_ledger.py": driver},
                run_config={"runner": "python", "entry": "run_ledger.py"},
                schema_description=schema,
                transition_steps=steps,
                has_sqlite_db=True,
            ),
        )

    bugs = [
        (
            "broken_msg_link",
            "        if len(self.messages) > 0:\n            msg.link(self.messages[-1])",
            "        if len(self.messages) > 1:\n            msg.link(self.messages[-1])",
            '''import time, blockchain
t = [100.0]
def ft():
    t[0] += 1.0
    return t[0]
time.time = ft
blockchain.time.time = ft
ch = blockchain.Blockchain()
for b in range(10):
    blk = blockchain.Block()
    for m in range(6):
        blk.add_message(blockchain.Message(f"m-{b}-{m}", "alice", "bob"))
    ch.add_block(blk)
ch.validate()
for blk in ch.blocks:
    assert blk.messages[1].prev_hash == blk.messages[0].hash
print("WAVE32_PASS")
''',
        ),
        (
            "broken_block_prev_hash",
            "        if len(self.blocks) > 0:\n            block.prev_hash = self.blocks[-1].hash",
            "        if len(self.blocks) > 0:\n            block.prev_hash = self.blocks[0].hash",
            '''import time, blockchain
t = [200.0]
def ft():
    t[0] += 1.0
    return t[0]
time.time = ft
blockchain.time.time = ft
ch = blockchain.Blockchain()
for b in range(12):
    blk = blockchain.Block()
    for m in range(5):
        blk.add_message(blockchain.Message(f"tx-{b}-{m}", "u1", "u2"))
    ch.add_block(blk)
ch.validate()
assert ch.blocks[5].prev_hash == ch.blocks[4].hash
print("WAVE32_PASS")
''',
        ),
        (
            "tamper_check_skipped",
            "        if self.payload_hash != self.__get_payload_hash():",
            "        if self.payload_hash == None:",
            '''import time, blockchain
t = [300.0]
def ft():
    t[0] += 1.0
    return t[0]
time.time = ft
blockchain.time.time = ft
ch = blockchain.Blockchain()
for b in range(8):
    blk = blockchain.Block()
    for m in range(7):
        blk.add_message(blockchain.Message(f"rec-{b}-{m}", "s", "r"))
    ch.add_block(blk)
ch.validate()
ch.blocks[3].messages[2].data = "TAMPERED"
caught = False
try:
    ch.validate()
except blockchain.InvalidBlockchain:
    caught = True
assert caught, "Tampered message payload must fail validation!"
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_src in bugs:
        tid = f"w32a_py_chain_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_src=test_src: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="python",
                oss_repo=repo,
                oss_files=["blockchain.py"],
                clean_workspace_files={"blockchain.py": bc_py, "test_chain.py": test_src},
                bug_file="blockchain.py",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "python", "entry": "test_chain.py"},
                transition_steps=60,
            ),
        )


def _build_python_trieregex_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "ermanh/trieregex"
    init_py = read_repo_file("python", repo, "trieregex/__init__.py")
    memo_py = read_repo_file("python", repo, "trieregex/memoizer.py")
    trie_py = read_repo_file("python", repo, "trieregex/trieregex.py")

    for sname, n_ops, cp_step, seed in [
        ("vocab_churn_90", 90, 45, 13),
        ("vocab_churn_140", 140, 70, 29),
    ]:
        tid = f"w32a_py_trie_eval_{sname}"
        driver = f'''import hashlib, json, re, sqlite3
from pathlib import Path
from trieregex import TrieRegEx

def main():
    prefixes = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta"]
    suffixes = ["", "1", "2", "10", "x", "xy", "z", "01", "99"]
    pool = [f"{{p}}{{s}}" for p in prefixes for s in suffixes]
    tr = TrieRegEx()
    db = sqlite3.connect("trie_audit.db")
    db.execute("CREATE TABLE ops (step INTEGER PRIMARY KEY, op TEXT, word TEXT, present INTEGER)")
    cp = None
    active = set()
    for step in range(1, {n_ops} + 1):
        w = pool[(step * {seed} + step // 3) % len(pool)]
        if step % 4 == 0 and active:
            rem = sorted(active)[(step * {seed}) % len(active)]
            tr.remove(rem)
            active.discard(rem)
            db.execute("INSERT INTO ops VALUES (?, 'remove', ?, ?)", (step, rem, int(tr.has(rem))))
        else:
            tr.add(w)
            active.add(w)
            db.execute("INSERT INTO ops VALUES (?, 'add', ?, ?)", (step, w, int(tr.has(w))))
        if step == {cp_step}:
            pat = tr.regex()
            cp = {{
                "step": step,
                "active_count": len(active),
                "initials_count": len(tr.initials()),
                "finals_count": len(tr.finals()),
                "regex_len": len(pat),
                "regex_sha12": hashlib.sha256(pat.encode("utf-8")).hexdigest()[:12],
            }}
    db.commit()
    final_pat = tr.regex()
    rx = re.compile(rf"^(?:{{final_pat}})$")
    matched_active = sum(1 for w in active if rx.match(w))
    false_pos = sum(1 for w in pool if w not in active and rx.match(w))
    Path("compiled_regex.txt").write_text(final_pat + "\\n", encoding="utf-8")
    db_adds = db.execute("SELECT COUNT(*) FROM ops WHERE op = 'add'").fetchone()[0]
    out = {{
        "steps": {n_ops},
        "checkpoint": cp,
        "final_active": len(active),
        "matched_active": matched_active,
        "false_positives": false_pos,
        "initials_count": len(tr.initials()),
        "finals_count": len(tr.finals()),
        "db_adds": db_adds,
        "regex_sha12": hashlib.sha256(final_pat.encode("utf-8")).hexdigest()[:12],
    }}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        schema = (
            'JSON object with keys: `"steps"` (int), `"checkpoint"` (object with `"step"`, `"active_count"`, '
            '`"initials_count"`, `"finals_count"`, `"regex_len"`, `"regex_sha12"`), `"final_active"` (int), '
            '`"matched_active"` (int), `"false_positives"` (int), `"initials_count"` (int), `"finals_count"` (int), '
            '`"db_adds"` (int), `"regex_sha12"` (str).'
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_ops=n_ops: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_A_NAME,
                language="python",
                oss_repo=repo,
                oss_files=["trieregex/__init__.py", "trieregex/memoizer.py", "trieregex/trieregex.py"],
                workspace_files={
                    "trieregex/__init__.py": init_py,
                    "trieregex/memoizer.py": memo_py,
                    "trieregex/trieregex.py": trie_py,
                    "run_trie.py": driver,
                },
                run_config={"runner": "python", "entry": "run_trie.py"},
                schema_description=schema,
                transition_steps=n_ops,
                has_sqlite_db=True,
            ),
        )

    tid = "w32a_py_trie_eval_bug_remove_cache"
    test_src = '''import re
from trieregex import TrieRegEx
tr = TrieRegEx()
words = [f"tok{i}" for i in range(60)]
tr.add(*words)
p1 = tr.regex()
assert re.fullmatch(p1, "tok15")
for i in range(0, 60, 2):
    tr.remove(f"tok{i}")
p2 = tr.regex()
assert p2 != p1, "Regex cache was not invalidated on remove()"
assert not re.fullmatch(p2, "tok16"), "Removed word tok16 still matches regex"
assert re.fullmatch(p2, "tok15"), "Remaining word tok15 must match regex"
assert len(tr.initials()) == 1 and tr.initials() == ["t"]
print("WAVE32_PASS")
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_A_NAME,
            language="python",
            oss_repo=repo,
            oss_files=["trieregex/__init__.py", "trieregex/memoizer.py", "trieregex/trieregex.py"],
            clean_workspace_files={
                "trieregex/__init__.py": init_py,
                "trieregex/memoizer.py": memo_py,
                "trieregex/trieregex.py": trie_py,
                "test_trie.py": test_src,
            },
            bug_file="trieregex/trieregex.py",
            bug_old="    def remove(self, *words):\n        # type: (str) -> None\n        \"\"\"Remove a word or words from the trie\"\"\"\n        self.add.clear_cache()\n        self.regex.clear_cache()",
            bug_new="    def remove(self, *words):\n        # type: (str) -> None\n        \"\"\"Remove a word or words from the trie\"\"\"\n        self.add.clear_cache()",
            run_config={"runner": "python", "entry": "test_trie.py"},
            transition_steps=90,
        ),
    )


# ===========================================================================
# 2. GO (Train: tidwall/tinylru, sean-public/fast-skiplist | Eval: dboslee/lru)
# ===========================================================================

def _build_go_tinylru(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "tidwall/tinylru"
    lru_go = read_repo_file("go", repo, "lru.go")
    go_mod = "module wave32app\n\ngo 1.22\n"

    scenarios = [
        ("cache_100", 12, 100, 50, 17, 7),
        ("cache_140", 16, 140, 70, 23, 11),
        ("cache_180", 10, 180, 90, 31, 9),
        ("cache_220", 20, 220, 110, 37, 13),
        ("cache_260", 14, 260, 130, 41, 8),
    ]
    for sname, cap, n_ops, cp_step, seed, resize_at in scenarios:
        tid = f"w32a_go_tinylru_exec_{sname}"
        main_go = f'''package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave32app/tinylru"
)

type Checkpoint struct {{
	Step     int `json:"step"`
	Len      int `json:"len"`
	Hits     int `json:"hits"`
	Misses   int `json:"misses"`
	Evicted  int `json:"evicted"`
	TopKey   string `json:"top_key"`
}}

type Result struct {{
	Ops            int        `json:"ops"`
	Checkpoint     Checkpoint `json:"checkpoint"`
	FinalLen       int        `json:"final_len"`
	Hits           int        `json:"hits"`
	Misses         int        `json:"misses"`
	Evictions      int        `json:"evictions"`
	Deletes        int        `json:"deletes"`
	SumValues      int        `json:"sum_values"`
	FinalOrderHead string     `json:"final_order_head"`
	TraceSha12     string     `json:"trace_sha12"`
}}

func main() {{
	var c tinylru.LRU
	c.Resize({cap})
	hits, misses, evictions, deletes := 0, 0, 0, 0
	var cp Checkpoint
	var logLines []string
	keySpace := {cap} * 2 + 5

	for step := 1; step <= {n_ops}; step++ {{
		k := fmt.Sprintf("k%02d", (step*{seed}+step/3)%keySpace)
		op := step % 5
		if step == {cp_step} + {resize_at} {{
			evKeys, _ := c.Resize({cap} - 3)
			evictions += len(evKeys)
			logLines = append(logLines, fmt.Sprintf("%d:resize:%d", step, len(evKeys)))
		}}
		if op == 0 || op == 1 || op == 3 {{
			_, _, _, _, ev := c.SetEvicted(k, step*3)
			if ev {{
				evictions++
			}}
			logLines = append(logLines, fmt.Sprintf("%d:set:%s:%v", step, k, ev))
		}} else if op == 2 {{
			if _, ok := c.Get(k); ok {{
				hits++
				logLines = append(logLines, fmt.Sprintf("%d:get:%s:hit", step, k))
			}} else {{
				misses++
				logLines = append(logLines, fmt.Sprintf("%d:get:%s:miss", step, k))
			}}
		}} else {{
			if _, ok := c.Delete(k); ok {{
				deletes++
				logLines = append(logLines, fmt.Sprintf("%d:del:%s:ok", step, k))
			}}
		}}
		if step == {cp_step} {{
			topKey := ""
			c.Range(func(key, _ interface{{}}) bool {{
				topKey = key.(string)
				return false
			}})
			cp = Checkpoint{{Step: step, Len: c.Len(), Hits: hits, Misses: misses, Evicted: evictions, TopKey: topKey}}
		}}
	}}

	sumVal := 0
	var headKeys []string
	c.Range(func(key, value interface{{}}) bool {{
		sumVal += value.(int)
		if len(headKeys) < 4 {{
			headKeys = append(headKeys, key.(string))
		}}
		return true
	}})
	trace := strings.Join(logLines, "\\n") + "\\n"
	_ = os.WriteFile("lru_trace.log", []byte(trace), 0644)
	h := sha256.Sum256([]byte(trace))
	res := Result{{
		Ops:            {n_ops},
		Checkpoint:     cp,
		FinalLen:       c.Len(),
		Hits:           hits,
		Misses:         misses,
		Evictions:      evictions,
		Deletes:        deletes,
		SumValues:      sumVal,
		FinalOrderHead: strings.Join(headKeys, ","),
		TraceSha12:     hex.EncodeToString(h[:])[:12],
	}}
	b, _ := json.Marshal(res)
	fmt.Println(string(b))
}}
'''
        schema = (
            'JSON object with keys: `"ops"` (int), `"checkpoint"` (object with `"step"`, `"len"`, '
            '`"hits"`, `"misses"`, `"evicted"`, `"top_key"`), `"final_len"` (int), `"hits"` (int), '
            '`"misses"` (int), `"evictions"` (int), `"deletes"` (int), `"sum_values"` (int), '
            '`"final_order_head"` (str), `"trace_sha12"` (str).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, main_go=main_go, schema=schema, n_ops=n_ops: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="go",
                oss_repo=repo,
                oss_files=["lru.go"],
                workspace_files={
                    "go.mod": go_mod,
                    "tinylru/lru.go": lru_go,
                    "main.go": main_go,
                },
                run_config={"runner": "go", "entry": "."},
                schema_description=schema,
                transition_steps=n_ops,
            ),
        )

    bugs = [
        (
            "get_no_promote",
            "	if lru.head.next != item {\n		lru.pop(item)\n		lru.push(item)\n	}\n	return item.value, true",
            "	if lru.head.next == item {\n		lru.pop(item)\n		lru.push(item)\n	}\n	return item.value, true",
            '''package main
import ("fmt"; "os"; "wave32app/tinylru")
func main() {
	var c tinylru.LRU
	c.Resize(3)
	c.Set("a", 1); c.Set("b", 2); c.Set("c", 3)
	if v, ok := c.Get("a"); !ok || v.(int) != 1 { os.Exit(1) }
	_, _, evK, _, ev := c.SetEvicted("d", 4)
	if !ev || evK != "b" {
		fmt.Fprintf(os.Stderr, "expected b evicted after Get(a), got %v (ev=%v)\\n", evK, ev)
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
''',
        ),
        (
            "evict_wrong_end",
            "func (lru *LRU) evict() *lruItem {\n	item := lru.tail.prev",
            "func (lru *LRU) evict() *lruItem {\n	item := lru.head.next",
            '''package main
import ("fmt"; "os"; "wave32app/tinylru")
func main() {
	var c tinylru.LRU
	c.Resize(4)
	for i := 0; i < 60; i++ {
		c.Set(fmt.Sprintf("k%d", i), i)
	}
	if !c.Contains("k59") || c.Contains("k0") {
		fmt.Fprintln(os.Stderr, "most recent key missing or oldest survived")
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
''',
        ),
        (
            "resize_off_by_one",
            "	for size < len(lru.items) {",
            "	for size+1 < len(lru.items) {",
            '''package main
import ("fmt"; "os"; "wave32app/tinylru")
func main() {
	var c tinylru.LRU
	c.Resize(10)
	for i := 0; i < 10; i++ { c.Set(i, i*2) }
	evK, _ := c.Resize(4)
	if c.Len() != 4 || len(evK) != 6 {
		fmt.Fprintf(os.Stderr, "expected len=4 ev=6, got len=%d ev=%d\\n", c.Len(), len(evK))
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
''',
        ),
    ]
    for bname, old_s, new_s, test_go in bugs:
        tid = f"w32a_go_tinylru_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_go=test_go: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="go",
                oss_repo=repo,
                oss_files=["lru.go"],
                clean_workspace_files={
                    "go.mod": go_mod,
                    "tinylru/lru.go": lru_go,
                    "main.go": test_go,
                },
                bug_file="tinylru/lru.go",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "go", "entry": "."},
                transition_steps=60,
            ),
        )


def _build_go_skiplist(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "sean-public/fast-skiplist"
    sl_go = read_repo_file("go", repo, "skiplist.go")
    ty_go = read_repo_file("go", repo, "type.go")
    go_mod = "module wave32sl\n\ngo 1.22\n"

    scenarios = [
        ("sl_90", 90, 45, 19),
        ("sl_120", 120, 60, 29),
        ("sl_150", 150, 75, 37),
        ("sl_180", 180, 90, 43),
        ("sl_210", 210, 105, 53),
    ]
    for sname, n_ops, cp_step, seed in scenarios:
        tid = f"w32a_go_sl_exec_{sname}"
        main_go = f'''package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"wave32sl/skiplist"
)

type Checkpoint struct {{
	Step     int     `json:"step"`
	Length   int     `json:"length"`
	MinKey   float64 `json:"min_key"`
	Hits     int     `json:"hits"`
	Removed  int     `json:"removed"`
}}

type Result struct {{
	Ops         int        `json:"ops"`
	Checkpoint  Checkpoint `json:"checkpoint"`
	FinalLength int        `json:"final_length"`
	Hits        int        `json:"hits"`
	Misses      int        `json:"misses"`
	Removed     int        `json:"removed"`
	First3Keys  []float64  `json:"first3_keys"`
	SumValues   int        `json:"sum_values"`
	SnapSha12   string     `json:"snap_sha12"`
}}

func main() {{
	sl := skiplist.New()
	hits, misses, removed := 0, 0, 0
	var cp Checkpoint
	for step := 1; step <= {n_ops}; step++ {{
		k := float64((step*{seed} + (step/4)*7) % 61)
		switch step % 4 {{
		case 0, 1:
			sl.Set(k, step*2+1)
		case 2:
			if sl.Get(k) != nil {{
				hits++
			}} else {{
				misses++
			}}
		case 3:
			if sl.Remove(k) != nil {{
				removed++
			}}
		}}
		if step == {cp_step} {{
			mk := -1.0
			if f := sl.Front(); f != nil {{
				mk = f.Key()
			}}
			cp = Checkpoint{{Step: step, Length: sl.Length, MinKey: mk, Hits: hits, Removed: removed}}
		}}
	}}

	var keys []float64
	var lines []string
	sumVal := 0
	for e := sl.Front(); e != nil; e = e.Next() {{
		v := e.Value().(int)
		sumVal += v
		if len(keys) < 3 {{
			keys = append(keys, e.Key())
		}}
		lines = append(lines, fmt.Sprintf("%.0f=%d", e.Key(), v))
	}}
	snap := strings.Join(lines, "\\n") + "\\n"
	_ = os.WriteFile("skiplist_snap.txt", []byte(snap), 0644)
	h := sha256.Sum256([]byte(snap))
	res := Result{{
		Ops:         {n_ops},
		Checkpoint:  cp,
		FinalLength: sl.Length,
		Hits:        hits,
		Misses:      misses,
		Removed:     removed,
		First3Keys:  keys,
		SumValues:   sumVal,
		SnapSha12:   hex.EncodeToString(h[:])[:12],
	}}
	b, _ := json.Marshal(res)
	fmt.Println(string(b))
}}
'''
        schema = (
            'JSON object with keys: `"ops"` (int), `"checkpoint"` (object with `"step"`, `"length"`, '
            '`"min_key"`, `"hits"`, `"removed"`), `"final_length"` (int), `"hits"` (int), `"misses"` (int), '
            '`"removed"` (int), `"first3_keys"` (list of numbers), `"sum_values"` (int), `"snap_sha12"` (str).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, main_go=main_go, schema=schema, n_ops=n_ops: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="go",
                oss_repo=repo,
                oss_files=["skiplist.go", "type.go"],
                workspace_files={
                    "go.mod": go_mod,
                    "skiplist/skiplist.go": sl_go,
                    "skiplist/type.go": ty_go,
                    "main.go": main_go,
                },
                run_config={"runner": "go", "entry": "."},
                schema_description=schema,
                transition_steps=n_ops,
            ),
        )

    bugs = [
        (
            "set_length_not_inc",
            "	list.Length++\n	return element",
            "	list.Length += 2\n	return element",
            '''package main
import ("fmt"; "os"; "wave32sl/skiplist")
func main() {
	sl := skiplist.New()
	for i := 0; i < 65; i++ { sl.Set(float64(i), i*10) }
	if sl.Length != 65 {
		fmt.Fprintf(os.Stderr, "expected Length 65, got %d\\n", sl.Length)
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
''',
        ),
        (
            "remove_length_not_dec",
            "		list.Length--\n		return element",
            "		list.Length -= 2\n		return element",
            '''package main
import ("fmt"; "os"; "wave32sl/skiplist")
func main() {
	sl := skiplist.New()
	for i := 0; i < 60; i++ { sl.Set(float64(i), i) }
	for i := 0; i < 60; i += 2 { sl.Remove(float64(i)) }
	if sl.Length != 30 {
		fmt.Fprintf(os.Stderr, "expected Length 30 after deletes, got %d\\n", sl.Length)
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
''',
        ),
        (
            "update_overwrites_wrong",
            "	if element = prevs[0].next[0]; element != nil && element.key <= key {\n		element.value = value\n		return element\n	}",
            "	if element = prevs[0].next[0]; element != nil && element.key < key {\n		element.value = value\n		return element\n	}",
            '''package main
import ("fmt"; "os"; "wave32sl/skiplist")
func main() {
	sl := skiplist.New()
	for i := 0; i < 50; i++ { sl.Set(float64(i%10), i) }
	if sl.Length != 10 {
		fmt.Fprintf(os.Stderr, "expected 10 unique keys, got %d\\n", sl.Length)
		os.Exit(1)
	}
	if e := sl.Get(5.0); e == nil || e.Value().(int) != 45 {
		fmt.Fprintf(os.Stderr, "expected key 5 value 45, got %v\\n", e)
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
''',
        ),
    ]
    for bname, old_s, new_s, test_go in bugs:
        tid = f"w32a_go_sl_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_go=test_go: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="go",
                oss_repo=repo,
                oss_files=["skiplist.go", "type.go"],
                clean_workspace_files={
                    "go.mod": go_mod,
                    "skiplist/skiplist.go": sl_go,
                    "skiplist/type.go": ty_go,
                    "main.go": test_go,
                },
                bug_file="skiplist/skiplist.go",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "go", "entry": "."},
                transition_steps=65,
            ),
        )


def _build_go_dboslee_lru_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "dboslee/lru"
    go_mod = read_repo_file("go", repo, "go.mod")
    lru_go = read_repo_file("go", repo, "lru.go")
    opt_go = read_repo_file("go", repo, "options.go")
    list_go = read_repo_file("go", repo, "internal/list.go")
    iface_go = read_repo_file("go", repo, "internal/interface.go")

    for sname, cap, n_ops, cp_step, seed in [
        ("generic_lru_110", 10, 110, 55, 17),
        ("generic_lru_170", 14, 170, 85, 29),
    ]:
        tid = f"w32a_go_dboslee_eval_{sname}"
        main_go = f'''package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"github.com/dboslee/lru"
)

type Checkpoint struct {{
	Step    int `json:"step"`
	Len     int `json:"len"`
	Hits    int `json:"hits"`
	Misses  int `json:"misses"`
	Deletes int `json:"deletes"`
}}

type Result struct {{
	Ops         int        `json:"ops"`
	Checkpoint  Checkpoint `json:"checkpoint"`
	FinalLen    int        `json:"final_len"`
	Hits        int        `json:"hits"`
	Misses      int        `json:"misses"`
	Deletes     int        `json:"deletes"`
	PeekHits    int        `json:"peek_hits"`
	LogSha12    string     `json:"log_sha12"`
}}

func main() {{
	c := lru.New[string, int](lru.WithCapacity({cap}))
	hits, misses, deletes, peekHits := 0, 0, 0, 0
	var cp Checkpoint
	var logLines []string
	keySpace := {cap} * 2 + 3
	for step := 1; step <= {n_ops}; step++ {{
		k := fmt.Sprintf("item_%02d", (step*{seed}+step/2)%keySpace)
		switch step % 5 {{
		case 0, 1:
			c.Set(k, step*5)
			logLines = append(logLines, fmt.Sprintf("%d:S:%s", step, k))
		case 2:
			if v, ok := c.Get(k); ok {{
				hits++
				logLines = append(logLines, fmt.Sprintf("%d:G:%s=%d", step, k, v))
			}} else {{
				misses++
				logLines = append(logLines, fmt.Sprintf("%d:G:%s=MISS", step, k))
			}}
		case 3:
			if _, ok := c.Peek(k); ok {{
				peekHits++
			}}
		case 4:
			if c.Delete(k) {{
				deletes++
				logLines = append(logLines, fmt.Sprintf("%d:D:%s", step, k))
			}}
		}}
		if step == {cp_step} {{
			cp = Checkpoint{{Step: step, Len: c.Len(), Hits: hits, Misses: misses, Deletes: deletes}}
		}}
	}}
	trace := strings.Join(logLines, "\\n") + "\\n"
	_ = os.WriteFile("cache_events.log", []byte(trace), 0644)
	h := sha256.Sum256([]byte(trace))
	out := Result{{
		Ops:        {n_ops},
		Checkpoint: cp,
		FinalLen:   c.Len(),
		Hits:       hits,
		Misses:     misses,
		Deletes:    deletes,
		PeekHits:   peekHits,
		LogSha12:   hex.EncodeToString(h[:])[:12],
	}}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}}
'''
        schema = (
            'JSON object with keys: `"ops"` (int), `"checkpoint"` (object with `"step"`, `"len"`, '
            '`"hits"`, `"misses"`, `"deletes"`), `"final_len"` (int), `"hits"` (int), `"misses"` (int), '
            '`"deletes"` (int), `"peek_hits"` (int), `"log_sha12"` (str).'
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, main_go=main_go, schema=schema, n_ops=n_ops: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_A_NAME,
                language="go",
                oss_repo=repo,
                oss_files=["go.mod", "lru.go", "options.go", "internal/list.go", "internal/interface.go"],
                workspace_files={
                    "go.mod": go_mod,
                    "lru.go": lru_go,
                    "options.go": opt_go,
                    "internal/list.go": list_go,
                    "internal/interface.go": iface_go,
                    "cmd/runner/main.go": main_go,
                },
                run_config={"runner": "go", "entry": "./cmd/runner"},
                schema_description=schema,
                transition_steps=n_ops,
            ),
        )

    tid = "w32a_go_dboslee_eval_bug_cap_evict"
    test_go = '''package main
import ("fmt"; "os"; "github.com/dboslee/lru")
func main() {
	c := lru.New[string, int](lru.WithCapacity(4))
	for i := 0; i < 60; i++ {
		c.Set(fmt.Sprintf("k%d", i), i)
	}
	if c.Len() != 4 {
		fmt.Fprintf(os.Stderr, "expected len 4, got %d\\n", c.Len())
		os.Exit(1)
	}
	if _, ok := c.Get("k59"); !ok {
		fmt.Fprintln(os.Stderr, "expected k59 present")
		os.Exit(1)
	}
	if _, ok := c.Get("k0"); ok {
		fmt.Fprintln(os.Stderr, "expected k0 evicted")
		os.Exit(1)
	}
	fmt.Println("WAVE32_PASS")
}
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_A_NAME,
            language="go",
            oss_repo=repo,
            oss_files=["go.mod", "lru.go", "options.go", "internal/list.go", "internal/interface.go"],
            clean_workspace_files={
                "go.mod": go_mod,
                "lru.go": lru_go,
                "options.go": opt_go,
                "internal/list.go": list_go,
                "internal/interface.go": iface_go,
                "cmd/runner/main.go": test_go,
            },
            bug_file="lru.go",
            bug_old="	if c.ll.Len() > c.options.capacity {\n		c.deleteElement(c.ll.Back())\n	}",
            bug_new="	if c.ll.Len() > c.options.capacity+1 {\n		c.deleteElement(c.ll.Back())\n	}",
            run_config={"runner": "go", "entry": "./cmd/runner"},
            transition_steps=60,
        ),
    )


# ===========================================================================
# 3. BASH (Train: damphat/kv-bash, ssledz/bash-fun | Eval: nk412/optparse)
# ===========================================================================

def _build_bash_kv_bash(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "damphat/kv-bash"
    kv_src = read_repo_file("bash", repo, "kv-bash")

    scenarios = [
        ("kv_ops_65", 65, 32, 7),
        ("kv_ops_85", 85, 42, 11),
        ("kv_ops_105", 105, 52, 13),
        ("kv_ops_125", 125, 62, 17),
        ("kv_ops_145", 145, 72, 19),
    ]
    for sname, n_ops, cp_step, seed in scenarios:
        tid = f"w32a_bash_kv_exec_{sname}"
        driver = f'''#!/usr/bin/env bash
set -eo pipefail
export KV_USER_DIR="$PWD/kv_store"
mkdir -p "$KV_USER_DIR"
source ./kv-bash

hits=0
dels=0
sets=0
cp_keys=0
cp_hits=0
cp_dels=0

for ((step=1; step<={n_ops}; step++)); do
  idx=$(( (step * {seed} + step / 3) % 19 ))
  key="acct_${{idx}}"
  op=$(( step % 4 ))
  if [[ $op -eq 0 || $op -eq 1 ]]; then
    kvset "$key" "val_$((step * 3 + idx))"
    sets=$((sets + 1))
  elif [[ $op -eq 2 ]]; then
    if val="$(kvget "$key" 2>/dev/null)" && [[ -n "$val" ]]; then
      hits=$((hits + 1))
    fi
  else
    if [[ -f "$KV_USER_DIR/$key" ]]; then
      kvdel "$key"
      dels=$((dels + 1))
    fi
  fi
  if [[ $step -eq {cp_step} ]]; then
    cp_keys=$(kvlist | wc -l | tr -d ' ')
    cp_hits=$hits
    cp_dels=$dels
  fi
done

kvlist | sort > kv_dump.txt
final_keys=$(wc -l < kv_dump.txt | tr -d ' ')
dump_sha=$(sha256sum kv_dump.txt | cut -c1-12)
printf '{{"ops":%d,"checkpoint":{{"step":%d,"keys":%d,"hits":%d,"dels":%d}},"sets":%d,"hits":%d,"dels":%d,"final_keys":%d,"dump_sha12":"%s"}}\\n' \
  {n_ops} {cp_step} "$cp_keys" "$cp_hits" "$cp_dels" "$sets" "$hits" "$dels" "$final_keys" "$dump_sha"
'''
        schema = (
            'JSON object with keys: `"ops"` (int), `"checkpoint"` (object with `"step"`, `"keys"`, '
            '`"hits"`, `"dels"`), `"sets"` (int), `"hits"` (int), `"dels"` (int), `"final_keys"` (int), '
            '`"dump_sha12"` (str).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_ops=n_ops: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="bash",
                oss_repo=repo,
                oss_files=["kv-bash"],
                workspace_files={"kv-bash": kv_src, "run_kv.sh": driver},
                run_config={"runner": "bash", "entry": "run_kv.sh"},
                schema_description=schema,
                transition_steps=n_ops,
            ),
        )

    bugs = [
        (
            "kvdel_noop",
            '	test -f "$kv_user_dir/$key" && rm -f "$kv_user_dir/$key"',
            '	test -f "$kv_user_dir/$key" && touch "$kv_user_dir/$key"',
            '''#!/usr/bin/env bash
set -eo pipefail
export KV_USER_DIR="$PWD/kv_test_store"
mkdir -p "$KV_USER_DIR"
source ./kv-bash
for i in $(seq 1 55); do kvset "k$i" "v$i"; done
for i in $(seq 1 25); do kvdel "k$i"; done
cnt=$(kvlist | wc -l | tr -d ' ')
[[ "$cnt" -eq 30 ]] || { echo "expected 30 keys, got $cnt" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "kvset_overwrites_wrong",
            '	echo "$value" > "$kv_user_dir/$key"',
            '	echo "$key" > "$kv_user_dir/$key"',
            '''#!/usr/bin/env bash
set -eo pipefail
export KV_USER_DIR="$PWD/kv_test_store"
mkdir -p "$KV_USER_DIR"
source ./kv-bash
for i in $(seq 1 50); do kvset "item_$i" "payload_$((i*7))"; done
got=$(kvget "item_42")
[[ "$got" == "payload_294" ]] || { echo "expected payload_294, got $got" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "kvclear_skipped",
            '	rm -rf "$kv_user_dir"',
            '	mkdir -p "$kv_user_dir"',
            '''#!/usr/bin/env bash
set -eo pipefail
export KV_USER_DIR="$PWD/kv_test_store"
mkdir -p "$KV_USER_DIR"
source ./kv-bash
for i in $(seq 1 50); do kvset "n$i" "$i"; done
kvclear
cnt=$(kvlist 2>/dev/null | wc -l | tr -d ' ')
[[ "$cnt" -eq 0 ]] || { echo "expected 0 keys after kvclear, got $cnt" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32a_bash_kv_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="bash",
                oss_repo=repo,
                oss_files=["kv-bash"],
                clean_workspace_files={"kv-bash": kv_src, "test_kv.sh": test_sh},
                bug_file="kv-bash",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_kv.sh"},
                transition_steps=55,
            ),
        )


def _build_bash_fun(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "ssledz/bash-fun"
    fun_sh = read_repo_file("bash", repo, "src/fun.sh")

    scenarios = [
        ("pipe_55", 55, 25, 3),
        ("pipe_70", 70, 35, 4),
        ("pipe_85", 85, 40, 5),
        ("pipe_100", 100, 50, 6),
        ("pipe_115", 115, 55, 7),
    ]
    for sname, n_items, cp_take, mod_k in scenarios:
        tid = f"w32a_bash_fun_exec_{sname}"
        driver = f'''#!/usr/bin/env bash
set -eo pipefail
source ./fun.sh

seq 1 {n_items} > nums.txt
cat nums.txt | map lambda a . 'echo $(plus $(mul $a 2) 1)' > mapped.txt
cat mapped.txt | {{ filter lambda a . '(( $a % {mod_k} != 0 ))' || true; }} > filtered.txt

cp_sum=$(head -n {cp_take} mapped.txt | sum)
cp_last=$(head -n {cp_take} mapped.txt | last)
total_sum=$(cat filtered.txt | sum)
filtered_cnt=$(wc -l < filtered.txt | tr -d ' ')
scan_tail=$(head -n 12 filtered.txt | scanl lambda a b . 'plus $a $b' | tail -n 1)
filt_sha=$(sha256sum filtered.txt | cut -c1-12)

printf '{{"items":%d,"checkpoint":{{"take":%d,"mapped_sum":%d,"mapped_last":%d}},"filtered_count":%d,"filtered_sum":%d,"scan12_last":%d,"filtered_sha12":"%s"}}\\n' \
  {n_items} {cp_take} "$cp_sum" "$cp_last" "$filtered_cnt" "$total_sum" "$scan_tail" "$filt_sha"
'''
        schema = (
            'JSON object with keys: `"items"` (int), `"checkpoint"` (object with `"take"`, '
            '`"mapped_sum"`, `"mapped_last"`), `"filtered_count"` (int), `"filtered_sum"` (int), '
            '`"scan12_last"` (int), `"filtered_sha12"` (str).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_items=n_items: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="bash",
                oss_repo=repo,
                oss_files=["src/fun.sh"],
                workspace_files={"fun.sh": fun_sh, "run_pipe.sh": driver},
                run_config={"runner": "bash", "entry": "run_pipe.sh"},
                schema_description=schema,
                transition_steps=n_items,
            ),
        )

    bugs = [
        (
            "sum_subtracts",
            "sum() {\n  foldl lambda a b . 'echo $(($a + $b))'\n}",
            "sum() {\n  foldl lambda a b . 'echo $(($a - $b))'\n}",
            '''#!/usr/bin/env bash
set -eo pipefail
source ./fun.sh
got=$(seq 1 50 | sum)
[[ "$got" -eq 1275 ]] || { echo "expected 1275, got $got" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "plus_wrong_op",
            "plus() {\n  echo $(($1 + $2))\n}",
            "plus() {\n  echo $(($1 + $2 + 1))\n}",
            '''#!/usr/bin/env bash
set -eo pipefail
source ./fun.sh
got=$(seq 1 40 | scanl lambda a b . 'plus $a $b' | tail -n 1)
[[ "$got" -eq 820 ]] || { echo "expected 820, got $got" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
        (
            "mul_wrong_op",
            "mul() {\n  ( set -f; echo $(($1 * $2)) )\n}",
            "mul() {\n  ( set -f; echo $(($1 + $2)) )\n}",
            '''#!/usr/bin/env bash
set -eo pipefail
source ./fun.sh
got=$(factorial 8)
[[ "$got" -eq 40320 ]] || { echo "expected 40320, got $got" >&2; exit 1; }
echo "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_sh in bugs:
        tid = f"w32a_bash_fun_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_sh=test_sh: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="bash",
                oss_repo=repo,
                oss_files=["src/fun.sh"],
                clean_workspace_files={"fun.sh": fun_sh, "test_fun.sh": test_sh},
                bug_file="fun.sh",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "bash", "entry": "test_fun.sh"},
                transition_steps=50,
            ),
        )


def _build_bash_optparse_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "nk412/optparse"
    opt_sh = read_repo_file("bash", repo, "optparse.bash")

    for sname, n_cmds, cp_step, seed in [
        ("cli_batch_55", 55, 28, 7),
        ("cli_batch_75", 75, 38, 11),
    ]:
        tid = f"w32a_bash_optparse_eval_{sname}"
        worker = '''#!/usr/bin/env bash
set -eo pipefail
source ./optparse.bash
optparse.define short=m long=mode desc="Mode" variable=MODE default=fast
optparse.define short=c long=count desc="Count" variable=COUNT default=1
optparse.define short=d long=dry desc="Dry run" variable=DRY default=false value=true
source $( optparse.build )
echo "${MODE}:${COUNT}:${DRY}"
'''
        driver = f'''#!/usr/bin/env bash
set -eo pipefail
total_count=0
dry_runs=0
safe_modes=0
cp_total=0
cp_dry=0
> batch_results.log

for ((i=1; i<={n_cmds}; i++)); do
  cnt=$(( (i * {seed}) % 9 + 1 ))
  args=(-c "$cnt")
  if (( i % 3 == 0 )); then
    args+=(--mode safe)
  elif (( i % 3 == 1 )); then
    args+=(-m batch)
  fi
  if (( i % 4 == 0 )); then
    args+=(--dry)
  fi
  out=$(bash ./worker.sh "${{args[@]}}")
  echo "$i:$out" >> batch_results.log
  IFS=':' read -r mode cval dval <<< "$out"
  total_count=$((total_count + cval))
  [[ "$dval" == "true" ]] && dry_runs=$((dry_runs + 1))
  [[ "$mode" == "safe" ]] && safe_modes=$((safe_modes + 1))
  if [[ $i -eq {cp_step} ]]; then
    cp_total=$total_count
    cp_dry=$dry_runs
  fi
done
sha=$(sha256sum batch_results.log | cut -c1-12)
printf '{{"commands":%d,"checkpoint":{{"step":%d,"total_count":%d,"dry_runs":%d}},"total_count":%d,"dry_runs":%d,"safe_modes":%d,"log_sha12":"%s"}}\\n' \
  {n_cmds} {cp_step} "$cp_total" "$cp_dry" "$total_count" "$dry_runs" "$safe_modes" "$sha"
'''
        schema = (
            'JSON object with keys: `"commands"` (int), `"checkpoint"` (object with `"step"`, '
            '`"total_count"`, `"dry_runs"`), `"total_count"` (int), `"dry_runs"` (int), '
            '`"safe_modes"` (int), `"log_sha12"` (str).'
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, worker=worker, driver=driver, schema=schema, n_cmds=n_cmds: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_A_NAME,
                language="bash",
                oss_repo=repo,
                oss_files=["optparse.bash"],
                workspace_files={
                    "optparse.bash": opt_sh,
                    "worker.sh": worker,
                    "run_batch.sh": driver,
                },
                run_config={"runner": "bash", "entry": "run_batch.sh"},
                schema_description=schema,
                transition_steps=n_cmds,
            ),
        )

    tid = "w32a_bash_optparse_eval_bug_default"
    test_sh = '''#!/usr/bin/env bash
set -eo pipefail
source ./optparse.bash
optparse.define short=n long=name desc="Name" variable=NAME default=alpha
optparse.define short=v long=verbose desc="Verbose" variable=VERB default=no value=yes
source $( optparse.build )
[[ "$NAME" == "alpha" ]] || { echo "expected default alpha, got $NAME" >&2; exit 1; }
[[ "$VERB" == "yes" ]] || { echo "expected VERB=yes, got $VERB" >&2; exit 1; }
echo "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_A_NAME,
            language="bash",
            oss_repo=repo,
            oss_files=["optparse.bash"],
            clean_workspace_files={"optparse.bash": opt_sh, "test_opt.sh": test_sh},
            bug_file="optparse.bash",
            bug_old='        if [ "$default" != "" ]; then\n                optparse_defaults="${optparse_defaults}#NL${variable}=${default}"\n        fi',
            bug_new='        if [ "$default" = "" ]; then\n                optparse_defaults="${optparse_defaults}#NL${variable}=${default}"\n        fi',
            run_config={"runner": "bash", "entry": "test_opt.sh", "args": ["--verbose"]},
            transition_steps=50,
        ),
    )


# ===========================================================================
# 4. SQLITE (Train: sqlite-audit-log, sql-sales-analytics | Eval: graph-memory-starter)
# ===========================================================================

def _build_sqlite_audit_log(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "MuhammadAbdullah80/sqlite-audit-log"
    schema_sql = read_repo_file("sqlite", repo, "schema.sql")

    scenarios = [
        ("audit_80", 80, 40, 11),
        ("audit_110", 110, 55, 17),
        ("audit_140", 140, 70, 23),
        ("audit_170", 170, 85, 29),
        ("audit_200", 200, 100, 31),
    ]
    for sname, n_events, cp_step, seed in scenarios:
        tid = f"w32a_sql_audit_exec_{sname}"
        driver = f'''import json, sqlite3
from pathlib import Path

def main():
    conn = sqlite3.connect("audit.db")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(Path("schema.sql").read_text(encoding="utf-8"))
    actors = ["alice", "bob", "carol", "svc_bot"]
    state = {{}}
    accepted = 0
    rejected = 0
    cp = None

    for step in range(1, {n_events} + 1):
        actor = actors[(step * {seed}) % len(actors)]
        eid = f"doc_{{(step * {seed} + step // 3) % 15}}"
        ts = f"2026-03-{{(step % 28) + 1:02d}}T{{(step * 3) % 24:02d}}:{{(step * 7) % 60:02d}}:00.000Z"
        cur = state.get(eid)
        try:
            if step % 13 == 0 and cur is not None:
                conn.execute("UPDATE audit_log SET actor = 'mallory' WHERE entity_id = ?", (eid,))
                conn.commit()
            elif step % 17 == 0:
                bad_before = json.dumps({{"v": 0}})
                bad_after = json.dumps({{"v": 1}})
                conn.execute(
                    "INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, before_json, after_json) "
                    "VALUES (?, ?, 'create', 'doc', ?, ?, ?)",
                    (ts, actor, eid, bad_before, bad_after),
                )
                conn.commit()
            elif cur is None:
                after = json.dumps({{"ver": 1, "score": step * 2}})
                conn.execute(
                    "INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, before_json, after_json) "
                    "VALUES (?, ?, 'create', 'doc', ?, NULL, ?)",
                    (ts, actor, eid, after),
                )
                conn.commit()
                state[eid] = after
                accepted += 1
            elif step % 7 == 0:
                conn.execute(
                    "INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, before_json, after_json) "
                    "VALUES (?, ?, 'delete', 'doc', ?, ?, NULL)",
                    (ts, actor, eid, cur),
                )
                conn.commit()
                del state[eid]
                accepted += 1
            elif step % 5 == 0:
                conn.execute(
                    "INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, before_json, after_json) "
                    "VALUES (?, ?, 'read', 'doc', ?, NULL, NULL)",
                    (ts, actor, eid),
                )
                conn.commit()
                accepted += 1
            else:
                prev_obj = json.loads(cur)
                after = json.dumps({{"ver": prev_obj["ver"] + 1, "score": prev_obj["score"] + step}})
                conn.execute(
                    "INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, before_json, after_json) "
                    "VALUES (?, ?, 'update', 'doc', ?, ?, ?)",
                    (ts, actor, eid, cur, after),
                )
                conn.commit()
                state[eid] = after
                accepted += 1
        except sqlite3.IntegrityError:
            conn.rollback()
            rejected += 1

        if step == {cp_step}:
            live_cnt = conn.execute("SELECT COUNT(*) FROM audit_entity_live").fetchone()[0]
            log_cnt = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
            cp = {{"step": step, "accepted": accepted, "rejected": rejected, "live_entities": live_cnt, "log_rows": log_cnt}}

    live_rows = conn.execute("SELECT entity_id, current_json FROM audit_entity_live ORDER BY entity_id").fetchall()
    total_score = sum(json.loads(j)["score"] for _, j in live_rows)
    by_action = dict(conn.execute("SELECT action, COUNT(*) FROM audit_log GROUP BY action ORDER BY action").fetchall())
    out = {{
        "events": {n_events},
        "checkpoint": cp,
        "accepted": accepted,
        "rejected": rejected,
        "final_log_rows": conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0],
        "final_live_entities": len(live_rows),
        "live_score_sum": total_score,
        "by_action": by_action,
    }}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        schema = (
            'JSON object with keys: `"events"` (int), `"checkpoint"` (object with `"step"`, `"accepted"`, '
            '`"rejected"`, `"live_entities"`, `"log_rows"`), `"accepted"` (int), `"rejected"` (int), '
            '`"final_log_rows"` (int), `"final_live_entities"` (int), `"live_score_sum"` (int), '
            '`"by_action"` (object mapping action name to count).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_events=n_events: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["schema.sql"],
                workspace_files={"schema.sql": schema_sql, "run_audit.py": driver},
                run_config={"runner": "python", "entry": "run_audit.py"},
                schema_description=schema,
                transition_steps=n_events,
                has_sqlite_db=True,
            ),
        )

    bugs = [
        (
            "allow_update_trigger",
            "CREATE TRIGGER audit_log_no_update\nBEFORE UPDATE ON audit_log\nBEGIN\n    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is not permitted');\nEND;",
            "CREATE TRIGGER audit_log_no_update\nBEFORE UPDATE ON audit_log\nFOR EACH ROW WHEN 0\nBEGIN\n    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is not permitted');\nEND;",
            r'''import sqlite3
from pathlib import Path
conn = sqlite3.connect("test_audit.db")
conn.execute("PRAGMA foreign_keys = ON")
conn.executescript(Path("schema.sql").read_text(encoding="utf-8"))
for i in range(1, 55):
    conn.execute("INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, after_json) VALUES (?, 'alice', 'create', 'order', ?, '{\"ok\":1}')", (f"2026-01-01T00:00:{i%60:02d}.000Z", f"o{i}"))
conn.commit()
blocked = False
try:
    conn.execute("UPDATE audit_log SET actor = 'eve' WHERE id = 1")
except sqlite3.IntegrityError:
    blocked = True
assert blocked, "UPDATE on audit_log must be rejected by trigger!"
print("WAVE32_PASS")
''',
        ),
        (
            "allow_delete_trigger",
            "CREATE TRIGGER audit_log_no_delete\nBEFORE DELETE ON audit_log\nBEGIN\n    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is not permitted');\nEND;",
            "CREATE TRIGGER audit_log_no_delete\nBEFORE DELETE ON audit_log\nFOR EACH ROW WHEN 0\nBEGIN\n    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is not permitted');\nEND;",
            r'''import sqlite3
from pathlib import Path
conn = sqlite3.connect("test_audit.db")
conn.execute("PRAGMA foreign_keys = ON")
conn.executescript(Path("schema.sql").read_text(encoding="utf-8"))
for i in range(1, 55):
    conn.execute("INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, after_json) VALUES (?, 'bob', 'create', 'item', ?, '{\"n\":1}')", (f"2026-01-02T00:00:{i%60:02d}.000Z", f"i{i}"))
conn.commit()
blocked = False
try:
    conn.execute("DELETE FROM audit_log WHERE id = 1")
except sqlite3.IntegrityError:
    blocked = True
assert blocked, "DELETE on audit_log must be rejected by trigger!"
print("WAVE32_PASS")
''',
        ),
        (
            "live_entity_includes_deleted",
            "SELECT * FROM audit_entity_current WHERE last_action <> 'delete';",
            "SELECT * FROM audit_entity_current WHERE last_action = 'delete';",
            r'''import sqlite3
from pathlib import Path
conn = sqlite3.connect("test_audit.db")
conn.execute("PRAGMA foreign_keys = ON")
conn.executescript(Path("schema.sql").read_text(encoding="utf-8"))
for i in range(1, 31):
    conn.execute("INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, after_json) VALUES (?, 'u', 'create', 'doc', ?, '{\"v\":1}')", (f"2026-01-03T00:00:{i:02d}.000Z", f"d{i}"))
for i in range(1, 11):
    conn.execute("INSERT INTO audit_log (recorded_at, actor, action, entity_type, entity_id, before_json) VALUES (?, 'u', 'delete', 'doc', ?, '{\"v\":1}')", (f"2026-01-03T01:00:{i:02d}.000Z", f"d{i}"))
conn.commit()
cnt = conn.execute("SELECT COUNT(*) FROM audit_entity_live").fetchone()[0]
assert cnt == 20, f"expected 20 live entities, got {cnt}"
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_py in bugs:
        tid = f"w32a_sql_audit_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_py=test_py: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["schema.sql"],
                clean_workspace_files={"schema.sql": schema_sql, "test_audit.py": test_py},
                bug_file="schema.sql",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "python", "entry": "test_audit.py"},
                transition_steps=55,
                has_sqlite_db=True,
            ),
        )


def _build_sqlite_sales_analytics(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "Swami529796/sql-sales-analytics"
    schema_sql = read_repo_file("sqlite", repo, "schema.sql")
    q01_sql = read_repo_file("sqlite", repo, "queries/01_sales_overview.sql")
    q02_sql = read_repo_file("sqlite", repo, "queries/02_customer_analysis.sql")

    scenarios = [
        ("sales_90", 90, 45, 7),
        ("sales_120", 120, 60, 11),
        ("sales_150", 150, 75, 13),
        ("sales_180", 180, 90, 17),
        ("sales_210", 210, 105, 19),
    ]
    for sname, n_orders, cp_order, seed in scenarios:
        tid = f"w32a_sql_sales_exec_{sname}"
        driver = f'''import json, re, sqlite3
from pathlib import Path

def split_q(txt):
    blocks = re.split(r"^-- (Q\\d+): (.+)$", txt, flags=re.MULTILINE)
    return {{num: body.strip() for num, _, body in zip(blocks[1::3], blocks[2::3], blocks[3::3])}}

def main():
    conn = sqlite3.connect("sales.db")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(Path("schema.sql").read_text(encoding="utf-8"))
    segs = ["Corporate", "Small Business", "Retail"]
    cities = ["Boston", "Austin", "Denver", "Seattle"]
    regs = ["North", "South", "East", "West"]
    cats = ["Hardware", "Software", "Services"]
    chans = ["Online", "Store", "Partner"]
    for cid in range(1, 21):
        conn.execute(
            "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)",
            (cid, f"Cust_{{cid:02d}}", segs[cid % 3], cities[cid % 4], regs[cid % 4], f"2025-0{{(cid % 6) + 1}}-01"),
        )
    for pid in range(1, 13):
        price = 40 + pid * 15
        cost = int(price * 0.6)
        conn.execute(
            "INSERT INTO products VALUES (?, ?, ?, ?, ?)",
            (pid, f"Prod_{{pid:02d}}", cats[pid % 3], price, cost),
        )
    conn.commit()
    q01 = split_q(Path("01_sales_overview.sql").read_text(encoding="utf-8"))
    q02 = split_q(Path("02_customer_analysis.sql").read_text(encoding="utf-8"))
    cp = None
    item_id = 1
    for oid in range(1, {n_orders} + 1):
        cid = ((oid * {seed}) % 20) + 1
        month = ((oid - 1) % 6) + 1
        day = ((oid * 5) % 27) + 1
        odate = f"2026-{{month:02d}}-{{day:02d}}"
        chan = chans[(oid + {seed}) % 3]
        status = "Cancelled" if oid % 11 == 0 else ("Returned" if oid % 17 == 0 else "Completed")
        conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", (oid, cid, odate, chan, status))
        for k in range(1, (oid % 2) + 2):
            pid = ((oid * 3 + k * {seed}) % 12) + 1
            qty = ((oid + k) % 4) + 1
            unit_price = 40 + pid * 15
            disc = 10.0 if (oid + k) % 5 == 0 else 0.0
            conn.execute("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", (item_id, oid, pid, qty, unit_price, disc))
            item_id += 1
        if oid == {cp_order}:
            conn.commit()
            rows_q1 = conn.execute(q01["Q01"]).fetchall()
            cp = {{
                "orders_loaded": oid,
                "months": len(rows_q1),
                "total_revenue": int(sum(r[2] for r in rows_q1)),
            }}
    conn.commit()
    r_q01 = conn.execute(q01["Q01"]).fetchall()
    r_q02 = conn.execute(q01["Q02"]).fetchall()
    r_q08 = conn.execute(q02["Q08"]).fetchall()
    out = {{
        "orders": {n_orders},
        "order_items": item_id - 1,
        "checkpoint": cp,
        "final_total_revenue": int(sum(r[2] for r in r_q01)),
        "top_category": r_q02[0][0],
        "top_category_margin_pct": float(r_q02[0][4]),
        "top_segment": r_q08[0][0],
        "top_segment_rev_per_cust": int(r_q08[0][3]),
    }}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        schema = (
            'JSON object with keys: `"orders"` (int), `"order_items"` (int), `"checkpoint"` (object with '
            '`"orders_loaded"`, `"months"`, `"total_revenue"`), `"final_total_revenue"` (int), '
            '`"top_category"` (str), `"top_category_margin_pct"` (number), `"top_segment"` (str), '
            '`"top_segment_rev_per_cust"` (int).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_orders=n_orders: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["schema.sql", "queries/01_sales_overview.sql", "queries/02_customer_analysis.sql"],
                workspace_files={
                    "schema.sql": schema_sql,
                    "01_sales_overview.sql": q01_sql,
                    "02_customer_analysis.sql": q02_sql,
                    "run_sales.py": driver,
                },
                run_config={"runner": "python", "entry": "run_sales.py"},
                schema_description=schema,
                transition_steps=n_orders,
                has_sqlite_db=True,
            ),
        )

    bugs = [
        (
            "margin_formula",
            "01_sales_overview.sql",
            "ROUND(100.0 * SUM(profit) / SUM(revenue), 1)       AS margin_pct",
            "ROUND(100.0 * SUM(revenue) / SUM(profit), 1)       AS margin_pct",
            '''import re, sqlite3
from pathlib import Path
conn = sqlite3.connect("t.db")
conn.executescript(Path("schema.sql").read_text())
conn.execute("INSERT INTO customers VALUES (1,'A','Corporate','Boston','North','2025-01-01')")
conn.execute("INSERT INTO products VALUES (1,'P1','Hardware',100,60)")
for i in range(1, 55):
    conn.execute("INSERT INTO orders VALUES (?,1,'2026-01-05','Online','Completed')", (i,))
    conn.execute("INSERT INTO order_items VALUES (?,?,1,2,100,0.0)", (i, i))
conn.commit()
blocks = re.split(r"^-- (Q\\d+): (.+)$", Path("01_sales_overview.sql").read_text(), flags=re.MULTILINE)
qs = {n: b.strip() for n, _, b in zip(blocks[1::3], blocks[2::3], blocks[3::3])}
row = conn.execute(qs["Q02"]).fetchone()
assert row[4] == 40.0, f"expected margin_pct=40.0, got {row[4]}"
print("WAVE32_PASS")
''',
        ),
        (
            "order_dir_asc",
            "01_sales_overview.sql",
            "GROUP BY category\nORDER BY revenue DESC;",
            "GROUP BY category\nORDER BY revenue ASC;",
            '''import re, sqlite3
from pathlib import Path
conn = sqlite3.connect("t.db")
conn.executescript(Path("schema.sql").read_text())
conn.execute("INSERT INTO customers VALUES (1,'A','Corporate','Boston','North','2025-01-01')")
conn.execute("INSERT INTO products VALUES (1,'P1','Hardware',200,100),(2,'P2','Services',50,20)")
for i in range(1, 51):
    conn.execute("INSERT INTO orders VALUES (?,1,'2026-02-05','Store','Completed')", (i,))
    conn.execute("INSERT INTO order_items VALUES (?,?,1,3,200,0.0)", (i*2-1, i))
    conn.execute("INSERT INTO order_items VALUES (?,?,2,1,50,0.0)", (i*2, i))
conn.commit()
blocks = re.split(r"^-- (Q\\d+): (.+)$", Path("01_sales_overview.sql").read_text(), flags=re.MULTILINE)
qs = {n: b.strip() for n, _, b in zip(blocks[1::3], blocks[2::3], blocks[3::3])}
rows = conn.execute(qs["Q02"]).fetchall()
assert rows[0][0] == "Hardware", f"expected Hardware first, got {rows[0][0]}"
print("WAVE32_PASS")
''',
        ),
        (
            "returning_cust_cmp",
            "02_customer_analysis.sql",
            "COUNT(DISTINCT CASE WHEN s.order_month > f.first_month THEN s.customer_id END) AS returning_customers",
            "COUNT(DISTINCT CASE WHEN s.order_month >= f.first_month THEN s.customer_id END) AS returning_customers",
            '''import re, sqlite3
from pathlib import Path
conn = sqlite3.connect("t.db")
conn.executescript(Path("schema.sql").read_text())
conn.execute("INSERT INTO customers VALUES (1,'A','Corporate','Boston','North','2025-01-01'),(2,'B','Retail','Austin','South','2025-01-01')")
conn.execute("INSERT INTO products VALUES (1,'P1','Hardware',100,60)")
oid = 1
for m in ("2026-01-10", "2026-02-10", "2026-03-10"):
    for _ in range(18):
        conn.execute("INSERT INTO orders VALUES (?,1,?,'Online','Completed')", (oid, m))
        conn.execute("INSERT INTO order_items VALUES (?,?,1,1,100,0.0)", (oid, oid))
        oid += 1
conn.commit()
blocks = re.split(r"^-- (Q\\d+): (.+)$", Path("02_customer_analysis.sql").read_text(), flags=re.MULTILINE)
qs = {n: b.strip() for n, _, b in zip(blocks[1::3], blocks[2::3], blocks[3::3])}
rows = conn.execute(qs["Q09"]).fetchall()
assert rows[0] == ("2026-01", 1, 0), f"expected ('2026-01', 1, 0), got {rows[0]}"
assert rows[1] == ("2026-02", 0, 1), f"expected ('2026-02', 0, 1), got {rows[1]}"
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, bfile, old_s, new_s, test_py in bugs:
        tid = f"w32a_sql_sales_bug_{bname}"
        ws = {
            "schema.sql": schema_sql,
            "01_sales_overview.sql": q01_sql,
            "02_customer_analysis.sql": q02_sql,
            "test_sales.py": test_py,
        }
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, ws=ws, bfile=bfile, old_s=old_s, new_s=new_s: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["schema.sql", "queries/01_sales_overview.sql", "queries/02_customer_analysis.sql"],
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "python", "entry": "test_sales.py"},
                transition_steps=54,
                has_sqlite_db=True,
            ),
        )


def _build_sqlite_graph_memory_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "Glitch-Cat-Club/graph-memory-starter"
    schema_sql = read_repo_file("sqlite", repo, "src/schema.sql")
    recall_py = read_repo_file("sqlite", repo, "src/recall.py")

    for sname, n_nodes, n_edges, cp_edge, hops in [
        ("graph_walk_65", 24, 65, 32, 2),
        ("graph_walk_95", 32, 95, 48, 3),
    ]:
        tid = f"w32a_sql_graph_eval_{sname}"
        driver = f'''import json, sqlite3
from pathlib import Path
import recall

def main():
    db_path = Path("graph.db")
    conn = sqlite3.connect(db_path)
    conn.executescript(Path("schema.sql").read_text(encoding="utf-8"))
    recall.DB = db_path
    for i in range(1, {n_nodes} + 1):
        conn.execute(
            "INSERT INTO entities VALUES (?, ?, ?, ?, ?)",
            (f"e{{i}}", f"Node{{i:02d}}", "service", f"Service node {{i}}", f"doc_{{i%5}}.md"),
        )
        conn.execute("INSERT INTO aliases VALUES (?, ?)", (f"e{{i}}", f"svc{{i:02d}}"))
    cp = None
    preds = ["depends_on", "calls", "notifies", "owns"]
    for k in range(1, {n_edges} + 1):
        src = ((k * 3) % {n_nodes}) + 1
        dst = ((k * 7 + 1) % {n_nodes}) + 1
        if src == dst:
            dst = (dst % {n_nodes}) + 1
        conn.execute(
            "INSERT INTO relations VALUES (?, ?, ?, ?)",
            (f"e{{src}}", f"e{{dst}}", preds[k % len(preds)], f"edge_{{k%4}}.md"),
        )
        if k == {cp_edge}:
            conn.commit()
            res_cp = recall.recall("check svc01 status", hops={hops}, top_k=50)
            cp = {{"edges_loaded": k, "triples": len(res_cp.triples), "notes": len(res_cp.notes)}}
    conn.commit()
    res_final = recall.recall("investigate svc01 and svc05 failure", hops={hops}, top_k=80)
    out = {{
        "nodes": {n_nodes},
        "edges": {n_edges},
        "hops": {hops},
        "checkpoint": cp,
        "final_triples": len(res_final.triples),
        "final_notes": len(res_final.notes),
        "first_triple": list(res_final.triples[0][:3]) if res_final.triples else [],
        "last_triple": list(res_final.triples[-1][:3]) if res_final.triples else [],
    }}
    print(json.dumps(out, separators=(",", ":")))

if __name__ == "__main__":
    main()
'''
        schema = (
            'JSON object with keys: `"nodes"` (int), `"edges"` (int), `"hops"` (int), '
            '`"checkpoint"` (object with `"edges_loaded"`, `"triples"`, `"notes"`), `"final_triples"` (int), '
            '`"final_notes"` (int), `"first_triple"` (list of 3 strings), `"last_triple"` (list of 3 strings).'
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_edges=n_edges: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_A_NAME,
                language="sqlite",
                oss_repo=repo,
                oss_files=["src/schema.sql", "src/recall.py"],
                workspace_files={
                    "schema.sql": schema_sql,
                    "recall.py": recall_py,
                    "run_graph.py": driver,
                },
                run_config={"runner": "python", "entry": "run_graph.py"},
                schema_description=schema,
                transition_steps=n_edges,
                has_sqlite_db=True,
            ),
        )

    tid = "w32a_sql_graph_eval_bug_depth"
    test_py = '''import sqlite3
from pathlib import Path
import recall
db_path = Path("graph.db")
conn = sqlite3.connect(db_path)
conn.executescript(Path("schema.sql").read_text())
recall.DB = db_path
for i in range(1, 16):
    conn.execute("INSERT INTO entities VALUES (?, ?, 'svc', 'd', 'f.md')", (f"e{i}", f"Alpha{i}"))
for i in range(1, 15):
    conn.execute("INSERT INTO relations VALUES (?, ?, 'links', 'f.md')", (f"e{i}", f"e{i+1}"))
conn.commit()
r1 = recall.recall("Alpha1", hops=1, top_k=50)
r2 = recall.recall("Alpha1", hops=2, top_k=50)
assert len(r2.triples) > len(r1.triples), f"2-hop ({len(r2.triples)}) must exceed 1-hop ({len(r1.triples)})"
assert any(t[2] == "Alpha3" for t in r2.triples), "Expected Alpha3 reachable at 2 hops"
print("WAVE32_PASS")
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_A_NAME,
            language="sqlite",
            oss_repo=repo,
            oss_files=["src/schema.sql", "src/recall.py"],
            clean_workspace_files={
                "schema.sql": schema_sql,
                "recall.py": recall_py,
                "test_graph.py": test_py,
            },
            bug_file="recall.py",
            bug_old="  WHERE w.depth < ?",
            bug_new="  WHERE w.depth < ? - 1",
            run_config={"runner": "python", "entry": "test_graph.py"},
            transition_steps=50,
            has_sqlite_db=True,
        ),
    )


# ===========================================================================
# 5. LUA (Train: rxi/shash, unindented/lua-fsm | Eval: rxi/tick)
# ===========================================================================

def _build_lua_shash(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "rxi/shash"
    shash_lua = read_repo_file("lua", repo, "shash.lua")

    scenarios = [
        ("grid_80", 32, 80, 40, 11),
        ("grid_110", 32, 110, 55, 17),
        ("grid_140", 64, 140, 70, 23),
        ("grid_170", 48, 170, 85, 29),
        ("grid_200", 64, 200, 100, 31),
    ]
    for sname, cellsize, n_steps, cp_step, seed in scenarios:
        tid = f"w32a_lua_shash_exec_{sname}"
        driver = f'''local shash = require("shash")
local g = shash.new({cellsize})
local objs = {{}}
for i = 1, 18 do
  local x = (i * {seed}) % 160
  local y = (i * 19) % 160
  local obj = {{ id = i, x = x, y = y }}
  objs[i] = obj
  g:add(obj, x, y, 24, 24)
end

local overlaps_total = 0
local removes = 0
local cp = nil
local fh = assert(io.open("shash_trace.log", "w"))

for step = 1, {n_steps} do
  local idx = ((step * {seed}) % 18) + 1
  local o = objs[idx]
  if o then
    if step % 19 == 0 then
      g:remove(o)
      objs[idx] = nil
      removes = removes + 1
      fh:write(string.format("%d:rem:%d\\n", step, idx))
    else
      o.x = (o.x + (step * 7) % 29) % 180
      o.y = (o.y + (step * 5) % 23) % 180
      g:update(o, o.x, o.y, 24, 24)
      local hits = 0
      g:each(o, function(other) hits = hits + 1 end)
      overlaps_total = overlaps_total + hits
      fh:write(string.format("%d:upd:%d:%d\\n", step, idx, hits))
    end
  end
  if step == {cp_step} then
    cp = {{
      step = step,
      entities = g:info("entities"),
      cells = g:info("cells"),
      overlaps = overlaps_total,
    }}
  end
end
fh:close()

local qhits = 0
g:each(20, 20, 100, 100, function(o) qhits = qhits + 1 end)
print(string.format(
  '{{"steps":%d,"checkpoint":{{"step":%d,"entities":%d,"cells":%d,"overlaps":%d}},"final_entities":%d,"final_cells":%d,"removes":%d,"overlaps_total":%d,"window_hits":%d}}',
  {n_steps}, cp.step, cp.entities, cp.cells, cp.overlaps,
  g:info("entities"), g:info("cells"), removes, overlaps_total, qhits
))
'''
        schema = (
            'JSON object with keys: `"steps"` (int), `"checkpoint"` (object with `"step"`, `"entities"`, '
            '`"cells"`, `"overlaps"`), `"final_entities"` (int), `"final_cells"` (int), `"removes"` (int), '
            '`"overlaps_total"` (int), `"window_hits"` (int).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_steps=n_steps: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["shash.lua"],
                workspace_files={"shash.lua": shash_lua, "run_shash.lua": driver},
                run_config={"runner": "lua", "entry": "run_shash.lua"},
                schema_description=schema,
                transition_steps=n_steps,
            ),
        )

    bugs = [
        (
            "overlap_boundary",
            "  return e1[3] > e2[1] and e1[1] < e2[3] and e1[4] > e2[2] and e1[2] < e2[4]",
            "  return e1[3] > e2[1] and e1[1] < e2[3] and e1[4] < e2[2] and e1[2] < e2[4]",
            '''local shash = require("shash")
local g = shash.new(32)
local a, b = {id=1}, {id=2}
g:add(a, 10, 10, 20, 20)
g:add(b, 20, 20, 20, 20)
local cnt = 0
for step = 1, 50 do
  g:update(b, 15 + (step % 5), 15, 20, 20)
  g:each(a, function() cnt = cnt + 1 end)
end
assert(cnt == 50, "expected 50 overlaps, got " .. cnt)
print("WAVE32_PASS")
''',
        ),
        (
            "remove_keeps_entity",
            "  -- Remove from main entities table\n  self.entities[obj] = nil",
            "  -- Remove from main entities table\n  -- omitted self.entities[obj] = nil",
            '''local shash = require("shash")
local g = shash.new(32)
local objs = {}
for i = 1, 55 do
  objs[i] = {id = i}
  g:add(objs[i], i*4, i*4, 10, 10)
end
for i = 1, 25 do g:remove(objs[i]) end
assert(g:info("entities") == 30, "expected 30 entities, got " .. g:info("entities"))
print("WAVE32_PASS")
''',
        ),
        (
            "clear_skips_entities",
            "  for k in pairs(self.entities) do\n    self.entities[k] = nil\n  end",
            "  for k in pairs(self.entities) do\n    -- skipped clear\n  end",
            '''local shash = require("shash")
local g = shash.new(32)
for i = 1, 50 do g:add({id=i}, i*3, i*3, 8, 8) end
g:clear()
assert(g:info("entities") == 0 and g:info("cells") == 0, "expected empty grid")
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_lua in bugs:
        tid = f"w32a_lua_shash_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_lua=test_lua: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["shash.lua"],
                clean_workspace_files={"shash.lua": shash_lua, "test_shash.lua": test_lua},
                bug_file="shash.lua",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "lua", "entry": "test_shash.lua"},
                transition_steps=55,
            ),
        )


def _build_lua_fsm(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "unindented/lua-fsm"
    fsm_lua = read_repo_file("lua", repo, "src/fsm.lua")

    scenarios = [
        ("proto_90", 90, 45, 7),
        ("proto_120", 120, 60, 11),
        ("proto_150", 150, 75, 13),
        ("proto_180", 180, 90, 17),
        ("proto_210", 210, 105, 19),
    ]
    for sname, n_steps, cp_step, seed in scenarios:
        tid = f"w32a_lua_fsm_exec_{sname}"
        driver = f'''local fsm = require("fsm")
local changes = 0
local blocked = 0
local m = fsm.create({{
  initial = "closed",
  events = {{
    {{ name = "listen",  from = "closed",      to = "listening" }},
    {{ name = "accept",  from = "listening",   to = "established" }},
    {{ name = "pause",   from = "established", to = "paused" }},
    {{ name = "resume",  from = "paused",      to = "established" }},
    {{ name = "close",   from = "*",           to = "closed" }},
  }},
  callbacks = {{
    on_before_accept = function(self, ev, from, to, token)
      if token and (token % 5 == 0) then
        blocked = blocked + 1
        return false
      end
    end,
    on_change_state = function(self, ev, from, to)
      changes = changes + 1
    end,
  }},
}})

local evs = {{"listen", "accept", "pause", "resume", "close"}}
local succeeded, skipped, cancelled = 0, 0, 0
local cp = nil
local fh = assert(io.open("fsm_events.log", "w"))

for step = 1, {n_steps} do
  local ev = evs[((step * {seed} + changes) % #evs) + 1]
  local rc = -1
  if m.can(ev) then
    rc = m[ev](step)
    if rc == fsm.SUCCEEDED then
      succeeded = succeeded + 1
    elseif rc == fsm.CANCELLED then
      cancelled = cancelled + 1
    end
  else
    skipped = skipped + 1
  end
  fh:write(string.format("%d:%s:%s:%d\\n", step, ev, m.current, rc))
  if step == {cp_step} then
    cp = {{ step = step, state = m.current, succeeded = succeeded, cancelled = cancelled, changes = changes }}
  end
end
fh:close()

print(string.format(
  '{{"steps":%d,"checkpoint":{{"step":%d,"state":"%s","succeeded":%d,"cancelled":%d,"changes":%d}},"final_state":"%s","succeeded":%d,"skipped":%d,"cancelled":%d,"changes":%d,"blocked":%d}}',
  {n_steps}, cp.step, cp.state, cp.succeeded, cp.cancelled, cp.changes,
  m.current, succeeded, skipped, cancelled, changes, blocked
))
'''
        schema = (
            'JSON object with keys: `"steps"` (int), `"checkpoint"` (object with `"step"`, `"state"`, '
            '`"succeeded"`, `"cancelled"`, `"changes"`), `"final_state"` (str), `"succeeded"` (int), '
            '`"skipped"` (int), `"cancelled"` (int), `"changes"` (int), `"blocked"` (int).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_steps=n_steps: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["src/fsm.lua"],
                workspace_files={"fsm.lua": fsm_lua, "run_fsm.lua": driver},
                run_config={"runner": "lua", "entry": "run_fsm.lua"},
                schema_description=schema,
                transition_steps=n_steps,
            ),
        )

    bugs = [
        (
            "before_cancel_ignored",
            'local function before_event(self, event, _, _, args)\n  local specific = do_callback(self["on_before_" .. event], args)\n  local general = do_callback(self["on_before_event"], args)\n\n  if specific == false or general == false then\n    return false\n  end\nend',
            'local function before_event(self, event, _, _, args)\n  local specific = do_callback(self["on_before_" .. event], args)\n  local general = do_callback(self["on_before_event"], args)\n\n  if specific == false and general == false then\n    return false\n  end\nend',
            '''local fsm = require("fsm")
local m = fsm.create({
  initial = "a",
  events = { {name="go", from="a", to="b"}, {name="back", from="b", to="a"} },
  callbacks = {
    on_before_go = function(self, e, f, t, ok) if not ok then return false end end,
  },
})
local c = 0
for i = 1, 60 do
  if m.go(i % 2 == 0) == fsm.CANCELLED then c = c + 1 else m.back() end
end
assert(c == 30, "expected 30 cancelled, got " .. c)
print("WAVE32_PASS")
''',
        ),
        (
            "wildcard_broken",
            'M.WILDCARD      = "*"',
            'M.WILDCARD      = "ANY"',
            '''local fsm = require("fsm")
local m = fsm.create({
  initial = "a",
  events = { {name="step", from="a", to="b"}, {name="reset", from="*", to="a"} },
})
for i = 1, 50 do
  assert(m.step() == fsm.SUCCEEDED)
  assert(m.reset() == fsm.SUCCEEDED)
end
assert(m.current == "a")
print("WAVE32_PASS")
''',
        ),
        (
            "is_check_inverted",
            "    return self.current == state\n  end",
            "    return self.current ~= state\n  end",
            '''local fsm = require("fsm")
local m = fsm.create({
  initial = "init",
  events = { {name="run", from="init", to="busy"}, {name="done", from="busy", to="init"} },
})
for i = 1, 50 do
  assert(m.is("init"))
  m.run()
  assert(m.is("busy"))
  m.done()
end
print("WAVE32_PASS")
''',
        ),
    ]
    for bname, old_s, new_s, test_lua in bugs:
        tid = f"w32a_lua_fsm_bug_{bname}"
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, old_s=old_s, new_s=new_s, test_lua=test_lua: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["src/fsm.lua"],
                clean_workspace_files={"fsm.lua": fsm_lua, "test_fsm.lua": test_lua},
                bug_file="fsm.lua",
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "lua", "entry": "test_fsm.lua"},
                transition_steps=60,
            ),
        )


def _build_lua_tick_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "rxi/tick"
    tick_lua = read_repo_file("lua", repo, "tick.lua")

    for sname, n_ticks, cp_tick, fast_period in [
        ("sched_100", 100, 50, 4),
        ("sched_160", 160, 80, 5),
    ]:
        tid = f"w32a_lua_tick_eval_{sname}"
        driver = f'''local tick = require("tick")
local grp = tick.group()
local fast_fires = 0
local slow_fires = 0
local chained_fires = 0
local stopped_ev = nil

local ev_fast = grp:recur(function() fast_fires = fast_fires + 1 end, {fast_period})
grp:recur(function() slow_fires = slow_fires + 1 end, 11)
grp:delay(function() chained_fires = chained_fires + 1 end, 15)
  :after(function() chained_fires = chained_fires + 10 end, 10)
  :after(function() chained_fires = chained_fires + 100 end, 20)

local cp = nil
local fh = assert(io.open("tick_log.txt", "w"))
for t = 1, {n_ticks} do
  if t == {cp_tick} + 10 then
    ev_fast:stop()
    stopped_ev = t
  end
  grp:update(1)
  fh:write(string.format("%d:%d:%d:%d\\n", t, fast_fires, slow_fires, chained_fires))
  if t == {cp_tick} then
    cp = {{ tick = t, fast = fast_fires, slow = slow_fires, chained = chained_fires, active = #grp }}
  end
end
fh:close()

print(string.format(
  '{{"ticks":%d,"checkpoint":{{"tick":%d,"fast":%d,"slow":%d,"chained":%d,"active":%d}},"fast_fires":%d,"slow_fires":%d,"chained_fires":%d,"stopped_at":%d,"final_active":%d}}',
  {n_ticks}, cp.tick, cp.fast, cp.slow, cp.chained, cp.active,
  fast_fires, slow_fires, chained_fires, stopped_ev, #grp
))
'''
        schema = (
            'JSON object with keys: `"ticks"` (int), `"checkpoint"` (object with `"tick"`, `"fast"`, '
            '`"slow"`, `"chained"`, `"active"`), `"fast_fires"` (int), `"slow_fires"` (int), '
            '`"chained_fires"` (int), `"stopped_at"` (int), `"final_active"` (int).'
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_ticks=n_ticks: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_A_NAME,
                language="lua",
                oss_repo=repo,
                oss_files=["tick.lua"],
                workspace_files={"tick.lua": tick_lua, "run_tick.lua": driver},
                run_config={"runner": "lua", "entry": "run_tick.lua"},
                schema_description=schema,
                transition_steps=n_ticks,
            ),
        )

    tid = "w32a_lua_tick_eval_bug_recur_timer"
    test_lua = '''local tick = require("tick")
local grp = tick.group()
local n = 0
grp:recur(function() n = n + 1 end, 5)
for t = 1, 100 do grp:update(1) end
assert(n == 20, "expected 20 recurring fires, got " .. n)
print("WAVE32_PASS")
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_A_NAME,
            language="lua",
            oss_repo=repo,
            oss_files=["tick.lua"],
            clean_workspace_files={"tick.lua": tick_lua, "test_tick.lua": test_lua},
            bug_file="tick.lua",
            bug_old="      if e.recur then\n        e.timer = e.timer + e.delay\n      else",
            bug_new="      if e.recur then\n        e.timer = e.timer + e.delay * 2\n      else",
            run_config={"runner": "lua", "entry": "test_tick.lua"},
            transition_steps=100,
        ),
    )


# ===========================================================================
# 6. TCL (Train: ecky-l/tclooh, level44/design-patterns-in-tcl | Eval: hoodiecrow/Tclook)
# ===========================================================================

def _build_tcl_tclooh(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "ecky-l/tclooh"
    tclooh_tcl = read_repo_file("tcl", repo, "tclooh.tcl")
    factory_tcl = read_repo_file("tcl", repo, "ooh-factory.tcl")
    singleton_tcl = read_repo_file("tcl", repo, "ooh-singleton.tcl")

    scenarios = [
        ("pool_70", 70, 35, 3),
        ("pool_90", 90, 45, 4),
        ("pool_110", 110, 55, 5),
        ("pool_130", 130, 65, 3),
        ("pool_150", 150, 75, 4),
    ]
    for sname, n_ops, cp_step, destroy_mod in scenarios:
        tid = f"w32a_tcl_ooh_exec_{sname}"
        driver = f'''source tclooh.tcl
source ooh-factory.tcl
source ooh-singleton.tcl

::ooh::factory create Worker {{
    property wid 0
    property load 0
    construct {{args}} {{
        my configure {{*}}$args
    }}
}}

::ooh::singleton create Registry {{
    property total_created 0
    property total_destroyed 0
}}

set reg [Registry new]
set live {{}}
set cp_live 0
set cp_created 0
set cp_destroyed 0
set fh [open "pool_trace.log" w]

for {{set step 1}} {{$step <= {n_ops}}} {{incr step}} {{
    if {{($step % {destroy_mod} == 0) && ([llength $live] > 0)}} {{
        set target [lindex $live 0]
        set live [lrange $live 1 end]
        $target destroy
        $reg configure -total_destroyed [expr {{[$reg cget -total_destroyed] + 1}}]
        puts $fh "$step:destroy:[llength [Worker objects]]"
    }} else {{
        set w [Worker new -wid $step -load [expr {{($step * 7) % 19}}]]
        lappend live $w
        $reg configure -total_created [expr {{[$reg cget -total_created] + 1}}]
        puts $fh "$step:create:$step:[llength [Worker objects]]"
    }}
    if {{$step == {cp_step}}} {{
        set cp_live [llength [Worker objects]]
        set cp_created [$reg cget -total_created]
        set cp_destroyed [$reg cget -total_destroyed]
    }}
}}
close $fh

set load_sum 0
foreach w [Worker objects] {{
    incr load_sum [$w cget -load]
}}
set same_reg [expr {{([Registry new] eq $reg) ? "true" : "false"}}]
set fmt "{{\\"ops\\":%d,\\"checkpoint\\":{{\\"step\\":%d,\\"live\\":%d,\\"created\\":%d,\\"destroyed\\":%d}},\\"final_live\\":%d,\\"total_created\\":%d,\\"total_destroyed\\":%d,\\"load_sum\\":%d,\\"singleton_same\\":%s}}"
puts [format $fmt {n_ops} {cp_step} $cp_live $cp_created $cp_destroyed [llength [Worker objects]] [$reg cget -total_created] [$reg cget -total_destroyed] $load_sum $same_reg]
'''
        schema = (
            'JSON object with keys: `"ops"` (int), `"checkpoint"` (object with `"step"`, `"live"`, '
            '`"created"`, `"destroyed"`), `"final_live"` (int), `"total_created"` (int), '
            '`"total_destroyed"` (int), `"load_sum"` (int), `"singleton_same"` (bool).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_ops=n_ops: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["tclooh.tcl", "ooh-factory.tcl", "ooh-singleton.tcl"],
                workspace_files={
                    "tclooh.tcl": tclooh_tcl,
                    "ooh-factory.tcl": factory_tcl,
                    "ooh-singleton.tcl": singleton_tcl,
                    "run_pool.tcl": driver,
                },
                run_config={"runner": "tcl", "entry": "run_pool.tcl"},
                schema_description=schema,
                transition_steps=n_ops,
            ),
        )

    bugs = [
        (
            "factory_remove_broken",
            "ooh-factory.tcl",
            "        if {$idx >= 0} {\n            set _Objects [lreplace $_Objects $idx $idx]\n        }",
            "        if {$idx > 9999} {\n            set _Objects [lreplace $_Objects $idx $idx]\n        }",
            '''source tclooh.tcl
source ooh-factory.tcl
::ooh::factory create Item { property k 0 }
set list {}
for {set i 1} {$i <= 60} {incr i} { lappend list [Item new] }
for {set i 0} {$i < 25} {incr i} { [lindex $list $i] destroy }
set rem [llength [Item objects]]
if {$rem != 35} { puts stderr "expected 35 live items, got $rem"; exit 1 }
puts "WAVE32_PASS"
''',
        ),
        (
            "factory_no_track",
            "ooh-factory.tcl",
            "    method new {args} {\n        set obj [next {*}$args]\n        lappend _Objects $obj",
            "    method new {args} {\n        set obj [next {*}$args]\n        # omitted tracking",
            '''source tclooh.tcl
source ooh-factory.tcl
::ooh::factory create Job { property n 0 }
for {set i 1} {$i <= 50} {incr i} { Job new }
set cnt [llength [Job objects]]
if {$cnt != 50} { puts stderr "expected 50 tracked jobs, got $cnt"; exit 1 }
puts "WAVE32_PASS"
''',
        ),
        (
            "singleton_returns_new",
            "ooh-singleton.tcl",
            "        if {$Instance != {}} {\n            return $Instance\n        }",
            "        if {$Instance == {}} {\n            return $Instance\n        }",
            '''source tclooh.tcl
source ooh-singleton.tcl
::ooh::singleton create Cfg { property hits 0 }
set a [Cfg new]
for {set i 1} {$i <= 50} {incr i} {
    set b [Cfg new]
    if {$b ne $a} { puts stderr "singleton returned different instance"; exit 1 }
    $b configure -hits $i
}
if {[$a cget -hits] != 50} { exit 1 }
puts "WAVE32_PASS"
''',
        ),
    ]
    for bname, bfile, old_s, new_s, test_tcl in bugs:
        tid = f"w32a_tcl_ooh_bug_{bname}"
        ws = {
            "tclooh.tcl": tclooh_tcl,
            "ooh-factory.tcl": factory_tcl,
            "ooh-singleton.tcl": singleton_tcl,
            "test_ooh.tcl": test_tcl,
        }
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, ws=ws, bfile=bfile, old_s=old_s, new_s=new_s: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["tclooh.tcl", "ooh-factory.tcl", "ooh-singleton.tcl"],
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "tcl", "entry": "test_ooh.tcl"},
                transition_steps=50,
            ),
        )


def _build_tcl_design_patterns(
    train: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "level44/design-patterns-in-tcl"
    helper_tcl = read_repo_file("tcl", repo, "AbstractClassHelper.tcl")
    memento_tcl = read_repo_file("tcl", repo, "Memento/memento.tcl")
    observer_tcl = read_repo_file("tcl", repo, "Observer/Observer.tcl")

    scenarios = [
        ("pubsub_75", 75, 38, 7),
        ("pubsub_100", 100, 50, 11),
        ("pubsub_125", 125, 62, 13),
        ("pubsub_150", 150, 75, 17),
        ("pubsub_175", 175, 88, 19),
    ]
    for sname, n_steps, cp_step, seed in scenarios:
        tid = f"w32a_tcl_pat_exec_{sname}"
        driver = f'''proc console args {{}}
rename puts _real_puts
set ::notif_count 0
set ::notif_c1 0
set ::notif_c2 0
set ::capture 0
proc puts args {{
    if {{$::capture}} {{
        set msg [lindex $args end]
        incr ::notif_count
        if {{[string match "C1 *" $msg]}} {{ incr ::notif_c1 }}
        if {{[string match "C2 *" $msg]}} {{ incr ::notif_c2 }}
    }}
}}
cd Observer
source Observer.tcl
cd ..
set ::capture 1

set sub [Subject new]
set o1 [ConcreteObserver1 new]
set o2 [ConcreteObserver2 new]
$sub attach $o1
$sub attach $o2
set o1_attached 1
set o2_attached 1
set cp_notifs 0
set cp_c1 0
set cp_c2 0
set fh [open "pubsub_trace.log" w]

for {{set step 1}} {{$step <= {n_steps}}} {{incr step}} {{
    if {{$step % 11 == 0}} {{
        if {{$o1_attached}} {{
            $sub detach $o1
            set o1_attached 0
        }} else {{
            $sub attach $o1
            set o1_attached 1
        }}
    }}
    if {{$step % 17 == 0}} {{
        if {{$o2_attached}} {{
            $sub detach $o2
            set o2_attached 0
        }} else {{
            $sub attach $o2
            set o2_attached 1
        }}
    }}
    set val [expr {{($step * {seed}) % 101}}]
    $sub update_state $val
    _real_puts $fh "$step:$val:$::notif_count"
    if {{$step == {cp_step}}} {{
        set cp_notifs $::notif_count
        set cp_c1 $::notif_c1
        set cp_c2 $::notif_c2
    }}
}}
close $fh

set fmt "{{\\"steps\\":%d,\\"checkpoint\\":{{\\"step\\":%d,\\"notifications\\":%d,\\"c1\\":%d,\\"c2\\":%d}},\\"total_notifications\\":%d,\\"c1_updates\\":%d,\\"c2_updates\\":%d,\\"o1_attached\\":%s,\\"o2_attached\\":%s}}"
set b1 [expr {{$o1_attached ? "true" : "false"}}]
set b2 [expr {{$o2_attached ? "true" : "false"}}]
_real_puts [format $fmt {n_steps} {cp_step} $cp_notifs $cp_c1 $cp_c2 $::notif_count $::notif_c1 $::notif_c2 $b1 $b2]
'''
        schema = (
            'JSON object with keys: `"steps"` (int), `"checkpoint"` (object with `"step"`, '
            '`"notifications"`, `"c1"`, `"c2"`), `"total_notifications"` (int), `"c1_updates"` (int), '
            '`"c2_updates"` (int), `"o1_attached"` (bool), `"o2_attached"` (bool).'
        )
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_steps=n_steps: build_exec_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["AbstractClassHelper.tcl", "Observer/Observer.tcl"],
                workspace_files={
                    "AbstractClassHelper.tcl": helper_tcl,
                    "Observer/Observer.tcl": observer_tcl,
                    "run_pubsub.tcl": driver,
                },
                run_config={"runner": "tcl", "entry": "run_pubsub.tcl"},
                schema_description=schema,
                transition_steps=n_steps,
            ),
        )

    bugs = [
        (
            "memento_restore_noop",
            "    method restore {obj} {\n        foreach var [array names pers] {\n            set [set obj]::$var $pers($var)\n        }\n    }",
            "    method restore {obj} {\n        foreach var [array names pers] {\n            set pers($var) [set [set obj]::$var]\n        }\n    }",
            '''rename puts _real_puts
set _s 1
proc puts args { if {!$::_s} { _real_puts {*}$args } }
source memento.tcl
set _s 0
set o [Originator new]
$o updateVars 42 99
$o dumpState
for {set i 1} {$i <= 50} {incr i} { $o updateVars $i [expr {$i*2}] }
$o restoreState
if {[set [set o]::var1] != 42 || [set [set o]::var2] != 99} {
    _real_puts stderr "restore failed"
    exit 1
}
_real_puts "WAVE32_PASS"
''',
        ),
        (
            "observer_detach_noop",
            "    method detach {o} {\n        set observers [lreplace $observers [lsearch $observers $o] [lsearch $observers $o]]\n    }",
            "    method detach {o} {\n        return\n    }",
            '''proc console args {}
rename puts _real_puts
set ::obs_log {}
proc puts args { lappend ::obs_log [lindex $args end] }
cd Observer
source Observer.tcl
cd ..
set ::obs_log {}
set a [ConcreteObserver1 new]
set b [ConcreteObserver2 new]
set sub [Subject new]
$sub attach $a
$sub attach $b
$sub detach $a
for {set i 1} {$i <= 50} {incr i} { $sub update_state $i }
if {[llength $::obs_log] != 50} {
    _real_puts stderr "expected 50 notifications after detach, got [llength $::obs_log]"
    exit 1
}
_real_puts "WAVE32_PASS"
''',
        ),
        (
            "observer_no_notify",
            "    method update_state {s} {\n        set state $s\n        [self] notify\n    }",
            "    method update_state {s} {\n        set state $s\n    }",
            '''proc console args {}
rename puts _real_puts
set ::obs_log {}
proc puts args { lappend ::obs_log [lindex $args end] }
cd Observer
source Observer.tcl
cd ..
set ::obs_log {}
set a [ConcreteObserver1 new]
set sub [Subject new]
$sub attach $a
for {set i 1} {$i <= 50} {incr i} { $sub update_state $i }
if {[llength $::obs_log] != 50} {
    _real_puts stderr "expected 50 notifications, got [llength $::obs_log]"
    exit 1
}
_real_puts "WAVE32_PASS"
''',
        ),
    ]
    for bname, old_s, new_s, test_tcl in bugs:
        tid = f"w32a_tcl_pat_bug_{bname}"
        if "memento" in bname:
            ws = {"memento.tcl": memento_tcl, "test_pat.tcl": test_tcl}
            bfile = "memento.tcl"
            ofiles = ["Memento/memento.tcl"]
        else:
            ws = {
                "AbstractClassHelper.tcl": helper_tcl,
                "Observer/Observer.tcl": observer_tcl,
                "test_pat.tcl": test_tcl,
            }
            bfile = "Observer/Observer.tcl"
            ofiles = ["AbstractClassHelper.tcl", "Observer/Observer.tcl"]
        _safe_add(
            train,
            errors,
            tid,
            lambda tid=tid, ws=ws, bfile=bfile, ofiles=ofiles, old_s=old_s, new_s=new_s: build_bugfix_row(
                task_id=tid,
                split="train",
                track=TRACK_A_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=ofiles,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=old_s,
                bug_new=new_s,
                run_config={"runner": "tcl", "entry": "test_pat.tcl"},
                transition_steps=50,
            ),
        )


def _build_tcl_tclook_eval(
    ev: list[dict[str, Any]], errors: list[dict[str, str]]
) -> None:
    repo = "hoodiecrow/Tclook"
    auto_tcl = read_repo_file("tcl", repo, "automaton-20180628-2.tcl")

    for sname, n_steps, cp_step, seed in [
        ("dfa_90", 90, 45, 7),
        ("dfa_150", 150, 75, 13),
    ]:
        tid = f"w32a_tcl_tclook_eval_{sname}"
        driver = f'''package provide log 1.0
namespace eval ::log {{
    variable count 0
    proc log {{lvl msg}} {{ incr ::log::count }}
}}
source automaton.tcl

FSM create Parity4 {{
    state P0 {{
        transition 0 P1
        transition 1 P2
        accept
    }}
    state P1 {{
        transition 0 P0
        transition 1 P3
    }}
    state P2 {{
        transition 0 P3
        transition 1 P0
    }}
    state P3 {{
        transition 0 P2
        transition 1 P1
    }}
    start P0
}}

set cur [P0 new]
set accepts 0
set cp_accepts 0
set cp_state ""
set fh [open "dfa_trace.log" w]
for {{set step 1}} {{$step <= {n_steps}}} {{incr step}} {{
    set sym [expr {{(($step * {seed} + ($step / 3)) % 2)}}]
    set nexts [$cur move->$sym]
    $cur destroy
    set cur [lindex $nexts 0]
    set is_acc [$cur accept]
    if {{$is_acc}} {{ incr accepts }}
    set cname [namespace tail [info object class $cur]]
    puts $fh "$step:$sym:$cname:$is_acc"
    if {{$step == {cp_step}}} {{
        set cp_accepts $accepts
        set cp_state $cname
    }}
}}
close $fh
set fstate [namespace tail [info object class $cur]]
set facc [expr {{[$cur accept] ? "true" : "false"}}]
$cur destroy
set fmt "{{\\"steps\\":%d,\\"checkpoint\\":{{\\"step\\":%d,\\"state\\":\\"%s\\",\\"accepts\\":%d}},\\"final_state\\":\\"%s\\",\\"final_accepting\\":%s,\\"total_accepts\\":%d,\\"log_events\\":%d}}"
puts [format $fmt {n_steps} {cp_step} $cp_state $cp_accepts $fstate $facc $accepts $::log::count]
'''
        schema = (
            'JSON object with keys: `"steps"` (int), `"checkpoint"` (object with `"step"`, `"state"`, '
            '`"accepts"`), `"final_state"` (str), `"final_accepting"` (bool), `"total_accepts"` (int), '
            '`"log_events"` (int).'
        )
        _safe_add(
            ev,
            errors,
            tid,
            lambda tid=tid, driver=driver, schema=schema, n_steps=n_steps: build_exec_row(
                task_id=tid,
                split="eval",
                track=TRACK_A_NAME,
                language="tcl",
                oss_repo=repo,
                oss_files=["automaton-20180628-2.tcl"],
                workspace_files={"automaton.tcl": auto_tcl, "run_dfa.tcl": driver},
                run_config={"runner": "tcl", "entry": "run_dfa.tcl"},
                schema_description=schema,
                transition_steps=n_steps,
            ),
        )

    tid = "w32a_tcl_tclook_eval_bug_accept"
    test_tcl = '''package provide log 1.0
namespace eval ::log { proc log {lvl msg} {} }
source automaton.tcl
set cur [S0 new]
set acc 0
for {set i 1} {$i <= 60} {incr i} {
    set sym [expr {$i % 2}]
    set nxt [lindex [$cur move->$sym] 0]
    $cur destroy
    set cur $nxt
    if {[$cur accept]} { incr acc }
}
$cur destroy
if {$acc != 30} { puts stderr "expected 30 accepting steps, got $acc"; exit 1 }
puts "WAVE32_PASS"
'''
    _safe_add(
        ev,
        errors,
        tid,
        lambda: build_bugfix_row(
            task_id=tid,
            split="eval",
            track=TRACK_A_NAME,
            language="tcl",
            oss_repo=repo,
            oss_files=["automaton-20180628-2.tcl"],
            clean_workspace_files={"automaton.tcl": auto_tcl, "test_auto.tcl": test_tcl},
            bug_file="automaton.tcl",
            bug_old="    proc accept {} {\n        variable cls\n        oo::define $cls method accept {} {expr 1}\n    }",
            bug_new="    proc accept {} {\n        variable cls\n        oo::define $cls method accept {} {expr 0}\n    }",
            run_config={"runner": "tcl", "entry": "test_auto.tcl"},
            transition_steps=60,
        ),
    )


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # 1. Python
    _build_python_declarative_fsm(train, errors)
    _build_python_easychain(train, errors)
    _build_python_trieregex_eval(ev, errors)

    # 2. Go
    _build_go_tinylru(train, errors)
    _build_go_skiplist(train, errors)
    _build_go_dboslee_lru_eval(ev, errors)

    # 3. Bash
    _build_bash_kv_bash(train, errors)
    _build_bash_fun(train, errors)
    _build_bash_optparse_eval(ev, errors)

    # 4. SQLite
    _build_sqlite_audit_log(train, errors)
    _build_sqlite_sales_analytics(train, errors)
    _build_sqlite_graph_memory_eval(ev, errors)

    # 5. Lua
    _build_lua_shash(train, errors)
    _build_lua_fsm(train, errors)
    _build_lua_tick_eval(ev, errors)

    # 6. Tcl
    _build_tcl_tclooh(train, errors)
    _build_tcl_design_patterns(train, errors)
    _build_tcl_tclook_eval(ev, errors)

    return train, ev, errors
