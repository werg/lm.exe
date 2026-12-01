#!/usr/bin/env python3
"""Wave 30 Python Multi-File Real-OSS Task Builder (50 train + 10 eval = 60 rows).

10 brand-new MIT/BSD/Apache-2.0 pure-stdlib Python repositories executed natively with `python3`:
  Train (5 repos x 5 Track A + 5 Track B = 50 rows):
    1. pallets-eco/blinker         (NamedSignal pub/sub, sender filtering, connected_to, muted)
    2. vlasovskikh/funcparserlib   (regex Tokenizer + functional parser combinators for DSLs)
    3. thombashi/pathvalidate      (cross-platform filename validation & sanitization)
    4. python-poetry/crashtest     (Inspector, FrameCollection, SolutionProviderRepository)
    5. tartley/colorama            (ANSI color/cursor codes & AnsiToWin32 stream stripping)

  Eval (5 repos x 1 Track A + 1 Track B = 10 rows):
    6. micktwomey/pyiso8601        (ISO-8601 datetime & fixed-offset timezone parser)
    7. agronholm/exceptiongroup    (ExceptionGroup split/subgroup/suppress)
    8. aio-libs/frozenlist         (mutable-then-freeze FrozenList sequence)
    9. benhoyt/pygit               (pure-Python Git object store: init, hash_object, read_object)
   10. r1chardj0n3s/parse          (reverse format-string parser & search/findall)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from wave30_common import (  # noqa: E402
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
)


def _load_py_pkg(repo: str, files_map: list[tuple[str, str]]) -> tuple[dict[str, str], list[str]]:
    ws: dict[str, str] = {}
    oss_files: list[str] = []
    for src_rel, dst_rel in files_map:
        ws[dst_rel] = read_repo_file("python", repo, src_rel)
        oss_files.append(src_rel)
    return ws, oss_files


# ---------------------------------------------------------------------------
# 1. pallets-eco/blinker (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_blinker(split: str) -> list[dict[str, Any]]:
    repo = "pallets-eco/blinker"
    base_ws, oss_files = _load_py_pkg(repo, [
        ("src/blinker/__init__.py", "blinker/__init__.py"),
        ("src/blinker/_utilities.py", "blinker/_utilities.py"),
        ("src/blinker/base.py", "blinker/base.py"),
    ])
    cfg = {"entry": "driver.py"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "sender_filtered_dispatch",
            "Dispatch blinker signals across ANY and sender-specific subscribers loaded from data/events.json.",
            '[{"sender":"auth","val":1},{"sender":"billing","val":2},{"sender":"auth","val":3}]',
            '''import json
from blinker import Namespace

ns = Namespace()
sig = ns.signal("audit")
log = []

def on_any(sender, **kw):
    log.append(f"any:{sender}:{kw['val']}")
    return "any_ok"

def on_auth(sender, **kw):
    log.append(f"auth:{kw['val']}")
    return "auth_ok"

sig.connect(on_any)
sig.connect(on_auth, sender="auth")
events = json.load(open("data/events.json"))
ret_counts = [len(sig.send(e["sender"], val=e["val"])) for e in events]
print(json.dumps({
    "exit_code": 0,
    "ret_counts": ret_counts,
    "log_sorted": sorted(log),
    "has_billing": sig.has_receivers_for("billing"),
}))
''',
            'JSON object with keys: `exit_code` (int), `ret_counts` (list of 3 ints), `log_sorted` (sorted list of strings), `has_billing` (bool).',
        ),
        (
            "connected_to_context",
            "Use `signal.connected_to(...)` temporary context manager and verify receiver detaches cleanly on exit.",
            '[10, 20, 30]',
            '''import json
from blinker import Signal

sig = Signal()
seen = []
def cb(sender, **kw):
    seen.append(kw["x"])

vals = json.load(open("data/vals.json"))
sig.send("s", x=vals[0])
with sig.connected_to(cb):
    sig.send("s", x=vals[1])
sig.send("s", x=vals[2])
print(json.dumps({
    "exit_code": 0,
    "seen": seen,
    "still_connected": sig.has_receivers_for("s"),
}))
''',
            'JSON object with keys: `exit_code` (int), `seen` (list of 1 int), `still_connected` (bool).',
        ),
        (
            "muted_signal_context",
            "Suppress signal delivery inside `signal.muted()` and resume afterward.",
            '[1, 2, 3, 4]',
            '''import json
from blinker import Signal

sig = Signal()
acc = []
def cb(sender, **kw):
    acc.append(kw["n"])
sig.connect(cb)
nums = json.load(open("data/nums.json"))
sig.send("a", n=nums[0])
with sig.muted():
    sig.send("a", n=nums[1])
    sig.send("a", n=nums[2])
sig.send("a", n=nums[3])
print(json.dumps({"exit_code": 0, "received": acc, "is_muted_after": sig.is_muted}))
''',
            'JSON object with keys: `exit_code` (int), `received` (list of 2 ints), `is_muted_after` (bool).',
        ),
        (
            "disconnect_per_sender",
            "Connect one receiver to two senders, disconnect only one sender, and verify remaining dispatch.",
            '["svc_a", "svc_b"]',
            '''import json
from blinker import Signal

sig = Signal()
hits = []
def h(sender, **kw):
    hits.append(sender)

senders = json.load(open("data/senders.json"))
for s in senders:
    sig.connect(h, sender=s)
sig.disconnect(h, sender=senders[0])
for s in senders:
    sig.send(s)
print(json.dumps({
    "exit_code": 0,
    "hits": hits,
    "has_a": sig.has_receivers_for(senders[0]),
    "has_b": sig.has_receivers_for(senders[1]),
}))
''',
            'JSON object with keys: `exit_code` (int), `hits` (list of 1 string), `has_a` (bool), `has_b` (bool).',
        ),
        (
            "namespace_singleton_signals",
            "Verify `Namespace().signal(name)` returns identical NamedSignal singletons and propagates return values.",
            '{"name":"order_created","amount":250}',
            '''import json
from blinker import Namespace

cfg = json.load(open("data/cfg.json"))
ns = Namespace()
s1 = ns.signal(cfg["name"])
s2 = ns.signal(cfg["name"])
def calc(sender, **kw):
    return kw["amount"] * 2
s1.connect(calc)
res = s2.send("shop", amount=cfg["amount"])
print(json.dumps({
    "exit_code": 0,
    "same_obj": s1 is s2,
    "signal_name": s2.name,
    "result_val": res[0][1],
}))
''',
            'JSON object with keys: `exit_code` (int), `same_obj` (bool), `signal_name` (string), `result_val` (int).',
        ),
    ]

    data_files = ["data/events.json", "data/vals.json", "data/nums.json", "data/senders.json", "data/cfg.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.py"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-py-exec-blinker-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "muted_guard_inverted",
            "blinker/base.py",
            "if self.is_muted:\n            return []\n\n        results = []\n\n        for receiver in self.receivers_for(sender):\n            if iscoroutinefunction(receiver):",
            "if not self.is_muted:\n            return []\n\n        results = []\n\n        for receiver in self.receivers_for(sender):\n            if iscoroutinefunction(receiver):",
            "Signal.send inverted `self.is_muted`, returning empty list when unmuted and firing when muted.",
            '''from blinker import Signal
sig = Signal()
seen = []
def cb(s, **kw): seen.append(kw["x"])
sig.connect(cb)
sig.send("a", x=1)
with sig.muted():
    sig.send("a", x=2)
assert seen == [1], f"FAIL: seen={seen}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "has_receivers_any_guard",
            "blinker/base.py",
            "if self._by_sender[ANY_ID]:\n            return True",
            "if self._by_sender[ANY_ID]:\n            return False",
            "Signal.has_receivers_for returned `False` instead of `True` when ANY receivers were registered.",
            '''from blinker import Signal
sig = Signal()
def cb(s): pass
sig.connect(cb)
assert sig.has_receivers_for("anything") is True, "FAIL: expected True"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "receivers_for_union",
            "blinker/base.py",
            "if sender_id in self._by_sender:\n            ids = self._by_sender[ANY_ID] | self._by_sender[sender_id]",
            "if sender_id in self._by_sender:\n            ids = self._by_sender[ANY_ID] & self._by_sender[sender_id]",
            "Signal.receivers_for used set intersection `&` instead of union `|`, dropping receivers registered only to ANY or only to the specific sender.",
            '''from blinker import Signal
sig = Signal()
hits = []
def r1(s): hits.append("any")
def r2(s): hits.append("specific")
sig.connect(r1)
sig.connect(r2, sender="svc")
sig.send("svc")
assert sorted(hits) == ["any", "specific"], f"FAIL: hits={hits}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "send_return_append",
            "blinker/base.py",
            "result = receiver(sender, **kwargs)\n\n            results.append((receiver, result))",
            "result = receiver(sender, **kwargs)\n\n            results.append((receiver, None))",
            "Signal.send discarded receiver return values and appended `(receiver, None)`.",
            '''from blinker import Signal
sig = Signal()
def cb(s): return 42
sig.connect(cb)
res = sig.send("x")
assert res[0][1] == 42, f"FAIL: res={res}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "disconnect_sender_id",
            "blinker/base.py",
            "if sender is ANY:\n            sender_id = ANY_ID\n        else:\n            sender_id = make_id(sender)",
            "if sender is ANY:\n            sender_id = ANY_ID\n        else:\n            sender_id = ANY_ID",
            "Signal.disconnect always used `ANY_ID` instead of `make_id(sender)`, failing to disconnect sender-specific receivers.",
            '''from blinker import Signal
sig = Signal()
hits = []
def cb(s): hits.append(s)
sig.connect(cb, sender="a")
sig.connect(cb, sender="b")
sig.disconnect(cb, sender="a")
sig.send("a")
sig.send("b")
assert hits == ["b"], f"FAIL: hits={hits} want ['b']"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.py"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-py-bugfix-blinker-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.py"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 2. vlasovskikh/funcparserlib (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_funcparserlib(split: str) -> list[dict[str, Any]]:
    repo = "vlasovskikh/funcparserlib"
    base_ws, oss_files = _load_py_pkg(repo, [
        ("funcparserlib/__init__.py", "funcparserlib/__init__.py"),
        ("funcparserlib/lexer.py", "funcparserlib/lexer.py"),
        ("funcparserlib/parser.py", "funcparserlib/parser.py"),
        ("funcparserlib/util.py", "funcparserlib/util.py"),
    ])
    cfg = {"entry": "driver.py"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "kv_dsl_parser",
            "Tokenize and parse a key=int config DSL from data/cfg.dsl using funcparserlib lexer + parser combinators.",
            "timeout = 30\nretries = 5\nport = 8080\n",
            '''import json
from funcparserlib.lexer import make_tokenizer, TokenSpec
from funcparserlib.parser import tok, skip, many, finished

tokenize = make_tokenizer([
    TokenSpec("SPACE", r"[ \\t\\r\\n]+"),
    TokenSpec("EQ", r"="),
    TokenSpec("NUM", r"[0-9]+"),
    TokenSpec("ID", r"[a-zA-Z_][a-zA-Z0-9_]*"),
])
tokens = [t for t in tokenize(open("data/cfg.dsl").read()) if t.type != "SPACE"]
entry = (tok("ID") + skip(tok("EQ")) + (tok("NUM") >> int))
grammar = many(entry) + skip(finished)
pairs = grammar.parse(tokens)
print(json.dumps({"exit_code": 0, "config": dict(pairs), "count": len(pairs)}))
''',
            'JSON object with keys: `exit_code` (int), `config` (object mapping keys to ints), `count` (int).',
        ),
        (
            "arith_expr_precedence",
            "Parse arithmetic expressions with operator precedence (`*` over `+`) and parentheses using forward_decl.",
            "(2 + 3) * 4 + 5 * 2",
            '''import json
from functools import reduce
from funcparserlib.lexer import make_tokenizer, TokenSpec
from funcparserlib.parser import tok, skip, many, forward_decl, finished

tokenize = make_tokenizer([
    TokenSpec("SPACE", r"\\s+"),
    TokenSpec("NUM", r"[0-9]+"),
    TokenSpec("OP", r"[+*()]"),
])
tokens = [t for t in tokenize(open("data/expr.txt").read()) if t.type != "SPACE"]
op = lambda s: skip(tok("OP", s))
expr = forward_decl()
atom = (tok("NUM") >> int) | (op("(") + expr + op(")"))
term = (atom + many(op("*") + atom)) >> (lambda x: reduce(lambda a, b: a * b, [x[0]] + x[1]))
expr.define((term + many(op("+") + term)) >> (lambda x: sum([x[0]] + x[1])))
val = (expr + skip(finished)).parse(tokens)
print(json.dumps({"exit_code": 0, "value": val, "token_count": len(tokens)}))
''',
            'JSON object with keys: `exit_code` (int), `value` (int), `token_count` (int).',
        ),
        (
            "lexer_line_col_positions",
            "Tokenize multi-line input from data/src.txt and emit each token's `(type, value, start_line, start_col)`.",
            "let x = 10\nlet y = 20\n",
            '''import json
from funcparserlib.lexer import make_tokenizer, TokenSpec

tokenize = make_tokenizer([
    TokenSpec("NL", r"\\n"),
    TokenSpec("SPACE", r"[ ]+"),
    TokenSpec("KW", r"let\\b"),
    TokenSpec("ID", r"[a-z]+"),
    TokenSpec("EQ", r"="),
    TokenSpec("NUM", r"[0-9]+"),
])
toks = [t for t in tokenize(open("data/src.txt").read()) if t.type not in ("SPACE", "NL")]
print(json.dumps({
    "exit_code": 0,
    "count": len(toks),
    "tokens": [[t.type, t.value, t.start[0], t.start[1]] for t in toks],
}))
''',
            'JSON object with keys: `exit_code` (int), `count` (int), `tokens` (list of `[type, value, line, col]`).',
        ),
        (
            "maybe_and_oneplus_list",
            "Parse comma-separated identifiers with optional trailing comma using `maybe` and `oneplus`.",
            "[alpha, beta, gamma,]",
            '''import json
from funcparserlib.lexer import make_tokenizer, TokenSpec
from funcparserlib.parser import tok, skip, many, maybe, finished

tokenize = make_tokenizer([
    TokenSpec("SPACE", r"\\s+"),
    TokenSpec("PUNC", r"[\\[\\],]"),
    TokenSpec("ID", r"[a-z]+"),
])
tokens = [t for t in tokenize(open("data/list.txt").read()) if t.type != "SPACE"]
punc = lambda s: skip(tok("PUNC", s))
items = (punc("[") + tok("ID") + many(punc(",") + tok("ID")) + skip(maybe(tok("PUNC", ","))) + punc("]") + skip(finished)) >> (lambda x: [x[0]] + x[1])
res = items.parse(tokens)
print(json.dumps({"exit_code": 0, "items": res, "len": len(res)}))
''',
            'JSON object with keys: `exit_code` (int), `items` (list of 3 strings), `len` (int).',
        ),
        (
            "lexer_error_recovery",
            "Verify `make_tokenizer` raises `LexerError` with exact line/column when encountering an unknown symbol.",
            "foo = 1\nbar = @\n",
            '''import json
from funcparserlib.lexer import make_tokenizer, TokenSpec, LexerError

tokenize = make_tokenizer([
    TokenSpec("WS", r"\\s+"),
    TokenSpec("ID", r"[a-z]+"),
    TokenSpec("EQ", r"="),
    TokenSpec("NUM", r"[0-9]+"),
])
good = []
err_place = None
try:
    for t in tokenize(open("data/bad.txt").read()):
        if t.type != "WS":
            good.append(t.value)
except LexerError as e:
    err_place = list(e.place)
print(json.dumps({"exit_code": 0, "parsed_before_err": good, "error_place": err_place}))
''',
            'JSON object with keys: `exit_code` (int), `parsed_before_err` (list of 5 strings), `error_place` (list `[line, col]`).',
        ),
    ]

    data_files = ["data/cfg.dsl", "data/expr.txt", "data/src.txt", "data/list.txt", "data/bad.txt"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.py"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-py-exec-funcparserlib-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "lexer_newline_col_reset",
            "funcparserlib/lexer.py",
            'if nls == 0:\n                    n_pos = pos + len(value)\n                else:\n                    n_pos = len(value) - value.rfind("\\n") - 1',
            'if nls == 0:\n                    n_pos = pos + len(value)\n                else:\n                    n_pos = pos + len(value)',
            "make_tokenizer failed to reset column position `n_pos` after a newline token.",
            '''from funcparserlib.lexer import make_tokenizer, TokenSpec
tok = make_tokenizer([TokenSpec("NL", r"\\n"), TokenSpec("ID", r"[a-z]+")])
ts = list(tok("abc\\ndef"))
assert ts[2].start == (2, 1), f"FAIL: got {ts[2].start}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "lexer_line_increment",
            "funcparserlib/lexer.py",
            "n_line = line + nls",
            "n_line = line",
            "make_tokenizer forgot to add `nls` to `n_line`, keeping all tokens on line 1.",
            '''from funcparserlib.lexer import make_tokenizer, TokenSpec
tok = make_tokenizer([TokenSpec("NL", r"\\n"), TokenSpec("ID", r"[a-z]+")])
ts = list(tok("a\\nb\\nc"))
assert ts[-1].start == (3, 1), f"FAIL: got {ts[-1].start}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "lexer_start_col_onebased",
            "funcparserlib/lexer.py",
            "return Token(type, value, (line, pos + 1), (n_line, n_pos))",
            "return Token(type, value, (line, pos), (n_line, n_pos))",
            "make_tokenizer emitted 0-based `pos` instead of 1-based `pos + 1` for token start column.",
            '''from funcparserlib.lexer import make_tokenizer, TokenSpec
tok = make_tokenizer([TokenSpec("ID", r"[a-z]+")])
t = list(tok("hello"))[0]
assert t.start == (1, 1), f"FAIL: got {t.start}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "many_stops_early",
            "funcparserlib/parser.py",
            "while True:\n                (v, s) = p.run(tokens, s)\n                res.append(v)",
            "for _ in range(1):\n                (v, s) = p.run(tokens, s)\n                res.append(v)",
            "many() only looped once instead of `while True`, returning at most 1 parsed element.",
            '''from funcparserlib.parser import a, many
res = many(a("x")).parse("xxxx")
assert res == ["x", "x", "x", "x"], f"FAIL: got {res}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "maybe_fallback_none",
            "funcparserlib/parser.py",
            'return (p | pure(None)).named("[ %s ]" % (p.name,))',
            'return p.named("[ %s ]" % (p.name,))',
            "maybe() dropped `| pure(None)`, raising NoParseError when the optional parser did not match.",
            '''from funcparserlib.parser import a, maybe, finished
res = (maybe(a("x")) + a("y")).parse("y")
assert res == (None, "y"), f"FAIL: got {res}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.py"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-py-bugfix-funcparserlib-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.py"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3. python-poetry/crashtest (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_crashtest(split: str) -> list[dict[str, Any]]:
    repo = "python-poetry/crashtest"
    rels = [
        "crashtest/__init__.py",
        "crashtest/contracts/__init__.py",
        "crashtest/contracts/base_solution.py",
        "crashtest/contracts/has_solutions_for_exception.py",
        "crashtest/contracts/provides_solution.py",
        "crashtest/contracts/solution.py",
        "crashtest/contracts/solution_provider_repository.py",
        "crashtest/frame.py",
        "crashtest/frame_collection.py",
        "crashtest/inspector.py",
        "crashtest/solution_providers/__init__.py",
        "crashtest/solution_providers/solution_provider_repository.py",
    ]
    base_ws, oss_files = _load_py_pkg(repo, [(r, r) for r in rels])
    cfg = {"entry": "driver.py"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "inspect_exception_frames",
            "Raise a nested ValueError through 2 helper functions, inspect it with crashtest Inspector, and report frames and message.",
            '{"msg":"invalid port 99999"}',
            '''import json
from crashtest.inspector import Inspector

cfg = json.load(open("data/cfg.json"))
def inner(m):
    raise ValueError(m)
def outer(m):
    inner(m)

try:
    outer(cfg["msg"])
except Exception as exc:
    insp = Inspector(exc)
    fn_names = [f.function for f in insp.frames]
    print(json.dumps({
        "exit_code": 0,
        "exc_name": insp.exception_name,
        "exc_msg": insp.exception_message,
        "has_outer": "outer" in fn_names,
        "has_inner": "inner" in fn_names,
        "frame_count": len(insp.frames),
    }))
''',
            'JSON object with keys: `exit_code` (int), `exc_name` (string), `exc_msg` (string), `has_outer` (bool), `has_inner` (bool), `frame_count` (int).',
        ),
        (
            "solution_provider_repo",
            "Register custom HasSolutionsForException providers in SolutionProviderRepository and query solutions for KeyError and RuntimeError.",
            '{"key":"API_TOKEN"}',
            '''import json
from crashtest.contracts.base_solution import BaseSolution
from crashtest.contracts.has_solutions_for_exception import HasSolutionsForException
from crashtest.solution_providers.solution_provider_repository import SolutionProviderRepository

class MissingKeyProvider(HasSolutionsForException):
    def can_solve(self, exception):
        return isinstance(exception, KeyError)
    def get_solutions(self, exception):
        return [BaseSolution(f"Set missing key {exception.args[0]}", "Check your .env file")]

cfg = json.load(open("data/cfg.json"))
repo = SolutionProviderRepository([MissingKeyProvider])
s1 = repo.get_solutions_for_exception(KeyError(cfg["key"]))
s2 = repo.get_solutions_for_exception(RuntimeError("other"))
print(json.dumps({
    "exit_code": 0,
    "key_err_count": len(s1),
    "title": s1[0].solution_title,
    "desc": s1[0].solution_description,
    "runtime_err_count": len(s2),
}))
''',
            'JSON object with keys: `exit_code` (int), `key_err_count` (int), `title` (string), `desc` (string), `runtime_err_count` (int).',
        ),
        (
            "provides_solution_exception",
            "Define a custom Exception implementing ProvidesSolution and verify SolutionProviderRepository returns its embedded solution.",
            '{"title":"Run migrations","url":"https://docs.example/migrate"}',
            '''import json
from crashtest.contracts.base_solution import BaseSolution
from crashtest.contracts.provides_solution import ProvidesSolution
from crashtest.solution_providers.solution_provider_repository import SolutionProviderRepository

cfg = json.load(open("data/cfg.json"))
class SchemaError(Exception, ProvidesSolution):
    @property
    def solution(self):
        sol = BaseSolution(cfg["title"], "Schema out of date")
        sol.documentation_links.append(cfg["url"])
        return sol

repo = SolutionProviderRepository()
sols = repo.get_solutions_for_exception(SchemaError("bad table"))
print(json.dumps({
    "exit_code": 0,
    "count": len(sols),
    "title": sols[0].solution_title,
    "links": sols[0].documentation_links,
}))
''',
            'JSON object with keys: `exit_code` (int), `count` (int), `title` (string), `links` (list of URL strings).',
        ),
        (
            "chained_previous_exception",
            "Raise a chained RuntimeError from a KeyError and verify Inspector detects `has_previous_exception()` and inspects the cause.",
            '{"cause":"missing_db","outer":"startup_failed"}',
            '''import json
from crashtest.inspector import Inspector

cfg = json.load(open("data/cfg.json"))
try:
    try:
        raise KeyError(cfg["cause"])
    except KeyError as e:
        raise RuntimeError(cfg["outer"]) from e
except Exception as exc:
    insp = Inspector(exc)
    prev = insp.previous_exception
    print(json.dumps({
        "exit_code": 0,
        "outer_name": insp.exception_name,
        "has_prev": insp.has_previous_exception(),
        "prev_name": type(prev).__name__,
    }))
''',
            'JSON object with keys: `exit_code` (int), `outer_name` (string), `has_prev` (bool), `prev_name` (string).',
        ),
        (
            "recursive_frame_compact",
            "Trigger a 4-level recursive function call error and inspect `FrameCollection.compact()` repetition count.",
            '{"depth":4}',
            '''import json
from crashtest.inspector import Inspector

cfg = json.load(open("data/cfg.json"))
def countdown(n):
    if n <= 0:
        raise ZeroDivisionError("done")
    return countdown(n - 1)

try:
    countdown(cfg["depth"])
except Exception as exc:
    insp = Inspector(exc)
    comp = insp.frames.compact()
    rep_counts = [c.repetitions for c in comp if any(f.function == "countdown" for f in c)]
    print(json.dumps({
        "exit_code": 0,
        "raw_frames": len(insp.frames),
        "compact_groups": len(comp),
        "max_reps": max(rep_counts) if rep_counts else 0,
    }))
''',
            'JSON object with keys: `exit_code` (int), `raw_frames` (int), `compact_groups` (int), `max_reps` (int).',
        ),
    ]

    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws["data/cfg.json"] = data_txt
        ws["driver.py"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-py-exec-crashtest-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "repo_can_solve_inverted",
            "crashtest/solution_providers/solution_provider_repository.py",
            "if not solution_provider.can_solve(exception):\n                    continue",
            "if solution_provider.can_solve(exception):\n                    continue",
            "SolutionProviderRepository.get_solutions_for_exception inverted `can_solve`, skipping matching providers.",
            '''from crashtest.contracts.base_solution import BaseSolution
from crashtest.contracts.has_solutions_for_exception import HasSolutionsForException
from crashtest.solution_providers.solution_provider_repository import SolutionProviderRepository

class P(HasSolutionsForException):
    def can_solve(self, e): return isinstance(e, ValueError)
    def get_solutions(self, e): return [BaseSolution("Fix value")]

repo = SolutionProviderRepository([P])
sols = repo.get_solutions_for_exception(ValueError("bad"))
assert len(sols) == 1 and sols[0].solution_title == "Fix value", f"FAIL: sols={sols}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "repo_register_noop",
            "crashtest/solution_providers/solution_provider_repository.py",
            "self._solution_providers.append(solution_provider_class)",
            "pass",
            "SolutionProviderRepository.register_solution_provider failed to append registered provider classes.",
            '''from crashtest.contracts.base_solution import BaseSolution
from crashtest.contracts.has_solutions_for_exception import HasSolutionsForException
from crashtest.solution_providers.solution_provider_repository import SolutionProviderRepository

class P(HasSolutionsForException):
    def can_solve(self, e): return isinstance(e, KeyError)
    def get_solutions(self, e): return [BaseSolution("Add key")]

repo = SolutionProviderRepository()
repo.register_solution_provider(P)
sols = repo.get_solutions_for_exception(KeyError("x"))
assert len(sols) == 1, f"FAIL: len={len(sols)}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "provides_solution_ignored",
            "crashtest/solution_providers/solution_provider_repository.py",
            "if isinstance(exception, ProvidesSolution):\n            solutions.append(exception.solution)",
            "if isinstance(exception, ProvidesSolution):\n            pass",
            "SolutionProviderRepository omitted appending `exception.solution` for ProvidesSolution exceptions.",
            '''from crashtest.contracts.base_solution import BaseSolution
from crashtest.contracts.provides_solution import ProvidesSolution
from crashtest.solution_providers.solution_provider_repository import SolutionProviderRepository

class MyErr(Exception, ProvidesSolution):
    @property
    def solution(self): return BaseSolution("Solved")

sols = SolutionProviderRepository().get_solutions_for_exception(MyErr("x"))
assert len(sols) == 1 and sols[0].solution_title == "Solved", f"FAIL: sols={sols}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "inspector_has_prev_inverted",
            "crashtest/inspector.py",
            "return self._previous_exception is not None",
            "return self._previous_exception is None",
            "Inspector.has_previous_exception returned `is None` instead of `is not None`.",
            '''from crashtest.inspector import Inspector
try:
    try:
        raise ValueError("root")
    except ValueError as e:
        raise RuntimeError("wrap") from e
except Exception as exc:
    insp = Inspector(exc)
    assert insp.has_previous_exception() is True, "FAIL: expected has_previous_exception True"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "frame_collection_rep_inc",
            "crashtest/frame_collection.py",
            "self._count += increment",
            "self._count += increment + 1",
            "FrameCollection.increment_count incremented `_count` by 2 instead of 1.",
            '''from crashtest.frame_collection import FrameCollection
fc = FrameCollection()
fc.increment_count(1)
fc.increment_count(1)
assert fc.repetitions == 1 and fc.is_repeated() is True, f"FAIL: reps={fc.repetitions}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.py"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-py-bugfix-crashtest-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.py"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 5. tartley/colorama (TRAIN: 5 Track A + 5 Track B)
# ---------------------------------------------------------------------------

def _build_colorama(split: str) -> list[dict[str, Any]]:
    repo = "tartley/colorama"
    base_ws, oss_files = _load_py_pkg(repo, [
        ("colorama/__init__.py", "colorama/__init__.py"),
        ("colorama/ansi.py", "colorama/ansi.py"),
        ("colorama/ansitowin32.py", "colorama/ansitowin32.py"),
        ("colorama/initialise.py", "colorama/initialise.py"),
        ("colorama/win32.py", "colorama/win32.py"),
        ("colorama/winterm.py", "colorama/winterm.py"),
    ])
    cfg = {"entry": "driver.py"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "ansi_codes_and_strip",
            "Format colored messages using colorama Fore/Back/Style and strip ANSI escapes via AnsiToWin32(strip=True).",
            '{"label":"PASS","detail":"all ok"}',
            '''import io, json
from colorama import Fore, Back, Style
from colorama.ansitowin32 import AnsiToWin32

d = json.load(open("data/msg.json"))
colored = Fore.GREEN + Style.BRIGHT + d["label"] + Style.RESET_ALL + ": " + Back.BLUE + d["detail"] + Style.RESET_ALL
buf = io.StringIO()
stream = AnsiToWin32(buf, strip=True, convert=False).stream
stream.write(colored)
print(json.dumps({
    "exit_code": 0,
    "stripped": buf.getvalue(),
    "raw_len": len(colored),
    "plain_len": len(buf.getvalue()),
    "fore_green_code": repr(Fore.GREEN),
}))
''',
            'JSON object with keys: `exit_code` (int), `stripped` (string), `raw_len` (int), `plain_len` (int), `fore_green_code` (string).',
        ),
        (
            "cursor_and_clear_seqs",
            "Generate ANSI cursor movement, positioning, clear_screen, clear_line, and set_title sequences.",
            '{"x":5,"y":12,"title":"BuildLog"}',
            '''import json
from colorama import Cursor
from colorama.ansi import clear_screen, clear_line, set_title

d = json.load(open("data/pos.json"))
seqs = {
    "up": Cursor.UP(3),
    "down": Cursor.DOWN(2),
    "pos": Cursor.POS(d["x"], d["y"]),
    "cls": clear_screen(2),
    "cll": clear_line(0),
    "title": set_title(d["title"]),
}
print(json.dumps({
    "exit_code": 0,
    "codes": {k: [ord(c) for c in v] for k, v in sorted(seqs.items())},
}))
''',
            'JSON object with keys: `exit_code` (int), `codes` (object mapping sorted keys `cll`, `cls`, `down`, `pos`, `title`, `up` to lists of integer char codes).',
        ),
        (
            "extract_ansi_params",
            "Call `AnsiToWin32.extract_params` on CSI command strings from data/params.json.",
            '[["m","1;31;40"],["m",""],["H","10;20"],["A",""]]',
            '''import io, json
from colorama.ansitowin32 import AnsiToWin32

cases = json.load(open("data/params.json"))
conv = AnsiToWin32(io.StringIO(), strip=True, convert=False)
parsed = [list(conv.extract_params(cmd, p)) for cmd, p in cases]
print(json.dumps({"exit_code": 0, "parsed": parsed}))
''',
            'JSON object with keys: `exit_code` (int), `parsed` (list of 4 integer lists).',
        ),
        (
            "passthrough_vs_strip_osc",
            "Compare AnsiToWin32 with `strip=True` vs `strip=False` on text containing OSC icon-title + CSI colors.",
            '"\\u001b]1;MyApp\\u0007\\u001b[33mWARN\\u001b[0m: disk 90%"',
            '''import io, json
from colorama.ansitowin32 import AnsiToWin32

raw = json.load(open("data/raw.json"))
b_strip = io.StringIO()
b_keep = io.StringIO()
AnsiToWin32(b_strip, strip=True, convert=False).stream.write(raw)
AnsiToWin32(b_keep, strip=False, convert=False).stream.write(raw)
print(json.dumps({
    "exit_code": 0,
    "stripped": b_strip.getvalue(),
    "kept_equals_raw": b_keep.getvalue() == raw,
    "kept_len": len(b_keep.getvalue()),
}))
''',
            'JSON object with keys: `exit_code` (int), `stripped` (string), `kept_equals_raw` (bool), `kept_len` (int).',
        ),
        (
            "autoreset_stream_wrapper",
            "Write two chunks through `AnsiToWin32(..., autoreset=True, strip=False, convert=False)` and verify reset suffix emission.",
            '["\\u001b[31mERR", "\\u001b[32mOK"]',
            '''import io, json
from colorama.ansitowin32 import AnsiToWin32

chunks = json.load(open("data/chunks.json"))
buf = io.StringIO()
w = AnsiToWin32(buf, strip=False, convert=False, autoreset=True)
for c in chunks:
    w.write(c)
out = buf.getvalue()
print(json.dumps({
    "exit_code": 0,
    "reset_count": out.count("\\033[0m"),
    "out_len": len(out),
    "ends_with_reset": out.endswith("\\033[0m"),
}))
''',
            'JSON object with keys: `exit_code` (int), `reset_count` (int), `out_len` (int), `ends_with_reset` (bool).',
        ),
    ]

    data_files = ["data/msg.json", "data/pos.json", "data/params.json", "data/raw.json", "data/chunks.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.py"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-py-exec-colorama-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "code_to_chars_suffix",
            "colorama/ansi.py",
            "def code_to_chars(code):\n    return CSI + str(code) + 'm'",
            "def code_to_chars(code):\n    return CSI + str(code) + 'n'",
            "code_to_chars terminated ANSI SGR sequences with `'n'` instead of `'m'`.",
            '''from colorama import Fore
assert Fore.RED == "\\033[31m", f"FAIL: got {Fore.RED!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "cursor_pos_order",
            "colorama/ansi.py",
            "def POS(self, x=1, y=1):\n        return CSI + str(y) + ';' + str(x) + 'H'",
            "def POS(self, x=1, y=1):\n        return CSI + str(x) + ';' + str(y) + 'H'",
            "AnsiCursor.POS emitted `x;y` instead of ANSI row;col (`y;x`).",
            '''from colorama import Cursor
got = Cursor.POS(5, 10)
assert got == "\\033[10;5H", f"FAIL: got {got!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "clear_screen_code",
            "colorama/ansi.py",
            "def clear_screen(mode=2):\n    return CSI + str(mode) + 'J'",
            "def clear_screen(mode=2):\n    return CSI + str(mode) + 'K'",
            "clear_screen emitted `'K'` (clear line) instead of `'J'` (clear display).",
            '''from colorama.ansi import clear_screen
assert clear_screen(2) == "\\033[2J", f"FAIL: got {clear_screen(2)!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "strip_trailing_plain",
            "colorama/ansitowin32.py",
            "            cursor = end\n        self.write_plain_text(text, cursor, len(text))",
            "            cursor = end\n        self.write_plain_text(text, cursor, cursor)",
            "AnsiToWin32.write_and_convert forgot to flush trailing plain text after the last ANSI sequence.",
            '''import io
from colorama import Fore
from colorama.ansitowin32 import AnsiToWin32
buf = io.StringIO()
AnsiToWin32(buf, strip=True, convert=False).stream.write(Fore.RED + "hello")
assert buf.getvalue() == "hello", f"FAIL: got {buf.getvalue()!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "set_title_osc",
            "colorama/ansi.py",
            "def set_title(title):\n    return OSC + '2;' + title + BEL",
            "def set_title(title):\n    return CSI + '2;' + title + BEL",
            "set_title used `CSI` (`\\033[`) instead of `OSC` (`\\033]`).",
            '''from colorama.ansi import set_title
assert set_title("hi") == "\\033]2;hi\\a", f"FAIL: got {set_title('hi')!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.py"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-py-bugfix-colorama-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.py"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# 3 (clean 5th Train Repo): benhoyt/pygit (TRAIN: 5 Track A + 5 Track B)
# Wait: let's put pygit in TRAIN (real filesystem Git engine!) and use
# thombashi/typepy or tox-dev/filelock in EVAL!
# Let's make Train = blinker, funcparserlib, crashtest, colorama, benhoyt/pygit
# And Eval = pyiso8601, exceptiongroup, frozenlist, parse, tox-dev/filelock!
# ---------------------------------------------------------------------------

def _build_pygit(split: str) -> list[dict[str, Any]]:
    repo = "benhoyt/pygit"
    base_ws, oss_files = _load_py_pkg(repo, [("pygit.py", "pygit.py")])
    cfg = {"entry": "driver.py"}
    rows: list[dict[str, Any]] = []

    exec_cases = [
        (
            "init_and_hash_blob",
            "Initialize a real `.git` repo on disk with `pygit.init`, store blobs via `hash_object`, and read them back with `read_object`.",
            "hello world\\n",
            '''import contextlib, io, json, os, pygit

with contextlib.redirect_stdout(io.StringIO()):
    pygit.init("repo1")
os.chdir("repo1")
data = b"hello world\\n"
sha = pygit.hash_object(data, "blob", write=True)
obj_type, content = pygit.read_object(sha)
obj_path = os.path.join(".git", "objects", sha[:2], sha[2:])
print(json.dumps({
    "exit_code": 0,
    "sha1": sha,
    "obj_type": obj_type,
    "content": content.decode(),
    "exists_on_disk": os.path.isfile(obj_path),
}))
''',
            'JSON object with keys: `exit_code` (int), `sha1` (40-char hex string), `obj_type` (string), `content` (string), `exists_on_disk` (bool).',
        ),
        (
            "stage_and_read_index",
            "Initialize a repo, create 2 workspace files, stage them with `pygit.add`, and inspect the binary `.git/index` entries.",
            '{"a.txt":"alpha\\n","b.txt":"beta!\\n"}',
            '''import contextlib, io, json, os, pygit

files = json.load(open("data/files.json"))
with contextlib.redirect_stdout(io.StringIO()):
    pygit.init("repo2")
os.chdir("repo2")
for name, body in sorted(files.items()):
    with open(name, "w") as f:
        f.write(body)
pygit.add(sorted(files.keys()))
entries = pygit.read_index()
print(json.dumps({
    "exit_code": 0,
    "entry_count": len(entries),
    "paths": [e.path for e in entries],
    "sizes": [e.size for e in entries],
    "shas": [e.sha1.hex() for e in entries],
}))
''',
            'JSON object with keys: `exit_code` (int), `entry_count` (int), `paths` (list of 2 strings), `sizes` (list of 2 ints), `shas` (list of 2 40-char hex strings).',
        ),
        (
            "write_tree_and_parse",
            "Stage 2 files, call `pygit.write_tree()`, read the raw tree object, and verify deterministic Git tree SHA-1.",
            '{"f1.txt":"one","f2.txt":"two"}',
            '''import contextlib, io, json, os, pygit

files = json.load(open("data/files.json"))
with contextlib.redirect_stdout(io.StringIO()):
    pygit.init("repo3")
os.chdir("repo3")
for name, body in sorted(files.items()):
    with open(name, "w") as f:
        f.write(body)
pygit.add(sorted(files.keys()))
tree_sha = pygit.write_tree()
otype, raw = pygit.read_object(tree_sha)
print(json.dumps({
    "exit_code": 0,
    "tree_sha": tree_sha,
    "obj_type": otype,
    "raw_len": len(raw),
}))
''',
            'JSON object with keys: `exit_code` (int), `tree_sha` (40-char hex string), `obj_type` (string), `raw_len` (int).',
        ),
        (
            "status_changed_and_deleted",
            "Stage 3 files, modify one, delete another, leave one unchanged, and inspect `pygit.get_status()`.",
            '{"a.txt":"1","b.txt":"2","c.txt":"3"}',
            '''import contextlib, io, json, os, pygit

files = json.load(open("data/files.json"))
with contextlib.redirect_stdout(io.StringIO()):
    pygit.init("repo4")
os.chdir("repo4")
for name, body in sorted(files.items()):
    with open(name, "w") as f:
        f.write(body)
pygit.add(sorted(files.keys()))
with open("b.txt", "w") as f:
    f.write("2-edited")
os.remove("c.txt")
with open("d.txt", "w") as f:
    f.write("new")
changed, new_files, deleted = pygit.get_status()
print(json.dumps({
    "exit_code": 0,
    "changed": sorted(changed),
    "new": sorted(new_files),
    "deleted": sorted(deleted),
}))
''',
            'JSON object with keys: `exit_code` (int), `changed` (list of 1 string), `new` (list of 1 string), `deleted` (list of 1 string).',
        ),
        (
            "find_object_prefix",
            "Write 2 distinct blobs, resolve one via short 8-char SHA-1 prefix using `pygit.find_object`, and check missing-prefix ValueError.",
            '["payload-A", "payload-B"]',
            '''import contextlib, io, json, os, pygit

items = json.load(open("data/items.json"))
with contextlib.redirect_stdout(io.StringIO()):
    pygit.init("repo5")
os.chdir("repo5")
shas = [pygit.hash_object(s.encode(), "blob", write=True) for s in items]
found_path = pygit.find_object(shas[0][:8])
missing_err = False
try:
    pygit.find_object(shas[0][:2] + "ffffff")
except ValueError:
    missing_err = True
print(json.dumps({
    "exit_code": 0,
    "sha0": shas[0],
    "found_matches": found_path.endswith(shas[0][2:]),
    "missing_raised": missing_err,
}))
''',
            'JSON object with keys: `exit_code` (int), `sha0` (40-char hex string), `found_matches` (bool), `missing_raised` (bool).',
        ),
    ]

    data_files = ["data/blob.txt", "data/files.json", "data/files.json", "data/files.json", "data/items.json"]
    for idx, (slug, desc, data_txt, driver, schema_desc) in enumerate(exec_cases, 1):
        ws = dict(base_ws)
        ws[data_files[idx - 1]] = data_txt
        ws["driver.py"] = driver
        rows.append(
            build_track_a_row(
                task_id=f"w30-py-exec-pygit-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                workspace_files=ws,
                run_config=cfg,
                schema_description=schema_desc,
                scenario_summary=desc,
            )
        )

    bug_cases = [
        (
            "hash_object_header_delim",
            "pygit.py",
            "full_data = header + b'\\x00' + data",
            "full_data = header + b' ' + data",
            "hash_object separated the Git object header from payload with a space instead of NUL (`b'\\x00'`).",
            '''import os, pygit
pygit.init("r")
os.chdir("r")
sha = pygit.hash_object(b"what is up, doc?", "blob", write=True)
assert sha == "bd9dbf5aae1a3862dd1526723246b20206e5fc37", f"FAIL: sha={sha}"
otype, data = pygit.read_object(sha)
assert otype == "blob" and data == b"what is up, doc?"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "hash_object_dir_split",
            "pygit.py",
            "path = os.path.join('.git', 'objects', sha1[:2], sha1[2:])",
            "path = os.path.join('.git', 'objects', sha1[:3], sha1[3:])",
            "hash_object split the loose object directory after 3 hex chars instead of 2.",
            '''import os, pygit
pygit.init("r")
os.chdir("r")
sha = pygit.hash_object(b"abc", "blob", write=True)
assert os.path.isfile(os.path.join(".git", "objects", sha[:2], sha[2:])), "FAIL: wrong object path"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "read_object_nul_offset",
            "pygit.py",
            "data = full_data[nul_index + 1:]",
            "data = full_data[nul_index:]",
            "read_object forgot `+ 1` past `nul_index`, leaving a leading NUL byte on returned object data.",
            '''import os, pygit
pygit.init("r")
os.chdir("r")
sha = pygit.hash_object(b"hello", "blob", write=True)
_, data = pygit.read_object(sha)
assert data == b"hello", f"FAIL: data={data!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "init_head_ref",
            "pygit.py",
            "write_file(os.path.join(repo, '.git', 'HEAD'), b'ref: refs/heads/master')",
            "write_file(os.path.join(repo, '.git', 'HEAD'), b'refs/heads/master')",
            "init omitted the `ref: ` prefix in `.git/HEAD`.",
            '''import os, pygit
pygit.init("r")
head = open("r/.git/HEAD").read()
assert head == "ref: refs/heads/master", f"FAIL: head={head!r}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
        (
            "find_object_min_len",
            "pygit.py",
            "if len(sha1_prefix) < 2:\n        raise ValueError('hash prefix must be 2 or more characters')",
            "if len(sha1_prefix) < 20:\n        raise ValueError('hash prefix must be 2 or more characters')",
            "find_object required at least 20 hex chars instead of 2, rejecting standard short Git SHA prefixes.",
            '''import os, pygit
pygit.init("r")
os.chdir("r")
sha = pygit.hash_object(b"test", "blob", write=True)
p = pygit.find_object(sha[:7])
assert p.endswith(sha[2:]), f"FAIL: p={p}"
print("WAVE30_ALL_TESTS_PASSED")
''',
        ),
    ]

    for idx, (slug, bfile, bold, bnew, bdesc, driver) in enumerate(bug_cases, 1):
        ws = dict(base_ws)
        ws["driver.py"] = driver
        rows.append(
            build_track_b_row(
                task_id=f"w30-py-bugfix-pygit-{idx:02d}-{slug}",
                split=split,
                language="python",
                oss_repo=repo,
                oss_files=oss_files,
                clean_workspace_files=ws,
                bug_file=bfile,
                bug_old=bold,
                bug_new=bnew,
                bug_description=bdesc,
                protected_files=["driver.py"],
                run_config=cfg,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# EVAL: 5 Brand-New Python Repos (1 Track A + 1 Track B each = 10 eval rows)
# ---------------------------------------------------------------------------

def _build_python_eval() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cfg = {"entry": "driver.py"}

    # Eval 1: micktwomey/pyiso8601
    r1 = "micktwomey/pyiso8601"
    ws1, f1 = _load_py_pkg(r1, [("iso8601/__init__.py", "iso8601/__init__.py"), ("iso8601/iso8601.py", "iso8601/iso8601.py")])
    ws1_a = dict(ws1)
    ws1_a["data/dates.json"] = '["2026-07-04T15:30:45Z", "2026-07-04T15:30:45-05:00", "2026-12-01T09:15:00+02:30"]'
    ws1_a["driver.py"] = '''import json
import iso8601

dates = json.load(open("data/dates.json"))
parsed = [iso8601.parse_date(s) for s in dates]
offsets_min = [int(dt.utcoffset().total_seconds() // 60) for dt in parsed]
utc_hours = [dt.astimezone(iso8601.UTC).hour for dt in parsed]
print(json.dumps({
    "exit_code": 0,
    "offsets_min": offsets_min,
    "utc_hours": utc_hours,
    "years": [dt.year for dt in parsed],
}))
'''
    rows.append(
        build_track_a_row(
            task_id="w30-py-exec-pyiso8601-01-timezones",
            split="eval",
            language="python",
            oss_repo=r1,
            oss_files=f1,
            workspace_files=ws1_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `offsets_min` (list of 3 signed offset ints in minutes), `utc_hours` (list of 3 ints), `years` (list of 3 ints).',
            scenario_summary="Parse ISO-8601 timestamps with Z, negative, and half-hour positive timezone offsets using pyiso8601.",
        )
    )
    ws1_b = dict(ws1)
    ws1_b["driver.py"] = '''import iso8601
dt = iso8601.parse_date("2026-05-01T12:00:00-04:30")
off = int(dt.utcoffset().total_seconds() // 60)
assert off == -270, f"FAIL: offset={off} want -270"
print("WAVE30_ALL_TESTS_PASSED")
'''
    rows.append(
        build_track_b_row(
            task_id="w30-py-bugfix-pyiso8601-01-neg-tz",
            split="eval",
            language="python",
            oss_repo=r1,
            oss_files=f1,
            clean_workspace_files=ws1_b,
            bug_file="iso8601/iso8601.py",
            bug_old='if sign == "-":\n        hours = -hours\n        minutes = -minutes',
            bug_new='if sign == "-":\n        hours = -hours',
            bug_description="parse_timezone negated `hours` but forgot to negate `minutes` for negative offsets like `-04:30`.",
            protected_files=["driver.py"],
            run_config=cfg,
        )
    )

    # Eval 2: agronholm/exceptiongroup
    r2 = "agronholm/exceptiongroup"
    ws2, f2 = _load_py_pkg(r2, [
        ("src/exceptiongroup/__init__.py", "exceptiongroup/__init__.py"),
        ("src/exceptiongroup/_catch.py", "exceptiongroup/_catch.py"),
        ("src/exceptiongroup/_suppress.py", "exceptiongroup/_suppress.py"),
    ])
    ws2["exceptiongroup/_version.py"] = 'version = "1.2.2"\n'
    ws2_a = dict(ws2)
    ws2_a["data/errs.json"] = '{"vals":["v1","v2"],"key":"k1"}'
    ws2_a["driver.py"] = '''import json
from exceptiongroup import ExceptionGroup, catch
from exceptiongroup._suppress import suppress

d = json.load(open("data/errs.json"))
seen = []
def handle_val(eg):
    seen.extend(str(e) for e in eg.exceptions)

eg = ExceptionGroup("batch", [ValueError(d["vals"][0]), KeyError(d["key"]), ValueError(d["vals"][1])])
unhandled = []
try:
    with catch({ValueError: handle_val}):
        raise eg
except ExceptionGroup as rem:
    unhandled = [type(e).__name__ for e in rem.exceptions]

suppressed_all = False
try:
    with suppress(ValueError):
        raise ExceptionGroup("only_v", [ValueError("a"), ValueError("b")])
    suppressed_all = True
except BaseException:
    suppressed_all = False
print(json.dumps({
    "exit_code": 0,
    "caught_vals": seen,
    "unhandled_types": unhandled,
    "suppressed_all": suppressed_all,
}))
'''
    rows.append(
        build_track_a_row(
            task_id="w30-py-exec-excgroup-01-split-suppress",
            split="eval",
            language="python",
            oss_repo=r2,
            oss_files=f2,
            workspace_files=ws2_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `caught_vals` (list of 2 strings), `unhandled_types` (list of 1 exception class name string), `suppressed_all` (bool).',
            scenario_summary="Dispatch sub-exceptions with exceptiongroup.catch and suppress matching ExceptionGroup branches via exceptiongroup._suppress.suppress.",
        )
    )
    ws2_b = dict(ws2)
    ws2_b["driver.py"] = '''from exceptiongroup import ExceptionGroup
from exceptiongroup._suppress import suppress
remaining = None
try:
    with suppress(ValueError):
        raise ExceptionGroup("mix", [ValueError("v"), KeyError("k")])
except ExceptionGroup as eg:
    remaining = [type(e).__name__ for e in eg.exceptions]
assert remaining == ["KeyError"], f"FAIL: remaining={remaining}"
print("WAVE30_ALL_TESTS_PASSED")
'''
    rows.append(
        build_track_b_row(
            task_id="w30-py-bugfix-excgroup-01-suppress-rest",
            split="eval",
            language="python",
            oss_repo=r2,
            oss_files=f2,
            clean_workspace_files=ws2_b,
            bug_file="exceptiongroup/_suppress.py",
            bug_old="if rest is None:\n                return True\n\n            raise rest",
            bug_new="if rest is None:\n                return True\n\n            return True",
            bug_description="suppress.__exit__ returned `True` instead of re-raising `rest`, silently swallowing unmatched exceptions in an ExceptionGroup.",
            protected_files=["driver.py"],
            run_config=cfg,
        )
    )

    # Eval 3: aio-libs/frozenlist
    r3 = "aio-libs/frozenlist"
    ws3, f3 = _load_py_pkg(r3, [("frozenlist/__init__.py", "frozenlist/__init__.py")])
    ws3_a = dict(ws3)
    ws3_a["data/items.json"] = '["alpha", "beta", "gamma"]'
    ws3_a["driver.py"] = '''import json
from frozenlist import PyFrozenList

items = json.load(open("data/items.json"))
fl = PyFrozenList(items)
fl.append("delta")
fl[1] = "BETA"
frozen_before = fl.frozen
fl.freeze()
mutate_blocked = False
try:
    fl.append("epsilon")
except RuntimeError:
    mutate_blocked = True
print(json.dumps({
    "exit_code": 0,
    "frozen_before": frozen_before,
    "frozen_after": fl.frozen,
    "mutate_blocked": mutate_blocked,
    "items": list(fl),
    "hashable_after_freeze": isinstance(hash(fl), int),
}))
'''
    rows.append(
        build_track_a_row(
            task_id="w30-py-exec-frozenlist-01-freeze",
            split="eval",
            language="python",
            oss_repo=r3,
            oss_files=f3,
            workspace_files=ws3_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `frozen_before` (bool), `frozen_after` (bool), `mutate_blocked` (bool), `items` (list of 4 strings), `hashable_after_freeze` (bool).',
            scenario_summary="Mutate an aio-libs/frozenlist PyFrozenList, freeze it, verify mutation raises RuntimeError and hash() succeeds.",
        )
    )
    ws3_b = dict(ws3)
    ws3_b["driver.py"] = '''from frozenlist import PyFrozenList
fl = PyFrozenList([1, 2, 3])
fl.freeze()
blocked = False
try:
    fl[0] = 99
except RuntimeError:
    blocked = True
assert blocked and fl[0] == 1, f"FAIL: frozen list allowed mutation: {list(fl)}"
print("WAVE30_ALL_TESTS_PASSED")
'''
    rows.append(
        build_track_b_row(
            task_id="w30-py-bugfix-frozenlist-01-setitem",
            split="eval",
            language="python",
            oss_repo=r3,
            oss_files=f3,
            clean_workspace_files=ws3_b,
            bug_file="frozenlist/__init__.py",
            bug_old='def __setitem__(self, index, value):\n        if self._frozen:\n            raise RuntimeError("Cannot modify frozen list.")',
            bug_new='def __setitem__(self, index, value):\n        if not self._frozen and False:\n            raise RuntimeError("Cannot modify frozen list.")',
            bug_description="FrozenList.__setitem__ bypassed the `self._frozen` check, allowing item overwrite after `freeze()`.",
            protected_files=["driver.py"],
            run_config=cfg,
        )
    )

    # Eval 4: r1chardj0n3s/parse
    r4 = "r1chardj0n3s/parse"
    ws4, f4 = _load_py_pkg(r4, [("parse/__init__.py", "parse/__init__.py")])
    ws4_a = dict(ws4)
    ws4_a["data/logs.txt"] = "2026-05-01 [INFO] user=alice latency=12ms\n2026-05-01 [WARN] user=bob latency=245ms\n"
    ws4_a["driver.py"] = '''import json
import parse

tpl = parse.compile("{date} [{level}] user={user} latency={ms:d}ms")
rows = []
for ln in open("data/logs.txt"):
    ln = ln.strip()
    if not ln:
        continue
    r = tpl.parse(ln)
    rows.append({"level": r["level"], "user": r["user"], "ms": r["ms"]})
print(json.dumps({
    "exit_code": 0,
    "parsed": rows,
    "total_ms": sum(x["ms"] for x in rows),
}))
'''
    rows.append(
        build_track_a_row(
            task_id="w30-py-exec-parse-01-logextract",
            split="eval",
            language="python",
            oss_repo=r4,
            oss_files=f4,
            workspace_files=ws4_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `parsed` (list of 2 objects `{level, user, ms}`), `total_ms` (int).',
            scenario_summary="Parse structured log lines with typed `{ms:d}` fields using r1chardj0n3s/parse.",
        )
    )
    ws4_b = dict(ws4)
    ws4_b["driver.py"] = '''import parse
r = parse.parse("id={id:d} name={name}", "id=42 name=ada")
assert r is not None and r["id"] == 42 and r["name"] == "ada", f"FAIL: r={r}"
assert parse.parse("id={id:d}", "id=notanumber") is None
print("WAVE30_ALL_TESTS_PASSED")
'''
    rows.append(
        build_track_b_row(
            task_id="w30-py-bugfix-parse-01-evalresult",
            split="eval",
            language="python",
            oss_repo=r4,
            oss_files=f4,
            clean_workspace_files=ws4_b,
            bug_file="parse/__init__.py",
            bug_old="        m = self._match_re.match(string)\n        if m is None:\n            return None\n\n        if evaluate_result:\n            return self.evaluate_result(m)\n        else:\n            return Match(self, m)",
            bug_new="        m = self._match_re.match(string)\n        if m is None:\n            return None\n\n        if not evaluate_result:\n            return self.evaluate_result(m)\n        else:\n            return Match(self, m)",
            bug_description="Parser.parse inverted `evaluate_result`, returning an unevaluated `Match` object instead of `Result`.",
            protected_files=["driver.py"],
            run_config=cfg,
        )
    )

    # Eval 5: mewwts/addict
    r5 = "mewwts/addict"
    ws5, f5 = _load_py_pkg(r5, [("addict/__init__.py", "addict/__init__.py"), ("addict/addict.py", "addict/addict.py")])
    ws5_a = dict(ws5)
    ws5_a["data/base.json"] = '{"db":{"host":"localhost","port":5432},"debug":false}'
    ws5_a["driver.py"] = '''import json
from addict import Dict

d = Dict(json.load(open("data/base.json")))
d.cache.ttl = 60
d.update({"db": {"port": 6432, "ssl": True}})
d.freeze()
new_key_blocked = False
try:
    d.db.extra = 1
except KeyError:
    new_key_blocked = True
d.db.host = "prod.db"
print(json.dumps({
    "exit_code": 0,
    "db": d.db.to_dict(),
    "cache_ttl": d.cache.ttl,
    "new_key_blocked": new_key_blocked,
}))
'''
    rows.append(
        build_track_a_row(
            task_id="w30-py-exec-addict-01-nested-freeze",
            split="eval",
            language="python",
            oss_repo=r5,
            oss_files=f5,
            workspace_files=ws5_a,
            run_config=cfg,
            schema_description='JSON object with keys: `exit_code` (int), `db` (object `{host, port, ssl}`), `cache_ttl` (int), `new_key_blocked` (bool).',
            scenario_summary="Use mewwts/addict Dict auto-vivification, recursive update(), freeze() protection, and to_dict().",
        )
    )
    ws5_b = dict(ws5)
    ws5_b["driver.py"] = '''from addict import Dict
d = Dict({"a": {"x": 1, "y": 2}})
d.update({"a": {"y": 20, "z": 30}})
assert d.to_dict() == {"a": {"x": 1, "y": 20, "z": 30}}, f"FAIL: got {d.to_dict()}"
print("WAVE30_ALL_TESTS_PASSED")
'''
    rows.append(
        build_track_b_row(
            task_id="w30-py-bugfix-addict-01-deep-update",
            split="eval",
            language="python",
            oss_repo=r5,
            oss_files=f5,
            clean_workspace_files=ws5_b,
            bug_file="addict/addict.py",
            bug_old="            else:\n                self[k].update(v)",
            bug_new="            else:\n                self[k] = v  # overwrite instead of merge",
            bug_description="Dict.update replaced nested dicts with `self[k] = v` instead of recursively merging via `self[k].update(v)`.",
            protected_files=["driver.py"],
            run_config=cfg,
        )
    )
    return rows


def build_python_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    train.extend(_build_blinker("train"))
    train.extend(_build_funcparserlib("train"))
    train.extend(_build_crashtest("train"))
    train.extend(_build_colorama("train"))
    train.extend(_build_pygit("train"))
    eval_rows = _build_python_eval()
    return train, eval_rows


if __name__ == "__main__":
    tr, ev = build_python_tasks()
    print(f"PYTHON built successfully: train={len(tr)}, eval={len(ev)}")
    print(f"  max prompt chars: {max(r['metadata']['promptChars'] for r in tr + ev)}")
    print(f"  max gold chars:   {max(r['metadata']['goldChars'] for r in tr + ev)}")
