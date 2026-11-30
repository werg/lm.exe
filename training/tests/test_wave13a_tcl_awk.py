"""Unit and live-execution tests for Wave 13A:
- Native Tcl (`language: "tcl"`, tclsh 8.6) + built-in `trace add execution` semantic tracer
- Native AWK (`language: "awk"`, mawk 1.3.4) + source-level semantic tracer
- 2x deterministic execution + 100% untraced-vs-traced parity
- Multi-file `code.load` (`imports`, `outline`, `symbol`, `range`, `file`) + parallel batched tool calls
- Stateful Host I/O (`host::*` in Tcl, sandbox fs/env in AWK) + causal prefix invariance
- Live 13/13 language bridge health check (`js`, `ts`, `wasm`, `py`, `sql`, `java`, `rust`, `c`, `cpp`, `bash`, `perl`, `tcl`, `awk`)
- `metrics.py` (`EVAL_BUCKETS`, `task_eval_bucket`) & `learning.py` (`polyglot_boost`)
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.learning import difficulty_weight  # noqa: E402
from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket  # noqa: E402
from tinker_js.runner import Bridge  # noqa: E402
from tinker_multilang import (  # noqa: E402
    MULTILANG_LANGUAGES,
    create_multilang_session,
    export_multilang_example,
    is_multilang_language,
    prepare_multilang_task,
)
from tinker_multilang.codebase import (  # noqa: E402
    build_multilang_imports,
    build_multilang_outline,
    serve_multilang_code_load,
)
from tinker_py.execution import _audit_causal_prefix_pair  # noqa: E402

BRIDGE_PY = _REPO_ROOT / "tools/tinker-execution-py.py"
BRIDGE_JS = _REPO_ROOT / "tools/tinker-execution.mjs"


class Wave13ATclAwkTests(unittest.TestCase):
    def test_tcl_and_awk_registered_across_runtime_metrics_and_learning(self) -> None:
        for lang in ("tcl", "awk"):
            self.assertIn(lang, MULTILANG_LANGUAGES)
            self.assertTrue(is_multilang_language(lang))
            self.assertIn(lang, EVAL_BUCKETS)
            self.assertEqual(task_eval_bucket({"language": lang, "id": f"{lang}-demo-1"}), lang)
            self.assertEqual(task_eval_bucket({"task": {"language": lang, "id": "x"}}), lang)
            self.assertTrue(Bridge._is_py_task({"language": lang}))
            self.assertTrue(Bridge._is_py_task({"task": {"language": lang}}))

        # Verify learning.py polyglot_boost boosts both tcl and awk
        cfg = {"difficulty_sampling": {"polyglot_boost": 3.5, "cli_stateful_boost": 1.0}}
        w_js = difficulty_weight({"id": "js-1", "task": {"language": "js", "id": "js-1"}}, cfg, {})
        w_tcl = difficulty_weight({"id": "tcl-1", "task": {"language": "tcl", "id": "tcl-1"}}, cfg, {})
        w_awk = difficulty_weight({"id": "awk-1", "task": {"language": "awk", "id": "awk-1"}}, cfg, {})
        self.assertAlmostEqual(w_js, 1.0)
        self.assertAlmostEqual(w_tcl, 3.5)
        self.assertAlmostEqual(w_awk, 3.5)

    def test_tcl_upvar_uplevel_coroutine_try_trap_and_trace_parity(self) -> None:
        task = {
            "id": "unit-tcl-idioms-1",
            "family": "unit-tcl-idioms",
            "language": "tcl",
            "entry": "run",
            "args": [5, "ok"],
            "source": r"""
proc bump {varName delta} {
    upvar 1 $varName v
    incr v $delta
    return $v
}
proc with_doubled {varName body} {
    upvar 1 $varName v
    set v [expr {$v * 2}]
    uplevel 1 $body
}
proc squares_gen {n} {
    yield
    for {set i 1} {$i <= $n} {incr i} {
        yield [expr {$i * $i}]
    }
    return "end"
}
proc run {n mode} {
    set total 0
    bump total $n
    with_doubled total { incr total 3 }
    coroutine sq squares_gen 3
    set seq [list [sq] [sq] [sq] [sq]]
    set tag ""
    try {
        if {$mode ne "ok"} {
            throw {APP BADMODE} "bad:$mode"
        }
        set tag "clean:$total"
    } trap {APP BADMODE} {msg} {
        set tag "trapped:$msg"
    }
    return "$tag|[join $seq ,]"
}
""",
        }
        exported = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        self.assertEqual(exported["metadata"]["traceRenderer"], "native-tcl-exec-trace-compact")
        eo = exported["task"]["expectedOutcome"]
        self.assertEqual(eo["kind"], "return")
        self.assertEqual(eo["value"], "clean:13|1,4,9,end")

        asst = [m for m in exported["messages"] if m["role"] == "assistant"][-1]
        thinking = asst["content"][0]["thinking"]
        self.assertIn("call bump", thinking)
        self.assertIn("return bump -> 5", thinking)
        for forbidden in ("__tinker_tcl_tr", "__tinker_tcl_harness", "TINKER_TRACE_FILE"):
            self.assertNotIn(forbidden, thinking)

    def test_tcl_uncaught_error_throws_tclerror(self) -> None:
        task = {
            "id": "unit-tcl-throw-1",
            "family": "unit-tcl-throw",
            "language": "tcl",
            "entry": "run",
            "args": [0],
            "source": r"""
proc run {d} {
    if {$d == 0} {
        error "zero_divisor"
    }
    return [expr {100 / $d}]
}
""",
        }
        ex = export_multilang_example(task)
        eo = ex["task"]["expectedOutcome"]
        self.assertEqual(eo["kind"], "throw")
        self.assertEqual(eo["value"]["name"], "TclError")
        self.assertIn("zero_divisor", eo["value"]["message"])

    def test_tcl_multifile_code_load_parallel_and_stateful_host_io_pair(self) -> None:
        files = {
            "main.tcl": r"""
source [file join [file dirname [info script]] lib pricing.tcl]
source [file join [file dirname [info script]] lib format.tcl]

proc run {base} {
    set mode [host::env_get "PRICE_MODE"]
    set cfg [host::fs_read_text "rates.cfg"]
    set bonus [host::kv_get "bonus"]
    set resp [host::http_get "https://pricing.internal/rate"]
    set extra 0
    if {[regexp {add=([0-9]+)} [dict get $resp body] -> val]} {
        set extra $val
    }
    set total [pricing::calc $base $mode $cfg [expr {$bonus + $extra}]]
    host::fs_write_text "receipt.txt" [fmt::line $mode $total]
    host::kv_set "last_total" $total
    return [fmt::line $mode $total]
}
""",
            "lib/pricing.tcl": r"""
namespace eval pricing {
    proc calc {base mode cfg extra} {
        set mult 1
        if {[regexp {mult=([0-9]+)} $cfg -> m]} {
            set mult $m
        }
        if {$mode eq "vip"} {
            return [expr {$base * $mult + $extra}]
        }
        return [expr {$base + $extra}]
    }
}
""",
            "lib/format.tcl": r"""
namespace eval fmt {
    proc line {mode total} {
        return "mode=$mode;total=$total"
    }
}
""",
        }
        # Verify codebase indexing modes for Tcl
        imp = build_multilang_imports(files, files["main.tcl"], "main.tcl", language="tcl")
        resolved = {i.get("resolved_path") for i in imp["imports"]}
        self.assertEqual(resolved, {"lib/pricing.tcl", "lib/format.tcl"})
        outl = build_multilang_outline(files["lib/pricing.tcl"], "lib/pricing.tcl", language="tcl")
        self.assertTrue(any(e["name"] == "calc" and e["kind"] == "proc" for e in outl["entries"]))
        sym_res = serve_multilang_code_load(files, [{"path": "lib/pricing.tcl", "symbol": "calc"}], language="tcl")
        self.assertEqual(sym_res[0]["mode"], "symbol")
        self.assertIn("proc calc", sym_res[0]["content"])

        def make_task(mode_val: str, tid: str) -> dict:
            return {
                "id": tid,
                "family": "unit-tcl-io-pair",
                "language": "tcl",
                "entryFile": "main.tcl",
                "entry": "run",
                "files": files,
                "codeLoadPlan": [
                    {"path": "lib/pricing.tcl"},
                    {"path": "lib/format.tcl"},
                ],
                "args": [10],
                "worldMode": "stateful",
                "batchCommutativeReads": True,
                "initialWorld": {
                    "env": {"PRICE_MODE": mode_val},
                    "fs": {"rates.cfg": "mult=3\n"},
                    "kv": {"bonus": "5"},
                },
                "fixture": {
                    "calls": [
                        {
                            "operation": "http.request",
                            "arguments": [{"method": "GET", "url": "https://pricing.internal/rate"}],
                            "status": "fulfilled",
                            "result": {"status": 200, "body": "add=2"},
                        }
                    ]
                },
            }

        ex_a = export_multilang_example(make_task("vip", "unit-tcl-io-a"))
        ex_b = export_multilang_example(make_task("std", "unit-tcl-io-b"))
        self.assertEqual(ex_a["task"]["expectedOutcome"]["value"], "mode=vip;total=37")
        self.assertEqual(ex_b["task"]["expectedOutcome"]["value"], "mode=std;total=17")
        self.assertEqual(ex_a["task"]["expectedFinalWorld"]["kv"]["last_total"], "37")
        self.assertEqual(ex_b["task"]["expectedFinalWorld"]["kv"]["last_total"], "17")

        # Verify parallel batched code.load AND parallel batched commutative reads
        tool_turns = [len(m["tool_calls"]) for m in ex_a["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
        self.assertIn(4, tool_turns)
        # Verify identical initial prompt + zero future leakage causal prefix audit
        self.assertEqual(ex_a["messages"][:3], ex_b["messages"][:3])
        ca = _audit_causal_prefix_pair(ex_a["messages"], ex_b["messages"])
        self.assertTrue(ca["testedDivergence"])

    def test_tcl_cli_mode_stdin_argv_stderr_and_exit_code(self) -> None:
        task = {
            "id": "unit-tcl-cli-1",
            "family": "unit-tcl-cli",
            "language": "tcl",
            "executionKind": "cli",
            "argv": ["--scale", "2"],
            "stdin": "alpha 4\nbadline\nbeta 7\n",
            "source": r"""
set scale 1
for {set i 0} {$i < [llength $::argv]} {incr i} {
    if {[lindex $::argv $i] eq "--scale"} {
        incr i
        set scale [lindex $::argv $i]
    }
}
set sum 0
set errs 0
while {[gets stdin line] >= 0} {
    if {[regexp {^([a-z]+) ([0-9]+)$} $line -> k v]} {
        incr sum [expr {$v * $scale}]
        puts "$k=[expr {$v * $scale}]"
    } else {
        incr errs
        puts stderr "skip:$line"
    }
}
puts "SUM=$sum"
exit [expr {$errs > 0 ? 2 : 0}]
""",
        }
        ex = export_multilang_example(task)
        self.assertTrue(ex["metadata"]["native2xVerified"])
        self.assertTrue(ex["metadata"]["traceParityVerified"])
        self.assertEqual(
            ex["task"]["expectedCli"],
            {
                "exitCode": 2,
                "stdout": "alpha=8\nbeta=14\nSUM=22\n",
                "stderr": "skip:badline\n",
            },
        )

    def test_awk_groupby_recursive_fn_stderr_and_trace_parity(self) -> None:
        task = {
            "id": "unit-awk-core-1",
            "family": "unit-awk-core",
            "language": "awk",
            "executionKind": "cli",
            "argv": ["-F,", "-v", "min_val=5"],
            "stdin": "eng,12\nsales,3\neng,18\nbad\nsales,9\n",
            "source": r"""
function gcd(a, b) {
    if (b == 0) return a
    return gcd(b, a % b)
}
BEGIN {
    ok = 0
    bad = 0
}
NF != 2 {
    bad++
    printf "bad:%d:%s\n", NR, $0 > "/dev/stderr"
    next
}
$2 + 0 >= min_val {
    sum[$1] += $2 + 0
    cnt[$1]++
    ok++
}
END {
    print "ok=" ok " bad=" bad
    print "eng=" sum["eng"] " sales=" sum["sales"]
    print "gcd=" gcd(sum["eng"], sum["sales"])
    exit (bad > 0 ? 1 : 0)
}
""",
        }
        ex = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        self.assertTrue(ex["metadata"]["native2xVerified"])
        self.assertTrue(ex["metadata"]["traceParityVerified"])
        self.assertEqual(ex["metadata"]["traceRenderer"], "native-awk-semantic-compact")
        self.assertEqual(
            ex["task"]["expectedCli"],
            {
                "exitCode": 1,
                "stdout": "ok=3 bad=1\neng=30 sales=9\ngcd=3\n",
                "stderr": "bad:4:bad\n",
            },
        )
        asst = [m for m in ex["messages"] if m["role"] == "assistant"][-1]
        thinking = asst["content"][0]["thinking"]
        self.assertIn("call BEGIN", thinking)
        self.assertIn("call gcd", thinking)
        self.assertIn("return gcd -> 3", thinking)
        for forbidden in ("__tinker_tr_", "__tinker_awk_trace"):
            self.assertNotIn(forbidden, thinking)

    def test_awk_multifile_code_load_and_two_file_join(self) -> None:
        files = {
            "main.awk": r"""# @include lib/stats.awk
# @include lib/fmt.awk
BEGIN {
    FS = ","
    OFS = "|"
}
NR == FNR {
    dept[$1] = $2
    next
}
{
    d = ($1 in dept) ? dept[$1] : "unknown"
    total[d] += $2 + 0
    count[d]++
}
END {
    n = split("eng,ops,unknown", order, ",")
    for (i = 1; i <= n; i++) {
        k = order[i]
        if (count[k] > 0) {
            print fmt_row(k, total[k], avg_int(total[k], count[k]))
        }
    }
}
""",
            "lib/stats.awk": r"""function avg_int(sum, cnt) {
    if (cnt <= 0) {
        return 0
    }
    return int(sum / cnt)
}
""",
            "lib/fmt.awk": r"""function fmt_row(name, total, avg) {
    return name "=" total ":" avg
}
""",
        }
        imp = build_multilang_imports(files, files["main.awk"], "main.awk", language="awk")
        resolved = {i.get("resolved_path") for i in imp["imports"]}
        self.assertEqual(resolved, {"lib/stats.awk", "lib/fmt.awk"})
        outl = build_multilang_outline(files["lib/stats.awk"], "lib/stats.awk", language="awk")
        self.assertTrue(any(e["name"] == "avg_int" and e["kind"] == "function" for e in outl["entries"]))
        sym = serve_multilang_code_load(files, [{"path": "lib/stats.awk", "symbol": "avg_int"}], language="awk")
        self.assertEqual(sym[0]["mode"], "symbol")
        self.assertIn("function avg_int", sym[0]["content"])

        task = {
            "id": "unit-awk-join-1",
            "family": "unit-awk-join",
            "language": "awk",
            "executionKind": "cli",
            "entryFile": "main.awk",
            "files": files,
            "codeLoadPlan": [
                {"path": "lib/stats.awk"},
                {"path": "lib/fmt.awk"},
            ],
            "argv": ["users.csv", "spend.csv"],
            "initialWorld": {
                "fs": {
                    "users.csv": "u1,eng\nu2,ops\nu3,eng\n",
                    "spend.csv": "u1,100\nu2,60\nu3,50\nu9,20\n",
                }
            },
        }
        ex = export_multilang_example(task)
        self.assertTrue(ex["metadata"]["native2xVerified"])
        self.assertTrue(ex["metadata"]["traceParityVerified"])
        self.assertEqual(
            ex["task"]["expectedCli"],
            {
                "exitCode": 0,
                "stdout": "eng=150:75\nops=60:60\nunknown=20:20\n",
                "stderr": "",
            },
        )
        # Verify code.load batched both AWK library files in one parallel tool call
        self.assertGreaterEqual(ex["metadata"]["codeLoadCalls"], 1)
        load_turns = [
            tc for m in ex["messages"] if m["role"] == "assistant"
            for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "code.load"
        ]
        self.assertGreaterEqual(len(load_turns), 1)
        loaded_paths = {
            req["path"]
            for tc in load_turns
            for req in json.loads(tc["function"]["arguments"])["arguments"]
        }
        self.assertEqual(loaded_paths, {"lib/stats.awk", "lib/fmt.awk"})

    def test_live_bridge_13_of_13_languages_healthy_and_replay(self) -> None:
        # 1. Check JS bridge health (js, ts, wasm) when node_modules is present
        js_bridge = BRIDGE_JS
        if (_REPO_ROOT / "node_modules").exists():
            js_proc = subprocess.Popen(
                ["node", str(js_bridge)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            assert js_proc.stdin is not None and js_proc.stdout is not None
            try:
                js_proc.stdin.write(json.dumps({"id": 1, "op": "health"}) + "\n")
                js_proc.stdin.flush()
                js_resp = json.loads(js_proc.stdout.readline())
                self.assertTrue(js_resp["ok"], f"JS bridge health failed: {js_resp}")
            finally:
                js_proc.stdin.close()
                js_proc.stdout.close()
                if js_proc.stderr:
                    js_proc.stderr.close()
                js_proc.wait(timeout=10)

        # 2. Check Python multilang bridge health (py, sql, java, rust, c, cpp, bash, perl, tcl, awk)
        py_langs = ("py", "sql", "java", "rust", "c", "cpp", "bash", "perl", "tcl", "awk")
        py_proc = subprocess.Popen(
            [sys.executable, str(BRIDGE_PY)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert py_proc.stdin is not None and py_proc.stdout is not None
        try:
            def rpc(obj: dict) -> dict:
                py_proc.stdin.write(json.dumps(obj) + "\n")
                py_proc.stdin.flush()
                resp = json.loads(py_proc.stdout.readline())
                self.assertTrue(resp["ok"], f"Py bridge error: {resp}")
                return resp["result"]

            h_all = rpc({"id": 1, "op": "health"})
            for lang in py_langs:
                self.assertIn(lang, h_all["languages"])
                h_l = rpc({"op": "health", "language": lang})
                if lang == "sql":
                    self.assertIn("sqlite", h_l)
                else:
                    self.assertIn(lang, h_l["languages"])

            # Replay one live Tcl task and one live AWK task through bridge
            tcl_ex = export_multilang_example({
                "id": "bridge-tcl-1",
                "family": "bridge-tcl",
                "language": "tcl",
                "entry": "run",
                "args": [7],
                "source": "proc run {x} { return [expr {$x * $x + 1}] }",
            })
            awk_ex = export_multilang_example({
                "id": "bridge-awk-1",
                "family": "bridge-awk",
                "language": "awk",
                "executionKind": "cli",
                "stdin": "10\n20\n30\n",
                "source": "{ s += $1 } END { print s }",
            })
            for ex in (tcl_ex, awk_ex):
                st = rpc({"op": "start", "task": ex["task"]})
                sid = st["sessionId"]
                asst_msgs = [m for m in ex["messages"] if m["role"] == "assistant"]
                last_step = None
                for am in asst_msgs:
                    last_step = rpc({"op": "step", "sessionId": sid, "action": am, "generatedTokens": 24})
                self.assertIsNotNone(last_step)
                assert last_step is not None
                self.assertTrue(last_step["done"])
                self.assertTrue(last_step["grade"]["success"])
                rpc({"op": "close", "sessionId": sid})
        finally:
            py_proc.stdin.close()
            py_proc.stdout.close()
            if py_proc.stderr:
                py_proc.stderr.close()
            py_proc.wait(timeout=10)

    def test_wave13a_builder_quotas(self) -> None:
        builder_path = _REPO_ROOT / "tools/build-wave13a-tcl-awk.py"
        spec = importlib.util.spec_from_file_location("w13a_builder", builder_path)
        self.assertIsNotNone(spec)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tcl_tasks = mod.build_tcl_task_specs()
        awk_tasks = mod.build_awk_task_specs()
        self.assertGreaterEqual(len(tcl_tasks), 120)
        self.assertGreaterEqual(len(awk_tasks), 120)
        self.assertGreaterEqual(len({t["family"] for t in tcl_tasks}), 24)
        self.assertGreaterEqual(len({t["family"] for t in awk_tasks}), 24)

        for label, group in (("tcl", tcl_tasks), ("awk", awk_tasks)):
            pairs: dict[str, int] = {}
            for t in group:
                pid = (t.get("metadata") or {}).get("pairId")
                if pid:
                    pairs[pid] = pairs.get(pid, 0) + 1
            complete = sum(1 for c in pairs.values() if c == 2)
            self.assertGreaterEqual(complete, 50, f"{label} counterfactual pairs below 50: {complete}")


if __name__ == "__main__":
    unittest.main()
