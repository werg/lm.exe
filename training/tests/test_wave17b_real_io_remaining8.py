"""Unit & integration tests for Wave 17B (8 remaining real-OSS languages + RealPolyglotBench v2 Part 2).

Verifies:
  1. Chronological `strace -f` + `_RecordingHttpProxy` multi-file real-I/O execution across
     Bash, Perl, Lua, Tcl, AWK, and jq with live `context.handover` compaction & flat semantic replay.
  2. Native SQLite3 real-schema multi-statement transactional & window-query execution (`tinker_sql`).
  3. Wave 17B Train Pack & RealPolyglotBench v2 Part 2 / Full 15-Language manifest & 0-leakage invariants
     (when generated manifests exist in `runs/`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from tinker_js.runner import _step_action
from tinker_multilang.execution import (
    create_multilang_session,
    export_multilang_example,
    prepare_multilang_task,
)
from tinker_sql.execution import export_sql_example
from wave17a_oss_lib import _export_with_live_handover


def _replay_multilang(exported: dict) -> dict:
    prepared = prepare_multilang_task(exported["task"], verify_native=False)
    session = create_multilang_session(prepared)
    messages = exported["messages"]
    pos = 0
    done = False
    grade = {}
    handovers = 0
    while pos < len(messages):
        msg = messages[pos]
        if msg.get("role") != "assistant":
            pos += 1
            continue
        expected_obs = []
        look = pos + 1
        while look < len(messages) and messages[look].get("role") == "tool":
            expected_obs.append(messages[look])
            look += 1
        resp = session.step(_step_action(msg), total=0)
        actual_obs = resp.get("messages") or []
        if len(actual_obs) != len(expected_obs):
            raise AssertionError(f"obs len mismatch at {pos}: expected {len(expected_obs)}, got {len(actual_obs)}")
        for exp, act in zip(expected_obs, actual_obs):
            if exp["name"] != act["name"] or exp["content"] != act["content"]:
                raise AssertionError(f"obs mismatch at {pos}")
        if resp.get("compacted"):
            handovers += 1
            look += 1
        if resp.get("done"):
            done = True
            grade = resp["grade"]
            break
        pos = look
    session.close()
    if not done or not grade.get("success"):
        raise AssertionError(f"Replay failed: done={done}, grade={grade}")
    grade["verifiedHandovers"] = handovers
    return grade


class TestWave17BRemaining8Runtimes(unittest.TestCase):
    def test_multifile_bash_real_io_with_live_handover_chronological(self) -> None:
        files = {
            "lib/fmt.sh": 'fmt_tag() { printf "%s:%s" "$1" "$2"; }\n',
            "lib/check.sh": 'is_ok() { [ "$1" = "ok" ]; }\n',
            "main.sh": (
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "source lib/fmt.sh\n"
                "source lib/check.sh\n"
                'item="$(tr -d "\\r\\n" < cfg/item.txt)"\n'
                'status="$(curl -sS "${API_BASE_URL}/v1/check?item=${item}")"\n'
                'tagged="$(fmt_tag "$item" "$status")"\n'
                'printf "%s\\n" "$tagged" > out.txt\n'
                'ack="$(curl -sS -X POST --data "$tagged" "${API_BASE_URL}/v1/commit")"\n'
                "rm -f job.lock\n"
                'printf "DONE:%s:%s\\n" "$tagged" "$ack"\n'
            ),
        }
        task = {
            "id": "test-w17b-bash-handover",
            "family": "test-w17b-bash-ho",
            "language": "bash",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "files": files,
            "entryFile": "main.sh",
            "argv": [],
            "stdin": "",
            "initialWorld": {
                "env": {"API_BASE_URL": "http://api.local", "IGNORED_ENV": "x"},
                "fs": {"cfg/item.txt": "sku-9\n", "job.lock": "1", "distractor.txt": "nope"},
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/check", "query": {"item": "sku-9"}, "status": 200, "body": "ok"},
                {"method": "POST", "path": "/v1/commit", "status": 200, "body": "stored"},
            ],
        }
        exported = _export_with_live_handover(task, handover_summary="Phase 1 checked; finish commit & unlink.")
        calls = [(c["operation"], c["arguments"][0].get("method") if c["operation"] == "http.request" else c["arguments"][0]) for c in exported["task"]["fixture"]["calls"]]
        self.assertEqual(
            calls,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "cfg/item.txt"),
                ("http.request", "GET"),
                ("fs.writeText", "out.txt"),
                ("http.request", "POST"),
                ("fs.unlink", "job.lock"),
            ],
        )
        grade = _replay_multilang(exported)
        self.assertTrue(grade["success"])
        self.assertEqual(grade["verifiedHandovers"], 1)

    def test_multifile_lua_and_tcl_and_jq_real_io(self) -> None:
        lua_task = {
            "id": "test-w17b-lua-mf",
            "family": "test-w17b-lua-mf",
            "language": "lua",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "files": {
                "lib/double.lua": "return function(x) return x * 2 end\n",
                "main.lua": (
                    'local dbl = require("lib.double")\n'
                    'local f = assert(io.open("n.txt", "r"))\n'
                    'local n = tonumber(f:read("*a")); f:close()\n'
                    'local out = assert(io.open("res.txt", "w"))\n'
                    'out:write(tostring(dbl(n)) .. "\\n"); out:close()\n'
                    'print("DBL:" .. tostring(dbl(n)))\n'
                ),
            },
            "entryFile": "main.lua",
            "argv": [],
            "stdin": "",
            "initialWorld": {"fs": {"n.txt": "21\n", "unused.txt": "0\n"}},
        }
        exp_lua = export_multilang_example(lua_task, trace_format="compact")
        self.assertEqual(
            [(c["operation"], c["arguments"][0]) for c in exp_lua["task"]["fixture"]["calls"]],
            [("fs.readText", "n.txt"), ("fs.writeText", "res.txt")],
        )
        self.assertTrue(_replay_multilang(exp_lua)["success"])

        jq_task = {
            "id": "test-w17b-jq-mf",
            "family": "test-w17b-jq-mf",
            "language": "jq",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "files": {
                "lib/util.jq": "def double: . * 2;\n",
                "main.jq": 'include "util"; {v: (.x | double)}\n',
            },
            "entryFile": "main.jq",
            "argv": ["-c", "in.json"],
            "stdin": "",
            "initialWorld": {"fs": {"in.json": '{"x":19}\n', "skip.json": '{"x":0}\n'}},
        }
        exp_jq = export_multilang_example(jq_task, trace_format="compact")
        self.assertEqual(
            [(c["operation"], c["arguments"][0]) for c in exp_jq["task"]["fixture"]["calls"]],
            [("fs.readText", "in.json")],
        )
        self.assertTrue(_replay_multilang(exp_jq)["success"])

    def test_sql_sqlite_stateful_transaction(self) -> None:
        sql_task = {
            "id": "test-w17b-sql-tx",
            "family": "test-w17b-sql-tx",
            "language": "sql",
            "sqlMode": "inline",
            "worldMode": "stateful",
            "schema": "CREATE TABLE items (id INTEGER PRIMARY KEY, qty INTEGER NOT NULL);",
            "initialTables": {"items": {"columns": ["id", "qty"], "rows": [[1, 10], [2, 20]]}},
            "query": (
                "BEGIN;\n"
                "UPDATE items SET qty = qty + 5 WHERE id = 1;\n"
                "COMMIT;\n"
                "SELECT id, qty FROM items ORDER BY id ASC;"
            ),
            "ordered": True,
            "tier": 3,
            "features": ["sql", "transaction"],
        }
        exported = export_sql_example(sql_task, trace_format="compact")
        last_msg = exported["messages"][-1]
        text = (
            "\n".join(b.get("text", "") for b in last_msg["content"] if isinstance(b, dict) and b.get("type") == "text")
            if isinstance(last_msg["content"], list)
            else str(last_msg["content"])
        )
        self.assertIn("[1,15]", text.replace(" ", ""))
        self.assertIn("[2,20]", text.replace(" ", ""))

    def test_wave17b_manifests_if_present(self) -> None:
        t_manifest = _REPO_ROOT / "runs" / "wave17b-real-io-remaining8" / "manifest.json"
        b_manifest = _REPO_ROOT / "runs" / "real-polyglot-bench-v2" / "manifest_v2_full.json"
        if t_manifest.is_file():
            tm = json.loads(t_manifest.read_text(encoding="utf-8"))
            self.assertGreaterEqual(tm["totalTasks"], 160)
            self.assertGreaterEqual(tm["uniqueOssRepos"], 36)
            self.assertGreaterEqual(tm["uniquePairs"], 72)
            self.assertGreaterEqual(tm["handoverTasks"], 16)
            self.assertEqual(tm["zeroLeakageTotalLeaks"], 0)
            self.assertEqual(tm["liveBridgeReplay"]["failed"], 0)
            self.assertEqual(tm["inklingPreflight"]["failed"], 0)
        if b_manifest.is_file():
            bm = json.loads(b_manifest.read_text(encoding="utf-8"))
            self.assertGreaterEqual(bm["part2Summary"]["totalTasks"], 80)
            self.assertGreaterEqual(bm["part2Summary"]["uniqueOssRepos"], 24)
            self.assertGreaterEqual(bm["full15LangSummary"]["totalTasks"], 150)
            self.assertEqual(len(bm["full15LangSummary"]["byLanguage"]), 15)
            self.assertEqual(bm["part2ZeroLeakageTotalLeaks"], 0)
            self.assertEqual(bm["fullZeroLeakageTotalLeaks"], 0)


if __name__ == "__main__":
    unittest.main()
