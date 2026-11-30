"""Comprehensive unit and integration tests for Wave 9B Multi-Language
Native Execution Environments & Succinct Semantic Tracers (Java, Rust, C).
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = str(REPO_ROOT / "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket
from tinker_js.runner import Bridge
from tinker_multilang.execution import (
    TINKER_MULTILANG_EXECUTION_SCHEMA,
    audit_multilang_conversation,
    audit_multilang_supervision,
    create_multilang_session,
    export_multilang_example,
    prepare_multilang_task,
)


def _extract_completion(messages: list[dict]) -> dict:
    last = messages[-1]
    content = last["content"]
    if isinstance(content, list):
        text = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    else:
        text = content
    start = text.index("{")
    end = text.rindex("}") + 1
    return json.loads(text[start:end])


def _extract_thinking(messages: list[dict]) -> list[str]:
    out: list[str] = []
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "thinking":
                    out.append(part.get("thinking", ""))
    return out


class JavaExecutionTests(unittest.TestCase):
    def test_java_pure_mutation_and_trace_parity(self) -> None:
        task = {
            "id": "java-test-mutate-0",
            "family": "java-test-mutate",
            "language": "java",
            "entry": "Solution.run",
            "source": """public class Solution {
    public static int run(int[] nums, int factor) {
        int sum = 0;
        for (int i = 0; i < nums.length; i++) {
            if (nums[i] % 2 == 0) {
                nums[i] = nums[i] * factor;
            } else {
                nums[i] = nums[i] + 1;
            }
            sum += nums[i];
        }
        return sum;
    }
}
""",
            "args": [[2, 3, 4], 5],
        }
        exported = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        self.assertEqual(exported["schema"], TINKER_MULTILANG_EXECUTION_SCHEMA)
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        comp = _extract_completion(exported["messages"])
        self.assertEqual(comp["kind"], "return")
        self.assertEqual(comp["arguments"], [[10, 4, 20], 5])
        self.assertEqual(comp["value"], 34)
        thoughts = "\n".join(_extract_thinking(exported["messages"]))
        self.assertIn("call Solution.run", thoughts)
        self.assertIn("loop for", thoughts)
        self.assertNotIn("__TinkerTrace", thoughts)

    def test_java_exception_and_finally_override(self) -> None:
        task = {
            "id": "java-test-finally-0",
            "family": "java-test-finally",
            "language": "java",
            "entry": "Solution.run",
            "source": """public class Solution {
    public static int run(int x) {
        int acc = 0;
        try {
            if (x < 0) {
                throw new IllegalArgumentException("neg");
            }
            acc = x * 2;
            return acc;
        } catch (IllegalArgumentException e) {
            acc = -10;
            throw new IllegalStateException("wrapped:" + e.getMessage());
        } finally {
            if (acc == -10) {
                return 99;
            }
        }
    }
}
""",
            "args": [-3],
        }
        exported = export_multilang_example(task)
        comp = _extract_completion(exported["messages"])
        self.assertEqual(comp["kind"], "return")
        self.assertEqual(comp["value"], 99)
        thoughts = "\n".join(_extract_thinking(exported["messages"]))
        self.assertIn("catch IllegalArgumentException: neg", thoughts)
        self.assertIn("enter finally", thoughts)

    def test_java_multifile_package_code_load(self) -> None:
        task = {
            "id": "java-test-mf-0",
            "family": "java-test-mf",
            "language": "java",
            "entry": "Solution.run",
            "entryFile": "app/Solution.java",
            "files": {
                "app/Solution.java": """package app;

public class Solution {
    public static int run(int n) {
        int acc = 0;
        for (int i = 1; i <= n; i++) {
            acc += MathHelper.score(i);
        }
        return acc;
    }
}
""",
                "app/MathHelper.java": """package app;

public class MathHelper {
    public static int score(int v) {
        if (v % 2 == 0) {
            return v * 3;
        }
        return v + 1;
    }
}
""",
            },
            "args": [4],
        }
        exported = export_multilang_example(task)
        self.assertTrue(exported["metadata"]["multifile"])
        self.assertEqual(exported["metadata"]["codeLoadCalls"], 1)
        comp = _extract_completion(exported["messages"])
        # 1->2, 2->6, 3->4, 4->12 => 24
        self.assertEqual(comp["value"], 24)

    def test_java_cli_mode(self) -> None:
        task = {
            "id": "java-test-cli-0",
            "family": "java-test-cli",
            "language": "java",
            "executionKind": "cli",
            "entry": "main",
            "source": """import java.io.*;

public class Main {
    public static void main(String[] args) throws Exception {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in));
        String line = br.readLine();
        if (args.length == 0) {
            System.err.println("missing mode");
            System.exit(2);
        }
        if ("upper".equals(args[0])) {
            System.out.println(line.toUpperCase());
        } else {
            System.out.println(line.toLowerCase());
        }
    }
}
""",
            "argv": ["upper"],
            "stdin": "Hello Java\n",
        }
        exported = export_multilang_example(task)
        comp = _extract_completion(exported["messages"])
        self.assertEqual(comp["kind"], "cli")
        self.assertEqual(comp["exitCode"], 0)
        self.assertEqual(comp["stdout"], "HELLO JAVA\n")
        self.assertEqual(comp["stderr"], "")

    def test_java_stateful_host_io_and_batched_reads(self) -> None:
        task = {
            "id": "java-test-io-0",
            "family": "java-test-io",
            "language": "java",
            "entry": "Solution.run",
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {
                "env": {"REGION": "eu"},
                "fs": {"/cfg/rate.txt": "15"},
                "kv": {"tier": "gold"},
            },
            "source": """public class Solution {
    public static String run(int base) {
        String region = Host.envGet("REGION");
        String rateStr = Host.fsReadText("/cfg/rate.txt");
        String tier = Host.kvGet("tier");
        int rate = Integer.parseInt(rateStr.trim());
        int total = base + rate + ("gold".equals(tier) ? 5 : 0);
        String out = region + ":" + total;
        Host.kvSet("last", out);
        Host.fsWriteText("/out/result.txt", out);
        return out;
    }
}
""",
            "args": [100],
        }
        exported = export_multilang_example(task)
        comp = _extract_completion(exported["messages"])
        self.assertEqual(comp["value"], "eu:120")
        # Verify the 3 independent reads were batched into one parallel tool_calls turn
        assistant_tool_turns = [
            m for m in exported["messages"] if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list)
        ]
        self.assertEqual(len(assistant_tool_turns[0]["tool_calls"]), 3)
        self.assertEqual(exported["task"]["expectedFinalWorld"]["kv"]["last"], "eu:120")
        self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["/out/result.txt"], "eu:120")


class RustExecutionTests(unittest.TestCase):
    def test_rust_enum_match_result_and_mut_vec(self) -> None:
        task = {
            "id": "rust-test-enum-0",
            "family": "rust-test-enum",
            "language": "rust",
            "entry": "run",
            "source": """enum Op {
    Add(i64),
    Mul(i64),
}

fn apply_op(acc: i64, op: Op) -> Result<i64, String> {
    match op {
        Op::Add(v) => {
            acc.checked_add(v).ok_or_else(|| "overflow".to_string())
        }
        Op::Mul(v) => {
            acc.checked_mul(v).ok_or_else(|| "overflow".to_string())
        }
    }
}

pub fn run(items: &mut Vec<i64>, scale: i64) -> Result<i64, String> {
    let mut total: i64 = 0;
    for x in items.iter_mut() {
        if *x > 0 {
            *x = apply_op(*x, Op::Mul(scale))?;
        } else {
            *x = apply_op(*x, Op::Add(10))?;
        }
        total = apply_op(total, Op::Add(*x))?;
    }
    Ok(total)
}
""",
            "args": [[2, -3, 4], 3],
        }
        exported = export_multilang_example(task)
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        comp = _extract_completion(exported["messages"])
        # 2*3=6, -3+10=7, 4*3=12 => total=25
        self.assertEqual(comp["kind"], "return")
        self.assertEqual(comp["arguments"], [[6, 7, 12], 3])
        self.assertEqual(comp["value"], {"ok": 25})
        thoughts = "\n".join(_extract_thinking(exported["messages"]))
        self.assertIn("call run", thoughts)
        self.assertIn("match Op::Mul(v)", thoughts)

    def test_rust_panic_capture(self) -> None:
        task = {
            "id": "rust-test-panic-0",
            "family": "rust-test-panic",
            "language": "rust",
            "entry": "run",
            "source": """pub fn run(xs: Vec<i32>, idx: usize) -> i32 {
    if idx >= xs.len() {
        panic!("index out of range");
    }
    xs[idx]
}
""",
            "args": [[10, 20], 5],
        }
        exported = export_multilang_example(task)
        comp = _extract_completion(exported["messages"])
        self.assertEqual(comp["kind"], "throw")
        self.assertEqual(comp["value"]["name"], "Panic")
        self.assertIn("index out of range", comp["value"]["message"])

    def test_rust_multifile_mod_and_cli_and_host_io(self) -> None:
        mf_task = {
            "id": "rust-test-mf-0",
            "family": "rust-test-mf",
            "language": "rust",
            "entry": "run",
            "entryFile": "main.rs",
            "files": {
                "main.rs": """mod calc;

pub fn run(a: i64, b: i64) -> i64 {
    calc::combine(a, b)
}
""",
                "calc.rs": """pub fn combine(x: i64, y: i64) -> i64 {
    if x > y {
        x - y
    } else {
        x + y * 2
    }
}
""",
            },
            "args": [3, 5],
        }
        exported = export_multilang_example(mf_task)
        self.assertEqual(_extract_completion(exported["messages"])["value"], 13)
        self.assertEqual(exported["metadata"]["codeLoadCalls"], 1)

        cli_io_task = {
            "id": "rust-test-cli-io-0",
            "family": "rust-test-cli-io",
            "language": "rust",
            "executionKind": "cli",
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {
                "env": {"APP_MODE": "strict"},
                "fs": {"/in/data.txt": "alpha"},
                "kv": {"ver": "2"},
            },
            "source": """fn main() {
    let mode = host::env_get("APP_MODE").unwrap_or_default();
    let data = host::fs_read_text("/in/data.txt").unwrap();
    let ver = host::kv_get("ver").unwrap_or_default();
    let out = format!("{}:{}:{}", mode, data, ver);
    host::kv_set("seen", &out).unwrap();
    println!("{}", out);
}
""",
            "argv": [],
            "stdin": "",
        }
        exp_io = export_multilang_example(cli_io_task)
        comp = _extract_completion(exp_io["messages"])
        self.assertEqual(comp["kind"], "cli")
        self.assertEqual(comp["exitCode"], 0)
        self.assertEqual(comp["stdout"], "strict:alpha:2\n")
        self.assertEqual(exp_io["task"]["expectedFinalWorld"]["kv"]["seen"], "strict:alpha:2")


class CExecutionTests(unittest.TestCase):
    def test_c_pointers_mutation_bitwise_and_trace_parity(self) -> None:
        task = {
            "id": "c-test-ptr-0",
            "family": "c-test-ptr",
            "language": "c",
            "entry": "run",
            "source": """#include <stdint.h>

int32_t run(int32_t *arr, int32_t n) {
    int32_t acc = 0;
    for (int32_t i = 0; i < n; i++) {
        if ((arr[i] & 1) == 0) {
            arr[i] = arr[i] >> 1;
        } else {
            arr[i] = (arr[i] << 1) | 1;
        }
        acc += arr[i];
    }
    return acc;
}
""",
            "args": [[4, 5, 8], 3],
        }
        exported = export_multilang_example(task)
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        comp = _extract_completion(exported["messages"])
        # 4->2, 5->11, 8->4 => sum=17
        self.assertEqual(comp["kind"], "return")
        self.assertEqual(comp["arguments"], [[2, 11, 4], 3])
        self.assertEqual(comp["value"], 17)
        thoughts = "\n".join(_extract_thinking(exported["messages"]))
        self.assertIn("call run", thoughts)
        self.assertIn("loop for", thoughts)

    def test_c_multifile_header_and_cli_and_host_io(self) -> None:
        mf_task = {
            "id": "c-test-mf-0",
            "family": "c-test-mf",
            "language": "c",
            "entry": "run",
            "entryFile": "main.c",
            "files": {
                "main.c": """#include <stdint.h>
#include "crc.h"

uint32_t run(const uint8_t *buf, int32_t len) {
    return crc_simple(buf, len);
}
""",
                "crc.h": """#ifndef CRC_H
#define CRC_H
#include <stdint.h>
uint32_t crc_simple(const uint8_t *buf, int32_t len);
#endif
""",
                "crc.c": """#include "crc.h"

uint32_t crc_simple(const uint8_t *buf, int32_t len) {
    uint32_t h = 0x5AU;
    for (int32_t i = 0; i < len; i++) {
        h = ((h << 3) ^ (h >> 5) ^ (uint32_t)buf[i]) & 0xFFFFU;
    }
    return h;
}
""",
            },
            "args": [[1, 2, 3, 4], 4],
        }
        exported = export_multilang_example(mf_task)
        self.assertEqual(exported["metadata"]["codeLoadCalls"], 1)
        self.assertEqual(_extract_completion(exported["messages"])["kind"], "return")

        cli_io_task = {
            "id": "c-test-cli-io-0",
            "family": "c-test-cli-io",
            "language": "c",
            "executionKind": "cli",
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {
                "env": {"TAG": "v9"},
                "fs": {"/etc/name": "core"},
                "kv": {"count": "7"},
            },
            "source": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "host.h"

int main(int argc, char **argv) {
    char tag[64], name[64], cnt[64], body[128];
    host_env_get("TAG", tag, sizeof(tag));
    host_fs_read_text("/etc/name", name, sizeof(name));
    host_kv_get("count", cnt, sizeof(cnt));
    int code = host_http_request("GET", "https://api.local/ping", NULL, body, sizeof(body));
    int n = atoi(cnt) + (argc > 1 ? atoi(argv[1]) : 0);
    char out[256];
    snprintf(out, sizeof(out), "%s-%s-%d-%d-%s", tag, name, n, code, body);
    host_kv_set("summary", out);
    printf("%s\\n", out);
    return 0;
}
""",
            "fixture": {
                "calls": [
                    {
                        "operation": "http.request",
                        "arguments": [{"method": "GET", "url": "https://api.local/ping"}],
                        "status": "fulfilled",
                        "result": {"status": 200, "url": "https://api.local/ping", "headers": {}, "body": "ok"},
                    }
                ]
            },
            "argv": ["3"],
            "stdin": "",
        }
        exp_io = export_multilang_example(cli_io_task)
        comp = _extract_completion(exp_io["messages"])
        self.assertEqual(comp["stdout"], "v9-core-10-200-ok\n")
        self.assertEqual(exp_io["task"]["expectedFinalWorld"]["kv"]["summary"], "v9-core-10-200-ok")


class CommutativeEpochAndBridgeIntegrationTests(unittest.TestCase):
    def test_commutative_read_epoch_reordering_and_barrier(self) -> None:
        task = {
            "id": "java-test-epoch-0",
            "family": "java-test-epoch",
            "language": "java",
            "entry": "Solution.run",
            "source": """public class Solution {
    public static String run() {
        String a = Host.envGet("A");
        String b = Host.envGet("B");
        Host.kvSet("res", a + b);
        return a + b;
    }
}
""",
            "args": [],
            "fixture": {
                "calls": [
                    {"operation": "env.get", "arguments": ["A"], "status": "fulfilled", "result": "x"},
                    {"operation": "env.get", "arguments": ["B"], "status": "fulfilled", "result": "y"},
                    {"operation": "kv.set", "arguments": ["res", "xy"], "status": "fulfilled", "result": None},
                ]
            },
        }
        prepared = prepare_multilang_task(task, trace_format="actions-only")

        # Reordered pure reads B then A in same epoch should PASS
        sess = create_multilang_session(prepared)
        r1 = sess.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "env.get", "arguments": '{"arguments":["B"]}'}},
                {"id": "c2", "type": "function", "function": {"name": "env.get", "arguments": '{"arguments":["A"]}'}},
            ],
        })
        self.assertFalse(r1["done"])
        self.assertEqual(len(r1["messages"]), 2)
        r2 = sess.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "kv.set", "arguments": '{"arguments":["res","xy"]}'}},
            ],
        })
        self.assertFalse(r2["done"])
        r3 = sess.step('```json\n{"type":"complete","kind":"return","arguments":[],"value":"xy"}\n```')
        self.assertTrue(r3["done"])
        self.assertTrue(r3["grade"]["success"])
        sess.close()

        # Calling barrier kv.set BEFORE consuming reads must FAIL
        sess2 = create_multilang_session(prepared)
        bad = sess2.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "kv.set", "arguments": '{"arguments":["res","xy"]}'}},
            ],
        })
        self.assertTrue(bad["done"])
        self.assertFalse(bad["grade"]["success"])
        sess2.close()

    def test_live_bridge_roundtrip_and_runner_metrics(self) -> None:
        # Metrics bucket checks
        self.assertIn("java", EVAL_BUCKETS)
        self.assertIn("rust", EVAL_BUCKETS)
        self.assertIn("c", EVAL_BUCKETS)
        self.assertEqual(task_eval_bucket({"id": "java-foo-0", "language": "java"}), "java")
        self.assertEqual(task_eval_bucket({"id": "rust-foo-0", "language": "rust"}), "rust")
        self.assertEqual(task_eval_bucket({"id": "c-foo-0", "language": "c"}), "c")
        self.assertEqual(task_eval_bucket({"id": "java-mf-0", "language": "java", "files": {"a.java": "x"}}), "java")
        # Runner routing checks
        for lang in ("py", "sql", "java", "rust", "c"):
            self.assertTrue(Bridge._is_py_task({"language": lang}))
        self.assertFalse(Bridge._is_py_task({"language": "js"}))
        self.assertFalse(Bridge._is_py_task({"language": "ts"}))

        # Live JSONL subprocess bridge roundtrip via tools/tinker-execution-py.py
        proc = subprocess.Popen(
            [sys.executable, str(REPO_ROOT / "tools" / "tinker-execution-py.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        seq = 0

        def call_bridge(op: str, **payload: object) -> dict:
            nonlocal seq
            seq += 1
            proc.stdin.write(json.dumps({"id": seq, "op": op, **payload}) + "\n")
            proc.stdin.flush()
            resp = json.loads(proc.stdout.readline())
            self.assertTrue(resp["ok"], f"Bridge op {op} failed: {resp}")
            return resp["result"]

        try:
            h = call_bridge("health", language="rust")
            self.assertEqual(h["schema"], TINKER_MULTILANG_EXECUTION_SCHEMA)
            c_task = {
                "id": "c-bridge-0",
                "family": "c-bridge",
                "language": "c",
                "entry": "run",
                "source": "int run(int a, int b) { if (a > b) { return a - b; } return a + b; }\n",
                "args": [7, 2],
            }
            exp = call_bridge("export", task=c_task, traceFormat="compact", reasoningChannel="thinking")
            self.assertEqual(exp["schema"], TINKER_MULTILANG_EXECUTION_SCHEMA)
            st = call_bridge("start", task=exp["task"])
            sid = st["sessionId"]
            # Replay teacher assistant messages from exported conversation
            init_len = len(st["messages"])
            for msg in exp["messages"][init_len:]:
                if msg.get("role") == "assistant":
                    res = call_bridge("step", sessionId=sid, action=msg)
                    if res["done"]:
                        self.assertTrue(res["grade"]["success"])
            gr = call_bridge("grade", sessionId=sid)
            self.assertTrue(gr["success"])
            call_bridge("close", sessionId=sid)
            aud = call_bridge("audit", tasks=[exp], options={"formats": ["compact", "actions-only"]})
            self.assertTrue(aud["valid"])
            self.assertTrue(aud["allReplayed"])
        finally:
            if proc.stdin:
                proc.stdin.close()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
