"""Wave 20 unit & integration tests:
1. Semantic HTTP default content-type header matching in both Python and JS (unit + live session).
2. Wave 20A (`wave20a-wave19-spec-to-exec.jsonl`) & Wave 20B (`wave20b-deep-oss-handover.jsonl`)
   manifests, 7-benchmark 0-leakage audits, handoverSegments invariants, and live-bridge replay.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tinker_js.runner import Bridge, expand_handover_sft_examples
from tinker_py.execution import (
    _expected_arguments_match,
    _http_headers_semantically_equal,
    create_python_session,
    prepare_python_task,
)
from wave20_audit_lib import audit_zero_leakage_vs_7_benchmarks, iter_jsonl


WAVE20_DIR = REPO_ROOT / "runs" / "wave20-spec-and-deep-handover"


class SemanticHttpDefaultHeaderTests(unittest.TestCase):
    def test_python_http_headers_semantically_equal(self) -> None:
        # Omitting transport-default content-type on a request with a body PASSES
        self.assertTrue(
            _http_headers_semantically_equal({}, {"content-type": "application/x-www-form-urlencoded"}, has_body=True)
        )
        self.assertTrue(
            _http_headers_semantically_equal({}, {"content-type": "text/plain"}, has_body=True)
        )
        self.assertTrue(
            _http_headers_semantically_equal({}, {"content-type": "text/plain; charset=utf-8"}, has_body=True)
        )
        self.assertTrue(
            _http_headers_semantically_equal(
                {"Authorization": "Bearer b-new"},
                {"authorization": "Bearer b-new", "content-type": "text/plain"},
                has_body=True,
            )
        )
        # Case-insensitive header keys and media type matching PASSES
        self.assertTrue(
            _http_headers_semantically_equal(
                {"Content-Type": "Application/JSON", "X-Region": "us-east", "Accept": "Application/JSON"},
                {"content-type": "application/json; charset=utf-8", "x-region": "us-east", "accept": "application/json"},
                has_body=True,
            )
        )

        # Omitting default content-type when there is NO body MUST FAIL
        self.assertFalse(
            _http_headers_semantically_equal({}, {"content-type": "application/x-www-form-urlencoded"}, has_body=False)
        )
        self.assertFalse(
            _http_headers_semantically_equal({}, {"content-type": "text/plain"}, has_body=False)
        )

        # Omitting explicit non-default content-type (application/json) MUST FAIL even with body
        self.assertFalse(
            _http_headers_semantically_equal({}, {"content-type": "application/json"}, has_body=True)
        )

        # Mismatched content-type media type MUST FAIL
        self.assertFalse(
            _http_headers_semantically_equal(
                {"content-type": "application/json"},
                {"content-type": "text/plain"},
                has_body=True,
            )
        )
        self.assertFalse(
            _http_headers_semantically_equal(
                {"content-type": "text/plain"},
                {"content-type": "application/x-www-form-urlencoded"},
                has_body=True,
            )
        )

        # Missing or mismatched non-default headers (authorization, x-*, accept, cookie) MUST FAIL
        self.assertFalse(
            _http_headers_semantically_equal(
                {},
                {"authorization": "Bearer tok", "content-type": "text/plain"},
                has_body=True,
            )
        )
        self.assertFalse(
            _http_headers_semantically_equal(
                {"authorization": "Bearer wrong"},
                {"authorization": "Bearer tok", "content-type": "text/plain"},
                has_body=True,
            )
        )
        self.assertFalse(
            _http_headers_semantically_equal(
                {"x-api-key": "k1"},
                {"x-api-key": "k1", "cookie": "sid=1"},
                has_body=True,
            )
        )
        # Unexpected extra content-type when expected omits it MUST FAIL
        self.assertFalse(
            _http_headers_semantically_equal(
                {"content-type": "application/json"},
                {},
                has_body=True,
            )
        )

    def test_python_live_session_http_default_content_type_matching(self) -> None:
        base_task = {
            "id": "w20-py-http-ct",
            "family": "w20-py-http-ct",
            "language": "py",
            "source": "def run():\n    return 'ok'\n",
            "entry": "run",
            "args": [],
            "worldMode": "stateful",
            "initialWorld": {},
            "expectedFinalWorld": {},
            "declaredTools": ["http.request"],
            "expectedOutcome": {"kind": "return", "arguments": [], "value": "ok"},
            "fixture": {
                "calls": [{
                    "operation": "http.request",
                    "arguments": [{
                        "method": "POST",
                        "url": "https://api.test/form",
                        "headers": {
                            "authorization": "Bearer s-1",
                            "content-type": "application/x-www-form-urlencoded",
                        },
                        "body": "a=1&b=2",
                    }],
                    "status": "fulfilled",
                    "result": {"status": 200, "url": "https://api.test/form", "headers": {}, "body": "ok"},
                }]
            },
        }
        prepared = prepare_python_task(base_task, trace_format="actions-only")

        # 1. Omitting default content-type while keeping authorization PASSES
        sess_ok = create_python_session(prepared)
        step1 = sess_ok.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "http.request",
                    "arguments": json.dumps({
                        "arguments": [{
                            "method": "POST",
                            "url": "https://api.test/form",
                            "headers": {"Authorization": "Bearer s-1"},
                            "body": "a=1&b=2",
                        }]
                    }),
                },
            }],
        })
        self.assertFalse(step1["done"])
        fin = sess_ok.step('{"type":"complete","kind":"return","arguments":[],"value":"ok"}')
        self.assertTrue(fin["done"])
        self.assertTrue(fin["grade"]["success"])

        # 2. Sending wrong content-type (application/json) FAILS
        sess_bad_ct = create_python_session(prepared)
        bad_ct = sess_bad_ct.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "http.request",
                    "arguments": json.dumps({
                        "arguments": [{
                            "method": "POST",
                            "url": "https://api.test/form",
                            "headers": {"authorization": "Bearer s-1", "content-type": "application/json"},
                            "body": "a=1&b=2",
                        }]
                    }),
                },
            }],
        })
        self.assertTrue(bad_ct["done"])
        self.assertFalse(bad_ct["grade"]["success"])

        # 3. Omitting authorization FAILS
        sess_bad_auth = create_python_session(prepared)
        bad_auth = sess_bad_auth.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "http.request",
                    "arguments": json.dumps({
                        "arguments": [{
                            "method": "POST",
                            "url": "https://api.test/form",
                            "headers": {},
                            "body": "a=1&b=2",
                        }]
                    }),
                },
            }],
        })
        self.assertTrue(bad_auth["done"])
        self.assertFalse(bad_auth["grade"]["success"])

    def test_js_http_headers_semantically_equal_and_live_session(self) -> None:
        js_script = r"""
import assert from 'node:assert/strict';
import {
  httpHeadersSemanticallyEqual,
  prepareTinkerTask,
  createTinkerSession,
} from './src/training/tinker-execution.js';

// Unit cases
assert.equal(httpHeadersSemanticallyEqual({}, {'content-type': 'application/x-www-form-urlencoded'}, true), true);
assert.equal(httpHeadersSemanticallyEqual({}, {'content-type': 'text/plain'}, true), true);
assert.equal(httpHeadersSemanticallyEqual({}, {'content-type': 'text/plain; charset=utf-8'}, true), true);
assert.equal(
  httpHeadersSemanticallyEqual(
    {Authorization: 'Bearer tok1'},
    {authorization: 'Bearer tok1', 'content-type': 'text/plain'},
    true,
  ),
  true,
);
assert.equal(
  httpHeadersSemanticallyEqual(
    {'Content-Type': 'Application/JSON', 'X-Tag': 'v1', Accept: 'Application/JSON'},
    {'content-type': 'application/json; charset=utf-8', 'x-tag': 'v1', accept: 'application/json'},
    true,
  ),
  true,
);

// Strict failure cases
assert.equal(httpHeadersSemanticallyEqual({}, {'content-type': 'application/x-www-form-urlencoded'}, false), false);
assert.equal(httpHeadersSemanticallyEqual({}, {'content-type': 'application/json'}, true), false);
assert.equal(httpHeadersSemanticallyEqual({'content-type': 'application/json'}, {'content-type': 'text/plain'}, true), false);
assert.equal(httpHeadersSemanticallyEqual({}, {authorization: 'Bearer tok1', 'content-type': 'text/plain'}, true), false);
assert.equal(httpHeadersSemanticallyEqual({'x-a': '1'}, {'x-a': '1', cookie: 's=9'}, true), false);
assert.equal(httpHeadersSemanticallyEqual({'content-type': 'application/json'}, {}, true), false);

// Live JS session case
const prepared = await prepareTinkerTask({
  id: 'w20-js-http-ct',
  family: 'w20-js-http-ct',
  executionMode: 'native',
  source: 'async function run(){const r=await host.httpRequest({method:"POST",url:"https://api.test/submit",headers:{"authorization":"Bearer z9","content-type":"application/x-www-form-urlencoded"},body:"k=v"});return r.status;}',
  entry: 'run',
  args: [],
  fixture: {
    calls: [{
      operation: 'http.request',
      arguments: [{
        method: 'POST',
        url: 'https://api.test/submit',
        headers: {authorization: 'Bearer z9', 'content-type': 'application/x-www-form-urlencoded'},
        body: 'k=v',
      }],
      status: 'fulfilled',
      result: {status: 200, body: 'ok'},
    }],
  },
});

const okSess = createTinkerSession(prepared);
const r1 = await okSess.step({
  role: 'assistant',
  content: '',
  tool_calls: [{
    id: 'c1',
    type: 'function',
    function: {
      name: 'http.request',
      arguments: JSON.stringify({
        arguments: [{
          method: 'POST',
          url: 'https://api.test/submit',
          headers: {Authorization: 'Bearer z9'},
          body: 'k=v',
        }],
      }),
    },
  }],
}, 10);
assert.equal(r1.done, false);
const r2 = await okSess.step(JSON.stringify({kind: 'return', value: 200}), 20);
assert.equal(r2.grade.success, true);

const badSess = createTinkerSession(prepared);
const b1 = await badSess.step({
  role: 'assistant',
  content: '',
  tool_calls: [{
    id: 'c1',
    type: 'function',
    function: {
      name: 'http.request',
      arguments: JSON.stringify({
        arguments: [{
          method: 'POST',
          url: 'https://api.test/submit',
          headers: {authorization: 'Bearer z9', 'content-type': 'application/json'},
          body: 'k=v',
        }],
      }),
    },
  }],
}, 10);
assert.equal(b1.done, true);
assert.equal(b1.grade.success, false);
console.log('JS_HTTP_OK');
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js_script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Node failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertIn("JS_HTTP_OK", proc.stdout)


def _replay_row_via_bridge(bridge: Bridge, row: dict) -> dict:
    started = bridge.request("start", task=row["task"])
    sid = started["sessionId"]
    grade = {}
    try:
        for msg in row["messages"]:
            if msg.get("role") != "assistant":
                continue
            action = {
                "role": "assistant",
                "content": msg.get("content", ""),
                **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {}),
            }
            resp = bridge.request("step", sessionId=sid, action=action, generatedTokens=0)
            if resp.get("done"):
                grade = resp.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
                break
        if not grade:
            grade = bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
        return grade
    finally:
        bridge.request("close", sessionId=sid)


class Wave20DatasetAndReplayTests(unittest.TestCase):
    def test_wave20a_manifest_zero_leakage_and_live_replay(self) -> None:
        manifest_path = WAVE20_DIR / "wave20a-manifest.json"
        audit_path = WAVE20_DIR / "wave20a-audit.json"
        jsonl_path = WAVE20_DIR / "wave20a-wave19-spec-to-exec.jsonl"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        self.assertTrue(audit_path.is_file(), f"Missing {audit_path}")
        self.assertTrue(jsonl_path.is_file(), f"Missing {jsonl_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        rows = iter_jsonl(jsonl_path)

        self.assertTrue(manifest["audit_passed"])
        self.assertTrue(audit["passed"])
        self.assertEqual(len(rows), 258)
        self.assertEqual(manifest["summary"]["unique_oss_repos"], 62)
        self.assertEqual(manifest["replay_verification_rate"], 1.0)
        self.assertEqual(manifest["preflight_65k"]["passed_rows"], len(rows))
        self.assertLessEqual(manifest["preflight_65k"]["max_total_tokens"], 65536)

        # Fresh 0-leakage check against all 7 frozen benchmarks
        leak = audit_zero_leakage_vs_7_benchmarks(rows)
        self.assertTrue(leak["passed"], msg=f"Wave 20A leakage failure: {leak}")
        self.assertEqual(leak["benchmarks_checked"], 7)

        # Live-bridge replay samples (1 stateful polyglot + 1 WASM)
        stateful_sample = next(r for r in rows if (r.get("task") or {}).get("worldMode") == "stateful")
        wasm_sample = next(r for r in rows if r.get("language") == "wasm")
        bridge = Bridge(REPO_ROOT, timeout=35.0)
        try:
            for sample in (stateful_sample, wasm_sample):
                grade = _replay_row_via_bridge(bridge, sample)
                self.assertTrue(grade.get("success"), msg=f"Replay failed for {sample['id']}: {grade}")
        finally:
            bridge.close()

    def test_wave20b_manifest_handover_zero_leakage_and_live_replay(self) -> None:
        manifest_path = WAVE20_DIR / "wave20b-manifest.json"
        audit_path = WAVE20_DIR / "wave20b-audit.json"
        jsonl_path = WAVE20_DIR / "wave20b-deep-oss-handover.jsonl"
        self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
        self.assertTrue(audit_path.is_file(), f"Missing {audit_path}")
        self.assertTrue(jsonl_path.is_file(), f"Missing {jsonl_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        rows = iter_jsonl(jsonl_path)

        self.assertTrue(manifest["audit_passed"])
        self.assertTrue(audit["passed"])
        self.assertGreaterEqual(len(rows), 80)
        self.assertGreaterEqual(manifest["js_ts_rows"], 40)
        self.assertGreaterEqual(manifest["python_rows"], 40)
        self.assertGreaterEqual(manifest["unique_oss_repos"], 20)
        self.assertGreaterEqual(manifest["divergent_causal_pairs"], 40)
        self.assertGreaterEqual(manifest["handover_rows"], 40)
        self.assertGreaterEqual(manifest["handover_rate"], 0.5)
        self.assertGreaterEqual(manifest["min_files"], 15)
        self.assertLessEqual(manifest["max_files"], 60)
        self.assertGreaterEqual(manifest["min_codebase_bytes"], 40_000)
        self.assertLessEqual(manifest["max_codebase_bytes"], 180_000)
        self.assertEqual(manifest["replay_verification_rate"], 1.0)
        self.assertEqual(manifest["preflight_65k"]["passed_rows"], len(rows))
        self.assertLessEqual(manifest["preflight_65k"]["max_segment_tokens"], 65536)

        # Verify handoverSegments + expand_handover_sft_examples merged single user msg + harness tally
        ho_rows = [r for r in rows if (r.get("task") or {}).get("enableHandover")]
        self.assertEqual(len(ho_rows), manifest["handover_rows"])
        for r in ho_rows[:10]:
            segs = (r.get("metadata") or {}).get("handoverSegments")
            self.assertIsInstance(segs, dict)
            self.assertIn("segment0", segs)
            self.assertIn("segment1", segs)
            expanded = expand_handover_sft_examples(r)
            self.assertGreaterEqual(len(expanded), 2)
            seg1_users = [m for m in expanded[1]["messages"] if m.get("role") == "user"]
            self.assertEqual(len(seg1_users), 1)
            self.assertIn("Completed runtime summary (harness-verified):", seg1_users[0]["content"])

        # Fresh 0-leakage check against all 7 frozen benchmarks
        leak = audit_zero_leakage_vs_7_benchmarks(rows)
        self.assertTrue(leak["passed"], msg=f"Wave 20B leakage failure: {leak}")
        self.assertEqual(leak["benchmarks_checked"], 7)

        # Live-bridge replay samples (1 JS/TS handover, 1 Python handover, 1 full-window)
        js_ho = next(r for r in rows if r["language"] in ("js", "ts") and r["task"].get("enableHandover"))
        py_ho = next(r for r in rows if r["language"] == "py" and r["task"].get("enableHandover"))
        full_win = next(r for r in rows if not r["task"].get("enableHandover"))
        bridge = Bridge(REPO_ROOT, timeout=35.0)
        try:
            for sample in (js_ho, py_ho, full_win):
                grade = _replay_row_via_bridge(bridge, sample)
                self.assertTrue(grade.get("success"), msg=f"Replay failed for {sample['id']}: {grade}")
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
