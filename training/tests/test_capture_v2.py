"""Live end-to-end unit & integration tests for `training/tinker_multilang/capture_v2.py`.

Exercises all 12 host effect families in `UnifiedHostV2Router`, real OS capture
under `strace -f -y` + `LD_PRELOAD=tinker_det_shim.so` on unmodified Python and
compiled C programs, paired happy+chaos counterfactual capture, recursive
`proc.exec` subagent dispatch, and `grade_v2_episode` Causal-DAG + semantic
world-state grading.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from tinker_multilang.capture_v2 import (
    CaptureV2Result,
    UnifiedHostV2Router,
    capture_happy_and_chaos_pair,
    capture_unmodified_program,
    grade_v2_episode,
)
from tinker_multilang.effects_v2 import FaultInjector


def _pid_running(pid: int) -> bool:
    """True if ``pid`` exists and is not a zombie.

    A killed process whose parent also died is reparented to PID 1; in containers PID 1
    often never reaps, so the corpse stays visible to ``kill(pid, 0)`` although it is dead.
    """
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False
    except OSError:
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class TestUnifiedHostV2RouterAll12Families(unittest.TestCase):
    """Exercise all 12 host effect families, FaultInjector, and grade_v2_episode."""

    def test_episode_rejects_absent_observations(self) -> None:
        expected = {
            "expected_effects": [{"operation": "fs.readText", "arguments": ["input.txt"]}],
            "expected_world": {"fs": {"input.txt": "data"}},
            "expected_cli": {"exitCode": 0, "stdout": "data"},
        }
        grade = grade_v2_episode(expected)
        self.assertFalse(grade["passed"])
        self.assertEqual(grade["score"], 0.0)
        self.assertEqual(grade["checks"], {"effects": False, "world": False, "cli": False})
        self.assertFalse(grade_v2_episode({})["passed"])
        empty_world = {"expected_world": {"fs": {}}}
        self.assertFalse(grade_v2_episode(empty_world, actual_world={})["passed"])
        self.assertTrue(grade_v2_episode(empty_world, actual_world={"fs": {}})["passed"])
        self.assertFalse(grade_v2_episode({"expected_cli": {"stdout": ""}}, actual_cli={})["passed"])
        self.assertTrue(grade_v2_episode(
            expected, actual_world=expected["expected_world"], check_effects=False, check_cli=False,
        )["passed"])

    def test_all_12_effect_families_and_semantic_snapshot(self) -> None:
        raw_blob = b"\x89PNG\r\n\x1a\n\x00\x01\x02\x03\xff\xfe"
        raw_blob_b64 = base64.b64encode(raw_blob).decode("ascii")

        def fs_backend(req: dict, db) -> dict:
            if req["path"] == "/api/submit":
                return {"status": 200, "headers": {"Content-Type": "application/json"}, "body": {"saved": True}}
            return {"status": 404, "headers": {}, "body": {"error": "not_found"}}

        with UnifiedHostV2Router(
            initial_files={"seed.txt": "hello world\n"},
            initial_env={"APP_MODE": "prod", "REGION": "eu-west-1"},
            initial_db={
                "schema_sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL, qty INTEGER NOT NULL);",
                "seed_sql": "INSERT INTO items (id, name, qty) VALUES (1, 'widget', 5);",
            },
            http_routes={
                ("GET", "https://api.example.test/start"): {
                    "status": 302,
                    "headers": {
                        "Location": "https://api.example.test/final",
                        "Set-Cookie": "sid=abc123; Path=/; HttpOnly",
                    },
                    "body": "",
                },
                ("GET", "https://api.example.test/final"): lambda req: {
                    "status": 200,
                    "headers": {"Content-Type": "application/json"},
                    "body": json.dumps({"cookie": req["headers"].get("Cookie", ""), "ok": True}),
                },
            },
            dns_records={"api.example.test": {"A": ["93.184.216.34"]}},
            tcp_config={
                "protocol": "line",
                "exchanges": [{"expect": "PING\n", "send": "PONG\n", "close_after": True}],
            },
            sse_streams={"https://stream.test/events": "id: 1\nevent: tick\ndata: {\"n\":1}\n\n"},
            ws_streams={"wss://ws.test/chat": ["welcome"]},
            ws_handlers={"wss://ws.test/chat": lambda msg: f"echo:{msg}"},
            initial_epoch_ms=1_700_000_000_000,
            rng_seed="router-12-seed",
            dom_html='<html><body><div id="status">idle</div><button id="go">Go</button></body></html>',
            initial_local_storage={"theme": "dark"},
            full_stack_backend=fs_backend,
        ) as router:
            # 1. Text & Binary FS
            r_seed = router.dispatch("fs.readText", {"path": "seed.txt"})
            self.assertEqual(r_seed["content"], "hello world\n")
            router.dispatch("fs.mkdir", {"path": "out"})
            router.dispatch("fs.writeText", {"path": "out/note.txt", "content": "draft"})
            self.assertTrue(router.dispatch("fs.exists", {"path": "out/note.txt"})["exists"])
            self.assertIn("note.txt", router.dispatch("fs.list", {"path": "out"})["entries"])
            wb = router.dispatch("fs.writeBytes", {"path": "out/img.bin", "base64": raw_blob_b64})
            self.assertEqual(wb["byteLength"], len(raw_blob))
            rb = router.dispatch("fs.readBytes", {"path": "out/img.bin"})
            self.assertEqual(rb["sha256"], hashlib.sha256(raw_blob).hexdigest())

            # 2. POSIX Extended FS
            st = router.dispatch("fs.stat", {"path": "out/note.txt"})
            self.assertTrue(st["exists"])
            self.assertEqual(st["size"], 5)
            ch = router.dispatch("fs.chmod", {"path": "out/note.txt", "modeOctal": "0640"})
            self.assertEqual(ch["modeOctal"], "0640")
            router.dispatch("fs.rename", {"src": "out/note.txt", "dst": "out/final.txt"})
            router.dispatch("fs.symlink", {"target": "final.txt", "linkPath": "out/latest.link"})
            lk = router.dispatch("fs.lock", {"path": "out/app.lock", "mode": "exclusive"})
            self.assertTrue(lk["acquired"])
            ul = router.dispatch("fs.unlock", {"handleId": lk["handleId"]})
            self.assertTrue(ul["ok"])
            router.dispatch("fs.unlink", {"path": "out/app.lock"})

            # 3. Environment
            ev = router.dispatch("env.get", {"key": "APP_MODE"})
            self.assertEqual(ev, {"exists": True, "value": "prod"})

            # 4. HTTP, DNS & TLS
            dns = router.dispatch("net.resolve", {"host": "api.example.test", "recordType": "A"})
            self.assertEqual(dns["records"], ["93.184.216.34"])
            ext_http = router.dispatch(
                "http.requestExt",
                {"method": "GET", "url": "https://api.example.test/start", "cookieJarId": "jar1"},
            )
            self.assertEqual(ext_http["status"], 200)
            self.assertIn("sid=abc123", json.loads(ext_http["body"])["cookie"])
            std_http = router.dispatch("http.request", {"method": "POST", "url": "http://app.local/api/submit", "body": "{}"})
            self.assertEqual(std_http["status"], 200)

            # 5. Raw TCP Sockets
            conn = router.dispatch("net.connect", {})
            router.dispatch("net.write", {"connId": conn["connId"], "data": "PING\n"})
            tcp_resp = router.dispatch("net.read", {"connId": conn["connId"], "delimiter": "\n"})
            self.assertEqual(tcp_resp["data"], "PONG\n")
            router.dispatch("net.close", {"connId": conn["connId"]})

            # 6. Streaming / SSE / WS
            sse = router.dispatch("stream.open", {"kind": "http_sse", "target": "https://stream.test/events"})
            ev1 = router.dispatch("stream.readChunk", {"streamId": sse["streamId"]})
            self.assertEqual(ev1["eventType"], "tick")
            self.assertEqual(json.loads(ev1["data"]), {"n": 1})
            router.dispatch("stream.close", {"streamId": sse["streamId"]})

            ws = router.dispatch("stream.open", {"kind": "ws", "target": "wss://ws.test/chat"})
            self.assertEqual(router.dispatch("stream.readChunk", {"streamId": ws["streamId"]})["data"], "welcome")
            router.dispatch("stream.writeChunk", {"streamId": ws["streamId"], "data": "hi"})
            self.assertEqual(router.dispatch("stream.readChunk", {"streamId": ws["streamId"]})["data"], "echo:hi")
            router.dispatch("stream.close", {"streamId": ws["streamId"]})

            # 7. Stateful SQLite DB
            ins = router.dispatch("db.exec", {"sql": "INSERT INTO items (id, name, qty) VALUES (?, ?, ?);", "params": [2, "gadget", 9]})
            self.assertEqual(ins["changes"], 1)
            q = router.dispatch("db.query", {"sql": "SELECT name, qty FROM items ORDER BY id;"})
            self.assertEqual(q["rows"], [["widget", 5], ["gadget", 9]])

            # 8. Subprocess (host mode)
            p_res = router.dispatch("proc.exec", {"cmd": sys.executable, "argv": ["-c", "print('sub-ok')"]})
            self.assertEqual(p_res["exitCode"], 0)
            self.assertEqual(p_res["stdout"], "sub-ok\n")
            self.assertEqual(p_res["handledBy"], "host")

            # 9 & 10. Deterministic Time/RNG + Signals/Deadlines (synchronized clock!)
            t0 = router.dispatch("time.now", {})
            self.assertEqual(t0["epochMs"], 1_700_000_000_000)
            router.dispatch("proc.onSignal", {"signals": ["SIGTERM"]})
            router.signal_deadline.schedule_signal("SIGTERM", at_ms=1_700_000_000_500)
            router.dispatch("ctx.deadline", {"id": "req1", "timeoutMs": 1000})
            self.assertFalse(router.dispatch("ctx.check", {"id": "req1"})["cancelled"])
            router.dispatch("time.sleep", {"ms": 600})
            sig = router.dispatch("proc.pollSignal", {})
            self.assertEqual(sig["signal"], "SIGTERM")
            router.dispatch("ctx.cancel", {"id": "req1", "reason": "graceful_shutdown"})
            self.assertTrue(router.dispatch("ctx.check", {"id": "req1"})["cancelled"])
            rnd = router.dispatch("rand.bytes", {"n": 16, "encoding": "hex"})
            self.assertEqual(len(rnd["data"]), 32)

            # 11. Message Queue
            pub = router.dispatch("mq.publish", {"topic": "jobs", "body": {"jobId": 42}, "dedupKey": "k42"})
            self.assertTrue(pub["messageId"].startswith("msg_"))
            recvd = router.dispatch("mq.recv", {"topic": "jobs", "maxMessages": 1})
            self.assertEqual(len(recvd["messages"]), 1)
            rcpt = recvd["messages"][0]["receiptHandle"]
            self.assertTrue(router.dispatch("mq.ack", {"receiptHandle": rcpt})["ok"])

            # 12. Full-Stack DOM + localStorage
            self.assertEqual(router.dispatch("dom.getText", {"selector": "#status"})["text"], "idle")
            router.dispatch("dom.setText", {"selector": "#status", "text": "done"})
            router.dispatch("dom.setAttribute", {"selector": "#status", "name": "data-ok", "value": "1"})
            router.dispatch("dom.click", {"selector": "#go"})
            router.dispatch("storage.localSet", {"key": "lastJob", "value": '{"jobId":42}'})
            self.assertEqual(router.dispatch("storage.localGet", {"key": "theme"})["value"], "dark")
            router.dispatch("storage.localRemove", {"key": "theme"})

            snap = router.snapshot_world()
            effects = router.recorded_effects()
            self.assertGreaterEqual(len(effects), 35)
            self.assertEqual(snap["fs"]["out/final.txt"], "draft")
            self.assertEqual(snap["binaryFs"]["out/img.bin"]["sha256"], hashlib.sha256(raw_blob).hexdigest())
            self.assertEqual(snap["posixFs"]["symlinks"]["out/latest.link"], "final.txt")
            self.assertEqual(len(snap["db"]["items"]), 2)
            self.assertEqual(len(snap["mq"]["acked"]), 1)
            self.assertEqual(snap["fullStack"]["dom"]["byId"]["status"]["text"], "done")
            self.assertEqual(snap["fullStack"]["localStorage"], {"lastJob": '{"jobId":42}'})

            # Gold episode grading must pass 100%
            expected_spec = {
                "recorded_effects": effects,
                "final_world": snap,
                "expected_cli": {"exitCode": 0, "stdout": '{"ok": true}', "stderr": ""},
            }
            grade_ok = grade_v2_episode(
                expected_spec,
                actual_effects=effects,
                actual_world=snap,
                actual_cli={"exitCode": 0, "stdout": '{"ok":true}', "stderr": ""},
            )
            self.assertTrue(grade_ok["passed"], f"Expected pass, got failures: {grade_ok['failures']}")

            # Negative test: tampered binary SHA-256 must fail
            bad_world = copy.deepcopy(snap)
            bad_world["binaryFs"]["out/img.bin"] = {
                "base64": base64.b64encode(b"corrupted").decode("ascii"),
                "byteLength": 9,
                "sha256": hashlib.sha256(b"corrupted").hexdigest(),
            }
            grade_bad_bin = grade_v2_episode(expected_spec, actual_effects=effects, actual_world=bad_world)
            self.assertFalse(grade_bad_bin["passed"])
            self.assertFalse(grade_bad_bin["checks"]["binaryFs"])

    def test_fault_injector_transparent_retry_and_causal_dag_grading(self) -> None:
        faults = [
            {"kind": "fs_enoent", "path": "cfg.json", "at_call_index": 0},
            {"kind": "http_status_override", "url_pattern": "/orders", "status": 503, "at_call_index": 0},
            {"kind": "db_constraint_error", "table": "orders", "at_call_index": 0},
            {"kind": "proc_nonzero_exit", "cmd": "echo", "exit_code": 7, "at_call_index": 0},
        ]
        with UnifiedHostV2Router(
            initial_files={"cfg.json": '{"mode":"fast"}', "a.txt": "alpha", "b.txt": "beta"},
            initial_db={"schema_sql": "CREATE TABLE orders (id INTEGER PRIMARY KEY, item TEXT);"},
            http_routes=[{"method": "GET", "path": "/orders", "response": {"status": 200, "body": {"ok": True}}}],
            fault_rules=faults,
        ) as router:
            # FS fault on call 0, succeeds on retry call 1
            f0 = router.dispatch("fs.readText", {"path": "cfg.json"})
            self.assertTrue(f0.get("faultInjected"))
            self.assertEqual(f0.get("code"), "ENOENT")
            f1 = router.dispatch("fs.readText", {"path": "cfg.json"})
            self.assertEqual(f1["content"], '{"mode":"fast"}')

            # HTTP 503 fault on call 0, succeeds on retry call 1
            h0 = router.dispatch("http.request", {"method": "GET", "url": "http://api.local/orders"})
            self.assertEqual(h0["status"], 503)
            self.assertTrue(h0.get("faultInjected"))
            h1 = router.dispatch("http.request", {"method": "GET", "url": "http://api.local/orders"})
            self.assertEqual(h1["status"], 200)

            # DB constraint fault on call 0, succeeds on retry call 1
            d0 = router.dispatch("db.exec", {"sql": "INSERT INTO orders (id, item) VALUES (1, 'book');"})
            self.assertFalse(d0.get("ok", True))
            self.assertEqual(d0.get("code"), "SQLITE_CONSTRAINT")
            d1 = router.dispatch("db.exec", {"sql": "INSERT INTO orders (id, item) VALUES (1, 'book');"})
            self.assertEqual(d1["changes"], 1)

            # Proc non-zero exit on call 0, succeeds on retry call 1
            p0 = router.dispatch("proc.exec", {"cmd": "echo", "argv": ["hi"]})
            self.assertEqual(p0["exitCode"], 7)
            self.assertTrue(p0.get("faultInjected"))
            p1 = router.dispatch("proc.exec", {"cmd": "echo", "argv": ["hi"]})
            self.assertEqual(p1["exitCode"], 0)
            self.assertEqual(p1["stdout"], "hi\n")

            self.assertEqual(len(router.fault_injector.triggered_faults), 4)

        # Commutative reordering pass vs causal violation fail via grade_v2_episode
        with UnifiedHostV2Router(
            initial_files={"in1.txt": "1", "in2.txt": "2"},
        ) as router:
            router.dispatch("fs.readText", {"path": "in1.txt"})
            router.dispatch("fs.readText", {"path": "in2.txt"})
            router.dispatch("fs.writeText", {"path": "out_a.txt", "content": "A"})
            router.dispatch("fs.writeText", {"path": "out_b.txt", "content": "B"})
            router.dispatch("fs.readText", {"path": "out_a.txt"})
            exp_effects = router.recorded_effects()
            exp_world = router.snapshot_world()

        expected_episode = {"recorded_effects": exp_effects, "final_world": exp_world}

        # Swap independent reads (0, 1) and disjoint writes (2, 3) -> MUST PASS!
        reordered_valid = [exp_effects[1], exp_effects[0], exp_effects[3], exp_effects[2], exp_effects[4]]
        g_comm = grade_v2_episode(expected_episode, actual_effects=reordered_valid, actual_world=exp_world)
        self.assertTrue(g_comm["passed"], f"Commutative reorder should pass: {g_comm}")

        # Violate RAW causal edge: read out_a.txt (4) BEFORE writing out_a.txt (2) -> MUST FAIL!
        reordered_invalid = [exp_effects[0], exp_effects[1], exp_effects[4], exp_effects[2], exp_effects[3]]
        g_viol = grade_v2_episode(expected_episode, actual_effects=reordered_invalid, actual_world=exp_world)
        self.assertFalse(g_viol["passed"])
        self.assertFalse(g_viol["checks"]["effects"])
        self.assertEqual(g_viol["details"]["effects"]["first_violation"]["kind"], "causal_order_violation")


class TestLiveZeroModOsCapture(unittest.TestCase):
    """Live OS-level capture under real `strace -f -y` + `LD_PRELOAD=tinker_det_shim.so`."""

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    @unittest.skipUnless(shutil.which("strace"), "strace required")
    def test_intermediate_binary_writes_and_rejected_open(self) -> None:
        result = capture_unmodified_program(
            {},
            ["/bin/sh", "-c", r"printf '\0a' > f; cat f; (: < missing) 2>/dev/null || :; printf '\0b' >> f; cat f"],
            "bash",
            capture_native_trace=False,
            use_det_shim=False,
        )
        self.assertTrue(result.strace_used)
        self.assertTrue(result.deterministic_2x, result.determinism_diffs)
        writes = [effect for effect in result.recorded_effects if effect["operation"] == "fs.writeBytes"]
        self.assertEqual([base64.b64decode(w["arguments"][0]["base64"]) for w in writes], [b"\0a", b"\0a\0b"])
        self.assertIn(
            {"operation": "fs.readText", "arguments": [{"path": "missing"}], "status": "rejected", "result": {"code": "ENOENT"}},
            result.recorded_effects,
        )

    def test_live_unmodified_python_program_2x_deterministic(self) -> None:
        app_py = """\
import hashlib
import json
import os
import sqlite3
import subprocess
import time


def process_records(db_path: str, input_path: str) -> dict:
    with open(input_path, "r", encoding="utf-8") as fh:
        raw = fh.read().strip()

    now_sec = int(time.time())
    token = os.urandom(16).hex()

    # Write binary payload with non-UTF-8 bytes
    bin_payload = bytes([0x89, 0x50, 0x4E, 0x47, 0x00, 0xFF]) + bytes.fromhex(token[:8])
    with open("artifact.bin", "wb") as bfh:
        bfh.write(bin_payload)

    # Atomic write + rename + stat
    with open("report.tmp", "w", encoding="utf-8") as tfh:
        tfh.write(json.dumps({"input": raw, "ts": now_sec, "token": token}, sort_keys=True))
    os.replace("report.tmp", "report.json")
    st = os.stat("report.json")

    # Mutate real SQLite database
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("INSERT INTO runs (ts, token, size_bytes) VALUES (?, ?, ?)", (now_sec, token, st.st_size))
    conn.commit()
    rows = cur.execute("SELECT ts, token, size_bytes FROM runs ORDER BY id").fetchall()
    conn.close()

    # Spawn real child subprocess
    child_out = subprocess.check_output(["echo", f"child:{len(rows)}"], text=True).strip()

    return {
        "now": now_sec,
        "token": token,
        "binSha256": hashlib.sha256(bin_payload).hexdigest(),
        "reportSize": st.st_size,
        "dbRows": len(rows),
        "childOut": child_out,
    }


def main() -> None:
    res = process_records(os.environ.get("DB_PATH", "app.db"), "input.txt")
    print(json.dumps(res, sort_keys=True))


if __name__ == "__main__":
    main()
"""
        res = capture_unmodified_program(
            files={"app.py": app_py, "input.txt": "hello-os-capture\n"},
            cmd=[sys.executable, "app.py"],
            language="python",
            initial_db={
                "path": "app.db",
                "schema_sql": "CREATE TABLE runs (id INTEGER PRIMARY KEY AUTOINCREMENT, ts INTEGER, token TEXT, size_bytes INTEGER);",
            },
            fake_epoch_ms=1_710_000_000_000,
            rng_seed="live-py-capture-seed",
            capture_native_trace=True,
            verify_2x_determinism=True,
        )

        self.assertIsInstance(res, CaptureV2Result)
        self.assertEqual(res.exit_code, 0, f"stderr={res.stderr}")
        self.assertTrue(res.deterministic_2x, f"2x determinism failed: {res.determinism_diffs}")
        self.assertTrue(res.strace_used)
        self.assertTrue(res.det_shim_used)

        parsed_out = json.loads(res.stdout)
        self.assertEqual(parsed_out["now"], 1_710_000_000)
        self.assertEqual(len(parsed_out["token"]), 32)
        self.assertEqual(parsed_out["dbRows"], 1)
        self.assertEqual(parsed_out["childOut"], "child:1")

        # Verify world snapshots (text FS, binary FS SHA-256, SQLite DB table rows)
        self.assertIn("report.json", res.final_world["fs"])
        self.assertNotIn("report.tmp", res.final_world["fs"])
        self.assertIn("artifact.bin", res.final_world["binaryFs"])
        self.assertEqual(res.final_world["binaryFs"]["artifact.bin"]["sha256"], parsed_out["binSha256"])
        self.assertEqual(len(res.final_world["db"]["runs"]), 1)
        self.assertEqual(res.final_world["db"]["runs"][0]["token"], parsed_out["token"])

        # Verify captured OS events (POSIX rename/stat, det shim time/rand, child execve, FS writes)
        ops = [e["operation"] for e in res.recorded_effects]
        self.assertIn("fs.rename", ops)
        self.assertIn("fs.stat", ops)
        self.assertIn("fs.writeBytes", ops)
        self.assertIn("proc.exec", ops)
        self.assertIn("time.now", ops)
        self.assertIn("rand.bytes", ops)
        self.assertTrue(any(ev["operation"] == "fs.rename" and ev["args"]["dst"] == "report.json" for ev in res.posix_ext_events))
        self.assertTrue(any("echo" in c["exe"] for c in res.child_execs))

        # Verify always-on native runtime trace is non-empty & non-leaky
        self.assertTrue(res.mechanistic_trace.strip(), f"Expected non-empty mechanistic_trace, note={res.metadata}")
        self.assertIn("process_records", res.mechanistic_trace)
        self.assertNotIn(res.stdout.strip(), res.mechanistic_trace)

        # Verify canonical lm-exe-v2 row emitters & gold grading
        bridge_row = res.to_bridge_v2_row()
        self.assertEqual(bridge_row["schema"], "lm-exe-v2")
        self.assertEqual(bridge_row["kind"], "bridge_v2")
        single_row = res.to_single_turn_row()
        self.assertEqual(single_row["kind"], "single_turn_v2")
        with tempfile.TemporaryDirectory() as td:
            tar_p = Path(td) / "ws.tar.gz"
            large_row = res.to_large_repo_row(archive_path=tar_p)
            self.assertEqual(large_row["kind"], "large_repo_v2")
            self.assertTrue(tar_p.is_file())

        grade = grade_v2_episode(
            res,
            actual_effects=res.recorded_effects,
            actual_world=res.final_world,
            actual_cli=res.expected_cli,
        )
        self.assertTrue(grade["passed"], f"Gold replay failed: {grade}")

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_live_unmodified_compiled_c_program(self) -> None:
        main_c = r"""
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/random.h>
#include <sys/time.h>

static void format_hex(const uint8_t *buf, size_t len, char *out) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = hex[(buf[i] >> 4) & 0x0f];
        out[2 * i + 1] = hex[buf[i] & 0x0f];
    }
    out[2 * len] = '\0';
}

int main(void) {
    struct timeval tv;
    if (gettimeofday(&tv, NULL) != 0) {
        return 2;
    }
    uint8_t rnd[16];
    if (getrandom(rnd, sizeof(rnd), 0) != (ssize_t)sizeof(rnd)) {
        return 3;
    }
    char hex[33];
    format_hex(rnd, sizeof(rnd), hex);

    FILE *fp = fopen("c_out.tmp", "w");
    if (!fp) {
        return 4;
    }
    fprintf(fp, "sec=%ld hex=%s\n", (long)tv.tv_sec, hex);
    fclose(fp);

    if (rename("c_out.tmp", "c_out.txt") != 0) {
        return 5;
    }

    FILE *rfp = fopen("c_out.txt", "r");
    if (!rfp) {
        return 6;
    }
    char line[128];
    if (!fgets(line, sizeof(line), rfp)) {
        fclose(rfp);
        return 7;
    }
    fclose(rfp);
    fputs(line, stdout);
    return 0;
}
"""
        res = capture_unmodified_program(
            files={"main.c": main_c},
            compile_cmd=["gcc", "-O0", "main.c", "-o", "app"],
            cmd=["./app"],
            language="c",
            fake_epoch_ms=1_720_000_000_000,
            rng_seed="live-c-capture-seed",
            capture_native_trace=True,
            verify_2x_determinism=True,
        )

        self.assertEqual(res.exit_code, 0, f"stderr={res.stderr}")
        self.assertTrue(res.deterministic_2x, f"C 2x determinism failed: {res.determinism_diffs}")
        self.assertTrue(res.strace_used)
        self.assertTrue(res.det_shim_used)
        self.assertTrue(res.stdout.startswith("sec=1720000000 hex="))
        self.assertIn("c_out.txt", res.final_world["fs"])
        self.assertNotIn("c_out.tmp", res.final_world["fs"])
        self.assertEqual(res.final_world["fs"]["c_out.txt"], res.stdout)

        ops = [e["operation"] for e in res.recorded_effects]
        self.assertIn("fs.rename", ops)
        self.assertIn("time.now", ops)
        self.assertIn("rand.bytes", ops)
        self.assertTrue(res.mechanistic_trace.strip(), f"Expected C native trace, meta={res.metadata}")
        self.assertIn("format_hex", res.mechanistic_trace)


class TestHappyAndChaosCounterfactualPair(unittest.TestCase):
    """Live paired counterfactual capture verifying distinct deterministic happy vs chaos worlds."""

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_happy_and_chaos_fs_enoent_pair(self) -> None:
        prog_py = """\
import json
import sys


def load_and_summarize(cfg_path: str) -> int:
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        out = {"status": "ok", "tier": cfg["tier"], "retries": cfg["retries"]}
        rc = 0
    except FileNotFoundError:
        out = {"status": "degraded_missing_config", "tier": "fallback", "retries": 0}
        rc = 2
    with open("summary.json", "w", encoding="utf-8") as ofh:
        json.dump(out, ofh, sort_keys=True)
    print(json.dumps(out, sort_keys=True))
    return rc


def main() -> None:
    sys.exit(load_and_summarize("config.json"))


if __name__ == "__main__":
    main()
"""
        happy, chaos = capture_happy_and_chaos_pair(
            files={
                "service.py": prog_py,
                "config.json": json.dumps({"tier": "gold", "retries": 3}),
            },
            cmd=[sys.executable, "service.py"],
            language="python",
            faults=[{"kind": "fs_enoent", "path": "config.json"}],
            pair_id="pair-cfg-001",
            capture_native_trace=True,
            verify_2x_determinism=True,
        )

        # Shared pair_id & 2x determinism on BOTH
        self.assertEqual(happy.pair_id, "pair-cfg-001")
        self.assertEqual(chaos.pair_id, "pair-cfg-001")
        self.assertEqual(happy.variant, "happy")
        self.assertEqual(chaos.variant, "chaos")
        self.assertTrue(happy.deterministic_2x, happy.determinism_diffs)
        self.assertTrue(chaos.deterministic_2x, chaos.determinism_diffs)

        # Distinct exit codes, stdout, and final worlds
        self.assertEqual(happy.exit_code, 0)
        self.assertEqual(chaos.exit_code, 2)
        self.assertEqual(json.loads(happy.stdout)["status"], "ok")
        self.assertEqual(json.loads(chaos.stdout)["status"], "degraded_missing_config")
        self.assertNotEqual(happy.final_world["fs"]["summary.json"], chaos.final_world["fs"]["summary.json"])

        # Gold passes for both happy and chaos
        self.assertTrue(
            grade_v2_episode(happy, happy.recorded_effects, happy.final_world, happy.expected_cli)["passed"]
        )
        self.assertTrue(
            grade_v2_episode(chaos, chaos.recorded_effects, chaos.final_world, chaos.expected_cli)["passed"]
        )

        # Cross-grading chaos against happy MUST FAIL!
        cross = grade_v2_episode(happy, chaos.recorded_effects, chaos.final_world, chaos.expected_cli)
        self.assertFalse(cross["passed"])
        self.assertFalse(cross["checks"]["fs"])
        self.assertFalse(cross["checks"]["cli"])

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_happy_and_chaos_http_503_retry_pair(self) -> None:
        client_py = """\
import json
import os
import urllib.error
import urllib.request


def fetch_with_retry(url: str) -> dict:
    attempts = 0
    last_status = 0
    for _ in range(3):
        attempts += 1
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                last_status = resp.status
                body = json.loads(resp.read().decode("utf-8"))
                return {"attempts": attempts, "status": last_status, "items": body["items"]}
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            if exc.code != 503:
                raise
    return {"attempts": attempts, "status": last_status, "items": []}


def main() -> None:
    base = os.environ["API_BASE_URL"].rstrip("/")
    result = fetch_with_retry(f"{base}/items")
    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, sort_keys=True)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
"""
        happy, chaos = capture_happy_and_chaos_pair(
            files={"client.py": client_py},
            cmd=[sys.executable, "client.py"],
            language="python",
            http_routes=[
                {"method": "GET", "path": "/items", "response": {"status": 200, "body": {"items": ["a", "b"]}}}
            ],
            faults=[{"kind": "http_status_override", "url_pattern": "/items", "status": 503, "at_call_index": 0}],
            pair_id="pair-http-503",
            capture_native_trace=False,
            verify_2x_determinism=True,
        )

        self.assertTrue(happy.deterministic_2x, happy.determinism_diffs)
        self.assertTrue(chaos.deterministic_2x, chaos.determinism_diffs)
        self.assertEqual(happy.exit_code, 0)
        self.assertEqual(chaos.exit_code, 0)
        self.assertEqual(json.loads(happy.stdout)["attempts"], 1)
        self.assertEqual(json.loads(chaos.stdout)["attempts"], 2)
        self.assertEqual(len(happy.http_calls), 1)
        self.assertEqual(len(chaos.http_calls), 2)
        self.assertEqual(chaos.http_calls[0]["result"]["status"], 503)
        self.assertEqual(chaos.http_calls[1]["result"]["status"], 200)
        self.assertEqual(happy.pair_id, chaos.pair_id)


class TestRecursiveProcExecSubagentRouter(unittest.TestCase):
    """Live recursive `proc.exec` subagent dispatch through `UnifiedHostV2Router`."""

    def test_recursive_subagent_dispatch_merges_world_delta(self) -> None:
        subagent_invocations: list[dict] = []

        def child_subagent_runner(child_task_spec: dict) -> dict:
            subagent_invocations.append(copy.deepcopy(child_task_spec))
            # Child runs inside its own isolated UnifiedHostV2Router context!
            with UnifiedHostV2Router(
                initial_files={
                    k: v for k, v in child_task_spec["workspaceSnapshot"].items() if isinstance(v, str)
                },
                initial_env=child_task_spec["env"],
            ) as child_router:
                src = child_router.dispatch("fs.readText", {"path": "input.txt"})["content"].strip()
                transformed = src.upper() + ":BY_SUBAGENT"
                child_router.dispatch("fs.writeText", {"path": "derived.txt", "content": transformed})
                bin_bytes = b"\x00\x01SUBAGENT\xff"
                b64_bin = base64.b64encode(bin_bytes).decode("ascii")
                child_router.dispatch("fs.writeBytes", {"path": "derived.bin", "base64": b64_bin})
                return {
                    "exitCode": 0,
                    "stdout": f"transformed={transformed}\n",
                    "stderr": "",
                    "worldDelta": {
                        "fs": {"derived.txt": transformed},
                        "fsBytes": {"derived.bin": b64_bin},
                        "dbSql": [
                            "INSERT INTO audit (actor, msg) VALUES ('subagent', 'completed');"
                        ],
                    },
                }

        with UnifiedHostV2Router(
            initial_files={
                "input.txt": "hello_parent\n",
                "worker.py": "#!/usr/bin/env python3\nprint('in-repo worker')\n",
            },
            initial_db={"schema_sql": "CREATE TABLE audit (id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT, msg TEXT);"},
            in_repo_programs=["worker.py"],
            subagent_runner=child_subagent_runner,
        ) as parent_router:
            proc_res = parent_router.dispatch(
                "proc.exec",
                {"cmd": "python3", "argv": ["./worker.py", "--mode", "fast"]},
            )
            self.assertEqual(proc_res["handledBy"], "subagent")
            self.assertEqual(proc_res["exitCode"], 0)
            self.assertIn("HELLO_PARENT:BY_SUBAGENT", proc_res["stdout"])
            self.assertEqual(len(subagent_invocations), 1)
            self.assertEqual(subagent_invocations[0]["scriptPath"], "worker.py")
            self.assertEqual(subagent_invocations[0]["depth"], 1)

            # Parent immediately sees merged text FS, binary FS, and SQLite DB mutations!
            derived_txt = parent_router.dispatch("fs.readText", {"path": "derived.txt"})
            self.assertEqual(derived_txt["content"], "HELLO_PARENT:BY_SUBAGENT")

            derived_bin = parent_router.dispatch("fs.readBytes", {"path": "derived.bin"})
            self.assertEqual(derived_bin["sha256"], hashlib.sha256(b"\x00\x01SUBAGENT\xff").hexdigest())

            rows = parent_router.dispatch("db.query", {"sql": "SELECT actor, msg FROM audit;"})["rows"]
            self.assertEqual(rows, [["subagent", "completed"]])

            # External command (not in-repo) still runs in host mode
            ext_res = parent_router.dispatch("proc.exec", {"cmd": "echo", "argv": ["host-mode"]})
            self.assertEqual(ext_res["handledBy"], "host")
            self.assertEqual(ext_res["stdout"], "host-mode\n")

            # Bridge-compatible execute() tuple API
            status, val = parent_router.execute("fs.exists", {"path": "derived.txt"})
            self.assertEqual(status, "fulfilled")
            self.assertTrue(val["exists"])
            err_status, err_val = parent_router.execute("fs.readText", {"path": "does_not_exist.txt"})
            self.assertEqual(err_status, "rejected")
            self.assertEqual(err_val["code"], "ENOENT")

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_live_tcp_fixture_and_db_constraint_chaos_pair(self) -> None:
        tcp_py = """\
import os
import socket


def exchange() -> str:
    host = os.environ["TCP_FIXTURE_HOST"]
    port = int(os.environ["TCP_FIXTURE_PORT"])
    with socket.create_connection((host, port), timeout=2) as sock:
        sock.sendall(b"HELLO\\n")
        reply = sock.recv(1024).decode("utf-8").strip()
    return reply


def main() -> None:
    print(exchange())


if __name__ == "__main__":
    main()
"""
        tcp_res = capture_unmodified_program(
            files={"tcp_client.py": tcp_py},
            cmd=[sys.executable, "tcp_client.py"],
            language="python",
            tcp_fixtures={
                "protocol": "line",
                "exchanges": [{"expect": "HELLO\n", "send": "WORLD\n", "close_after": True}],
            },
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertEqual(tcp_res.exit_code, 0)
        self.assertEqual(tcp_res.stdout.strip(), "WORLD")
        self.assertTrue(tcp_res.deterministic_2x, tcp_res.determinism_diffs)
        self.assertEqual(len(tcp_res.tcp_transcript), 1)
        # Round-trip serialization through JSON and grade
        serialized = json.loads(json.dumps(tcp_res.to_dict()))
        self.assertTrue(
            grade_v2_episode(
                serialized,
                actual_effects=tcp_res.recorded_effects,
                actual_world=tcp_res.final_world,
                actual_cli=tcp_res.expected_cli,
            )["passed"]
        )

        # DB constraint chaos pair (SQLite trigger injected in chaos world)
        db_py = """\
import json
import os
import sqlite3


def insert_order(db_path: str) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("INSERT INTO orders (id, item) VALUES (1, 'laptop')")
        conn.commit()
        return {"inserted": True}
    except sqlite3.IntegrityError as exc:
        conn.rollback()
        return {"inserted": False, "error": str(exc)}
    finally:
        conn.close()


def main() -> None:
    print(json.dumps(insert_order(os.environ.get("DB_PATH", "app.db")), sort_keys=True))


if __name__ == "__main__":
    main()
"""
        happy_db, chaos_db = capture_happy_and_chaos_pair(
            files={"db_app.py": db_py},
            cmd=[sys.executable, "db_app.py"],
            language="python",
            initial_db={"path": "app.db", "schema_sql": "CREATE TABLE orders (id INTEGER PRIMARY KEY, item TEXT);"},
            faults=[{"kind": "db_constraint_error", "table": "orders", "message": "UNIQUE constraint failed"}],
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertTrue(happy_db.deterministic_2x, happy_db.determinism_diffs)
        self.assertTrue(chaos_db.deterministic_2x, chaos_db.determinism_diffs)
        self.assertTrue(json.loads(happy_db.stdout)["inserted"])
        self.assertFalse(json.loads(chaos_db.stdout)["inserted"])
        self.assertEqual(len(happy_db.final_world["db"]["orders"]), 1)
        self.assertEqual(len(chaos_db.final_world["db"]["orders"]), 0)
        # Grading chaos DB against happy DB expectation must fail on `db`
        g_cross_db = grade_v2_episode(
            happy_db,
            actual_effects=happy_db.recorded_effects,
            actual_world=chaos_db.final_world,
            actual_cli=happy_db.expected_cli,
        )
        self.assertFalse(g_cross_db["passed"])
        self.assertFalse(g_cross_db["checks"]["db"])


class TestReviewRegressionFixes(unittest.TestCase):
    """Regression tests for multi-DB dbByPath, SQLite schema/index, rename-recreate-unlink, clock ordering, and TCP determinism."""

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_multi_db_by_path_and_unique_index_drop_fail_grading_and_determinism(self) -> None:
        from tinker_multilang.capture_v2 import _compare_two_capture_runs

        prog = """\
import sqlite3
for db_name, val in (("a.db", "alpha"), ("b.db", "beta")):
    conn = sqlite3.connect(db_name)
    conn.execute("CREATE TABLE kv (k TEXT PRIMARY KEY, v TEXT)")
    conn.execute("CREATE UNIQUE INDEX idx_kv_v ON kv(v)")
    conn.execute("INSERT INTO kv (k, v) VALUES ('x', ?)", (val,))
    conn.commit()
    conn.close()
print("ok")
"""
        res = capture_unmodified_program(
            files={"multi.py": prog},
            cmd=[sys.executable, "multi.py"],
            language="python",
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertTrue(res.deterministic_2x, res.determinism_diffs)
        self.assertIn("dbByPath", res.final_world)
        self.assertEqual(set(res.final_world["dbByPath"].keys()), {"a.db", "b.db"})
        self.assertIn("idx_kv_v", res.final_world["dbByPath"]["b.db"]["__schema__"]["indexes"])

        # Mutate ONLY the second DB row in dbByPath -> grade_v2_episode AND _compare_two_capture_runs MUST FAIL!
        mutated_world = copy.deepcopy(res.final_world)
        mutated_world["dbByPath"]["b.db"]["kv"][0]["v"] = "WRONG"
        g_bad = grade_v2_episode(
            res,
            actual_effects=res.recorded_effects,
            actual_world=mutated_world,
            actual_cli=res.expected_cli,
        )
        self.assertFalse(g_bad["passed"])
        self.assertFalse(g_bad["checks"]["dbByPath"])

        run1 = {
            "exit_code": 0,
            "stdout": "ok\n",
            "stderr": "",
            "final_world": res.final_world,
            "recorded_effects": res.recorded_effects,
            "tcp_transcript": [],
        }
        run2 = copy.deepcopy(run1)
        run2["final_world"] = mutated_world
        diffs = _compare_two_capture_runs(run1, run2)
        self.assertTrue(any("dbByPath" in d for d in diffs), diffs)

        # Drop unique index in second DB -> MUST FAIL!
        dropped_idx_world = copy.deepcopy(res.final_world)
        dropped_idx_world["dbByPath"]["b.db"]["__schema__"]["indexes"].pop("idx_kv_v")
        g_idx = grade_v2_episode(
            res,
            actual_effects=res.recorded_effects,
            actual_world=dropped_idx_world,
            actual_cli=res.expected_cli,
        )
        self.assertFalse(g_idx["passed"])
        self.assertFalse(g_idx["checks"]["dbByPath"])

        # Mutate ONLY tcp_transcript -> _compare_two_capture_runs MUST FAIL!
        run_tcp = copy.deepcopy(run1)
        run_tcp["tcp_transcript"] = [{"step": 0, "event": "exchange", "receivedBase64": "QQ==", "sentBase64": "Qg=="}]
        diffs_tcp = _compare_two_capture_runs(run1, run_tcp)
        self.assertTrue(any("tcp_transcript" in d for d in diffs_tcp), diffs_tcp)

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_rename_recreate_unlink_preserves_real_delete(self) -> None:
        prog = """\
import os
with open("a.txt", "w", encoding="utf-8") as fh:
    fh.write("v1")
os.rename("a.txt", "b.txt")
with open("a.txt", "w", encoding="utf-8") as fh:
    fh.write("v2")
os.unlink("a.txt")
print("done")
"""
        res = capture_unmodified_program(
            files={"rr.py": prog},
            cmd=[sys.executable, "rr.py"],
            language="python",
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertTrue(res.deterministic_2x, res.determinism_diffs)
        ops = [(e["operation"], e["arguments"][0] if e.get("arguments") else {}) for e in res.recorded_effects]
        self.assertTrue(
            any(op == "fs.rename" and arg.get("src") == "a.txt" and arg.get("dst") == "b.txt" for op, arg in ops),
            f"Missing fs.rename in {ops}",
        )
        self.assertTrue(
            any(op == "fs.unlink" and arg.get("path") == "a.txt" for op, arg in ops),
            f"Real fs.unlink of recreated a.txt was wrongly dropped! ops={ops}",
        )

    @unittest.skipUnless(shutil.which("strace") and shutil.which("gcc"), "strace and gcc required")
    def test_clock_read_between_two_writes_is_ordered_chronologically(self) -> None:
        c_src = r"""
#include <stdio.h>
#include <sys/time.h>

int main(void) {
    FILE *f1 = fopen("first.txt", "w");
    if (!f1) return 1;
    fputs("one\n", f1);
    fclose(f1);

    struct timeval tv;
    if (gettimeofday(&tv, NULL) != 0) return 2;

    FILE *f2 = fopen("second.txt", "w");
    if (!f2) return 3;
    fprintf(f2, "two:%ld\n", (long)tv.tv_sec);
    fclose(f2);
    return 0;
}
"""
        res = capture_unmodified_program(
            files={"timed.c": c_src},
            compile_cmd=["gcc", "-O0", "timed.c", "-o", "timed_app"],
            cmd=["./timed_app"],
            language="c",
            fake_epoch_ms=1_730_000_000_000,
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertEqual(res.exit_code, 0, res.stderr)
        self.assertTrue(res.deterministic_2x, res.determinism_diffs)
        idx_first = next(
            i for i, e in enumerate(res.recorded_effects)
            if e["operation"] == "fs.writeText" and e["arguments"][0].get("path") == "first.txt"
        )
        idx_second = next(
            i for i, e in enumerate(res.recorded_effects)
            if e["operation"] == "fs.writeText" and e["arguments"][0].get("path") == "second.txt"
        )
        time_indices = [
            i for i, e in enumerate(res.recorded_effects)
            if e["operation"] == "time.now"
        ]
        self.assertTrue(
            any(idx_first < ti < idx_second for ti in time_indices),
            f"Expected time.now strictly between first.txt ({idx_first}) and second.txt ({idx_second}), got time_indices={time_indices} in {res.recorded_effects}",
        )

    def test_sqlite_wal_snapshot_preserves_wal_and_shm_sidecars(self) -> None:
        import sqlite3
        from tinker_multilang.capture_v2 import _snapshot_disk_world

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            db_path = ws / "data.db"
            # Create WAL DB in a child that commits and exits via os._exit(0) so -wal/-shm stay on disk!
            creator = (
                "import os, sqlite3\n"
                f"conn = sqlite3.connect({str(db_path)!r})\n"
                "conn.execute('PRAGMA journal_mode=WAL')\n"
                "conn.execute('CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)')\n"
                "conn.execute(\"INSERT INTO items (id, name) VALUES (1, 'wal_row')\")\n"
                "conn.commit()\n"
                "os._exit(0)\n"
            )
            subprocess.run([sys.executable, "-c", creator], check=True)
            wal_path = Path(f"{db_path}-wal")
            shm_path = Path(f"{db_path}-shm")
            self.assertTrue(wal_path.is_file(), "Expected data.db-wal before snapshot")
            self.assertTrue(shm_path.is_file(), "Expected data.db-shm before snapshot")
            wal_bytes_before = wal_path.read_bytes()

            snap = _snapshot_disk_world(ws, binary_hint_paths=set(), ignore_paths=set())
            self.assertEqual(snap["db"]["items"], [{"id": 1, "name": "wal_row"}])
            # Original WAL & SHM sidecars MUST remain intact after snapshotting!
            self.assertTrue(wal_path.is_file(), "data.db-wal was destroyed by snapshotting!")
            self.assertTrue(shm_path.is_file(), "data.db-shm was destroyed by snapshotting!")
            self.assertEqual(wal_path.read_bytes(), wal_bytes_before)

    @unittest.skipUnless(shutil.which("strace"), "strace required")
    def test_timeout_kills_entire_process_group_with_and_without_strace(self) -> None:
        for use_strace in (True, False):
            with tempfile.TemporaryDirectory() as td:
                pid_file = Path(td) / "pids.txt"
                script = (
                    "import os, subprocess, time\n"
                    f"pf = {str(pid_file)!r}\n"
                    "child = subprocess.Popen(['sleep', '60'])\n"
                    "with open(pf, 'w', encoding='utf-8') as fh:\n"
                    "    fh.write(f'{os.getpid()}\\n{child.pid}\\n')\n"
                    "time.sleep(60)\n"
                )
                with self.assertRaises(subprocess.TimeoutExpired):
                    capture_unmodified_program(
                        files={"hang.py": script},
                        cmd=[sys.executable, "hang.py"],
                        language="python",
                        timeout_s=0.6,
                        use_strace=use_strace,
                        use_det_shim=False,
                        capture_native_trace=False,
                        verify_2x_determinism=False,
                    )
                time.sleep(0.15)
                if pid_file.is_file():
                    pids = [int(x) for x in pid_file.read_text().split() if x.strip()]
                    for pid in pids:
                        self.assertFalse(
                            _pid_running(pid), f"Timed-out process {pid} survived (use_strace={use_strace})"
                        )

    def test_binary_stdout_and_crlf_bare_cr_preserved_byte_exact(self) -> None:
        # 1. Raw binary stdout must NEVER raise UnicodeDecodeError and must preserve exact base64 bytes
        raw_bin = b"\x80\xff\x00\xfeBINARY\r\n"
        res_bin = capture_unmodified_program(
            files={"bin_cat.py": "import sys; sys.stdout.buffer.write(b'\\x80\\xff\\x00\\xfeBINARY\\r\\n')\n"},
            cmd=[sys.executable, "bin_cat.py"],
            language="python",
            use_strace=False,
            use_det_shim=False,
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertEqual(res_bin.exit_code, 0)
        self.assertTrue(res_bin.deterministic_2x, res_bin.determinism_diffs)
        self.assertEqual(res_bin.stdout_base64, base64.b64encode(raw_bin).decode("ascii"))
        self.assertEqual(res_bin.expected_cli["stdoutBase64"], base64.b64encode(raw_bin).decode("ascii"))

        # 2. CRLF and bare CR must remain byte-exact (NOT translated to LF!)
        res_cr = capture_unmodified_program(
            files={"cr.py": "import sys; sys.stdout.buffer.write(b'line1\\r\\nline2\\rline3\\n')\n"},
            cmd=[sys.executable, "cr.py"],
            language="python",
            use_strace=False,
            use_det_shim=False,
            capture_native_trace=False,
            verify_2x_determinism=True,
        )
        self.assertEqual(res_cr.exit_code, 0)
        self.assertTrue(res_cr.deterministic_2x, res_cr.determinism_diffs)
        self.assertEqual(res_cr.stdout, "line1\r\nline2\rline3\n")
        self.assertIsNone(res_cr.stdout_base64)


if __name__ == "__main__":
    unittest.main()
