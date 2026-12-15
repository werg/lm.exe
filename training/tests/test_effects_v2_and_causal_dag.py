"""Comprehensive unit tests for Environment & Capture v2 (`effects_v2.py`, `tinker_det_shim.c`, `causal_dag.py`)."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multilang.causal_dag import (  # noqa: E402
    build_causal_dag,
    effects_semantically_match,
    grade_causal_effect_trace,
)
from tinker_multilang.effects_v2 import (  # noqa: E402
    BinaryFsHost,
    DbConstraintError,
    DbHostError,
    DeterministicClockRngHost,
    FaultInjectedError,
    FaultInjector,
    LoopbackTcpProxy,
    ProcExecHost,
    SqliteDbHost,
    build_fault_counterfactual_world,
    compare_binary_fs_snapshots,
    compare_db_snapshots,
    compile_det_shim,
    det_shim_env,
    parse_det_shim_log,
)


# ===========================================================================
# 1. ProcExecHost (`proc.exec`): Real Host Subprocess & Recursive Subagent Mode
# ===========================================================================


class TestProcExecHost(unittest.TestCase):
    def test_host_mode_real_subprocess_and_world_delta(self) -> None:
        parent_world: dict = {"fs": {"input.txt": "alpha\nbeta\n"}}
        with ProcExecHost(
            initial_files={"input.txt": "alpha\nbeta\n"},
            parent_world=parent_world,
            base_env={"GREETING": "hello-v2"},
            timeout_s=5.0,
        ) as host:
            res = host.exec(
                {
                    "cmd": sys.executable,
                    "argv": [
                        "-c",
                        (
                            "import os, pathlib, sys; "
                            "data = pathlib.Path('input.txt').read_text(); "
                            "stdin_txt = sys.stdin.read().strip(); "
                            "out = f\"{os.environ['GREETING']}:{stdin_txt}:{len(data.splitlines())}\"; "
                            "pathlib.Path('output/result.txt').parent.mkdir(parents=True, exist_ok=True); "
                            "pathlib.Path('output/result.txt').write_text(out); "
                            "print(out)"
                        ),
                    ],
                    "stdin": "from-parent\n",
                    "env": {"EXTRA": "1"},
                }
            )
            self.assertEqual(res["handledBy"], "host")
            self.assertEqual(res["exitCode"], 0)
            self.assertEqual(res["stdout"].strip(), "hello-v2:from-parent:2")
            self.assertEqual(res["stderr"], "")
            self.assertIn("worldDelta", res)
            self.assertEqual(res["worldDelta"]["fs"]["output/result.txt"], "hello-v2:from-parent:2")
            # Parent world updated cleanly
            self.assertEqual(parent_world["fs"]["output/result.txt"], "hello-v2:from-parent:2")
            self.assertTrue((host.workspace_dir / "output/result.txt").is_file())

    def test_host_mode_rejects_cwd_escape_and_enforces_timeout(self) -> None:
        with ProcExecHost(timeout_s=0.3) as host:
            with self.assertRaises(PermissionError):
                host.exec({"cmd": sys.executable, "argv": ["-c", "print(1)"], "cwd": "../../etc"})

            res = host.exec({"cmd": sys.executable, "argv": ["-c", "import time; time.sleep(2.0)"]})
            self.assertEqual(res["handledBy"], "host")
            self.assertEqual(res["exitCode"], 124)
            self.assertIn("ETIMEDOUT", res["stderr"])

    def test_subagent_recursive_dispatch_and_world_delta_merge(self) -> None:
        parent_world: dict = {"fs": {"data.json": '{"x": 10}', "scripts/worker.py": "# child script"}, "env": {"MODE": "prod"}}
        bin_fs = BinaryFsHost()
        db = SqliteDbHost({"schema_sql": "CREATE TABLE audit (id INTEGER PRIMARY KEY, msg TEXT);"})
        captured_specs: list[dict] = []

        def mock_lm_child_subagent(child_spec: dict) -> dict:
            captured_specs.append(child_spec)
            # Simulate an lm.exe child subagent reading workspaceSnapshot & emitting worldDelta
            raw_data = json.loads(child_spec["workspaceSnapshot"]["data.json"])
            total = raw_data["x"] + int(child_spec["argv"][-1])
            bin_payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
            return {
                "exitCode": 0,
                "stdout": f"computed={total}\n",
                "stderr": "",
                "worldDelta": {
                    "fs": {
                        "reports/summary.txt": f"total={total}",
                        "obsolete.tmp": None,
                    },
                    "fsBytes": {"artifacts/img.bin": bin_payload},
                    "env": {"LAST_TOTAL": str(total)},
                    "kv": {"last_child": child_spec["scriptPath"]},
                    "dbSql": [f"INSERT INTO audit (msg) VALUES ('total={total}');"],
                },
            }

        try:
            with ProcExecHost(
                initial_files={
                    "data.json": '{"x": 10}',
                    "scripts/worker.py": "# child script",
                    "obsolete.tmp": "delete me",
                },
                in_repo_programs=["scripts/worker.py"],
                subagent_runner=mock_lm_child_subagent,
                parent_world=parent_world,
                parent_binary_fs=bin_fs,
                parent_db=db,
                base_env={"MODE": "prod"},
            ) as host:
                status, res = host.execute(
                    "proc.exec",
                    [
                        {
                            "cmd": "python3",
                            "argv": ["scripts/worker.py", "--add", "32"],
                            "stdin": "go",
                            "env": {"TRACE_ID": "abc-123"},
                        }
                    ],
                )
                self.assertEqual(status, "fulfilled")
                self.assertEqual(res["handledBy"], "subagent")
                self.assertEqual(res["exitCode"], 0)
                self.assertEqual(res["stdout"], "computed=42\n")

                # Verify clean isolated child_task_spec was constructed
                self.assertEqual(len(captured_specs), 1)
                spec = captured_specs[0]
                self.assertEqual(spec["scriptPath"], "scripts/worker.py")
                self.assertEqual(spec["depth"], 1)
                self.assertEqual(spec["env"]["MODE"], "prod")
                self.assertEqual(spec["env"]["TRACE_ID"], "abc-123")
                self.assertIn("data.json", spec["workspaceSnapshot"])

                # Verify worldDelta merged into disk, parent_world, binary FS, env, KV, and DB!
                self.assertEqual((host.workspace_dir / "reports/summary.txt").read_text(), "total=42")
                self.assertFalse((host.workspace_dir / "obsolete.tmp").exists())
                self.assertEqual(parent_world["fs"]["reports/summary.txt"], "total=42")
                self.assertEqual(parent_world["env"]["LAST_TOTAL"], "42")
                self.assertEqual(parent_world["kv"]["last_child"], "scripts/worker.py")
                self.assertEqual(bin_fs.read_bytes("artifacts/img.bin")["byteLength"], 8)
                self.assertEqual(db.query("SELECT msg FROM audit")["rows"], [["total=42"]])
        finally:
            db.close()


# ===========================================================================
# 2. SqliteDbHost (`db.query`, `db.exec`): Transactions, Rollbacks, Constraints & Grading
# ===========================================================================


class TestSqliteDbHost(unittest.TestCase):
    def test_transactions_rollbacks_constraints_and_semantic_snapshot(self) -> None:
        initial_db = {
            "schema_sql": """
                CREATE TABLE accounts (
                    id INTEGER PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    balance INTEGER NOT NULL CHECK (balance >= 0)
                );
                CREATE TABLE ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL REFERENCES accounts(id),
                    delta INTEGER NOT NULL
                );
            """,
            "tables": {
                "accounts": {
                    "columns": ["id", "email", "balance"],
                    "rows": [
                        [1, "alice@example.com", 100],
                        [2, "bob@example.com", 50],
                    ],
                }
            },
        }
        with SqliteDbHost(initial_db) as db:
            # Read-only query succeeds
            q = db.query("SELECT email, balance FROM accounts ORDER BY id")
            self.assertEqual(q["columns"], ["email", "balance"])
            self.assertEqual(q["rows"], [["alice@example.com", 100], ["bob@example.com", 50]])

            # db.query strictly forbids mutations via SQLite authorizer
            with self.assertRaises(DbHostError) as ctx:
                db.query("DELETE FROM accounts")
            self.assertEqual(ctx.exception.code, "SQLITE_AUTH")

            # Committed transaction works
            db.exec("BEGIN;")
            r1 = db.exec("UPDATE accounts SET balance = balance - ? WHERE id = ?", [25, 1])
            self.assertEqual(r1["changes"], 1)
            r2 = db.exec("UPDATE accounts SET balance = balance + ? WHERE id = ?", [25, 2])
            self.assertEqual(r2["changes"], 1)
            r3 = db.exec("INSERT INTO ledger (account_id, delta) VALUES (?, ?)", [2, 25])
            self.assertEqual(r3["lastInsertRowid"], 1)
            db.exec("COMMIT;")

            # Rollback undoes uncommitted mutations
            db.exec("BEGIN;")
            db.exec("UPDATE accounts SET balance = 999 WHERE id = 1")
            self.assertTrue(db.in_transaction)
            db.exec("ROLLBACK;")
            self.assertFalse(db.in_transaction)
            self.assertEqual(db.query("SELECT balance FROM accounts WHERE id = 1")["rows"], [[75]])

            # UNIQUE constraint error
            with self.assertRaises(DbConstraintError) as u_ctx:
                db.exec("INSERT INTO accounts (id, email, balance) VALUES (3, 'alice@example.com', 10)")
            self.assertEqual(u_ctx.exception.code, "SQLITE_CONSTRAINT")

            # CHECK constraint error
            status, err = db.execute("db.exec", [{"sql": "UPDATE accounts SET balance = -5 WHERE id = 1"}])
            self.assertEqual(status, "rejected")
            self.assertEqual(err["code"], "SQLITE_CONSTRAINT")

            # FOREIGN KEY constraint error
            with self.assertRaises(DbConstraintError):
                db.exec("INSERT INTO ledger (account_id, delta) VALUES (999, 10)")

            # Snapshot & semantic comparison (row order independent!)
            snap = db.snapshot()
            expected_reordered = {
                "accounts": [
                    {"id": 2, "email": "bob@example.com", "balance": 75},
                    {"id": 1, "email": "alice@example.com", "balance": 75},
                ],
                "ledger": [
                    {"id": 1, "account_id": 2, "delta": 25},
                ],
            }
            cmp_ok = compare_db_snapshots(snap, expected_reordered)
            self.assertTrue(cmp_ok["passed"], cmp_ok)

            expected_wrong = {
                "accounts": [
                    {"id": 1, "email": "alice@example.com", "balance": 100},
                    {"id": 2, "email": "bob@example.com", "balance": 50},
                ],
                "ledger": [],
            }
            cmp_bad = compare_db_snapshots(snap, expected_wrong)
            self.assertFalse(cmp_bad["passed"])
            self.assertGreaterEqual(len(cmp_bad["diffs"]), 1)

            # Dropping a UNIQUE index must change snapshot & fail compare_db_snapshots!
            db.exec("CREATE UNIQUE INDEX idx_accounts_email ON accounts(email)")
            snap_with_idx = db.snapshot()
            self.assertIn("idx_accounts_email", snap_with_idx["__schema__"]["indexes"])
            db.exec("DROP INDEX idx_accounts_email")
            snap_no_idx = db.snapshot()
            self.assertNotIn("idx_accounts_email", snap_no_idx["__schema__"]["indexes"])
            cmp_idx = compare_db_snapshots(snap_no_idx, snap_with_idx)
            self.assertFalse(cmp_idx["passed"], cmp_idx)
            self.assertTrue(any(d.get("reason") == "missing_schema_object" and d.get("name") == "idx_accounts_email" for d in cmp_idx["diffs"]))


# ===========================================================================
# 3. DeterministicClockRngHost & Live Compiled C `LD_PRELOAD` Shim
# ===========================================================================


class TestDeterministicClockRngAndShim(unittest.TestCase):
    def test_host_clock_and_csprng_reproducibility(self) -> None:
        h1 = DeterministicClockRngHost(initial_epoch_ms=1_700_000_000_000, tick_ms=5, rng_seed="seed-xyz")
        h2 = DeterministicClockRngHost(initial_epoch_ms=1_700_000_000_000, tick_ms=5, rng_seed="seed-xyz")
        h3 = DeterministicClockRngHost(initial_epoch_ms=1_700_000_000_000, tick_ms=5, rng_seed="seed-other")

        t0 = h1.time_now()
        self.assertEqual(t0["epochMs"], 1_700_000_000_000)
        self.assertEqual(t0["iso"], "2023-11-14T22:13:20.000Z")
        t1 = h1.time_now()
        self.assertEqual(t1["epochMs"], 1_700_000_000_005)
        s1 = h1.time_sleep(1500)
        self.assertEqual(s1["epochMs"], 1_700_000_001_510)
        t2 = h1.time_now()
        self.assertEqual(t2["epochMs"], 1_700_000_001_510)

        # CSPRNG stream is 100% deterministic for same seed and differs across seeds
        r1_hex = h1.rand_bytes(16, "hex")["data"]
        r1_b64 = h1.rand_bytes(12, "base64")["data"]
        r2_hex = h2.rand_bytes(16, "hex")["data"]
        r2_b64 = h2.rand_bytes(12, "base64")["data"]
        r3_hex = h3.rand_bytes(16, "hex")["data"]

        self.assertEqual(len(r1_hex), 32)
        self.assertEqual(len(base64.b64decode(r1_b64)), 12)
        self.assertEqual(r1_hex, r2_hex)
        self.assertEqual(r1_b64, r2_b64)
        self.assertNotEqual(r1_hex, r3_hex)

    def test_compile_and_run_c_ld_preload_shim_on_real_c_and_python_binaries(self) -> None:
        so_path = compile_det_shim()
        self.assertTrue(so_path.is_file())

        with tempfile.TemporaryDirectory(prefix="tinker_shim_test_") as tmp:
            tmp_dir = Path(tmp)
            probe_c = tmp_dir / "probe.c"
            probe_bin = tmp_dir / "probe"
            probe_c.write_text(
                """
                #define _GNU_SOURCE
                #include <stdio.h>
                #include <stdint.h>
                #include <sys/random.h>
                #include <sys/time.h>
                #include <time.h>

                int main(void) {
                    time_t t = time(NULL);
                    struct timeval tv;
                    gettimeofday(&tv, NULL);
                    struct timespec ts;
                    clock_gettime(CLOCK_REALTIME, &ts);
                    uint8_t buf[16];
                    ssize_t n = getrandom(buf, sizeof(buf), 0);
                    printf("%lld|%lld.%06lld|%lld.%09ld|%zd|",
                           (long long)t,
                           (long long)tv.tv_sec, (long long)tv.tv_usec,
                           (long long)ts.tv_sec, ts.tv_nsec,
                           n);
                    for (int i = 0; i < 16; ++i) printf("%02x", buf[i]);
                    printf("\\n");
                    return 0;
                }
                """,
                encoding="utf-8",
            )
            cc = subprocess.run(
                ["gcc", "-O2", "-o", str(probe_bin), str(probe_c)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cc.returncode, 0, cc.stderr)

            log1 = tmp_dir / "det1.jsonl"
            log2 = tmp_dir / "det2.jsonl"
            env1 = det_shim_env(so_path, epoch_ms=1_712_345_678_901, tick_ms=10, rng_seed="det-run-42", log_path=log1)
            env2 = det_shim_env(so_path, epoch_ms=1_712_345_678_901, tick_ms=10, rng_seed="det-run-42", log_path=log2)
            env_diff = det_shim_env(so_path, epoch_ms=1_712_345_678_901, tick_ms=10, rng_seed="other-seed")

            run1 = subprocess.run([str(probe_bin)], env=env1, capture_output=True, text=True, check=True)
            run2 = subprocess.run([str(probe_bin)], env=env2, capture_output=True, text=True, check=True)
            run_diff = subprocess.run([str(probe_bin)], env=env_diff, capture_output=True, text=True, check=True)

            out1 = run1.stdout.strip()
            out2 = run2.stdout.strip()
            out_diff = run_diff.stdout.strip()

            # Two runs with same seed & epoch produce bit-identical time & random bytes!
            self.assertEqual(out1, out2)
            parts = out1.split("|")
            # time() -> 1712345678, gettimeofday() -> +10ms = 911000us, clock_gettime() -> +20ms = 921000000ns
            self.assertEqual(parts[0], "1712345678")
            self.assertEqual(parts[1], "1712345678.911000")
            self.assertEqual(parts[2], "1712345678.921000000")
            self.assertEqual(parts[3], "16")
            self.assertEqual(len(parts[4]), 32)
            self.assertNotEqual(parts[4], out_diff.split("|")[4])

            # Verify chronological JSONL call log was written
            entries = parse_det_shim_log(log1)
            fns = [e["fn"] for e in entries]
            self.assertEqual(fns, ["time", "gettimeofday", "clock_gettime", "getrandom"])
            self.assertEqual([e["seq"] for e in entries], [0, 1, 2, 3])
            self.assertEqual(entries[3]["hexPrefix"], parts[4])

            # Also verify on real Python binary (`time.time()` + `os.urandom()`)!
            py_env1 = det_shim_env(so_path, epoch_ms=1_700_000_000_500, rng_seed="py-det-seed")
            py_env2 = det_shim_env(so_path, epoch_ms=1_700_000_000_500, rng_seed="py-det-seed")
            py_cmd = [sys.executable, "-c", "import os, time; print(f'{time.time():.3f}|{os.urandom(16).hex()}')"]
            p1 = subprocess.run(py_cmd, env=py_env1, capture_output=True, text=True, check=True).stdout.strip()
            p2 = subprocess.run(py_cmd, env=py_env2, capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(p1, p2)
            self.assertTrue(p1.startswith("1700000000.500|"), p1)


# ===========================================================================
# 4. BinaryFsHost & LoopbackTcpProxy
# ===========================================================================


class TestBinaryFsAndLoopbackTcp(unittest.TestCase):
    def test_binary_fs_read_write_and_semantic_snapshot(self) -> None:
        raw_blob = bytes(range(256))
        with tempfile.TemporaryDirectory(prefix="tinker_binfs_") as tmp:
            host = BinaryFsHost(initial_files={"seed.bin": b"\x00\xff\x10\x20"}, root_dir=tmp)
            r0 = host.read_bytes("./seed.bin")
            self.assertEqual(r0["byteLength"], 4)
            self.assertEqual(r0["sha256"], hashlib.sha256(b"\x00\xff\x10\x20").hexdigest())
            self.assertEqual(base64.b64decode(r0["base64"]), b"\x00\xff\x10\x20")

            b64_blob = base64.b64encode(raw_blob).decode("ascii")
            status, w_res = host.execute("fs.writeBytes", [{"path": "out/payload.bin", "base64": b64_blob}])
            self.assertEqual(status, "fulfilled")
            self.assertEqual(w_res["byteLength"], 256)
            self.assertEqual(w_res["sha256"], hashlib.sha256(raw_blob).hexdigest())
            self.assertEqual((Path(tmp) / "out/payload.bin").read_bytes(), raw_blob)

            snap = host.snapshot()
            ok = compare_binary_fs_snapshots(
                snap,
                {"./seed.bin": b"\x00\xff\x10\x20", "out/payload.bin": raw_blob},
            )
            self.assertTrue(ok["passed"], ok)

            bad = compare_binary_fs_snapshots(snap, {"seed.bin": b"\x00\xff", "out/payload.bin": raw_blob})
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["diffs"][0]["reason"], "content_mismatch")

    def test_loopback_tcp_proxy_line_protocol_via_host_primitives(self) -> None:
        exchanges = [
            {"expect": "PING\r\n", "send": "+PONG\r\n"},
            {"expect_regex": r"^GET\s+mykey", "send": "$5\r\nhello\r\n"},
            {"expect": "QUIT\r\n", "send": "+OK\r\n", "close_after": True},
        ]
        with LoopbackTcpProxy(protocol="line", exchanges=exchanges, greeting="+READY\r\n") as proxy:
            self.assertGreater(proxy.port, 0)
            st, conn = proxy.execute("net.connect", [{"host": proxy.host, "port": proxy.port}])
            self.assertEqual(st, "fulfilled")
            cid = conn["connId"]

            st, g = proxy.execute("net.read", [{"connId": cid, "delimiter": "\n"}])
            self.assertEqual(st, "fulfilled")
            self.assertEqual(g["data"], "+READY\r\n")

            st, w1 = proxy.execute("net.write", [{"connId": cid, "data": "PING\r\n"}])
            self.assertEqual(st, "fulfilled")
            self.assertEqual(w1["bytesWritten"], 6)

            st, r1 = proxy.execute("net.read", [{"connId": cid, "delimiter": "\n"}])
            self.assertEqual(r1["data"], "+PONG\r\n")

            proxy.net_write(cid, "GET mykey\r\n")
            r2_hdr = proxy.net_read(cid, delimiter="\n")
            r2_val = proxy.net_read(cid, delimiter="\n")
            self.assertEqual(r2_hdr["data"] + r2_val["data"], "$5\r\nhello\r\n")

            proxy.net_write(cid, "QUIT\r\n")
            r3 = proxy.net_read(cid, delimiter="\n")
            self.assertEqual(r3["data"], "+OK\r\n")

            st, closed = proxy.execute("net.close", [{"connId": cid}])
            self.assertEqual(st, "fulfilled")
            self.assertTrue(closed["closed"])

    def test_loopback_tcp_proxy_binary_length_prefixed_real_socket(self) -> None:
        def echo_upper_handler(payload: bytes, state: dict) -> bytes:
            return b"ACK:" + payload[::-1]

        with LoopbackTcpProxy(protocol="length_prefixed", handler=echo_upper_handler) as proxy:
            with socket.create_connection((proxy.host, proxy.port), timeout=2.0) as client:
                msg = b"\x01\x02\x03\xff"
                client.sendall(struct.pack("!I", len(msg)) + msg)
                hdr = client.recv(4)
                (resp_len,) = struct.unpack("!I", hdr)
                resp = client.recv(resp_len)
                self.assertEqual(resp, b"ACK:\xff\x03\x02\x01")


# ===========================================================================
# 5. FaultInjector & Counterfactual World Builder
# ===========================================================================


class TestFaultInjectorAndCounterfactuals(unittest.TestCase):
    def test_http_retry_after_503_and_malformed_json_and_timeout(self) -> None:
        happy_world = {
            "id": "world-orders-sync",
            "fs": {"config.json": '{"retries": 2}'},
            "http": [{"method": "GET", "url": "https://api.example.com/orders", "status": 200, "body": '{"ok":true}'}],
        }
        cf_world = build_fault_counterfactual_world(
            happy_world,
            [
                {
                    "kind": "http_status_override",
                    "url_pattern": r"/orders$",
                    "method": "GET",
                    "status": 503,
                    "at_call_index": 0,
                },
                {
                    "kind": "http_status_override",
                    "url_pattern": r"/flaky$",
                    "status": 200,
                    "malformed_json": True,
                    "at_call_index": 0,
                },
                {
                    "kind": "http_status_override",
                    "url_pattern": r"/slow$",
                    "timeout": True,
                    "at_call_index": 0,
                },
            ],
            counterfactual_id_suffix="-fault-503",
        )
        # Happy world untouched
        self.assertEqual(happy_world["id"], "world-orders-sync")
        self.assertNotIn("faultRules", happy_world)
        self.assertEqual(cf_world["id"], "world-orders-sync-fault-503")
        self.assertEqual(cf_world["counterfactual"]["ruleCount"], 3)

        injector = FaultInjector(cf_world["faultRules"])

        # Call #1 (index 0) fails with 503; Call #2 (index 1) retry succeeds (returns None)
        f1 = injector.check_http({"method": "GET", "url": "https://api.example.com/orders"})
        self.assertIsNotNone(f1)
        self.assertEqual(f1["status"], 503)
        f2 = injector.check_http({"method": "GET", "url": "https://api.example.com/orders"})
        self.assertIsNone(f2)

        # Malformed JSON override
        f_mal = injector.check_http({"method": "GET", "url": "https://api.example.com/flaky"})
        self.assertIsNotNone(f_mal)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(f_mal["body"])

        # Timeout override
        f_to = injector.check_http({"method": "GET", "url": "https://api.example.com/slow"})
        self.assertTrue(f_to["timeout"])
        self.assertEqual(f_to["code"], "ETIMEDOUT")

    def test_fs_enoent_eacces_db_proc_and_net_fault_injection(self) -> None:
        injector = FaultInjector(
            [
                {"kind": "fs_enoent", "path": "secret.bin", "at_call_index": 0},
                {"kind": "fs_eacces", "path": "readonly.bin"},
                {"kind": "db_constraint_error", "table": "items", "constraint": "UNIQUE", "at_call_index": 0},
                {"kind": "proc_nonzero_exit", "cmd": "git", "exit_code": 128, "stderr": "fatal: not a git repo\n", "at_call_index": 0},
                {"kind": "net_connection_reset", "op": "net.read", "at_call_index": 0},
            ]
        )

        # BinaryFsHost ENOENT on 1st call, succeeds on 2nd call; EACCES persistent on readonly.bin
        bfs = BinaryFsHost(initial_files={"secret.bin": b"ok", "readonly.bin": b"ro"}, fault_injector=injector)
        st1, err1 = bfs.execute("fs.readBytes", [{"path": "secret.bin"}])
        self.assertEqual(st1, "rejected")
        self.assertEqual(err1["code"], "ENOENT")
        st2, ok2 = bfs.execute("fs.readBytes", [{"path": "secret.bin"}])
        self.assertEqual(st2, "fulfilled")
        self.assertEqual(ok2["byteLength"], 2)
        with self.assertRaises(FaultInjectedError):
            bfs.write_bytes("readonly.bin", b"nope")

        # SqliteDbHost injected constraint error on call #1, succeeds on retry call #2
        with SqliteDbHost({"schema_sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);"}, fault_injector=injector) as db:
            with self.assertRaises(DbConstraintError):
                db.exec("INSERT INTO items (name) VALUES ('a')")
            res = db.exec("INSERT INTO items (name) VALUES ('a')")
            self.assertEqual(res["changes"], 1)

        # ProcExecHost injected nonzero exit
        with ProcExecHost(fault_injector=injector) as proc:
            p_fail = proc.exec({"cmd": "git", "argv": ["status"]})
            self.assertEqual(p_fail["exitCode"], 128)
            self.assertTrue(p_fail["faultInjected"])

        # LoopbackTcpProxy injected ECONNRESET on first net.read
        with LoopbackTcpProxy(protocol="line", exchanges=[{"expect": "HI\n", "send": "BYE\n"}], fault_injector=injector) as proxy:
            conn = proxy.net_connect()
            proxy.net_write(conn["connId"], "HI\n")
            st, net_err = proxy.execute("net.read", [{"connId": conn["connId"], "delimiter": "\n"}])
            self.assertEqual(st, "rejected")
            self.assertEqual(net_err["code"], "ECONNRESET")
            proxy.net_close(conn["connId"])


# ===========================================================================
# 6. Causal-DAG / Commutative-Effect Grader (`causal_dag.py`)
# ===========================================================================


class TestCausalDagGrader(unittest.TestCase):
    def test_settlement_and_outcome_semantics(self) -> None:
        read = {"operation": "fs.readText", "arguments": ["a.txt"], "result": "data"}
        self.assertTrue(effects_semantically_match({**read, "status": "fulfilled"}, read))
        self.assertFalse(effects_semantically_match({**read, "status": "rejected"}, read))
        self.assertFalse(effects_semantically_match({**read, "result": "different"}, read))
        self.assertFalse(effects_semantically_match({"operation": read["operation"], "arguments": read["arguments"]}, read))
        get = {"operation": "http.get", "arguments": ["http://x/api"]}
        http_actual = {**get, "result": {"status": 200, "body": '{"b":2,"a":1}', "headers": {"X-Id": "1", "Content-Length": "13"}}}
        http_expected = {**get, "result": {"status": 200, "body": '{"a":1,"b":2}', "headers": {"x-id": "1"}}}
        self.assertTrue(effects_semantically_match(http_actual, http_expected))
        self.assertFalse(effects_semantically_match(
            {**http_actual, "result": {**http_actual["result"], "status": 503}}, http_expected,
        ))

    def test_reordered_long_trace_does_not_depend_on_python_recursion_limit(self) -> None:
        expected = [{"operation": "fs.readText", "arguments": [f"{i}.txt"]} for i in range(1100)]
        result = grade_causal_effect_trace(expected[::-1], expected)
        self.assertTrue(result["passed"])
        self.assertEqual(result["mapping"], list(reversed(range(1100))))

    def test_accepts_commutative_concurrent_reads_and_disjoint_writes(self) -> None:
        expected = [
            {"operation": "env.get", "arguments": ["API_TOKEN"]},
            {"operation": "fs.readText", "arguments": ["./config.json"]},
            {"operation": "code.load", "arguments": ["src/app.py"]},
            {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.test/users", "headers": {"Accept": "application/json"}}]},
            {"operation": "fs.writeText", "arguments": ["out/a.txt", "AAA"]},
            {"operation": "fs.writeText", "arguments": ["out/b.txt", "BBB"]},
            {"operation": "db.exec", "arguments": [{"sql": "INSERT INTO users (name) VALUES (?)", "params": ["alice"]}]},
            {"operation": "db.exec", "arguments": [{"sql": "INSERT INTO logs (msg) VALUES (?)", "params": ["ok"]}]},
            {"operation": "http.request", "arguments": [{"method": "POST", "url": "https://api.test/a", "headers": {"Content-Type": "application/json; charset=utf-8"}, "body": '{"k":1,"m":2}'}]},
            {"operation": "http.request", "arguments": [{"method": "POST", "url": "https://api.test/b", "body": '{"z":9}'}]},
        ]
        # Concurrent goroutine/async execution reorders ALL disjoint reads & disjoint writes,
        # plus uses different JSON key order, header casing, normalized path, and SQL whitespace!
        actual = [
            {"operation": "fs.writeText", "arguments": ["./out/b.txt", "BBB"]},
            {"operation": "http.request", "arguments": [{"method": "post", "url": "https://api.test/b", "headers": {"content-type": "text/plain"}, "body": '{ "z": 9 }'}]},
            {"operation": "db.exec", "arguments": [{"sql": "INSERT   INTO   logs (msg) VALUES (?);", "params": ["ok"]}]},
            {"operation": "code.load", "arguments": ["src/app.py"]},
            {"operation": "http.get", "arguments": [{"url": "https://api.test/users", "headers": {"accept": "APPLICATION/JSON"}}]},
            {"operation": "fs.readText", "arguments": ["config.json"]},
            {"operation": "db.exec", "arguments": [{"sql": "INSERT INTO users (name) VALUES (?)", "params": ["alice"]}]},
            {"operation": "fs.writeText", "arguments": ["out/a.txt", "AAA"]},
            {"operation": "http.request", "arguments": [{"method": "POST", "url": "https://api.test/a", "headers": {"content-type": "application/json"}, "body": '{"m": 2, "k": 1}'}]},
            {"operation": "env.get", "arguments": ["API_TOKEN"]},
        ]

        grade = grade_causal_effect_trace(actual, expected)
        self.assertTrue(grade["passed"], grade)
        self.assertEqual(grade["matched_count"], len(expected))
        self.assertEqual(grade["expected_count"], len(expected))
        self.assertIsNone(grade["first_violation"])
        self.assertEqual(grade["causal_dag_edges"], [])

    def test_rejects_fs_raw_and_waw_causal_violations(self) -> None:
        expected = [
            {"operation": "fs.writeText", "arguments": ["data.txt", "v1"]},
            {"operation": "fs.readText", "arguments": ["data.txt"]},
            {"operation": "fs.unlink", "arguments": ["data.txt"]},
        ]
        _, edges = build_causal_dag(expected)
        self.assertEqual(edges, [(0, 1), (1, 2)])

        # Reading before writing MUST be rejected!
        bad_read_first = [
            {"operation": "fs.readText", "arguments": ["data.txt"]},
            {"operation": "fs.writeText", "arguments": ["data.txt", "v1"]},
            {"operation": "fs.unlink", "arguments": ["data.txt"]},
        ]
        res = grade_causal_effect_trace(bad_read_first, expected)
        self.assertFalse(res["passed"])
        self.assertEqual(res["first_violation"]["kind"], "causal_order_violation")
        self.assertEqual(res["first_violation"]["missingPredecessors"], [0])

        # Unlinking before reading MUST be rejected!
        bad_unlink_early = [
            {"operation": "fs.writeText", "arguments": ["data.txt", "v1"]},
            {"operation": "fs.unlink", "arguments": ["data.txt"]},
            {"operation": "fs.readText", "arguments": ["data.txt"]},
        ]
        res2 = grade_causal_effect_trace(bad_unlink_early, expected)
        self.assertFalse(res2["passed"])
        self.assertEqual(res2["first_violation"]["kind"], "causal_order_violation")

    def test_enforces_net_socket_lifecycle_and_allows_independent_connections(self) -> None:
        expected = [
            {"operation": "net.connect", "arguments": [{"host": "127.0.0.1", "port": 9000}], "result": {"connId": "c1"}},
            {"operation": "net.write", "arguments": [{"connId": "c1", "data": "PING\n"}]},
            {"operation": "net.read", "arguments": [{"connId": "c1", "encoding": "utf-8"}]},
            {"operation": "net.close", "arguments": [{"connId": "c1"}]},
            {"operation": "env.get", "arguments": ["HOST"]},
        ]
        # Reordering independent env.get earlier is valid
        valid_reordered = [expected[4], expected[0], expected[1], expected[2], expected[3]]
        self.assertTrue(grade_causal_effect_trace(valid_reordered, expected)["passed"])

        # Closing socket BEFORE writing MUST fail!
        bad_close_before_write = [expected[0], expected[3], expected[1], expected[2], expected[4]]
        bad = grade_causal_effect_trace(bad_close_before_write, expected)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["first_violation"]["kind"], "causal_order_violation")
        self.assertIn(1, bad["first_violation"]["missingPredecessors"])

    def test_enforces_db_same_table_time_sleep_rand_stream_and_proc_barrier(self) -> None:
        # 1. DB RAW on same table: db.exec(users) -> db.query(users)
        db_expected = [
            {"operation": "db.exec", "arguments": [{"sql": "INSERT INTO users (id) VALUES (1)"}]},
            {"operation": "db.query", "arguments": [{"sql": "SELECT * FROM users"}]},
        ]
        self.assertFalse(grade_causal_effect_trace([db_expected[1], db_expected[0]], db_expected)["passed"])

        # 2. time.sleep -> time.now strict order
        time_expected = [
            {"operation": "time.sleep", "arguments": [{"ms": 500}]},
            {"operation": "time.now", "arguments": []},
        ]
        self.assertFalse(grade_causal_effect_trace([time_expected[1], time_expected[0]], time_expected)["passed"])

        # 3. rand.bytes strict stream order
        rand_expected = [
            {"operation": "rand.bytes", "arguments": [{"n": 8, "encoding": "hex"}]},
            {"operation": "rand.bytes", "arguments": [{"n": 16, "encoding": "hex"}]},
        ]
        self.assertFalse(grade_causal_effect_trace([rand_expected[1], rand_expected[0]], rand_expected)["passed"])

        # 4. proc.exec barrier by default vs pure override
        proc_expected = [
            {"operation": "fs.readText", "arguments": ["a.txt"]},
            {"operation": "proc.exec", "arguments": [{"cmd": "helper", "argv": ["--check"]}]},
            {"operation": "env.get", "arguments": ["FOO"]},
        ]
        swapped = [proc_expected[2], proc_expected[1], proc_expected[0]]
        # Rejected by default (proc.exec is a barrier)
        self.assertFalse(grade_causal_effect_trace(swapped, proc_expected)["passed"])
        # Accepted when helper is explicitly marked pure!
        self.assertTrue(grade_causal_effect_trace(swapped, proc_expected, pure_proc_commands=["helper"])["passed"])

    def test_duplicate_effects_around_mutation_and_semantic_matcher(self) -> None:
        # Read a.txt -> Write a.txt -> Read a.txt: must respect causal ordering even with duplicate reads
        expected = [
            {"operation": "fs.readText", "arguments": ["a.txt"]},
            {"operation": "fs.writeText", "arguments": ["a.txt", "next"]},
            {"operation": "fs.readText", "arguments": ["a.txt"]},
            {"operation": "env.get", "arguments": ["K"]},
        ]
        valid = [expected[0], expected[3], expected[1], expected[2]]
        self.assertTrue(grade_causal_effect_trace(valid, expected)["passed"])

        # Two reads before the write violates causal DAG!
        invalid = [expected[0], expected[2], expected[1], expected[3]]
        res = grade_causal_effect_trace(invalid, expected)
        self.assertFalse(res["passed"])
        self.assertEqual(res["first_violation"]["kind"], "causal_order_violation")

        # Direct semantic matcher sanity checks
        self.assertTrue(
            effects_semantically_match(
                {"op": "http.request", "args": [{"method": "post", "url": "http://x/api", "headers": {"X-Id": "1", "Content-Type": "application/json; charset=utf-8"}, "body": '{"b":2,"a":1}'}]},
                {"operation": "http.request", "arguments": [{"method": "POST", "url": "http://x/api", "headers": {"x-id": "1", "content-type": "application/json"}, "body": '{"a": 1, "b": 2}'}]},
            )
        )

    def test_readdir_vs_child_write_db_tx_barrier_two_sockets_and_length_mismatches(self) -> None:
        # fs.writeText("dir/a.txt") -> fs.readdir("dir") has a strict causal edge
        dir_expected = [
            {"operation": "fs.writeText", "arguments": ["dir/a.txt", "1"]},
            {"operation": "fs.readdir", "arguments": ["dir"]},
        ]
        self.assertFalse(grade_causal_effect_trace([dir_expected[1], dir_expected[0]], dir_expected)["passed"])

        # Two independent TCP connections can interleave freely while each stays ordered
        two_conns = [
            {"operation": "net.connect", "arguments": [{"host": "127.0.0.1", "port": 1001}], "result": {"connId": "c1"}},
            {"operation": "net.write", "arguments": [{"connId": "c1", "data": "A"}]},
            {"operation": "net.connect", "arguments": [{"host": "127.0.0.1", "port": 1002}], "result": {"connId": "c2"}},
            {"operation": "net.write", "arguments": [{"connId": "c2", "data": "B"}]},
        ]
        interleaved = [two_conns[2], two_conns[0], two_conns[3], two_conns[1]]
        self.assertTrue(grade_causal_effect_trace(interleaved, two_conns)["passed"])

        # DB transaction barrier serializes BEGIN -> INSERT -> COMMIT -> SELECT
        tx_expected = [
            {"operation": "db.exec", "arguments": [{"sql": "BEGIN"}]},
            {"operation": "db.exec", "arguments": [{"sql": "INSERT INTO t (x) VALUES (1)"}]},
            {"operation": "db.exec", "arguments": [{"sql": "COMMIT"}]},
            {"operation": "db.query", "arguments": [{"sql": "SELECT * FROM other_tbl"}]},
        ]
        bad_tx = [tx_expected[0], tx_expected[1], tx_expected[3], tx_expected[2]]
        self.assertFalse(grade_causal_effect_trace(bad_tx, tx_expected)["passed"])

        # Truncated trace -> missing_expected_effect; extra trace -> unexpected_or_mismatched_effect
        trunc = grade_causal_effect_trace(dir_expected[:1], dir_expected)
        self.assertFalse(trunc["passed"])
        self.assertEqual(trunc["first_violation"]["kind"], "missing_expected_effect")

        extra = grade_causal_effect_trace(
            dir_expected + [{"operation": "env.get", "arguments": ["EXTRA"]}],
            dir_expected,
        )
        self.assertFalse(extra["passed"])
        self.assertEqual(extra["first_violation"]["kind"], "unexpected_or_mismatched_effect")

    def test_fs_write_text_and_world_matches_semantic_json(self) -> None:
        from tinker_multilang.reactive import world_matches

        expected = {
            "operation": "fs.writeText",
            "arguments": [{"path": "out/report.json", "content": '{"a":1,"b":true}\n'}],
        }
        # Pretty-printed, reordered keys, no trailing newline -> semantic PASS
        actual_ok = {
            "operation": "fs.writeText",
            "arguments": [{"path": "./out/report.json", "content": '{\n  "b": true,\n  "a": 1\n}'}],
        }
        self.assertTrue(effects_semantically_match(actual_ok, expected))
        # Wrong value -> strict FAIL
        actual_bad = {
            "operation": "fs.writeText",
            "arguments": [{"path": "out/report.json", "content": '{"a":2,"b":true}\n'}],
        }
        self.assertFalse(effects_semantically_match(actual_bad, expected))
        # Non-JSON file stays byte-exact
        self.assertFalse(
            effects_semantically_match(
                {"operation": "fs.writeText", "arguments": [{"path": "out/a.txt", "content": "hi"}]},
                {"operation": "fs.writeText", "arguments": [{"path": "out/a.txt", "content": "hi\n"}]},
            )
        )
        # world_matches canonicalizes valid .json FS entries while preserving exact compare for non-JSON/truncated files
        self.assertTrue(
            world_matches(
                {"fs": {"out/report.json": '{"b": true, "a": 1}', "raw.json": '{"trunc":'}, "browser": {}},
                {"fs": {"out/report.json": '{"a":1,"b":true}\n', "raw.json": '{"trunc":'}, "browser": {}},
            )
        )
        self.assertFalse(
            world_matches(
                {"fs": {"out/report.json": '{"a":2,"b":true}'}, "browser": {}},
                {"fs": {"out/report.json": '{"a":1,"b":true}\n'}, "browser": {}},
            )
        )

    def test_proc_subagent_recursion_depth_guard(self) -> None:
        with ProcExecHost(
            in_repo_programs=["loop.py"],
            subagent_runner=lambda spec: {"exitCode": 0, "stdout": "", "stderr": ""},
            recursion_depth=2,
            max_recursion_depth=2,
        ) as host:
            with self.assertRaises(RecursionError):
                host.exec({"cmd": "python3", "argv": ["loop.py"]})


if __name__ == "__main__":
    unittest.main()
