"""Comprehensive live unit tests for Environment & Capture v2 Extended Host Effects
(`training/tinker_multilang/effects_v2_ext.py`).

Covers all 6 real-world host primitives:
  1. PosixFsExtHost + parse_strace_posix_ext_events
  2. SignalDeadlineHost
  3. MessageQueueHost
  4. StreamingIoHost
  5. NetHttpExtHost
  6. FullStackSessionHost (+ ExtendedHostRouter)
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest

from tinker_multilang.effects_v2_ext import (
    ExtendedHostRouter,
    FullStackSessionHost,
    MessageQueueHost,
    NetHttpExtHost,
    PosixFsExtHost,
    SignalDeadlineHost,
    StreamingIoHost,
    parse_strace_posix_ext_events,
)


class TestPosixFsExtHost(unittest.TestCase):
    def test_atomic_temp_write_rename_stat_chmod_and_symlink(self) -> None:
        with PosixFsExtHost(initial_files={"config/app.json": '{"v": 1}\n'}) as fs:
            # Stat existing & missing files
            st_orig = fs.call("fs.stat", {"path": "config/app.json"})
            self.assertTrue(st_orig["exists"])
            self.assertTrue(st_orig["isFile"])
            self.assertFalse(st_orig["isDir"])
            self.assertFalse(st_orig["isSymlink"])
            self.assertEqual(st_orig["size"], len(b'{"v": 1}\n'))
            self.assertIsInstance(st_orig["mtimeMs"], int)

            st_dir = fs.call("fs.stat", {"path": "config"})
            self.assertTrue(st_dir["exists"])
            self.assertTrue(st_dir["isDir"])

            st_missing = fs.call("fs.stat", {"path": "config/does-not-exist.json"})
            self.assertFalse(st_missing["exists"])
            self.assertIsNone(st_missing["modeOctal"])

            # Real atomic temp-write-then-rename workflow
            fs.call("fs.writeText", {"path": "config/app.json.tmp", "content": '{"v": 2, "atomic": true}\n'})
            ren = fs.call("fs.rename", {"src": "config/app.json.tmp", "dst": "config/app.json"})
            self.assertTrue(ren["ok"])
            self.assertFalse(fs.call("fs.stat", {"path": "config/app.json.tmp"})["exists"])
            self.assertEqual(
                json.loads(fs.call("fs.readText", {"path": "config/app.json"})["content"]),
                {"v": 2, "atomic": True},
            )

            # Real POSIX chmod
            ch = fs.call("fs.chmod", {"path": "config/app.json", "modeOctal": "0600"})
            self.assertTrue(ch["ok"])
            self.assertEqual(ch["modeOctal"], "0600")
            self.assertEqual(fs.call("fs.stat", {"path": "config/app.json"})["modeOctal"], "0600")

            # Valid workspace-contained symlink
            sym = fs.call("fs.symlink", {"target": "app.json", "linkPath": "config/current.json"})
            self.assertTrue(sym["ok"])

            st_link_nofollow = fs.call("fs.stat", {"path": "config/current.json", "followSymlinks": False})
            self.assertTrue(st_link_nofollow["exists"])
            self.assertTrue(st_link_nofollow["isSymlink"])
            self.assertFalse(st_link_nofollow["isFile"])
            self.assertEqual(st_link_nofollow["target"], "app.json")

            st_link_follow = fs.call("fs.stat", {"path": "config/current.json", "followSymlinks": True})
            self.assertTrue(st_link_follow["exists"])
            self.assertTrue(st_link_follow["isFile"])
            self.assertFalse(st_link_follow["isSymlink"])
            self.assertEqual(st_link_follow["modeOctal"], "0600")

            # Path traversal & symlink escape MUST be rejected!
            with self.assertRaises(PermissionError):
                fs.call("fs.symlink", {"target": "/etc/passwd", "linkPath": "config/evil_abs"})
            with self.assertRaises(PermissionError):
                fs.call("fs.symlink", {"target": "../../outside.txt", "linkPath": "config/evil_rel"})
            with self.assertRaises(PermissionError):
                fs.call("fs.stat", {"path": "../../etc/passwd"})
            with self.assertRaises(PermissionError):
                fs.call("fs.rename", {"src": "config/app.json", "dst": "../escape.json"})

    def test_real_flock_shared_exclusive_conflict_and_unlock(self) -> None:
        with PosixFsExtHost() as fs:
            # Two shared locks succeed simultaneously
            sh1 = fs.call("fs.lock", {"path": "locks/db.lock", "mode": "shared", "nonBlocking": True})
            sh2 = fs.call("fs.lock", {"path": "locks/db.lock", "mode": "shared", "nonBlocking": True})
            self.assertTrue(sh1["acquired"])
            self.assertTrue(sh2["acquired"])
            self.assertNotEqual(sh1["handleId"], sh2["handleId"])

            # Exclusive lock conflicts while shared locks are held
            ex_fail = fs.call("fs.lock", {"path": "locks/db.lock", "mode": "exclusive", "nonBlocking": True})
            self.assertFalse(ex_fail["acquired"])
            self.assertIsNone(ex_fail["handleId"])

            # Unlock first shared lock -> exclusive still conflicts until second is unlocked
            self.assertTrue(fs.call("fs.unlock", {"handleId": sh1["handleId"]})["ok"])
            ex_fail2 = fs.call("fs.lock", {"path": "locks/db.lock", "mode": "exclusive", "nonBlocking": True})
            self.assertFalse(ex_fail2["acquired"])

            # Unlock second shared lock -> exclusive now acquires
            self.assertTrue(fs.call("fs.unlock", {"handleId": sh2["handleId"]})["ok"])
            ex_ok = fs.call("fs.lock", {"path": "locks/db.lock", "mode": "exclusive", "nonBlocking": True})
            self.assertTrue(ex_ok["acquired"])
            self.assertIsNotNone(ex_ok["handleId"])

            # While exclusive lock is held, both shared and exclusive non-blocking locks fail
            self.assertFalse(
                fs.call("fs.lock", {"path": "locks/db.lock", "mode": "shared", "nonBlocking": True})["acquired"]
            )
            self.assertFalse(
                fs.call("fs.lock", {"path": "locks/db.lock", "mode": "exclusive", "nonBlocking": True})["acquired"]
            )

            # Unlock exclusive lock and double-unlock returns ok=False cleanly
            self.assertTrue(fs.call("fs.unlock", {"handleId": ex_ok["handleId"]})["ok"])
            self.assertFalse(fs.call("fs.unlock", {"handleId": ex_ok["handleId"]})["ok"])

            # Re-acquiring exclusive lock succeeds after unlock
            ex_again = fs.call("fs.lock", {"path": "locks/db.lock", "mode": "exclusive", "nonBlocking": True})
            self.assertTrue(ex_again["acquired"])
            self.assertEqual(len(fs.snapshot()["activeLocks"]), 1)

    def test_parse_strace_posix_ext_events_chronological(self) -> None:
        ws = "/tmp/sandbox_ws"
        strace_log = "\n".join(
            [
                # System noise outside workspace -> must be ignored
                '1001 1700000000.001000 newfstatat(AT_FDCWD, "/etc/ld.so.cache", {st_mode=S_IFREG|0644}, 0) = 0 <0.000010>',
                '1001 1700000000.002000 chdir("/tmp/sandbox_ws") = 0 <0.000008>',
                # 1. stat missing config
                '1001 1700000000.010000 newfstatat(AT_FDCWD, "cfg/live.json", 0x7ffc, 0) = -1 ENOENT (No such file or directory) <0.000011>',
                # 2. open lockfile + flock exclusive
                '1001 1700000000.020000 openat(AT_FDCWD, "run/worker.lock", O_RDWR|O_CREAT, 0644) = 4 <0.000015>',
                '1001 1700000000.021000 flock(4, LOCK_EX|LOCK_NB) = 0 <0.000009>',
                # 3. concurrent child pid fails non-blocking flock with EAGAIN (and split unfinished/resumed!)
                '1002 1700000000.025000 flock(5</tmp/sandbox_ws/run/worker.lock>, <unfinished ...>',
                '1001 1700000000.030000 fchmodat(AT_FDCWD, "bin/deploy.sh", 0755) = 0 <0.000010>',
                '1002 1700000000.032000 <... flock resumed> LOCK_EX|LOCK_NB) = -1 EAGAIN (Resource temporarily unavailable) <0.007000>',
                # 4. atomic renameat2
                '1001 1700000000.040000 renameat2(AT_FDCWD, "cfg/live.json.tmp", AT_FDCWD, "cfg/live.json", 0) = 0 <0.000020>',
                # 5. symlinkat + lstat/newfstatat AT_SYMLINK_NOFOLLOW
                '1001 1700000000.050000 symlinkat("live.json", AT_FDCWD, "cfg/active.json") = 0 <0.000012>',
                '1001 1700000000.055000 newfstatat(AT_FDCWD, "cfg/active.json", {st_mode=S_IFLNK|0777}, AT_SYMLINK_NOFOLLOW) = 0 <0.000008>',
                # 6. unlock
                '1001 1700000000.060000 flock(4, LOCK_UN) = 0 <0.000007>',
            ]
        )

        events = parse_strace_posix_ext_events(strace_log, ws)
        ops = [e["operation"] for e in events]
        self.assertEqual(
            ops,
            [
                "fs.stat",
                "fs.lock",
                "fs.lock",
                "fs.chmod",
                "fs.rename",
                "fs.symlink",
                "fs.stat",
                "fs.unlock",
            ],
        )
        # Verify parsed payloads
        self.assertEqual(events[0]["args"], {"path": "cfg/live.json", "followSymlinks": True, "exists": False})
        self.assertEqual(
            events[1]["args"],
            {"path": "run/worker.lock", "mode": "exclusive", "nonBlocking": True, "acquired": True},
        )
        self.assertEqual(
            events[2]["args"],
            {"path": "run/worker.lock", "mode": "exclusive", "nonBlocking": True, "acquired": False},
        )
        self.assertEqual(events[2]["pid"], 1002)
        self.assertEqual(events[3]["args"], {"path": "bin/deploy.sh", "modeOctal": "0755"})
        self.assertEqual(events[4]["args"], {"src": "cfg/live.json.tmp", "dst": "cfg/live.json"})
        self.assertEqual(events[5]["args"], {"target": "live.json", "linkPath": "cfg/active.json"})
        self.assertEqual(events[6]["args"], {"path": "cfg/active.json", "followSymlinks": False, "exists": True})
        self.assertEqual(events[7]["args"], {"path": "run/worker.lock"})

    def test_parse_strace_non_at_syscalls(self) -> None:
        ws = "/work/proj"
        log = "\n".join(
            [
                'stat("/work/proj/a.txt", {st_mode=S_IFREG|0644}) = 0',
                'lstat("/work/proj/link.txt", {st_mode=S_IFLNK|0777}) = 0',
                'chmod("/work/proj/a.txt", 0640) = 0',
                'symlink("a.txt", "/work/proj/link2.txt") = 0',
                'rename("/work/proj/a.txt", "/work/proj/b.txt") = 0',
            ]
        )
        evs = parse_strace_posix_ext_events(log, ws)
        self.assertEqual(
            [(e["operation"], e["args"]) for e in evs],
            [
                ("fs.stat", {"path": "a.txt", "followSymlinks": True, "exists": True}),
                ("fs.stat", {"path": "link.txt", "followSymlinks": False, "exists": True}),
                ("fs.chmod", {"path": "a.txt", "modeOctal": "0640"}),
                ("fs.symlink", {"target": "a.txt", "linkPath": "link2.txt"}),
                ("fs.rename", {"src": "a.txt", "dst": "b.txt"}),
            ],
        )


class TestSignalDeadlineHost(unittest.TestCase):
    def test_deadline_expiry_and_scheduled_sigterm_graceful_cleanup(self) -> None:
        sd = SignalDeadlineHost(initial_time_ms=1000)
        reg = sd.call("proc.onSignal", {"signals": ["SIGTERM", "SIGINT"]})
        self.assertEqual(reg["registered"], ["SIGTERM", "SIGINT"])

        # Schedule SIGTERM at host step 3, and SIGINT at virtual timestamp 1600ms
        sd.schedule_signal("SIGTERM", at_step=3)
        sd.schedule_signal("SIGINT", at_ms=1600)

        dl = sd.call("ctx.deadline", {"id": "req-1", "timeoutMs": 500})
        self.assertEqual(dl["deadlineMs"], 1500)

        # Before expiry
        sd.advance_time(200)
        chk1 = sd.call("ctx.check", {"id": "req-1"})
        self.assertFalse(chk1["cancelled"])
        self.assertIsNone(chk1["reason"])
        self.assertEqual(chk1["remainingMs"], 300)

        # Simulate worker holding a real lockfile + uncommitted SQLite transaction
        with PosixFsExtHost() as fs:
            db = sqlite3.connect(":memory:")
            db.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, status TEXT)")
            db.commit()

            lk = fs.call("fs.lock", {"path": "worker.lock", "mode": "exclusive"})
            self.assertTrue(lk["acquired"])
            db.execute("BEGIN")
            db.execute("INSERT INTO jobs (id, status) VALUES (1, 'in_progress')")

            cleaned_up = False
            for _ in range(5):
                sd.advance_step(1)
                sig_res = sd.call("proc.pollSignal")
                if sig_res["signal"] == "SIGTERM":
                    self.assertEqual(sig_res["atStep"], 3)
                    # Graceful shutdown: rollback DB, flush checkpoint, unlock lockfile
                    db.rollback()
                    fs.call("fs.writeText", {"path": "shutdown.chk", "content": "graceful:SIGTERM"})
                    fs.call("fs.unlock", {"handleId": lk["handleId"]})
                    cleaned_up = True
                    break

            self.assertTrue(cleaned_up)
            # Verify DB rolled back cleanly, checkpoint flushed, and lockfile released
            self.assertEqual(db.execute("SELECT * FROM jobs").fetchall(), [])
            self.assertEqual(fs.call("fs.readText", {"path": "shutdown.chk"})["content"], "graceful:SIGTERM")
            self.assertEqual(fs.snapshot()["activeLocks"], [])
            db.close()

        # Now advance past deadline (1200 + 350 = 1550 >= 1500)
        sd.advance_time(350)
        chk2 = sd.call("ctx.check", {"id": "req-1"})
        self.assertTrue(chk2["cancelled"])
        self.assertEqual(chk2["reason"], "deadline_exceeded")
        self.assertEqual(chk2["remainingMs"], 0)

        # Advance to 1600ms -> time-scheduled SIGINT fires
        sd.advance_time(50)
        sig2 = sd.call("proc.pollSignal")
        self.assertEqual(sig2["signal"], "SIGINT")
        self.assertIsNone(sd.call("proc.pollSignal")["signal"])

    def test_cancel_on_signal_and_explicit_cancel(self) -> None:
        sd = SignalDeadlineHost()
        sd.call("proc.onSignal", {"signals": ["SIGTERM"]})
        sd.call("ctx.deadline", {"id": "coupled", "timeoutMs": 1000, "cancelOnSignal": True})
        sd.call("ctx.deadline", {"id": "manual", "timeoutMs": 1000})

        sd.call("ctx.cancel", {"id": "manual", "reason": "user_abort"})
        self.assertEqual(
            sd.call("ctx.check", {"id": "manual"}),
            {"cancelled": True, "reason": "user_abort", "remainingMs": 0},
        )
        self.assertFalse(sd.call("ctx.check", {"id": "coupled"})["cancelled"])
        sd.schedule_signal("SIGTERM", at_step=2)
        sd.advance_step(2)
        chk = sd.call("ctx.check", {"id": "coupled"})
        self.assertTrue(chk["cancelled"])
        self.assertEqual(chk["reason"], "signal:SIGTERM")


class TestMessageQueueHost(unittest.TestCase):
    def test_publish_recv_nack_redeliver_to_dlq(self) -> None:
        mq = MessageQueueHost(max_attempts=3)
        pub = mq.call(
            "mq.publish",
            {"topic": "orders", "body": {"orderId": 42}, "headers": {"trace": "t-1"}},
        )
        msg_id = pub["messageId"]

        # Attempt 1 -> nack with requeue
        r1 = mq.call("mq.recv", {"topic": "orders", "maxMessages": 1})
        self.assertEqual(len(r1["messages"]), 1)
        m1 = r1["messages"][0]
        self.assertEqual(m1["messageId"], msg_id)
        self.assertEqual(m1["attempt"], 1)
        n1 = mq.call("mq.nack", {"receiptHandle": m1["receiptHandle"], "requeue": True, "reason": "transient_503"})
        self.assertEqual(n1, {"ok": True, "movedToDlq": False})

        # Attempt 2 -> nack with requeue
        m2 = mq.call("mq.recv", {"topic": "orders"})["messages"][0]
        self.assertEqual(m2["attempt"], 2)
        n2 = mq.call("mq.nack", {"receiptHandle": m2["receiptHandle"], "requeue": True, "reason": "transient_503"})
        self.assertEqual(n2, {"ok": True, "movedToDlq": False})

        # Attempt 3 (== max_attempts) -> nack routes to DLQ!
        m3 = mq.call("mq.recv", {"topic": "orders"})["messages"][0]
        self.assertEqual(m3["attempt"], 3)
        n3 = mq.call("mq.nack", {"receiptHandle": m3["receiptHandle"], "requeue": True, "reason": "poison_pill"})
        self.assertEqual(n3, {"ok": True, "movedToDlq": True})

        # Queue is now empty, inFlight empty, DLQ has the poison message
        self.assertEqual(mq.call("mq.recv", {"topic": "orders"})["messages"], [])
        snap = mq.snapshot()
        self.assertEqual(snap["topics"]["orders"], [])
        self.assertEqual(snap["inFlight"], [])
        self.assertEqual(snap["acked"], [])
        self.assertEqual(len(snap["dlq"]), 1)
        self.assertEqual(snap["dlq"][0]["messageId"], msg_id)
        self.assertEqual(snap["dlq"][0]["attempts"], 3)
        self.assertEqual(snap["dlq"][0]["reason"], "poison_pill")

    def test_duplicate_delivery_chaos_and_dedup_key_idempotency(self) -> None:
        mq = MessageQueueHost(max_attempts=3, duplicate_delivery=True)
        # Producer dedupKey prevents double-enqueue
        p1 = mq.call("mq.publish", {"topic": "payments", "body": {"amt": 100}, "dedupKey": "pay-99"})
        p2 = mq.call("mq.publish", {"topic": "payments", "body": {"amt": 100}, "dedupKey": "pay-99"})
        self.assertEqual(p1["messageId"], p2["messageId"])

        # Consumer sees duplicate delivery chaos for the single published message
        applied_total = 0
        seen_ids: set[str] = set()
        deliveries = 0
        while True:
            batch = mq.call("mq.recv", {"topic": "payments", "maxMessages": 1})["messages"]
            if not batch:
                break
            msg = batch[0]
            deliveries += 1
            if msg["messageId"] not in seen_ids:
                seen_ids.add(msg["messageId"])
                applied_total += msg["body"]["amt"]
            self.assertTrue(mq.call("mq.ack", {"receiptHandle": msg["receiptHandle"]})["ok"])

        # Delivered twice due to chaos, but idempotent consumer applied payment exactly once
        self.assertEqual(deliveries, 2)
        self.assertEqual(applied_total, 100)

        snap = mq.snapshot()
        self.assertEqual(snap["topics"]["payments"], [])
        self.assertEqual(snap["inFlight"], [])
        self.assertEqual(snap["dlq"], [])
        self.assertEqual(len(snap["acked"]), 1)
        self.assertEqual(snap["acked"][0]["messageId"], p1["messageId"])
        self.assertEqual(snap["acked"][0]["ackCount"], 2)

    def test_visibility_timeout_redelivery(self) -> None:
        mq = MessageQueueHost(max_attempts=2, visibility_timeout_ms=5000)
        mq.call("mq.publish", {"topic": "jobs", "body": "task-a"})
        first = mq.call("mq.recv", {"topic": "jobs"})["messages"][0]
        self.assertEqual(first["attempt"], 1)
        # Still invisible at t=4000
        mq.advance_time(4000)
        self.assertEqual(mq.call("mq.recv", {"topic": "jobs"})["messages"], [])
        # Visible again at t=5000
        mq.advance_time(1000)
        second = mq.call("mq.recv", {"topic": "jobs"})["messages"][0]
        self.assertEqual(second["attempt"], 2)
        self.assertTrue(mq.call("mq.ack", {"receiptHandle": second["receiptHandle"]})["ok"])
        self.assertEqual(len(mq.snapshot()["acked"]), 1)


class TestStreamingIoHost(unittest.TestCase):
    def test_sse_stream_parsing(self) -> None:
        sse_wire = (
            ": keep-alive heartbeat\n\n"
            "id: ev-1\n"
            "event: token\n"
            "data: hello\n"
            "data: world\n\n"
            "data: default-event-payload\n\n"
            "id: ev-3\n"
            "event: done\n"
            "data: [DONE]\n\n"
        )
        host = StreamingIoHost(sse_streams={"https://api.local/events": sse_wire})
        sid = host.call("stream.open", {"kind": "http_sse", "target": "https://api.local/events"})["streamId"]

        c1 = host.call("stream.readChunk", {"streamId": sid})
        self.assertEqual(c1, {"data": "hello\nworld", "eof": False, "eventType": "token", "eventId": "ev-1"})

        c2 = host.call("stream.readChunk", {"streamId": sid})
        self.assertEqual(
            c2, {"data": "default-event-payload", "eof": False, "eventType": "message", "eventId": "ev-1"}
        )

        c3 = host.call("stream.readChunk", {"streamId": sid})
        self.assertEqual(c3, {"data": "[DONE]", "eof": False, "eventType": "done", "eventId": "ev-3"})

        c4 = host.call("stream.readChunk", {"streamId": sid})
        self.assertTrue(c4["eof"])
        self.assertEqual(c4["data"], "")

        closed = host.call("stream.close", {"streamId": sid})
        self.assertTrue(closed["ok"])
        self.assertEqual(
            closed["totalBytesRead"],
            len("hello\nworld".encode()) + len("default-event-payload".encode()) + len("[DONE]".encode()),
        )
        self.assertEqual(closed["totalBytesWritten"], 0)

    def test_chunked_ndjson_file_read_write_and_pipe(self) -> None:
        with tempfile.TemporaryDirectory(prefix="stream_io_test_") as td:
            host = StreamingIoHost(root_dir=td)
            records = [
                {"id": 1, "msg": "alpha"},
                {"id": 2, "msg": "café"},
                {"id": 3, "msg": "omega"},
            ]
            ndjson_lines = [json.dumps(r, ensure_ascii=False) + "\n" for r in records]

            # Write NDJSON in chunks
            wsid = host.call("stream.open", {"kind": "file", "target": "logs/events.ndjson", "chunkSize": 16})["streamId"]
            expected_bytes = 0
            for ln in ndjson_lines:
                wres = host.call("stream.writeChunk", {"streamId": wsid, "data": ln})
                expected_bytes += len(ln.encode("utf-8"))
                self.assertEqual(wres["bytesWritten"], len(ln.encode("utf-8")))
            wclose = host.call("stream.close", {"streamId": wsid})
            self.assertEqual(wclose["totalBytesWritten"], expected_bytes)

            # Read back in tiny chunks (testing multi-byte UTF-8 boundary safety!)
            rsid = host.call("stream.open", {"kind": "file", "target": "logs/events.ndjson", "chunkSize": 11})["streamId"]
            buf = []
            while True:
                ch = host.call("stream.readChunk", {"streamId": rsid, "maxBytes": 11})
                if ch["data"]:
                    buf.append(ch["data"])
                if ch["eof"]:
                    break
            rclose = host.call("stream.close", {"streamId": rsid})
            self.assertEqual(rclose["totalBytesRead"], expected_bytes)
            parsed = [json.loads(line) for line in "".join(buf).splitlines() if line.strip()]
            self.assertEqual(parsed, records)

            # Pipe FIFO chunked exchange
            p_in = host.call("stream.open", {"kind": "pipe", "target": "worker-pipe", "chunkSize": 8})["streamId"]
            p_out = host.call("stream.open", {"kind": "pipe", "target": "worker-pipe", "chunkSize": 8})["streamId"]
            host.call("stream.writeChunk", {"streamId": p_in, "data": '{"k":1}\n{"k":2}\n'})
            p_chunks = []
            while True:
                pc = host.call("stream.readChunk", {"streamId": p_out})
                if pc["data"]:
                    p_chunks.append(pc["data"])
                if pc["eof"]:
                    break
            self.assertEqual("".join(p_chunks), '{"k":1}\n{"k":2}\n')
            host.call("stream.close", {"streamId": p_in})
            host.call("stream.close", {"streamId": p_out})

    def test_websocket_bidirectional_message_exchange(self) -> None:
        def ws_echo_handler(client_msg: str) -> list[str]:
            payload = json.loads(client_msg)
            if payload.get("op") == "ping":
                return [json.dumps({"op": "pong", "seq": payload["seq"]})]
            return [json.dumps({"op": "ack", "len": len(client_msg)}), json.dumps({"op": "done"})]

        host = StreamingIoHost(
            ws_streams={"wss://chat.local/ws": [json.dumps({"op": "welcome"})]},
            ws_handlers={"wss://chat.local/ws": ws_echo_handler},
        )
        sid = host.call("stream.open", {"kind": "ws", "target": "wss://chat.local/ws"})["streamId"]

        welcome = host.call("stream.readChunk", {"streamId": sid})
        self.assertFalse(welcome["eof"])
        self.assertEqual(json.loads(welcome["data"]), {"op": "welcome"})

        host.call("stream.writeChunk", {"streamId": sid, "data": json.dumps({"op": "ping", "seq": 7})})
        pong = host.call("stream.readChunk", {"streamId": sid})
        self.assertEqual(json.loads(pong["data"]), {"op": "pong", "seq": 7})

        host.call("stream.writeChunk", {"streamId": sid, "data": json.dumps({"op": "send", "text": "hi"})})
        ack = host.call("stream.readChunk", {"streamId": sid})
        done = host.call("stream.readChunk", {"streamId": sid})
        empty = host.call("stream.readChunk", {"streamId": sid})
        self.assertEqual(json.loads(ack["data"])["op"], "ack")
        self.assertEqual(json.loads(done["data"])["op"], "done")
        self.assertTrue(empty["eof"])

        summary = host.call("stream.close", {"streamId": sid})
        self.assertTrue(summary["ok"])
        self.assertGreater(summary["totalBytesRead"], 0)
        self.assertGreater(summary["totalBytesWritten"], 0)
        with self.assertRaises(ValueError):
            host.call("stream.readChunk", {"streamId": sid})


class TestNetHttpExtHost(unittest.TestCase):
    def test_dns_resolve_a_cname_nxdomain_servfail_and_ssrf_ip(self) -> None:
        net = NetHttpExtHost(
            dns_records={
                "api.example.com": {"A": ["93.184.216.34"], "TXT": ["v=spf1 -all"]},
                "www.example.com": {"CNAME": ["api.example.com"]},
                "metadata.internal": {"A": ["169.254.169.254"]},
                "broken.example.com": {"error": "SERVFAIL"},
            }
        )
        r_a = net.call("net.resolve", {"host": "api.example.com", "recordType": "A"})
        self.assertEqual(r_a, {"records": ["93.184.216.34"]})
        self.assertFalse(NetHttpExtHost.is_private_or_link_local_ip(r_a["records"][0]))

        # CNAME chasing on A lookup + direct CNAME lookup
        r_cname_a = net.call("net.resolve", {"host": "www.example.com", "recordType": "A"})
        self.assertEqual(r_cname_a, {"records": ["93.184.216.34"]})
        r_cname = net.call("net.resolve", {"host": "www.example.com", "recordType": "CNAME"})
        self.assertEqual(r_cname, {"records": ["api.example.com"]})

        # NXDOMAIN and SERVFAIL
        r_nx = net.call("net.resolve", {"host": "missing.example.com", "recordType": "A"})
        self.assertEqual(r_nx, {"records": [], "error": "NXDOMAIN"})
        r_sf = net.call("net.resolve", {"host": "broken.example.com", "recordType": "A"})
        self.assertEqual(r_sf, {"records": [], "error": "SERVFAIL"})

        # Cloud metadata SSRF IP
        r_ssrf = net.call("net.resolve", {"host": "metadata.internal", "recordType": "A"})
        self.assertEqual(r_ssrf, {"records": ["169.254.169.254"]})
        self.assertTrue(NetHttpExtHost.is_private_or_link_local_ip(r_ssrf["records"][0]))

    def test_three_hop_redirect_chain_with_cookie_jar_persistence_and_scoping(self) -> None:
        observed_cookies: dict[str, str] = {}
        observed_auth: dict[str, str | None] = {}

        def _dashboard_handler(req: dict) -> dict:
            observed_cookies["dashboard"] = req["headers"].get("Cookie", "")
            observed_auth["dashboard"] = req["headers"].get("Authorization")
            return {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "body": json.dumps({"ok": True, "cookie": observed_cookies["dashboard"]}),
            }

        def _other_handler(req: dict) -> dict:
            observed_cookies["other"] = req["headers"].get("Cookie", "")
            return {"status": 200, "headers": {}, "body": observed_cookies["other"]}

        def _evil_handler(req: dict) -> dict:
            observed_cookies["evil"] = req["headers"].get("Cookie", "")
            return {"status": 200, "headers": {}, "body": observed_cookies["evil"]}

        net = NetHttpExtHost(
            routes={
                # Hop 1: 302 from auth.example.com sets domain cookie for example.com
                ("POST", "https://auth.example.com/login"): {
                    "status": 302,
                    "headers": {
                        "Location": "https://app.example.com/start",
                        "Set-Cookie": "sid=sess_xyz; Domain=example.com; Path=/; Secure; HttpOnly",
                    },
                    "body": "",
                },
                # Hop 2: 301 from app.example.com sets path-scoped host-only cookie
                ("GET", "https://app.example.com/start"): {
                    "status": 301,
                    "headers": {
                        "Location": "/app/dashboard",
                        "Set-Cookie": "prefs=dark; Path=/app",
                    },
                    "body": "",
                },
                # Hop 3: 200 final destination receives BOTH cookies, and Authorization stripped cross-origin
                ("GET", "https://app.example.com/app/dashboard"): _dashboard_handler,
                ("GET", "https://app.example.com/other"): _other_handler,
                ("GET", "https://evil.org/app/dashboard"): _evil_handler,
            }
        )

        res = net.call(
            "http.requestExt",
            {
                "method": "POST",
                "url": "https://auth.example.com/login",
                "headers": {"Authorization": "Bearer top-secret"},
                "body": "user=alice",
                "followRedirects": True,
                "maxRedirects": 5,
                "cookieJarId": "jar-1",
            },
        )
        self.assertEqual(res["status"], 200)
        self.assertEqual(res["finalUrl"], "https://app.example.com/app/dashboard")
        self.assertEqual(len(res["redirectChain"]), 2)
        self.assertEqual([h["status"] for h in res["redirectChain"]], [302, 301])
        self.assertEqual(len(res["setCookies"]), 2)
        self.assertIn("sid=sess_xyz", observed_cookies["dashboard"])
        self.assertIn("prefs=dark", observed_cookies["dashboard"])
        # Cross-origin redirect must have stripped Authorization
        self.assertIsNone(observed_auth["dashboard"])

        # Subsequent request on same jar to /other gets sid=sess_xyz ONLY (not /app-scoped prefs)
        res_other = net.call(
            "http.requestExt",
            {"method": "GET", "url": "https://app.example.com/other", "cookieJarId": "jar-1"},
        )
        self.assertEqual(res_other["status"], 200)
        self.assertEqual(observed_cookies["other"], "sid=sess_xyz")

        # Subsequent request to evil.org gets NO cookies
        res_evil = net.call(
            "http.requestExt",
            {"method": "GET", "url": "https://evil.org/app/dashboard", "cookieJarId": "jar-1"},
        )
        self.assertEqual(res_evil["status"], 200)
        self.assertEqual(observed_cookies["evil"], "")

    def test_redirect_loop_cap_and_tls_faults(self) -> None:
        net = NetHttpExtHost(
            routes={
                ("GET", "https://loop.example.com/a"): {
                    "status": 302,
                    "headers": {"Location": "https://loop.example.com/b"},
                    "body": "",
                },
                ("GET", "https://loop.example.com/b"): {
                    "status": 302,
                    "headers": {"Location": "https://loop.example.com/a"},
                    "body": "",
                },
                ("GET", "https://expired.example.com/data"): {
                    "status": 200,
                    "headers": {},
                    "body": "insecure-ok",
                },
                ("GET", "https://mismatch.example.com/data"): {
                    "status": 200,
                    "headers": {},
                    "body": "ok",
                },
                ("GET", "https://selfsigned.example.com/data"): {
                    "status": 200,
                    "headers": {},
                    "body": "ok",
                },
            },
            tls_faults={
                "expired.example.com": "CERT_EXPIRED",
                "mismatch.example.com": "CERT_HOSTNAME_MISMATCH",
                "selfsigned.example.com": "SELF_SIGNED",
            },
        )

        # Redirect loop capped at maxRedirects=3
        loop_res = net.call(
            "http.requestExt",
            {"method": "GET", "url": "https://loop.example.com/a", "maxRedirects": 3},
        )
        self.assertEqual(loop_res["status"], 0)
        self.assertEqual(loop_res["error"], "MAX_REDIRECTS_EXCEEDED")
        self.assertTrue(loop_res["redirectLoop"])
        self.assertEqual(len(loop_res["redirectChain"]), 3)

        # TLS faults fail when verifyTls=True
        for host_name, fault in [
            ("expired.example.com", "CERT_EXPIRED"),
            ("mismatch.example.com", "CERT_HOSTNAME_MISMATCH"),
            ("selfsigned.example.com", "SELF_SIGNED"),
        ]:
            res = net.call(
                "http.requestExt",
                {"method": "GET", "url": f"https://{host_name}/data", "verifyTls": True},
            )
            self.assertEqual(res["status"], 0)
            self.assertEqual(res["tlsError"], fault)

        # Bypassing TLS verification succeeds
        res_insecure = net.call(
            "http.requestExt",
            {"method": "GET", "url": "https://expired.example.com/data", "verifyTls": False},
        )
        self.assertEqual(res_insecure["status"], 200)
        self.assertEqual(res_insecure["body"], "insecure-ok")
        self.assertNotIn("tlsError", res_insecure)

        # Mid-redirect TLS fault + followRedirects=False + Secure & Max-Age=0 cookie rules
        net.add_route(
            "GET",
            "http://start.example.com/go",
            {"status": 301, "headers": {"Location": "https://expired.example.com/data"}, "body": ""},
        )
        mid_tls = net.call("http.requestExt", {"method": "GET", "url": "http://start.example.com/go"})
        self.assertEqual(mid_tls["status"], 0)
        self.assertEqual(mid_tls["tlsError"], "CERT_EXPIRED")
        self.assertEqual(len(mid_tls["redirectChain"]), 1)

        no_follow = net.call(
            "http.requestExt",
            {"method": "GET", "url": "http://start.example.com/go", "followRedirects": False},
        )
        self.assertEqual(no_follow["status"], 301)
        self.assertEqual(no_follow["redirectChain"], [])

        seen_plain: list[str] = []
        net.add_route(
            "GET",
            "https://c.example.com/set",
            {
                "status": 200,
                "headers": {"Set-Cookie": ["sec=1; Secure; Path=/", "tok=abc; Path=/"]},
                "body": "set",
            },
        )
        net.add_route(
            "GET",
            "https://c.example.com/clear",
            {"status": 200, "headers": {"Set-Cookie": "tok=; Path=/; Max-Age=0"}, "body": "cleared"},
        )
        net.add_route(
            "GET",
            "http://c.example.com/check",
            lambda req: (seen_plain.append(req["headers"].get("Cookie", "")) or {"status": 200, "headers": {}, "body": "ok"}),
        )
        net.call("http.requestExt", {"method": "GET", "url": "https://c.example.com/set", "cookieJarId": "j2"})
        net.call("http.requestExt", {"method": "GET", "url": "http://c.example.com/check", "cookieJarId": "j2"})
        # Secure cookie must NOT leak over plain HTTP
        self.assertEqual(seen_plain[-1], "tok=abc")
        net.call("http.requestExt", {"method": "GET", "url": "https://c.example.com/clear", "cookieJarId": "j2"})
        net.call("http.requestExt", {"method": "GET", "url": "http://c.example.com/check", "cookieJarId": "j2"})
        self.assertEqual(seen_plain[-1], "")


class TestFullStackSessionHost(unittest.TestCase):
    def test_end_to_end_click_fetch_sqlite_dom_and_localstorage_joint_grading(self) -> None:
        html = """
        <div id="app">
          <input id="item-name" value="Deploy v2" />
          <button id="save" class="btn primary">Save</button>
          <span id="status" data-state="idle">Idle</span>
        </div>
        """
        schema = """
        CREATE TABLE items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            saved_by TEXT NOT NULL
        );
        """

        with FullStackSessionHost(
            html=html,
            initial_local_storage={"draft": "unsaved"},
            schema_sql=schema,
        ) as session:
            # Backend route mutates real SQLite DB
            def create_item(req: dict, db: sqlite3.Connection) -> dict:
                payload = req["json"]
                cur = db.execute(
                    "INSERT INTO items (name, saved_by) VALUES (?, ?)",
                    (payload["name"], payload["user"]),
                )
                return {
                    "status": 201,
                    "headers": {"Content-Type": "application/json"},
                    "body": {"id": cur.lastrowid, "name": payload["name"], "ok": True},
                }

            session.add_route("POST", "/api/items", create_item)

            # Click handler drives fetch -> DOM + localStorage update
            def handle_save_click(host: FullStackSessionHost, _btn: dict) -> dict:
                inp = host.call("dom.query", {"selector": "#item-name"})["node"]
                resp = host.call(
                    "http.request",
                    {
                        "method": "POST",
                        "url": "/api/items",
                        "headers": {"Content-Type": "application/json"},
                        "body": json.dumps({"name": inp["attrs"]["value"], "user": "alice"}),
                    },
                )
                self.assertEqual(resp["status"], 201)
                created = json.loads(resp["body"])
                host.call("dom.setText", {"selector": "#status", "text": "Saved"})
                host.call("dom.setAttribute", {"selector": "#status", "name": "data-state", "value": "saved"})
                host.call("storage.localSet", {"key": "lastSaved", "value": json.dumps({"id": created["id"], "name": created["name"]})})
                host.call("storage.localRemove", {"key": "draft"})
                return created

            session.on_click("#save", handle_save_click)

            # Verify initial state before click
            self.assertEqual(session.call("dom.getText", {"selector": "#status"})["text"], "Idle")
            self.assertEqual(session.call("storage.localGet", {"key": "draft"}), {"exists": True, "value": "unsaved"})

            # Trigger full end-to-end click -> fetch -> SQLite -> DOM + localStorage
            click_res = session.call("dom.click", {"selector": "button#save"})
            self.assertTrue(click_res["ok"])
            self.assertTrue(click_res["dispatched"])
            self.assertEqual(click_res["result"], {"id": 1, "name": "Deploy v2", "ok": True})

            self.assertEqual(session.call("storage.localGet", {"key": "draft"}), {"exists": False, "value": None})

            # Joint semantic grading across DOM, localStorage, SQLite, and HTTP log
            grade = session.grade(
                {
                    "dom": {
                        "#status": {"text": "Saved", "attrs": {"data-state": "saved"}},
                        "div#app button.primary": "Save",
                    },
                    "localStorage": {
                        "lastSaved": {"name": "Deploy v2", "id": 1},  # semantic JSON order-independent!
                    },
                    "sqlite": {
                        "items": [{"id": 1, "name": "Deploy v2", "saved_by": "alice"}],
                    },
                    "http": [
                        {
                            "method": "POST",
                            "path": "/api/items",
                            "status": 201,
                            "responseBody": {"ok": True, "id": 1, "name": "Deploy v2"},
                        }
                    ],
                }
            )
            self.assertTrue(grade["success"], msg=f"Unexpected failures: {grade['failures']}")
            self.assertEqual(grade["checks"], {"dom": True, "localStorage": True, "sqlite": True, "http": True})

            # Negative grading check catches semantic mismatches cleanly
            bad_grade = session.grade(
                {
                    "dom": {"#status": "Pending"},
                    "sqlite": {"items": []},
                }
            )
            self.assertFalse(bad_grade["success"])
            self.assertFalse(bad_grade["checks"]["dom"])
            self.assertFalse(bad_grade["checks"]["sqlite"])
            self.assertEqual(len(bad_grade["failures"]), 2)

    def test_extended_host_router_dispatches_all_six_namespaces(self) -> None:
        with PosixFsExtHost(initial_files={"a.txt": "hi"}) as fs, FullStackSessionHost(
            html='<p id="msg">ready</p>'
        ) as full:
            router = ExtendedHostRouter(
                fs=fs,
                signal_deadline=SignalDeadlineHost(),
                mq=MessageQueueHost(),
                stream=StreamingIoHost(sse_streams={"s": "data: ok\n\n"}),
                net_http=NetHttpExtHost(dns_records={"ok.test": {"A": ["1.2.3.4"]}}),
                full_stack=full,
            )
            self.assertTrue(router.call("fs.stat", {"path": "a.txt"})["exists"])
            self.assertEqual(router.call("ctx.deadline", {"id": "d1", "timeoutMs": 50})["deadlineMs"], 50)
            self.assertIn("messageId", router.call("mq.publish", {"topic": "t", "body": "b"}))
            sid = router.call("stream.open", {"kind": "http_sse", "target": "s"})["streamId"]
            self.assertEqual(router.call("stream.readChunk", {"streamId": sid})["data"], "ok")
            self.assertEqual(router.call("net.resolve", {"host": "ok.test"})["records"], ["1.2.3.4"])
            self.assertEqual(router.call("dom.getText", {"selector": "#msg"})["text"], "ready")
            snap = router.snapshot()
            self.assertEqual(
                set(snap.keys()),
                {"fs", "signalDeadline", "mq", "stream", "netHttp", "fullStack"},
            )


if __name__ == "__main__":
    unittest.main()
