import copy
import os
from pathlib import Path
import tempfile
import unittest

from tinker_multilang.browser_world import BrowserWorld
from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.reactive import ReactiveHost


def event(op, p, result=None):
    return {"operation": op, "arguments": [p], "result": result}


class ReactiveTests(unittest.TestCase):
    def host(self, spec):
        host = ReactiveHost(spec)
        self.addCleanup(host.close)
        return host

    def test_event_and_storage_barriers(self):
        recv = event(
            "event.recv", {}, {"eventId": "s", "kind": "signal", "signal": "SIGTERM"}
        )
        a = event("storage.localSet", {"key": "a", "value": "1"})
        b = event("storage.localSet", {"key": "b", "value": "2"})
        overwrite = event("storage.localSet", {"key": "a", "value": "3"})
        dom = event("dom.commit", {"state": {"aria-checked": False, "value": "12"}})
        gold = [recv, a, b, overwrite, dom]
        self.assertTrue(
            grade_causal_effect_trace([recv, b, a, overwrite, dom], gold)["passed"]
        )
        for bad in (
            [a, b, overwrite, dom],
            [a, recv, b, overwrite, dom],
            [recv, overwrite, b, a, dom],
            [
                recv,
                a,
                b,
                overwrite,
                event("dom.commit", {"state": {"aria-checked": True, "value": "12"}}),
            ],
        ):
            self.assertFalse(grade_causal_effect_trace(bad, gold)["passed"])

    def test_full_dom_and_equivalent_mutation_batch(self):
        first = event("dom.commit", {"state": {"form": {"value": "4"}}})
        delta = event(
            "dom.commit", {"patch": [{"path": ["form", "value"], "value": "7"}]}
        )
        full = event("dom.commit", {"state": {"form": {"value": "7"}}})
        self.assertTrue(
            grade_causal_effect_trace([first, full], [first, delta])["passed"]
        )
        self.assertFalse(
            grade_causal_effect_trace([first, first], [first, delta])["passed"]
        )

    def test_layout_whitespace_and_preformatted_text(self):
        def commit(tag, text):
            return event(
                "dom.commit", {"state": {"body": {"tag": tag, "children": [text]}}}
            )

        for tag, passed in (("span", True), ("pre", False), ("textarea", False)):
            self.assertEqual(
                grade_causal_effect_trace(
                    [commit(tag, "one  two")], [commit(tag, "one two")]
                )["passed"],
                passed,
            )

    def test_final_http_log_uses_semantic_requests(self):
        from tinker_multilang.reactive import world_matches

        a = {"method": "GET", "url": "/a", "headers": {"Accept": "application/json"}}
        b = {"method": "GET", "url": "/b"}
        world = lambda calls: {"browser": {"requests": calls}}
        self.assertTrue(
            world_matches(
                world([b, {**a, "headers": {"accept": "application/json"}}]),
                world([a, b]),
            )
        )
        self.assertFalse(world_matches(world([b]), world([a, b])))
        stale = {"url": "/a", "method": "PUT", "headers": {"if-match": "outdated"}}
        self.assertFalse(
            world_matches(
                world([stale]), world([{**stale, "headers": {"if-match": "current"}}])
            )
        )

    def test_browser_credentials_and_private_dialog_responses(self):
        browser = BrowserWorld({}, dialogs=[False, True])
        args = {"type": "confirm", "message": "Discard edits?"}
        self.assertIs(browser.call("browser.dialog", args), False)
        self.assertIs(browser.call("browser.dialog", args), True)
        req = {"url": "/profile", "credentials": "include"}
        self.assertFalse(
            grade_causal_effect_trace(
                [event("http.request", {"url": "/profile"})],
                [event("http.request", req)],
            )["passed"]
        )

    def test_static_answers_do_not_increment_sampled_metrics(self):
        from tinker_multilang.interaction_surface import observed_counts

        messages = [
            {"role": "assistant", "content": '{"operation":"event.recv","result":"e1"}'}
        ]
        self.assertFalse(observed_counts(messages))
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "function": {"name": "io.write", "arguments": "{}"}}
                ],
            }
        ]
        self.assertFalse(observed_counts(messages))
        messages.append(
            {"role": "tool", "name": "io.write", "tool_call_id": "a", "content": "{}"}
        )
        self.assertEqual(
            observed_counts(messages), {"interactive_streams_and_pipes": 1}
        )

    def test_http_and_messages(self):
        gold = [
            event("http.request", {"url": "/a", "method": "GET"}),
            event("http.request", {"url": "/b"}),
            event("worker.postMessage", {"workerId": "w", "data": 1}),
            event("sw.respondWith", {"url": "/offline", "body": "a"}),
        ]
        self.assertTrue(
            grade_causal_effect_trace([gold[1], gold[0], *gold[2:]], gold)["passed"]
        )
        for i in range(len(gold)):
            self.assertFalse(
                grade_causal_effect_trace(gold[:i] + gold[i + 1 :], gold)["passed"]
            )

    def test_unique_multi_entry_index_aborts_all_staged_writes(self):
        browser = BrowserWorld({})
        schema = {
            "indexes": [
                {
                    "keyPath": "meta.tags",
                    "multiEntry": True,
                    "unique": True,
                    "name": "tags",
                }
            ]
        }
        browser.call("storage.idbOpen", {"db": "db", "schema": {"rows": schema}})
        tx = {"db": "db", "stores": ["rows"], "mode": "readwrite"}

        def put(key, tags):
            return {
                "op": "put",
                "store": "rows",
                "key": key,
                "value": {"meta": {"tags": tags}},
            }

        browser.call("storage.idbTx", {**tx, "operations": [put(1, ["a", "a", 3])]})
        before = copy.deepcopy(browser.state)
        self.assertEqual(
            browser.call(
                "storage.idbTx", {**tx, "operations": [put(2, ["b"]), put(3, ["a"])]}
            ),
            ("rejected", {"code": "ConstraintError"}),
        )
        self.assertEqual(browser.state, before)
        self.assertEqual(
            browser.call(
                "storage.idbTx",
                {
                    **tx,
                    "operations": [
                        {
                            "op": "count",
                            "store": "rows",
                            "index": "tags",
                            "range": {"lower": 2, "upper": "z"},
                        }
                    ],
                },
            ),
            {"results": [2]},
        )

    def test_db_transaction_rollback(self):
        browser = BrowserWorld({})
        browser.call(
            "storage.idbOpen",
            {"db": "app", "version": 2, "schema": {"items": {"keyPath": "id"}}},
        )
        args = {
            "db": "app",
            "stores": ["items"],
            "mode": "readwrite",
            "operations": [{"store": "items", "op": "add", "key": 1, "value": "first"}],
        }
        before = copy.deepcopy(browser.state)
        self.assertEqual(
            browser.call("storage.idbTx", {**args, "abort": True}),
            ("rejected", {"code": "AbortError"}),
        )
        self.assertEqual(before, browser.state)
        browser.call("storage.idbTx", args)
        self.assertEqual(
            browser.call("storage.idbTx", args),
            ("rejected", {"code": "ConstraintError"}),
        )
        self.assertNotEqual(before, browser.state)
        self.assertFalse(
            grade_causal_effect_trace(
                [event("storage.idbTx", args)],
                [event("storage.idbTx", {**args, "abort": True})],
            )["passed"]
        )

    def test_stream_peer_and_pipe_cleanup(self):
        write = {"stream": "stdout", "data": "next? "}
        host = self.host(
            {
                "flushes": [{"afterWrite": write, "data": "é\nsecond\n"}],
                "allowedProcesses": [{"cmd": ["/bin/cat"]}],
            }
        )
        self.assertEqual(host.call("io.readLine", {}), {"data": "", "eof": False})
        flush = event("io.write", write, {"bytes": len(write["data"].encode())})
        read = event("io.readLine", {}, {"data": "é\n", "eof": False})
        self.assertFalse(grade_causal_effect_trace([read], [flush, read])["passed"])
        self.assertFalse(
            grade_causal_effect_trace([read, flush], [flush, read])["passed"]
        )
        host.call("io.write", write)
        self.assertEqual(host.call("io.readLine", {}), {"data": "é\n", "eof": False})
        self.assertEqual(host.call("io.read", {})["data"], "second\n")
        host.call("proc.spawn", {"cmd": ["/bin/cat"]})
        child = host.children[1]
        host.call("proc.write", {"pid": 1, "data": "ok\n", "closeStdin": True})
        self.assertEqual(
            host.call("proc.read", {"pid": 1, "stream": "stdout"})["data"], "ok\n"
        )
        self.assertEqual(host.call("proc.wait", {"pid": 1}), {"exitCode": 0})
        host.call("proc.spawn", {"cmd": ["/bin/cat"]})
        second = host.children[2]
        host.close()
        self.assertIsNotNone(second.returncode)
        self.assertFalse(Path(f"/proc/{child.pid}").exists())

    def test_real_peer_mutations_observed_on_next_read(self):
        hooks = [
            {
                "afterCall": "fs.readBytes",
                "mutation": {"operation": "fs.writeText", "path": "a", "data": "new"},
            },
            {
                "afterTurn": 2,
                "mutation": {"operation": "db.exec", "sql": "INSERT INTO t VALUES (9)"},
            },
        ]
        host = self.host(
            {
                "fs": {"a": "old"},
                "peerMutations": hooks,
                "db": {"schemaSql": "CREATE TABLE t(v)"},
            }
        )
        self.assertEqual(host.call("fs.readBytes", {"path": "a"})[1]["base64"], "b2xk")
        host.advance_peer(operation="fs.readBytes")
        self.assertEqual(host.call("fs.readBytes", {"path": "a"})[1]["base64"], "bmV3")
        host.advance_peer(turn=2)
        self.assertEqual(
            host.call("db.query", {"sql": "SELECT v FROM t"})[1]["rows"], [[9]]
        )

    def test_external_lock_is_held_until_release_hook(self):
        hooks = [
            {
                "afterCall": "fs.readText",
                "mutation": {"operation": "fs.lock", "path": "state", "lockId": "peer"},
            },
            {
                "afterCall": "fs.lock",
                "mutation": {"operation": "fs.unlock", "lockId": "peer"},
            },
        ]
        host = self.host({"fs": {"state": "live"}, "peerMutations": hooks})
        host.advance_peer(operation="fs.readText")
        self.assertFalse(host.call("fs.lock", {"path": "state"})["acquired"])
        host.advance_peer(operation="fs.lock")
        self.assertTrue(host.call("fs.lock", {"path": "state"})["acquired"])

    def test_browser_side_effects(self):
        b = BrowserWorld(
            {},
            [
                {
                    "request": {
                        "method": "PUT",
                        "url": "/x",
                        "headers": {"if-match": "old"},
                    },
                    "response": {"status": 412, "body": ""},
                }
            ],
        )
        self.assertEqual(
            b.call(
                "http.request",
                {"method": "PUT", "url": "/x", "headers": {"If-Match": "old"}},
            )["status"],
            412,
        )
        with self.assertRaises(ValueError):
            b.call("http.request", {"method": "PUT", "url": "/x"})
        b.call("storage.cookieSet", {"name": "key", "value": "v", "path": "/x"})
        b.call(
            "storage.cookieSet", {"name": "key", "value": "", "path": "/x", "maxAge": 0}
        )
        self.assertEqual(b.state["cookies"], [])
        b.call("storage.cachePut", {"cache": "pages", "url": "/x", "response": "saved"})
        self.assertEqual(
            b.call("storage.cacheMatch", {"cache": "pages", "url": "/x"}), "saved"
        )
        b.call("worker.spawn", {"workerId": "one", "url": "worker.js"})
        b.call("worker.postMessage", {"workerId": "one", "data": "run"})
        b.call("worker.terminate", {"workerId": "one"})
        with self.assertRaises(ValueError):
            b.call("worker.postMessage", {"workerId": "one", "data": "again"})
        b.call("nav.pushState", {"url": "/x"})
        b.call("nav.replaceState", {"url": "y"})
        self.assertEqual(b.state["history"], [{"url": "/y"}])
        b.call(
            "browser.download",
            {"base64": "YQ==", "mime": "text/plain", "filename": "out.txt"},
        )
        self.assertEqual(b.state["downloads"][0]["filename"], "out.txt")
        b.call("browser.clipboardWrite", {"text": "selected"})
        self.assertEqual(b.call("browser.clipboardRead", {}), "selected")
