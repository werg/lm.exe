"""Comprehensive unit tests for `tinker_js.causal_concurrency_grader`."""

from __future__ import annotations

import json
import unittest

from tinker_js.causal_concurrency_grader import (
    build_causal_concurrency_dag,
    extract_parallel_trace_from_messages,
    grade_concurrent_trace,
    grade_messages_against_causal_dag,
)


class TestCausalConcurrencyGrader(unittest.TestCase):
    def test_independent_reads_and_disjoint_writes_commute_and_parallelize(self) -> None:
        events = [
            {"id": "r1", "operation": "fs.readText", "arguments": ["config/a.json"], "result": '{"x":1}'},
            {"id": "r2", "operation": "fs.readText", "arguments": ["config/b.json"], "result": '{"y":2}'},
            {"id": "w1", "operation": "fs.writeText", "arguments": ["out/a.out", "1"]},
            {"id": "w2", "operation": "fs.writeText", "arguments": ["out/b.out", "2"]},
        ]
        dag = build_causal_concurrency_dag(events, happens_before=[("r1", "w1", "data_dep"), ("r2", "w2", "data_dep")])

        # 1. Original order passes
        res_orig = grade_concurrent_trace(
            dag, events, expected_world_state={"out/a.out": "1", "out/b.out": "2"}, actual_world_state={"out/a.out": "1", "out/b.out": "2"}, expected_return=3, actual_return=3
        )
        self.assertTrue(res_orig.passed, res_orig.violations)

        # 2. Swapped commutative order (r2, w2, r1, w1) passes 100%
        swapped = [events[1], events[3], events[0], events[2]]
        res_swap = grade_concurrent_trace(
            dag, swapped, expected_world_state={"out/a.out": "1", "out/b.out": "2"}, actual_world_state={"out/a.out": "1", "out/b.out": "2"}, expected_return=3, actual_return=3
        )
        self.assertTrue(res_swap.passed, res_swap.violations)

        # 3. Parallel tool-call turns: Turn 0 = [r1, r2], Turn 1 = [w2, w1] passes & tracks parallelism!
        parallel_turns = [[events[0], events[1]], [events[3], events[2]]]
        res_par = grade_concurrent_trace(
            dag, parallel_turns, expected_world_state={"out/a.out": "1", "out/b.out": "2"}, actual_world_state={"out/a.out": "1", "out/b.out": "2"}, expected_return=3, actual_return=3, require_parallel_calls=True
        )
        self.assertTrue(res_par.passed, res_par.violations)
        self.assertTrue(res_par.parallelism["used_parallel_tool_calls"])
        self.assertEqual(res_par.parallelism["parallel_turns"], 2)
        self.assertEqual(res_par.parallelism["max_parallel_width"], 2)
        self.assertGreaterEqual(res_par.parallelism["parallelized_independent_pairs"], 2)

        # 4. Dependent pair (r1 -> w1) placed in SAME parallel turn MUST HARD FAIL!
        bad_parallel = [[events[0], events[2]], [events[1], events[3]]]
        res_bad = grade_concurrent_trace(dag, bad_parallel)
        self.assertFalse(res_bad.passed)
        self.assertTrue(any(v.code == "PARALLEL_CAUSAL_VIOLATION" and v.edge == ("r1", "w1") for v in res_bad.violations), res_bad.violations)

    def test_fs_write_read_dependency_strict_and_path_normalized(self) -> None:
        events = [
            {"id": "w", "operation": "fs.writeText", "arguments": ["data/state.json", '{"v":42}']},
            {"id": "r", "operation": "fs.readText", "arguments": ["./data/./state.json"], "result": '{"v":42}'},
        ]
        dag = build_causal_concurrency_dag(events)

        # Valid order with normalized path passes
        res_ok = grade_concurrent_trace(
            dag,
            [
                {"operation": "fs.writeText", "arguments": ["./data/state.json", '{"v":42}']},
                {"operation": "fs.readText", "arguments": ["data/sub/../state.json"], "result": '{"v":42}'},
            ],
        )
        self.assertTrue(res_ok.passed, res_ok.violations)

        # Reversed order (read before write) MUST HARD FAIL naming w -> r
        res_rev = grade_concurrent_trace(dag, [events[1], events[0]])
        self.assertFalse(res_rev.passed)
        self.assertTrue(any(v.edge == ("w", "r") and v.kind == "fs_write_read" for v in res_rev.violations), res_rev.violations)

        # Same parallel turn MUST HARD FAIL
        res_same = grade_concurrent_trace(dag, [[events[0], events[1]]])
        self.assertFalse(res_same.passed)
        self.assertTrue(any(v.code == "PARALLEL_CAUSAL_VIOLATION" and v.edge == ("w", "r") for v in res_same.violations), res_same.violations)

    def test_mutex_exclusion_lenient_order_strict_non_interleaving(self) -> None:
        events = [
            # Worker A critical section on lock "ledger"
            {"id": "a_acq", "operation": "lock.acquire", "arguments": ["ledger"], "actor": "workerA", "critical_section": "csA"},
            {"id": "a_op", "operation": "kv.set", "arguments": ["ledger_a", 10], "actor": "workerA", "lock": "ledger", "lock_op": "inside", "critical_section": "csA"},
            {"id": "a_rel", "operation": "lock.release", "arguments": ["ledger"], "actor": "workerA", "critical_section": "csA"},
            # Worker B critical section on lock "ledger"
            {"id": "b_acq", "operation": "lock.acquire", "arguments": ["ledger"], "actor": "workerB", "critical_section": "csB"},
            {"id": "b_op", "operation": "kv.set", "arguments": ["ledger_b", 20], "actor": "workerB", "lock": "ledger", "lock_op": "inside", "critical_section": "csB"},
            {"id": "b_rel", "operation": "lock.release", "arguments": ["ledger"], "actor": "workerB", "critical_section": "csB"},
        ]
        dag = build_causal_concurrency_dag(events)

        # 1. A then B passes
        self.assertTrue(grade_concurrent_trace(dag, events).passed)

        # 2. B then A ALSO passes (lenient on non-causally-ordered lock acquisition order!)
        b_then_a = events[3:] + events[:3]
        res_ba = grade_concurrent_trace(dag, b_then_a)
        self.assertTrue(res_ba.passed, res_ba.violations)

        # 3. Interleaved critical sections MUST HARD FAIL naming lock "ledger"
        interleaved = [events[0], events[3], events[1], events[4], events[2], events[5]]
        res_int = grade_concurrent_trace(dag, interleaved)
        self.assertFalse(res_int.passed)
        self.assertTrue(
            any(v.code == "MUTEX_INTERLEAVING" and v.lock == "ledger" for v in res_int.violations),
            res_int.violations,
        )

        # 4. Same-turn parallel lock acquisition on the SAME mutex MUST HARD FAIL!
        par_contend = [
            [events[0], events[3]],
            [events[1], events[4]],
            [events[2], events[5]],
        ]
        res_contend = grade_concurrent_trace(dag, par_contend)
        self.assertFalse(res_contend.passed)
        self.assertTrue(
            any(v.lock == "ledger" and v.code in ("PARALLEL_MUTEX_CONTENTION", "MUTEX_INTERLEAVING") for v in res_contend.violations),
            res_contend.violations,
        )

    def test_disjoint_mutexes_can_execute_in_parallel(self) -> None:
        events = [
            {"id": "x_acq", "operation": "lock.acquire", "arguments": ["lock_x"], "actor": "w1", "critical_section": "csX"},
            {"id": "x_op", "operation": "kv.set", "arguments": ["x", 1], "actor": "w1", "critical_section": "csX"},
            {"id": "x_rel", "operation": "lock.release", "arguments": ["lock_x"], "actor": "w1", "critical_section": "csX"},
            {"id": "y_acq", "operation": "lock.acquire", "arguments": ["lock_y"], "actor": "w2", "critical_section": "csY"},
            {"id": "y_op", "operation": "kv.set", "arguments": ["y", 2], "actor": "w2", "critical_section": "csY"},
            {"id": "y_rel", "operation": "lock.release", "arguments": ["lock_y"], "actor": "w2", "critical_section": "csY"},
        ]
        dag = build_causal_concurrency_dag(events)
        parallel_disjoint = [
            [events[0], events[3]],
            [events[1], events[4]],
            [events[2], events[5]],
        ]
        res = grade_concurrent_trace(dag, parallel_disjoint, require_parallel_calls=True)
        self.assertTrue(res.passed, res.violations)
        self.assertEqual(res.parallelism["parallel_turns"], 3)

    def test_barrier_phases_lenient_within_phase_strict_across_barrier(self) -> None:
        events = [
            {"id": "p0_w1", "operation": "fs.writeText", "arguments": ["part1.txt", "a"], "actor": "w1", "barrier": "b1", "phase": 0},
            {"id": "p0_w2", "operation": "fs.writeText", "arguments": ["part2.txt", "b"], "actor": "w2", "barrier": "b1", "phase": 0},
            {"id": "b_w1", "operation": "barrier.wait", "arguments": [{"barrier": "b1", "phase": 0}], "actor": "w1", "barrier": "b1", "phase": 0},
            {"id": "b_w2", "operation": "barrier.wait", "arguments": [{"barrier": "b1", "phase": 0}], "actor": "w2", "barrier": "b1", "phase": 0},
            {"id": "p1_merge", "operation": "fs.writeText", "arguments": ["merged.txt", "ab"], "actor": "coordinator", "barrier": "b1", "phase": 1},
        ]
        dag = build_causal_concurrency_dag(events)

        # Parallel phase 0 -> parallel barrier wait -> phase 1 merge PASSES
        ok_turns = [
            [events[1], events[0]],
            [events[3], events[2]],
            [events[4]],
        ]
        res_ok = grade_concurrent_trace(dag, ok_turns)
        self.assertTrue(res_ok.passed, res_ok.violations)

        # Phase 1 running BEFORE barrier wait completes MUST HARD FAIL
        bad_barrier = [events[0], events[2], events[4], events[1], events[3]]
        res_bad = grade_concurrent_trace(dag, bad_barrier)
        self.assertFalse(res_bad.passed)
        self.assertTrue(
            any(v.code == "BARRIER_PHASE_VIOLATION" and v.barrier == "b1" for v in res_bad.violations),
            res_bad.violations,
        )

    def test_channel_send_recv_and_fifo_ordering(self) -> None:
        events = [
            {"id": "s1", "operation": "chan.send", "arguments": [{"channel": "jobs", "message_id": "m1", "val": 10}]},
            {"id": "s2", "operation": "chan.send", "arguments": [{"channel": "jobs", "message_id": "m2", "val": 20}]},
            {"id": "r1", "operation": "chan.recv", "arguments": [{"channel": "jobs", "message_id": "m1"}], "result": 10},
            {"id": "r2", "operation": "chan.recv", "arguments": [{"channel": "jobs", "message_id": "m2"}], "result": 20},
            {"id": "other_s", "operation": "chan.send", "arguments": [{"channel": "metrics", "message_id": "k1", "val": 1}]},
            {"id": "other_r", "operation": "chan.recv", "arguments": [{"channel": "metrics", "message_id": "k1"}], "result": 1},
        ]
        dag = build_causal_concurrency_dag(events, fifo_channels=True)

        # Independent channels can parallelize sends & recvs!
        par_ok = [
            [events[0], events[4]],
            [events[1], events[2], events[5]],
            [events[3]],
        ]
        self.assertTrue(grade_concurrent_trace(dag, par_ok).passed)

        # Recv before send MUST HARD FAIL naming channel "jobs"
        recv_before_send = [events[2], events[0], events[1], events[3], events[4], events[5]]
        res_rbs = grade_concurrent_trace(dag, recv_before_send)
        self.assertFalse(res_rbs.passed)
        self.assertTrue(any(v.channel == "jobs" and v.code == "CHANNEL_CAUSAL_VIOLATION" for v in res_rbs.violations), res_rbs.violations)

        # FIFO swap (r2 before r1) MUST HARD FAIL
        fifo_bad = [events[0], events[1], events[3], events[2], events[4], events[5]]
        res_fifo = grade_concurrent_trace(dag, fifo_bad)
        self.assertFalse(res_fifo.passed)
        self.assertTrue(any(v.channel == "jobs" and v.edge == ("r1", "r2") for v in res_fifo.violations), res_fifo.violations)

    def test_promise_all_fanout_and_then_chain(self) -> None:
        events = [
            {"id": "p1", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://api.local/u/1", "headers": {"Accept": "application/json"}}], "promise_id": "user1", "result": {"status": 200, "body": '{"id":1}'}},
            {"id": "p2", "operation": "http.request", "arguments": [{"method": "GET", "url": "http://api.local/u/2", "headers": {"accept": "application/json"}}], "promise_id": "user2", "result": {"status": 200, "body": '{"id":2}'}},
            {"id": "join", "operation": "http.request", "arguments": [{"method": "POST", "url": "http://api.local/merge", "headers": {"Content-Type": "application/json"}, "body": '{"ids":[1,2]}'}], "await_of": ["user1", "user2"], "result": {"status": 201}},
        ]
        dag = build_causal_concurrency_dag(events)

        # Parallel Promise.all fan-out + JSON key/whitespace variation in POST body PASSES!
        cand_turns = [
            [
                {"operation": "http.request", "arguments": [{"method": "GET", "url": "http://api.local/u/2", "headers": {"ACCEPT": "APPLICATION/JSON"}}], "result": {"status": 200, "body": '{"id":2}'}},
                {"operation": "http.request", "arguments": [{"method": "GET", "url": "http://api.local/u/1", "headers": {"accept": "application/json"}}], "result": {"status": 200, "body": '{"id":1}'}},
            ],
            [
                {"operation": "http.request", "arguments": [{"method": "POST", "url": "http://api.local/merge", "headers": {"content-type": "application/json; charset=utf-8"}, "body": '{ "ids" : [1, 2] }'}], "result": {"status": 201}},
            ],
        ]
        res_ok = grade_concurrent_trace(dag, cand_turns, require_parallel_calls=True)
        self.assertTrue(res_ok.passed, res_ok.violations)
        self.assertEqual(res_ok.parallelism["parallel_turns"], 1)

        # Firing join before user2 resolves MUST HARD FAIL naming promise user2
        early_join = [[events[0]], [events[2], events[1]]]
        res_early = grade_concurrent_trace(dag, early_join)
        self.assertFalse(res_early.passed)
        self.assertTrue(any(v.promise == "user2" for v in res_early.violations), res_early.violations)

    def test_linearizability_and_world_state_checks(self) -> None:
        events = [
            {"id": "inc1", "operation": "kv.set", "arguments": ["c", 1], "actor": "t1"},
            {"id": "inc2", "operation": "kv.set", "arguments": ["c", 2], "actor": "t2"},
        ]
        dag = build_causal_concurrency_dag(events, auto_infer=False)

        def check_monotonic_counter(ordered: list[dict]) -> tuple[bool, str]:
            vals = [e["arguments"][1] for e in ordered]
            if vals == [1, 2]:
                return True, ""
            return False, f"expected monotonic counter [1, 2], got {vals}"

        res_ok = grade_concurrent_trace(
            dag, events, expected_world_state={"c": 2}, actual_world_state={"c": 2}, linearizability_checker=check_monotonic_counter
        )
        self.assertTrue(res_ok.passed)

        res_bad_lin = grade_concurrent_trace(
            dag, [events[1], events[0]], expected_world_state={"c": 2}, actual_world_state={"c": 2}, linearizability_checker=check_monotonic_counter
        )
        self.assertFalse(res_bad_lin.passed)
        self.assertTrue(any(v.code == "LINEARIZABILITY_VIOLATION" for v in res_bad_lin.violations))

        res_bad_world = grade_concurrent_trace(
            dag, events, expected_world_state={"c": 2}, actual_world_state={"c": 1}, linearizability_checker=check_monotonic_counter
        )
        self.assertFalse(res_bad_world.passed)
        self.assertTrue(any(v.code == "WORLD_STATE_MISMATCH" for v in res_bad_world.violations))

    def test_extract_and_grade_parallel_messages(self) -> None:
        events = [
            {"id": "r1", "operation": "fs.readText", "arguments": [{"path": "a.txt"}], "result": "10"},
            {"id": "r2", "operation": "fs.readText", "arguments": [{"path": "b.txt"}], "result": "20"},
            {"id": "w", "operation": "fs.writeText", "arguments": [{"path": "sum.txt", "text": "30"}], "result": {"ok": True}},
        ]
        dag = build_causal_concurrency_dag(events, happens_before=[("r1", "w", "data_dep"), ("r2", "w", "data_dep")])

        msgs = [
            {"role": "user", "content": "Read a.txt and b.txt in parallel, then write sum.txt."},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "a.txt and b.txt are independent reads; issue both in parallel."},
                    {
                        "type": "text",
                        "text": (
                            "<tool_call>\n"
                            + json.dumps({"name": "fs.readText", "arguments": {"path": "b.txt"}})
                            + "\n</tool_call>\n<tool_call>\n"
                            + json.dumps({"name": "fs.readText", "arguments": {"path": "a.txt"}})
                            + "\n</tool_call>"
                        ),
                    },
                ],
            },
            {"role": "tool", "name": "fs.readText", "content": json.dumps({"status": "fulfilled", "result": "20"})},
            {"role": "tool", "name": "fs.readText", "content": json.dumps({"status": "fulfilled", "result": "10"})},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Both reads complete (10 + 20 = 30). Write sum.txt."},
                    {
                        "type": "text",
                        "text": "<tool_call>\n" + json.dumps({"name": "fs.writeText", "arguments": {"path": "sum.txt", "text": "30"}}) + "\n</tool_call>",
                    },
                ],
            },
            {"role": "tool", "name": "fs.writeText", "content": json.dumps({"status": "fulfilled", "result": {"ok": True}})},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Done."}, {"type": "text", "text": '{"sum":30}'}]},
        ]
        turns = extract_parallel_trace_from_messages(msgs)
        self.assertEqual(len(turns), 2)
        self.assertEqual(len(turns[0]), 2)
        res = grade_messages_against_causal_dag(
            dag, msgs, expected_world_state={"sum.txt": "30"}, actual_world_state={"sum.txt": "30"}, expected_return={"sum": 30}, actual_return={"sum": 30}, require_parallel_calls=True
        )
        self.assertTrue(res.passed, res.violations)
        self.assertTrue(res.parallelism["used_parallel_tool_calls"])

    def test_directory_writes_commute_but_readdir_is_strict(self) -> None:
        events = [
            {"id": "wa", "operation": "fs.writeText", "arguments": ["out/a.txt", "1"]},
            {"id": "wb", "operation": "fs.writeText", "arguments": ["out/b.txt", "2"]},
            {"id": "ls", "operation": "fs.readdir", "arguments": ["out"], "result": ["a.txt", "b.txt"]},
        ]
        dag = build_causal_concurrency_dag(events)

        # Parallel writes followed by readdir PASSES
        self.assertTrue(grade_concurrent_trace(dag, [[events[1], events[0]], [events[2]]]).passed)

        # readdir before wb MUST HARD FAIL
        res_bad = grade_concurrent_trace(dag, [events[0], events[2], events[1]])
        self.assertFalse(res_bad.passed)
        self.assertTrue(any(v.edge == ("wb", "ls") for v in res_bad.violations), res_bad.violations)

    def test_symmetric_workers_backtracking_mutex(self) -> None:
        # Two completely identical-signature lock acquisitions & releases by anonymous actors
        events = [
            {"id": "a1", "operation": "lock.acquire", "arguments": ["mu"], "critical_section": "cs1"},
            {"id": "w1", "operation": "kv.set", "arguments": ["k1", 1], "lock": "mu", "lock_op": "inside", "critical_section": "cs1"},
            {"id": "r1", "operation": "lock.release", "arguments": ["mu"], "critical_section": "cs1"},
            {"id": "a2", "operation": "lock.acquire", "arguments": ["mu"], "critical_section": "cs2"},
            {"id": "w2", "operation": "kv.set", "arguments": ["k2", 2], "lock": "mu", "lock_op": "inside", "critical_section": "cs2"},
            {"id": "r2", "operation": "lock.release", "arguments": ["mu"], "critical_section": "cs2"},
        ]
        dag = build_causal_concurrency_dag(events)
        # Reversed CS order with identical lock.acquire/release payloads MUST PASS via backtracking
        rev = [
            {"operation": "lock.acquire", "arguments": ["mu"]},
            {"operation": "kv.set", "arguments": ["k2", 2]},
            {"operation": "lock.release", "arguments": ["mu"]},
            {"operation": "lock.acquire", "arguments": ["mu"]},
            {"operation": "kv.set", "arguments": ["k1", 1]},
            {"operation": "lock.release", "arguments": ["mu"]},
        ]
        self.assertTrue(grade_concurrent_trace(dag, rev).passed)

        # Interleaved with identical payloads MUST FAIL
        interleaved = [
            {"operation": "lock.acquire", "arguments": ["mu"]},
            {"operation": "lock.acquire", "arguments": ["mu"]},
            {"operation": "kv.set", "arguments": ["k1", 1]},
            {"operation": "kv.set", "arguments": ["k2", 2]},
            {"operation": "lock.release", "arguments": ["mu"]},
            {"operation": "lock.release", "arguments": ["mu"]},
        ]
        res_bad = grade_concurrent_trace(dag, interleaved)
        self.assertFalse(res_bad.passed)
        self.assertTrue(any(v.lock == "mu" for v in res_bad.violations), res_bad.violations)

    def test_cycle_detection_in_dag(self) -> None:
        events = [
            {"id": "a", "operation": "kv.get", "arguments": ["k1"]},
            {"id": "b", "operation": "kv.get", "arguments": ["k2"]},
        ]
        with self.assertRaises(ValueError):
            build_causal_concurrency_dag(events, happens_before=[("a", "b"), ("b", "a")])


if __name__ == "__main__":
    unittest.main()
