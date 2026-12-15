"""Unit tests for the first-class `coro.*` coroutine/subtask primitive in `lm.exe`."""

from __future__ import annotations

import json

from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.reactive import ReactiveSession, verified_messages


def _sample_coro_task() -> dict:
    return {
        "id": "unit-coro-fork-1",
        "language": "python",
        "worldMode": "reactive",
        "files": {
            "harness.py": (
                "# Spawn stateful worker coroutine, resume once, fork into two speculative\n"
                "# branches (branch_a, branch_b), resume both, close both, return combined sum.\n"
            )
        },
        "prompt": "Run the coroutine harness with spawn, resume, fork into branch_a/branch_b, close, and return final sum.",
        "declaredTools": [
            "code.load",
            "coro.spawn",
            "coro.resume",
            "coro.fork",
            "coro.close",
        ],
        "initialWorld": {
            "coro": {
                "scripts": {
                    "worker": [
                        {"output": {"acc": 10}, "done": False},
                        {"matchMessage": {"delta": 5}, "output": {"acc": 15}, "done": True},
                        {"matchMessage": {"delta": 20}, "output": {"acc": 30}, "done": True},
                    ]
                }
            }
        },
        "expectedEffects": [
            {
                "operation": "coro.spawn",
                "arguments": [{"coroId": "worker", "role": "subagent", "program": "worker"}],
                "result": {"coroId": "worker", "role": "subagent", "status": "suspended", "turnIndex": 0, "depth": 0},
            },
            {
                "operation": "coro.resume",
                "arguments": [{"coroId": "worker", "message": {"init": 10}}],
                "result": {"coroId": "worker", "status": "yielded", "output": {"acc": 10}, "turnIndex": 1},
            },
            {
                "operation": "coro.fork",
                "arguments": [{"coroId": "worker", "newCoroId": "branch_a"}],
                "result": {"coroId": "branch_a", "parentId": "worker", "role": "subagent", "status": "suspended", "turnIndex": 1, "depth": 1},
            },
            {
                "operation": "coro.fork",
                "arguments": [{"coroId": "worker", "newCoroId": "branch_b"}],
                "result": {"coroId": "branch_b", "parentId": "worker", "role": "subagent", "status": "suspended", "turnIndex": 1, "depth": 1},
            },
            {
                "operation": "coro.resume",
                "arguments": [{"coroId": "branch_a", "message": {"delta": 5}}],
                "result": {"coroId": "branch_a", "status": "done", "output": {"acc": 15}, "turnIndex": 2},
            },
            {
                "operation": "coro.resume",
                "arguments": [{"coroId": "branch_b", "message": {"delta": 20}}],
                "result": {"coroId": "branch_b", "status": "done", "output": {"acc": 30}, "turnIndex": 2},
            },
            {
                "operation": "coro.close",
                "arguments": [{"coroId": "branch_a"}],
                "result": {"coroId": "branch_a", "closed": True},
            },
            {
                "operation": "coro.close",
                "arguments": [{"coroId": "branch_b"}],
                "result": {"coroId": "branch_b", "closed": True},
            },
        ],
        "expectedFinalWorld": {
            "browser": {},
            "stdout": "",
            "stderr": "",
            "coro": {
                "frames": {
                    "branch_a": {
                        "role": "subagent",
                        "status": "closed",
                        "turnIndex": 2,
                        "parentId": "worker",
                        "closed": True,
                        "outputs": [{"acc": 10}, {"acc": 15}],
                    },
                    "branch_b": {
                        "role": "subagent",
                        "status": "closed",
                        "turnIndex": 2,
                        "parentId": "worker",
                        "closed": True,
                        "outputs": [{"acc": 10}, {"acc": 30}],
                    },
                    "worker": {
                        "role": "subagent",
                        "status": "suspended",
                        "turnIndex": 1,
                        "parentId": None,
                        "closed": False,
                        "outputs": [{"acc": 10}],
                    },
                },
                "yields": [],
            },
        },
        "expectedReturn": {"sum": 45},
    }


def test_coro_spawn_resume_fork_close_reactive_session_and_dag_commutativity() -> None:
    task = _sample_coro_task()
    # 1. Verified gold teacher replay passes 100% cleanly!
    msgs = verified_messages(task, "harness.py")
    assert len(msgs) >= 8

    # 2. Forked branches (`branch_b` before `branch_a`) MUST commute in causal DAG!
    expected = task["expectedEffects"]
    swapped = [
        expected[0],  # spawn worker
        expected[1],  # resume worker
        expected[3],  # fork branch_b FIRST
        expected[2],  # fork branch_a SECOND
        expected[5],  # resume branch_b FIRST
        expected[7],  # close branch_b FIRST
        expected[4],  # resume branch_a SECOND
        expected[6],  # close branch_a SECOND
    ]
    res_commute = grade_causal_effect_trace(swapped, expected)
    assert res_commute["passed"], f"Parallel forked branches should commute: {res_commute}"

    # 3. Causal violation (`resume` before `spawn`) MUST fail!
    bad_order = [expected[1], expected[0]] + expected[2:]
    res_bad = grade_causal_effect_trace(bad_order, expected)
    assert not res_bad["passed"]

    # 4. Interactive ReactiveSession rejects wrong message or resuming closed coroutine
    sess = ReactiveSession(task)
    try:
        r0 = sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c0",
                        "type": "function",
                        "function": {
                            "name": "coro.spawn",
                            "arguments": json.dumps(
                                {"arguments": [{"coroId": "worker", "role": "subagent", "program": "worker", "kbFamily": "meta_ir_futamura"}]}
                            ),
                        },
                    }
                ],
            }
        )
        assert not r0["done"]
        # Wrong resume message must fail!
        r_bad = sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "coro.resume",
                            "arguments": json.dumps({"arguments": [{"coroId": "worker", "message": {"init": 999}}]}),
                        },
                    }
                ],
            }
        )
        assert r_bad["done"] and not r_bad["grade"]["success"]
    finally:
        sess.close()
