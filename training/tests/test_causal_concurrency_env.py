"""Unit & real-corpus integration tests for `CausalConcurrencyEnv`."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from tinker_multimodal.causal_concurrency_env import CausalConcurrencyEnv
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env

REPO_ROOT = Path(__file__).resolve().parents[2]


def _assistant_text_and_thinking(msg: dict) -> tuple[str, str | None]:
    c = msg.get("content")
    if isinstance(c, list):
        thinking = "\n".join(str(p.get("thinking") or "") for p in c if isinstance(p, dict) and p.get("type") == "thinking") or None
        text = "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        return text, thinking
    return str(c or ""), None


def _build_valid_schedule_turns(row: dict) -> list[str]:
    """Generate a valid topological schedule (with critical-section mutex safety) from `row.verifier.causal_dag`."""
    from tinker_js.causal_concurrency_grader import build_causal_concurrency_dag

    v = row["verifier"]
    raw_dag = v["causal_dag"]
    dag = build_causal_concurrency_dag(
        raw_dag["events"],
        happens_before=raw_dag.get("happens_before", ()),
        critical_sections=raw_dag.get("critical_sections", ()),
        auto_infer=raw_dag.get("auto_infer", True),
        fifo_channels=raw_dag.get("fifo_channels", True),
    )
    preds: dict[str, set[str]] = {eid: set(dag.predecessors.get(eid, ())) for eid in dag.events}
    for e in dag.edges:
        preds[e.dst].add(e.src)
    for src, dsts in dag.reachable.items():
        for dst in dsts:
            preds[dst].add(src)

    # Map each critical section to its lock and members so we never interleave two CSs on the same lock
    cs_of: dict[str, int] = {}
    cs_lock: dict[int, str] = {}
    for idx, cs in enumerate(dag.critical_sections):
        cs_lock[idx] = cs.lock
        for eid in cs.all_ids:
            cs_of[eid] = idx

    done: set[str] = set()
    active_lock_cs: dict[str, int] = {}
    turns: list[str] = []

    while len(done) < len(dag.events):
        # Pick ready events greedily without violating mutex exclusion
        batch: list[str] = []
        locks_acquired_here: set[str] = set()
        for eid, ev in dag.events.items():
            if eid in done:
                continue
            if not preds[eid].issubset(done):
                continue
            cs_id = cs_of.get(eid)
            if ev.lock:
                if ev.lock_op == "acquire":
                    if ev.lock in active_lock_cs or ev.lock in locks_acquired_here:
                        continue
                    locks_acquired_here.add(ev.lock)
                    if cs_id is not None:
                        active_lock_cs[ev.lock] = cs_id
                elif ev.lock_op == "release":
                    if ev.lock not in active_lock_cs:
                        continue
                    if cs_id is not None and active_lock_cs.get(ev.lock) != cs_id:
                        continue
                elif ev.lock_op == "inside":
                    if ev.lock not in active_lock_cs:
                        continue
                    if cs_id is not None and active_lock_cs.get(ev.lock) != cs_id:
                        continue
            batch.append(eid)

        assert batch, f"Deadlock building schedule for {row.get('id')}; remaining={set(dag.events) - done}"
        blocks: list[str] = []
        for eid in batch:
            ev = dag.events[eid]
            args = list(ev.arguments)
            if ev.actor is not None:
                if args and isinstance(args[0], dict):
                    a0 = dict(args[0])
                    a0["actor"] = ev.actor
                    args[0] = a0
                else:
                    args = {"arguments": args, "actor": ev.actor}
            blocks.append("<tool_call>\n" + json.dumps({"name": ev.operation, "arguments": args}) + "\n</tool_call>")
            done.add(eid)
            if ev.lock and ev.lock_op == "release":
                active_lock_cs.pop(ev.lock, None)
        turns.append("\n".join(blocks))

    turns.append(
        json.dumps(
            {
                "return_value": v["expected_return"],
                "final_world_state": v["expected_world_state"],
            }
        )
    )
    return turns


class TestCausalConcurrencyEnv(unittest.TestCase):
    def _sample_channel_row(self) -> dict:
        return {
            "id": "unit-chan-fifo",
            "prompt": "Execute concurrent sends and receives on orders and refunds.",
            "verifier": {
                "kind": "causal_concurrency_dag",
                "causal_dag": {
                    "events": [
                        {"id": "s1", "operation": "chan.send", "arguments": [{"channel": "orders", "message_id": "o1", "v": 10}], "result": {"ok": True}},
                        {"id": "s2", "operation": "chan.send", "arguments": [{"channel": "refunds", "message_id": "r1", "v": -3}], "result": {"ok": True}},
                        {"id": "r1", "operation": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o1"}], "result": 10},
                        {"id": "r2", "operation": "chan.recv", "arguments": [{"channel": "refunds", "message_id": "r1"}], "result": -3},
                    ],
                    "happens_before": [],
                    "critical_sections": [],
                    "auto_infer": True,
                    "fifo_channels": True,
                },
                "expected_return": 7,
                "expected_world_state": {"net": 7},
            },
        }

    def test_multi_env_dispatch(self) -> None:
        row = self._sample_channel_row()
        self.assertEqual(classify_interactive_env(row), "causal_concurrency")
        env = create_interactive_env(row)
        self.assertIsInstance(env, CausalConcurrencyEnv)
        env.close()

    def test_parallel_and_sequential_valid_linearizations_pass(self) -> None:
        row = self._sample_channel_row()
        # 1. Parallel batched independent ops
        env = CausalConcurrencyEnv(row, max_turns=8)
        self.assertIn("final_world_state", env.messages[0]["content"])
        r1 = env.step(
            '<tool_call>\n{"name": "chan.send", "arguments": [{"channel": "orders", "message_id": "o1", "v": 10}]}\n</tool_call>\n'
            '<tool_call>\n{"name": "chan.send", "arguments": [{"channel": "refunds", "message_id": "r1", "v": -3}]}\n</tool_call>'
        )
        self.assertTrue(r1.is_tool_call)
        self.assertFalse(r1.done)
        self.assertEqual(len(r1.observation_messages), 2)
        self.assertFalse(r1.tool_result["any_rejected"])

        r2 = env.step(
            '<tool_call>\n{"name": "chan.recv", "arguments": [{"channel": "refunds", "message_id": "r1"}]}\n</tool_call>\n'
            '<tool_call>\n{"name": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o1"}]}\n</tool_call>'
        )
        self.assertFalse(r2.tool_result["any_rejected"])
        r3 = env.step('{"return_value": 7, "final_world_state": {"net": 7}}')
        self.assertTrue(r3.done)
        self.assertTrue(r3.passed)
        self.assertEqual(r3.reward, 1.0)
        self.assertTrue(r3.metrics["parallelism"]["used_parallel_tool_calls"])

        # 2. Pure sequential topological order also passes
        env2 = CausalConcurrencyEnv(row, max_turns=8)
        env2.step('<tool_call>{"name": "chan.send", "arguments": [{"channel": "refunds", "message_id": "r1", "v": -3}]}</tool_call>')
        env2.step('<tool_call>{"name": "chan.recv", "arguments": [{"channel": "refunds", "message_id": "r1"}]}</tool_call>')
        env2.step('<tool_call>{"name": "chan.send", "arguments": [{"channel": "orders", "message_id": "o1", "v": 10}]}</tool_call>')
        env2.step('<tool_call>{"name": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o1"}]}</tool_call>')
        final = env2.step('```json\n{"return_value": 7, "final_world_state": {"net": 7}}\n```')
        self.assertTrue(final.passed)

    def test_causal_violation_and_wrong_return_rejected(self) -> None:
        row = self._sample_channel_row()
        # Same-turn send + recv violates causal send->recv!
        env = CausalConcurrencyEnv(row, max_turns=8)
        r1 = env.step(
            '<tool_call>{"name": "chan.send", "arguments": [{"channel": "orders", "message_id": "o1", "v": 10}]}</tool_call>\n'
            '<tool_call>{"name": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o1"}]}</tool_call>'
        )
        self.assertTrue(r1.tool_result["any_rejected"])
        env.step(
            '<tool_call>{"name": "chan.send", "arguments": [{"channel": "refunds", "message_id": "r1", "v": -3}]}</tool_call>\n'
            '<tool_call>{"name": "chan.recv", "arguments": [{"channel": "refunds", "message_id": "r1"}]}</tool_call>'
        )
        final = env.step('{"return_value": 7, "final_world_state": {"net": 7}}')
        self.assertFalse(final.passed)
        self.assertEqual(final.reward, 0.0)

        # Wrong return_value fails
        env2 = CausalConcurrencyEnv(row, max_turns=8)
        for turn in _build_valid_schedule_turns(row)[:-1]:
            env2.step(turn)
        bad_ret = env2.step('{"return_value": 999, "final_world_state": {"net": 7}}')
        self.assertFalse(bad_ret.passed)
        self.assertFalse(bad_ret.metrics["return_value_ok"])

    def test_all_stage6_train_causal_dag_teachers_pass(self) -> None:
        train_p = REPO_ROOT / "runs/stage6-unified-clean/train_causal_dag.jsonl"
        teacher_p = REPO_ROOT / "runs/stage6-unified-clean/teacher.jsonl"
        if not train_p.is_file() or not teacher_p.is_file():
            self.skipTest("Stage 6 unified causal_dag files not present")

        train_rows = [json.loads(l) for l in train_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        teachers: dict[str, dict] = {}
        for l in teacher_p.read_text(encoding="utf-8").splitlines():
            if not l.strip():
                continue
            t = json.loads(l)
            tid = t.get("task_id") or t.get("id")
            if tid:
                teachers[str(tid)] = t

        self.assertEqual(len(train_rows), 9)
        for row in train_rows:
            t = teachers[row["id"]]
            env = create_interactive_env(row, max_turns=16)
            self.assertIsInstance(env, CausalConcurrencyEnv)
            last_res = None
            for m in t["messages"]:
                if m.get("role") != "assistant":
                    continue
                text, thinking = _assistant_text_and_thinking(m)
                last_res = env.step(text, thinking=thinking)
            self.assertIsNotNone(last_res)
            self.assertTrue(last_res.done, f"Did not finish {row['id']}")
            self.assertTrue(last_res.passed, f"Teacher failed {row['id']}: {last_res.metrics}")
            env.close()

    def test_all_stage6_dev_causal_dag_rows_executable(self) -> None:
        dev_p = REPO_ROOT / "runs/stage6-unified-clean/dev_causal_dag.jsonl"
        if not dev_p.is_file():
            self.skipTest("Stage 6 dev_causal_dag.jsonl not present")

        dev_rows = [json.loads(l) for l in dev_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(dev_rows), 4)
        for row in dev_rows:
            env = create_interactive_env(row, max_turns=20)
            self.assertIsInstance(env, CausalConcurrencyEnv)
            self.assertEqual(env.messages[0]["role"], "system")
            self.assertIn("Available host operations", env.messages[0]["content"])
            self.assertIn("final_world_state", env.messages[0]["content"])
            user_msg = next(m for m in env.messages if m["role"] == "user")
            self.assertIn("<tool_call>", str(user_msg["content"]))
            turns = _build_valid_schedule_turns(row)
            last_res = None
            for t_text in turns:
                last_res = env.step(t_text)
            self.assertIsNotNone(last_res)
            self.assertTrue(last_res.done, f"Dev task did not finish: {row['id']}")
            self.assertTrue(last_res.passed, f"Dev task failed valid schedule {row['id']}: {last_res.metrics}")
            env.close()

    def test_unknown_operation_returns_allowed_operations_and_prompt_footer_not_suppressed(self) -> None:
        row = {
            "id": "unit-causal-footer-ops",
            "prompt": "Run concurrent pipeline and output final_world_state JSON.",
            "verifier": {
                "kind": "causal_concurrency_dag",
                "causal_dag": {
                    "events": [
                        {
                            "id": "e1",
                            "operation": "http.request",
                            "actor": "p1",
                            "arguments": [{"method": "GET", "url": "http://feed.local/a"}],
                            "result": {"status": 200, "body": "ok"},
                        }
                    ]
                },
                "expected_return": {"ok": True},
                "expected_world_state": {},
            },
        }
        env = create_interactive_env(row, max_turns=8)
        self.assertIsInstance(env, CausalConcurrencyEnv)
        self.assertEqual(env.messages[0]["role"], "system")
        self.assertIn("http.request", env.messages[0]["content"])
        user_msg = next(m for m in env.messages if m["role"] == "user")
        self.assertIn("<tool_call>", str(user_msg["content"]))
        self.assertIn("http.request", str(user_msg["content"]))
        bad = env.step('<tool_call>\n{"name": "web.visit", "arguments": ["http://example.com"]}\n</tool_call>')
        obs_payload = json.loads(str(bad.observation_messages[0]["content"]))
        self.assertEqual(obs_payload["status"], "rejected")
        self.assertIn("allowed_operations", obs_payload)
        self.assertIn("allowed_actors", obs_payload)
        self.assertIn("http.request", obs_payload["allowed_operations"])
        env.close()

    def test_top_level_actor_positional_lock_and_dict_kv_pass_end_to_end(self) -> None:
        row = {
            "id": "unit-causal-toplevel-actor",
            "prompt": "Acquire lock shard_hot_8 for w1, set kv shard_hot_8/bal=180, release lock.",
            "verifier": {
                "kind": "causal_concurrency_dag",
                "causal_dag": {
                    "events": [
                        {"id": "a1", "operation": "lock.acquire", "actor": "w1", "lock": "shard_hot_8", "lock_op": "acquire", "critical_section": "cs1", "arguments": [{"lock": "shard_hot_8"}], "result": {"acquired": True}},
                        {"id": "w1", "operation": "kv.set", "actor": "w1", "lock": "shard_hot_8", "lock_op": "inside", "critical_section": "cs1", "arguments": ["shard_hot_8/bal", 180], "result": {"ok": True}},
                        {"id": "r1", "operation": "lock.release", "actor": "w1", "lock": "shard_hot_8", "lock_op": "release", "critical_section": "cs1", "arguments": [{"lock": "shard_hot_8"}], "result": {"released": True}},
                    ],
                    "happens_before": [{"from": "a1", "to": "w1"}, {"from": "w1", "to": "r1"}],
                    "critical_sections": [{"cs_id": "cs1", "lock": "shard_hot_8", "actor": "w1", "acquire_id": "a1", "inner_ids": ["w1"], "release_id": "r1"}],
                },
                "expected_return": {"bal": 180},
                "expected_world_state": {"shard_hot_8/bal": 180},
            },
        }
        env = create_interactive_env(row, max_turns=8)
        self.assertIn("w1", env.messages[0]["content"])
        # Omitting actor must produce actionable missing_actor + allowed_actors hint
        miss = env.step('<tool_call>\n{"name": "lock.acquire", "arguments": ["shard_hot_8"]}\n</tool_call>')
        miss_obs = json.loads(str(miss.observation_messages[0]["content"]))
        self.assertIn("missing_actor", miss_obs["error"])
        self.assertEqual(miss_obs["allowed_actors"], ["w1"])
        # Now emit top-level "actor" + positional lock arg + dict kv.set arg -> MUST PASS!
        r1 = env.step('<tool_call>\n{"name": "lock.acquire", "actor": "w1", "arguments": ["shard_hot_8"]}\n</tool_call>')
        self.assertEqual(json.loads(str(r1.observation_messages[0]["content"]))["status"], "fulfilled")
        r2 = env.step('<tool_call>\n{"name": "kv.set", "actor": "w1", "arguments": {"key": "shard_hot_8/bal", "value": 180}}\n</tool_call>')
        self.assertEqual(json.loads(str(r2.observation_messages[0]["content"]))["status"], "fulfilled")
        r3 = env.step('<tool_call>\n{"name": "lock.release", "actor": "w1", "arguments": ["shard_hot_8"]}\n</tool_call>')
        self.assertEqual(json.loads(str(r3.observation_messages[0]["content"]))["status"], "fulfilled")
        fin = env.step('{"return_value": {"bal": 180}, "final_world_state": {"shard_hot_8/bal": 180}}')
        self.assertTrue(fin.done and fin.passed, fin.metrics)
        env.close()

    def test_semantic_chan_amount_barrier_positional_and_fs_json_formatting(self) -> None:
        row = {
            "id": "unit-causal-semantic-amount-barrier-fsjson",
            "prompt": "Send amount 25 on orders, recv, wait on barrier phase 0, write JSON report.",
            "verifier": {
                "kind": "causal_concurrency_dag",
                "causal_dag": {
                    "events": [
                        {"id": "s1", "operation": "chan.send", "arguments": [{"channel": "orders", "message_id": "o1", "amount": 25}], "result": {"ok": True}},
                        {"id": "r1", "operation": "chan.recv", "arguments": [{"channel": "orders", "message_id": "o1"}], "result": 25},
                        {"id": "b1", "operation": "barrier.wait", "arguments": [{"barrier": "sync_0", "phase": 0}], "result": {"ok": True}},
                        {"id": "w1", "operation": "fs.writeText", "arguments": ["/out/res.json", '{"a":1,"b":25}'], "result": {"ok": True}},
                    ],
                    "happens_before": [{"from": "s1", "to": "r1"}, {"from": "r1", "to": "b1"}, {"from": "b1", "to": "w1"}],
                    "fifo_channels": True,
                },
                "expected_return": 25,
                "expected_world_state": {"/out/res.json": '{"a":1,"b":25}'},
            },
        }
        env = create_interactive_env(row, max_turns=8)
        # Positional chan.send without secret message_id must match amount=25!
        r1 = env.step('<tool_call>\n{"name": "chan.send", "arguments": ["orders", 25]}\n</tool_call>')
        self.assertEqual(json.loads(str(r1.observation_messages[0]["content"]))["status"], "fulfilled")
        r2 = env.step('<tool_call>\n{"name": "chan.recv", "arguments": ["orders"]}\n</tool_call>')
        self.assertEqual(json.loads(str(r2.observation_messages[0]["content"]))["status"], "fulfilled")
        # Positional barrier.wait [name, phase] must match!
        r3 = env.step('<tool_call>\n{"name": "barrier.wait", "arguments": ["sync_0", 0]}\n</tool_call>')
        self.assertEqual(json.loads(str(r3.observation_messages[0]["content"]))["status"], "fulfilled")
        # Spaced/reordered JSON in fs.writeText must match semantically!
        r4 = env.step('<tool_call>\n{"name": "fs.writeText", "arguments": ["/out/res.json", "{\\"b\\": 25, \\"a\\": 1}"]}\n</tool_call>')
        self.assertEqual(json.loads(str(r4.observation_messages[0]["content"]))["status"], "fulfilled")
        fin = env.step('{"return_value": 25, "final_world_state": {"/out/res.json": "{\\"b\\": 25, \\"a\\": 1}"}}')
        self.assertTrue(fin.done and fin.passed, fin.metrics)
        env.close()


if __name__ == "__main__":
    unittest.main()
