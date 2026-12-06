"""Unit tests for Hybrid Option 4 External Scratch Memory (`scratch://` + `scratch.mem`)."""
from __future__ import annotations

import json
import unittest

from tinker_js.prompt_standards import enhance_messages_prompts
from tinker_js.scratch_memory import (
    SCRATCH_MEM_TOOL_DECLARATION,
    SCRATCH_MEM_TOOL_NAME,
    ScratchMemoryStore,
    compute_scratch_reward_delta,
)
from tinker_multimodal.transform_env import TransformRepoEnv


class TestScratchMemoryStore(unittest.TestCase):
    def test_kv_patch_slice_search_and_bytes(self) -> None:
        mem = ScratchMemoryStore()
        res = mem.execute({
            "ops": [
                {"op": "set", "key": "symbols", "value": {"foo": {"arity": 2, "pure": True}, "bar": {"arity": 1}}},
                {"op": "set", "key": "items", "value": list(range(100))},
                {"op": "patch", "key": "symbols", "updates": {"baz": {"arity": 3}}},
                {"op": "patch", "key": "items", "index": 5, "value": 999},
                {"op": "append", "key": "notes", "value": "phase1;"},
                {"op": "append", "key": "notes", "value": "phase2"},
                {"op": "bytes_set", "key": "wasm:heap", "offset": 4, "hex": "48656c6c6f"},
            ]
        })
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["results"]), 7)

        r2 = mem.execute({
            "ops": [
                {"op": "get", "key": "symbols", "path": "baz.arity"},
                {"op": "get", "key": "items", "start": 4, "end": 7},
                {"op": "get", "key": "notes"},
                {"op": "bytes_get", "key": "wasm:heap", "offset": 4, "length": 5, "encoding": "utf8"},
                {"op": "bytes_get", "key": "wasm:heap", "offset": 0, "length": 4, "encoding": "hex"},
                {"op": "keys"},
                {"op": "search", "pattern": "arity"},
                {"op": "delete", "key": "notes"},
            ]
        })
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["results"][0]["value"], 3)
        self.assertEqual(r2["results"][1]["value"], [4, 999, 6])
        self.assertEqual(r2["results"][1]["total_len"], 100)
        self.assertEqual(r2["results"][2]["value"], "phase1;phase2")
        self.assertEqual(r2["results"][3]["utf8"], "Hello")
        self.assertEqual(r2["results"][4]["hex"], "00000000")
        self.assertEqual(r2["results"][5]["count"], 4)
        self.assertGreaterEqual(r2["results"][6]["count"], 1)
        self.assertTrue(r2["results"][7]["deleted"])
        st = mem.stats()
        self.assertEqual(st["scratch_calls"], 2)
        self.assertEqual(st["scratch_ops"], 15)
        self.assertEqual(SCRATCH_MEM_TOOL_DECLARATION["function"]["name"], SCRATCH_MEM_TOOL_NAME)

    def test_two_phase_reward_shaping(self) -> None:
        # Phase 1: encourage on passing large task, NEVER reward failed task
        self.assertEqual(compute_scratch_reward_delta(passed=True, scratch_calls=2, encourage_bonus=0.05), 0.05)
        self.assertEqual(compute_scratch_reward_delta(passed=False, scratch_calls=2, encourage_bonus=0.05), 0.0)
        self.assertEqual(compute_scratch_reward_delta(passed=True, scratch_calls=0, encourage_bonus=0.05), 0.0)
        # Phase 2: resource cost beyond free_calls
        self.assertEqual(compute_scratch_reward_delta(passed=True, scratch_calls=2, cost_per_call=0.02, free_calls=2), 0.0)
        self.assertAlmostEqual(compute_scratch_reward_delta(passed=True, scratch_calls=5, cost_per_call=0.02, free_calls=2), -0.06)

    def test_prompt_standard_scratch(self) -> None:
        msgs = enhance_messages_prompts([{"role": "system", "content": "Base"}], allow_scratch_memory=True)
        self.assertIn("[External Scratch Memory]", msgs[0]["content"])
        self.assertIn("offload(scratch", msgs[0]["content"])


class TestTransformEnvScratchNamespace(unittest.TestCase):
    def test_scratch_isolated_and_untracked(self) -> None:
        row = {
            "id": "scratch_ns_test",
            "prompt": "Port module",
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": {"src/index.js": "module.exports = 42;\n"},
                "target_contract": {"language": "javascript", "entry": "index.js", "run_interface": {"kind": "cli"}},
                "target_edit_files": ["index.js"],
                "public_cases": [{"argv": [], "expected": {"exit": 0, "stdout": "", "stderr": ""}}],
                "private_cases": [{"argv": [], "expected": {"exit": 0, "stdout": "", "stderr": ""}}],
            },
        }
        env = TransformRepoEnv(row)
        try:
            # 1. Writing scratch:// succeeds even with tight target_edit_files=["index.js"]
            r_edit = env._apply_edits_atomic({
                "edits": [{"file": "scratch://tables/bta.json", "json_content": {"env": ["static", "dynamic"], "n": 128}}]
            })
            self.assertTrue(r_edit["ok"], r_edit)
            # 2. Scratch-only write must NOT set _applied_valid_edit (untracked for dst:// progress!)
            self.assertFalse(getattr(env, "_applied_valid_edit", False))
            self.assertEqual(env._scratch_writes, 1)
            # 3. Scan/search/read works on scratch://
            r_read = env._read_one({"path": "scratch://tables/bta.json", "start_line": 1, "end_line": 10}, 4096)
            self.assertTrue(r_read["ok"], r_read)
            self.assertIn("dynamic", json.dumps(r_read))
            self.assertEqual(env._scratch_reads, 1)
            r_search = env._tool_search({"pattern": "dynamic", "glob": "scratch/**"})
            self.assertTrue(r_search["ok"], r_search)
            self.assertGreaterEqual(r_search["match_count"], 1)
            # 4. context.handover workspace state lists scratch_files metadata
            ws_state = env._workspace_state()
            self.assertTrue(any(f["path"] == "scratch://tables/bta.json" for f in ws_state.get("scratch_files", [])))
            # 5. dst:// does not contain scratch/
            self.assertFalse((env._require_ws() / "dst" / "tables").exists())
        finally:
            env.close()


class TestBridgeScratchInterception(unittest.TestCase):
    def test_scratch_mem_intercepted_locally_and_persists_across_handover(self) -> None:
        from tinker_js.runner import rollout

        class _FakeBridge:
            def __init__(self) -> None:
                self.steps: list[dict] = []

            def request(self, cmd: str, **kwargs):
                if cmd == "start":
                    return {
                        "sessionId": "s1",
                        "messages": [
                            {"role": "system", "content": "Execute program."},
                            {"role": "user", "content": "Run large task."},
                        ],
                    }
                if cmd == "step":
                    self.steps.append(kwargs["action"])
                    if len(self.steps) == 1:
                        # Simulate context.handover compaction
                        return {
                            "done": False,
                            "compacted": True,
                            "handoverCount": 1,
                            "compactedMessages": [
                                {"role": "system", "content": "Execute program."},
                                {"role": "user", "content": "Resumed after handover."},
                            ],
                        }
                    return {"done": True, "messages": [], "grade": {"success": True, "reward": 1.0, "externalCalls": 0}}
                if cmd == "close":
                    return {"ok": True}
                return {"ok": True}

        class _FakeAdapter:
            def __init__(self) -> None:
                self.turn = 0
                self.seen_messages: list[list[dict]] = []

            def sample(self, messages, **kwargs):
                self.seen_messages.append(messages)
                self.turn += 1
                if self.turn == 1:
                    # Pure scratch.mem turn — must NEVER hit Bridge!
                    return {
                        "token_ids": [1, 2, 3],
                        "complete": True,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "sc1",
                                "type": "function",
                                "function": {
                                    "name": "scratch.mem",
                                    "arguments": json.dumps({"ops": [{"op": "set", "key": "tbl", "value": {"k": 42}}]}),
                                },
                            }],
                        },
                    }
                if self.turn == 2:
                    # Trigger handover on Bridge
                    return {
                        "token_ids": [4, 5],
                        "complete": True,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "ho1",
                                "type": "function",
                                "function": {"name": "context.handover", "arguments": '{"state":"see scratch tbl"}'},
                            }],
                        },
                    }
                if self.turn == 3:
                    # Read persisted scratch key AFTER handover — must still be there & NOT hit Bridge!
                    return {
                        "token_ids": [6, 7],
                        "complete": True,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "sc2",
                                "type": "function",
                                "function": {
                                    "name": "scratch.mem",
                                    "arguments": json.dumps({"ops": [{"op": "get", "key": "tbl", "path": "k"}]}),
                                },
                            }],
                        },
                    }
                return {
                    "token_ids": [8, 9],
                    "complete": True,
                    "text": '{"result": 42}',
                    "message": {"role": "assistant", "content": '{"result": 42}'},
                }

        bridge = _FakeBridge()
        adapter = _FakeAdapter()
        cfg = {
            "max_turns": 8,
            "max_tokens": 512,
            "max_generated_tokens": 4096,
            "length_penalty": 0.0,
            "length_scale_tokens": 2048,
            "enable_scratch_mem": True,
        }
        rec = rollout(bridge, adapter, {"id": "t_sc"}, cfg, seed=1)
        self.assertTrue(rec["grade"]["success"])
        # Bridge must ONLY have seen 2 steps (handover + final answer), NEVER the 2 scratch.mem turns!
        self.assertEqual(len(bridge.steps), 2)
        self.assertEqual(rec["grade"]["scratchCalls"], 2)
        self.assertEqual(rec["grade"]["scratchStats"]["scratch_ops"], 2)
        # Turn 3 prompt after handover must include the [Scratch Memory Manifest] listing `tbl`!
        turn3_str = json.dumps(adapter.seen_messages[2])
        self.assertIn("[Scratch Memory Manifest]", turn3_str)
        self.assertIn("tbl", turn3_str)
        # Turn 4 prompt must see the persisted value `42` returned from scratch.mem!
        last_tool_payload = json.loads(adapter.seen_messages[3][-1]["content"])
        self.assertEqual(last_tool_payload["results"][0]["value"], 42)


if __name__ == "__main__":
    unittest.main()
