"""Wave 13B tests for automatic `context.handover` self-rescue on long tasks."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from tinker_js.runner import (
    Bridge,
    _ensure_handover_prompt_injection,
    _should_auto_enable_handover,
    load_config,
    rollout,
)

REPO = Path(__file__).resolve().parents[2]


class _FakeLongTaskBridge:
    """Minimal mock bridge recording `start` tasks and supporting one handover compaction."""

    def __init__(self, *, predeclare_handover: bool = False, include_tool_declare: bool = True):
        self.predeclare_handover = predeclare_handover
        self.include_tool_declare = include_tool_declare
        self.started_tasks: list[dict[str, Any]] = []
        self.steps: list[Any] = []
        self.closed: list[str] = []
        self._handover_count = 0
        self._base_messages: list[dict[str, Any]] = []

    def request(self, op: str, **payload: Any) -> dict[str, Any]:
        if op == "start":
            task = payload["task"]
            self.started_tasks.append(task)
            sys_content = "You are a deterministic execution engine."
            tools: list[dict[str, Any]] = [
                {
                    "type": "function",
                    "function": {
                        "name": "code.load",
                        "description": "Load repository files on demand.",
                        "parameters": {"type": "object", "properties": {"arguments": {"type": "array"}}},
                    },
                }
            ]
            if self.predeclare_handover:
                sys_content += "\n- Context compaction: you may invoke context.handover."
                tools.append({
                    "type": "function",
                    "function": {
                        "name": "context.handover",
                        "description": "Predeclared handover tool.",
                        "parameters": {"type": "object", "properties": {"state": {"type": "string"}}},
                    },
                })
            msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_content}]
            if self.include_tool_declare:
                msgs.append({"role": "tool_declare", "content": json.dumps(tools, separators=(",", ":"))})
            msgs.append({"role": "user", "content": f"Execute task {task.get('id', 't')}."})
            self._base_messages = msgs
            return {"sessionId": "sess-1", "messages": msgs}
        if op == "step":
            action = payload["action"]
            self.steps.append(action)
            if isinstance(action, dict) and action.get("tool_calls"):
                tc = action["tool_calls"][0]
                fn = tc["function"]["name"]
                if fn == "code.load":
                    payload_size = 2400 if self._handover_count == 0 else 200
                    return {
                        "done": False,
                        "messages": [
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", "c1"),
                                "name": "code.load",
                                "content": json.dumps({"status": "fulfilled", "value": [{"path": "src/a.js", "content": "x" * payload_size}]}),
                            }
                        ],
                    }
                if fn == "context.handover":
                    self._handover_count += 1
                    compacted = [
                        self._base_messages[0],
                        *(self._base_messages[1:2] if self.include_tool_declare else []),
                        {"role": "user", "content": "Compacted repo header."},
                        {"role": "user", "content": f"[Handover Continuation #{self._handover_count}] State preserved."},
                    ]
                    return {
                        "done": False,
                        "compacted": True,
                        "handoverCount": self._handover_count,
                        "compactedMessages": compacted,
                        "messages": [
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", "h1"),
                                "name": "context.handover",
                                "content": json.dumps({"status": "fulfilled", "value": {"compacted": True}}),
                            }
                        ],
                    }
            # Final answer turn
            if isinstance(action, str) and '"value":42' in action.replace(" ", ""):
                return {
                    "done": True,
                    "messages": [],
                    "grade": {"success": True, "reward": 1.0, "complete": True, "handoverCount": self._handover_count},
                }
            return {
                "done": True,
                "messages": [],
                "grade": {"success": False, "reward": 0.0, "complete": True, "reason": "wrong_answer"},
            }
        if op == "grade":
            return {"success": False, "reward": 0.0, "complete": False}
        if op == "close":
            self.closed.append(payload["sessionId"])
            return {"closed": True}
        raise AssertionError(f"Unexpected op: {op}")


class _ScriptedHandoverAdapter:
    """Adapter recording seen message windows and emitting scripted turns."""

    backend_name = "scripted-test"

    def __init__(self, turns: list[dict[str, Any]]):
        self.turns = list(turns)
        self.seen_messages: list[list[dict[str, Any]]] = []

    def sample(self, messages: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        self.seen_messages.append(messages)
        idx = len(self.seen_messages) - 1
        turn = self.turns[idx]
        return {
            "prompt_tokens": [1] * turn.get("prompt_token_count", 100),
            "token_ids": [2] * turn.get("gen_token_count", 16),
            "logprobs": [-0.1] * turn.get("gen_token_count", 16),
            "message": turn["message"],
            "text": turn.get("text"),
            "complete": True,
            "stop_reason": "stop",
        }


def _make_multifile_task(num_files: int, *, language: str = "js", enable_handover: bool = False) -> dict[str, Any]:
    files = {f"src/mod_{i}.js": f"export const v{i} = {i};\n" for i in range(num_files)}
    task: dict[str, Any] = {
        "id": f"mf-{num_files}-{language}",
        "family": "wave13b-long-handover-test",
        "language": language,
        "files": files,
        "entryFile": "src/mod_0.js",
        "initialLoadedFiles": ["src/mod_0.js"],
        "entry": "run",
        "args": [],
    }
    if enable_handover:
        task["enableHandover"] = True
    return task


class Wave13BLongTaskHandoverTests(unittest.TestCase):
    def test_config_defaults_validation_and_stage13_json(self):
        default_cfg = load_config()
        self.assertFalse(default_cfg["enable_handover_on_long_tasks"])
        self.assertEqual(default_cfg["handover_long_task_min_prompt_tokens"], 8192)

        with self.assertRaisesRegex(ValueError, "enable_handover_on_long_tasks"):
            load_config(overrides={"enable_handover_on_long_tasks": "yes"})
        with self.assertRaisesRegex(ValueError, "handover_long_task_min_prompt_tokens"):
            load_config(overrides={"handover_long_task_min_prompt_tokens": 0})
        with self.assertRaisesRegex(ValueError, "handover_long_task_min_prompt_tokens"):
            load_config(overrides={"handover_long_task_min_prompt_tokens": True})

        stage13 = load_config(REPO / "training/configs/inkling-messy-v11-stage13-rl.json")
        self.assertTrue(stage13["enable_handover_on_long_tasks"])
        self.assertEqual(stage13["handover_long_task_min_prompt_tokens"], 8192)
        self.assertEqual(stage13["handover_pressure_tokens"], 12288)

    def test_auto_enable_gating_rules(self):
        cfg_off = load_config(overrides={"enable_handover_on_long_tasks": False})
        cfg_on = load_config(overrides={"enable_handover_on_long_tasks": True, "handover_long_task_min_prompt_tokens": 8192})

        # Disabled -> never auto-enables
        self.assertFalse(_should_auto_enable_handover(_make_multifile_task(10), cfg_off))
        # Enabled + >= 6 files -> auto-enables
        self.assertTrue(_should_auto_enable_handover(_make_multifile_task(6), cfg_on))
        self.assertTrue(_should_auto_enable_handover(_make_multifile_task(8, language="py"), cfg_on))
        # Enabled + < 6 short files -> does NOT auto-enable
        self.assertFalse(_should_auto_enable_handover(_make_multifile_task(5), cfg_on))
        # Enabled + short single-file -> does NOT auto-enable
        short_single = {"id": "s1", "family": "f1", "source": "function run() { return 1; }", "entry": "run", "args": []}
        self.assertFalse(_should_auto_enable_handover(short_single, cfg_on))
        # Enabled + long single-file (>= 8192 est. tokens, ~33K chars) -> auto-enables
        long_single = {"id": "l1", "family": "f1", "source": "// " + ("a" * 34000) + "\nfunction run() { return 1; }", "entry": "run", "args": []}
        self.assertTrue(_should_auto_enable_handover(long_single, cfg_on))
        # Unsupported multilang / sql bridge -> never auto-enables
        self.assertFalse(_should_auto_enable_handover(_make_multifile_task(10, language="rust"), cfg_on))
        self.assertFalse(_should_auto_enable_handover(_make_multifile_task(10, language="sql"), cfg_on))

    def test_injection_and_no_duplication_when_already_declared(self):
        cfg_on = load_config(overrides={"enable_handover_on_long_tasks": True, "handover_pressure_tokens": 2048})
        cfg_off = load_config(overrides={"enable_handover_on_long_tasks": False, "handover_pressure_tokens": 2048})

        # 1. Disabled: NO injection on 6-file task
        task6 = _make_multifile_task(6)
        bridge_off = _FakeLongTaskBridge(predeclare_handover=False)
        adapter_off = _ScriptedHandoverAdapter([
            {"message": {"role": "assistant", "content": '{"status":"returned","value":42}'}},
        ])
        res_off = rollout(bridge_off, adapter_off, task6, cfg_off, seed=1)
        self.assertTrue(res_off["grade"]["success"])
        self.assertFalse(bridge_off.started_tasks[0].get("enableHandover", False))
        td_off = json.loads(adapter_off.seen_messages[0][1]["content"])
        self.assertEqual([t["function"]["name"] for t in td_off], ["code.load"])
        self.assertNotIn("context.handover", adapter_off.seen_messages[0][0]["content"])

        # 2. Enabled on short 3-file task: NO injection
        task3 = _make_multifile_task(3)
        bridge_short = _FakeLongTaskBridge(predeclare_handover=False)
        adapter_short = _ScriptedHandoverAdapter([
            {"message": {"role": "assistant", "content": '{"status":"returned","value":42}'}},
        ])
        res_short = rollout(bridge_short, adapter_short, task3, cfg_on, seed=2)
        self.assertTrue(res_short["grade"]["success"])
        self.assertFalse(bridge_short.started_tasks[0].get("enableHandover", False))
        td_short = json.loads(adapter_short.seen_messages[0][1]["content"])
        self.assertEqual([t["function"]["name"] for t in td_short], ["code.load"])

        # 3. Enabled on 6-file task (bridge doesn't predeclare): cleanly injects once, doesn't mutate caller task
        bridge_auto = _FakeLongTaskBridge(predeclare_handover=False)
        adapter_auto = _ScriptedHandoverAdapter([
            {"message": {"role": "assistant", "content": '{"status":"returned","value":42}'}},
        ])
        res_auto = rollout(bridge_auto, adapter_auto, task6, cfg_on, seed=3)
        self.assertTrue(res_auto["grade"]["success"])
        self.assertTrue(bridge_auto.started_tasks[0].get("enableHandover"))
        self.assertNotIn("enableHandover", task6)  # original task not mutated
        td_auto = json.loads(adapter_auto.seen_messages[0][1]["content"])
        self.assertEqual([t["function"]["name"] for t in td_auto], ["code.load", "context.handover"])
        self.assertIn("context.handover", adapter_auto.seen_messages[0][0]["content"])

        # 4. Predeclared bridge (or already-enabled task): ZERO duplicate declarations
        bridge_pre = _FakeLongTaskBridge(predeclare_handover=True)
        adapter_pre = _ScriptedHandoverAdapter([
            {"message": {"role": "assistant", "content": '{"status":"returned","value":42}'}},
        ])
        res_pre = rollout(bridge_pre, adapter_pre, task6, cfg_on, seed=4)
        self.assertTrue(res_pre["grade"]["success"])
        td_pre = json.loads(adapter_pre.seen_messages[0][1]["content"])
        names_pre = [t["function"]["name"] for t in td_pre]
        self.assertEqual(names_pre.count("context.handover"), 1)
        self.assertEqual(adapter_pre.seen_messages[0][0]["content"].count("context.handover"), 1)

        # 5. Direct helper idempotence when no tool_declare exists initially
        bare = [{"role": "system", "content": "Engine."}, {"role": "user", "content": "Run."}]
        once = _ensure_handover_prompt_injection(bare)
        twice = _ensure_handover_prompt_injection(once)
        self.assertEqual(once, twice)
        self.assertEqual(once[1]["role"], "tool_declare")
        self.assertEqual([t["function"]["name"] for t in json.loads(once[1]["content"])], ["context.handover"])

    def test_end_to_end_mocked_handover_continuation_without_pressure_loop(self):
        cfg = load_config(overrides={
            "enable_handover_on_long_tasks": True,
            "handover_long_task_min_prompt_tokens": 8192,
            "handover_pressure_tokens": 500,
            "max_turns": 8,
        })
        task = _make_multifile_task(7)  # non-dedicated (enableHandover absent)
        bridge = _FakeLongTaskBridge(predeclare_handover=False)
        adapter = _ScriptedHandoverAdapter([
            # Turn 0: code.load pushes active context past 500 tokens
            {
                "prompt_token_count": 300,
                "gen_token_count": 20,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_load",
                        "type": "function",
                        "function": {"name": "code.load", "arguments": json.dumps({"arguments": [{"path": "src/mod_1.js"}]})},
                    }],
                },
            },
            # Turn 1 (after pressure notice!): invoke context.handover
            {
                "prompt_token_count": 920,
                "gen_token_count": 24,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_ho",
                        "type": "function",
                        "function": {
                            "name": "context.handover",
                            "arguments": json.dumps({
                                "state": "Loaded mod_1; ready to compute final value 42.",
                                "load": [{"path": "src/mod_2.js", "mode": "file"}],
                                "drop_previous_code": True,
                            }),
                        },
                    }],
                },
            },
            # Turn 2 (segment 1, first post-handover turn): load another small file — must NOT immediately loop pressure notice!
            {
                "prompt_token_count": 600,
                "gen_token_count": 12,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_load2",
                        "type": "function",
                        "function": {"name": "code.load", "arguments": json.dumps({"arguments": [{"path": "src/mod_3.js"}]})},
                    }],
                },
            },
            # Turn 3 (segment 1): return verified answer 42
            {
                "prompt_token_count": 900,
                "gen_token_count": 10,
                "message": {"role": "assistant", "content": '{"status":"returned","value":42}'},
            },
        ])

        result = rollout(bridge, adapter, task, cfg, seed=11)
        self.assertTrue(result["grade"]["success"])
        self.assertEqual(result["handover_count"], 1)
        self.assertEqual(result["grade"]["handoverCount"], 1)
        self.assertEqual(len(result["samples"]), 4)
        self.assertEqual([s["segment_index"] for s in result["samples"]], [0, 0, 1, 1])
        self.assertTrue(result["samples"][1].get("is_handover_turn"))

        # Turn 1 must have seen the pressure notice
        turn1_notices = [m for m in adapter.seen_messages[1] if m.get("role") == "user" and "[Context Budget Notice]" in m.get("content", "")]
        self.assertEqual(len(turn1_notices), 1)
        # Turn 2 (first turn in segment 1 right after handover) must NOT have a pressure notice (no looping!)
        turn2_notices = [m for m in adapter.seen_messages[2] if m.get("role") == "user" and "[Context Budget Notice]" in m.get("content", "")]
        self.assertEqual(len(turn2_notices), 0)
        # Turn 3 (segment 1 with only +300 tokens growth < +1024) must also NOT loop a pressure notice
        turn3_notices = [m for m in adapter.seen_messages[3] if m.get("role") == "user" and "[Context Budget Notice]" in m.get("content", "")]
        self.assertEqual(len(turn3_notices), 0)

    def test_real_js_and_python_bridges_auto_handover_and_verify(self):
        cfg = load_config(overrides={
            "enable_handover_on_long_tasks": True,
            "handover_long_task_min_prompt_tokens": 8192,
            "handover_pressure_tokens": 120,  # small threshold to trigger on turn 1
            "max_turns": 6,
        })
        js_files = {
            "src/index.js": (
                "const { stepA } = require('./a.js');\n"
                "const { stepB } = require('./b.js');\n"
                "function main(x) { return stepB(stepA(x)); }\n"
                "module.exports = { main };\n"
            ),
            "src/a.js": "function stepA(x) { return x * 3 + 1; }\nmodule.exports = { stepA };\n",
            "src/b.js": "function stepB(y) { return y + 10; }\nmodule.exports = { stepB };\n",
            "src/c.js": "module.exports = { unused1: 1 };\n",
            "src/d.js": "module.exports = { unused2: 2 };\n",
            "src/e.js": "module.exports = { unused3: 3 };\n",
        }
        js_task = {
            "id": "wave13b-real-js-auto-ho",
            "family": "wave13b-real-js-auto-ho",
            "files": js_files,
            "entryFile": "src/index.js",
            "initialLoadedFiles": ["src/index.js"],
            "entry": "main",
            "args": [5],
        }
        py_files = {
            "app/main.py": (
                "from app.a import step_a\n"
                "from app.b import step_b\n"
                "def main(x):\n"
                "    return step_b(step_a(x))\n"
            ),
            "app/a.py": "def step_a(x):\n    return x * 3 + 1\n",
            "app/b.py": "def step_b(y):\n    return y + 10\n",
            "app/c.py": "UNUSED_C = 1\n",
            "app/d.py": "UNUSED_D = 2\n",
            "app/e.py": "UNUSED_E = 3\n",
        }
        py_task = {
            "id": "wave13b-real-py-auto-ho",
            "family": "wave13b-real-py-auto-ho",
            "language": "py",
            "files": py_files,
            "entryFile": "app/main.py",
            "initialLoadedFiles": ["app/main.py"],
            "entry": "main",
            "args": [5],
        }
        with Bridge(REPO, timeout=30) as bridge:
            for task, load_target in ((js_task, "src/b.js"), (py_task, "app/b.py")):
                adapter = _ScriptedHandoverAdapter([
                    {
                        "prompt_token_count": 200,
                        "gen_token_count": 20,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "ho_1",
                                "type": "function",
                                "function": {
                                    "name": "context.handover",
                                    "arguments": json.dumps({
                                        "state": "stepA(5)=16; next stepB(16)=26.",
                                        "load": [{"path": load_target, "mode": "file"}],
                                        "drop_previous_code": True,
                                    }),
                                },
                            }],
                        },
                    },
                    {
                        "prompt_token_count": 220,
                        "gen_token_count": 12,
                        "message": {
                            "role": "assistant",
                            "content": '```json\n{"type":"complete","kind":"return","arguments":[5],"value":26}\n```',
                        },
                    },
                ])
                res = rollout(bridge, adapter, task, cfg, seed=19)
                self.assertTrue(res["grade"]["success"], f"Failed for {task['id']}: {res['grade']}")
                self.assertEqual(res["handover_count"], 1)
                td = json.loads(adapter.seen_messages[0][1]["content"])
                names = [t["function"]["name"] for t in td]
                self.assertEqual(names.count("context.handover"), 1)


if __name__ == "__main__":
    unittest.main()
