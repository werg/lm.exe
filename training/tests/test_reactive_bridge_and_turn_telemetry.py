"""Unit tests for ReactiveSession context.handover, semantic arg equivalence, and early zero-write turn telemetry."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from tinker_multilang.causal_dag import effects_semantically_match
from tinker_multilang.reactive import ReactiveSession


class TestReactiveBridgeAndTurnTelemetry(unittest.TestCase):
    def test_effects_semantically_match_zero_arg_and_scpi_positional(self) -> None:
        # mujoco.observe: [] == [{}]
        self.assertTrue(
            effects_semantically_match(
                {"operation": "mujoco.observe", "arguments": []},
                {"operation": "mujoco.observe", "arguments": [{}]},
            )
        )
        # io.readLine: [] == [{}] == [{"maxBytes": 65536}], explicit different maxBytes still fails
        self.assertTrue(
            effects_semantically_match(
                {"operation": "io.readLine", "arguments": []},
                {"operation": "io.readLine", "arguments": [{"maxBytes": 65536}]},
            )
        )
        self.assertTrue(
            effects_semantically_match(
                {"operation": "io.readLine", "arguments": [{}]},
                {"operation": "io.readLine", "arguments": [{"maxBytes": 65536}]},
            )
        )
        self.assertFalse(
            effects_semantically_match(
                {"operation": "io.readLine", "arguments": [{"maxBytes": 128}]},
                {"operation": "io.readLine", "arguments": [{"maxBytes": 65536}]},
            )
        )
        # scpi.query / scpi.write: positional (resource, cmd) or (cmd,) matches {"command": cmd}
        self.assertTrue(
            effects_semantically_match(
                {"operation": "scpi.query", "arguments": ["TCPIP::192.0.2.10::INSTR", ":SYSTem:GRID?"]},
                {"operation": "scpi.query", "arguments": [{"command": ":SYSTem:GRID?"}]},
            )
        )
        self.assertTrue(
            effects_semantically_match(
                {"operation": "scpi.query", "arguments": [":SYSTem:GRID?"]},
                {"operation": "scpi.query", "arguments": [{"command": ":SYSTem:GRID?"}]},
            )
        )
        self.assertFalse(
            effects_semantically_match(
                {"operation": "scpi.query", "arguments": ["TCPIP::192.0.2.10::INSTR", ":WRONG:CMD?"]},
                {"operation": "scpi.query", "arguments": [{"command": ":SYSTem:GRID?"}]},
            )
        )

    def test_reactive_session_handles_handover_and_normalized_args(self) -> None:
        task = {
            "id": "test-reactive-io-handover",
            "language": "python",
            "worldMode": "reactive",
            "files": {"main.py": "line = input()\nprint(line)\n"},
            "prompt": "Read one line from stdin and echo it.",
            "declaredTools": ["code.load", "io.readLine", "io.write"],
            "initialWorld": {"stdin": "hello\n"},
            "expectedFinalWorld": {"browser": {}, "stdout": "hello\n", "stderr": ""},
            "expectedReturn": None,
            "expectedEffects": [
                {"operation": "io.readLine", "arguments": [{"maxBytes": 65536}], "result": {"data": "hello\n", "eof": False}},
                {"operation": "io.write", "arguments": [{"stream": "stdout", "data": "hello\n"}], "result": {"bytes": 6}},
            ],
        }
        session = ReactiveSession(task)
        try:
            # 1) Call context.handover mid-session -> must compact cleanly instead of raising invalid-action-or-causal-order!
            ho_call = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_ho",
                        "type": "function",
                        "function": {
                            "name": "context.handover",
                            "arguments": json.dumps(
                                {
                                    "state": "Loaded main.py; next step is io.readLine then io.write.",
                                    "load": [{"path": "src://main.py"}],
                                    "drop_previous_code": True,
                                }
                            ),
                        },
                    }
                ],
            }
            out_ho = session.step(ho_call)
            self.assertFalse(out_ho["done"])
            self.assertTrue(out_ho.get("compacted"))
            self.assertEqual(out_ho.get("handoverCount"), 1)
            cmsgs = out_ho.get("compactedMessages") or []
            self.assertEqual([m["role"] for m in cmsgs], ["system", "tool_declare", "user"])
            self.assertIn("[Context Handover #1]", cmsgs[2]["content"])

            # 2) Call io.readLine with [] (zero args) -> matches [{"maxBytes": 65536}] and executes live host cleanly!
            rl_call = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_rl",
                        "type": "function",
                        "function": {"name": "io.readLine", "arguments": json.dumps({"arguments": []})},
                    }
                ],
            }
            out_rl = session.step(rl_call)
            self.assertFalse(out_rl["done"])
            obs_payload = json.loads(out_rl["messages"][0]["content"])
            self.assertEqual(obs_payload["status"], "fulfilled")
            self.assertEqual(obs_payload["value"]["data"], "hello\n")

            # 3) Write stdout & complete
            wr_call = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_wr",
                        "type": "function",
                        "function": {
                            "name": "io.write",
                            "arguments": json.dumps({"arguments": [{"stream": "stdout", "data": "hello\n"}]}),
                        },
                    }
                ],
            }
            out_wr = session.step(wr_call)
            self.assertFalse(out_wr["done"])
            fin = session.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": None})})
            self.assertTrue(fin["done"])
            self.assertTrue(fin["grade"]["success"])
            self.assertEqual(fin["grade"]["handoverCount"], 1)
        finally:
            session.close()

    def test_large_repo_env_zero_write_early_turn_telemetry(self) -> None:
        from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv

        # Minimal smoke check on the turn-budget + duplicate-call hint logic
        self.assertTrue(hasattr(LargeRepoExecLoopEnv, "step"))
        src = Path(__file__).resolve().parents[1] / "tinker_multimodal" / "large_repo_env.py"
        txt = src.read_text(encoding="utf-8")
        self.assertIn("0 edits written yet", txt)
        self.assertIn("rem in (3, 4)", txt)
        self.assertIn("duplicate_call_warning", txt)
        self.assertIn("_read_only_turns_since_edit", txt)

    def test_reactive_tool_declarations_include_explicit_schemas(self) -> None:
        from tinker_multilang.execution import _tool_declaration

        for op, expected_token in [
            ("dom.commit", "eventId"),
            ("mujoco.observe", "qpos"),
            ("mujoco.step", "ctrl"),
            ("scpi.query", "command"),
            ("scpi.write", "command"),
            ("browser.download", "filename"),
            ("epics.get", "pv"),
            ("can.send", "arbitration_id"),
        ]:
            decl = _tool_declaration(op, "python")
            desc = decl["function"]["description"]
            self.assertIn(expected_token, desc, f"{op} schema missing {expected_token!r}: {desc!r}")

    def test_state_note_rollout_caps_non_final_segments_at_4096_when_max_tokens_ge_6144(self) -> None:
        from types import SimpleNamespace
        from tinker_js.state_note import run_state_note_rollout

        seen_max_tokens: list[int] = []

        class _FakePromptMI:
            length = 200

        class _FakeRenderer:
            def __init__(self) -> None:
                self._resps = [
                    ("Partial reasoning cleanly up to 4096 tokens.", ""),
                    ("", "<state_note>\nState: idx=128, acc=99, next=finalize.\n</state_note>"),
                    ("Final segment finishes cleanly.", '```json\n{"ok": 99}\n```'),
                ]
                self._i = 0

            def get_stop_sequences(self):
                return []

            def build_generation_prompt(self, msgs, effort=0.5):
                return _FakePromptMI()

            def parse_response(self, toks):
                th, vis = self._resps[self._i]
                self._i += 1
                parts = []
                if th:
                    parts.append({"type": "thinking", "thinking": th})
                if vis:
                    parts.append({"type": "text", "text": vis})
                return {"role": "assistant", "content": parts}, True

        class _FakeSampler:
            def __init__(self) -> None:
                self._lens = [4096, 80, 120]
                self._stops = ["length", "stop", "stop"]
                self._i = 0

            def sample(self, prompt, num_samples, sampling_params):
                seen_max_tokens.append(int(sampling_params.max_tokens))
                n = self._lens[self._i]
                sr = self._stops[self._i]
                self._i += 1
                seq = SimpleNamespace(tokens=list(range(1000, 1000 + n)), logprobs=[-0.1] * n, stop_reason=sr)
                return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[seq]))

        res = run_state_note_rollout(
            _FakeSampler(),
            _FakeRenderer(),
            [{"role": "user", "content": "Execute long AlienLang program."}],
            max_tokens=8192,
            max_segments=2,
            non_final_segment_cap=4096,
        )
        # Opt-in non_final_segment_cap=4096 caps Segment 0, checkpoint capped at 2048, final segment gets full 8192!
        self.assertEqual(seen_max_tokens, [4096, 2048, 8192])
        self.assertEqual(res["budget_checkpoints"], 1)
        self.assertFalse(res["truncated"])
        self.assertIn("99", res["final_visible"])

        # Default (non_final_segment_cap=None) preserves full caller max_tokens on Segment 0
        seen_default: list[int] = []

        class _DefaultSampler:
            def sample(self, prompt, num_samples, sampling_params):
                seen_default.append(int(sampling_params.max_tokens))
                seq = SimpleNamespace(tokens=list(range(1000, 1120)), logprobs=[-0.1] * 120, stop_reason="stop")
                return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[seq]))

        class _DefaultRenderer(_FakeRenderer):
            def __init__(self) -> None:
                self._resps = [("Finishes cleanly in segment 0.", '```json\n{"ok": 42}\n```')]
                self._i = 0

        res_def = run_state_note_rollout(
            _DefaultSampler(),
            _DefaultRenderer(),
            [{"role": "user", "content": "Execute task."}],
            max_tokens=8192,
            max_segments=2,
        )
        self.assertEqual(seen_default, [8192])
        self.assertFalse(res_def["truncated"])

    def test_large_repo_weakness_fixes_autograde_batch_tip_opaque_and_scratch_manifest(self) -> None:
        from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv

        files = {f"src/mod_{i}.py": f"def f{i}(x):\n    return x + {i}\n" for i in range(9)}
        files["src/target.py"] = "def add(a, b):\n    return a - b\n"
        files["tests/test_target.py"] = "from src.target import add\nassert add(2, 3) == 5\n"
        row = {
            "id": "unit-weakness-fixes",
            "track": "opaque_stripped_binaries",
            "prompt": "Fix add(a, b) in src/target.py.",
            "verifier": {
                "kind": "large_repo_bugfix",
                "files": files,
                "public_test_cmd": "python3 tests/test_target.py",
                "private_test_cmd": "python3 tests/test_target.py",
                "target_files": ["src/target.py"],
            },
        }
        env = LargeRepoExecLoopEnv(row, max_turns=5)
        try:
            self.assertTrue(LargeRepoExecLoopEnv.AUTO_GRADE_ON_TURN_LIMIT)
            self.assertIn("Opaque binary workflow:", env.messages[0]["content"])
            # 3 serial single-file repo.read calls trigger batch_read_tip on >= 8-file repo
            for i in range(3):
                r = env.step(f'<tool_call>\n{{"name": "repo.read", "arguments": {{"path": "src/mod_{i}.py"}}}}\n</tool_call>')
                if i < 2:
                    self.assertNotIn("batch_read_tip", r.tool_result)
                else:
                    self.assertIn("batch_read_tip", r.tool_result)
            # Persist scratch file and verify handover workspace state lists scratch_files + handover_count
            (env.workspace_dir / "scratch").mkdir(exist_ok=True)
            (env.workspace_dir / "scratch" / "notes.txt").write_text("phase1=ok\n", encoding="utf-8")
            r_ho = env.step('<tool_call>\n{"name": "context.handover", "arguments": {"state": "ready to patch"}}\n</tool_call>')
            self.assertEqual(r_ho.tool_result.get("handover_count"), 1)
            sfiles = r_ho.tool_result.get("scratch_files") or []
            self.assertTrue(any(s["path"] == "scratch://notes.txt" for s in sfiles))
            # Final turn applies valid fix -> auto-graded and PASSES even on turn-budget expiry!
            r_final = env.step(
                '<tool_call>\n{"name": "repo.edit", "arguments": {"path": "src/target.py", "old_str": "return a - b", "new_str": "return a + b"}}\n</tool_call>'
            )
            self.assertTrue(r_final.done)
            self.assertTrue(r_final.passed)
            self.assertTrue(r_final.metrics.get("auto_graded_on_turn_limit"))
        finally:
            env.close()

    def test_reactive_event_recv_dom_commit_and_bare_dict_tool_call(self) -> None:
        from tinker_multilang.causal_dag import effects_semantically_match
        from tinker_py.execution import parse_student_action

        # 1. event.recv timeoutMs hint variants match semantically
        for actual_args in ([], [{}], [{"timeoutMs": 30000}]):
            self.assertTrue(
                effects_semantically_match(
                    {"operation": "event.recv", "arguments": actual_args},
                    {"operation": "event.recv", "arguments": [{"timeoutMs": 5000}]},
                ),
                f"event.recv {actual_args} should match timeoutMs=5000",
            )
        # 2. dom.commit with sibling eventId runs normalized_dom on state
        self.assertTrue(
            effects_semantically_match(
                {"operation": "dom.commit", "arguments": [{"eventId": "e0", "state": {"title": "App", "body": {"tag": "body", "children": ["hi"]}}}]},
                {"operation": "dom.commit", "arguments": [{"eventId": "e0", "state": {"title": "App", "body": {"tag": "body", "children": ["hi"]}}}]},
            )
        )
        self.assertFalse(
            effects_semantically_match(
                {"operation": "dom.commit", "arguments": [{"eventId": "e1", "state": {"title": "App"}}]},
                {"operation": "dom.commit", "arguments": [{"eventId": "e0", "state": {"title": "App"}}]},
            )
        )
        # 3. _parse_tool_call accepts bare-dict single-object args AND {"arguments": dict}
        parsed_bare = parse_student_action({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "event.recv", "arguments": '{"timeoutMs": 30000}'}}],
        })
        self.assertEqual(parsed_bare["operation"], "event.recv")
        self.assertEqual(parsed_bare["arguments"], [{"timeoutMs": 30000}])

        # 4. fs.writeText accepts data/text/content dict keys and positional [path, text],
        #    and ReactiveSession._normalize_host_arg normalizes positional fs.readText/fs.writeText.
        self.assertTrue(
            effects_semantically_match(
                {"operation": "fs.writeText", "arguments": ["summary.json", '["a","b"]']},
                {"operation": "fs.writeText", "arguments": [{"path": "summary.json", "data": '["a", "b"]'}]},
            )
        )
        self.assertFalse(
            effects_semantically_match(
                {"operation": "fs.writeText", "arguments": ["summary.json", '["a","WRONG"]']},
                {"operation": "fs.writeText", "arguments": [{"path": "summary.json", "data": '["a", "b"]'}]},
            )
        )
        self.assertEqual(
            ReactiveSession._normalize_host_arg("fs.readText", ["ep1.json"]),
            {"path": "ep1.json"},
        )
        self.assertEqual(
            ReactiveSession._normalize_host_arg("fs.writeText", ["summary.json", "hello"]),
            {"path": "summary.json", "content": "hello"},
        )
        self.assertEqual(
            ReactiveSession._normalize_host_arg("fs.writeText", [{"path": "summary.json", "data": "hello"}]),
            {"path": "summary.json", "data": "hello", "content": "hello"},
        )

    def test_reactive_session_multistatement_sqlite_migration_db_exec(self) -> None:
        task = {
            "id": "unit-sqlite-multi-stmt-1",
            "language": "sql",
            "worldMode": "reactive",
            "files": {"001.sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);\nCREATE INDEX idx_items_name ON items(name);\n"},
            "prompt": "Apply 001.sql in a single transaction.",
            "declaredTools": ["code.load", "db.exec"],
            "initialWorld": {"sqlite": {}},
            "expectedEffects": [
                {"operation": "db.exec", "arguments": [{"sql": "BEGIN TRANSACTION"}]},
                {"operation": "db.exec", "arguments": [{"sql": "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)"}]},
                {"operation": "db.exec", "arguments": [{"sql": "CREATE INDEX idx_items_name ON items(name)"}]},
                {"operation": "db.exec", "arguments": [{"sql": "COMMIT"}]},
            ],
            "expectedFinalWorld": {"browser": {}, "stdout": "", "stderr": ""},
            "expectedReturn": None,
        }
        s = ReactiveSession(task)
        try:
            out = s.step({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "db1",
                    "type": "function",
                    "function": {
                        "name": "db.exec",
                        "arguments": json.dumps({
                            "arguments": [{
                                "sql": (
                                    "-- apply migration\n"
                                    "BEGIN TRANSACTION;\n"
                                    "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);\n"
                                    "CREATE INDEX idx_items_name ON items(name);\n"
                                    "COMMIT;"
                                )
                            }]
                        }),
                    },
                }],
            })
            self.assertFalse(out["done"])
            self.assertEqual(len(s.used), 4)
            fin = s.step({"role": "assistant", "content": json.dumps({"type": "complete", "kind": "return", "value": None})})
            self.assertTrue(fin["grade"]["success"])
        finally:
            s.close()

        # Negative: wrong statement inside multi-statement script MUST still fail!
        s_bad = ReactiveSession(task)
        try:
            out_bad = s_bad.step({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "db_bad",
                    "type": "function",
                    "function": {
                        "name": "db.exec",
                        "arguments": json.dumps({
                            "arguments": [{"sql": "BEGIN TRANSACTION; DROP TABLE items; COMMIT;"}]
                        }),
                    },
                }],
            })
            self.assertTrue(out_bad["done"])
            self.assertEqual(s_bad.reason, "invalid-action-or-causal-order")
        finally:
            s_bad.close()

    def test_dom_commit_html_symmetric_inert_template_and_inline_style_normalization(self):
        from tinker_multilang.browser_world import semantic_dom_effect
        from tinker_multilang.reactive import effects_semantically_match

        gold = semantic_dom_effect(
            {
                "operation": "dom.commit",
                "arguments": [{
                    "eventId": "e0",
                    "state": {
                        "title": "Todo list",
                        "body": {
                            "tag": "body",
                            "focused": True,
                            "children": [
                                {"tag": "div", "attrs": {"class": "todo-list", "style": "display: none;"}, "children": ["Tasks"]},
                                {"tag": "template", "attrs": {"id": "task-template"}},
                            ],
                        },
                    },
                }],
            },
            None,
        )
        # Positive: HTML string with `<title>`, `style="display:none"`, and `<template>` (stripped by HTML parser) MUST match gold!
        pred_ok = semantic_dom_effect(
            {
                "operation": "dom.commit",
                "arguments": [{
                    "eventId": "e0",
                    "html": (
                        "<html><head><title>Todo list</title></head>"
                        '<body><div class="todo-list" style="display:none">Tasks</div>'
                        '<template id="task-template"><li>item</li></template></body></html>'
                    ),
                }],
            },
            None,
        )
        self.assertTrue(effects_semantically_match(pred_ok, gold))

        # Negative: real CSS value difference (`display: block` vs `display: none`) MUST still fail!
        pred_bad = semantic_dom_effect(
            {
                "operation": "dom.commit",
                "arguments": [{
                    "eventId": "e0",
                    "html": '<html><head><title>Todo list</title></head><body><div class="todo-list" style="display:block">Tasks</div></body></html>',
                }],
            },
            None,
        )
        self.assertFalse(effects_semantically_match(pred_bad, gold))


if __name__ == "__main__":
    unittest.main()
