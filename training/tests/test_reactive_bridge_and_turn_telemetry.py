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

        # Minimal smoke check on the turn-budget hint branch logic via direct attribute check
        self.assertTrue(hasattr(LargeRepoExecLoopEnv, "step"))
        src = Path(__file__).resolve().parents[1] / "tinker_multimodal" / "large_repo_env.py"
        txt = src.read_text(encoding="utf-8")
        self.assertIn("0 edits written yet", txt)
        self.assertIn("rem in (3, 4)", txt)


if __name__ == "__main__":
    unittest.main()
