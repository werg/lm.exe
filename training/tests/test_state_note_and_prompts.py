"""Unit tests for prompt_standards, computational state_note self-interrupt, and OPSD prefix invariance."""
from __future__ import annotations

import unittest

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_js.prompt_standards import enhance_messages_prompts, enhance_system_prompt
from tinker_js.stage17b_unified_rl import _expand_handover_pool, _group_temperature
from tinker_js.state_note import (
    build_state_note_continuation_messages,
    extract_state_note,
    is_state_note_interrupt,
)


class TestStateNoteAndPrompts(unittest.TestCase):
    def test_enhance_system_prompt_idempotent_and_modes(self) -> None:
        base = "You are a precise execution engine."
        e1 = enhance_system_prompt(base, mode="core", allow_state_note=False)
        self.assertIn("[Execution Discipline]", e1)
        self.assertNotIn("<state_note>", e1)
        e2 = enhance_system_prompt(e1, mode="core", allow_state_note=False)
        self.assertEqual(e1, e2)

        s1 = enhance_system_prompt(base, mode="spec", allow_state_note=True)
        self.assertIn("language manual", s1)
        self.assertIn("<state_note>", s1)
        self.assertEqual(s1, enhance_system_prompt(s1, mode="spec", allow_state_note=True))

        msgs = [{"role": "user", "content": "Run program."}]
        out = enhance_messages_prompts(msgs, mode="core", allow_state_note=True)
        self.assertEqual(out[0]["role"], "system")
        self.assertIn("<state_note>", out[0]["content"])

    def test_state_note_extraction_and_interrupt_detection(self) -> None:
        pure_interrupt = "<state_note>\nPhase 1 complete: table has 4 rows, cursor=12, next=apply_diff.\n</state_note>"
        self.assertEqual(
            extract_state_note(pure_interrupt),
            "Phase 1 complete: table has 4 rows, cursor=12, next=apply_diff.",
        )
        self.assertTrue(is_state_note_interrupt(pure_interrupt))

        final_with_note = pure_interrupt + "\n\n```json\n{\"ok\": true}\n```"
        self.assertFalse(is_state_note_interrupt(final_with_note))

        plain_final = "```json\n{\"exitCode\": 0}\n```"
        self.assertIsNone(extract_state_note(plain_final))
        self.assertFalse(is_state_note_interrupt(plain_final))

    def test_state_note_continuation_messages(self) -> None:
        base = [{"role": "system", "content": "Exec"}, {"role": "user", "content": "Trace code"}]
        cont = build_state_note_continuation_messages(
            base, "x=42, files={'a.txt':'hi'}, next=flush()", segment_idx=0, max_segments=3
        )
        self.assertEqual(len(cont), 4)
        self.assertEqual(cont[2]["role"], "assistant")
        self.assertIn("<state_note>", cont[2]["content"])
        self.assertEqual(cont[3]["role"], "user")
        self.assertIn("Segment 1/3", cont[3]["content"])

    def test_opsd_priority4_hint_is_globally_prefix_invariant_across_turns(self) -> None:
        messages = [
            {"role": "system", "content": "Execute."},
            {"role": "user", "content": "Run multi-step app."},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "code.load", "arguments": "{\"path\":\"a.py\"}"}}]},
            {"role": "tool", "content": "def f(): return 1"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "fs.write", "arguments": "{\"path\":\"out.txt\"}"}}]},
            {"role": "tool", "content": "ok"},
            {"role": "assistant", "content": "```json\n{\"exitCode\": 0}\n```"},
        ]
        h_turn0 = build_privileged_hint_text(messages, turn_msg_index=2, row={"id": "t1"})
        h_turn1 = build_privileged_hint_text(messages, turn_msg_index=4, row={"id": "t1"})
        h_turn2 = build_privileged_hint_text(messages, turn_msg_index=6, row={"id": "t1"})
        self.assertTrue(h_turn0)
        self.assertEqual(h_turn0, h_turn1)
        self.assertEqual(h_turn1, h_turn2)
        self.assertIn("[step 1]", h_turn0)
        self.assertIn("[step 3]", h_turn0)
        self.assertIn("do NOT mention, quote, or copy it verbatim", h_turn0)

    def test_group_temperature_spread_and_handover_pool_expansion(self) -> None:
        temps = [_group_temperature(0.8, 0.1, i, 4) for i in range(4)]
        self.assertAlmostEqual(temps[0], 0.7, places=5)
        self.assertAlmostEqual(temps[-1], 0.9, places=5)
        self.assertEqual(_group_temperature(0.8, 0.0, 2, 4), 0.8)

        ho_row = {
            "id": "ho_test_1",
            "_source_name": "tier3_long_horizon_handover_ll",
            "messages": [
                {"role": "system", "content": "Exec."},
                {"role": "user", "content": "Run big repo."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "context.handover", "arguments": "{\"state\":{\"step\":1}}"}}]},
                {"role": "tool", "name": "context.handover", "content": "{\"ok\":true}"},
                {"role": "user", "content": "[Context Handover #1] step=1"},
                {"role": "assistant", "content": "```json\n{\"exitCode\":0}\n```"},
            ],
        }
        expanded = _expand_handover_pool([ho_row])
        self.assertEqual(len(expanded), 2)
        self.assertEqual(expanded[0]["id"], "ho_test_1::ho_seg0")
        self.assertEqual(expanded[1]["id"], "ho_test_1::ho_seg1")
        self.assertTrue(all(r.get("_source_name") == "tier3_long_horizon_handover_ll" for r in expanded))

    def test_budget_triggered_state_note_checkpoint_recovery_and_loop_guard(self) -> None:
        from types import SimpleNamespace
        from tinker_js.state_note import run_state_note_rollout

        class _FakePromptMI:
            length = 200

        class _FakeRenderer:
            def __init__(self, responses):
                self._responses = list(responses)
                self._idx = 0

            def get_stop_sequences(self):
                return []

            def build_generation_prompt(self, msgs, effort=0.5):
                return _FakePromptMI()

            def parse_response(self, toks):
                th, vis = self._responses[self._idx]
                self._idx += 1
                parts = []
                if th:
                    parts.append({"type": "thinking", "thinking": th})
                if vis:
                    parts.append({"type": "text", "text": vis})
                return {"role": "assistant", "content": parts}, True

        class _FakeSampler:
            def __init__(self, lengths, stop_reasons=None):
                self._lengths = list(lengths)
                self._stops = list(stop_reasons or ["stop"] * len(lengths))
                self._i = 0

            def sample(self, prompt, num_samples, sampling_params):
                n = self._lengths[self._i]
                sr = self._stops[self._i]
                self._i += 1
                toks = list(range(1000, 1000 + n))
                seq = SimpleNamespace(tokens=toks, logprobs=[-0.1] * n, stop_reason=sr)
                return SimpleNamespace(result=lambda: SimpleNamespace(sequences=[seq]))

        base_msgs = [{"role": "user", "content": "Execute long Forth program."}]

        # Case 1: Segment 0 hits max_tokens (no loop) -> budget checkpoint produces <state_note> -> Segment 1 finishes cleanly!
        res = run_state_note_rollout(
            _FakeSampler([512, 120, 180], ["length", "stop", "stop"]),
            _FakeRenderer([
                ("Tracing stack words step 1..40 cleanly without loops.", ""),
                ("", "<state_note>\nStack=[12, 34], ip=41, next=run finalize.\n</state_note>"),
                ("Applying finalize word to [12, 34] yields 46.", "```json\n{\"result\": 46}\n```"),
            ]),
            base_msgs,
            max_tokens=512,
            max_segments=3,
        )
        self.assertFalse(res["truncated"])
        self.assertTrue(res["any_segment_truncated"])
        self.assertFalse(res["loop_detected"])
        self.assertEqual(res["budget_checkpoints"], 1)
        self.assertEqual(res["state_note_count"], 1)
        self.assertIn("46", res["final_visible"])

        # Case 2: Segment 0 hits max_tokens WITH a repetition loop -> does NOT waste a checkpoint turn!
        loop_text = "\n".join(["Checking same branch x=0 again."] * 10)
        res_lp = run_state_note_rollout(
            _FakeSampler([512], ["length"]),
            _FakeRenderer([(loop_text, "")]),
            base_msgs,
            max_tokens=512,
            max_segments=3,
        )
        self.assertTrue(res_lp["truncated"])
        self.assertTrue(res_lp["loop_detected"])
        self.assertEqual(res_lp["budget_checkpoints"], 0)
        self.assertEqual(len(res_lp["segments"]), 1)

        # Case 3: Checkpoint turn emits final JSON directly -> accepted cleanly without extra segment!
        res_dir = run_state_note_rollout(
            _FakeSampler([512, 90], ["length", "stop"]),
            _FakeRenderer([
                ("Finished loop iterations; sum=99, formatting JSON next.", ""),
                ("", "```json\n{\"sum\": 99}\n```"),
            ]),
            base_msgs,
            max_tokens=512,
            max_segments=3,
        )
        self.assertFalse(res_dir["truncated"])
        self.assertEqual(res_dir["budget_checkpoints"], 1)
        self.assertIn("99", res_dir["final_visible"])


if __name__ == "__main__":
    unittest.main()
