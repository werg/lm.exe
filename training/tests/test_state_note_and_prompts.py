"""Unit tests for prompt_standards, computational state_note self-interrupt, and OPSD prefix invariance."""
from __future__ import annotations

import unittest

from tinker_js.likelihood_opsd_rl import build_privileged_hint_text
from tinker_js.prompt_standards import enhance_messages_prompts, enhance_system_prompt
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


if __name__ == "__main__":
    unittest.main()
