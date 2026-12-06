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

    def test_state_note_interrupt_rejects_tool_and_writefile_payloads(self) -> None:
        note = "<state_note>\nParsed 4 modules, ready to patch handler.py next.\n</state_note>"
        self.assertTrue(is_state_note_interrupt(note))
        self.assertFalse(is_state_note_interrupt(note + '\n<tool_call>{"name":"repo.test","arguments":{}}</tool_call>'))
        self.assertFalse(is_state_note_interrupt(note + '\n<write_file path="dst://a.py">x=1\n</write_file>'))

    def test_select_state_note_target_turn_prefers_effect_turns_and_skips_notes(self) -> None:
        from tinker_js.state_note import select_state_note_target_turn

        turns = [
            {"turn_index": 0, "message_index": 2, "is_tool_call": False, "is_state_note": True, "operation": "state_note", "target_action_tokens": list(range(80))},
            {"turn_index": 1, "message_index": 4, "is_tool_call": True, "is_state_note": False, "operation": "repo.write_file", "target_action_tokens": list(range(120))},
            {"turn_index": 2, "message_index": 6, "is_tool_call": False, "is_state_note": False, "operation": "complete", "target_action_tokens": [1, 2, 3, 4]},
        ]
        chosen = select_state_note_target_turn(turns, rng=None, tool_turn_boost=1.8)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["operation"], "repo.write_file")

        # Only state_note turns -> None
        self.assertIsNone(select_state_note_target_turn([turns[0]], rng=None))

    def test_build_state_note_distill_messages_and_likelihood_turn_extraction(self) -> None:
        from tinker import types
        from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, select_turn_targets
        from tinker_js.state_note import build_state_note_distill_messages
        import numpy as np

        base = [{"role": "user", "content": "Execute long Forth program."}]

        # 1) Single-segment (no state notes) -> base + final assistant
        plain_sn = {"state_note_count": 0, "final_thinking": "short", "final_visible": '{"ok": 1}', "segments": []}
        plain_msgs = build_state_note_distill_messages(base, plain_sn)
        self.assertEqual(len(plain_msgs), 2)
        self.assertEqual(plain_msgs[-1]["role"], "assistant")

        # 2) Spontaneous multi-segment -> preserves trainable <state_note> turn + continuation user nudge + final turn
        spont_sn = {
            "state_note_count": 1,
            "budget_checkpoints": 0,
            "max_segments": 3,
            "final_thinking": "Applying finalize to [12, 34] -> 46.",
            "final_visible": '```json\n{"result": 46}\n```',
            "segments": [
                {
                    "segment_index": 0,
                    "is_checkpoint_turn": False,
                    "thinking": "Ran steps 1..40, stack=[12, 34].",
                    "visible": "<state_note>\nStack=[12, 34], ip=41, next=finalize.\n</state_note>",
                    "note_emitted": "Stack=[12, 34], ip=41, next=finalize.",
                    "next_segment_idx": 1,
                },
                {
                    "segment_index": 1,
                    "is_checkpoint_turn": False,
                    "thinking": "Applying finalize to [12, 34] -> 46.",
                    "visible": '```json\n{"result": 46}\n```',
                },
            ],
        }
        spont_msgs = build_state_note_distill_messages(base, spont_sn)
        self.assertEqual(spont_msgs[0]["role"], "system")
        self.assertIn("<state_note>", spont_msgs[0]["content"])
        self.assertEqual([m["role"] for m in spont_msgs], ["system", "user", "assistant", "user", "assistant"])
        self.assertNotEqual(spont_msgs[2].get("trainable"), False)
        self.assertNotEqual(spont_msgs[4].get("trainable"), False)

        # 3) Budget-triggered recovery -> checkpoint <state_note> assistant is trainable=False, final continuation is trainable=True
        budget_sn = {
            "state_note_count": 1,
            "budget_checkpoints": 1,
            "max_segments": 3,
            "final_thinking": "Final step -> 46.",
            "final_visible": '```json\n{"result": 46}\n```',
            "segments": [
                {"segment_index": 0, "truncated": True, "thinking": "long truncated...", "visible": ""},
                {
                    "segment_index": 0,
                    "is_checkpoint_turn": True,
                    "thinking": "",
                    "visible": "<state_note>\nStack=[12, 34], ip=41, next=finalize.\n</state_note>",
                    "note_emitted": "Stack=[12, 34], ip=41, next=finalize.",
                    "next_segment_idx": 1,
                },
                {"segment_index": 1, "thinking": "Final step -> 46.", "visible": '```json\n{"result": 46}\n```'},
            ],
        }
        budget_msgs = build_state_note_distill_messages(base, budget_sn)
        self.assertEqual([m["role"] for m in budget_msgs], ["system", "user", "assistant", "user", "assistant"])
        self.assertIs(budget_msgs[2].get("trainable"), False)
        self.assertNotEqual(budget_msgs[4].get("trainable"), False)

        # Verify extract_turn_targets_from_row handles both spontaneous and budget distill trajectories
        class _FakeRenderer:
            def build_generation_prompt(self, msgs, effort=0.5):
                n = sum(len(str(m.get("content", ""))) for m in msgs) // 4 + 10
                return types.ModelInput.from_ints(list(range(10, 10 + n)))

            def build_supervised_example(self, msgs, effort=0.0):
                pref = self.build_generation_prompt(msgs[:-1], effort=effort)
                pref_toks = list(pref.chunks[0].tokens)
                tgt_toks = [700 + i for i in range(12)]
                mi = types.ModelInput.from_ints(pref_toks + tgt_toks)
                weights = [0.0] * len(pref_toks) + [1.0] * len(tgt_toks)
                return mi, weights

        t_spont = extract_turn_targets_from_row(_FakeRenderer(), {"messages": spont_msgs}, (1, 2, 3))
        self.assertEqual(len(t_spont), 2)
        self.assertTrue(t_spont[0]["is_state_note"])
        self.assertEqual(t_spont[0]["operation"], "state_note")
        self.assertFalse(t_spont[0]["after_state_note"])
        self.assertFalse(t_spont[1]["is_state_note"])
        self.assertTrue(t_spont[1]["after_state_note"])

        t_budget = extract_turn_targets_from_row(_FakeRenderer(), {"messages": budget_msgs}, (1, 2, 3))
        # Non-trainable checkpoint note skipped; clean post-note continuation IS extracted!
        self.assertEqual(len(t_budget), 1)
        self.assertTrue(t_budget[0]["after_state_note"])

        # select_turn_targets boosts after_state_note turns
        picked = select_turn_targets(t_spont, 1, np.random.default_rng(7), tool_turn_boost=1.8)
        self.assertEqual(len(picked), 1)

    def test_run_state_note_opsd_group_two_sided_writer_and_continuation(self) -> None:
        from types import SimpleNamespace
        from tinker import types
        from tinker_js.state_note import run_state_note_opsd_group

        class _FakeRenderer:
            def get_stop_sequences(self):
                return []

            def build_generation_prompt(self, msgs, effort=0.5):
                n = sum(len(str(m.get("content", ""))) for m in msgs) // 8 + 12
                return types.ModelInput.from_ints(list(range(20, 20 + n)))

            def build_supervised_example(self, msgs, effort=0.0):
                pref = self.build_generation_prompt(msgs[:-1], effort=effort)
                pref_toks = list(pref.chunks[0].tokens)
                tgt_toks = [800 + i for i in range(20)]
                mi = types.ModelInput.from_ints(pref_toks + tgt_toks)
                weights = [0.0] * len(pref_toks) + [1.0] * len(tgt_toks)
                return mi, weights

            def parse_response(self, toks):
                # Map first token id to distinct candidate notes
                tag = toks[0]
                if tag == 501:
                    vis = "<state_note>\nVerified invariants: a=10, b=20, next=write_file dst://out.py.\n</state_note>"
                elif tag == 502:
                    vis = "<state_note>\nPartial state: a=10, b=20, still verifying edge case.\n</state_note>"
                else:
                    vis = "```json\n{\"direct\": true}\n```"
                return {"role": "assistant", "content": [{"type": "thinking", "thinking": "checked"}, {"type": "text", "text": vis}]}, True

        class _FakeSampler:
            def __init__(self) -> None:
                self.sample_calls = 0
                self.lp_calls = 0

            def sample(self, prompt, num_samples, sampling_params):
                self.sample_calls += 1
                if self.sample_calls == 1:
                    # Side 1: 3 candidates (2 valid notes + 1 invalid direct JSON)
                    seqs = [
                        SimpleNamespace(tokens=[501] + list(range(600, 619)), logprobs=[-0.2] * 20, stop_reason="stop"),
                        SimpleNamespace(tokens=[502] + list(range(620, 639)), logprobs=[-0.3] * 20, stop_reason="stop"),
                        SimpleNamespace(tokens=[503] + list(range(640, 659)), logprobs=[-0.4] * 20, stop_reason="stop"),
                    ][:num_samples]
                else:
                    # Side 2: post-state_note continuation thinking ending with end_id=3
                    seqs = [
                        SimpleNamespace(tokens=list(range(700 + i * 30, 725 + i * 30)) + [3], logprobs=[-0.15] * 26, stop_reason="stop")
                        for i in range(num_samples)
                    ]
                return SimpleNamespace(result=lambda: SimpleNamespace(sequences=seqs))

            def compute_logprobs(self, full_mi, **_kwargs):
                self.lp_calls += 1
                n = int(full_mi.length)
                # Give slightly different logprobs across calls so group advantages are non-zero
                val = -0.10 if (self.lp_calls % 2 == 1) else -0.80
                return SimpleNamespace(result=lambda: [val] * n)

        row = {
            "id": "repo_multi_1",
            "messages": [
                {"role": "system", "content": "Edit repo files."},
                {"role": "user", "content": "Fix handler.py in dst://."},
                {"role": "assistant", "content": '<write_file path="dst://handler.py">def f(x):\n    return x + 1\n</write_file>'},
                {"role": "user", "content": "Tests pass."},
                {"role": "assistant", "content": "Done."},
            ],
        }

        sampler_2s = _FakeSampler()
        res_2s = run_state_note_opsd_group(
            sampler_2s,
            None,
            _FakeRenderer(),
            row,
            thinking_ids=(1, 2, 3),
            group_size=3,
            opsd_coef=0.0,
            train_continuation=True,
            continuation_group_size=2,
        )
        self.assertFalse(res_2s["skipped"])
        self.assertEqual(res_2s["target_operation"], "repo.write_file")
        self.assertTrue(res_2s["target_is_tool_call"])
        self.assertEqual(res_2s["valid_count"], 2)
        self.assertGreater(res_2s["cont_datums_count"], 0)
        self.assertEqual(res_2s["cont_terminated_count"], 2)
        self.assertIsNotNone(res_2s["cont_mean_ll"])
        self.assertGreater(len(res_2s["datums"]), res_2s["cont_datums_count"])

        # With train_continuation=False: only Side 1 writer runs
        sampler_1s = _FakeSampler()
        res_1s = run_state_note_opsd_group(
            sampler_1s,
            None,
            _FakeRenderer(),
            row,
            thinking_ids=(1, 2, 3),
            group_size=3,
            opsd_coef=0.0,
            train_continuation=False,
        )
        self.assertFalse(res_1s["skipped"])
        self.assertEqual(res_1s["cont_datums_count"], 0)
        self.assertEqual(sampler_1s.sample_calls, 1)


if __name__ == "__main__":
    unittest.main()
