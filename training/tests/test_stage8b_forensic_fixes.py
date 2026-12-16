"""Regression tests for Stage 8B forensic bug fixes:
  1. `detect_turn_repetition_loop` does NOT false-positive on valid structured `<write_file>`/code/IR/JSON
     tokens while still catching genuine `<thinking>` loops and truncated token-level loops.
  2. `browser_world.normalized_dom` canonicalizes `"text": "..."` shorthand and `{"tag": "#text", "text": "..."}`
     to canonical `children` strings (fixing `w52c` / `w52e` `dom.commit` 0/88 rejections).
  3. `causal_dag.effects_semantically_match` canonicalizes `event.reply` wrapper objects
     (`{eventId, result: {state, ok}}` <-> `{eventId, state, ok}`, fixing `w55-react-fsm-p1a` 0/8 rejections).
"""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.likelihood_opsd_rl import detect_turn_repetition_loop
from tinker_multilang.browser_world import normalized_dom
from tinker_multilang.causal_dag import effects_semantically_match


class TestStage8BForensicFixes(unittest.TestCase):
    def test_turn_loop_detector_allows_valid_code_ir_but_catches_real_loops(self) -> None:
        # Repetitive token pattern simulating structured IR/code inside <write_file>
        repetitive_tokens = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160] * 10
        clean_thinking = "Implement the JSON IR nodes cleanly and write dst://index.ir.json."
        valid_code_vis = (
            '<write_file path="dst://index.ir.json">\n'
            '{"op": "block", "body": [{"op": "const", "v": 1}, {"op": "const", "v": 2}]}\n'
            "</write_file>"
        )
        # Valid code payload must NOT be penalized as a loop
        self.assertFalse(
            detect_turn_repetition_loop(repetitive_tokens, clean_thinking, valid_code_vis, truncated=False)
        )
        # Genuine thinking repetition loop MUST still be caught even with <write_file>
        looping_thinking = "\n".join(["Wait let me re-verify the exact operand count again."] * 10)
        self.assertTrue(
            detect_turn_repetition_loop(repetitive_tokens, looping_thinking, valid_code_vis, truncated=False)
        )
        # Truncated empty-visible token gibberish MUST still be caught
        self.assertTrue(
            detect_turn_repetition_loop(repetitive_tokens, "", "", truncated=True)
        )

    def test_browser_dom_text_shorthand_and_hash_text_nodes_match_semantically(self) -> None:
        expected_dom = {
            "title": "Drawing app",
            "body": {
                "tag": "body",
                "focused": True,
                "children": [
                    {"tag": "canvas", "attrs": {"id": "canvas", "width": "800", "height": "700"}},
                    {
                        "tag": "div",
                        "attrs": {"class": "toolbox"},
                        "children": [
                            {"tag": "button", "attrs": {"id": "decrease"}, "children": ["-"]},
                            {"tag": "span", "attrs": {"id": "size"}, "children": ["10"]},
                        ],
                    },
                ],
            },
        }
        # Exact pattern emitted by Futamura-26B on w52c-3ea5f063ae7bad3e
        actual_shorthand = {
            "title": "Drawing app",
            "body": {
                "tag": "body",
                "attrs": {},
                "children": [
                    {"tag": "canvas", "attrs": {"id": "canvas", "width": "800", "height": "700"}},
                    {
                        "tag": "div",
                        "attrs": {"class": "toolbox"},
                        "children": [
                            {"tag": "button", "attrs": {"id": "decrease"}, "text": "-"},
                            {"tag": "span", "attrs": {"id": "size"}, "children": [{"tag": "#text", "text": "10"}]},
                        ],
                    },
                ],
            },
        }
        self.assertEqual(normalized_dom(actual_shorthand), normalized_dom(expected_dom))
        # Must also pass full causal_dag dom.commit match even when actual omits eventId!
        exp_eff = {"operation": "dom.commit", "arguments": [{"eventId": "e0", "state": expected_dom}], "result": None}
        act_eff = {"operation": "dom.commit", "arguments": [{"state": actual_shorthand}], "result": None}
        self.assertTrue(effects_semantically_match(act_eff, exp_eff))
        # Wrong text must STILL fail!
        wrong_actual = {
            **actual_shorthand,
            "body": {
                "tag": "body",
                "children": [{"tag": "button", "attrs": {"id": "decrease"}, "text": "WRONG"}],
            },
        }
        wrong_eff = {"operation": "dom.commit", "arguments": [{"state": wrong_actual}], "result": None}
        self.assertFalse(effects_semantically_match(wrong_eff, exp_eff))

        # Explicit {"type": "text", "value": "..."} text nodes & top-level HTML string dom.commit
        type_text_actual = {
            "title": "Drawing app",
            "body": {
                "tag": "body",
                "attrs": {},
                "children": [
                    {"tag": "canvas", "attrs": {"id": "canvas", "width": "800", "height": "700"}},
                    {
                        "tag": "div",
                        "attrs": {"class": "toolbox"},
                        "children": [
                            {"tag": "button", "attrs": {"id": "decrease"}, "children": [{"type": "text", "value": "-"}]},
                            {"tag": "span", "attrs": {"id": "size"}, "children": [{"type": "text", "value": "10"}]},
                        ],
                    },
                ],
            },
        }
        self.assertEqual(normalized_dom(type_text_actual), normalized_dom(expected_dom))
        html_eff = {
            "operation": "dom.commit",
            "arguments": [
                {
                    "eventId": "e0",
                    "html": (
                        "<html><head><title>Drawing app</title></head>"
                        '<body><canvas id="canvas" width="800" height="700"></canvas>'
                        '<div class="toolbox"><button id="decrease">-</button><span id="size">10</span></div>'
                        "</body></html>"
                    ),
                }
            ],
            "result": None,
        }
        self.assertTrue(effects_semantically_match(html_eff, exp_eff))
        wrong_html_eff = {
            "operation": "dom.commit",
            "arguments": [
                {
                    "eventId": "e0",
                    "html": "<html><head><title>Drawing app</title></head><body><div>WRONG</div></body></html>",
                }
            ],
            "result": None,
        }
        self.assertFalse(effects_semantically_match(wrong_html_eff, exp_eff))
        from tinker_multilang.browser_world import BrowserWorld
        bw = BrowserWorld({})
        bw.call("dom.commit", html_eff["arguments"][0])
        self.assertEqual(normalized_dom(bw.state["dom"]), normalized_dom(expected_dom))
        # Script/style/noscript tags inside HTML strings are omitted from semantic DOM snapshots
        html_with_script = {
            "operation": "dom.commit",
            "arguments": [
                {
                    "eventId": "e0",
                    "html": (
                        "<html><head><title>Drawing app</title><style>body{margin:0}</style></head>"
                        '<body><canvas id="canvas" width="800" height="700"></canvas>'
                        '<div class="toolbox"><button id="decrease">-</button><span id="size">10</span></div>'
                        "<script>console.log('ignored');</script><noscript>js</noscript></body></html>"
                    ),
                }
            ],
            "result": None,
        }
        self.assertTrue(effects_semantically_match(html_with_script, exp_eff))

    def test_dom_commit_symmetric_optional_meta_empty_input_and_onclick_quotes(self) -> None:
        from tinker_multilang.reactive import world_matches

        gold_state = {
            "title": "Todo Calc",
            "url": "/index.html",
            "viewport": {"width": 800, "height": 600},
            "aria": [{"role": "RootWebArea", "name": "Todo Calc"}],
            "body": {
                "tag": "body",
                "focused": True,
                "children": [
                    {
                        "tag": "input",
                        "attrs": {"id": "new-todo", "type": "text"},
                        "value": "",
                    },
                    {
                        "tag": "button",
                        "attrs": {"onclick": 'insertNum("8")'},
                        "children": ["8"],
                    },
                ],
            },
        }
        gold_eff = {"operation": "dom.commit", "arguments": [{"eventId": "e0", "state": gold_state}], "result": None}
        model_html_eff = {
            "operation": "dom.commit",
            "arguments": [
                {
                    "eventId": "e0",
                    "html": (
                        "<html><head><title>Todo Calc</title></head>"
                        '<body><input id="new-todo" type="text">'
                        "<button onclick=\"insertNum('8')\">8</button></body></html>"
                    ),
                }
            ],
            "result": None,
        }
        self.assertTrue(effects_semantically_match(model_html_eff, gold_eff))
        # Filled input value must match when present and fail when wrong!
        gold_filled = {
            "title": "Todo Calc",
            "aria": [{"role": "RootWebArea", "name": "Todo Calc"}],
            "body": {
                "tag": "body",
                "children": [
                    {
                        "tag": "input",
                        "attrs": {"id": "new-todo", "type": "text"},
                        "value": "Buy milk",
                        "focused": True,
                    }
                ],
            },
        }
        gold_filled_eff = {"operation": "dom.commit", "arguments": [{"eventId": "e1", "state": gold_filled}], "result": None}
        model_filled_ok = {
            "operation": "dom.commit",
            "arguments": [
                {
                    "eventId": "e1",
                    "html": '<html><head><title>Todo Calc</title></head><body><input id="new-todo" type="text" value="Buy milk"></body></html>',
                }
            ],
            "result": None,
        }
        model_filled_wrong = {
            "operation": "dom.commit",
            "arguments": [
                {
                    "eventId": "e1",
                    "html": '<html><head><title>Todo Calc</title></head><body><input id="new-todo" type="text" value="Wrong"></body></html>',
                }
            ],
            "result": None,
        }
        self.assertTrue(effects_semantically_match(model_filled_ok, gold_filled_eff))
        self.assertFalse(effects_semantically_match(model_filled_wrong, gold_filled_eff))
        # Final world comparison must also ignore one-sided aria/url/viewport
        from tinker_multilang.browser_world import BrowserWorld

        bw = BrowserWorld({})
        bw.call("dom.commit", model_filled_ok["arguments"][0])
        self.assertTrue(world_matches({"browser": bw.state}, {"browser": {"dom": gold_filled}}))

    def test_event_reply_semantic_wrapper_canonicalization(self) -> None:
        exp_eff = {
            "operation": "event.reply",
            "arguments": [{"eventId": "e1", "state": "armed", "ok": True}],
            "result": {"ack": True},
        }
        act_wrapped = {
            "operation": "event.reply",
            "arguments": [{"eventId": "e1", "result": {"state": "armed", "ok": True}}],
            "result": {"ack": True},
        }
        self.assertTrue(effects_semantically_match(act_wrapped, exp_eff))
        # Wrong FSM state inside wrapper must STILL fail!
        act_wrong = {
            "operation": "event.reply",
            "arguments": [{"eventId": "e1", "result": {"state": "idle", "ok": False}}],
            "result": {"ack": True},
        }
        self.assertFalse(effects_semantically_match(act_wrong, exp_eff))

    def test_missing_required_entry_catches_wrong_filename_after_edit(self) -> None:
        import tempfile
        from training.tests.test_large_repo_ergonomics import _make_transform_row
        from tinker_multimodal.transform_env import TransformRepoEnv

        row = _make_transform_row()
        row["verifier"]["target_contract"]["entry"] = "specialize.py"
        with tempfile.TemporaryDirectory() as td:
            env = TransformRepoEnv(row, artifact_dir=Path(td), max_turns=6)
            try:
                # Model writes wrong filename (dst://wrong.py) -> _applied_valid_edit becomes True,
                # yet tool response warns AND premature submission catches missing dst://specialize.py!
                r1 = env.step('<write_file path="dst://wrong.py">\nprint(9)\n</write_file>')
                self.assertTrue(r1.tool_result["ok"])
                self.assertIn("dst://specialize.py", r1.tool_result.get("hint", ""))
                r2 = env.step("Done, implemented.")
                self.assertFalse(r2.done)
                self.assertIn("missing_required_entry: dst://specialize.py", str(r2.observation_message["content"]))
                self.assertIn("wrong.py", str(r2.observation_message["content"]))
            finally:
                env.close()

    def test_numerical_public_gap_hint_explains_failing_tol_and_speedup(self) -> None:
        import tempfile
        from training.tests.test_large_repo_ergonomics import _make_transform_row
        from tinker_multimodal.numerical_opt_loop_env import NumericalOptLoopEnv

        row = _make_transform_row()
        row["verifier"]["numerical_opt"] = {
            "mode": "visual_residual_debug",
            "target_tol": 1e-6,
            "min_speedup": 1.2,
        }
        with tempfile.TemporaryDirectory() as td:
            env = NumericalOptLoopEnv(row, artifact_dir=Path(td), max_turns=6)
            try:
                scored_pub = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"rel_residual": 1.5e-3, "speedup": 0.9, "accuracy_passed": False},
                    },
                    is_public=True,
                )
                hint = scored_pub.get("numeric_gap_hint", "")
                self.assertIn("rel_residual=1.500e-03 > target_tol=1.000e-06", hint)
                self.assertIn("speedup=0.90x < min_speedup=1.20x", hint)
                # Private final grading must NOT attach public debug hints
                scored_priv = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"rel_residual": 1.5e-3, "speedup": 0.9, "accuracy_passed": False},
                    },
                    is_public=False,
                )
                self.assertNotIn("numeric_gap_hint", scored_priv)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
