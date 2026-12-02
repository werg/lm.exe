"""Unit tests for PolyglotExecLoopEnv (11th live interactive env) & SFT synthetic-thinking guard."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from tinker_js.multimodal_stage17 import (
    _maybe_strip_synthetic_thinking,
    _row_has_thinking_or_tools,
)
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.polyglot_exec_loop import PolyglotExecLoopEnv, format_tool_call

REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_assistant_text(row: dict) -> str:
    c = row["messages"][-1]["content"]
    if isinstance(c, list):
        return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return str(c)


class TestSyntheticThinkingGuard(unittest.TestCase):
    def test_strips_short_synthetic_thinking_and_preserves_long_authentic_thinking(self) -> None:
        short_msgs = [
            {"role": "user", "content": "Solve X"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Brief 40-char synthetic summary stub."},
                    {"type": "text", "text": '{"answer": 42}'},
                ],
            },
        ]
        self.assertTrue(_row_has_thinking_or_tools(short_msgs))
        stripped = _maybe_strip_synthetic_thinking(short_msgs, min_thinking_chars=600)
        self.assertFalse(_row_has_thinking_or_tools(stripped))
        self.assertEqual(stripped[-1]["content"], '{"answer": 42}')

        long_think = "Detailed authentic model trace. " * 40
        long_msgs = [
            {"role": "user", "content": "Solve Y"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": long_think},
                    {"type": "text", "text": '{"answer": 99}'},
                ],
            },
        ]
        kept = _maybe_strip_synthetic_thinking(long_msgs, min_thinking_chars=600)
        self.assertTrue(_row_has_thinking_or_tools(kept))

        forced = _maybe_strip_synthetic_thinking(long_msgs, force_strip=True)
        self.assertFalse(_row_has_thinking_or_tools(forced))

    def test_never_strips_tool_trajectories(self) -> None:
        tool_msgs = [
            {"role": "tool_declare", "content": "run_native_tests"},
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Check test output."},
                    {"type": "text", "text": "calling tool"},
                ],
                "tool_calls": [{"name": "run_native_tests", "arguments": {"code": "x"}}],
            },
        ]
        res = _maybe_strip_synthetic_thinking(tool_msgs, force_strip=True, min_thinking_chars=5000)
        self.assertTrue(_row_has_thinking_or_tools(res))

    def test_pass_only_conciseness_reward_floor_and_monotonicity(self) -> None:
        from tinker_js.stage17b_unified_rl import compute_single_turn_reward, compute_bridge_reward

        r_short = compute_single_turn_reward(
            passed=True, score=1.0, gen_tokens=300, max_tokens=8192, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        r_healthy = compute_single_turn_reward(
            passed=True, score=1.0, gen_tokens=1200, max_tokens=8192, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        r_mid = compute_single_turn_reward(
            passed=True, score=1.0, gen_tokens=4096, max_tokens=8192, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        r_bloat = compute_single_turn_reward(
            passed=True, score=1.0, gen_tokens=7800, max_tokens=8192, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        r_wrong = compute_single_turn_reward(
            passed=False, score=0.0, gen_tokens=300, max_tokens=8192, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        r_trunc = compute_single_turn_reward(
            passed=False, score=0.0, gen_tokens=8192, max_tokens=8192, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        # Flat floor below 15% (~1,228 toks): NEVER rewards compressing healthy CoT toward 0
        self.assertAlmostEqual(r_short, 1.25, places=5)
        self.assertAlmostEqual(r_healthy, 1.25, places=5)
        self.assertGreater(r_healthy, r_mid)
        self.assertGreater(r_mid, r_bloat)
        self.assertGreater(r_bloat, 1.0)
        self.assertEqual(r_wrong, 0.0)
        self.assertAlmostEqual(r_trunc, -0.55, places=5)
        b_ok = compute_bridge_reward(
            success=True, gen_tokens=1000, max_generated_tokens=10240, concise_bonus=0.25, concise_floor_frac=0.15, truncation_penalty=0.55
        )
        self.assertAlmostEqual(b_ok, 1.25, places=5)


class TestPolyglotExecLoopEnv(unittest.TestCase):
    def test_classify_interactive_env_routes_bugfix_and_skips_exec_json(self) -> None:
        for kind in (
            "wave30_native_bugfix",
            "wave30b_native_bugfix",
            "wave31_native_bugfix",
            "wave32_native_bugfix",
        ):
            self.assertEqual(classify_interactive_env({"verifier": {"kind": kind}}), "polyglot_exec_loop")
        for kind in (
            "wave30_exec_json",
            "wave30b_exec_json",
            "wave31_exec_json",
            "wave32_exec_json",
        ):
            self.assertIsNone(classify_interactive_env({"verifier": {"kind": kind}}))

    def test_live_multiturn_repair_across_wave30b_and_wave31_languages(self) -> None:
        sample_rows: list[dict] = []
        for rel in (
            "runs/wave30-mainstream-multifile/eval.jsonl",
            "runs/wave30b-ruby-php-oss/eval.jsonl",
            "runs/wave31-prolog-forth-ocaml-erlang/eval.jsonl",
        ):
            p = REPO_ROOT / rel
            if not p.is_file():
                continue
            seen_langs: set[str] = set()
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                kind = str((row.get("verifier") or {}).get("kind") or "")
                lang = str(row.get("language") or "")
                if kind.endswith("_native_bugfix") and lang not in seen_langs:
                    seen_langs.add(lang)
                    sample_rows.append(row)

        self.assertGreaterEqual(len(sample_rows), 12, "Expected all 12 Wave 30/30B/31 languages")
        for row in sample_rows:
            lang = row["language"]
            with self.subTest(language=lang, row_id=row.get("id")):
                env = create_interactive_env(row, max_turns=4)
                self.assertIsInstance(env, PolyglotExecLoopEnv)
                # Turn 1: deliberate broken code via tool call -> must fail with diagnostic
                tc_bad = format_tool_call("run_native_tests", {"code": "BROKEN SYNTAX %%% !!!"})
                r1 = env.step(tc_bad)
                self.assertTrue(r1.is_tool_call)
                self.assertFalse(r1.done)
                self.assertFalse(r1.metrics["passed"])
                self.assertTrue(r1.tool_result and not r1.tool_result["passed"])

                # Turn 2: gold fix via tool call -> must pass in real native toolchain!
                gold_pred = _extract_assistant_text(row)
                tc_good = format_tool_call("run_native_tests", {"code": gold_pred})
                r2 = env.step(tc_good)
                self.assertTrue(r2.is_tool_call)
                self.assertFalse(r2.done)
                self.assertTrue(r2.metrics["passed"], f"Turn 2 gold failed for {lang}: {r2.tool_result}")
                self.assertIn("hint", r2.tool_result or {})

                # Turn 3: final submission -> closes episode with reward 1.0
                r3 = env.step(gold_pred)
                self.assertFalse(r3.is_tool_call)
                self.assertTrue(r3.done)
                self.assertTrue(r3.passed)
                self.assertEqual(r3.reward, 1.0)


if __name__ == "__main__":
    unittest.main()
