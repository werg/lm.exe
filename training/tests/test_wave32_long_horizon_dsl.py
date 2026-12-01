#!/usr/bin/env python3
"""Unit tests for Wave 32: Real-OSS Long-Horizon Stateful Execution,
SQLite/DB Pipelines & Spec-Guided Real-DSL Execution Wave.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave32_long_horizon_dsl import (  # noqa: E402
    BANNED_ALIEN_LANGS,
    CLONE_ROOT,
    LANG_FENCE,
    MAX_CTX_TOKENS,
    MAX_GOLD_CHARS,
    MAX_PROMPT_TOKENS,
    OUT_DIR,
    PERMISSIVE_LICENSES,
    TRACK_A_LANGUAGES,
    TRACK_A_NAME,
    TRACK_B_LANGUAGES,
    TRACK_B_NAME,
    VERIFIER_BUGFIX_KIND,
    VERIFIER_EXEC_KIND,
    _make_negative_prediction,
    extract_code_block,
    extract_json_payload,
    semantic_json_equal,
    verify_wave32_prediction,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave32LongHorizonDsl(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_path = OUT_DIR / "train.jsonl"
        cls.eval_path = OUT_DIR / "eval.jsonl"
        cls.audit_path = OUT_DIR / "audit.json"
        cls.train_rows = _load_jsonl(cls.train_path)
        cls.eval_rows = _load_jsonl(cls.eval_path)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(cls.audit_path.read_text(encoding="utf-8"))

    def test_audit_passed_and_zero_leaks(self) -> None:
        self.assertTrue(self.audit["passed"], f"Audit failed: {self.audit}")
        self.assertEqual(self.audit["verification"]["gold_pass_rate"], 1.0)
        self.assertEqual(self.audit["verification"]["negative_rejection_rate"], 1.0)
        self.assertTrue(self.audit["overlap"]["zero_leaks"])
        self.assertEqual(self.audit["overlap"]["train_eval_internal_overlap"], [])
        self.assertEqual(self.audit["overlap"]["external_eval_bench_overlap"], [])
        self.assertEqual(self.audit["overlap"]["external_all_runs_overlap"], [])
        self.assertEqual(self.audit["overlap"]["alien_lang_bench_hits"], [])
        self.assertGreaterEqual(self.audit["repos"]["total_unique_count"], 28)
        self.assertTrue(self.audit["tml_v0_dry_run"]["passed"])
        self.assertEqual(self.audit["tml_v0_dry_run"]["synthetic_thinking_rows"], 0)
        self.assertLessEqual(self.audit["limits"]["max_gold_chars"], MAX_GOLD_CHARS)
        self.assertLessEqual(
            self.audit["tml_v0_dry_run"]["overall_max_prompt_tokens"], MAX_PROMPT_TOKENS
        )
        self.assertLessEqual(
            self.audit["tml_v0_dry_run"]["overall_max_tokens"], MAX_CTX_TOKENS
        )

    def test_counts_tracks_languages_and_manuals(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 160)
        self.assertLessEqual(len(self.train_rows), 200)
        self.assertGreaterEqual(len(self.eval_rows), 32)
        self.assertLessEqual(len(self.eval_rows), 40)

        # Track A: all 6 languages in train & eval, long-horizon stateful workloads >= 50 steps
        for lang in TRACK_A_LANGUAGES:
            tr_a = [r for r in self.train_rows if r["track"] == TRACK_A_NAME and r["language"] == lang]
            ev_a = [r for r in self.eval_rows if r["track"] == TRACK_A_NAME and r["language"] == lang]
            self.assertGreaterEqual(len(tr_a), 8, f"Track A train too small for {lang}")
            self.assertGreaterEqual(len(ev_a), 2, f"Track A eval too small for {lang}")
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_a})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_a})
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_a})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_a})
            for r in tr_a + ev_a:
                self.assertGreaterEqual(
                    r["metadata"].get("transition_steps", 0),
                    50,
                    f"Track A row {r['id']} has < 50 stateful steps",
                )

        # Track B: all 7 DSLs in train & eval, every prompt carries concise DSL semantics manual
        for lang in TRACK_B_LANGUAGES:
            tr_b = [r for r in self.train_rows if r["track"] == TRACK_B_NAME and r["language"] == lang]
            ev_b = [r for r in self.eval_rows if r["track"] == TRACK_B_NAME and r["language"] == lang]
            self.assertGreaterEqual(len(tr_b), 6, f"Track B train too small for {lang}")
            self.assertGreaterEqual(len(ev_b), 2, f"Track B eval too small for {lang}")
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_b})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_b})
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_b})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_b})
            for r in tr_b + ev_b:
                self.assertTrue(r["metadata"].get("spec_guided_manual"))
                usr_txt = r["messages"][1]["content"]
                self.assertIn("Manual", usr_txt, f"Missing DSL manual in {r['id']}")

    def test_no_synthetic_thinking_permissive_licenses_and_self_contained(self) -> None:
        self.assertFalse(
            CLONE_ROOT.exists(),
            f"Temporary clone dir {CLONE_ROOT} must be cleaned up before final verification!",
        )
        tr_repos = {r["metadata"]["oss_repo"].lower() for r in self.train_rows}
        ev_repos = {r["metadata"]["oss_repo"].lower() for r in self.eval_rows}
        self.assertEqual(tr_repos & ev_repos, set())
        self.assertGreaterEqual(len(tr_repos | ev_repos), 28)

        for r in self.all_rows:
            self.assertTrue(r["metadata"]["realOss"])
            lic = r["metadata"]["oss_license"]
            self.assertIn(lic, PERMISSIVE_LICENSES)
            self.assertNotIn("GPL", lic.upper())
            self.assertNotIn(r["language"].lower(), BANNED_ALIEN_LANGS)
            for bad in BANNED_ALIEN_LANGS:
                self.assertNotIn(bad, r["metadata"]["oss_repo"].lower())
            # Zero synthetic thinking blocks
            asst = r["messages"][-1]
            self.assertEqual(asst["role"], "assistant")
            if isinstance(asst["content"], list):
                for blk in asst["content"]:
                    self.assertNotEqual(blk.get("type"), "thinking")

    def test_exec_gold_and_negative_all_tracks_and_languages(self) -> None:
        pairs = (
            [(TRACK_A_NAME, lang) for lang in TRACK_A_LANGUAGES]
            + [(TRACK_B_NAME, lang) for lang in TRACK_B_LANGUAGES]
        )
        for trk, lang in pairs:
            row = next(
                r
                for r in self.eval_rows
                if r["track"] == trk
                and r["language"] == lang
                and r["verifier"]["kind"] == VERIFIER_EXEC_KIND
            )
            g = verify_wave32_prediction(row)
            self.assertTrue(g["passed"], f"Exec gold failed for {trk}/{lang} ({row['id']}): {g}")
            self.assertEqual(g["score"], 1.0)

            bad = verify_wave32_prediction(row, '```json\n{"wrong": 999}\n```')
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["score"], 0.0)

            nan_res = verify_wave32_prediction(row, '```json\n{"val": NaN}\n```')
            self.assertFalse(nan_res["passed"])

            inf_res = verify_wave32_prediction(row, '```json\n{"val": Infinity}\n```')
            self.assertFalse(inf_res["passed"])

    def test_bugfix_live_gold_and_buggy_rejection_all_tracks_and_languages(self) -> None:
        pairs = (
            [(TRACK_A_NAME, lang) for lang in TRACK_A_LANGUAGES]
            + [(TRACK_B_NAME, lang) for lang in TRACK_B_LANGUAGES]
        )
        for trk, lang in pairs:
            row = next(
                r
                for r in self.eval_rows
                if r["track"] == trk
                and r["language"] == lang
                and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            )
            g = verify_wave32_prediction(row)
            self.assertTrue(g["passed"], f"Bugfix gold failed for {trk}/{lang} ({row['id']}): {g}")
            self.assertEqual(g["score"], 1.0)

            neg = _make_negative_prediction(row)
            b = verify_wave32_prediction(row, neg)
            self.assertFalse(b["passed"], f"Buggy code unexpectedly passed for {row['id']}")
            self.assertEqual(b["score"], 0.0)

            empty_res = verify_wave32_prediction(row, "no fenced block here")
            self.assertFalse(empty_res["passed"])
            self.assertEqual(empty_res["score"], 0.0)

            if row["verifier"].get("repair_mode") == "json_patch":
                forbid = verify_wave32_prediction(
                    row,
                    '```json\n{"edits": [{"file": "test_driver.py", "old": "a", "new": "b"}]}\n```',
                )
                self.assertFalse(forbid["passed"])

    def test_strict_bool_vs_int_and_nan_rejection(self) -> None:
        self.assertTrue(semantic_json_equal({"a": 1, "b": True}, {"a": 1, "b": True}))
        self.assertFalse(semantic_json_equal({"a": True}, {"a": 1}))
        self.assertFalse(semantic_json_equal({"a": 1}, {"a": True}))
        self.assertFalse(semantic_json_equal({"a": False}, {"a": 0}))
        self.assertFalse(semantic_json_equal({"a": 0}, {"a": False}))
        self.assertFalse(semantic_json_equal(float("nan"), float("nan")))
        self.assertFalse(semantic_json_equal(float("inf"), float("inf")))

        ok_nan, _, _ = extract_json_payload('```json\n{"x": NaN}\n```')
        self.assertFalse(ok_nan)
        ok_inf, _, _ = extract_json_payload('```json\n{"x": -Infinity}\n```')
        self.assertFalse(ok_inf)

        row = {
            "id": "synthetic_bool_int_check",
            "language": "python",
            "track": TRACK_A_NAME,
            "verifier": {
                "kind": VERIFIER_EXEC_KIND,
                "language": "python",
                "expectedOutput": {"valid": True, "errors": 0, "count": 1},
                "float_tol": 1e-6,
            },
        }
        self.assertTrue(
            verify_wave32_prediction(
                row, '```json\n{"valid": true, "errors": 0, "count": 1}\n```'
            )["passed"]
        )
        self.assertFalse(
            verify_wave32_prediction(
                row, '```json\n{"valid": 1, "errors": false, "count": true}\n```'
            )["passed"]
        )

    def test_nested_triple_backtick_fence_extraction(self) -> None:
        src = "# Usage:\n# ```$ source kv-bash```\nkvget() {\n  echo ok\n}"
        wrapped = f"````{LANG_FENCE['bash']}\n{src}\n````"
        ok, extracted, err = extract_code_block(wrapped, "bash")
        self.assertTrue(ok, err)
        self.assertEqual(extracted, src)

        awk_src = '/^```/ { print "<pre>" }\n{ print $0 }'
        awk_wrapped = f"````awk\n{awk_src}\n````"
        ok2, ext2, err2 = extract_code_block(awk_wrapped, "awk")
        self.assertTrue(ok2, err2)
        self.assertEqual(ext2, awk_src)


if __name__ == "__main__":
    unittest.main()
