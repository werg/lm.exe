"""Unit tests for Wave 30: Core Mainstream Languages Real-OSS Multi-File Wave."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave30_common as w30c  # noqa: E402
import wave30_mainstream_multifile as w30  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestWave30Mainstream(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(w30.TRAIN_OUT_PATH)
        cls.eval_rows = _load_jsonl(w30.EVAL_OUT_PATH)
        cls.audit = json.loads(w30.AUDIT_OUT_PATH.read_text(encoding="utf-8"))

        cls.eval_exec_by_lang = {
            lang: next(
                r for r in cls.eval_rows
                if r["language"] == lang and r["verifier"]["kind"] == w30.VERIFIER_EXEC_KIND
            )
            for lang in w30.LANGUAGES
        }
        cls.eval_bugfix_by_lang = {
            lang: next(
                r for r in cls.eval_rows
                if r["language"] == lang and r["verifier"]["kind"] == w30.VERIFIER_BUGFIX_KIND
            )
            for lang in w30.LANGUAGES
        }

    def test_strict_json_and_semantic_equality(self) -> None:
        self.assertFalse(w30c.semantic_json_equal(True, 1))
        self.assertFalse(w30c.semantic_json_equal(False, 0))
        self.assertTrue(w30c.semantic_json_equal(True, True))
        self.assertTrue(w30c.semantic_json_equal(False, False))

        self.assertTrue(w30c.semantic_json_equal(123456789, 123456789))
        self.assertFalse(w30c.semantic_json_equal(123456789, 123456790))

        self.assertTrue(w30c.semantic_json_equal(3.14159, 3.14159 + 1e-8, float_tol=1e-6))
        self.assertFalse(w30c.semantic_json_equal(3.14159, 3.142, float_tol=1e-6))

        self.assertFalse(w30c.semantic_json_equal(math.nan, math.nan))
        self.assertFalse(w30c.semantic_json_equal(math.inf, math.inf))
        self.assertFalse(w30c.semantic_json_equal(-math.inf, -math.inf))

        for bad_const in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                w30c.strict_json_loads(f'{{"value": {bad_const}}}')

    def test_track_a_exec_all_six_languages(self) -> None:
        for lang in w30.LANGUAGES:
            row = self.eval_exec_by_lang[lang]
            with self.subTest(language=lang, task_id=row["id"]):
                # Gold passes
                gold = w30.verify_wave30_prediction(row)
                self.assertTrue(gold["passed"], gold)
                self.assertEqual(gold["score"], 1.0)
                self.assertEqual(gold["verifier_kind"], w30.VERIFIER_EXEC_KIND)

                # Bool-vs-int confusion rejected (exit_code: false != 0)
                bad_bool = json.loads(json.dumps(row["verifier"]["expectedOutput"]))
                bad_bool["exit_code"] = False
                rb = w30.verify_wave30_prediction(row, f"```json\n{json.dumps(bad_bool)}\n```")
                self.assertFalse(rb["passed"])
                self.assertEqual(rb["score"], 0.0)

                # Wrong value rejected
                bad_val = json.loads(json.dumps(row["verifier"]["expectedOutput"]))
                bad_val["exit_code"] = 1
                rv = w30.verify_wave30_prediction(row, f"```json\n{json.dumps(bad_val)}\n```")
                self.assertFalse(rv["passed"])
                self.assertEqual(rv["score"], 0.0)

                # NaN / Infinity / -Infinity rejected
                for bad_tok in ("NaN", "Infinity", "-Infinity"):
                    rn = w30.verify_wave30_prediction(
                        row,
                        f'```json\n{{"exit_code": {bad_tok}}}\n```',
                    )
                    self.assertFalse(rn["passed"])
                    self.assertEqual(rn["score"], 0.0)

                # Malformed prose rejected
                rm = w30.verify_wave30_prediction(row, "The program exited with status 0.")
                self.assertFalse(rm["passed"])
                self.assertEqual(rm["score"], 0.0)

    def test_track_b_bugfix_all_six_languages(self) -> None:
        for lang in w30.LANGUAGES:
            row = self.eval_bugfix_by_lang[lang]
            v = row["verifier"]
            edit0 = v["gold_patch"]["edits"][0]
            with self.subTest(language=lang, task_id=row["id"]):
                # 1. Gold search-replace patch compiles & passes natively
                gold = w30.verify_wave30_prediction(row)
                self.assertTrue(gold["passed"], gold)
                self.assertEqual(gold["score"], 1.0)
                self.assertEqual(gold["verifier_kind"], w30.VERIFIER_BUGFIX_KIND)

                # 2. Buggy original (no-op edit) fails native test assertions
                noop_patch = {"edits": [{"file": edit0["file"], "old": edit0["old"], "new": edit0["old"]}]}
                rb = w30.verify_wave30_prediction(row, f"```json\n{json.dumps(noop_patch)}\n```")
                self.assertFalse(rb["passed"], rb)
                self.assertEqual(rb["score"], 0.0)

                # 3. Protected test-driver tamper rejected
                pfile = v["protected_files"][0]
                pbody = v["workspace_files"][pfile]
                tamper_patch = {"edits": [{"file": pfile, "old": pbody[:16], "new": pbody[:16]}]}
                rt = w30.verify_wave30_prediction(row, f"```json\n{json.dumps(tamper_patch)}\n```")
                self.assertFalse(rt["passed"])
                self.assertEqual(rt["score"], 0.0)

                # 4. Path traversal rejected
                trav_patch = {"edits": [{"file": "../escape.txt", "old": "a", "new": "b"}]}
                rx = w30.verify_wave30_prediction(row, f"```json\n{json.dumps(trav_patch)}\n```")
                self.assertFalse(rx["passed"])
                self.assertEqual(rx["score"], 0.0)

                # 5. Non-matching snippet & malformed prose rejected
                nomatch_patch = {"edits": [{"file": edit0["file"], "old": "__NO_MATCH__", "new": edit0["new"]}]}
                rn = w30.verify_wave30_prediction(row, f"```json\n{json.dumps(nomatch_patch)}\n```")
                self.assertFalse(rn["passed"])
                self.assertEqual(rn["score"], 0.0)

                rm = w30.verify_wave30_prediction(row, "Replace line 1 with the fixed logic.")
                self.assertFalse(rm["passed"])
                self.assertEqual(rm["score"], 0.0)

    def test_audit_counts_balance_and_zero_leaks(self) -> None:
        self.assertTrue(self.audit["passed"], self.audit)
        counts = self.audit["counts"]
        self.assertEqual(counts["train"], 300)
        self.assertEqual(counts["eval"], 60)
        for lang in w30.LANGUAGES:
            self.assertEqual(counts["train_by_language"][lang], 50)
            self.assertEqual(counts["eval_by_language"][lang], 10)

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_passed"], 360)
        self.assertEqual(ver["negative_passed"], 360)

        leaks = self.audit["leaks_and_overlap"]
        self.assertEqual(leaks["train_unique_repos"], 30)
        self.assertEqual(leaks["eval_unique_repos"], 30)
        self.assertEqual(leaks["train_eval_repo_overlap"], [])
        self.assertEqual(leaks["train_vs_runs_eval_overlap"], [])
        self.assertEqual(leaks["eval_vs_runs_all_overlap"], [])
        self.assertTrue(leaks["unique_ids"])
        self.assertEqual(leaks["id_overlap"], [])
        self.assertEqual(leaks["source_hash_overlap_count"], 0)
        self.assertEqual(leaks["task_hash_overlap_count"], 0)
        self.assertEqual(leaks["split_component_overlap"], [])

        budget = self.audit["quality_and_budget"]
        self.assertEqual(budget["structured_thinking_ok"], 360)
        self.assertEqual(budget["oss_commit_ok"], 360)
        self.assertLess(budget["max_gold_chars"], 4000)
        self.assertLessEqual(budget["max_tokens_overall"], 16000)
        self.assertTrue(self.audit["tml_v0_dry_run"]["passed"])


if __name__ == "__main__":
    unittest.main()
