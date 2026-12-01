"""Unit tests for Wave 30B: Real-OSS Multi-File Ruby & PHP Execution and Bugfix Wave."""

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

import wave30b_ruby_php_oss as w30b  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestWave30BRubyPhp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(w30b.TRAIN_OUT_PATH)
        cls.eval_rows = _load_jsonl(w30b.EVAL_OUT_PATH)
        cls.audit = json.loads(w30b.AUDIT_OUT_PATH.read_text(encoding="utf-8"))

        cls.ruby_exec_row = next(
            r for r in cls.eval_rows if r["language"] == "ruby" and r["verifier"]["kind"] == w30b.VERIFIER_KIND_EXEC
        )
        cls.php_exec_row = next(
            r for r in cls.eval_rows if r["language"] == "php" and r["verifier"]["kind"] == w30b.VERIFIER_KIND_EXEC
        )
        cls.ruby_bugfix_row = next(
            r for r in cls.eval_rows if r["language"] == "ruby" and r["verifier"]["kind"] == w30b.VERIFIER_KIND_BUGFIX
        )
        cls.php_bugfix_row = next(
            r for r in cls.eval_rows if r["language"] == "php" and r["verifier"]["kind"] == w30b.VERIFIER_KIND_BUGFIX
        )

    def test_strict_json_and_exact_int_bool_equality(self) -> None:
        # Exact bool vs int separation
        self.assertFalse(w30b.semantic_json_equal(True, 1))
        self.assertFalse(w30b.semantic_json_equal(False, 0))
        self.assertTrue(w30b.semantic_json_equal(True, True))
        self.assertTrue(w30b.semantic_json_equal(False, False))

        # Exact large integer equality (no float tolerance leakage)
        self.assertFalse(w30b.semantic_json_equal(305419896, 305419897))
        self.assertTrue(w30b.semantic_json_equal(305419896, 305419896))

        # Finite float tolerance works, but NaN / Infinity / -Infinity are strictly rejected
        self.assertTrue(w30b.semantic_json_equal(1.25, 1.25 + 1e-9))
        self.assertFalse(w30b.semantic_json_equal(math.nan, math.nan))
        self.assertFalse(w30b.semantic_json_equal(math.inf, math.inf))
        self.assertFalse(w30b.semantic_json_equal(-math.inf, -math.inf))

        for bad_const in ("NaN", "Infinity", "-Infinity"):
            with self.assertRaises(ValueError):
                w30b.strict_json_loads(f'{{"x": {bad_const}}}')

    def test_ruby_and_php_exec_gold_and_negative_rejection(self) -> None:
        for row in (self.ruby_exec_row, self.php_exec_row):
            with self.subTest(lang=row["language"], id=row["id"]):
                # Gold passes
                res = w30b.verify_wave30b_prediction(row)
                self.assertTrue(res["passed"], res)
                self.assertEqual(res["score"], 1.0)
                self.assertEqual(res["verifier_kind"], w30b.VERIFIER_KIND_EXEC)

                # Bool-for-int confusion rejected (exit_code: false != 0)
                bad_bool = json.loads(json.dumps(row["verifier"]["expected_output"]))
                bad_bool["exit_code"] = False
                rb = w30b.verify_wave30b_prediction(row, f"```json\n{json.dumps(bad_bool)}\n```")
                self.assertFalse(rb["passed"])
                self.assertEqual(rb["score"], 0.0)

                # NaN / Infinity strictly rejected
                for bad_tok in ("NaN", "Infinity", "-Infinity"):
                    rn = w30b.verify_wave30b_prediction(
                        row,
                        f'```json\n{{"exit_code": 0, "stdout": "", "return_value": {bad_tok}, "final_files": {{}}}}\n```',
                    )
                    self.assertFalse(rn["passed"])
                    self.assertEqual(rn["score"], 0.0)

                # Malformed prose rejected
                rm = w30b.verify_wave30b_prediction(row, "Execution succeeded with exit code zero.")
                self.assertFalse(rm["passed"])

    def test_ruby_and_php_bugfix_gold_fallback_and_negative_rejection(self) -> None:
        for row in (self.ruby_bugfix_row, self.php_bugfix_row):
            v = row["verifier"]
            with self.subTest(lang=row["language"], id=row["id"]):
                # 1. Unpatched buggy workspace MUST fail natively
                buggy_run = w30b.run_track_b_workspace(
                    language=v["language"],
                    files=v["buggy_files"],
                    initial_work_files=v["initial_work_files"],
                    test_driver_path=v["test_driver_path"],
                    test_driver_source=v["test_driver_source"],
                    pass_marker=v["pass_marker"],
                )
                self.assertFalse(buggy_run["passed"])

                # 2. Gold JSON search-replace patch MUST pass natively
                gold_res = w30b.verify_wave30b_prediction(row)
                self.assertTrue(gold_res["passed"], gold_res)
                self.assertEqual(gold_res["score"], 1.0)
                self.assertEqual(gold_res["exit_code"], 0)

                # 3. Full-file fenced fallback repair also passes natively
                gold_patch = json.loads(
                    w30b.extract_strict_json_payload(w30b.extract_assistant_text(row))[1]
                    if False
                    else json.dumps(w30b.extract_strict_json_payload(w30b.extract_assistant_text(row))[1])
                )
                fixed_full = v["buggy_files"][v["target_file"]].replace(
                    gold_patch["edits"][0]["old"], gold_patch["edits"][0]["new"], 1
                )
                fence = "ruby" if v["language"] == "ruby" else "php"
                fb_res = w30b.verify_wave30b_prediction(row, f"```{fence}\n{fixed_full}\n```")
                self.assertTrue(fb_res["passed"], fb_res)

                # 4. Tampering with test_driver or path traversal rejected
                tamper = json.dumps({
                    "file": v["test_driver_path"],
                    "edits": [{"old": "raise", "new": "#"}],
                })
                rt = w30b.verify_wave30b_prediction(row, f"```json\n{tamper}\n```")
                self.assertFalse(rt["passed"])

                trav = json.dumps({
                    "file": "../escape.txt",
                    "edits": [{"old": "a", "new": "b"}],
                })
                rx = w30b.verify_wave30b_prediction(row, f"```json\n{trav}\n```")
                self.assertFalse(rx["passed"])

                # 5. NaN in patch JSON rejected
                rnan = w30b.verify_wave30b_prediction(
                    row,
                    f'```json\n{{"file": "{v["target_file"]}", "edits": [{{"old": NaN, "new": "x"}}]}}\n```',
                )
                self.assertFalse(rnan["passed"])

                # 6. No-op patch rejected
                rnoop = w30b.verify_wave30b_prediction(
                    row,
                    json.dumps({"file": v["target_file"], "edits": [{"old": "abc", "new": "abc"}]}),
                )
                self.assertFalse(rnoop["passed"])

    def test_timeout_isolation_kills_infinite_loop(self) -> None:
        # Ruby infinite loop
        rb_res = w30b.verify_wave30b_prediction(
            self.ruby_bugfix_row,
            pred_text="```ruby\nloop { sleep 0.2 }\n```",
            timeout_s=1.0,
        )
        self.assertFalse(rb_res["passed"])
        self.assertTrue(rb_res.get("timed_out"))
        self.assertIn("timeout:", rb_res["error"])

        # PHP infinite loop
        php_res = w30b.verify_wave30b_prediction(
            self.php_bugfix_row,
            pred_text="```php\n<?php while (true) { usleep(100000); }\n```",
            timeout_s=1.0,
        )
        self.assertFalse(php_res["passed"])
        self.assertTrue(php_res.get("timed_out"))
        self.assertIn("timeout:", php_res["error"])

    def test_dataset_counts_disjointness_and_audit_passed(self) -> None:
        self.assertTrue(self.audit["passed"], self.audit)
        self.assertEqual(len(self.train_rows), 100)
        self.assertEqual(len(self.eval_rows), 20)
        self.assertEqual(self.audit["counts"]["trainByLanguage"], {"php": 50, "ruby": 50})
        self.assertEqual(self.audit["counts"]["evalByLanguage"], {"php": 10, "ruby": 10})
        self.assertEqual(self.audit["repoOverlapAudit"]["totalLeaks"], 0)
        self.assertTrue(self.audit["repoOverlapAudit"]["clean"])
        self.assertTrue(self.audit["tmlV0DryRun"]["passed"])
        self.assertTrue(self.audit["tokenBudgetOk"])
        self.assertTrue(self.audit["goldLengthBudgetOk"])

        tr_repos = {r["metadata"]["oss_repo"].lower() for r in self.train_rows}
        ev_repos = {r["metadata"]["oss_repo"].lower() for r in self.eval_rows}
        self.assertEqual(tr_repos & ev_repos, set())
        for r in self.train_rows + self.eval_rows:
            self.assertGreaterEqual(r["metadata"]["num_oss_files"], 2)
            self.assertLess(len(w30b.extract_assistant_text(r)), w30b.MAX_GOLD_CHARS_BUDGET)


if __name__ == "__main__":
    unittest.main()
