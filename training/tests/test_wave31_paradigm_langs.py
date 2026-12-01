#!/usr/bin/env python3
"""Unit tests for Wave 31: Paradigm-Diverse Real-OSS Wave (Prolog, OCaml, Erlang, Forth)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave31_prolog_forth_ocaml_erlang import (  # noqa: E402
    LANGUAGES,
    OUT_DIR,
    VERIFIER_BUGFIX_KIND,
    VERIFIER_EXEC_KIND,
    extract_code_block,
    extract_json_payload,
    semantic_json_equal,
    verify_wave31_prediction,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave31ParadigmLangs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_path = OUT_DIR / "train.jsonl"
        cls.eval_path = OUT_DIR / "eval.jsonl"
        cls.audit_path = OUT_DIR / "audit.json"
        cls.train_rows = _load_jsonl(cls.train_path)
        cls.eval_rows = _load_jsonl(cls.eval_path)
        cls.audit = json.loads(cls.audit_path.read_text(encoding="utf-8"))

    def test_audit_passed_and_zero_leaks(self) -> None:
        self.assertTrue(self.audit["passed"], f"Audit failed: {self.audit}")
        self.assertEqual(self.audit["verification"]["gold_pass_rate"], 1.0)
        self.assertEqual(self.audit["verification"]["negative_rejection_rate"], 1.0)
        self.assertTrue(self.audit["overlap"]["zero_leaks"])
        self.assertEqual(self.audit["overlap"]["train_eval_internal_overlap"], [])
        self.assertEqual(self.audit["overlap"]["external_eval_bench_overlap"], [])
        self.assertEqual(self.audit["overlap"]["external_all_runs_overlap"], [])
        self.assertTrue(self.audit["tml_v0_dry_run"]["passed"])
        self.assertLessEqual(self.audit["limits"]["max_gold_chars"], 4000)
        self.assertLessEqual(
            self.audit["tml_v0_dry_run"]["overall_max_prompt_tokens"], 12000
        )

    def test_all_four_languages_and_tracks_present(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 140)
        self.assertGreaterEqual(len(self.eval_rows), 32)
        for lang in LANGUAGES:
            tr_l = [r for r in self.train_rows if r["language"] == lang]
            ev_l = [r for r in self.eval_rows if r["language"] == lang]
            self.assertGreaterEqual(len(tr_l), 30, f"Too few train rows for {lang}")
            self.assertGreaterEqual(len(ev_l), 8, f"Too few eval rows for {lang}")
            tr_tracks = {r["track"] for r in tr_l}
            ev_tracks = {r["track"] for r in ev_l}
            self.assertIn(f"wave31-{lang}-exec-stateful", tr_tracks)
            self.assertIn(f"wave31-{lang}-bugfix-test", tr_tracks)
            self.assertIn(f"wave31-{lang}-exec-stateful", ev_tracks)
            self.assertIn(f"wave31-{lang}-bugfix-test", ev_tracks)
            # Every language must have real file I/O tasks
            self.assertTrue(
                any(r["metadata"].get("file_io") for r in tr_l + ev_l),
                f"Expected real file I/O rows for {lang}",
            )

    def test_permissive_licenses_and_repo_disjointness(self) -> None:
        tr_repos = {r["metadata"]["oss_repo"].lower() for r in self.train_rows}
        ev_repos = {r["metadata"]["oss_repo"].lower() for r in self.eval_rows}
        self.assertEqual(tr_repos & ev_repos, set())
        for r in self.train_rows + self.eval_rows:
            lic = r["metadata"]["oss_license"]
            self.assertNotIn("GPL", lic.upper())
            self.assertTrue(r["metadata"]["realOss"])

    def test_exec_gold_and_negative_all_languages(self) -> None:
        for lang in LANGUAGES:
            row = next(
                r
                for r in self.eval_rows
                if r["language"] == lang and r["verifier"]["kind"] == VERIFIER_EXEC_KIND
            )
            g = verify_wave31_prediction(row)
            self.assertTrue(g["passed"], f"Exec gold failed for {lang} ({row['id']}): {g}")
            self.assertEqual(g["score"], 1.0)

            bad = verify_wave31_prediction(row, '```json\n{"exit_code": 999}\n```')
            self.assertFalse(bad["passed"], f"Wrong JSON should fail for {lang}")
            self.assertEqual(bad["score"], 0.0)

            nan_res = verify_wave31_prediction(
                row, '```json\n{"exit_code": NaN, "result": {}}\n```'
            )
            self.assertFalse(nan_res["passed"], f"NaN JSON must be rejected for {lang}")

            inf_res = verify_wave31_prediction(
                row, '```json\n{"exit_code": Infinity, "result": {}}\n```'
            )
            self.assertFalse(inf_res["passed"], f"Infinity JSON must be rejected for {lang}")

    def test_bugfix_live_gold_and_buggy_rejection_all_languages(self) -> None:
        for lang in LANGUAGES:
            row = next(
                r
                for r in self.eval_rows
                if r["language"] == lang and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            )
            # Live native verification of gold repaired module
            g = verify_wave31_prediction(row)
            self.assertTrue(g["passed"], f"Bugfix gold failed for {lang} ({row['id']}): {g}")
            self.assertEqual(g["score"], 1.0)

            # Original buggy module must fail native test suite
            bug_file = row["verifier"]["bug_file"]
            buggy_src = row["verifier"]["workspace_files"][bug_file]
            ticks = "````" if "```" in buggy_src else "```"
            buggy_pred = f"{ticks}{lang}\n{buggy_src}\n{ticks}"
            b = verify_wave31_prediction(row, buggy_pred)
            self.assertFalse(b["passed"], f"Original buggy code passed for {lang} ({row['id']})")
            self.assertEqual(b["score"], 0.0)

            # Unfenced / empty prediction must be rejected cleanly
            empty_res = verify_wave31_prediction(row, "no code block here")
            self.assertFalse(empty_res["passed"])
            self.assertEqual(empty_res["score"], 0.0)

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

        # Bool-vs-int swap on an actual Wave 31 exec row
        row = {
            "id": "synthetic_unit_check",
            "language": "prolog",
            "track": "wave31-prolog-exec-stateful",
            "verifier": {
                "kind": VERIFIER_EXEC_KIND,
                "language": "prolog",
                "expectedOutput": {"exit_code": 0, "result": {"ok": True, "count": 1}},
                "float_tol": 1e-6,
            },
        }
        self.assertTrue(
            verify_wave31_prediction(
                row, '```json\n{"exit_code": 0, "result": {"ok": true, "count": 1}}\n```'
            )["passed"]
        )
        self.assertFalse(
            verify_wave31_prediction(
                row, '```json\n{"exit_code": false, "result": {"ok": 1, "count": true}}\n```'
            )["passed"]
        )

    def test_nested_triple_backtick_fence_extraction(self) -> None:
        src = "% ```\n% example\n% ```\nmain :- true."
        wrapped = f"````prolog\n{src}\n````"
        ok, extracted, err = extract_code_block(wrapped, "prolog")
        self.assertTrue(ok, err)
        self.assertEqual(extracted, src)


if __name__ == "__main__":
    unittest.main()
