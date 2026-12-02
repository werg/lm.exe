#!/usr/bin/env python3
"""Unit and live native-verification tests for Wave 38:
Real-OSS Deep Logic, Functional, Stack, Hardware RTL & Query Wave
(SWI-Prolog Heavy + Forth + OCaml + Erlang + Verilog RTL + jq + Haskell).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave38_prolog_functional_rtl_jq import (  # noqa: E402
    ALL_LANGUAGES,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    CLONE_ROOT,
    CORE_LANGUAGES,
    EVAL_PATH,
    LANG_FENCE,
    MAX_CTX_TOKENS,
    MAX_GOLD_CHARS,
    MAX_PROMPT_TOKENS,
    PERMISSIVE_LICENSES,
    TRAIN_PATH,
    VERIFIER_BUGFIX_KIND,
    VERIFIER_EXEC_KIND,
    _fence_ticks,
    _make_negative_prediction,
    audit_sft_hygiene,
    extract_code_block,
    extract_json_payload,
    norm_commit,
    norm_repo,
    scan_all_runs_repos_and_commits,
    semantic_json_equal,
    verify_wave38_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave38PrologFunctionalRtlJq(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_self_contained_no_tmp_clones(self) -> None:
        self.assertFalse(
            CLONE_ROOT.exists(),
            f"Temporary clone directory {CLONE_ROOT} must be deleted before final tests!",
        )
        leftover = list(Path("/tmp").glob("wave38*"))
        self.assertEqual(
            leftover,
            [],
            f"Found leftover temporary wave38 files/dirs under /tmp: {leftover}",
        )

    def test_audit_passed_zero_leaks_and_tml_v0_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json did not pass: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"], "audit.json must report zero_leaks=true")
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected"], len(self.all_rows))
        self.assertEqual(ver["negative_leaks"], [])

        ov = self.audit["overlap"]
        self.assertTrue(ov["zero_leaks"])
        self.assertEqual(ov["train_eval_internal_overlap"], [])
        self.assertEqual(ov["train_eval_commit_overlap"], [])
        self.assertEqual(ov["cross_language_repo_overlap"], [])
        self.assertEqual(ov["external_eval_bench_overlap"], [])
        self.assertEqual(ov["external_all_runs_overlap"], [])
        self.assertEqual(ov["external_eval_commit_overlap"], [])
        self.assertEqual(ov["external_all_commit_overlap"], [])
        self.assertEqual(ov["alien_lang_bench_hits"], [])

        self.assertGreaterEqual(self.audit["repos"]["total_unique_count"], 40)
        self.assertEqual(self.audit["repos"]["bad_licenses"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_prompt_tokens"]), MAX_PROMPT_TOKENS)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)
        self.assertLessEqual(int(self.audit["limits"]["max_gold_chars"]), MAX_GOLD_CHARS)

    def test_balanced_paradigm_coverage_and_counts(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 168)
        self.assertLessEqual(len(self.train_rows), 185)
        self.assertGreaterEqual(len(self.eval_rows), 36)
        self.assertLessEqual(len(self.eval_rows), 42)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        min_targets = {
            "prolog": (42, 10),
            "forth": (26, 6),
            "ocaml": (26, 6),
            "erlang": (18, 4),
            "verilog": (22, 6),
            "jq": (22, 6),
            "haskell": (6, 2),
        }

        present_langs = {r["language"] for r in self.all_rows}
        for lang in CORE_LANGUAGES:
            self.assertIn(lang, present_langs)

        for lang in sorted(present_langs):
            tr_l = [r for r in self.train_rows if r["language"] == lang]
            ev_l = [r for r in self.eval_rows if r["language"] == lang]
            min_tr, min_ev = min_targets.get(lang, (4, 2))
            self.assertGreaterEqual(len(tr_l), min_tr, f"Too few train rows for {lang}: {len(tr_l)}")
            self.assertGreaterEqual(len(ev_l), min_ev, f"Too few eval rows for {lang}: {len(ev_l)}")
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_l})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_l})
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_l})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_l})

        # Verify OCaml emphasizes exec_json
        ocaml_exec_tr = sum(
            1 for r in self.train_rows
            if r["language"] == "ocaml" and r["verifier"]["kind"] == VERIFIER_EXEC_KIND
        )
        ocaml_bf_tr = sum(
            1 for r in self.train_rows
            if r["language"] == "ocaml" and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
        )
        self.assertGreater(ocaml_exec_tr, ocaml_bf_tr, "OCaml train should emphasize exec_json")

    def test_permissive_oss_licenses_disjoint_repos_and_no_alien_langs(self) -> None:
        train_repos: set[str] = set()
        eval_repos: set[str] = set()
        repos_by_lang: dict[str, set[str]] = defaultdict(set)

        for r in self.all_rows:
            meta = r["metadata"]
            self.assertTrue(meta.get("realOss"), f"realOss must be true on {r['id']}")
            repo = norm_repo(meta.get("oss_repo"))
            lic = str(meta.get("oss_license") or "")
            sha = norm_commit(meta.get("oss_commit"))
            self.assertTrue(repo, f"Missing oss_repo on {r['id']}")
            self.assertIn(lic, PERMISSIVE_LICENSES, f"Non-permissive license {lic} on {r['id']} ({repo})")
            self.assertNotIn("GPL", lic.upper())
            self.assertGreaterEqual(len(sha), 7, f"Missing oss_commit on {r['id']}")
            self.assertNotIn(r["language"].lower(), BANNED_ALIEN_LANGS)
            repo_tokens = set(re.split(r"[^a-z0-9]+", repo))
            for bad in BANNED_ALIEN_LANGS:
                self.assertNotIn(bad, repo_tokens)

            repos_by_lang[r["language"]].add(repo)
            if r["split"] == "train":
                train_repos.add(repo)
            else:
                eval_repos.add(repo)

        self.assertEqual(train_repos & eval_repos, set(), "Train/eval repo overlap detected")
        self.assertGreaterEqual(len(train_repos | eval_repos), 40)
        l_list = sorted(repos_by_lang.keys())
        for i in range(len(l_list)):
            for j in range(i + 1, len(l_list)):
                self.assertEqual(
                    repos_by_lang[l_list[i]] & repos_by_lang[l_list[j]],
                    set(),
                    f"Cross-language repo overlap between {l_list[i]} and {l_list[j]}",
                )

    def test_live_zero_overlap_by_repo_and_commit_sha(self) -> None:
        eval_repos_ext, all_repos_ext, eval_commits_ext, all_commits_ext, stats = (
            scan_all_runs_repos_and_commits()
        )
        self.assertGreaterEqual(stats["jsonlFilesScanned"], 100)

        w38_tr_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.train_rows}
        w38_ev_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.eval_rows}
        w38_all_repos = w38_tr_repos | w38_ev_repos

        w38_tr_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in self.train_rows}
        w38_ev_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in self.eval_rows}
        w38_all_commits = w38_tr_commits | w38_ev_commits

        self.assertEqual(w38_tr_repos & w38_ev_repos, set())
        self.assertEqual(w38_tr_commits & w38_ev_commits, set())
        self.assertEqual(w38_all_repos & eval_repos_ext, set())
        self.assertEqual(w38_all_repos & all_repos_ext, set())
        self.assertEqual(w38_all_commits & eval_commits_ext, set())
        self.assertEqual(w38_all_commits & all_commits_ext, set())

    def test_sft_hygiene_zero_synthetic_thinking_stubs(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)
        self.assertEqual(hyg["bad_format_rows"], [])

        for r in self.all_rows:
            asst = r["messages"][-1]
            self.assertEqual(asst["role"], "assistant")
            self.assertIsInstance(asst["content"], list)
            self.assertEqual(len(asst["content"]), 1)
            blk = asst["content"][0]
            self.assertEqual(blk.get("type"), "text")
            txt = str(blk.get("text") or "")
            self.assertNotIn("<thinking>", txt.lower())
            self.assertNotIn("<think>", txt.lower())
            self.assertLessEqual(len(txt), MAX_GOLD_CHARS)

    def test_strict_json_bool_vs_int_nan_and_nested_fences(self) -> None:
        self.assertTrue(semantic_json_equal({"a": 1, "b": True}, {"a": 1, "b": True}))
        self.assertFalse(semantic_json_equal({"a": True}, {"a": 1}))
        self.assertFalse(semantic_json_equal({"a": 1}, {"a": True}))
        self.assertFalse(semantic_json_equal({"a": False}, {"a": 0}))
        self.assertFalse(semantic_json_equal({"a": 0}, {"a": False}))
        self.assertFalse(semantic_json_equal(float("nan"), float("nan")))
        self.assertFalse(semantic_json_equal(float("inf"), float("inf")))

        ok_nan, _, _ = extract_json_payload('```json\n{"x": NaN}\n```')
        self.assertFalse(ok_nan)
        ok_inf, _, _ = extract_json_payload('```json\n{"x": Infinity}\n```')
        self.assertFalse(ok_inf)
        ok_ninf, _, _ = extract_json_payload('```json\n{"x": -Infinity}\n```')
        self.assertFalse(ok_ninf)

        synth_row = {
            "id": "unit_strict_bool_int",
            "language": "prolog",
            "track": "wave38-prolog-logic",
            "verifier": {
                "kind": VERIFIER_EXEC_KIND,
                "language": "prolog",
                "expectedOutput": {"ok": True, "errors": 0, "count": 1},
                "float_tol": 1e-6,
            },
        }
        self.assertTrue(
            verify_wave38_prediction(
                synth_row, '```json\n{"ok": true, "errors": 0, "count": 1}\n```'
            )["passed"]
        )
        self.assertFalse(
            verify_wave38_prediction(
                synth_row, '```json\n{"ok": 1, "errors": false, "count": true}\n```'
            )["passed"]
        )

        # Nested triple-backtick fence extraction
        nested_src = "/* doc:\n```prolog\nfoo(1).\n```\n*/\nbar(42)."
        ticks = _fence_ticks(nested_src)
        self.assertEqual(ticks, "````")
        wrapped = f"{ticks}{LANG_FENCE['prolog']}\n{nested_src}\n{ticks}"
        ok, extracted, err = extract_code_block(wrapped, "prolog")
        self.assertTrue(ok, err)
        self.assertEqual(extracted, nested_src)

    def test_bugfix_dual_mode_json_patch_full_file_and_target_restriction(self) -> None:
        json_patch_row = next(
            (
                r
                for r in self.eval_rows
                if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
                and r["verifier"].get("repair_mode") == "json_patch"
            ),
            next(
                r
                for r in self.all_rows
                if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
                and r["verifier"].get("repair_mode") == "json_patch"
            ),
        )
        full_file_row = next(
            (
                r
                for r in self.eval_rows
                if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
                and r["verifier"].get("repair_mode") == "full_file"
            ),
            next(
                r
                for r in self.all_rows
                if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
                and r["id"] != json_patch_row["id"]
            ),
        )
        for row in (json_patch_row, full_file_row):
            ver = row["verifier"]
            lang = row["language"]
            bug_file = ver["bug_file"]
            buggy_src = ver["workspace_files"][bug_file]
            gold_text = row["messages"][-1]["content"][0]["text"]

            ok_j, payload, _ = extract_json_payload(gold_text)
            if ok_j and isinstance(payload, dict) and "edits" in payload:
                clean_src = buggy_src
                for ed in payload["edits"]:
                    clean_src = clean_src.replace(ed["old"], ed["new"], 1)
            else:
                ok_c, clean_src, err_c = extract_code_block(gold_text, lang)
                self.assertTrue(ok_c, f"Could not extract full-file gold on {row['id']}: {err_c}")

            # 1. Gold prediction passes
            gold_res = verify_wave38_prediction(row)
            self.assertTrue(gold_res["passed"], f"Gold failed on {row['id']}: {gold_res}")
            self.assertEqual(gold_res["score"], 1.0)

            # 2. Full-file fenced replacement of bug_file passes
            ticks = _fence_ticks(clean_src)
            full_pred = f"{ticks}{LANG_FENCE[lang]}\n{clean_src}\n{ticks}"
            full_res = verify_wave38_prediction(row, full_pred)
            self.assertTrue(full_res["passed"], f"Full-file replacement failed on {row['id']}: {full_res}")
            self.assertEqual(full_res["score"], 1.0)

            # 3. JSON {"edits": [...]} patch targeting bug_file also passes
            patch_pred = json.dumps(
                {"edits": [{"file": bug_file, "old": buggy_src, "new": clean_src}]}
            )
            patch_res = verify_wave38_prediction(row, f"```json\n{patch_pred}\n```")
            self.assertTrue(patch_res["passed"], f"JSON edits patch failed on {row['id']}: {patch_res}")
            self.assertEqual(patch_res["score"], 1.0)

            # 4. Buggy full-file replacement is rejected
            ticks_b = _fence_ticks(buggy_src)
            bug_pred = f"{ticks_b}{LANG_FENCE[lang]}\n{buggy_src}\n{ticks_b}"
            bug_res = verify_wave38_prediction(row, bug_pred)
            self.assertFalse(bug_res["passed"], f"Buggy full-file passed on {row['id']}")

            # 5. Forbidden edit target (non-bug_file driver/helper) is strictly rejected
            other_file = next(k for k in ver["workspace_files"] if k != bug_file)
            forbid_patch = json.dumps(
                {"edits": [{"file": other_file, "old": "a", "new": "b"}]}
            )
            forbid_res = verify_wave38_prediction(row, f"```json\n{forbid_patch}\n```")
            self.assertFalse(forbid_res["passed"], f"Forbidden target edit accepted on {row['id']}")
            self.assertIn("Forbidden edit target", forbid_res["error"])

    def test_live_exec_and_bugfix_every_language_in_eval(self) -> None:
        present_langs = sorted({r["language"] for r in self.eval_rows})
        self.assertEqual(set(present_langs), set(ALL_LANGUAGES))
        for lang in present_langs:
            exec_row = next(
                r
                for r in self.eval_rows
                if r["language"] == lang and r["verifier"]["kind"] == VERIFIER_EXEC_KIND
            )
            g_exec = verify_wave38_prediction(exec_row)
            self.assertTrue(g_exec["passed"], f"Exec gold failed for {lang} ({exec_row['id']}): {g_exec}")
            self.assertEqual(g_exec["score"], 1.0)

            n_exec = verify_wave38_prediction(exec_row, _make_negative_prediction(exec_row))
            self.assertFalse(n_exec["passed"], f"Exec negative passed for {exec_row['id']}")
            self.assertEqual(n_exec["score"], 0.0)

            bf_row = next(
                r
                for r in self.eval_rows
                if r["language"] == lang and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            )
            g_bf = verify_wave38_prediction(bf_row)
            self.assertTrue(g_bf["passed"], f"Bugfix gold failed for {lang} ({bf_row['id']}): {g_bf}")
            self.assertEqual(g_bf["score"], 1.0)

            n_bf = verify_wave38_prediction(bf_row, _make_negative_prediction(bf_row))
            self.assertFalse(n_bf["passed"], f"Bugfix negative passed for {bf_row['id']}")
            self.assertEqual(n_bf["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
