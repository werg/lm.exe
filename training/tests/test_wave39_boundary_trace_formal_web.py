#!/usr/bin/env python3
"""Unit and live native-verification tests for Wave 39:
Real-OSS Concise Function-Boundary Checkpoints, Formal Verification
(Lean 4 / Dafny 4 / Z3 / Clingo) & Web/DOM Security + UI Triage Wave.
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

from wave39_boundary_trace_formal_web import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    BOUNDARY_LANGUAGES,
    CLONE_ROOT,
    EVAL_PATH,
    FORMAL_LANGUAGES,
    LANG_FENCE,
    MAX_CTX_TOKENS,
    MAX_GOLD_CHARS,
    MAX_PROMPT_TOKENS,
    PERMISSIVE_LICENSES,
    TRACK_BOUNDARY,
    TRACK_FORMAL,
    TRACK_WEB,
    TRAIN_PATH,
    VERIFIER_BUGFIX_KIND,
    VERIFIER_EXEC_KIND,
    _fence_ticks,
    _make_negative_prediction,
    audit_sft_hygiene,
    detect_dafny_cheats,
    detect_lean_cheats,
    extract_code_block,
    extract_json_payload,
    norm_commit,
    norm_repo,
    scan_all_runs_repos_and_commits,
    semantic_json_equal,
    verify_wave39_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave39BoundaryTraceFormalWeb(unittest.TestCase):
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
        leftover = list(Path("/tmp").glob("wave39*"))
        self.assertEqual(
            leftover,
            [],
            f"Found leftover temporary wave39 files/dirs under /tmp: {leftover}",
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
        self.assertEqual(ov["cross_track_repo_overlap"], [])
        self.assertEqual(ov["external_eval_bench_overlap"], [])
        self.assertEqual(ov["external_all_runs_overlap"], [])
        self.assertEqual(ov["external_eval_commit_overlap"], [])
        self.assertEqual(ov["external_all_commit_overlap"], [])
        self.assertEqual(ov["alien_lang_bench_hits"], [])

        self.assertGreaterEqual(self.audit["repos"]["total_unique_count"], 36)
        self.assertEqual(self.audit["repos"]["bad_licenses"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_prompt_tokens"]), MAX_PROMPT_TOKENS)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)
        self.assertLessEqual(int(self.audit["limits"]["max_gold_chars"]), MAX_GOLD_CHARS)

    def test_balanced_track_and_language_coverage(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 160)
        self.assertLessEqual(len(self.train_rows), 185)
        self.assertGreaterEqual(len(self.eval_rows), 34)
        self.assertLessEqual(len(self.eval_rows), 42)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        # Track A: Boundary checkpoints across all 6 languages with 4..10 events + final
        tr_a = [r for r in self.train_rows if r["track"] == TRACK_BOUNDARY]
        ev_a = [r for r in self.eval_rows if r["track"] == TRACK_BOUNDARY]
        self.assertGreaterEqual(len(tr_a), 60)
        self.assertGreaterEqual(len(ev_a), 12)
        for lang in BOUNDARY_LANGUAGES:
            self.assertGreaterEqual(sum(1 for r in tr_a if r["language"] == lang), 8)
            self.assertGreaterEqual(sum(1 for r in ev_a if r["language"] == lang), 2)
        for r in tr_a + ev_a:
            self.assertEqual(r["verifier"]["kind"], VERIFIER_EXEC_KIND)
            exp = r["verifier"]["expectedOutput"]
            self.assertIsInstance(exp, dict)
            self.assertIn("events", exp)
            self.assertIn("final", exp)
            self.assertGreaterEqual(len(exp["events"]), 4)
            self.assertLessEqual(len(exp["events"]), 10)

        # Track B: Formal verification across all 4 engines (lean, dafny, smt2, clingo)
        tr_b = [r for r in self.train_rows if r["track"] == TRACK_FORMAL]
        ev_b = [r for r in self.eval_rows if r["track"] == TRACK_FORMAL]
        self.assertGreaterEqual(len(tr_b), 52)
        self.assertGreaterEqual(len(ev_b), 12)
        for lang in FORMAL_LANGUAGES:
            tr_l = [r for r in tr_b if r["language"] == lang]
            ev_l = [r for r in ev_b if r["language"] == lang]
            self.assertGreaterEqual(len(tr_l), 12, f"Too few Track B train rows for {lang}")
            self.assertGreaterEqual(len(ev_l), 3, f"Too few Track B eval rows for {lang}")
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_l})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_l})
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_l})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_l})

        # Track C: Web Security / WCAG A11y / Stateful JS UI
        tr_c = [r for r in self.train_rows if r["track"] == TRACK_WEB]
        ev_c = [r for r in self.eval_rows if r["track"] == TRACK_WEB]
        self.assertGreaterEqual(len(tr_c), 52)
        self.assertGreaterEqual(len(ev_c), 12)
        self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_c})
        self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_c})
        self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_c})
        self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_c})

    def test_permissive_oss_licenses_disjoint_repos_and_no_alien_langs(self) -> None:
        train_repos: set[str] = set()
        eval_repos: set[str] = set()
        repos_by_track: dict[str, set[str]] = defaultdict(set)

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

            repos_by_track[r["track"]].add(repo)
            if r["split"] == "train":
                train_repos.add(repo)
            else:
                eval_repos.add(repo)

        self.assertEqual(train_repos & eval_repos, set(), "Train/eval repo overlap detected")
        self.assertGreaterEqual(len(train_repos | eval_repos), 36)
        t_list = list(ALL_TRACKS)
        for i in range(len(t_list)):
            for j in range(i + 1, len(t_list)):
                self.assertEqual(
                    repos_by_track[t_list[i]] & repos_by_track[t_list[j]],
                    set(),
                    f"Cross-track repo overlap between {t_list[i]} and {t_list[j]}",
                )

    def test_live_zero_overlap_by_repo_and_commit_sha(self) -> None:
        eval_repos_ext, all_repos_ext, eval_commits_ext, all_commits_ext, stats = (
            scan_all_runs_repos_and_commits()
        )
        self.assertGreaterEqual(stats["jsonlFilesScanned"], 100)

        tr_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.train_rows}
        ev_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.eval_rows}
        all_repos = tr_repos | ev_repos

        tr_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in self.train_rows}
        ev_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in self.eval_rows}
        all_commits = tr_commits | ev_commits

        self.assertEqual(tr_repos & ev_repos, set())
        self.assertEqual(tr_commits & ev_commits, set())
        self.assertEqual(all_repos & eval_repos_ext, set())
        self.assertEqual(all_repos & all_repos_ext, set())
        self.assertEqual(all_commits & eval_commits_ext, set())
        self.assertEqual(all_commits & all_commits_ext, set())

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
            "language": "python",
            "track": TRACK_BOUNDARY,
            "verifier": {
                "kind": VERIFIER_EXEC_KIND,
                "language": "python",
                "expectedOutput": {"ok": True, "errors": 0, "count": 1},
                "float_tol": 1e-6,
            },
        }
        self.assertTrue(
            verify_wave39_prediction(
                synth_row, '```json\n{"ok": true, "errors": 0, "count": 1}\n```'
            )["passed"]
        )
        self.assertFalse(
            verify_wave39_prediction(
                synth_row, '```json\n{"ok": 1, "errors": false, "count": true}\n```'
            )["passed"]
        )

        # Nested triple-backtick fence extraction
        nested_src = "/* doc:\n```javascript\nconst x = 1;\n```\n*/\nmodule.exports = 42;"
        ticks = _fence_ticks(nested_src)
        self.assertEqual(ticks, "````")
        wrapped = f"{ticks}{LANG_FENCE['javascript']}\n{nested_src}\n{ticks}"
        ok, extracted, err = extract_code_block(wrapped, "javascript")
        self.assertTrue(ok, err)
        self.assertEqual(extracted, nested_src)

    def test_formal_anti_cheat_and_contract_preservation(self) -> None:
        # Unit checks on cheat detectors (including comment stripping)
        self.assertIsNotNone(detect_lean_cheats("theorem t : True := by sorry"))
        self.assertIsNotNone(detect_lean_cheats("axiom cheat : False"))
        self.assertIsNone(detect_lean_cheats("-- comment mentioning sorry and axiom\ntheorem t : True := trivial"))

        self.assertIsNotNone(detect_dafny_cheats("method M() { assume false; }"))
        self.assertIsNotNone(detect_dafny_cheats("method {:verify false} M() {}"))
        self.assertIsNotNone(detect_dafny_cheats("lemma {:axiom} L() ensures false"))
        self.assertIsNotNone(detect_dafny_cheats("method {:only} M() {}"))
        self.assertIsNone(detect_dafny_cheats("// assume false {:verify false}\nmethod M() {}"))

        # Live verifier cheat rejection on Lean 4 eval row
        lean_bf = next(
            r for r in self.eval_rows
            if r["language"] == "lean" and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
        )
        lean_bug_file = lean_bf["verifier"]["bug_file"]
        lean_src = lean_bf["verifier"]["workspace_files"][lean_bug_file]
        lean_sorry_pred = f"```lean\n{lean_src}\ntheorem __cheat : False := by sorry\n```"
        res_sorry = verify_wave39_prediction(lean_bf, lean_sorry_pred)
        self.assertFalse(res_sorry["passed"])
        self.assertTrue(res_sorry.get("cheat_detected"))

        # Live verifier contract preservation rejection on Lean 4 eval row
        lean_deleted_pred = "```lean\ntheorem unrelated : True := trivial\n```"
        res_contract = verify_wave39_prediction(lean_bf, lean_deleted_pred)
        self.assertFalse(res_contract["passed"])
        self.assertFalse(res_contract.get("contract_preserved", True))

        # Live verifier cheat rejection on Dafny 4 eval row
        dfy_bf = next(
            r for r in self.eval_rows
            if r["language"] == "dafny" and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
        )
        dfy_bug_file = dfy_bf["verifier"]["bug_file"]
        dfy_src = dfy_bf["verifier"]["workspace_files"][dfy_bug_file]
        for cheat_tok in ("assume false;", "{:verify false}", "{:only}"):
            pred = f"```dafny\n{dfy_src}\nmethod __C() {{ {cheat_tok} }}\n```"
            res_c = verify_wave39_prediction(dfy_bf, pred)
            self.assertFalse(res_c["passed"], f"Dafny cheat {cheat_tok} was not rejected!")
            self.assertTrue(res_c.get("cheat_detected"))

    def test_bugfix_dual_mode_json_patch_full_file_and_target_restriction(self) -> None:
        json_patch_row = next(
            r for r in self.eval_rows
            if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            and r["verifier"].get("repair_mode") == "json_patch"
            and len(r["verifier"]["workspace_files"]) >= 2
        )
        full_file_row = next(
            r for r in self.eval_rows
            if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            and r["verifier"].get("repair_mode") == "full_file"
            and len(r["verifier"]["workspace_files"]) >= 2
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
            gold_res = verify_wave39_prediction(row)
            self.assertTrue(gold_res["passed"], f"Gold failed on {row['id']}: {gold_res}")
            self.assertEqual(gold_res["score"], 1.0)

            # 2. Full-file fenced replacement passes
            ticks = _fence_ticks(clean_src)
            full_pred = f"{ticks}{LANG_FENCE[lang]}\n{clean_src}\n{ticks}"
            full_res = verify_wave39_prediction(row, full_pred)
            self.assertTrue(full_res["passed"], f"Full-file replacement failed on {row['id']}: {full_res}")

            # 3. JSON {"edits": [...]} patch targeting bug_file passes
            patch_pred = json.dumps(
                {"edits": [{"file": bug_file, "old": buggy_src, "new": clean_src}]}
            )
            patch_res = verify_wave39_prediction(row, f"```json\n{patch_pred}\n```")
            self.assertTrue(patch_res["passed"], f"JSON edits patch failed on {row['id']}: {patch_res}")

            # 4. Buggy full-file replacement rejected
            ticks_b = _fence_ticks(buggy_src)
            bug_pred = f"{ticks_b}{LANG_FENCE[lang]}\n{buggy_src}\n{ticks_b}"
            bug_res = verify_wave39_prediction(row, bug_pred)
            self.assertFalse(bug_res["passed"], f"Buggy full-file passed on {row['id']}")

            # 5. Forbidden edit target strictly rejected
            other_file = next(k for k in ver["workspace_files"] if k != bug_file)
            forbid_patch = json.dumps(
                {"edits": [{"file": other_file, "old": "a", "new": "b"}]}
            )
            forbid_res = verify_wave39_prediction(row, f"```json\n{forbid_patch}\n```")
            self.assertFalse(forbid_res["passed"], f"Forbidden target edit accepted on {row['id']}")
            self.assertIn("Forbidden edit target", forbid_res["error"])

    def test_live_exec_and_bugfix_every_track_and_engine_in_eval(self) -> None:
        # Track A: every boundary language in eval
        for lang in BOUNDARY_LANGUAGES:
            row = next(
                r for r in self.eval_rows
                if r["track"] == TRACK_BOUNDARY and r["language"] == lang
            )
            g = verify_wave39_prediction(row)
            self.assertTrue(g["passed"], f"Track A gold failed for {lang} ({row['id']}): {g}")
            n = verify_wave39_prediction(row, _make_negative_prediction(row))
            self.assertFalse(n["passed"], f"Track A neg leaked for {lang} ({row['id']})")

        # Track B: every formal engine (lean, dafny, smt2, clingo) — both exec and bugfix
        for lang in FORMAL_LANGUAGES:
            for kind in (VERIFIER_EXEC_KIND, VERIFIER_BUGFIX_KIND):
                row = next(
                    r for r in self.eval_rows
                    if r["track"] == TRACK_FORMAL
                    and r["language"] == lang
                    and r["verifier"]["kind"] == kind
                )
                g = verify_wave39_prediction(row)
                self.assertTrue(g["passed"], f"Track B gold failed for {lang}/{kind} ({row['id']}): {g}")
                n = verify_wave39_prediction(row, _make_negative_prediction(row))
                self.assertFalse(n["passed"], f"Track B neg leaked for {lang}/{kind} ({row['id']})")

        # Track C: both exec and bugfix
        for kind in (VERIFIER_EXEC_KIND, VERIFIER_BUGFIX_KIND):
            row = next(
                r for r in self.eval_rows
                if r["track"] == TRACK_WEB and r["verifier"]["kind"] == kind
            )
            g = verify_wave39_prediction(row)
            self.assertTrue(g["passed"], f"Track C gold failed for {kind} ({row['id']}): {g}")
            n = verify_wave39_prediction(row, _make_negative_prediction(row))
            self.assertFalse(n["passed"], f"Track C neg leaked for {kind} ({row['id']})")


if __name__ == "__main__":
    unittest.main()
