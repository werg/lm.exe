#!/usr/bin/env python3
"""Unit and live native-verification tests for Wave 34:
Real-OSS Network Protocols, Concurrency/Actor Systems & Security/Sanitizer Audit Wave.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from wave34_systems_protocols_security import (  # noqa: E402
    ALL_LANGUAGES,
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    CLONE_ROOT,
    EVAL_PATH,
    LANG_FENCE,
    MAX_CTX_TOKENS,
    MAX_GOLD_CHARS,
    MAX_PROMPT_TOKENS,
    PERMISSIVE_LICENSES,
    TRACK_A_NAME,
    TRACK_B_NAME,
    TRACK_C_NAME,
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
    verify_wave34_prediction,
)

TRACK_EXPECTED_LANGUAGES: dict[str, tuple[str, ...]] = {
    TRACK_A_NAME: ("go", "rust", "c", "python", "typescript", "erlang"),
    TRACK_B_NAME: ("go", "erlang", "rust", "python", "cpp"),
    TRACK_C_NAME: ("typescript", "python", "go", "rust", "php", "ruby"),
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave34SystemsProtocolsSecurity(unittest.TestCase):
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
        leftover = [
            p for p in Path("/tmp").glob("wave34*")
            if p.name != "wave34_gocache"
        ]
        self.assertEqual(
            leftover,
            [],
            f"Found leftover temporary wave34 files/dirs under /tmp: {leftover}",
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
        self.assertEqual(ov["external_eval_bench_overlap"], [])
        self.assertEqual(ov["external_all_runs_overlap"], [])
        self.assertEqual(ov["external_eval_commit_overlap"], [])
        self.assertEqual(ov["external_all_commit_overlap"], [])
        self.assertEqual(ov["alien_lang_bench_hits"], [])

        self.assertGreaterEqual(self.audit["repos"]["total_unique_count"], 30)
        self.assertEqual(self.audit["repos"]["bad_licenses"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_prompt_tokens"]), MAX_PROMPT_TOKENS)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)
        self.assertLessEqual(int(self.audit["limits"]["max_gold_chars"]), MAX_GOLD_CHARS)

    def test_balanced_three_tracks_and_languages(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 160)
        self.assertLessEqual(len(self.train_rows), 185)
        self.assertEqual(len(self.eval_rows), 36)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        for track in ALL_TRACKS:
            tr_t = [r for r in self.train_rows if r["track"] == track]
            ev_t = [r for r in self.eval_rows if r["track"] == track]
            self.assertGreaterEqual(len(tr_t), 50, f"Too few train rows for {track}: {len(tr_t)}")
            self.assertEqual(len(ev_t), 12, f"Expected 12 eval rows for {track}, got {len(ev_t)}")

            for lang in TRACK_EXPECTED_LANGUAGES[track]:
                tr_tl = [r for r in tr_t if r["language"] == lang]
                ev_tl = [r for r in ev_t if r["language"] == lang]
                self.assertGreaterEqual(len(tr_tl), 9, f"Too few train rows for {track}/{lang}")
                self.assertGreaterEqual(len(ev_tl), 2, f"Too few eval rows for {track}/{lang}")
                self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_tl})
                self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_tl})
                self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_tl})
                self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_tl})

        present_langs = {r["language"] for r in self.all_rows}
        self.assertEqual(present_langs, set(ALL_LANGUAGES))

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
            for bad in BANNED_ALIEN_LANGS:
                self.assertNotIn(bad, repo)

            repos_by_track[r["track"]].add(repo)
            if r["split"] == "train":
                train_repos.add(repo)
            else:
                eval_repos.add(repo)

        self.assertEqual(train_repos & eval_repos, set(), "Train/eval repo overlap detected")
        self.assertGreaterEqual(len(train_repos | eval_repos), 30)
        # Verify cross-track repo disjointness too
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

        w34_tr_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.train_rows}
        w34_ev_repos = {norm_repo(r["metadata"]["oss_repo"]) for r in self.eval_rows}
        w34_all_repos = w34_tr_repos | w34_ev_repos

        w34_tr_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in self.train_rows}
        w34_ev_commits = {norm_commit(r["metadata"]["oss_commit"]) for r in self.eval_rows}
        w34_all_commits = w34_tr_commits | w34_ev_commits

        self.assertEqual(w34_tr_repos & w34_ev_repos, set())
        self.assertEqual(w34_tr_commits & w34_ev_commits, set())
        self.assertEqual(w34_all_repos & eval_repos_ext, set())
        self.assertEqual(w34_all_repos & all_repos_ext, set())
        self.assertEqual(w34_all_commits & eval_commits_ext, set())
        self.assertEqual(w34_all_commits & all_commits_ext, set())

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
            "track": TRACK_A_NAME,
            "verifier": {
                "kind": VERIFIER_EXEC_KIND,
                "language": "python",
                "expectedOutput": {"ok": True, "errors": 0, "count": 1},
                "float_tol": 1e-6,
            },
        }
        self.assertTrue(
            verify_wave34_prediction(
                synth_row, '```json\n{"ok": true, "errors": 0, "count": 1}\n```'
            )["passed"]
        )
        self.assertFalse(
            verify_wave34_prediction(
                synth_row, '```json\n{"ok": 1, "errors": false, "count": true}\n```'
            )["passed"]
        )

        # Nested triple-backtick fence extraction
        nested_src = "/* example:\n```c\nint x = 1;\n```\n*/\nint f(void) { return 42; }"
        ticks = _fence_ticks(nested_src)
        self.assertEqual(ticks, "````")
        wrapped = f"{ticks}{LANG_FENCE['c']}\n{nested_src}\n{ticks}"
        ok, extracted, err = extract_code_block(wrapped, "c")
        self.assertTrue(ok, err)
        self.assertEqual(extracted, nested_src)

    def test_bugfix_dual_mode_json_patch_full_file_and_target_restriction(self) -> None:
        # Pick one json_patch bugfix row and one full_file bugfix row (or any 2 languages)
        json_patch_row = next(
            r
            for r in self.eval_rows
            if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            and r["verifier"].get("repair_mode") == "json_patch"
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
                for r in self.eval_rows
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

            # Reconstruct clean_src from gold (works for both json_patch and full_file gold)
            ok_j, payload, _ = extract_json_payload(gold_text)
            if ok_j and isinstance(payload, dict) and "edits" in payload:
                clean_src = buggy_src
                for ed in payload["edits"]:
                    clean_src = clean_src.replace(ed["old"], ed["new"], 1)
            else:
                ok_c, clean_src, err_c = extract_code_block(gold_text, lang)
                self.assertTrue(ok_c, f"Could not extract full-file gold on {row['id']}: {err_c}")

            # 1. Gold prediction passes
            gold_res = verify_wave34_prediction(row)
            self.assertTrue(gold_res["passed"], f"Gold failed on {row['id']}: {gold_res}")
            self.assertEqual(gold_res["score"], 1.0)

            # 2. Full-file fenced replacement of bug_file passes!
            ticks = _fence_ticks(clean_src)
            full_pred = f"{ticks}{LANG_FENCE[lang]}\n{clean_src}\n{ticks}"
            full_res = verify_wave34_prediction(row, full_pred)
            self.assertTrue(full_res["passed"], f"Full-file replacement failed on {row['id']}: {full_res}")
            self.assertEqual(full_res["score"], 1.0)

            # 3. JSON {"edits": [...]} patch targeting bug_file also passes!
            patch_pred = json.dumps(
                {"edits": [{"file": bug_file, "old": buggy_src, "new": clean_src}]}
            )
            patch_res = verify_wave34_prediction(row, f"```json\n{patch_pred}\n```")
            self.assertTrue(patch_res["passed"], f"JSON edits patch failed on {row['id']}: {patch_res}")
            self.assertEqual(patch_res["score"], 1.0)

            # 4. Buggy full-file replacement is rejected
            ticks_b = _fence_ticks(buggy_src)
            bug_pred = f"{ticks_b}{LANG_FENCE[lang]}\n{buggy_src}\n{ticks_b}"
            bug_res = verify_wave34_prediction(row, bug_pred)
            self.assertFalse(bug_res["passed"], f"Buggy full-file passed on {row['id']}")

            # 5. Forbidden edit target (non-bug_file driver/helper) is strictly rejected!
            other_file = next(k for k in ver["workspace_files"] if k != bug_file)
            forbid_patch = json.dumps(
                {"edits": [{"file": other_file, "old": "a", "new": "b"}]}
            )
            forbid_res = verify_wave34_prediction(row, f"```json\n{forbid_patch}\n```")
            self.assertFalse(forbid_res["passed"], f"Forbidden target edit accepted on {row['id']}")
            self.assertIn("Forbidden edit target", forbid_res["error"])

    def test_live_exec_and_bugfix_all_tracks_and_all_9_languages(self) -> None:
        # Exercise every (track, language) combination in eval for BOTH exec_json and native_bugfix!
        pairs = [
            (track, lang)
            for track in ALL_TRACKS
            for lang in TRACK_EXPECTED_LANGUAGES[track]
        ]
        for track, lang in pairs:
            exec_row = next(
                r
                for r in self.eval_rows
                if r["track"] == track
                and r["language"] == lang
                and r["verifier"]["kind"] == VERIFIER_EXEC_KIND
            )
            g_exec = verify_wave34_prediction(exec_row)
            self.assertTrue(g_exec["passed"], f"Exec gold failed for {track}/{lang} ({exec_row['id']}): {g_exec}")
            self.assertEqual(g_exec["score"], 1.0)

            n_exec = verify_wave34_prediction(exec_row, _make_negative_prediction(exec_row))
            self.assertFalse(n_exec["passed"], f"Exec negative passed for {exec_row['id']}")
            self.assertEqual(n_exec["score"], 0.0)

            bf_row = next(
                r
                for r in self.eval_rows
                if r["track"] == track
                and r["language"] == lang
                and r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            )
            g_bf = verify_wave34_prediction(bf_row)
            self.assertTrue(g_bf["passed"], f"Bugfix gold failed for {track}/{lang} ({bf_row['id']}): {g_bf}")
            self.assertEqual(g_bf["score"], 1.0)

            n_bf = verify_wave34_prediction(bf_row, _make_negative_prediction(bf_row))
            self.assertFalse(n_bf["passed"], f"Bugfix negative passed for {bf_row['id']}")
            self.assertEqual(n_bf["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
