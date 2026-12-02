#!/usr/bin/env python3
"""Unit and live native-verification tests for Wave 40:
Real-OSS Capture v2 Multi-Effect, Chaos Counterfactuals & Hard Bottleneck Paradigms.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for p in (TOOLS_DIR, TRAINING_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from wave40_v2_effects_chaos_hard import (  # noqa: E402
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
    TRACK_A,
    TRACK_A_LANGUAGES,
    TRACK_B,
    TRACK_B_LANGUAGES,
    TRAIN_PATH,
    VERIFIER_BUGFIX_KIND,
    VERIFIER_EXEC_KIND,
    VERIFIER_V2_CAPTURE_KIND,
    _fence_ticks,
    _make_negative_prediction,
    audit_native_traces,
    audit_sft_hygiene,
    build_track_a_pair_rows,
    compute_world_delta,
    extract_code_block,
    extract_json_payload,
    grade_v2_episode,
    make_track_a_axis_negatives,
    norm_commit,
    norm_repo,
    reconstruct_world_from_delta,
    scan_all_runs_repos_and_commits,
    semantic_json_equal,
    verify_wave40_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave40V2EffectsChaosHard(unittest.TestCase):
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
        leftover = list(Path("/tmp").glob("wave40*"))
        self.assertEqual(
            leftover,
            [],
            f"Found leftover temporary wave40 files/dirs under /tmp: {leftover}",
        )

    def test_audit_passed_zero_leaks_and_tml_v0_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json did not pass: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"], "audit.json must report zero_leaks=true")
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["boilerplate_stubs"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])

        nt = self.audit["native_traces"]
        self.assertTrue(nt["passed"], f"native_traces audit failed: {nt}")
        self.assertEqual(nt["coverage_rate"], 1.0)
        self.assertEqual(nt["covered_rows"], len(self.all_rows))
        self.assertEqual(nt["boilerplate_stubs"], 0)
        self.assertEqual(nt["trace_leak_rows"], 0)

        sc = self.audit["capture_v2_self_check"]
        self.assertTrue(sc["passed"], f"capture_v2_self_check failed: {sc}")

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected"], len(self.all_rows))
        self.assertEqual(ver["negative_leaks"], [])

        ax = ver["track_a_single_axis_negatives"]
        self.assertEqual(ax["cli_only_rejection_rate"], 1.0)
        self.assertEqual(ax["effects_only_rejection_rate"], 1.0)
        self.assertEqual(ax["world_only_rejection_rate"], 1.0)
        self.assertEqual(ax["leaks"]["cli_only"], [])
        self.assertEqual(ax["leaks"]["effects_only"], [])
        self.assertEqual(ax["leaks"]["world_only"], [])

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

    def test_balanced_track_language_and_pair_coverage(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 120)
        self.assertLessEqual(len(self.train_rows), 160)
        self.assertGreaterEqual(len(self.eval_rows), 30)
        self.assertLessEqual(len(self.eval_rows), 36)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        # Track A: Capture v2 happy + chaos pairs across all 7 languages
        tr_a = [r for r in self.train_rows if r["track"] == TRACK_A]
        ev_a = [r for r in self.eval_rows if r["track"] == TRACK_A]
        self.assertGreaterEqual(len(tr_a), 56)
        self.assertGreaterEqual(len(ev_a), 14)

        for lang in TRACK_A_LANGUAGES:
            self.assertGreaterEqual(sum(1 for r in tr_a if r["language"] == lang), 8)
            self.assertGreaterEqual(sum(1 for r in ev_a if r["language"] == lang), 2)

        pairs_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in tr_a + ev_a:
            self.assertEqual(r["verifier"]["kind"], VERIFIER_V2_CAPTURE_KIND)
            pid = r["metadata"].get("pair_id")
            self.assertTrue(pid, f"Missing pair_id on Track A row {r['id']}")
            pairs_by_id[pid].append(r)

        self.assertGreaterEqual(len(pairs_by_id), 35)
        for pid, members in pairs_by_id.items():
            self.assertEqual(len(members), 2, f"Pair {pid} must have exactly 2 rows")
            variants = {m["metadata"].get("variant") for m in members}
            splits = {m["split"] for m in members}
            self.assertEqual(variants, {"happy", "chaos"}, f"Pair {pid} bad variants: {variants}")
            self.assertEqual(len(splits), 1, f"Pair {pid} splits across train/eval: {splits}")

        # Track B: Hard bottleneck paradigms across all 7 languages
        tr_b = [r for r in self.train_rows if r["track"] == TRACK_B]
        ev_b = [r for r in self.eval_rows if r["track"] == TRACK_B]
        self.assertGreaterEqual(len(tr_b), 56)
        self.assertGreaterEqual(len(ev_b), 16)

        for lang in TRACK_B_LANGUAGES:
            tr_l = [r for r in tr_b if r["language"] == lang]
            ev_l = [r for r in ev_b if r["language"] == lang]
            self.assertGreaterEqual(len(tr_l), 8, f"Too few Track B train rows for {lang}")
            self.assertGreaterEqual(len(ev_l), 2, f"Too few Track B eval rows for {lang}")
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in tr_l})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in tr_l})
            self.assertIn(VERIFIER_EXEC_KIND, {r["verifier"]["kind"] for r in ev_l})
            self.assertIn(VERIFIER_BUGFIX_KIND, {r["verifier"]["kind"] for r in ev_l})

    def test_permissive_oss_licenses_disjoint_repos_and_no_alien_langs(self) -> None:
        train_repos: set[str] = set()
        eval_repos: set[str] = set()
        repos_by_track: dict[str, set[str]] = defaultdict(set)

        for r in self.all_rows:
            meta = r["metadata"]
            repo = norm_repo(meta.get("oss_repo"))
            lic = str(meta.get("oss_license") or "")
            sha = norm_commit(meta.get("oss_commit"))
            url = str(meta.get("oss_url") or "")
            self.assertTrue(repo, f"Missing oss_repo on {r['id']}")
            self.assertTrue(url.startswith("https://github.com/"), f"Bad oss_url on {r['id']}: {url}")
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

    def test_always_on_native_traces_and_sft_hygiene(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)
        self.assertEqual(hyg["bad_format_rows"], [])

        nt = audit_native_traces(self.all_rows)
        self.assertTrue(nt["passed"], f"Native trace audit failed: {nt}")
        self.assertEqual(nt["coverage_rate"], 1.0)
        self.assertEqual(nt["boilerplate_stubs"], 0)
        self.assertEqual(nt["trace_leak_rows"], 0)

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

            tr = str(r.get("mechanistic_trace") or "").strip()
            self.assertGreaterEqual(len(tr), 20, f"Empty/short mechanistic_trace on {r['id']}")
            self.assertGreater(int(r["metadata"].get("native_trace_events") or 0), 0)

    def test_symlink_deletion_world_delta_round_trip(self) -> None:
        """Point 4A: deleting a symlink must round-trip cleanly via deletedSymlinks AND null tombstones."""
        init_world = {
            "files": {"target.txt": "hello\n"},
            "posixFs": {
                "modes": {"target.txt": "0644"},
                "symlinks": {"current.lnk": "target.txt", "keep.lnk": "target.txt"},
            },
        }
        final_world = {
            "files": {"target.txt": "hello\n"},
            "posixFs": {
                "modes": {"target.txt": "0644"},
                "symlinks": {"keep.lnk": "target.txt", "new.lnk": "target.txt"},
            },
        }
        delta = compute_world_delta(init_world, final_world)
        self.assertIn("posixFs", delta)
        self.assertEqual(delta["posixFs"].get("deletedSymlinks"), ["current.lnk"])
        self.assertEqual(delta["posixFs"].get("symlinks"), {"new.lnk": "target.txt"})

        reconstructed = reconstruct_world_from_delta(init_world, delta)
        self.assertEqual(
            reconstructed["posixFs"]["symlinks"],
            final_world["posixFs"]["symlinks"],
        )
        self.assertNotIn("current.lnk", reconstructed["posixFs"]["symlinks"])

        # Also verify null-tombstone form in posixFs.symlinks works identically
        tombstone_delta = {
            "posixFs": {
                "symlinks": {"current.lnk": None, "new.lnk": "target.txt"},
            }
        }
        reconstructed_tomb = reconstruct_world_from_delta(init_world, tombstone_delta)
        self.assertEqual(
            reconstructed_tomb["posixFs"]["symlinks"],
            final_world["posixFs"]["symlinks"],
        )

        # Verify end-to-end grading via grade_v2_episode
        ep = {
            "final_world": final_world,
            "recorded_effects": [],
            "expected_cli": {"exitCode": 0, "stdout": "ok\n", "stderr": ""},
        }
        g_ok = grade_v2_episode(
            ep,
            actual_effects=[],
            actual_world=reconstructed,
            actual_cli={"exitCode": 0, "stdout": "ok\n", "stderr": ""},
        )
        self.assertTrue(g_ok["passed"], f"Symlink deletion round-trip failed grade_v2_episode: {g_ok}")

        # Omitting deletedSymlinks leaves stale symlink behind -> must FAIL grade_v2_episode
        stale_reconstructed = reconstruct_world_from_delta(
            init_world, {"posixFs": {"symlinks": {"new.lnk": "target.txt"}}}
        )
        g_bad = grade_v2_episode(
            ep,
            actual_effects=[],
            actual_world=stale_reconstructed,
            actual_cli={"exitCode": 0, "stdout": "ok\n", "stderr": ""},
        )
        self.assertFalse(g_bad["passed"], "Stale undeleted symlink must fail grade_v2_episode")

    def test_binary_world_delta_omits_in_head_sha256_and_grades_bytes(self) -> None:
        """Point 3B: single-turn Track A worldDelta.binaryFs uses byteLength/hex, never in-head sha256."""
        raw_bytes = b"\x57\x34\x30\x04\xde\xad\xbe\xef"
        init_world = {"files": {}, "binaryFs": {}}
        final_world = {
            "files": {},
            "binaryFs": {
                "out.bin": {
                    "byteLength": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "hex": raw_bytes.hex(),
                }
            },
        }
        delta = compute_world_delta(init_world, final_world)
        entry = delta["binaryFs"]["out.bin"]
        self.assertNotIn("sha256", entry, "Single-turn worldDelta.binaryFs must not require in-head sha256")
        self.assertEqual(entry["byteLength"], len(raw_bytes))
        self.assertEqual(entry["hex"], raw_bytes.hex())

        reconstructed = reconstruct_world_from_delta(init_world, delta)
        self.assertEqual(
            reconstructed["binaryFs"]["out.bin"]["sha256"],
            hashlib.sha256(raw_bytes).hexdigest(),
        )

        # Also check all real Track A dataset rows never require sha256 inside worldDelta.binaryFs
        binary_rows_checked = 0
        for r in self.all_rows:
            if r["track"] != TRACK_A:
                continue
            exp_wd = r["verifier"].get("expected_world_delta") or {}
            bfs = exp_wd.get("binaryFs")
            if isinstance(bfs, dict) and bfs:
                binary_rows_checked += 1
                for fname, meta in bfs.items():
                    if isinstance(meta, dict):
                        self.assertNotIn(
                            "sha256",
                            meta,
                            f"Row {r['id']} file {fname} unexpectedly requires in-head sha256!",
                        )
                        self.assertIn("byteLength", meta)
                        self.assertIn("hex", meta)
        self.assertGreaterEqual(binary_rows_checked, 6)

    def test_clean_chaos_recovery_pair_allowed_when_effects_diverge(self) -> None:
        """Point 3A: clean retry recovery (same CLI + world, diverged effects) MUST be accepted."""
        # A tiny stdlib script exercising HTTP 503 retry recovering to identical final output & world!
        retry_py = (
            "import json, os, urllib.request, urllib.error\n"
            "def fetch_once(url):\n"
            "    try:\n"
            "        with urllib.request.urlopen(url, timeout=5) as r:\n"
            "            return r.status, r.read().decode()\n"
            "    except urllib.error.HTTPError as e:\n"
            "        return e.code, ''\n"
            "def main():\n"
            "    base = os.environ['API_BASE_URL'].rstrip('/')\n"
            "    for _ in range(3):\n"
            "        st, body = fetch_once(base + '/v1/item')\n"
            "        if st == 200:\n"
            "            with open('item.json', 'w') as f:\n"
            "                f.write(body)\n"
            "            print(body.strip())\n"
            "            return\n"
            "    raise SystemExit(1)\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        rows = build_track_a_pair_rows(
            pair_id="unit-clean-recovery",
            split="train",
            language="python",
            repo="unit/recovery-check",
            repo_meta={
                "oss_repo": "unit/recovery-check",
                "oss_url": "https://github.com/unit/recovery-check",
                "oss_commit": "0123456789abcdef",
                "oss_license": "MIT",
            },
            title="Clean HTTP 503 retry recovery to identical CLI and world",
            files={"app.py": retry_py},
            cmd=["python3", "app.py"],
            http_routes=[{"method": "GET", "path": "/v1/item", "status": 200, "body": {"ok": True}}],
            faults=[{"kind": "http_status_override", "url_pattern": "/v1/item", "status": 503, "at_call_index": 0}],
            effect_tags=["http.request", "chaos.http_503"],
            fake_epoch_ms=1_710_000_000_000,
            rng_seed="unit-clean-recovery",
        )
        self.assertEqual(len(rows), 2)
        happy, chaos = rows[0], rows[1]
        h_cap = happy["verifier"]["expected_capture"]
        c_cap = chaos["verifier"]["expected_capture"]
        self.assertEqual(h_cap["expected_cli"], c_cap["expected_cli"])
        self.assertEqual(happy["verifier"]["expected_world_delta"], chaos["verifier"]["expected_world_delta"])
        self.assertNotEqual(h_cap["recorded_effects"], c_cap["recorded_effects"])

    def test_track_a_independent_three_axis_negatives_live(self) -> None:
        """Point 4B: CLI-only, effects-only, and worldDelta-only negatives must EACH fail independently."""
        for lang in TRACK_A_LANGUAGES:
            row = next(
                r for r in self.eval_rows
                if r["track"] == TRACK_A and r["language"] == lang
            )
            g = verify_wave40_prediction(row)
            self.assertTrue(g["passed"], f"Track A gold failed for {lang} ({row['id']}): {g}")

            negs = make_track_a_axis_negatives(row)
            self.assertEqual(set(negs.keys()), {"cli_only", "effects_only", "world_only"})
            for axis, pred in negs.items():
                res = verify_wave40_prediction(row, pred)
                self.assertFalse(
                    res["passed"],
                    f"Track A {axis} negative leaked on {lang} ({row['id']}): {res}",
                )

    def test_bugfix_dual_mode_json_patch_full_file_and_forbidden_target(self) -> None:
        json_patch_row = next(
            r for r in self.eval_rows
            if r["verifier"]["kind"] == VERIFIER_BUGFIX_KIND
            and r["verifier"].get("repair_mode") == "json_patch"
            and len(r["verifier"]["workspace_files"]) >= 2
        )
        full_file_row = next(
            r for r in self.train_rows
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

            payload, err_j = extract_json_payload(gold_text)
            if err_j is None and isinstance(payload, dict) and "edits" in payload:
                clean_src = buggy_src
                for ed in payload["edits"]:
                    clean_src = clean_src.replace(ed["old"], ed["new"], 1)
            else:
                clean_src, err_c = extract_code_block(gold_text, lang)
                self.assertIsNotNone(clean_src, f"Could not extract full-file gold on {row['id']}: {err_c}")

            # 1. Gold passes
            gold_res = verify_wave40_prediction(row)
            self.assertTrue(gold_res["passed"], f"Gold failed on {row['id']}: {gold_res}")

            # 2. Full-file fenced replacement passes
            ticks = _fence_ticks(clean_src)
            full_pred = f"{ticks}{LANG_FENCE[lang]}\n{clean_src}\n{ticks}"
            full_res = verify_wave40_prediction(row, full_pred)
            self.assertTrue(full_res["passed"], f"Full-file replacement failed on {row['id']}: {full_res}")

            # 3. JSON {"edits": [...]} patch passes
            patch_pred = json.dumps(
                {"edits": [{"file": bug_file, "old": buggy_src, "new": clean_src}]}
            )
            patch_res = verify_wave40_prediction(row, f"```json\n{patch_pred}\n```")
            self.assertTrue(patch_res["passed"], f"JSON edits patch failed on {row['id']}: {patch_res}")

            # 4. Buggy full-file rejected
            ticks_b = _fence_ticks(buggy_src)
            bug_pred = f"{ticks_b}{LANG_FENCE[lang]}\n{buggy_src}\n{ticks_b}"
            bug_res = verify_wave40_prediction(row, bug_pred)
            self.assertFalse(bug_res["passed"], f"Buggy full-file passed on {row['id']}")

            # 5. Forbidden edit target strictly rejected
            other_file = next(k for k in ver["workspace_files"] if k != bug_file)
            forbid_patch = json.dumps(
                {"edits": [{"file": other_file, "old": "a", "new": "b"}]}
            )
            forbid_res = verify_wave40_prediction(row, f"```json\n{forbid_patch}\n```")
            self.assertFalse(forbid_res["passed"], f"Forbidden target edit accepted on {row['id']}")
            self.assertIn("forbidden file", forbid_res["error"].lower())

    def test_live_track_b_exec_and_bugfix_every_language_in_eval(self) -> None:
        for lang in TRACK_B_LANGUAGES:
            for kind in (VERIFIER_EXEC_KIND, VERIFIER_BUGFIX_KIND):
                row = next(
                    r for r in self.eval_rows
                    if r["track"] == TRACK_B
                    and r["language"] == lang
                    and r["verifier"]["kind"] == kind
                )
                g = verify_wave40_prediction(row)
                self.assertTrue(g["passed"], f"Track B gold failed for {lang}/{kind} ({row['id']}): {g}")
                n = verify_wave40_prediction(row, _make_negative_prediction(row))
                self.assertFalse(n["passed"], f"Track B neg leaked for {lang}/{kind} ({row['id']})")

    def test_strict_json_bool_vs_int_and_nan_rejection(self) -> None:
        self.assertTrue(semantic_json_equal({"a": 1, "b": True}, {"a": 1, "b": True}))
        self.assertFalse(semantic_json_equal({"a": True}, {"a": 1}))
        self.assertFalse(semantic_json_equal({"a": 0}, {"a": False}))
        self.assertFalse(semantic_json_equal(float("nan"), float("nan")))
        obj_nan, err_nan = extract_json_payload('```json\n{"x": NaN}\n```')
        self.assertIsNone(obj_nan)
        self.assertIsNotNone(err_nan)


if __name__ == "__main__":
    unittest.main()
