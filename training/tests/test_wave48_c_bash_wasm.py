#!/usr/bin/env python3
"""Unit, zero-leakage, OPSD hint quality, and live-Bridge verification tests for
Wave 48: Real-OSS C / Bash / WASM Bridge + OPSD Dataset.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.runner import Bridge  # noqa: E402
from tinker_js.stage17b_unified_rl import _is_clean_replay_row, row_pair_key  # noqa: E402
from wave48_common import (  # noqa: E402
    AUDIT_PATH,
    CLONE_ROOT,
    EVAL_PATH,
    LANGUAGES,
    MAX_CTX_TOKENS,
    MAX_PROMPT_TOKENS_BUDGET,
    PERMISSIVE_LICENSES,
    TRAIN_PATH,
    WASM_BUILD_ROOT,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    verify_pair_divergence,
    verify_row_live_bridge,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


class TestWave48CBashWasm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = [*cls.train_rows, *cls.eval_rows]

    def test_self_contained_no_temp_artifacts(self) -> None:
        self.assertFalse(CLONE_ROOT.exists(), f"Temporary clone dir {CLONE_ROOT} must be cleaned up")
        self.assertFalse(WASM_BUILD_ROOT.exists(), f"Temporary build dir {WASM_BUILD_ROOT} must be cleaned up")

    def test_audit_passed_and_budgets_met(self) -> None:
        self.assertTrue(self.audit.get("passed"), f"audit.json did not pass: {self.audit}")
        self.assertTrue(self.audit.get("zero_leaks"), "audit.json must report zero_leaks=true")
        self.assertTrue(self.audit.get("coverage_ok"), "audit.json coverage_ok must be true")

        dry = self.audit.get("tml_v0_dry_run") or {}
        self.assertTrue(dry.get("passed"), f"TmlV0Renderer dry-run failed: {dry}")
        self.assertLessEqual(int(dry.get("max_prompt_tokens", 999999)), MAX_PROMPT_TOKENS_BUDGET)
        self.assertLessEqual(int(dry.get("max_total_tokens", 999999)), MAX_CTX_TOKENS)

        b_tr = (self.audit.get("bridge_live_verification") or {}).get("train") or {}
        b_ev = (self.audit.get("bridge_live_verification") or {}).get("eval") or {}
        self.assertTrue(b_tr.get("passed"), f"train Bridge verification failed: {b_tr}")
        self.assertTrue(b_ev.get("passed"), f"eval Bridge verification failed: {b_ev}")
        self.assertEqual(b_tr.get("gold_passed"), len(self.train_rows))
        self.assertEqual(b_tr.get("neg_outcome_rejected"), len(self.train_rows))
        self.assertEqual(b_tr.get("neg_sideeffect_rejected"), len(self.train_rows))
        self.assertEqual(b_ev.get("gold_passed"), len(self.eval_rows))
        self.assertEqual(b_ev.get("neg_outcome_rejected"), len(self.eval_rows))
        self.assertEqual(b_ev.get("neg_sideeffect_rejected"), len(self.eval_rows))

    def test_balanced_three_track_coverage_and_permissive_oss(self) -> None:
        self.assertEqual(len(self.all_rows), 90)
        self.assertEqual(len(self.train_rows), 72)
        self.assertEqual(len(self.eval_rows), 18)

        tr_lang = Counter(r["language"] for r in self.train_rows)
        ev_lang = Counter(r["language"] for r in self.eval_rows)
        tr_repos_by_lang: dict[str, set[str]] = defaultdict(set)
        ev_repos_by_lang: dict[str, set[str]] = defaultdict(set)
        all_repos: set[str] = set()
        wasm_formats: Counter[str] = Counter()

        forbidden_repos = {
            "cesanta/frozen",
            "zserge/partcl",
            "tidwall/json.c",
            "kward/shunit2",
            "pforret/bashew",
            "ralish/bash-script-template",
            "jibsen/tinf",
            "jwerle/b64.c",
            "h2non/semver.c",
        }

        for r in self.all_rows:
            meta = r.get("metadata") or {}
            repo = str(meta.get("oss_repo") or "")
            lic = str(meta.get("oss_license") or "")
            sha = str(meta.get("oss_commit") or "")
            self.assertTrue(repo, f"Missing oss_repo on {r['id']}")
            self.assertNotIn(repo.lower(), forbidden_repos, f"Forbidden eval repo used: {repo}")
            self.assertIn(lic, PERMISSIVE_LICENSES, f"Non-permissive license {lic} on {r['id']} ({repo})")
            self.assertGreaterEqual(len(sha), 7, f"Missing oss_commit on {r['id']}")
            self.assertTrue(meta.get("realOss"), f"realOss must be True on {r['id']}")
            self.assertTrue(meta.get("hasRealSideEffects"), f"hasRealSideEffects must be True on {r['id']}")
            self.assertIsInstance(r.get("task"), dict, f"Bridge row missing task dict: {r['id']}")
            self.assertIsInstance(r.get("messages"), list, f"Bridge row missing messages list: {r['id']}")
            all_repos.add(repo.lower())
            if r["split"] == "train":
                tr_repos_by_lang[r["language"]].add(repo.lower())
            else:
                ev_repos_by_lang[r["language"]].add(repo.lower())
            if r["language"] == "wasm":
                wasm_formats[str(meta.get("wasmFormat") or "")] += 1

        self.assertEqual(len(all_repos), 15)
        for lang in LANGUAGES:
            self.assertEqual(tr_lang[lang], 24, f"Expected 24 train rows for {lang}, got {tr_lang[lang]}")
            self.assertEqual(ev_lang[lang], 6, f"Expected 6 eval rows for {lang}, got {ev_lang[lang]}")
            self.assertEqual(len(tr_repos_by_lang[lang]), 4, f"Expected 4 train repos for {lang}")
            self.assertEqual(len(ev_repos_by_lang[lang]), 1, f"Expected 1 eval repo for {lang}")
            self.assertEqual(tr_repos_by_lang[lang] & ev_repos_by_lang[lang], set())

        self.assertGreaterEqual(wasm_formats["compact-ir"], 16)
        self.assertGreaterEqual(wasm_formats["flat-wat"], 8)

    def test_zero_leakage_against_frozen_polyglot_benches_and_all_runs(self) -> None:
        ov = audit_zero_overlap(self.train_rows, self.eval_rows)
        self.assertTrue(ov["passed"], f"Overlap detected: {ov}")
        self.assertTrue(ov["zero_leaks"])
        self.assertGreaterEqual(ov["frozen_rpb_jsonl_files_scanned"], 5)
        self.assertGreaterEqual(ov["external_jsonl_files_scanned"], 100)
        for k, vals in ov["frozen_polyglot_bench_overlaps"].items():
            self.assertEqual(vals, [], f"Frozen polyglot bench overlap on {k}: {vals}")

    def test_paired_counterfactual_divergence_and_stage17b_keys(self) -> None:
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self.all_rows:
            pk = row_pair_key(r)
            self.assertTrue(pk, f"Row {r['id']} missing pair key for stage17b_unified_rl.row_pair_key")
            by_pair[pk].append(r)
        self.assertEqual(len(by_pair) * 2, len(self.all_rows))
        for pid, pair in sorted(by_pair.items()):
            self.assertEqual(len(pair), 2, f"Pair {pid} must have exactly 2 rows")
            pair_sorted = sorted(pair, key=lambda x: str(x.get("pairRole") or ""))
            self.assertEqual([x.get("pairRole") for x in pair_sorted], ["a", "b"])
            self.assertEqual(pair_sorted[0]["split"], pair_sorted[1]["split"])
            verify_pair_divergence(pair_sorted[0], pair_sorted[1])

    def test_sft_hygiene_and_opsd_mechanistic_trace_quality(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        for r in self.all_rows:
            self.assertTrue(_is_clean_replay_row(r), f"stage17b _is_clean_replay_row rejected {r['id']}")
        opsd = audit_opsd_hints(self.all_rows)
        self.assertTrue(opsd["passed"], f"OPSD hint quality failed: {opsd}")
        self.assertEqual(opsd["mechanistic_trace_ok"], len(self.all_rows))
        self.assertEqual(opsd["state_note_present"], len(self.all_rows))

    def test_live_bridge_gold_and_negative_rejection_all_3_tracks(self) -> None:
        sample: list[dict[str, Any]] = []
        for lang in LANGUAGES:
            tr_l = [r for r in self.train_rows if r["language"] == lang]
            ev_l = [r for r in self.eval_rows if r["language"] == lang]
            sample.append(tr_l[0])
            sample.append(tr_l[-1])
            sample.append(ev_l[0])
            if lang == "wasm":
                fw = next((r for r in ev_l if (r.get("metadata") or {}).get("wasmFormat") == "flat-wat"), None)
                if fw is not None and fw["id"] != ev_l[0]["id"]:
                    sample.append(fw)

        with Bridge(REPO_ROOT, timeout=45) as bridge:
            for row in sample:
                res = verify_row_live_bridge(bridge, row)
                self.assertTrue(res["passed"], f"Live Bridge failed for {row['id']} ({row['language']}): {res}")
                self.assertTrue(res["gold_passed"])
                self.assertTrue(res["neg_outcome_rejected"])
                self.assertTrue(res["neg_sideeffect_rejected"])


if __name__ == "__main__":
    unittest.main()
