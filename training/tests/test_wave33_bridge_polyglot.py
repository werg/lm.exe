#!/usr/bin/env python3
"""Unit and live-Bridge verification tests for Wave 33:
Real-OSS Native Side-Effect Bridge Wave (Go, Ruby, PHP, Java, Rust, Python).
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
from tinker_js.stage17b_unified_rl import row_pair_key  # noqa: E402
from wave33_common import (  # noqa: E402
    AUDIT_PATH,
    CLONE_ROOT,
    EVAL_PATH,
    LANGUAGES,
    MAX_CTX_TOKENS,
    MAX_PROMPT_TOKENS_BUDGET,
    PERMISSIVE_LICENSES,
    TRAIN_PATH,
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


class TestWave33BridgePolyglot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = [*cls.train_rows, *cls.eval_rows]

    def test_self_contained_no_tmp_clones(self) -> None:
        self.assertFalse(
            CLONE_ROOT.exists(),
            f"Temporary clone directory {CLONE_ROOT} must be removed before running tests",
        )

    def test_audit_passed_and_zero_leaks(self) -> None:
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

    def test_balanced_six_language_coverage_and_permissive_oss(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 120)
        self.assertLessEqual(len(self.train_rows), 150)
        self.assertGreaterEqual(len(self.eval_rows), 24)
        self.assertLessEqual(len(self.eval_rows), 30)

        tr_lang = Counter(r["language"] for r in self.train_rows)
        ev_lang = Counter(r["language"] for r in self.eval_rows)
        tr_repos_by_lang: dict[str, set[str]] = defaultdict(set)
        ev_repos_by_lang: dict[str, set[str]] = defaultdict(set)
        all_repos: set[str] = set()

        for r in self.all_rows:
            meta = r.get("metadata") or {}
            repo = str(meta.get("oss_repo") or "")
            lic = str(meta.get("oss_license") or "")
            sha = str(meta.get("oss_commit") or "")
            self.assertTrue(repo, f"Missing oss_repo on {r['id']}")
            self.assertIn(lic, PERMISSIVE_LICENSES, f"Non-permissive license {lic} on {r['id']} ({repo})")
            self.assertGreaterEqual(len(sha), 7, f"Missing oss_commit on {r['id']}")
            self.assertTrue(meta.get("realOss"), f"realOss must be True on {r['id']}")
            self.assertTrue(meta.get("hasRealSideEffects"), f"hasRealSideEffects must be True on {r['id']}")
            self.assertIsInstance(r.get("task"), dict, f"Bridge row missing task dict: {r['id']}")
            all_repos.add(repo.lower())
            if r["split"] == "train":
                tr_repos_by_lang[r["language"]].add(repo.lower())
            else:
                ev_repos_by_lang[r["language"]].add(repo.lower())

        self.assertGreaterEqual(len(all_repos), 24)
        for lang in LANGUAGES:
            self.assertGreaterEqual(tr_lang[lang], 20, f"Too few train rows for {lang}: {tr_lang[lang]}")
            self.assertGreaterEqual(ev_lang[lang], 4, f"Too few eval rows for {lang}: {ev_lang[lang]}")
            self.assertGreaterEqual(len(tr_repos_by_lang[lang]), 3, f"Need >=3 train repos for {lang}")
            self.assertGreaterEqual(len(ev_repos_by_lang[lang]), 1, f"Need >=1 eval repo for {lang}")
            self.assertEqual(
                tr_repos_by_lang[lang] & ev_repos_by_lang[lang],
                set(),
                f"Train/eval repo leak in {lang}",
            )

    def test_zero_overlap_against_all_runs(self) -> None:
        ov = audit_zero_overlap(self.train_rows, self.eval_rows)
        self.assertTrue(ov["passed"], f"Overlap detected: {ov}")
        self.assertTrue(ov["zero_leaks"])
        self.assertGreaterEqual(ov["external_jsonl_files_scanned"], 100)

    def test_sft_hygiene_no_synthetic_thinking_stubs(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"Synthetic thinking stubs detected: {hyg}")

    def test_paired_counterfactual_causal_divergence(self) -> None:
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in self.all_rows:
            pk = row_pair_key(r)
            self.assertTrue(pk, f"Row {r['id']} missing pairId recognized by stage17b_unified_rl.row_pair_key")
            by_pair[pk].append(r)

        self.assertEqual(len(by_pair) * 2, len(self.all_rows))
        for pid, pair in sorted(by_pair.items()):
            self.assertEqual(len(pair), 2, f"Pair {pid} does not have exactly 2 rows")
            pair_sorted = sorted(pair, key=lambda x: str(x.get("pairRole") or ""))
            self.assertEqual([x.get("pairRole") for x in pair_sorted], ["a", "b"])
            self.assertEqual(pair_sorted[0]["split"], pair_sorted[1]["split"])
            verify_pair_divergence(pair_sorted[0], pair_sorted[1])

    def test_live_bridge_gold_pass_and_negative_rejection_all_6_languages(self) -> None:
        # Select representative train + eval rows across ALL 6 languages (including CLI HTTP+FS and function modes)
        sample: list[dict[str, Any]] = []
        for lang in LANGUAGES:
            tr_lang = [r for r in self.train_rows if r["language"] == lang]
            ev_lang = [r for r in self.eval_rows if r["language"] == lang]
            # Pick a CLI HTTP+FS train row, a function train row (if present), and an eval row
            tr_http = next((r for r in tr_lang if (r["metadata"].get("httpCallCount") or 0) > 0), tr_lang[0])
            tr_fn = next((r for r in tr_lang if r["task"].get("executionKind") == "function"), None)
            sample.append(tr_http)
            if tr_fn is not None and tr_fn["id"] != tr_http["id"]:
                sample.append(tr_fn)
            sample.append(ev_lang[0])

        with Bridge(REPO_ROOT, timeout=45) as bridge:
            for row in sample:
                res = verify_row_live_bridge(bridge, row)
                self.assertTrue(
                    res["passed"],
                    f"Live Bridge verification failed for {row['id']} ({row['language']}): {res}",
                )
                self.assertTrue(res["gold_passed"])
                self.assertTrue(res["neg_outcome_rejected"])
                self.assertTrue(res["neg_sideeffect_rejected"])


if __name__ == "__main__":
    unittest.main()
