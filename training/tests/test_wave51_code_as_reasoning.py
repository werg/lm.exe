#!/usr/bin/env python3
"""Unit and live integration tests for Wave 51:
Comprehensive Code-as-Reasoning-Step (Self-Synthesized Computation & Problem-to-Answer) Suite.
"""

from __future__ import annotations

import ast
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import (  # noqa: E402
    build_privileged_hint_text,
    detect_repetition_loop,
    is_boilerplate_thinking_stub,
)
from tinker_js.runner import Bridge  # noqa: E402
from tinker_js.spec_to_exec import (  # noqa: E402
    audit_spec_no_source_leakage,
    build_spec_to_exec_opsd_teacher_messages,
    extract_source_text,
    is_spec_to_exec_row,
    normalize_language,
)
from tinker_js.stage17b_unified_rl import _is_clean_replay_row  # noqa: E402
from wave51_code_as_reasoning import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    EVAL_PATH,
    PERMISSIVE_LICENSES,
    TRACK_51A,
    TRACK_51B,
    TRACK_51C,
    TRACK_51D,
    TRACK_51E,
    TRAIN_PATH,
    audit_opsd_hints,
    audit_sft_hygiene,
    audit_zero_overlap,
    mutate_wave51_wrong_prediction,
    verify_bridge_row_live,
    verify_wave51_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestWave51CodeAsReasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = [*cls.train_rows, *cls.eval_rows]

    def test_audit_passed_and_metadata_gates(self) -> None:
        self.assertTrue(self.audit.get("passed"), f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit.get("zero_leaks"), "audit.json must report zero_leaks=true")
        self.assertEqual(self.audit.get("synthetic_thinking_rows"), 0)
        dry = self.audit.get("tml_v0_dry_run") or {}
        self.assertTrue(dry.get("passed"), f"TmlV0Renderer dry-run failed: {dry}")
        ver = self.audit.get("verification") or {}
        self.assertTrue(ver.get("passed"), f"Audit verification failed: {ver}")
        self.assertEqual(ver.get("gold_pass_rate"), 1.0)
        self.assertEqual(ver.get("negative_rejection_rate"), 1.0)

    def test_all_five_tracks_populated_and_real_oss_provenance(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 120)
        self.assertLessEqual(len(self.train_rows), 160)
        self.assertGreaterEqual(len(self.eval_rows), 30)
        self.assertLessEqual(len(self.eval_rows), 40)

        tr_counts = Counter(r["track"] for r in self.train_rows)
        ev_counts = Counter(r["track"] for r in self.eval_rows)
        for trk in ALL_TRACKS:
            self.assertGreaterEqual(tr_counts[trk], 20, f"Track {trk} train too small: {tr_counts[trk]}")
            self.assertGreaterEqual(ev_counts[trk], 5, f"Track {trk} eval too small: {ev_counts[trk]}")

        # Track 51E must cover all 5 Bridge languages (py, js, go, sql, bash)
        e_langs = {r["language"] for r in self.all_rows if r["track"] == TRACK_51E}
        self.assertEqual(e_langs, {"py", "js", "go", "sql", "bash"})

        for r in self.all_rows:
            meta = r.get("metadata") or {}
            self.assertTrue(meta.get("realOss") or meta.get("real_oss"), f"Missing realOss on {r['id']}")
            self.assertTrue(meta.get("oss_repo"), f"Missing oss_repo on {r['id']}")
            self.assertTrue(meta.get("oss_source_key"), f"Missing oss_source_key on {r['id']}")
            self.assertIn(meta.get("oss_license"), PERMISSIVE_LICENSES, f"Bad license on {r['id']}: {meta.get('oss_license')}")

    def test_zero_train_eval_and_frozen_benchmark_overlap(self) -> None:
        ov = audit_zero_overlap(self.train_rows, self.eval_rows)
        self.assertTrue(ov["passed"], f"Overlap detected: {ov}")
        self.assertTrue(ov["zero_leaks"])
        self.assertGreaterEqual(ov["frozen_jsonl_files_scanned"], 10)
        self.assertEqual(ov["train_eval_id_overlap"], [])
        self.assertEqual(ov["train_eval_family_overlap"], [])
        self.assertEqual(ov["train_eval_prompt_overlap"], [])
        self.assertEqual(ov["train_eval_cross_track_source_overlap"], [])
        self.assertEqual(ov["external_id_overlap"], [])
        self.assertEqual(ov["external_family_overlap"], [])
        self.assertEqual(ov["external_prompt_overlap"], [])
        self.assertEqual(ov["frozen_bridge_repo_overlap"], [])

    def test_live_gold_and_wrong_mutation_all_single_turn_tracks(self) -> None:
        single_rows = [r for r in self.all_rows if r["track"] != TRACK_51E]
        self.assertEqual(len(single_rows), 130)
        for r in single_rows:
            gold_res = verify_wave51_prediction(r, pred_text=None)
            self.assertTrue(gold_res["passed"], f"Gold failed for {r['id']}: {gold_res}")
            self.assertEqual(gold_res["score"], 1.0, f"Gold score != 1.0 for {r['id']}: {gold_res}")

            wrong_txt = mutate_wave51_wrong_prediction(r)
            neg_res = verify_wave51_prediction(r, pred_text=wrong_txt)
            self.assertFalse(neg_res["passed"], f"Wrong mutation passed for {r['id']}: {neg_res}")
            self.assertEqual(neg_res["score"], 0.0, f"Wrong mutation score != 0.0 for {r['id']}: {neg_res}")

            # Non-JSON / empty predictions must always fail cleanly with score=0.0
            bad_res = verify_wave51_prediction(r, pred_text="not valid json at all")
            self.assertFalse(bad_res["passed"])
            self.assertEqual(bad_res["score"], 0.0)

    def test_live_bridge_gold_and_negative_mutation_track_51e(self) -> None:
        bridge_rows = [r for r in self.all_rows if r["track"] == TRACK_51E]
        self.assertEqual(len(bridge_rows), 30)
        with Bridge(REPO_ROOT, timeout=45.0) as bridge:
            for r in bridge_rows:
                # 1. Full live multi-turn Bridge replay (gold + wrong completion + wrong side-effect)
                res = verify_bridge_row_live(bridge, r)
                self.assertTrue(res["passed"], f"Live Bridge failed for {r['id']}: {res}")
                self.assertTrue(res["gold_passed"], f"Live Bridge gold failed for {r['id']}: {res}")
                self.assertTrue(res["neg_outcome_rejected"], f"Live Bridge outcome neg not rejected for {r['id']}")
                self.assertTrue(res["neg_sideeffect_rejected"], f"Live Bridge side-effect neg not rejected for {r['id']}")

                # 2. Final completion check via unified verify_wave51_prediction
                g_txt = verify_wave51_prediction(r, pred_text=None)
                self.assertTrue(g_txt["passed"], f"Unified gold check failed for {r['id']}: {g_txt}")
                self.assertEqual(g_txt["score"], 1.0)
                n_txt = verify_wave51_prediction(r, pred_text=mutate_wave51_wrong_prediction(r))
                self.assertFalse(n_txt["passed"], f"Unified neg check passed for {r['id']}: {n_txt}")
                self.assertEqual(n_txt["score"], 0.0)

    def test_zero_synthetic_thinking_and_valid_opsd_mechanistic_trace(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)

        opsd = audit_opsd_hints(self.all_rows)
        self.assertTrue(opsd["passed"], f"OPSD hint audit failed: {opsd}")
        self.assertEqual(opsd["mechanistic_trace_ok"], len(self.all_rows))
        self.assertEqual(opsd["spec_to_exec_oracle_ok"], 30)

        for r in self.all_rows:
            self.assertTrue(_is_clean_replay_row(r), f"_is_clean_replay_row rejected {r['id']}")
            tr = str(r.get("mechanistic_trace") or "").strip()
            self.assertFalse(is_boilerplate_thinking_stub(tr), f"Boilerplate trace on {r['id']}")
            self.assertFalse(detect_repetition_loop(tr)["is_loop"], f"Loop detected in trace on {r['id']}")

            msgs = r["messages"]
            hint = build_privileged_hint_text(msgs, turn_msg_index=len(msgs) - 1, row=r)
            self.assertIn("<mechanistic_trace>", hint, f"Missing <mechanistic_trace> on {r['id']}")
            self.assertIn("</mechanistic_trace>", hint, f"Missing </mechanistic_trace> on {r['id']}")

            if r["track"] == TRACK_51E:
                self.assertTrue(is_spec_to_exec_row(r), f"Track 51E row not spec_to_exec: {r['id']}")
                student_prompt = "\n".join(
                    str(m.get("content") or "") for m in msgs if m.get("role") in ("system", "user")
                )
                src = extract_source_text(r["task"])
                leak = audit_spec_no_source_leakage(student_prompt, src, language=normalize_language(r))
                self.assertTrue(leak["passed"], f"Source leaked into student prompt on {r['id']}: {leak}")
                prefix = [m for m in msgs if m.get("role") in ("system", "tool_declare", "user")]
                t_msgs = build_spec_to_exec_opsd_teacher_messages(prefix, r["task"], reference_trace=tr)
                t_user = next(str(m.get("content") or "") for m in t_msgs if m.get("role") == "user")
                self.assertIn("<source_oracle>", t_user)
                self.assertIn("<hidden_source", t_user)

    def test_all_single_turn_mechanistic_trace_python_blocks_ast_parse(self) -> None:
        single_rows = [r for r in self.all_rows if r["track"] != TRACK_51E]
        self.assertEqual(len(single_rows), 130)
        py_fence_re = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL)
        trace_tag_re = re.compile(r"<mechanistic_trace>\s*(.*?)\s*</mechanistic_trace>", re.DOTALL)

        checked_rows = 0
        checked_blocks = 0
        for r in single_rows:
            msgs = r["messages"]
            hint = build_privileged_hint_text(msgs, turn_msg_index=len(msgs) - 1, row=r)
            tag_match = trace_tag_re.search(hint)
            self.assertIsNotNone(tag_match, f"Missing <mechanistic_trace> block in hint for {r['id']}")
            trace_body = tag_match.group(1)
            blocks = [m.group(1).strip() for m in py_fence_re.finditer(trace_body) if m.group(1).strip()]
            self.assertGreaterEqual(len(blocks), 1, f"No ```python block inside <mechanistic_trace> on {r['id']}")
            for idx, blk in enumerate(blocks):
                try:
                    tree = ast.parse(blk)
                except SyntaxError as exc:
                    self.fail(
                        f"Invalid Python syntax in <mechanistic_trace> block #{idx} on {r['id']} "
                        f"({r['track']}): {exc.msg} at line {exc.lineno}\n{blk}"
                    )
                self.assertGreater(len(tree.body), 0, f"Empty AST body in block #{idx} on {r['id']}")
                checked_blocks += 1
            checked_rows += 1

        self.assertEqual(checked_rows, 130)
        self.assertGreaterEqual(checked_blocks, 130)


if __name__ == "__main__":
    unittest.main()
