#!/usr/bin/env python3
"""Unit & Live Integration Tests for Wave 44 (`runs/wave44-frontier-systems/`).

Verifies:
  1. `audit.json` passed, `zero_leaks=true`, `synthetic_thinking_rows=0`, `skipped_build_errors=[]`,
     100% live gold pass, 100% independent negative rejection, `zero_leaked_processes=true`,
     `compact_artifacts_ok=true` (< 30 MB), `invocation_tmpdir_deleted_before_audit=true`,
     and `TmlV0Renderer` 65K dry-run passed.
  2. Balanced counts across all 6 tracks (~100-130 train + ~24-36 eval, unique task IDs).
  3. Strict GROUP / FAMILY-LEVEL HOLDOUTS: 0 shared families between train and eval globally
     and per-track across all 6 tracks!
  4. Strict zero overlap against frozen eval benchmarks and all other `runs/**/*.jsonl` waves,
     plus zero `AlienLangBench v1` languages.
  5. 4-part repair package completeness & live failing-rev-fails / fixed-rev-passes check.
  6. Typed workspace artifacts (`artifacts/track44b/`, `artifacts/track44f/`) verified via
     `artifact_handles.inspect_artifact`.
  7. Live end-to-end verification (gold pass + independent negative rejection) across ALL 6
     tracks (libuv 1.51.0, SuiteSparse+HiGHS MILP, PostgreSQL 18.6 SSI+streaming replication,
     Unicode UCD+ICU Bidi editing, QBE/GCC/rustc multi-pass IR, Natural Earth/GDAL+GStreamer 1.28).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multilang.artifact_handles import inspect_artifact  # noqa: E402
from wave44_common import (  # noqa: E402
    ALL_TRACKS,
    ARTIFACTS_DIR,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    TRACK_44A,
    TRACK_44B,
    TRACK_44C,
    TRACK_44D,
    TRACK_44E,
    TRACK_44F,
    TRAIN_PATH,
    audit_sft_hygiene,
    count_live_wave44_procs,
    dir_total_bytes,
    norm_commit,
    norm_repo,
    scan_runs_repos_and_commits,
)
from wave44_frontier_systems import (  # noqa: E402
    make_wave44_negatives,
    verify_wave44_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave44FrontierSystemsDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_audit_passed_self_contained_compact_and_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertTrue(self.audit["process_hygiene"]["zero_leaked_processes"])
        self.assertTrue(self.audit["self_containment"]["invocation_tmpdir_deleted_before_audit"])
        self.assertTrue(self.audit["self_containment"]["compact_artifacts_ok"])
        self.assertLess(dir_total_bytes(OUT_DIR), MAX_WORKSPACE_BYTES)

        # Ensure no leftover staging directories in OUT_DIR
        leftover_stage = list(OUT_DIR.glob(".staging_*"))
        self.assertEqual(leftover_stage, [], f"Leftover staging dirs: {leftover_stage}")

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected"], len(self.all_rows))
        self.assertEqual(ver["negative_leaks"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)

    def test_balanced_track_counts_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 100)
        self.assertLessEqual(len(self.train_rows), 135)
        self.assertGreaterEqual(len(self.eval_rows), 24)
        self.assertLessEqual(len(self.eval_rows), 36)

        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        by_track = self.audit["counts"]["by_track"]
        for t in ALL_TRACKS:
            self.assertIn(t, by_track)
            self.assertGreaterEqual(by_track[t]["train"], 14, f"{t} train count too low")
            self.assertGreaterEqual(by_track[t]["eval"], 4, f"{t} eval count too low")

    def test_strict_family_holdouts_and_zero_external_overlap(self) -> None:
        # Strict family-level holdouts across all 6 tracks
        tr_fams = {r["family"] for r in self.train_rows}
        ev_fams = {r["family"] for r in self.eval_rows}
        self.assertEqual(sorted(tr_fams & ev_fams), [], "Train/eval family leakage detected!")
        for t in ALL_TRACKS:
            tf = {r["family"] for r in self.train_rows if r["track"] == t}
            ef = {r["family"] for r in self.eval_rows if r["track"] == t}
            self.assertTrue(tf, f"{t} missing train families")
            self.assertTrue(ef, f"{t} missing eval families")
            self.assertEqual(sorted(tf & ef), [], f"{t} train/eval family overlap!")

        # Zero external overlap against frozen evals & all other runs/**/*.jsonl
        frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, _ = scan_runs_repos_and_commits()
        w44_repos = {norm_repo(r["metadata"].get("oss_repo")) for r in self.all_rows} - {""}
        w44_commits = {norm_commit(r["metadata"].get("oss_commit")) for r in self.all_rows} - {""}
        self.assertEqual(sorted(w44_repos & frozen_repos), [])
        self.assertEqual(sorted(w44_commits & frozen_commits), [])
        self.assertEqual(sorted(w44_repos & all_runs_repos), [])
        self.assertEqual(sorted(w44_commits & all_runs_commits), [])

        # Zero AlienLangBench v1 languages
        for r in self.all_rows:
            self.assertNotIn(str(r.get("language") or "").lower(), BANNED_ALIEN_LANGS)

        # SFT hygiene
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)

    def test_typed_workspace_artifacts_inspectable(self) -> None:
        self.assertTrue(ARTIFACTS_DIR.is_dir())
        mtx_files = list((ARTIFACTS_DIR / "track44b").glob("*.mtx"))
        mps_files = list((ARTIFACTS_DIR / "track44b").glob("*.mps"))
        tif_files = list((ARTIFACTS_DIR / "track44f").glob("*.tif"))
        geo_files = list((ARTIFACTS_DIR / "track44f").glob("*.geojson"))
        self.assertGreaterEqual(len(mtx_files), 15)
        self.assertGreaterEqual(len(mps_files), 11)
        self.assertGreaterEqual(len(tif_files), 3)
        self.assertGreaterEqual(len(geo_files), 10)

        # Inspect one of each kind via artifact_handles.inspect_artifact
        self.assertEqual(inspect_artifact(mtx_files[0])["kind"], "mtx")
        self.assertEqual(inspect_artifact(mps_files[0])["kind"], "mps")
        self.assertEqual(inspect_artifact(tif_files[0])["kind"], "geotiff")
        self.assertEqual(inspect_artifact(geo_files[0])["kind"], "geojson")

    def test_live_track_44a_libuv_eval_holdouts(self) -> None:
        ev_shutdown = next(r for r in self.eval_rows if r["track"] == TRACK_44A and r["family"] == "tcp_half_closed_shutdown")
        ev_spawn = next(r for r in self.eval_rows if r["track"] == TRACK_44A and r["family"] == "spawn_child_pipe_eof")
        tr_cancel = next(r for r in self.train_rows if r["track"] == TRACK_44A and r["metadata"].get("has_cancelled_event"))
        for row in (ev_shutdown, ev_spawn, tr_cancel):
            g = verify_wave44_prediction(row)
            self.assertTrue(g["passed"], f"44A gold failed ({row['id']}): {g}")
            for name, txt in make_wave44_negatives(row).items():
                self.assertFalse(verify_wave44_prediction(row, txt)["passed"], f"44A neg {name} leaked on {row['id']}")

    def test_live_track_44b_suitesparse_and_miplib(self) -> None:
        ev_ss = next(r for r in self.eval_rows if r["track"] == TRACK_44B and r["family"] == "sparse_indefinite_electromag_acoustic")
        ev_mip = next(r for r in self.eval_rows if r["track"] == TRACK_44B and r["family"] == "milp_binary_combinatorial_miplib")
        for row in (ev_ss, ev_mip):
            g = verify_wave44_prediction(row)
            self.assertTrue(g["passed"], f"44B gold failed ({row['id']}): {g}")
            for name, txt in make_wave44_negatives(row).items():
                self.assertFalse(verify_wave44_prediction(row, txt)["passed"], f"44B neg {name} leaked on {row['id']}")

    def test_live_track_44c_postgres18_ssi_crash_and_replication(self) -> None:
        before = count_live_wave44_procs()
        ev_ssi = next(r for r in self.eval_rows if r["track"] == TRACK_44C and r["family"] == "ssi_write_skew_and_retry")
        ev_rep = next(r for r in self.eval_rows if r["track"] == TRACK_44C and r["family"] == "physical_streaming_replication_wal")
        tr_crash = next(r for r in self.train_rows if r["track"] == TRACK_44C and r["family"] == "crash_recovery_sigkill_wal")
        for row in (ev_ssi, ev_rep, tr_crash):
            g = verify_wave44_prediction(row)
            self.assertTrue(g["passed"], f"44C gold failed ({row['id']}): {g}")
            for name, txt in make_wave44_negatives(row).items():
                self.assertFalse(verify_wave44_prediction(row, txt)["passed"], f"44C neg {name} leaked on {row['id']}")
        after = count_live_wave44_procs()
        self.assertLessEqual(after["postgres"], before["postgres"])

    def test_live_track_44d_unicode_ucd_and_mixed_bidi_editing(self) -> None:
        ev_bidi_edit = next(r for r in self.eval_rows if r["track"] == TRACK_44D and r["family"] == "live_mixed_rtl_ltr_bidi_editing")
        ev_iso = next(r for r in self.eval_rows if r["track"] == TRACK_44D and r["family"] == "ucd_bidi_isolates_and_brackets_conformance")
        tr_gb = next(r for r in self.train_rows if r["track"] == TRACK_44D and r["family"] == "ucd_grapheme_conformance")
        for row in (ev_bidi_edit, ev_iso, tr_gb):
            g = verify_wave44_prediction(row)
            self.assertTrue(g["passed"], f"44D gold failed ({row['id']}): {g}")
            for name, txt in make_wave44_negatives(row).items():
                self.assertFalse(verify_wave44_prediction(row, txt)["passed"], f"44D neg {name} leaked on {row['id']}")

    def test_live_track_44e_multipass_ir_and_4part_repairs(self) -> None:
        repairs = [r for r in self.all_rows if r["track"] == TRACK_44E and (r.get("verifier") or {}).get("repair_package")]
        self.assertGreaterEqual(len(repairs), 10)
        ev_qbe = next(r for r in self.eval_rows if r["track"] == TRACK_44E and r["metadata"].get("compiler") == "qbe")
        ev_gcc = next(r for r in self.eval_rows if r["track"] == TRACK_44E and r["metadata"].get("compiler") == "gcc")
        ev_rust = next(r for r in self.eval_rows if r["track"] == TRACK_44E and r["metadata"].get("compiler") == "rustc")
        for row in (ev_qbe, ev_gcc, ev_rust):
            rp = row["verifier"]["repair_package"]
            for k in ("failing_rev", "fixed_rev", "upstream_regression_test", "independent_follow_up_test"):
                self.assertTrue(isinstance(rp.get(k), str) and rp[k].strip(), f"Incomplete 4-part package {row['id']}:{k}")
            g = verify_wave44_prediction(row)
            self.assertTrue(g["passed"], f"44E gold failed ({row['id']}): {g}")
            negs = make_wave44_negatives(row)
            self.assertIn("unfixed_failing_rev", negs)
            for name, txt in negs.items():
                self.assertFalse(verify_wave44_prediction(row, txt)["passed"], f"44E neg {name} leaked on {row['id']}")

    def test_live_track_44f_geospatial_geotiff_and_gstreamer_seek(self) -> None:
        before = count_live_wave44_procs()
        ev_tif = next(r for r in self.eval_rows if r["track"] == TRACK_44F and r["family"] == "geo_rasterize_geotiff_nodata")
        ev_gst = next(r for r in self.eval_rows if r["track"] == TRACK_44F and r["family"] == "gst_seek_flush_and_segment_trim")
        tr_geo = next(r for r in self.train_rows if r["track"] == TRACK_44F and r["family"] == "geo_topology_validation_and_repair")
        for row in (ev_tif, ev_gst, tr_geo):
            g = verify_wave44_prediction(row)
            self.assertTrue(g["passed"], f"44F gold failed ({row['id']}): {g}")
            for name, txt in make_wave44_negatives(row).items():
                self.assertFalse(verify_wave44_prediction(row, txt)["passed"], f"44F neg {name} leaked on {row['id']}")
        after = count_live_wave44_procs()
        self.assertLessEqual(after["gst_launch"], before["gst_launch"])


if __name__ == "__main__":
    unittest.main()
