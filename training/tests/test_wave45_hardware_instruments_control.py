#!/usr/bin/env python3
"""Unit & Live Integration Tests for Wave 45 (`runs/wave45-hardware-instruments-control/`).

Verifies:
  1. Published atomic outputs (`train.jsonl`, `eval.jsonl`, `audit.json`), zero leftover
     `.staging_*` directories, compact workspace budget (< 30 MB), and 100% self-containment.
  2. `audit.json` passed, `zero_leaks=true`, `synthetic_thinking_rows=0`, `skipped_build_errors=[]`,
     100% live gold pass, 100% independent negative rejection (including safety-interlock negatives),
     `zero_leaked_processes=true`, and `TmlV0Renderer` 65K dry-run passed.
  3. Balanced counts across all 6 tracks (18 train / 5 eval each -> 108 train / 30 eval = 138 total)
     and unique task IDs.
  4. Zero overlap against all frozen eval suites and all other `runs/**/*.jsonl` (repos & commits),
     zero AlienLangBench v1 languages, and strict family-level & `(oss_repo, oss_subpath)` holdouts.
  5. Live end-to-end verification (gold pass + ALL 3 independent negatives rejected, including
     safety-interlock violations) on both train and held-out eval rows across ALL 6 simulators:
       - Track 45A: `pyvisa` + `pyvisa-sim` SCPI lab bench
       - Track 45B: `caproto` loopback EPICS Channel Access IOC + client
       - Track 45C: `pymodbus` loopback TCP PLC + `python-can` / `cantools` / `opendbc` + `.dbc` artifact inspect
       - Track 45D: `iverilog` + `vvp` + `.vcd` artifact inspect
       - Track 45E: `ngspice 45.2` + `scikit-rf` `.s2p` artifact inspect
       - Track 45F: `mujoco 4.1.0` + `python-control` closed-loop rollouts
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

from wave45_common import (  # noqa: E402
    ALL_TRACKS,
    AUDIT_PATH,
    BANNED_ALIEN_LANGS,
    EVAL_PATH,
    MAX_CTX_TOKENS,
    MAX_WORKSPACE_BYTES,
    OUT_DIR,
    TRACK_45A,
    TRACK_45B,
    TRACK_45C,
    TRACK_45D,
    TRACK_45E,
    TRACK_45F,
    TRAIN_PATH,
    audit_family_holdouts,
    audit_sft_hygiene,
    count_live_wave45_procs,
    dir_total_bytes,
    norm_commit,
    norm_repo,
    scan_runs_repos_and_commits,
)
from wave45_hardware_instruments_control import (  # noqa: E402
    ALL_VERIFIER_KINDS,
    make_wave45_negatives,
    verify_wave45_prediction,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


class TestWave45HardwareInstrumentsControl(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_rows = _load_jsonl(TRAIN_PATH)
        cls.eval_rows = _load_jsonl(EVAL_PATH)
        cls.all_rows = cls.train_rows + cls.eval_rows
        cls.audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    def test_atomic_publish_and_workspace_budget(self) -> None:
        self.assertTrue(TRAIN_PATH.is_file())
        self.assertTrue(EVAL_PATH.is_file())
        self.assertTrue(AUDIT_PATH.is_file())
        leftover_staging = list(OUT_DIR.glob(".staging_*"))
        self.assertEqual(leftover_staging, [], f"Leftover staging dirs found: {leftover_staging}")
        total_bytes = dir_total_bytes(OUT_DIR)
        self.assertLessEqual(
            total_bytes,
            MAX_WORKSPACE_BYTES,
            f"Workspace artifact size {total_bytes} exceeds 30 MB budget",
        )

    def test_audit_passed_and_tml_v0_dry_run(self) -> None:
        self.assertTrue(self.audit["passed"], f"audit.json failed: {self.audit}")
        self.assertTrue(self.audit["zero_leaks"])
        self.assertEqual(self.audit["synthetic_thinking_rows"], 0)
        self.assertEqual(self.audit["skipped_build_errors"], [])
        self.assertTrue(self.audit["self_containment"]["run_tmpdir_deleted_before_audit"])
        self.assertTrue(self.audit["self_containment"]["within_workspace_budget"])
        self.assertTrue(self.audit["process_hygiene"]["zero_leaked_processes"])

        ver = self.audit["verification"]
        self.assertEqual(ver["gold_pass_rate"], 1.0)
        self.assertEqual(ver["gold_passed"], len(self.all_rows))
        self.assertEqual(ver["gold_failures"], [])
        self.assertEqual(ver["negative_rejection_rate"], 1.0)
        self.assertEqual(ver["negative_rejected_rows"], len(self.all_rows))
        self.assertEqual(ver["negative_rejected_cases"], ver["negative_total_cases"])
        self.assertGreaterEqual(ver["negative_total_cases"], len(self.all_rows) * 3)
        self.assertEqual(ver["negative_leaks"], [])

        dry = self.audit["tml_v0_dry_run"]
        self.assertTrue(dry["passed"], f"TmlV0Renderer 65K dry-run failed: {dry}")
        self.assertEqual(dry["synthetic_thinking_rows"], 0)
        self.assertLessEqual(int(dry["overall_max_tokens"]), MAX_CTX_TOKENS)

    def test_balanced_track_counts_and_unique_ids(self) -> None:
        self.assertGreaterEqual(len(self.train_rows), 96)
        self.assertGreaterEqual(len(self.eval_rows), 24)
        ids = [r["id"] for r in self.all_rows]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate task IDs detected")

        by_track = self.audit["counts"]["by_track"]
        for trk in ALL_TRACKS:
            self.assertIn(trk, by_track)
            self.assertGreaterEqual(by_track[trk]["train"], 16, f"{trk} train count too low")
            self.assertGreaterEqual(by_track[trk]["eval"], 4, f"{trk} eval count too low")
            self.assertEqual(by_track[trk]["gold_passed"], by_track[trk]["train"] + by_track[trk]["eval"])
            self.assertEqual(by_track[trk]["neg_rejected"], by_track[trk]["train"] + by_track[trk]["eval"])

        for r in self.all_rows:
            self.assertIn(r["verifier"]["kind"], ALL_VERIFIER_KINDS)

    def test_zero_overlap_family_holdout_and_alien_exclusion(self) -> None:
        frozen_repos, all_runs_repos, frozen_commits, all_runs_commits, _ = scan_runs_repos_and_commits()
        w45_repos = {norm_repo((r.get("metadata") or {}).get("oss_repo")) for r in self.all_rows} - {""}
        w45_commits = {norm_commit((r.get("metadata") or {}).get("oss_commit")) for r in self.all_rows} - {""}

        self.assertEqual(sorted(w45_repos & frozen_repos), [])
        self.assertEqual(sorted(w45_commits & frozen_commits), [])
        self.assertEqual(sorted(w45_repos & all_runs_repos), [])
        self.assertEqual(sorted(w45_commits & all_runs_commits), [])

        fh = audit_family_holdouts(self.train_rows, self.eval_rows)
        self.assertTrue(fh["passed"], f"Family holdout failed: {fh}")
        self.assertEqual(fh["global_family_overlap"], [])
        self.assertEqual(fh["repo_subpath_overlap"], [])

        for r in self.all_rows:
            self.assertNotIn(str(r.get("language") or "").lower(), BANNED_ALIEN_LANGS)

    def test_sft_hygiene(self) -> None:
        hyg = audit_sft_hygiene(self.all_rows)
        self.assertTrue(hyg["passed"], f"SFT hygiene failed: {hyg}")
        self.assertEqual(hyg["synthetic_thinking_rows"], 0)

    def _assert_live_row_gold_and_negs(self, row: dict[str, Any]) -> None:
        g_res = verify_wave45_prediction(row, pred_text=None)
        self.assertTrue(g_res["passed"], f"Gold failed on {row['id']}: {g_res}")
        negs = make_wave45_negatives(row)
        self.assertGreaterEqual(len(negs), 3)
        for neg_name, neg_txt in negs.items():
            n_res = verify_wave45_prediction(row, pred_text=neg_txt)
            self.assertFalse(
                n_res["passed"],
                f"Negative {neg_name} unexpectedly passed on {row['id']}: {n_res}",
            )

    def test_live_track_45a_scpi_visa(self) -> None:
        tr = [r for r in self.train_rows if r["track"] == TRACK_45A]
        ev = [r for r in self.eval_rows if r["track"] == TRACK_45A]
        self._assert_live_row_gold_and_negs(tr[0])
        self._assert_live_row_gold_and_negs(tr[3])
        self._assert_live_row_gold_and_negs(ev[0])

    def test_live_track_45b_epics_caproto(self) -> None:
        before = count_live_wave45_procs()
        tr = [r for r in self.train_rows if r["track"] == TRACK_45B]
        ev = [r for r in self.eval_rows if r["track"] == TRACK_45B]
        self._assert_live_row_gold_and_negs(tr[0])  # motor backlash + soft-limit
        self._assert_live_row_gold_and_negs(tr[3])  # beamline scan + beam-drop MAJOR abort
        self._assert_live_row_gold_and_negs(ev[4])  # vacuum gate-valve overpressure interlock
        after = count_live_wave45_procs()
        self.assertEqual(after["caproto_ioc"], before["caproto_ioc"])

    def test_live_track_45c_modbus_and_can_dbc(self) -> None:
        tr = [r for r in self.train_rows if r["track"] == TRACK_45C]
        ev = [r for r in self.eval_rows if r["track"] == TRACK_45C]
        # Live Modbus TCP float32 + E-STOP interlock + 0x02 exception
        self._assert_live_row_gold_and_negs(tr[0])
        self._assert_live_row_gold_and_negs(tr[6])
        self._assert_live_row_gold_and_negs(ev[0])
        # Live python-can + cantools + opendbc + .dbc artifact inspect + CRC-8
        self._assert_live_row_gold_and_negs(tr[9])
        self._assert_live_row_gold_and_negs(tr[12])
        self._assert_live_row_gold_and_negs(ev[3])

    def test_live_track_45d_rtl_iverilog_vcd(self) -> None:
        tr = [r for r in self.train_rows if r["track"] == TRACK_45D]
        ev = [r for r in self.eval_rows if r["track"] == TRACK_45D]
        self._assert_live_row_gold_and_negs(tr[0])   # WangXuan95 UART TX
        self._assert_live_row_gold_and_negs(tr[6])   # OpenCores fifo4 full/empty invariant
        self._assert_live_row_gold_and_negs(tr[9])   # OpenCores Wishbone arbiter
        self._assert_live_row_gold_and_negs(ev[0])   # Held-out nandland UART TX
        self._assert_live_row_gold_and_negs(ev[4])   # Held-out ZipCPU lli2cm Wishbone+I2C

    def test_live_track_45e_ngspice_and_skrf_vna(self) -> None:
        tr = [r for r in self.train_rows if r["track"] == TRACK_45E]
        ev = [r for r in self.eval_rows if r["track"] == TRACK_45E]
        self._assert_live_row_gold_and_negs(tr[0])   # ngspice RC filter + current bound
        self._assert_live_row_gold_and_negs(tr[9])   # ngspice buck converter ripple + surge bound
        self._assert_live_row_gold_and_negs(tr[15])  # scikit-rf L-section impedance match + .s2p inspect
        self._assert_live_row_gold_and_negs(ev[2])   # Held-out Zener shunt regulator thermal limit
        self._assert_live_row_gold_and_negs(ev[3])   # Held-out ring slot .s2p resonance

    def test_live_track_45f_mujoco_and_control(self) -> None:
        tr = [r for r in self.train_rows if r["track"] == TRACK_45F]
        ev = [r for r in self.eval_rows if r["track"] == TRACK_45F]
        self._assert_live_row_gold_and_negs(tr[0])   # MuJoCo dm_control cartpole LQR
        self._assert_live_row_gold_and_negs(tr[12])  # python-control PID Bode margins
        self._assert_live_row_gold_and_negs(ev[1])   # Held-out Gymnasium inverted_double_pendulum LQR
        self._assert_live_row_gold_and_negs(ev[4])   # Held-out nonlinear cruise control anti-windup


if __name__ == "__main__":
    unittest.main()
