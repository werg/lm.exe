"""Unit & live integration tests for Capture v3 (`capture_v3.py`, `causal_dag.py` v2) and Typed Artifact Handles (`artifact_handles.py`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from tinker_multilang.artifact_handles import (
    inspect_artifact,
    slice_artifact,
    verify_milp_solution,
    verify_sparse_linear_solution,
)
from tinker_multilang.capture_v3 import (
    AttemptLedger,
    LogicalActorMapper,
    SemanticTelemetryChannel,
    check_durability_barrier,
    correlate_os_and_semantic_events,
    correlate_tcp_transcript_into_effects,
    grade_attempt_idempotency,
    grade_causal_effect_trace,
    grade_durability_episode,
    grade_visibility_predicates,
    parse_strace_process_lifecycle_and_durability,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv
from tinker_multimodal.visual_loop import format_tool_call


class TestCaptureV3AndCausalDagV2(unittest.TestCase):
    def test_actor_handle_identity_cancelled_status_and_explicit_sync_edges(self) -> None:
        # Two actors operating on independent resources, linked ONLY by an explicit sync edge
        # (e.g., Session p0 commits tx0 -> Session p1 observes snapshot).
        expected = [
            {"actor": "p0", "handle": "tx0", "operation": "db.exec", "arguments": [{"sql": "COMMIT"}], "status": "fulfilled"},
            {"actor": "p1", "handle": "req0", "operation": "http.get", "arguments": [{"url": "http://api.local/a"}], "status": "cancelled"},
            {"actor": "p1", "handle": "tx1", "operation": "db.query", "arguments": [{"sql": "SELECT 1"}], "status": "fulfilled"},
        ]
        # Valid linear extension obeying sync_edges=[(0, 2)] (1 is independent of 0 and 2!)
        ok_reordered = [expected[1], expected[0], expected[2]]
        res_ok = grade_causal_effect_trace(ok_reordered, expected, sync_edges=[(0, 2)])
        self.assertTrue(res_ok["passed"], res_ok)

        # Violating explicit sync edge (2 before 0) MUST FAIL!
        bad_sync = [expected[2], expected[0], expected[1]]
        res_bad_sync = grade_causal_effect_trace(bad_sync, expected, sync_edges=[(0, 2)])
        self.assertFalse(res_bad_sync["passed"])

        # Treating cancelled as rejected MUST FAIL!
        bad_status = [
            expected[0],
            {**expected[1], "status": "rejected"},
            expected[2],
        ]
        res_bad_status = grade_causal_effect_trace(bad_status, expected, sync_edges=[(0, 2)])
        self.assertFalse(res_bad_status["passed"])

        # Wrong actor identity MUST FAIL!
        bad_actor = [
            {**expected[0], "actor": "p9"},
            expected[1],
            expected[2],
        ]
        res_bad_actor = grade_causal_effect_trace(bad_actor, expected, sync_edges=[(0, 2)])
        self.assertFalse(res_bad_actor["passed"])

    @unittest.skipUnless(shutil.which("strace"), "strace required")
    def test_live_strace_process_lifecycle_and_fsync_durability_barrier(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "ws"
            ws.mkdir()
            strace_log = Path(td) / "strace.log"
            script = ws / "durable_worker.py"
            script.write_text(
                "import os, subprocess\n"
                "fd = os.open('state.tmp', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)\n"
                "os.write(fd, b'committed=1\\n')\n"
                "os.fsync(fd)\n"
                "os.close(fd)\n"
                "os.replace('state.tmp', 'state.dat')\n"
                "dfd = os.open('.', os.O_RDONLY)\n"
                "os.fsync(dfd)\n"
                "os.close(dfd)\n"
                "rc = subprocess.call(['true'])\n"
                "assert rc == 0\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "strace",
                    "-f",
                    "-y",
                    "-ttt",
                    "-e",
                    "trace=file,desc,process",
                    "-o",
                    str(strace_log),
                    sys.executable,
                    str(script),
                ],
                cwd=str(ws),
                check=True,
            )
            parsed = parse_strace_process_lifecycle_and_durability(
                strace_log.read_text(encoding="utf-8", errors="replace"),
                ws,
            )
            ops_life = [e["operation"] for e in parsed["lifecycle_events"]]
            ops_dur = [(e["operation"], e["arguments"][0]["path"]) for e in parsed["durability_events"]]
            self.assertIn("proc.exit", ops_life)
            self.assertTrue(any(op in ("fs.fsync", "fs.fdatasync") and p in ("state.tmp", "state.dat") for op, p in ops_dur), ops_dur)
            self.assertTrue(any(op == "fs.sync_dir" and p == "." for op, p in ops_dur), ops_dur)

            # Check barrier helper directly
            combined = [
                {"operation": "fs.writeText", "arguments": [{"path": "state.tmp", "content": "committed=1\n"}]},
                {"operation": "fs.fsync", "arguments": [{"path": "state.tmp"}]},
                {"operation": "fs.rename", "arguments": [{"src": "state.tmp", "dst": "state.dat"}]},
                {"operation": "fs.sync_dir", "arguments": [{"path": "."}]},
            ]
            b_ok = check_durability_barrier(
                combined,
                "state.dat",
                temp_path="state.tmp",
                require_file_sync=True,
                require_rename=True,
                require_dir_sync=True,
            )
            self.assertTrue(b_ok["passed"], b_ok)

            # Rename BEFORE fsync must fail!
            b_bad = check_durability_barrier(
                [combined[0], combined[2], combined[1], combined[3]],
                "state.dat",
                temp_path="state.tmp",
                require_file_sync=True,
                require_rename=True,
                require_dir_sync=True,
            )
            self.assertFalse(b_bad["passed"])

    def test_visibility_predicates_durability_two_stage_and_semantic_telemetry(self) -> None:
        # 1. Multi-session visibility predicates (e.g. PostgreSQL SERIALIZABLE / MVCC)
        obs = [
            {"actor": "s1", "step": "read_before_commit", "value": 100, "error": None},
            {"actor": "s2", "step": "read_after_commit", "value": 150, "error": None},
            {"actor": "s2", "step": "conflicting_write", "value": None, "error": "ERROR: could not serialize access"},
        ]
        preds = [
            {"name": "no_dirty_read", "actor": "s1", "step": "read_before_commit", "allowed_values": [100], "forbidden_values": [150], "must_succeed": True},
            {"name": "sees_committed", "actor": "s2", "step": "read_after_commit", "allowed_values": [150], "must_succeed": True},
            {"name": "ssi_conflict", "actor": "s2", "step": "conflicting_write", "expect_error_contains": "could not serialize"},
        ]
        v_ok = grade_visibility_predicates(obs, preds)
        self.assertTrue(v_ok["passed"], v_ok)

        # Dirty read MUST fail!
        obs_dirty = [{**obs[0], "value": 150}, obs[1], obs[2]]
        v_bad = grade_visibility_predicates(obs_dirty, preds)
        self.assertFalse(v_bad["passed"])

        # 2. Two-stage crash + replica world grading
        exp_dur = {
            "pre_crash_visible_world": {"db": {"acct": [{"id": 1, "bal": 50}]}},
            "post_reopen_durable_world": {"db": {"acct": [{"id": 1, "bal": 100}]}},
            "replica_worlds": {"replica_1": {"acct": [{"id": 1, "bal": 100}]}},
        }
        self.assertTrue(grade_durability_episode(exp_dur, exp_dur)["passed"])
        stale_replica = {
            **exp_dur,
            "replica_worlds": {"replica_1": {"acct": [{"id": 1, "bal": 50}]}},
        }
        g_rep = grade_durability_episode(exp_dur, stale_replica)
        self.assertFalse(g_rep["passed"])
        self.assertFalse(g_rep["checks"]["replica_worlds"])

        # 3. Correlated TCP + semantic telemetry channel
        mapper = LogicalActorMapper()
        tcp_effs = correlate_tcp_transcript_into_effects(
            [{"step": 0, "connId": 99, "event": "exchange", "receivedBase64": "SEk=", "sentBase64": "T0s="}],
            actor="p0",
            mapper=mapper,
        )
        self.assertEqual(tcp_effs[0]["handle"], "c0")
        sem = SemanticTelemetryChannel()
        sem.emit(domain="solver", kind="converged", actor="p0", barrier="step1", payload={"method": "cg", "iters": 14})
        corr = correlate_os_and_semantic_events(
            tcp_effs,
            sem.events,
            required_semantic_claims=[{"name": "cg_converged", "domain": "solver", "kind": "converged", "payload_subset": {"method": "cg"}}],
        )
        self.assertTrue(corr["passed"], corr)

    def test_multi_attempt_visibility_preservation_and_exactly_once_idempotency(self) -> None:
        # Attempt 1 committed durably, then timed out before ack (ack_status="lost").
        # Attempt 2 inspected committed_evidence and reconciled WITHOUT duplicating the effect!
        obs = [
            {
                "actor": "worker",
                "step": "charge",
                "attempt_id": 1,
                "logical_op_id": "op-pay-42",
                "value": None,
                "error": "TimeoutError: ack lost after commit",
                "ack_status": "lost",
                "committed_evidence": {"ledger_row": True},
            },
            {
                "actor": "worker",
                "step": "charge",
                "attempt_id": 2,
                "logical_op_id": "op-pay-42",
                "value": "reconciled",
                "error": None,
                "ack_status": "acked",
                "committed_evidence": {"ledger_row": True},
            },
        ]
        preds = [
            {
                "name": "attempt1_timeout_preserved",
                "actor": "worker",
                "step": "charge",
                "attempt_id": 1,
                "logical_op_id": "op-pay-42",
                "expect_error_contains": "timeout",
                "expect_ack_status": "lost",
                "expect_committed_evidence": {"ledger_row": True},
                "min_attempts": 2,
            },
            {
                "name": "attempt2_reconciled_cleanly",
                "actor": "worker",
                "step": "charge",
                "attempt_id": 2,
                "logical_op_id": "op-pay-42",
                "allowed_values": ["reconciled"],
                "must_succeed": True,
                "expect_ack_status": "acked",
            },
        ]
        v_res = grade_visibility_predicates(obs, preds)
        self.assertTrue(v_res["passed"], v_res)
        self.assertEqual(v_res["attempt_counts"]["worker:charge"], 2)

        # Ledger grading: 2 attempts, 1 external effect -> PASS!
        ledger = AttemptLedger()
        ledger.record_attempt(
            logical_op_id="op-pay-42",
            attempt_id=1,
            actor="worker",
            status="timeout",
            ack_status="lost",
            committed_evidence=True,
            error="ack_lost",
        )
        ledger.record_external_effect(logical_op_id="op-pay-42", attempt_id=1, effect_key="ledger:insert:42")
        ledger.record_attempt(
            logical_op_id="op-pay-42",
            attempt_id=2,
            actor="worker",
            status="fulfilled",
            ack_status="acked",
            committed_evidence=True,
        )
        expected = [
            {
                "logical_op_id": "op-pay-42",
                "expected_effect_count": 1,
                "min_attempts": 2,
                "require_failed_attempt": True,
                "final_ack_status": "acked",
                "require_committed_evidence": True,
            }
        ]
        self.assertTrue(grade_attempt_idempotency(ledger.attempts, ledger.external_effects, expected)["passed"])

        # Duplicate-work retry (Attempt 2 executes external effect AGAIN) MUST FAIL!
        ledger.record_external_effect(logical_op_id="op-pay-42", attempt_id=2, effect_key="ledger:insert:42")
        bad_dup = grade_attempt_idempotency(ledger.attempts, ledger.external_effects, expected)
        self.assertFalse(bad_dup["passed"])
        self.assertTrue(any("external_effect_count_2_!=_1" in f for f in bad_dup["failures"]))


class TestTypedArtifactHandlesAndNativeReaders(unittest.TestCase):
    def test_sqlite_mtx_mps_geojson_geotiff_and_large_repo_tools(self) -> None:
        from scipy.io import mmwrite
        import scipy.sparse as sp
        from scipy.optimize import milp, LinearConstraint, Bounds
        import rasterio
        from rasterio.transform import from_origin

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)

            # 1. SQLite WAL-safe inspection
            db_path = ws / "app.db"
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    f"import os, sqlite3; c=sqlite3.connect({str(db_path)!r}); "
                    "c.execute('PRAGMA journal_mode=WAL'); "
                    "c.execute('CREATE TABLE t(id INTEGER PRIMARY KEY, v TEXT)'); "
                    "c.execute('CREATE UNIQUE INDEX idx_v ON t(v)'); "
                    "c.execute(\"INSERT INTO t VALUES (1,'a')\"); c.commit(); os._exit(0)",
                ],
                check=True,
            )
            self.assertTrue(Path(f"{db_path}-wal").is_file())
            sql_info = inspect_artifact("app.db", workspace_root=ws)
            self.assertTrue(sql_info["integrity_ok"])
            self.assertEqual(sql_info["tables"]["t"]["row_count"], 1)
            self.assertIn("idx_v", sql_info["schema_objects"]["indexes"])
            self.assertTrue(Path(f"{db_path}-wal").is_file(), "inspect_artifact destroyed -wal sidecar!")

            # 2. Sparse MatrixMarket (.mtx) + independent residual verifier
            A = sp.csc_matrix([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]])
            mmwrite(str(ws / "sys.mtx"), A)
            mtx_info = inspect_artifact("sys.mtx", workspace_root=ws)
            self.assertEqual(mtx_info["shape"], [3, 3])
            self.assertTrue(mtx_info["is_symmetric"])
            self.assertEqual(mtx_info["diag_dominant_frac"], 1.0)
            b = np.array([3.0, 2.0, 3.0])
            x_true = np.array([1.0, 1.0, 1.0])
            self.assertTrue(verify_sparse_linear_solution(ws / "sys.mtx", b, x_true)["passed"])
            self.assertFalse(verify_sparse_linear_solution(ws / "sys.mtx", b, np.array([0.0, 0.0, 0.0]))["passed"])

            # 3. MPS inspection + HiGHS MILP independent verifier
            mps_text = (
                "NAME          TINY\n"
                "ROWS\n"
                " N  OBJ\n"
                " L  C1\n"
                "COLUMNS\n"
                "    MARKER    'MARKER'                 'INTORG'\n"
                "    X1        OBJ       -3.0   C1       2.0\n"
                "    X2        OBJ       -2.0   C1       1.0\n"
                "    MARKER    'MARKER'                 'INTEND'\n"
                "RHS\n"
                "    RHS1      C1         3.0\n"
                "BOUNDS\n"
                " UP BND1      X1         1.0\n"
                " UP BND1      X2         1.0\n"
                "ENDATA\n"
            )
            (ws / "tiny.mps").write_text(mps_text, encoding="utf-8")
            mps_info = inspect_artifact("tiny.mps", workspace_root=ws)
            self.assertEqual(mps_info["num_vars"], 2)
            self.assertEqual(mps_info["num_integer_vars"], 2)
            self.assertEqual(mps_info["num_constraints"], 1)

            res_milp = milp(
                c=np.array([-3.0, -2.0]),
                integrality=np.array([1, 1]),
                bounds=Bounds([0.0, 0.0], [1.0, 1.0]),
                constraints=LinearConstraint(np.array([[2.0, 1.0]]), -np.inf, np.array([3.0])),
            )
            self.assertTrue(res_milp.success)
            m_ok = verify_milp_solution(
                c=[-3.0, -2.0],
                A_ub=[[2.0, 1.0]],
                b_ub=[3.0],
                bounds=[(0, 1), (0, 1)],
                integrality=[1, 1],
                assignment=res_milp.x,
                reference_objective=-5.0,
            )
            self.assertTrue(m_ok["passed"], m_ok)
            # Fractional assignment must fail integrality!
            m_bad = verify_milp_solution(
                c=[-3.0, -2.0],
                A_ub=[[2.0, 1.0]],
                b_ub=[3.0],
                bounds=[(0, 1), (0, 1)],
                integrality=[1, 1],
                assignment=[0.5, 1.0],
                reference_objective=-5.0,
            )
            self.assertFalse(m_bad["passed"])

            # 4. GeoJSON & GeoTIFF native readers
            gj = {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"name": "box"},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]],
                        },
                    }
                ],
            }
            (ws / "poly.geojson").write_text(json.dumps(gj), encoding="utf-8")
            gj_info = inspect_artifact("poly.geojson", workspace_root=ws)
            self.assertEqual(gj_info["feature_count"], 1)
            self.assertEqual(gj_info["invalid_geometry_count"], 0)
            self.assertGreater(gj_info["geodesic_area_km2"], 10000.0)

            arr = np.array([[10.0, -9999.0], [20.0, 30.0]], dtype=np.float32)
            with rasterio.open(
                ws / "dem.tif",
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(0.0, 2.0, 1.0, 1.0),
                nodata=-9999.0,
            ) as dst:
                dst.write(arr, 1)
            tif_info = inspect_artifact("dem.tif", workspace_root=ws)
            self.assertEqual(tif_info["crs"], "EPSG:4326")
            self.assertEqual(tif_info["nodata_pixels"], 1)
            self.assertAlmostEqual(tif_info["band1_valid_mean"], 20.0, places=4)

            # 5. Slice artifact + path-escape rejection
            sl = slice_artifact("tiny.mps", offset=0, length=16, encoding="utf-8", workspace_root=ws)
            self.assertIn("NAME", sl["data"])
            with self.assertRaises(ValueError):
                inspect_artifact("../escape.txt", workspace_root=ws)

            # 6. Live LargeRepoExecLoopEnv artifact.inspect & artifact.slice tool routing
            row = {
                "id": "large_repo_artifact_tool_test",
                "goal": "Inspect sys.mtx and submit.",
                "workspace_files": {
                    "sys.mtx": (ws / "sys.mtx").read_text(encoding="utf-8"),
                    "test_ok.py": "def test_pass():\n    assert 1 + 1 == 2\n",
                },
                "verifier": {
                    "kind": "large_repo_bugfix",
                    "test_cmd": [sys.executable, "-m", "pytest", "-q", "test_ok.py"],
                    "hidden_files": {"secret.mtx": (ws / "sys.mtx").read_text(encoding="utf-8")},
                },
            }
            with LargeRepoExecLoopEnv(row, max_turns=4) as env:
                s1 = env.step(format_tool_call("artifact.inspect", {"path": "sys.mtx"}))
                self.assertTrue(s1.tool_result["ok"], s1.tool_result)
                self.assertEqual(s1.tool_result["artifact"]["shape"], [3, 3])
                s2 = env.step(format_tool_call("artifact.slice", {"path": "sys.mtx", "offset": 0, "length": 14, "encoding": "utf-8"}))
                self.assertTrue(s2.tool_result["ok"], s2.tool_result)
                self.assertEqual(s2.tool_result["slice"]["data"], "%%MatrixMarket")
                # Hidden file must be denied!
                s3 = env.step(format_tool_call("artifact.inspect", {"path": "secret.mtx"}))
                self.assertFalse(s3.tool_result["ok"])

            # 7. Hardware waveform / RF / CAN artifact readers (VCD, Touchstone .s2p, DBC)
            (ws / "sim.vcd").write_text(
                "$timescale 1ns $end\n"
                "$scope module tb $end\n"
                "$var wire 1 ! clk $end\n"
                "$var wire 4 \" cnt $end\n"
                "$upscope $end\n"
                "$enddefinitions $end\n"
                "#0\n0!\nb0000 \"\n"
                "#5\n1!\nb0001 \"\n"
                "#10\n0!\nb0010 \"\n",
                encoding="utf-8",
            )
            vcd_info = inspect_artifact("sim.vcd", workspace_root=ws)
            self.assertEqual(vcd_info["kind"], "vcd")
            self.assertEqual(vcd_info["end_time"], 10)
            self.assertEqual(vcd_info["signals"]["tb.cnt"]["final_value"], "b0010")

            (ws / "filter.s2p").write_text(
                "# GHz S DB R 50\n"
                "1.0 -20.0 0.0 -0.5 -45.0 -0.5 -45.0 -20.0 0.0\n"
                "2.0 -15.0 0.0 -3.0 -90.0 -3.0 -90.0 -15.0 0.0\n",
                encoding="utf-8",
            )
            s2p_info = inspect_artifact("filter.s2p", workspace_root=ws)
            self.assertEqual(s2p_info["nports"], 2)
            self.assertAlmostEqual(s2p_info["s21_min_db"], -3.0, places=3)

            (ws / "bus.dbc").write_text(
                'VERSION ""\nNS_ :\nBS_:\nBU_: ECU1\n'
                'BO_ 256 MOTOR_STATUS: 8 ECU1\n'
                ' SG_ RPM : 0|16@1+ (0.25,0) [0|16383.75] "rpm" Vector__XXX\n'
                ' SG_ TEMP : 16|8@1- (1,0) [-128|127] "C" Vector__XXX\n',
                encoding="utf-8",
            )
            dbc_info = inspect_artifact("bus.dbc", workspace_root=ws)
            self.assertEqual(dbc_info["message_count"], 1)
            self.assertEqual(dbc_info["total_signals"], 2)


if __name__ == "__main__":
    unittest.main()
