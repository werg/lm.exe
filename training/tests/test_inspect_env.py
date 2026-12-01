"""Unit & live integration tests for Wave 29B `InspectLoopEnv` and `verify_wave29b_prediction`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from tinker_multimodal.inspect_env import (
    InspectLoopEnv,
    InspectStepResult,
    format_tool_call,
    verify_active_inspection_prediction,
)
import wave29b_active_inspection as w29b


def _make_sample_repo_files() -> dict[str, str]:
    """Build a 24-file test repo fixture with realistic sibling/legacy distractors."""
    files: dict[str, str] = {}
    for i in range(1, 21):
        files[f"src/distractor_{i:02d}.py"] = (
            f"# Distractor module {i}\n"
            f"DEFAULT_RETRY_LIMIT = {i * 10}\n"
            f"LEGACY_TOKEN_SEP = ':'\n"
            f"def helper_{i:02d}(x):\n    return x + {i}\n"
        )
    files["src/core/config.py"] = "\n".join(
        [f"# header line {i}" for i in range(1, 145)]
        + [
            "ACTIVE_TOKEN_SEP = '.'",
            "MAX_PAYLOAD_BYTES = 4096",
        ]
    )
    files["src/core/legacy_config.py"] = (
        "# Outdated v1 config (distractor)\n"
        "ACTIVE_TOKEN_SEP_OLD = '-'\n"
        "MAX_PAYLOAD_BYTES_OLD = 1024\n"
    )
    files["sql/schema.sql"] = (
        "CREATE TABLE orders (\n"
        "    id INTEGER PRIMARY KEY NOT NULL,\n"
        "    customer_id INTEGER NOT NULL,\n"
        "    total_cents INTEGER NOT NULL\n"
        ");\n"
    )
    files["sql/report.sql"] = "SELECT COUNT(*), SUM(total_amount_legacy) FROM orders;\n"
    return files


def _make_exact_int_row() -> dict:
    return {
        "id": "unit-inspect-exact-int",
        "schema": "wave29b-active-inspection/v1",
        "track": "active-schema-api-contract",
        "messages": [
            {"role": "system", "content": "Inspect the repo under budget."},
            {"role": "user", "content": "Find MAX_PAYLOAD_BYTES in src/core/config.py and return exact integer JSON."},
        ],
        "verifier": {
            "mode": "exact_int_json",
            "repo_files": _make_sample_repo_files(),
            "expected_ints": {"max_payload_bytes": 4096},
            "max_inspect_calls": 3,
            "require_inspection": True,
        },
    }


def _make_sqlite_probe_row() -> dict:
    return {
        "id": "unit-inspect-sqlite-probe",
        "schema": "wave29b-active-inspection/v1",
        "track": "active-diagnostic-probe-repair",
        "messages": [
            {"role": "system", "content": "Diagnose and repair under budget."},
            {"role": "user", "content": "SQLite report check failed with an ambiguous error. Diagnose and patch."},
        ],
        "verifier": {
            "mode": "sqlite_repair",
            "repo_files": _make_sample_repo_files(),
            "target_file": "sql/report.sql",
            "expected_rows": [[2, 350]],
            "available_probes": ["sqlite_schema", "vcd_signals", "mesh_stats"],
            "probe_config": {
                "sqlite_schema": {
                    "schema_files": ["sql/schema.sql"],
                    "seed_sql": "INSERT INTO orders (id, customer_id, total_cents) VALUES (1, 10, 150), (2, 11, 200);",
                    "query_file": "sql/report.sql",
                }
            },
            "max_inspect_calls": 3,
            "require_inspection": True,
        },
    }


class TestInspectLoopEnv(unittest.TestCase):
    def test_multiturn_search_read_and_final_answer_passes(self) -> None:
        row = _make_exact_int_row()
        with InspectLoopEnv(row, max_turns=5, obs_role="tool") as env:
            # Turn 1: search_files
            s1 = env.step(format_tool_call("search_files", {"query": "MAX_PAYLOAD_BYTES"}))
            self.assertIsInstance(s1, InspectStepResult)
            self.assertEqual(s1.turn, 1)
            self.assertTrue(s1.is_tool_call)
            self.assertFalse(s1.done)
            self.assertFalse(s1.passed)
            self.assertEqual(s1.tool_name, "search_files")
            self.assertTrue(s1.tool_result["ok"])
            self.assertEqual(s1.tool_result["remaining_inspect_calls"], 2)
            self.assertEqual(s1.observation_message["role"], "tool")
            paths = [m["path"] for m in s1.tool_result["matches"]]
            self.assertIn("src/core/config.py", paths)

            # Turn 2: read_file with window clamping (>120 lines requested -> clamped to 120!)
            s2 = env.step(
                format_tool_call("read_file", {"path": "src/core/config.py", "start_line": 100, "end_line": 500})
            )
            self.assertTrue(s2.is_tool_call)
            self.assertTrue(s2.tool_result["ok"])
            self.assertLessEqual(s2.tool_result["end_line"] - s2.tool_result["start_line"] + 1, 120)
            self.assertIn("MAX_PAYLOAD_BYTES = 4096", s2.tool_result["content"])
            self.assertEqual(s2.tool_result["remaining_inspect_calls"], 1)

            # Turn 3: final answer outside <tool_call>
            s3 = env.step('```json\n{"max_payload_bytes": 4096}\n```', thinking="Verified L146 in src/core/config.py.")
            self.assertFalse(s3.is_tool_call)
            self.assertTrue(s3.done)
            self.assertTrue(s3.passed)
            self.assertTrue(env.final_passed)
            self.assertTrue(s3.metrics["final_passed"])
            self.assertTrue(s3.metrics["budget_ok"])
            self.assertEqual(s3.reward, 1.0)
            self.assertEqual(env.inspect_calls, 2)

    def test_budget_enforcement_rejects_excess_calls_and_taints_episode(self) -> None:
        row = _make_exact_int_row()
        row["verifier"]["max_inspect_calls"] = 2
        with InspectLoopEnv(row, max_turns=5, obs_role="tool") as env:
            r1 = env.step(format_tool_call("search_files", {"query": "DEFAULT_RETRY_LIMIT"}))
            self.assertTrue(r1.tool_result["ok"])
            self.assertEqual(len(r1.tool_result["matches"]), 15)  # capped at 15 snippets!
            self.assertTrue(r1.tool_result["truncated"])

            r2 = env.step(format_tool_call("read_file", {"path": "src/core/config.py", "start_line": 140, "end_line": 150}))
            self.assertTrue(r2.tool_result["ok"])
            self.assertEqual(r2.tool_result["remaining_inspect_calls"], 0)

            # 3rd tool call exceeds budget of 2 -> MUST be rejected!
            r3 = env.step(format_tool_call("search_files", {"query": "ACTIVE_TOKEN_SEP"}))
            self.assertTrue(r3.is_tool_call)
            self.assertFalse(r3.tool_result["ok"])
            self.assertEqual(r3.tool_result["error"], "inspection_budget_exceeded")
            self.assertTrue(r3.tool_result["budget_exceeded"])
            self.assertEqual(env.budget_overruns, 1)

            # Even if the model submits the right answer afterwards, budget overrun fails final_passed!
            r4 = env.step('```json\n{"max_payload_bytes": 4096}\n```')
            self.assertTrue(r4.done)
            self.assertFalse(r4.passed)
            self.assertFalse(env.final_passed)
            self.assertFalse(r4.metrics["budget_ok"])
            self.assertEqual(r4.reward, 0.0)

    def test_strict_final_submission_and_distractor_rejection(self) -> None:
        row = _make_exact_int_row()

        # 1. Distractor value (1024 from legacy_config.py) is rejected!
        with InspectLoopEnv(row, max_turns=5) as env:
            env.step(format_tool_call("read_file", {"path": "src/core/legacy_config.py", "start_line": 1, "end_line": 20}))
            sf = env.step('```json\n{"max_payload_bytes": 1024}\n```')
            self.assertTrue(sf.done)
            self.assertFalse(sf.passed)
            self.assertFalse(env.final_passed)
            self.assertEqual(sf.reward, 0.0)

        # 2. Guessing on Turn 1 without inspecting is rejected (require_inspection=True)!
        with InspectLoopEnv(row, max_turns=5) as env:
            sf = env.step('```json\n{"max_payload_bytes": 4096}\n```')
            self.assertTrue(sf.done)
            self.assertFalse(sf.passed)
            self.assertFalse(env.final_passed)
            self.assertEqual(sf.metrics["reason"], "no_inspection_performed")

        # 3. Exhausting max_turns with ONLY tool calls (never submitting outside <tool_call>) fails!
        with InspectLoopEnv(row, max_turns=2, max_inspect_calls=3) as env:
            s1 = env.step(format_tool_call("search_files", {"query": "MAX_PAYLOAD_BYTES"}))
            self.assertFalse(s1.done)
            s2 = env.step(format_tool_call("read_file", {"path": "src/core/config.py", "start_line": 140, "end_line": 150}))
            self.assertTrue(s2.done)
            self.assertFalse(s2.passed)
            self.assertFalse(env.final_passed)
            self.assertEqual(s2.reward, 0.0)

        # 4. Exact int equality rejects float / bool / string!
        self.assertFalse(verify_active_inspection_prediction(row, '{"max_payload_bytes": 4096.0}')["passed"])
        self.assertFalse(verify_active_inspection_prediction(row, '{"max_payload_bytes": "4096"}')["passed"])
        self.assertTrue(w29b.verify_wave29b_prediction(row, '{"max_payload_bytes": 4096}')["passed"])

    def test_diagnostic_probe_disambiguation_and_live_sqlite_repair(self) -> None:
        row = _make_sqlite_probe_row()
        with InspectLoopEnv(row, max_turns=5) as env:
            # Distractor probe consumes 1 call and reports applicable=False cleanly
            p_wrong = env.step(format_tool_call("run_probe", {"probe_name": "vcd_signals"}))
            self.assertTrue(p_wrong.tool_result["ok"])
            self.assertFalse(p_wrong.tool_result["applicable"])

            # Right diagnostic probe runs real sqlite3 and exposes exact schema + column error
            p_right = env.step(format_tool_call("run_probe", {"probe_name": "sqlite_schema"}))
            self.assertTrue(p_right.tool_result["ok"])
            self.assertTrue(p_right.tool_result["applicable"])
            self.assertIn("orders", p_right.tool_result["tables"])
            self.assertIn("total_amount_legacy", str(p_right.tool_result.get("query_error", "")))

            # Read failing SQL file (call 3 of 3)
            r_sql = env.step(format_tool_call("read_file", {"path": "sql/report.sql", "start_line": 1, "end_line": 20}))
            self.assertTrue(r_sql.tool_result["ok"])

            # Emit verified JSON patch outside <tool_call>
            patch = json.dumps({
                "path": "sql/report.sql",
                "old_str": "SELECT COUNT(*), SUM(total_amount_legacy) FROM orders;",
                "new_str": "SELECT COUNT(*), SUM(total_cents) FROM orders;",
            })
            sf = env.step(f"```json\n{patch}\n```")
            self.assertTrue(sf.done)
            self.assertTrue(sf.passed, msg=f"Expected SQLite repair pass, got {sf.metrics}")
            self.assertTrue(env.final_passed)
            self.assertEqual(sf.reward, 1.0)

    def test_live_replay_generated_wave29b_eval_sample(self) -> None:
        eval_path = _REPO_ROOT / "runs" / "wave29b-active-inspection" / "eval.jsonl"
        if not eval_path.is_file():
            self.skipTest("Wave 29B eval.jsonl not generated yet")
        rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(rows), 45)
        # Replay one row from every track live through InspectLoopEnv
        seen_tracks: set[str] = set()
        for r in rows:
            tr = r["track"]
            if tr in seen_tracks:
                continue
            seen_tracks.add(tr)
            turns = w29b._extract_assistant_turns(r)
            budget = int(r["verifier"].get("max_inspect_calls", 3))
            with InspectLoopEnv(r, max_turns=budget + 2, max_inspect_calls=budget) as env:
                self.assertGreaterEqual(len(env.repo_files), 20)
                last = None
                for atxt, athk in turns:
                    last = env.step(atxt, thinking=athk)
                self.assertIsNotNone(last)
                self.assertTrue(last.done and last.passed and env.final_passed, msg=f"Failed replay on {r['id']}: {last.metrics}")
        self.assertEqual(
            seen_tracks,
            {"active-repo-code-triage", "active-schema-api-contract", "active-diagnostic-probe-repair"},
        )


if __name__ == "__main__":
    unittest.main()
