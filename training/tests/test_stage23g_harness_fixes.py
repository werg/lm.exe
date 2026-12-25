"""Unit tests for Stage 23g legitimate non-weakening harness fixes."""

from __future__ import annotations

import base64
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def _make_transform_row(empty_root: Path) -> dict:
    empty = empty_root / "_empty_world"
    empty.mkdir(exist_ok=True)
    empty_sha = repo_snapshot.snapshot(empty)
    pub_in = base64.b64encode(b"4\n").decode()
    pub_out = base64.b64encode(b"16\n").decode()
    return {
        "id": "unit-stage23g-transform",
        "prompt": "Square stdin integer in dst://main.py.",
        "source_cmd": {
            "language": "python",
            "entry": "main.py",
            "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": []},
        },
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {"main.py": "print(0)\n"},
            "target_starter_files": {"main.py": "print(0)\n"},
            "target_contract": {
                "language": "python",
                "entry": "main.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": []},
            },
            "public_cases": [
                {
                    "argv": [],
                    "stdin": pub_in,
                    "expected": {
                        "exit": 0,
                        "stdout": pub_out,
                        "stderr": "",
                        "world_sha256": empty_sha,
                    },
                }
            ],
            "private_cases": [
                {
                    "argv": [],
                    "stdin": base64.b64encode(b"5\n").decode(),
                    "expected": {
                        "exit": 0,
                        "stdout": base64.b64encode(b"25\n").decode(),
                        "stderr": "",
                        "world_sha256": empty_sha,
                    },
                }
            ],
        },
    }


def _make_large_repo_row() -> dict:
    return {
        "id": "unit-stage23g-largerepo",
        "prompt": "Fix add(a, b) in src/math_ops.py.",
        "verifier": {
            "kind": "large_repo_bugfix",
            "workspace_files": {
                "src/math_ops.py": "def add(a, b):\n    return a - b\n",
                "tests/test_math.py": "from src.math_ops import add\nassert add(2, 3) == 5\n",
            },
            "test_cmd": "python3 tests/test_math.py",
        },
    }


class TestStage23gHarnessFixes(unittest.TestCase):
    def test_unchanged_workspace_run_test_loop_breaker_transform_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_transform_row(Path(td))
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=12
            ) as env:
                # Turn 1: pre-edit baseline repo.run_test works normally!
                r1 = env.step(format_tool_call("repo.run_test", {}))
                self.assertTrue(r1.tool_result["ok"], r1.tool_result)
                self.assertFalse(r1.tool_result["passed"])
                self.assertFalse(env.loop_detected)
                self.assertEqual(env._consecutive_unchanged_run_tests, 0)

                # Turn 2: duplicate repo.run_test with zero edits to dst:// is blocked
                r2 = env.step(format_tool_call("repo.run_test", {}))
                self.assertFalse(r2.tool_result["ok"])
                self.assertEqual(r2.tool_result["error"], "duplicate_run_test_no_edits_since_last_test")
                self.assertIn("dst:// has NOT changed", r2.tool_result["message"])
                self.assertIn('<write_file path="dst://...">', r2.tool_result["message"])
                self.assertEqual(env._consecutive_unchanged_run_tests, 1)
                self.assertFalse(env.loop_detected)

                # Turn 3: writing only to scratch:// does NOT change dst:// or reset counter
                r3 = env.step('<write_file path="scratch://note.txt">\njust a note\n</write_file>')
                self.assertTrue(r3.tool_result["ok"])
                self.assertEqual(env._consecutive_unchanged_run_tests, 1)

                # Turn 4: 3rd unchanged repo.run_test -> _consecutive_unchanged_run_tests == 2 -> loop_detected!
                r4 = env.step(format_tool_call("repo.run_test", {}))
                self.assertFalse(r4.tool_result["ok"])
                self.assertEqual(r4.tool_result["error"], "duplicate_run_test_no_edits_since_last_test")
                self.assertEqual(env._consecutive_unchanged_run_tests, 2)
                self.assertTrue(env.loop_detected)
                self.assertTrue(r4.metrics["loop_detected"])

                # Turn 5: editing dst:// resets _consecutive_unchanged_run_tests and allows repo.run_test again
                r5 = env.step(
                    '<write_file path="dst://main.py">\n'
                    "import sys\n"
                    "n = int(sys.stdin.read().strip())\n"
                    "print(n * n)\n"
                    "</write_file>"
                )
                self.assertTrue(r5.tool_result["ok"])
                self.assertEqual(env._consecutive_unchanged_run_tests, 0)

                # Turn 6: repo.run_test runs cleanly on the new dst:// tree and passes!
                r6 = env.step(format_tool_call("repo.run_test", {}))
                self.assertTrue(r6.tool_result["ok"], r6.tool_result)
                self.assertTrue(r6.tool_result["passed"])

    def test_consecutive_identical_tool_errors_mark_loop_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_transform_row(Path(td))
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=8
            ) as env:
                bad_call = format_tool_call("repo.read", {"path": "src://does_not_exist.py"})
                r1 = env.step(bad_call)
                self.assertFalse(r1.tool_result["ok"])
                self.assertFalse(env.loop_detected)

                # Second consecutive identical failing (tool_name, args_json, error) flags loop_detected
                r2 = env.step(bad_call)
                self.assertFalse(r2.tool_result["ok"])
                self.assertTrue(env.loop_detected)
                self.assertTrue(r2.metrics["loop_detected"])

    def test_repo_edit_find_search_replace_replacement_aliases(self) -> None:
        row = _make_large_repo_row()
        with LargeRepoExecLoopEnv(row, max_turns=10) as env:
            # 1) Batch edit with find/replace
            r1 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "src/math_ops.py",
                                "find": "return a - b",
                                "replace": "return a * b",
                            }
                        ]
                    },
                )
            )
            self.assertTrue(r1.tool_result["ok"], r1.tool_result)

            # 2) Batch edit with search/replacement
            r2 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "src/math_ops.py",
                                "search": "return a * b",
                                "replacement": "return a + b",
                            }
                        ]
                    },
                )
            )
            self.assertTrue(r2.tool_result["ok"], r2.tool_result)

            # 3) Precedence: explicit old/new wins over find/replace if both somehow present
            r3 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "file": "src/math_ops.py",
                        "old": "return a + b",
                        "new": "return (a + b)",
                        "find": "NONEXISTENT",
                        "replace": "BAD",
                    },
                )
            )
            self.assertTrue(r3.tool_result["ok"], r3.tool_result)

            # 4) Single-file shorthand with find/replacement
            r4 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "file": "src/math_ops.py",
                        "find": "return (a + b)",
                        "replacement": "return a + b",
                    },
                )
            )
            self.assertTrue(r4.tool_result["ok"], r4.tool_result)

            # 5) Verify tests pass now!
            r5 = env.step(format_tool_call("repo.run_test", {}))
            self.assertTrue(r5.tool_result["ok"], r5.tool_result)
            self.assertTrue(r5.tool_result["passed"])

    def test_unified_ir_json_and_bare_path_write_tips_strict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_transform_row(Path(td))
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=8
            ) as env:
                # 1) invalid_json_in_dst:// recommends <write_file path="dst://..."> instead of giant inline json_content
                r_bad_json = env.step(
                    format_tool_call(
                        "repo.edit",
                        {"edits": [{"file": "dst://index.ir.json", "content": '{"broken": 1 2}'}]},
                    )
                )
                self.assertFalse(r_bad_json.tool_result["ok"])
                err_json = r_bad_json.tool_result["error"]
                self.assertIn("invalid_json_in_dst://index.ir.json", err_json)
                self.assertIn('<write_file path="dst://index.ir.json">', err_json)
                self.assertIn("instead of giant inline json_content inside <tool_call>", err_json)

                # 2) Bare relative path outside dst or scratch is STILL strictly rejected with actionable dst:// hint
                r_bare = env.step('<write_file path="main.py">\nprint(42)\n</write_file>')
                self.assertFalse(r_bare.tool_result["ok"])
                err_bare = r_bare.tool_result["error"]
                self.assertEqual(
                    err_bare,
                    'edit[0]: target edit outside dst or scratch: main.py. Use path=\'dst://main.py\' (e.g. <write_file path="dst://main.py">).',
                )
                # Confirm bare path was NOT written to workspace root or dst/
                assert env.workspace_dir is not None
                self.assertFalse((env.workspace_dir / "main.py").exists())
                self.assertEqual((env.workspace_dir / "dst" / "main.py").read_text(), "print(0)\n")


if __name__ == "__main__":
    unittest.main()
