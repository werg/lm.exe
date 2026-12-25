"""Unit tests for Stage 23s strictly-sound harness fixes."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest

_TRAINING_DIR = str(Path(__file__).resolve().parents[1])
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.numerical_opt_loop_env import KIND as NUM_KIND, NumericalOptLoopEnv
from tinker_multimodal.pseudo_notation import module_document


def _make_python_transform_row(
    empty_root: Path,
    *,
    starter_files: dict[str, str] | None = None,
    workspace_files: dict[str, str] | None = None,
    entry: str = "main.py",
) -> dict:
    empty = empty_root / "_empty_world"
    empty.mkdir(exist_ok=True)
    empty_sha = repo_snapshot.snapshot(empty)
    verifier: dict = {
        "kind": "repo_transform_cli",
        "workspace_files": workspace_files or {"main.py": "print(0)\n"},
        "target_contract": {
            "language": "python",
            "entry": entry,
            "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": []},
        },
        "public_cases": [
            {
                "argv": [],
                "stdin": base64.b64encode(b"4\n").decode(),
                "expected": {
                    "exit": 0,
                    "stdout": base64.b64encode(b"16\n").decode(),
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
    }
    if starter_files is not None:
        verifier["target_starter_files"] = starter_files
    return {
        "id": "unit-stage23s-transform",
        "prompt": "Square stdin integer.",
        "source_cmd": {
            "language": "python",
            "entry": "main.py",
            "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": []},
        },
        "verifier": verifier,
    }


def _make_pseudo_transform_row(
    *,
    starter_files: dict[str, str] | None = None,
    workspace_files: dict[str, str] | None = None,
) -> dict:
    verifier: dict = {
        "kind": "repo_transform_cli",
        "workspace_files": workspace_files or {"index.js": "module.exports = (x) => x;\n"},
        "target_contract": {
            "language": "lm.pseudo/1",
            "entry": "index.ir.json",
            "build_cmd": [],
            "run_interface": {"kind": "pseudo_apply", "exports": ["index(count)"]},
        },
        "public_cases": [{"counts": [1], "indices": [0]}],
        "private_cases": [{"counts": [2], "indices": [1]}],
    }
    if starter_files is not None:
        verifier["target_starter_files"] = starter_files
    return {
        "id": "unit-stage23s-pseudo",
        "prompt": "Emit lm.pseudo/1 IR module.",
        "source_entry": "index.js",
        "verifier": verifier,
    }


class TestStage23sHarnessFixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # Fix 1: rem == 1 missing-entry sabotage, 2x reminder, untested submit reminder
    # ------------------------------------------------------------------

    def test_rem_1_missing_entry_instructs_write_file_and_auto_grades(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_python_transform_row(Path(td), starter_files=None)
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=3
            ) as env:
                # Turn 1 (rem=2): read source
                r1 = env.step(format_tool_call("repo.read", {"path": "src://main.py"}))
                self.assertTrue(r1.tool_result["ok"])

                # Turn 2 (rem=1): dst://main.py is STILL MISSING -> must instruct <write_file>, NOT forbid tool calls!
                r2 = env.step(format_tool_call("repo.list", {}))
                self.assertTrue(r2.tool_result["ok"])
                hint = r2.tool_result.get("hint", "")
                self.assertIn("FINAL TURN NEXT and dst://main.py is STILL MISSING", hint)
                self.assertIn('<write_file path="dst://main.py">', hint)
                self.assertIn("auto-graded on turn limit", hint)
                self.assertNotIn("DO NOT emit `<tool_call>`", hint)

                # Turn 3 (final turn, rem=0): emit <write_file> -> auto-graded and passes!
                r3 = env.step(
                    '<write_file path="dst://main.py">\n'
                    "import sys\n"
                    "n = int(sys.stdin.read().strip())\n"
                    "print(n * n)\n"
                    "</write_file>"
                )
                self.assertTrue(r3.done)
                self.assertTrue(r3.passed, r3.metrics)
                self.assertTrue(r3.metrics.get("auto_graded_on_turn_limit"))
                self.assertGreaterEqual(r3.reward, 1.0)

    def test_rem_1_no_edit_on_starter_transform_env_vs_after_edit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Case A: starter file exists, but 0 edits applied -> rem == 1 instructs <write_file>
            row = _make_python_transform_row(Path(td), starter_files={"main.py": "print(0)\n"})
            with create_interactive_env(
                row, artifact_dir=Path(td) / "a", repo_store=Path(td) / "store_a", max_turns=2
            ) as env:
                r1 = env.step(format_tool_call("repo.read", {"path": "src://main.py"}))
                hint = r1.tool_result.get("hint", "")
                self.assertIn("FINAL TURN NEXT and dst://main.py has NOT been edited yet", hint)
                self.assertIn('<write_file path="dst://main.py">', hint)
                self.assertNotIn("DO NOT emit `<tool_call>`", hint)

            # Case B: dst://main.py exists AND valid edit was applied -> rem == 1 asks for final text
            with create_interactive_env(
                row, artifact_dir=Path(td) / "b", repo_store=Path(td) / "store_b", max_turns=2
            ) as env:
                r1 = env.step(
                    '<write_file path="dst://main.py">\n'
                    "import sys\nprint(int(sys.stdin.read().strip()) ** 2)\n"
                    "</write_file>"
                )
                self.assertTrue(r1.tool_result["ok"])
                hint = r1.tool_result.get("hint", "")
                self.assertIn("DO NOT emit `<tool_call>`", hint)

    def test_missing_entry_reminder_fires_twice_then_closes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_python_transform_row(Path(td), starter_files=None)
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=6
            ) as env:
                r1 = env.step("Submitting first attempt.")
                self.assertFalse(r1.done)
                self.assertIn("missing_required_entry: dst://main.py", r1.tool_result["error"])
                self.assertEqual(env._reminded_missing_entry, 1)

                r2 = env.step("Submitting second attempt.")
                self.assertFalse(r2.done)
                self.assertIn("missing_required_entry: dst://main.py", r2.tool_result["error"])
                self.assertEqual(env._reminded_missing_entry, 2)

                # Third attempt proceeds to final verification and closes episode
                r3 = env.step("Submitting third attempt.")
                self.assertTrue(r3.done)
                self.assertFalse(r3.passed)

    def test_untested_edits_before_submit_reminder_transform_and_numerical(self) -> None:
        good_code = "import sys\nn = int(sys.stdin.read().strip())\nprint(n * n)\n"
        with tempfile.TemporaryDirectory() as td:
            # 1) TransformRepoEnv: edit -> immediate submit with rem >= 2 -> 1-time reminder
            row = _make_python_transform_row(Path(td), starter_files=None)
            with create_interactive_env(
                row, artifact_dir=Path(td) / "t1", repo_store=Path(td) / "s1", max_turns=6
            ) as env:
                r1 = env.step(f'<write_file path="dst://main.py">\n{good_code}</write_file>')
                self.assertTrue(r1.tool_result["ok"])

                r2 = env.step("All done!")
                self.assertFalse(r2.done)
                self.assertIn("untested_edits_before_submit", r2.tool_result["error"])
                self.assertIn("repo.run_test", r2.tool_result["error"])
                self.assertTrue(env._reminded_run_test)

                # Second submit without testing is NOT blocked again -> grades and passes
                r3 = env.step("Submitting now.")
                self.assertTrue(r3.done)
                self.assertTrue(r3.passed, r3.metrics)

            # 2) TransformRepoEnv: edit -> repo.run_test -> submit -> NO reminder
            with create_interactive_env(
                row, artifact_dir=Path(td) / "t2", repo_store=Path(td) / "s2", max_turns=6
            ) as env:
                env.step(f'<write_file path="dst://main.py">\n{good_code}</write_file>')
                rt = env.step(format_tool_call("repo.run_test", {}))
                self.assertTrue(rt.tool_result["passed"])
                rf = env.step("All done after testing!")
                self.assertTrue(rf.done)
                self.assertTrue(rf.passed)
                self.assertFalse(env._reminded_run_test)

            # 3) TransformRepoEnv: edit on rem == 1 -> submit immediately does NOT trigger rem >= 2 reminder
            with create_interactive_env(
                row, artifact_dir=Path(td) / "t3", repo_store=Path(td) / "s3", max_turns=3
            ) as env:
                env.step(format_tool_call("repo.read", {"path": "src://main.py"}))
                env.step(f'<write_file path="dst://main.py">\n{good_code}</write_file>')
                rf = env.step("Submitting on final turn.")
                self.assertTrue(rf.done)
                self.assertTrue(rf.passed)

            # 4) NumericalOptLoopEnv also emits the 1-time reminder when rem >= 2
            num_row = _make_python_transform_row(Path(td), starter_files=None)
            num_row["verifier"]["kind"] = NUM_KIND
            num_row["verifier"]["numerical_opt"] = {"mode": "visual_residual_debug", "target_tol": 1e-6}
            with create_interactive_env(
                num_row, artifact_dir=Path(td) / "n1", repo_store=Path(td) / "sn1", max_turns=6
            ) as env:
                self.assertIsInstance(env, NumericalOptLoopEnv)
                env.step(f'<write_file path="dst://main.py">\n{good_code}</write_file>')
                r2 = env.step("Done without testing.")
                self.assertFalse(r2.done)
                self.assertIn("untested_edits_before_submit", r2.tool_result["error"])

    # ------------------------------------------------------------------
    # Fix 2: Expose jsonData(json) + gate ir_replace in TransformRepoEnv.reset()
    # ------------------------------------------------------------------

    def test_pseudo_prompt_exposes_jsondata_and_gates_ir_replace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Empty dst/ -> jsonData exposed, ir_replace NOT mentioned
            row_empty = _make_pseudo_transform_row(starter_files=None)
            with create_interactive_env(
                row_empty, artifact_dir=Path(td) / "e", repo_store=Path(td) / "se", max_turns=6
            ) as env:
                prompt = env.messages[0]["content"]
                self.assertIn("jsonData(json)", prompt)
                self.assertIn('["jsonData","[...]"]', prompt)
                self.assertNotIn("ir_replace", prompt)

            # Starter .ir.json in dst/ -> BOTH jsonData and ir_replace mentioned
            starter_ir = json.dumps({"format": "lm.pseudo/1", "notation": "positional", "body": []})
            row_seeded = _make_pseudo_transform_row(starter_files={"index.ir.json": starter_ir})
            with create_interactive_env(
                row_seeded, artifact_dir=Path(td) / "s", repo_store=Path(td) / "ss", max_turns=6
            ) as env:
                prompt = env.messages[0]["content"]
                self.assertIn("jsonData(json)", prompt)
                self.assertIn('["jsonData","[...]"]', prompt)
                self.assertIn("ir_replace", prompt)

    # ------------------------------------------------------------------
    # Fix 3: Reject string json_content & validate .ir.json on write
    # ------------------------------------------------------------------

    def test_json_content_rejects_string_and_accepts_object(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_python_transform_row(Path(td), starter_files=None)
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=8
            ) as env:
                bad = env.step(
                    format_tool_call(
                        "repo.edit",
                        {"edits": [{"file": "dst://data.json", "json_content": '{"a": 1}'}]},
                    )
                )
                self.assertFalse(bad.tool_result["ok"])
                self.assertIn("json_content requires a JSON object/array, not a string", bad.tool_result["error"])
                self.assertFalse((env.workspace_dir / "dst" / "data.json").exists())

                good = env.step(
                    format_tool_call(
                        "repo.edit",
                        {"edits": [{"file": "dst://data.json", "json_content": {"a": 1, "b": [2, 3]}}]},
                    )
                )
                self.assertTrue(good.tool_result["ok"], good.tool_result)
                self.assertEqual(json.loads((env.workspace_dir / "dst" / "data.json").read_text()), {"a": 1, "b": [2, 3]})

    def test_ir_json_write_validation_accepts_valid_and_rejects_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_pseudo_transform_row(starter_files=None)
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=16
            ) as env:
                # 1. Valid positional module with jsonData -> PASS
                valid_pos = {
                    "format": "lm.pseudo/1",
                    "notation": "positional",
                    "body": [
                        [
                            "define",
                            "lookup",
                            False,
                            [{"name": "i"}],
                            ["block", [["return", ["member", ["jsonData", "[10,20,30]"], ["get", "i"]]]]],
                        ]
                    ],
                }
                r_pos = env.step(
                    f'<write_file path="dst://index.ir.json">\n{json.dumps(valid_pos)}\n</write_file>'
                )
                self.assertTrue(r_pos.tool_result["ok"], r_pos.tool_result)

                # 2. Valid expanded object module with jsonData + named control -> PASS
                valid_obj = {
                    "format": "lm.pseudo/1",
                    "body": [
                        {
                            "op": "define",
                            "name": "f",
                            "arrow": False,
                            "params": [{"name": "x"}],
                            "body": {
                                "op": "block",
                                "body": [
                                    {
                                        "op": "return",
                                        "value": {"op": "jsonData", "json": '{"table":[1,2,3]}'},
                                    }
                                ],
                            },
                        }
                    ],
                }
                r_obj = env.step(
                    format_tool_call("repo.edit", {"edits": [{"file": "dst://index.ir.json", "json_content": valid_obj}]})
                )
                self.assertTrue(r_obj.tool_result["ok"], r_obj.tool_result)

                # 3. Valid compact module_document(ir) -> PASS
                compact_doc = module_document(valid_obj)
                r_cmp = env.step(
                    f'<write_file path="dst://index.ir.json">\n{json.dumps(compact_doc)}\n</write_file>'
                )
                self.assertTrue(r_cmp.tool_result["ok"], r_cmp.tool_result)

                # 4. Malformed define operand count -> REJECTED with actionable error
                bad_arity = {
                    "format": "lm.pseudo/1",
                    "notation": "positional",
                    "body": [["define", "broken", False, []]],
                }
                r_arity = env.step(
                    f'<write_file path="dst://index.ir.json">\n{json.dumps(bad_arity)}\n</write_file>'
                )
                self.assertFalse(r_arity.tool_result["ok"])
                self.assertIn("invalid_ir_in_dst://index.ir.json", r_arity.tool_result["error"])
                self.assertIn("Incorrect operand count for define", r_arity.tool_result["error"])

                # 5. Invalid lm.pseudo/1 envelope (missing body) -> REJECTED
                bad_env = {"format": "lm.pseudo/1", "not_body": []}
                r_env = env.step(
                    format_tool_call("repo.edit", {"edits": [{"file": "dst://index.ir.json", "json_content": bad_env}]})
                )
                self.assertFalse(r_env.tool_result["ok"])
                self.assertIn("invalid lm.pseudo/1 module envelope", r_env.tool_result["error"])

                # 6. Malformed jsonData payload string -> REJECTED
                bad_jd = {
                    "format": "lm.pseudo/1",
                    "notation": "positional",
                    "body": [["return", ["jsonData", "[1, 2, broken]"]]],
                }
                r_jd = env.step(
                    f'<write_file path="dst://index.ir.json">\n{json.dumps(bad_jd)}\n</write_file>'
                )
                self.assertFalse(r_jd.tool_result["ok"])
                self.assertIn("invalid JSON inside jsonData", r_jd.tool_result["error"])

                # 7. Unknown notation -> REJECTED
                bad_not = {"format": "lm.pseudo/1", "notation": "unknown_fmt", "body": []}
                r_not = env.step(
                    f'<write_file path="dst://index.ir.json">\n{json.dumps(bad_not)}\n</write_file>'
                )
                self.assertFalse(r_not.tool_result["ok"])
                self.assertIn("unknown module notation", r_not.tool_result["error"])

    # ------------------------------------------------------------------
    # Fix 4: 1-line large-file repo.read auto-pagination with nextCursor
    # ------------------------------------------------------------------

    def test_single_line_large_file_auto_delegates_to_mode_file_with_cursor(self) -> None:
        big_json = json.dumps({"values": list(range(5000))}, separators=(",", ":"))
        self.assertEqual(len(big_json.splitlines()), 1)
        self.assertGreater(len(big_json), 20_000)

        row = {
            "id": "unit-stage23s-big-single-line",
            "prompt": "Inspect data.json.",
            "verifier": {
                "kind": "large_repo_bugfix",
                "workspace_files": {
                    "src/data.json": big_json,
                    "src/normal.py": "\n".join(f"x_{i} = {i}" for i in range(10)) + "\n",
                },
                "test_cmd": "true",
            },
        }
        with LargeRepoExecLoopEnv(row, max_turns=20, max_output_chars=4000) as env:
            # Default repo.read on 1-line large file auto-delegates to mode="file" with nextCursor
            r1 = env.step(format_tool_call("repo.read", {"path": "src/data.json"}))
            p1 = r1.tool_result
            self.assertTrue(p1["ok"], p1)
            self.assertEqual(p1.get("mode"), "file")
            self.assertTrue(p1.get("truncated"))
            self.assertIsInstance(p1.get("nextCursor"), dict)
            self.assertIn("offset", p1["nextCursor"])

            # Walk through remaining pages using nextCursor WITHOUT needing to specify mode="file"
            chunks = [p1["content"]]
            cursor = p1["nextCursor"]
            steps = 0
            while cursor is not None:
                steps += 1
                self.assertLess(steps, 18)
                rk = env.step(format_tool_call("repo.read", {"path": "src/data.json", "cursor": cursor}))
                pk = rk.tool_result
                self.assertTrue(pk["ok"], pk)
                chunks.append(pk["content"])
                cursor = pk.get("nextCursor")
            self.assertEqual("".join(chunks), big_json)

            # Normal multi-line file (>3 lines) still uses default line-numbered view
            rn = env.step(format_tool_call("repo.read", {"path": "src/normal.py"}))
            self.assertTrue(rn.tool_result["ok"])
            self.assertEqual(rn.tool_result["total_lines"], 10)
            self.assertIn("  1 | x_0 = 0", rn.tool_result["content"])

    # ------------------------------------------------------------------
    # Fix 5: NumericalOptLoopEnv numeric_gap_hint fixes
    # ------------------------------------------------------------------

    def test_numerical_gap_hint_ulp_tol_extra_err_keys_and_sign_flip_note(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            row = _make_python_transform_row(Path(td))
            row["verifier"]["kind"] = NUM_KIND
            row["verifier"]["numerical_opt"] = {
                "mode": "ulp_stability_repair",
                "target_tol": 1e-6,
                "baseline_ulp": 1024.0,
            }
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=6
            ) as env:
                self.assertIsInstance(env, NumericalOptLoopEnv)

                # 1. max_ulp compared against max_ulp_tol (NOT masked by larger baseline_ulp=1024)
                s_ulp = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"max_ulp": 70.0, "max_ulp_tol": 32.0, "accuracy_passed": False},
                    },
                    is_public=True,
                )
                hint_ulp = s_ulp.get("numeric_gap_hint", "")
                self.assertIn("max_ulp=70.00 > max_ulp_tol=32.00", hint_ulp)

                # 2. Fallback to baseline_ulp when max_ulp_tol is absent
                s_fb = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"max_ulp": 2048.0, "accuracy_passed": False},
                    },
                    is_public=True,
                )
                self.assertIn("max_ulp=2048.00 > baseline_ulp=1024.00", s_fb.get("numeric_gap_hint", ""))

                # 3. max_abs_err and error keys are surfaced alongside rel_residual/l2_err/kkt_gap
                s_errs = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"max_abs_err": 2.5e-2, "error": 4.0e-3, "accuracy_passed": False},
                    },
                    is_public=True,
                )
                hint_errs = s_errs.get("numeric_gap_hint", "")
                self.assertIn("max_abs_err=2.500e-02 > target_tol=1.000e-06", hint_errs)
                self.assertIn("error=4.000e-03 > target_tol=1.000e-06", hint_errs)

                # 4. l2_err near 2.0 appends inverted-sign diagnostic note
                s_sign = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"l2_err": 1.998, "accuracy_passed": False},
                    },
                    is_public=True,
                )
                hint_sign = s_sign.get("numeric_gap_hint", "")
                self.assertIn("l2_err=1.998e+00 > target_tol=1.000e-06", hint_sign)
                self.assertIn("l2_err ≈ 2.0", hint_sign)
                self.assertIn("inverted sign", hint_sign)

                # 5. l2_err away from 2.0 does NOT append inverted-sign note
                s_nosign = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"l2_err": 0.42, "accuracy_passed": False},
                    },
                    is_public=True,
                )
                self.assertNotIn("inverted sign", s_nosign.get("numeric_gap_hint", ""))

                # 6. Private grading never emits numeric_gap_hint
                s_priv = env._apply_numerical_scoring(
                    {
                        "passed": False,
                        "numeric_metrics": {"max_ulp": 70.0, "max_ulp_tol": 32.0, "l2_err": 2.0},
                    },
                    is_public=False,
                )
                self.assertNotIn("numeric_gap_hint", s_priv)

    # ------------------------------------------------------------------
    # Fix 6: Surface top-level define signatures for large (>10 KB) starter .ir.json
    # ------------------------------------------------------------------

    def test_large_starter_ir_json_surfaces_top_level_define_signatures(self) -> None:
        # Build >10 KB positional starter IR and >10 KB object starter IR, plus small <10 KB IR
        pad = "x" * 11_000
        pos_large = json.dumps(
            {
                "format": "lm.pseudo/1",
                "notation": "positional",
                "body": [
                    [
                        "define",
                        "compileExpr",
                        False,
                        [{"name": "ast"}, {"name": "ctx"}],
                        ["block", [["return", ["literal", pad]]]],
                    ],
                    [
                        "define",
                        "emitOp",
                        False,
                        [{"properties": [{"key": "kind", "binding": {"name": "kind"}}]}, {"name": "out"}],
                        ["block", [["return", ["literal", None]]]],
                    ],
                ],
            }
        )
        obj_large = json.dumps(
            {
                "format": "lm.pseudo/1",
                "body": [
                    {
                        "op": "define",
                        "name": "foldConst",
                        "arrow": False,
                        "params": [{"name": "node"}],
                        "body": {"op": "block", "body": [{"op": "return", "value": {"op": "literal", "value": pad}}]},
                    }
                ],
            }
        )
        small_ir = json.dumps(
            {
                "format": "lm.pseudo/1",
                "notation": "positional",
                "body": [["define", "tinyHelper", False, [{"name": "z"}], ["block", []]]],
            }
        )
        self.assertGreater(len(pos_large), 10_240)
        self.assertGreater(len(obj_large), 10_240)
        self.assertLess(len(small_ir), 10_240)

        with tempfile.TemporaryDirectory() as td:
            row = _make_pseudo_transform_row(
                starter_files={
                    "compiler_helpers.ir.json": pos_large,
                    "object_helpers.ir.json": obj_large,
                    "small.ir.json": small_ir,
                }
            )
            with create_interactive_env(
                row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=6
            ) as env:
                prompt = env.messages[0]["content"]
                self.assertIn("Starter IR top-level define signatures:", prompt)
                self.assertIn("dst://compiler_helpers.ir.json: compileExpr(ast, ctx), emitOp({kind}, out)", prompt)
                self.assertIn("dst://object_helpers.ir.json: foldConst(node)", prompt)
                self.assertNotIn("tinyHelper(z)", prompt)


if __name__ == "__main__":
    unittest.main()
