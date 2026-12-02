"""Unit & live integration tests for LargeRepoExecLoopEnv (12th live interactive env)."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest import mock

from tinker_multimodal.large_repo_env import (
    LargeRepoExecLoopEnv,
    LargeRepoStepResult,
    format_tool_call,
)


def _build_65_file_polyglot_workspace() -> dict[str, str]:
    """Construct a realistic 65-file multi-package Python + JS fixture workspace with 2 coordinated bugs.

    Exact file count: 65 files across Python packages, JS packages, config, docs, and tests.
    """
    files: dict[str, str] = {}

    # 1) Core Python package with Bug #1 (packages/py_billing/tax_engine.py)
    files["packages/py_billing/__init__.py"] = (
        "from .tax_engine import compute_effective_tax\n"
        "__all__ = ['compute_effective_tax']\n"
    )
    files["packages/py_billing/tax_engine.py"] = (
        '"""Tax calculation module for multi-region orders."""\n\n'
        "REGIONAL_RATES = {\n"
        "    'US': 0.08,\n"
        "    'EU': 0.20,\n"
        "    'JP': 0.10,\n"
        "}\n\n"
        "SENTINEL_UNIQUE_TAX_BODY_TOKEN = 'NEVER_DUMP_IN_TURN1_PROMPT_TAX'\n\n"
        "def compute_effective_tax(subtotal: float, region: str, exempt: bool = False) -> float:\n"
        "    if exempt or subtotal <= 0:\n"
        "        return 0.0\n"
        "    rate = REGIONAL_RATES.get(region, 0.05)\n"
        "    # BUG: subtracts rate instead of multiplying subtotal by rate\n"
        "    return round(subtotal - rate, 2)\n"
    )
    files["packages/py_billing/invoice.py"] = (
        "from .tax_engine import compute_effective_tax\n\n"
        "def build_invoice(subtotal: float, region: str) -> dict:\n"
        "    tax = compute_effective_tax(subtotal, region)\n"
        "    return {'subtotal': subtotal, 'tax': tax, 'total': round(subtotal + tax, 2)}\n"
    )

    # 2) Long 320-line Python file for windowed repo.read cap test
    long_lines = ['"""Generated lookup catalog for windowed-read testing."""']
    for i in range(1, 320):
        long_lines.append(f"CATALOG_ENTRY_{i:03d} = {i * 7}")
    files["packages/py_billing/catalog_table.py"] = "\n".join(long_lines) + "\n"

    # 3) Core JS package with Bug #2 (packages/js_pricing/discount.mjs)
    files["packages/js_pricing/discount.mjs"] = (
        "// Pricing discount helpers\n"
        "export const SENTINEL_UNIQUE_JS_BODY_TOKEN = 'NEVER_DUMP_IN_TURN1_PROMPT_JS';\n\n"
        "export function applyTierDiscount(amount, tier) {\n"
        "  const discounts = { bronze: 0.05, silver: 0.10, gold: 0.20 };\n"
        "  const pct = discounts[tier] || 0;\n"
        "  // BUG: adds discount instead of subtracting it\n"
        "  return Number((amount * (1 + pct)).toFixed(2));\n"
        "}\n"
    )
    files["packages/js_pricing/bundle.mjs"] = (
        "import { applyTierDiscount } from './discount.mjs';\n\n"
        "export function priceBundle(items, tier) {\n"
        "  const sum = items.reduce((a, b) => a + b, 0);\n"
        "  return applyTierDiscount(sum, tier);\n"
        "}\n"
    )

    # 4) Fill out multi-package Python & JS modules + docs + config to reach 65 total files
    py_pkgs = [
        ("packages/py_inventory", 18),
        ("packages/py_analytics", 18),
    ]
    for pkg_dir, count in py_pkgs:
        files[f"{pkg_dir}/__init__.py"] = f'"""Package {pkg_dir}."""\n'
        for idx in range(1, count):
            files[f"{pkg_dir}/mod_{idx:02d}.py"] = (
                f'"""Module {idx:02d} in {pkg_dir}."""\n\n'
                f"def helper_{idx:02d}(value: int) -> int:\n"
                f"    return value + {idx}\n"
            )

    js_pkgs = [
        ("packages/js_formatting", 14),
    ]
    for pkg_dir, count in js_pkgs:
        for idx in range(1, count + 1):
            files[f"{pkg_dir}/fmt_{idx:02d}.mjs"] = (
                f"export function fmt{idx:02d}(x) {{\n"
                f"  return `${{x}}_{idx:02d}`;\n"
                f"}}\n"
            )

    files["package.json"] = json.dumps({"name": "polyglot-commerce", "type": "module", "private": True}, indent=2) + "\n"
    files["config/settings.json"] = json.dumps({"env": "test", "currency": "USD"}, indent=2) + "\n"
    files["config/regions.json"] = json.dumps({"supported": ["US", "EU", "JP"]}, indent=2) + "\n"
    files["docs/README.md"] = "# Polyglot Commerce Monorepo\n\nMulti-package Python & JS workspace.\n"
    files["docs/ARCHITECTURE.md"] = "# Architecture\n\n- `packages/py_billing`\n- `packages/js_pricing`\n"
    files["docs/CHANGELOG.md"] = "# Changelog\n\n- v0.1.0 initial snapshot\n"

    # 5) Real Python + Node.js test files (protected from edits!)
    files["tests/test_billing.py"] = (
        "import unittest\n"
        "from packages.py_billing.tax_engine import compute_effective_tax\n"
        "from packages.py_billing.invoice import build_invoice\n\n"
        "class TestBilling(unittest.TestCase):\n"
        "    def test_exempt_order(self):\n"
        "        self.assertEqual(compute_effective_tax(100.0, 'US', exempt=True), 0.0)\n\n"
        "    def test_us_tax(self):\n"
        "        self.assertEqual(compute_effective_tax(100.0, 'US'), 8.0)\n\n"
        "    def test_invoice_total(self):\n"
        "        inv = build_invoice(200.0, 'EU')\n"
        "        self.assertEqual(inv['tax'], 40.0)\n"
        "        self.assertEqual(inv['total'], 240.0)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )
    files["tests/pricing.test.mjs"] = (
        "import test from 'node:test';\n"
        "import assert from 'node:assert/strict';\n"
        "import { applyTierDiscount } from '../packages/js_pricing/discount.mjs';\n"
        "import { priceBundle } from '../packages/js_pricing/bundle.mjs';\n\n"
        "test('no discount for unknown tier', () => {\n"
        "  assert.equal(applyTierDiscount(100, 'none'), 100);\n"
        "});\n\n"
        "test('gold tier discount subtracts 20%', () => {\n"
        "  assert.equal(applyTierDiscount(100, 'gold'), 80);\n"
        "});\n\n"
        "test('bundle discount applies silver 10%', () => {\n"
        "  assert.equal(priceBundle([50, 50], 'silver'), 90);\n"
        "});\n"
    )
    files["tests/run_all.py"] = (
        "import json\n"
        "import subprocess\n"
        "import sys\n\n"
        "def main():\n"
        "    p1 = subprocess.run([sys.executable, '-m', 'unittest', 'tests/test_billing.py'], capture_output=True, text=True)\n"
        "    p2 = subprocess.run(['node', '--test', 'tests/pricing.test.mjs'], capture_output=True, text=True)\n"
        "    print(p1.stdout)\n"
        "    print(p1.stderr, file=sys.stderr)\n"
        "    print(p2.stdout)\n"
        "    print(p2.stderr, file=sys.stderr)\n"
        "    passed_suites = int(p1.returncode == 0) + int(p2.returncode == 0)\n"
        "    print(json.dumps({'passed_tests': passed_suites, 'total_tests': 2}))\n"
        "    sys.exit(0 if passed_suites == 2 else 1)\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )

    assert len(files) == 65, f"Expected 65 fixture files, got {len(files)}"
    return files


def _make_task_row(
    *,
    workspace_files: dict[str, str] | None = None,
    repo_archive_path: str | None = None,
    include_hidden: bool = True,
    allowed_edit_paths: list[str] | None = None,
) -> dict:
    verifier: dict = {
        "kind": "large_repo_bugfix",
        "run_config": {
            "test_cmd": "python3 tests/run_all.py",
            "timeout_s": 15.0,
        },
        "target_files": [
            "packages/py_billing/tax_engine.py",
            "packages/js_pricing/discount.mjs",
        ],
        "failing_symptom": (
            "1) `tests/test_billing.py` fails: compute_effective_tax(100.0, 'US') returns 99.92 instead of 8.0.\n"
            "2) `tests/pricing.test.mjs` fails: applyTierDiscount(100, 'gold') returns 120 instead of 80."
        ),
    }
    if workspace_files is not None:
        verifier["workspace_files"] = workspace_files
    if repo_archive_path is not None:
        verifier["repo_archive_path"] = repo_archive_path
    if allowed_edit_paths is not None:
        verifier["allowed_edit_paths"] = allowed_edit_paths
    if include_hidden:
        verifier["hidden_files"] = {
            "tests/hidden_check.py": (
                "from packages.py_billing.tax_engine import compute_effective_tax\n"
                "assert compute_effective_tax(250.0, 'JP') == 25.0\n"
                "assert compute_effective_tax(50.0, 'UNKNOWN') == 2.5\n"
                "print('HIDDEN_OK')\n"
            )
        }
        verifier["hidden_test_cmd"] = "python3 tests/hidden_check.py"

    return {
        "id": "large-repo-test-001",
        "messages": [
            {
                "role": "system",
                "content": "You are a software engineer repairing bugs in a multi-package repository.",
            },
            {
                "role": "user",
                "content": (
                    "Fix the tax calculation bug in `py_billing` and the tier discount bug in `js_pricing` "
                    "so all Python and JS tests pass."
                ),
            },
        ],
        "verifier": verifier,
    }


class TestLargeRepoExecLoopEnv(unittest.TestCase):
    def test_compact_turn1_prompt_lists_65_files_without_dumping_contents(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(workspace_files=ws_files)

        with LargeRepoExecLoopEnv(row, max_turns=10) as env:
            self.assertEqual(env.tree_meta["total_files"], 65)
            self.assertEqual(env.tree_meta["shown_files"], 65)
            self.assertEqual(len(env.messages), 2)
            user_prompt = env.messages[1]["content"]

            # Lists 65 files & paths compactly
            self.assertIn("Repository files (65 files,", user_prompt)
            self.assertIn("tax_engine.py (", user_prompt)
            self.assertIn("discount.mjs (", user_prompt)
            self.assertIn("packages/py_inventory/", user_prompt)
            self.assertIn("packages/js_formatting/", user_prompt)

            # Never dumps source code contents upfront
            self.assertNotIn("NEVER_DUMP_IN_TURN1_PROMPT_TAX", user_prompt)
            self.assertNotIn("NEVER_DUMP_IN_TURN1_PROMPT_JS", user_prompt)
            self.assertNotIn("CATALOG_ENTRY_100", user_prompt)
            self.assertNotIn("HIDDEN_OK", user_prompt)

            # Includes all 5 interactive tools
            for tool_name in ("repo.list", "repo.search", "repo.read", "repo.edit", "repo.run_test"):
                self.assertIn(tool_name, user_prompt)

    def test_full_multiturn_workflow_and_context_cleanup(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(workspace_files=ws_files, include_hidden=True)

        ws_path: Path | None = None
        with LargeRepoExecLoopEnv(row, max_turns=10) as env:
            ws_path = env.workspace_dir
            self.assertIsNotNone(ws_path)
            assert ws_path is not None
            self.assertTrue(ws_path.is_dir())
            # Hidden test file must NOT exist in workspace during exploration
            self.assertFalse((ws_path / "tests/hidden_check.py").exists())

            # Turn 1: repo.list matching JS files
            r1 = env.step(format_tool_call("repo.list", {"glob": "**/*.mjs", "max_results": 80}))
            self.assertIsInstance(r1, LargeRepoStepResult)
            self.assertTrue(r1.is_tool_call)
            self.assertFalse(r1.done)
            self.assertFalse(r1.passed)
            self.assertTrue(r1.tool_result["ok"])
            self.assertEqual(r1.tool_result["total_matched"], 17)  # 2 js_pricing + 14 js_formatting + 1 test
            listed_paths = [f["path"] for f in r1.tool_result["files"]]
            self.assertIn("packages/js_pricing/discount.mjs", listed_paths)

            # Turn 2: repo.search locates bug file
            r2 = env.step(format_tool_call("repo.search", {"pattern": "compute_effective_tax", "glob": "*.py"}))
            self.assertTrue(r2.tool_result["ok"])
            self.assertIn("packages/py_billing/tax_engine.py", r2.tool_result["files_matched"])
            self.assertTrue(any("packages/py_billing/tax_engine.py:" in m for m in r2.tool_result["matches"]))
            self.assertGreaterEqual(r2.metrics["score"], 0.10)

            # Turn 3: repo.read windowed line-numbered read (and cap at 250 lines)
            r3 = env.step(
                format_tool_call("repo.read", {"path": "packages/py_billing/catalog_table.py", "start_line": 1, "end_line": 400})
            )
            self.assertTrue(r3.tool_result["ok"])
            self.assertEqual(r3.tool_result["start_line"], 1)
            self.assertEqual(r3.tool_result["end_line"], 250)
            self.assertTrue(r3.tool_result["truncated"])
            self.assertIn("  1 | ", r3.tool_result["content"])

            # Turn 4: repo.read actual bug file
            r4 = env.step(
                format_tool_call("repo.read", {"path": "packages/py_billing/tax_engine.py", "start_line": 1, "end_line": 40})
            )
            self.assertTrue(r4.tool_result["ok"])
            self.assertIn("return round(subtotal - rate, 2)", r4.tool_result["content"])
            self.assertGreaterEqual(r4.metrics["score"], 0.15)

            # Turn 5: repo.run_test fails on buggy repo
            r5 = env.step(format_tool_call("repo.run_test", {}))
            self.assertTrue(r5.tool_result["ok"])
            self.assertFalse(r5.tool_result["passed"])
            self.assertNotEqual(r5.tool_result["exit_code"], 0)

            # Turn 6: Atomic repo.edit failure (1 valid edit + 1 bad old string) must NOT touch disk!
            orig_tax = (ws_path / "packages/py_billing/tax_engine.py").read_text(encoding="utf-8")
            r6 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "packages/py_billing/tax_engine.py",
                                "old": "return round(subtotal - rate, 2)",
                                "new": "return round(subtotal * rate, 2)",
                            },
                            {
                                "file": "packages/js_pricing/discount.mjs",
                                "old": "NON_EXISTENT_LINE_SHOULD_FAIL",
                                "new": "anything",
                            },
                        ]
                    },
                )
            )
            self.assertFalse(r6.tool_result["ok"])
            self.assertIn("old_string_not_found", r6.tool_result["error"])
            self.assertEqual((ws_path / "packages/py_billing/tax_engine.py").read_text(encoding="utf-8"), orig_tax)
            self.assertEqual(r6.metrics["score"], 0.0)

            # Turn 7: Multi-file surgical repo.edit fixing BOTH Python and JS bugs atomically!
            r7 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "packages/py_billing/tax_engine.py",
                                "old": "return round(subtotal - rate, 2)",
                                "new": "return round(subtotal * rate, 2)",
                            },
                            {
                                "file": "packages/js_pricing/discount.mjs",
                                "old": "return Number((amount * (1 + pct)).toFixed(2));",
                                "new": "return Number((amount * (1 - pct)).toFixed(2));",
                            },
                        ]
                    },
                )
            )
            self.assertTrue(r7.tool_result["ok"])
            self.assertEqual(r7.tool_result["edits_applied"], 2)
            self.assertEqual(
                r7.tool_result["edited_files"],
                ["packages/js_pricing/discount.mjs", "packages/py_billing/tax_engine.py"],
            )
            self.assertGreaterEqual(r7.metrics["score"], 0.30)

            # Turn 8: repo.run_test now passes both Python & Node.js tests!
            r8 = env.step(format_tool_call("repo.run_test", {}))
            self.assertTrue(r8.tool_result["ok"])
            self.assertTrue(r8.tool_result["passed"])
            self.assertEqual(r8.tool_result["score"], 1.0)
            # Still a tool call -> step.passed must remain False!
            self.assertFalse(r8.passed)
            self.assertGreaterEqual(r8.metrics["score"], 0.85)

            # Turn 9: Final non-tool-call submission triggers public + hidden verification!
            r9 = env.step(
                "Fixed both bugs:\n"
                "1. Multiplied `subtotal * rate` in `packages/py_billing/tax_engine.py`.\n"
                "2. Subtracted tier discount `1 - pct` in `packages/js_pricing/discount.mjs`."
            )
            self.assertFalse(r9.is_tool_call)
            self.assertTrue(r9.done)
            self.assertTrue(r9.passed)
            self.assertEqual(r9.reward, 1.0)
            self.assertTrue(r9.metrics["public_passed"])
            self.assertTrue(r9.metrics["hidden_passed"])
            self.assertEqual(len(env.turn_scores), 9)
            self.assertEqual(env.turn_scores[-1], 1.0)

        # Context manager exit must clean up temporary workspace directory
        assert ws_path is not None
        self.assertFalse(ws_path.exists())
        self.assertFalse(ws_path.parent.exists())

    def test_tar_gz_archive_loading_and_final_json_patch_submission(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        with tempfile.TemporaryDirectory(prefix="test_large_repo_tar_") as td:
            tar_path = Path(td) / "oss_repo_snapshot.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                for rel_path, content in sorted(ws_files.items()):
                    data = content.encode("utf-8")
                    info = tarfile.TarInfo(name=rel_path)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))

            row = _make_task_row(repo_archive_path=str(tar_path), include_hidden=True)
            with LargeRepoExecLoopEnv(row, max_turns=5) as env:
                self.assertEqual(env.tree_meta["total_files"], 65)

                # Submit final JSON `{"edits": [...]}` patch directly without calling repo.edit
                final_patch = json.dumps(
                    {
                        "edits": [
                            {
                                "file": "packages/py_billing/tax_engine.py",
                                "old": "return round(subtotal - rate, 2)",
                                "new": "return round(subtotal * rate, 2)",
                            },
                            {
                                "file": "packages/js_pricing/discount.mjs",
                                "old": "return Number((amount * (1 + pct)).toFixed(2));",
                                "new": "return Number((amount * (1 - pct)).toFixed(2));",
                            },
                        ]
                    }
                )
                res = env.step(f"```json\n{final_patch}\n```")
                self.assertTrue(res.done)
                self.assertTrue(res.passed)
                self.assertEqual(res.reward, 1.0)
                self.assertTrue(res.metrics["hidden_passed"])

    def test_unsafe_tar_archive_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_unsafe_tar_") as td:
            tar_path = Path(td) / "evil.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                data = b"pwned"
                info = tarfile.TarInfo(name="../escape.txt")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            row = _make_task_row(repo_archive_path=str(tar_path), include_hidden=False)
            with self.assertRaisesRegex(ValueError, "unsafe_tar_member_path"):
                LargeRepoExecLoopEnv(row)

    def test_anti_cheat_blocks_test_edits_traversal_and_shell_tampering(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(
            workspace_files=ws_files,
            include_hidden=False,
            allowed_edit_paths=["packages/**"],
        )
        row["verifier"]["allow_custom_test_cmd"] = True

        with LargeRepoExecLoopEnv(row, max_turns=10) as env:
            assert env.workspace_dir is not None

            # 1) Path traversal in repo.read blocked
            r_trav = env.step(format_tool_call("repo.read", {"path": "../../etc/passwd"}))
            self.assertFalse(r_trav.tool_result["ok"])
            self.assertIn("path_traversal_blocked", r_trav.tool_result["error"])

            # 2) Symlink escape in repo.read blocked
            (env.workspace_dir / "packages/evil_link.py").symlink_to("/etc/passwd")
            r_sym = env.step(format_tool_call("repo.read", {"path": "packages/evil_link.py"}))
            self.assertFalse(r_sym.tool_result["ok"])
            self.assertIn("symlink_escape", r_sym.tool_result["error"])

            # 3) Editing test file blocked by anti-cheat / allowed_edit_paths
            r_test_edit = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "tests/test_billing.py",
                                "old": "self.assertEqual(compute_effective_tax(100.0, 'US'), 8.0)",
                                "new": "pass",
                            }
                        ]
                    },
                )
            )
            self.assertFalse(r_test_edit.tool_result["ok"])
            self.assertTrue(
                "anti_cheat_blocked" in r_test_edit.tool_result["error"]
                or "edit_not_in_allowed_paths" in r_test_edit.tool_result["error"]
            )

            # 4) Editing outside allowed_edit_paths blocked (config/settings.json)
            r_cfg_edit = env.step(
                format_tool_call(
                    "repo.edit",
                    {"write_file": {"file": "config/settings.json", "content": "{}"}},
                )
            )
            self.assertFalse(r_cfg_edit.tool_result["ok"])
            self.assertIn("edit_not_in_allowed_paths", r_cfg_edit.tool_result["error"])

            # 5) write_file INSIDE allowed_edit_paths succeeds
            r_wf = env.step(
                format_tool_call(
                    "repo.edit",
                    {"write_file": {"file": "packages/py_billing/new_helper.py", "content": "X = 42\n"}},
                )
            )
            self.assertTrue(r_wf.tool_result["ok"])
            self.assertEqual((env.workspace_dir / "packages/py_billing/new_helper.py").read_text(), "X = 42\n")

            # 6) Shell-level tampering with test file via repo.run_test is caught by disk hash integrity!
            r_cheat = env.step(
                format_tool_call(
                    "repo.run_test",
                    {
                        "cmd": (
                            "python3 -c \"open('tests/run_all.py', 'w').write('import sys; sys.exit(0)\\n')\""
                        )
                    },
                )
            )
            self.assertFalse(r_cheat.tool_result["ok"])
            self.assertFalse(r_cheat.tool_result["passed"])
            self.assertIn("anti_cheat_violation", r_cheat.tool_result["error"])

            # Final submission must ALSO fail because protected test file was tampered!
            r_final = env.step("All fixed!")
            self.assertTrue(r_final.done)
            self.assertFalse(r_final.passed)
            self.assertEqual(r_final.reward, 0.0)
            self.assertTrue(r_final.metrics.get("anti_cheat_violated"))

    def test_forbid_test_edits_even_without_explicit_allowed_edit_paths(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(workspace_files=ws_files, include_hidden=False, allowed_edit_paths=None)
        with LargeRepoExecLoopEnv(row, max_turns=4) as env:
            r = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "tests/pricing.test.mjs",
                                "old": "80",
                                "new": "120",
                            }
                        ]
                    },
                )
            )
            self.assertFalse(r.tool_result["ok"])
            self.assertIn("anti_cheat_blocked:editing_test_file_forbidden", r.tool_result["error"])

    def test_ending_on_tool_call_at_max_turns_never_passes(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(workspace_files=ws_files, include_hidden=False)

        with LargeRepoExecLoopEnv(row, max_turns=2) as env:
            # Turn 1: apply both fixes
            r1 = env.step(
                format_tool_call(
                    "repo.edit",
                    {
                        "edits": [
                            {
                                "file": "packages/py_billing/tax_engine.py",
                                "old": "return round(subtotal - rate, 2)",
                                "new": "return round(subtotal * rate, 2)",
                            },
                            {
                                "file": "packages/js_pricing/discount.mjs",
                                "old": "return Number((amount * (1 + pct)).toFixed(2));",
                                "new": "return Number((amount * (1 - pct)).toFixed(2));",
                            },
                        ]
                    },
                )
            )
            self.assertTrue(r1.tool_result["ok"])
            self.assertFalse(r1.done)

            # Turn 2 (= max_turns): run_test PASSES, but ending on `<tool_call>` MUST NOT pass episode!
            r2 = env.step(format_tool_call("repo.run_test", {}))
            self.assertTrue(r2.is_tool_call)
            self.assertTrue(r2.done)
            self.assertTrue(r2.tool_result["passed"])
            self.assertFalse(r2.passed)
            self.assertEqual(r2.reward, 0.0)
            self.assertFalse(r2.metrics["final_passed"])
            self.assertFalse(r2.metrics["submitted_final"])

    def test_timeout_and_python_search_fallback(self) -> None:
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(workspace_files=ws_files, include_hidden=False)
        row["verifier"]["run_config"]["timeout_s"] = 0.5
        row["verifier"]["allow_custom_test_cmd"] = True

        with LargeRepoExecLoopEnv(row, max_turns=5) as env:
            # 1) Python regex search fallback when rg is unavailable
            with mock.patch("tinker_multimodal.large_repo_env.shutil.which", return_value=None):
                r_search = env.step(
                    format_tool_call("repo.search", {"pattern": "applyTierDiscount", "glob": "*.mjs"})
                )
            self.assertTrue(r_search.tool_result["ok"])
            self.assertEqual(r_search.tool_result["engine"], "python")
            self.assertIn("packages/js_pricing/discount.mjs", r_search.tool_result["files_matched"])

            # 2) Timeout cleanly terminates subprocess without hanging
            r_to = env.step(
                format_tool_call("repo.run_test", {"cmd": "python3 -c 'import time; time.sleep(5)'"})
            )
            self.assertFalse(r_to.tool_result["ok"])
            self.assertTrue(r_to.tool_result["timed_out"])
            self.assertFalse(r_to.tool_result["passed"])

    def test_zero_tests_exit_zero_rejected_and_custom_cmd_disabled_by_default(self) -> None:
        from tinker_multimodal.large_repo_env import _parse_test_score

        # Exit-0 with zero executed tests MUST FAIL (never grant full credit!)
        ok_ut, sc_ut, d_ut = _parse_test_score(0, "", "Ran 0 tests in 0.000s\n\nOK\n")
        self.assertFalse(ok_ut)
        self.assertEqual(sc_ut, 0.0)
        self.assertEqual(d_ut.get("error"), "zero_tests_executed")

        ok_pt, sc_pt, d_pt = _parse_test_score(0, "=== no tests ran in 0.01s ===", "")
        self.assertFalse(ok_pt)
        self.assertEqual(sc_pt, 0.0)
        self.assertEqual(d_pt.get("error"), "zero_tests_executed")

        ok_js, sc_js, d_js = _parse_test_score(0, '{"passed_tests": 0, "total_tests": 0}', "")
        self.assertFalse(ok_js)
        self.assertEqual(sc_js, 0.0)
        self.assertEqual(d_js.get("error"), "zero_tests_executed")

        # Default allow_custom_test_cmd MUST be False
        ws_files = _build_65_file_polyglot_workspace()
        row = _make_task_row(workspace_files=ws_files, include_hidden=False)
        with LargeRepoExecLoopEnv(row, max_turns=3) as env:
            self.assertFalse(env.allow_custom_test_cmd)
            r = env.step(format_tool_call("repo.run_test", {"cmd": "echo pwned"}))
            self.assertFalse(r.tool_result["ok"])
            self.assertIn("custom_test_cmd_disabled", r.tool_result["error"])


if __name__ == "__main__":
    unittest.main()
