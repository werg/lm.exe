"""Unit tests for Stage 7/8A LargeRepoEnv & TransformRepoEnv ergonomic hardening."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import unittest

from tinker_multimodal.multi_env import create_interactive_env


def _make_transform_row() -> dict:
    pub_in = base64.b64encode(b"4\n").decode()
    pub_out = base64.b64encode(b"16\n").decode()
    return {
        "id": "unit-ergo-transform",
        "prompt": "Square stdin integer in dst://main.py.",
        "source_cmd": {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {"main.py": "print(0)\n"},
            "target_contract": {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
            "public_cases": [{"argv": [], "stdin": pub_in, "expected": {"exit": 0, "stdout": pub_out, "stderr": "", "world_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}}],
            "private_cases": [{"argv": [], "stdin": base64.b64encode(b"5\n").decode(), "expected": {"exit": 0, "stdout": base64.b64encode(b"25\n").decode(), "stderr": "", "world_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}}],
        },
    }


class TestLargeRepoErgonomics(unittest.TestCase):
    def test_handover_aliases_auto_truncation_and_scratch_mem_persistence(self) -> None:
        row = _make_transform_row()
        with tempfile.TemporaryDirectory() as td:
            env = create_interactive_env(row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=20)
            try:
                # 1. scratch.mem works natively inside repo env (no more unknown_tool:scratch.mem!)
                r_set = env.step('<tool_call>\n{"name": "scratch.mem", "arguments": {"ops": [{"op": "set", "key": "plan", "value": "square n"}]}}\n</tool_call>')
                self.assertTrue(r_set.tool_result["ok"], r_set.tool_result)
                # 2. context.handover accepts `note` alias & auto-truncates >4000 chars instead of failing
                long_note = "A" * 4500
                r_ho = env.step(f'<tool_call>\n{{"name": "context.handover", "arguments": {{"note": "{long_note}"}}}}\n</tool_call>')
                self.assertTrue(r_ho.tool_result["ok"], r_ho.tool_result)
                self.assertTrue(r_ho.tool_result.get("note_truncated"))
                # 3. context.handover with empty dict synthesizes auto-checkpoint instead of hard-failing
                r_ho2 = env.step('<tool_call>\n{"name": "context.handover", "arguments": {}}\n</tool_call>')
                self.assertTrue(r_ho2.tool_result["ok"], r_ho2.tool_result)
                # 4. scratch.mem persists across handover
                r_get = env.step('<tool_call>\n{"name": "scratch.mem", "arguments": {"ops": [{"op": "get", "key": "plan"}]}}\n</tool_call>')
                self.assertTrue(r_get.tool_result["ok"])
                self.assertIn("square n", json.dumps(r_get.tool_result))
                # 5. repo.edit with harmless `old: ""` + `write_file` succeeds instead of structural error
                r_ed = env.step('<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"path": "dst://main.py", "old": "", "write_file": "import sys\\nn=int(sys.stdin.read().strip())\\nprint(n*n)\\n"}]}}\n</tool_call>')
                self.assertTrue(r_ed.tool_result["ok"], r_ed.tool_result)
                # 6. repo.run_test with harmless metadata (`{"verbose": true}`) runs public verification
                r_rt = env.step('<tool_call>\n{"name": "repo.run_test", "arguments": {"verbose": true}}\n</tool_call>')
                self.assertTrue(r_rt.tool_result["ok"], r_rt.tool_result)
                # 7. repo.run_test with custom shell `cmd` is STILL blocked for security!
                r_bad = env.step('<tool_call>\n{"name": "repo.run_test", "arguments": {"cmd": "rm -rf /"}}\n</tool_call>')
                self.assertFalse(r_bad.tool_result["ok"])
                # 8. repo.edit with old="" and new="..." creates a brand-new scratch file cleanly!
                r_new = env.step('<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"file": "scratch://fix.pseudo", "old": "", "new": "plan: square n\\n"}]}}\n</tool_call>')
                self.assertTrue(r_new.tool_result["ok"], r_new.tool_result)
                # 9. repo.edit with op="write" + json_content succeeds cleanly (Stage 8A fix!)
                r_json = env.step('<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"op": "write", "path": "dst://meta.json", "json_content": {"v": 1}}]}}\n</tool_call>')
                self.assertTrue(r_json.tool_result["ok"], r_json.tool_result)
                # 10. repo.edit with op="copy" + src/dst copies src:// -> dst:// cleanly!
                r_cp = env.step('<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"op": "copy", "src": "src://main.py", "dst": "dst://copied.py"}]}}\n</tool_call>')
                self.assertTrue(r_cp.tool_result["ok"], r_cp.tool_result)
                # 11. scratch.mem accepts path/content aliases (set + get)
                r_sm_alias = env.step('<tool_call>\n{"name": "scratch.mem", "arguments": {"op": "set", "path": "notes/a", "content": "ok"}}\n</tool_call>')
                self.assertTrue(r_sm_alias.tool_result["ok"], r_sm_alias.tool_result)
                r_sm_get = env.step('<tool_call>\n{"name": "scratch.mem", "arguments": {"op": "get", "path": "notes/a"}}\n</tool_call>')
                self.assertTrue(r_sm_get.tool_result["ok"], r_sm_get.tool_result)
                self.assertIn("ok", json.dumps(r_sm_get.tool_result))
                # 12. repo.edit with missing path returns actionable message instead of path_must_be_string
                r_help = env.step('<tool_call>\n{"name": "repo.edit", "arguments": {"edits": [{"op": "help"}]}}\n</tool_call>')
                self.assertFalse(r_help.tool_result["ok"])
                self.assertIn("missing_required_arg", json.dumps(r_help.tool_result))
            finally:
                env.close()

    def test_truncated_write_file_and_missing_entry_do_not_prematurely_terminate(self) -> None:
        row = _make_transform_row()
        with tempfile.TemporaryDirectory() as td:
            env = create_interactive_env(row, artifact_dir=Path(td), repo_store=Path(td) / "store", max_turns=8)
            try:
                # 1. Truncated mid-<write_file> must return actionable retry error, NOT prematurely end episode!
                r_trunc = env.step('<write_file path="dst://main.py">\nimport sys\n# cut off mid-write', truncated=True)
                self.assertFalse(r_trunc.done, "Truncated <write_file> should NOT terminate episode with remaining turns!")
                self.assertIn("turn_truncated_mid_write_file", str(r_trunc.tool_result.get("error") or ""))
                # 2. Premature plain-text submission when dst://main.py doesn't exist yet reminds once
                r_miss = env.step("I am done with the task.")
                self.assertFalse(r_miss.done, "Premature submit with missing dst://main.py should remind once!")
                self.assertIn("missing_required_entry", str(r_miss.tool_result.get("error") or ""))
                # 3. Writing dst://main.py, testing, and submitting triggers real grading (not missing_entry)!
                r_wf = env.step('<write_file path="dst://main.py">\nimport sys\nn=int(sys.stdin.read().strip())\nprint(n*n)\n</write_file>')
                self.assertTrue(r_wf.tool_result["ok"], r_wf.tool_result)
                env.step('<tool_call>\n{"name": "repo.run_test", "arguments": {}}\n</tool_call>')
                r_fin = env.step("Implemented dst://main.py.")
                self.assertTrue(r_fin.done and r_fin.metrics.get("submitted_final"), r_fin.metrics)
                self.assertNotIn("entry must identify", str(r_fin.metrics.get("reason") or ""))
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
