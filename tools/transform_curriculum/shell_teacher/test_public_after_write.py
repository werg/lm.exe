import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

from paged_prompt import handoff
from project import has_current_public_pass, native_public, validate_public_history
from record import recover_shell, repo_snapshot, save, shell
from sample_shell import public_after_write_mode, shell_feedback


class PublicAfterWrite(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.session = Path(temp.name)
        self.work = self.session / "work"
        self.work.mkdir()
        self.row = {"verifier": {"target_contract": {"language": "go"}, "public_cases": [{"id": "public"}],
                                 "private_cases": [{"id": "concealed"}]}}
        save(self.session / "row.private.json", self.row)
        self.state = {"events": [], "initial": repo_snapshot.snapshot(self.work, self.session / "trees"),
                      "public_after_write": True}
        save(self.session / "state.json", self.state)

    def invoke_shell(self, file_contents=None, exit_code=0):
        def invoke(*args, **kwargs):
            if file_contents is not None:
                (self.work / "module.go").write_text(file_contents)
            return exit_code, b"shell output", b"", 0.1

        before = self.state["events"][-1]["after"] if self.state["events"] else self.state["initial"]
        with (patch("record.sys.stdin", SimpleNamespace(buffer=io.BytesIO(b"shell command"))),
              patch("record.sys.stdout", SimpleNamespace(buffer=io.BytesIO())),
              patch("record.sys.stderr", SimpleNamespace(buffer=io.BytesIO())),
              patch("record.compiler_mounts", return_value=[]), patch("record.shutil.which", return_value=None),
              patch("record.invoke", side_effect=invoke)):
            self.assertEqual(shell(self.session, self.state, before), exit_code)

    def test_only_tree_changes_run_public_even_with_nonzero_exit(self):
        passed = {"passed": True, "reason": "ok"}
        failed = {"passed": False, "reason": "semantic_mismatch", "case_index": 0}
        with patch("project.native_public", side_effect=[passed, failed]) as public:
            self.invoke_shell()
            self.invoke_shell("first edit", exit_code=1)
            self.invoke_shell("first edit")
            self.invoke_shell("second edit")
        self.assertEqual(public.call_count, 2)
        state = json.loads((self.session / "state.json").read_bytes())
        validate_public_history(state)
        initial, first, no_op, second = state["events"]
        self.assertNotIn("public", initial)
        self.assertNotIn("public", no_op)
        self.assertEqual(first["public"], passed)
        self.assertEqual(second["public"], failed)
        self.assertTrue(has_current_public_pass(state, first["after"]))
        self.assertFalse(has_current_public_pass(state, second["after"]))
        log = repo_snapshot.load_json(self.session / "logs", first["transcript"])
        self.assertEqual(shell_feedback(log, first),
                         {"exit": 1, "stdout": "shell output", "stderr": "",
                          "public_trigger": "after_write", "public": passed})
        previous_window = handoff(self.session, state, 3)["last_public_check"]
        latest_window = handoff(self.session, state, 4)["last_public_check"]
        self.assertTrue(previous_window["passed"])
        self.assertTrue(previous_window["current_tree"])
        self.assertEqual(latest_window["trigger"], "after_write")
        self.assertFalse(latest_window["passed"])
        self.assertTrue(latest_window["current_tree"])

    def test_interruption_during_public_check_cannot_commit_unchecked_write(self):
        with patch("project.native_public", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke_shell("uncommitted edit")
        self.assertEqual(self.state["events"], [])
        self.assertTrue((self.session / "pending.json").is_file())
        recover_shell(self.session, self.state)
        self.assertEqual(repo_snapshot.snapshot(self.work), self.state["initial"])
        self.assertFalse((self.session / "pending.json").exists())
        with patch("project.native_public", return_value={"passed": True, "reason": "ok"}) as public:
            self.invoke_shell("committed edit")
        public.assert_called_once()
        validate_public_history(self.state)
        self.assertTrue(has_current_public_pass(self.state, repo_snapshot.snapshot(self.work)))

    def test_public_path_uses_only_public_cases_and_feedback(self):
        native_reply = {"passed": False, "reason": "semantic_mismatch", "case_index": 0,
                        "mismatch": ["stdout"], "public_diff": {"stdout": {"expected": "published"}},
                        "run_seconds": [1], "artifact": {}, "unrelated": "discard"}
        with (patch("project.publish", return_value="artifact") as publish,
              patch("project.verify", return_value=native_reply) as verify):
            feedback = native_public(self.session, self.row)
        publish.assert_called_once_with(self.work, self.session / "artifacts", language="go")
        verify.assert_called_once_with(self.session / "artifacts", "artifact", [{"id": "public"}],
                                       public_feedback=True)
        self.assertEqual(set(feedback), {"passed", "reason", "case_index", "mismatch", "public_diff"})

    def test_archived_mode_preserves_missing_protocol_field(self):
        protocol = self.session / "teacher-protocol.json"
        self.assertEqual(public_after_write_mode(self.session, None), (True, True))
        self.assertEqual(public_after_write_mode(self.session, False), (False, True))
        save(protocol, {})
        self.assertEqual(public_after_write_mode(self.session, None), (False, False))
        self.assertEqual(public_after_write_mode(self.session, False), (False, False))
        with self.assertRaisesRegex(ValueError, "different automatic public check mode"):
            public_after_write_mode(self.session, True)
        save(protocol, {"public_after_write": True})
        self.assertEqual(public_after_write_mode(self.session, None), (True, True))
        with self.assertRaisesRegex(ValueError, "different automatic public check mode"):
            public_after_write_mode(self.session, False)
