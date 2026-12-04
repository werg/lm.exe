from pathlib import Path
import tempfile
import unittest

from record import recover_shell, repo_snapshot, save


class ShellRecovery(unittest.TestCase):
    def test_interrupted_write_retains_evidence_and_resumes_at_last_committed_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            work = session / "work"
            work.mkdir()
            path = work / "module.go"
            path.write_bytes(b"first committed edit")
            before = repo_snapshot.snapshot(work, session / "trees")
            pending = {"id": "test-command", "event": 1, "before": before, "script": ""}
            save(session / "pending.json", pending)
            path.write_bytes(b"partial edit")
            state = {"events": [{"after": before}]}
            recover_shell(session, state)
            self.assertEqual(repo_snapshot.snapshot(work), before)
            self.assertEqual((session / "interrupted/test-command/partial-work/module.go").read_bytes(), b"partial edit")
            recover_shell(session, state)
            self.assertEqual(path.read_bytes(), b"first committed edit")

    def test_published_event_survives_interrupt_before_journal_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            work = session / "work"
            work.mkdir()
            (work / "module.go").write_bytes(b"completed edit")
            digest = repo_snapshot.snapshot(work)
            save(session / "pending.json", {"event": 0})
            recover_shell(session, {"events": [{"after": digest}]})
            self.assertFalse((session / "pending.json").exists())
            self.assertEqual(repo_snapshot.snapshot(work), digest)
