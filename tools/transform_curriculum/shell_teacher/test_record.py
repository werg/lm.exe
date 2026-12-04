import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from record import INLINE_SOURCE_HEADER, INLINE_SOURCE_LIMIT, inline_source, recover_shell, repo_snapshot, save
from sample_shell import initial_prompt, shell_action


class TeacherSourceContext(unittest.TestCase):
    def test_complete_source_is_ordered_and_keeps_exact_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "dst").mkdir()
            (root / "src/z.js").write_bytes(b"// CRLF\r\n")
            (root / "src/a.js").write_bytes(b"// no newline")
            (root / "dst/module.go").write_text("package module\n")
            env = SimpleNamespace(_require_ws=lambda: root)
            files = json.loads(inline_source(env).removeprefix(INLINE_SOURCE_HEADER))
            self.assertEqual(list(files), ["/src/a.js", "/src/z.js", "/work/module.go"])
            self.assertEqual(files["/src/z.js"], "// CRLF\r\n")
            self.assertEqual(files["/src/a.js"], "// no newline")
            (root / "src/z.js").write_bytes(b"x" * INLINE_SOURCE_LIMIT)
            self.assertEqual(inline_source(env), "")
            (root / "src/z.js").write_bytes(b"\xff")
            self.assertEqual(inline_source(env), "")

    def test_sampler_discards_entire_source_section_if_over_budget(self):
        task = "Public task\n"
        packet = task + INLINE_SOURCE_HEADER + '{"a":"some source"}\n'

        def count_tokens(history):
            return len(history[0]["content"])

        args = {"response_tokens": 10}
        full, _, mode = initial_prompt("Guide", packet, "inline", count_tokens, context=200, **args)
        self.assertIn(INLINE_SOURCE_HEADER, full["content"])
        self.assertEqual(mode, "inline")
        reduced, length, mode = initial_prompt("Guide", packet, "inline", count_tokens, context=60, **args)
        self.assertEqual(reduced["content"], "Guide\n" + task)
        self.assertEqual(length, len("Guide\n" + task))
        self.assertEqual(mode, "navigation")

    def test_next_is_available_only_in_the_fresh_paged_guide(self):
        self.assertEqual(shell_action("NEXT", paged=True, next_source=True), {"page": {"tool": "next"}})
        self.assertEqual(shell_action("NEXT", paged=True), {"shell": "NEXT"})
        self.assertIsNone(shell_action('PAGE {"tool":"next"}', paged=True, next_source=True))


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
