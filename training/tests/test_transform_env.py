import base64
import hashlib
import pathlib
import tempfile
import unittest

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_artifact import checkout
from tinker_multimodal.transform_cli import observe


class TransformContract(unittest.TestCase):
    def test_isolated_final_verification_and_restore(self):
        # Infrastructure fixture. The curriculum builder exclusively loads pinned upstream source files.
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            source = root / "input"
            source.mkdir()
            (source / "cat.sh").write_text("cat")
            cases = []
            for data in (b"public", b"private\x00"):
                case = {"stdin": base64.b64encode(data).decode()}
                case["expected"], _ = observe(case, source, runtime=["/bin/sh","/source/cat.sh"])
                cases.append(case)
            row = {"prompt":"Copy stdin bytes to stdout.", "verifier":{"kind":"repo_transform_cli",
                   "workspace_files":{"cat.sh":"cat"}, "public_cases":cases[:1], "private_cases":cases[1:],
                   "target_contract":{"language":"c", "entry":"main.c",
                   "build_cmd":["/usr/bin/cc","-static","main.c","-o","/out/program"],
                   "run_interface":{"kind":"cli","exports":["program"]}}}}
            args = dict(artifact_dir=root/"episodes",repo_store=root/"artifacts",max_turns=10)
            def put(path, content):
                return format_tool_call("repo.edit", {"edits":[{"file":path,"content":content}]})
            with create_interactive_env(row, **args) as first:
                self.assertNotIn(cases[1]["stdin"], str(first.messages))
                self.assertTrue(first.step(format_tool_call("repo.read", {"path":"src://cat.sh"})).tool_result["ok"])
                self.assertFalse(first.step(put("src://cat.sh","bad")).tool_result["ok"])
                batch = format_tool_call("repo.edit", {"edits":[
                    {"file":"dst://new", "copy_from":"src://cat.sh"},
                    {"file":"dst://new/child", "content":"invalid parent"}]})
                self.assertFalse(first.step(batch).tool_result["ok"])
                self.assertFalse((first.workspace_dir / "dst/new").exists())
                self.assertFalse(first.step(format_tool_call("repo.edit", {"edits":[
                    {"file":"dst://bad","copy_from":"src://../dst"}]})).tool_result["ok"])
                self.assertTrue(first.step(format_tool_call("repo.edit", {"edits":[
                    {"file":"dst://NOTICE","copy_from":"src://cat.sh", "file_mode":0o744}]})).tool_result["ok"])
                self.assertTrue(first.step(put("dst://main.c","#include <stdio.h>\nint main(){int c;while((c=getchar())!=EOF)putchar(c);return 0;}")).tool_result["ok"])
                handover=first.step(format_tool_call("context.handover",{"state":"Test and submit."}))
            with create_interactive_env(row, **args) as env:
                env.restore_checkpoint(handover.tool_result["checkpoint"])
                self.assertTrue(env.step(format_tool_call("repo.run_test",{})).tool_result["passed"])
                result=env.step("Submit.")
                self.assertTrue(result.passed, result.metrics)
                self.assertEqual(result.metrics["verified_cases"],2)
            with checkout(args["repo_store"],result.metrics["artifact"]["artifact_id"]) as (_,tree):
                self.assertEqual(sorted(p.name for p in tree.iterdir()),["NOTICE", "main.c"])
                self.assertEqual((tree/"NOTICE").read_bytes(), b"cat")
                self.assertEqual((tree/"NOTICE").stat().st_mode & 0o777, 0o744)
            with create_interactive_env(row, **args) as bad:
                bad.step(put("dst://main.c",'#include <stdio.h>\nint main(){fputs("public",stdout);return 0;}'))
                self.assertTrue(bad.step(format_tool_call("repo.run_test",{})).tool_result["passed"])
                self.assertFalse(bad.step("Submit").passed)

    def test_seeded_target_survives_handover_and_guards_support_files(self):
        row = {
            "prompt": "Complete the entry file.",
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": {"source.c": "source"},
                "target_starter_files": {"support.h": "fixed"},
                "target_edit_files": ["main.c"],
                "public_cases": [{"expected": {"exit": 0, "stdout": "", "stderr": ""}}],
                "private_cases": [{"fixture": "private-marker"}],
                "target_contract": {"language": "c", "entry": "main.c", "build_cmd": [],
                                    "run_interface": {"kind": "cli", "exports": ["program"]}},
            },
        }
        def edit(path, content):
            return format_tool_call("repo.edit", {"edits": [{"file": "dst://" + path, "content": content}]})
        with tempfile.TemporaryDirectory() as temp:
            args = {"artifact_dir": pathlib.Path(temp), "max_turns": 8}
            with create_interactive_env(row, **args) as first:
                invalid = format_tool_call("repo.edit", {"edits": [
                    {"file": "dst://main.c", "content": "first", "file_mode": 0o755},
                    {"file": "dst://main.c", "content": "second", "file_mode": 0o4755}]})
                self.assertFalse(first.step(invalid).tool_result["ok"])
                self.assertFalse((first.workspace_dir / "dst/main.c").exists())
                self.assertIn("support.h", str(first.messages))
                self.assertNotIn("private-marker", str(first.messages))
                self.assertFalse(first.step(edit("support.h", "tampered")).tool_result["ok"])
                self.assertTrue(first.step(edit("main.c", "revision")).tool_result["ok"])
                key = first.step(format_tool_call("context.handover", {"state":"test"})).tool_result["checkpoint"]
            with create_interactive_env(row, **args) as second:
                second.restore_checkpoint(key)
                self.assertEqual((second.workspace_dir / "dst/main.c").read_text(), "revision")
                self.assertEqual((second.workspace_dir / "dst/support.h").read_text(), "fixed")
                self.assertFalse(second.step(edit("other.c", "new")).tool_result["ok"])
            row["verifier"]["target_starter_files"]["support.h"] = "different"
            with create_interactive_env(row, **args) as other:
                with self.assertRaisesRegex(ValueError, "differ"):
                    other.restore_checkpoint(key)
