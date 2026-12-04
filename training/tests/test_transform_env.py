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
    def test_public_fixture_mount_and_complete_writer_packet(self):
        from tinker_multimodal.writing_packet import install_prompt

        def case(name):
            return {"files": {"config": base64.b64encode(name.encode()).decode()}, "stdin": "",
                    "expected": {"exit": 0, "stdout": "", "stderr": ""}}
        row = {"prompt": "Port the lookup.", "verifier": {"kind": "repo_transform_cli",
               "workspace_files": {"main.py": "import settings", "settings.py": "flag = True"},
               "target_starter_files": {"adapter.rb": "READY = true"}, "expose_public_cli_worlds": True,
               "public_cases": [case("public-config")], "private_cases": [case("concealed-config")],
               "target_contract": {"language": "ruby", "entry": "main.rb", "build_cmd": [],
                                   "run_interface": {"kind": "cli", "exports": ["program"]}}}}
        for mode in ("incremental", "one_shot"):
            with tempfile.TemporaryDirectory() as tmp, create_interactive_env(row, artifact_dir=pathlib.Path(tmp)) as env:
                packet = install_prompt(env, row, mode)
                self.assertIn("flag = True", packet)
                self.assertIn("READY = true", packet)
                self.assertNotIn(row["verifier"]["private_cases"][0]["files"]["config"], str(env.messages))
                root = env.workspace_dir / "public"
                self.assertEqual((root / "0/world/config").read_bytes(), b"public-config")
                self.assertFalse((root / "1").exists())
                reply = env.step(format_tool_call("repo.read", {"path": "public://0/world/config"}))
                self.assertIn("public-config", str(reply.tool_result))
                edit = env.step(format_tool_call("repo.edit", {"edits": [{"file": "public://0/world/config", "content": "changed"}]}))
                self.assertFalse(edit.tool_result["ok"])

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
            row["verifier"]["required_source_copies"] = {"NOTICE": "cat.sh"}
            with create_interactive_env(row, **args) as protected:
                protected.step(put("dst://NOTICE", "altered"))
                public = protected.step(format_tool_call("repo.run_test", {})).tool_result
                self.assertFalse(public["passed"])
                self.assertIn("dst://NOTICE", public["reason"])
                self.assertEqual(protected.step("Submit").metrics["reason"], public["reason"])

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

    def test_structural_batch_rollback_and_checkpoint(self):
        from tinker_multimodal import repo_snapshot

        row = {
            "prompt": "Preserve the target layout.",
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": {"asset": b"\xff\x00"},
                "target_starter_files": {"obsolete": "regular file", "protected": "untouched"},
                "target_edit_files": ["images", "images/copy", "images/link", "images/ref", "inline", "obsolete"],
                "public_cases": [{"expected": {"exit": 0, "stdout": "", "stderr": ""}}],
                "private_cases": [{"fixture": "private-marker"}],
                "target_contract": {"language": "c", "entry": "main.c", "build_cmd": [],
                                    "run_interface": {"kind": "cli", "exports": ["program"]}},
            },
        }
        def edit(env, *ops):
            return env.step(format_tool_call("repo.edit", {"edits": ops})).tool_result

        with tempfile.TemporaryDirectory() as temp:
            args = {"artifact_dir": pathlib.Path(temp), "max_turns": 18}
            with create_interactive_env(row, **args) as first:
                target = first.workspace_dir / "dst"
                initial = repo_snapshot.snapshot(target)
                escape = edit(first, {"file": "dst://obsolete", "remove": True},
                              {"file": "dst://images/link", "symlink": "../../src/asset"})
                self.assertFalse(escape["ok"])
                self.assertEqual(repo_snapshot.snapshot(target), initial)
                self.assertTrue(edit(first, {"file": "dst://images", "directory": True, "file_mode": 0o750},
                                     {"file": "dst://images/copy", "copy_from": "src://asset"},
                                     {"file": "dst://images/link", "symlink": "../protected"},
                                     {"file": "dst://images/ref", "hardlink": "dst://images/copy"},
                                     {"file": "dst://inline", "content_base64": "gAE="})["ok"])
                self.assertEqual((target / "inline").read_bytes(), b"\x80\x01")
                current = repo_snapshot.snapshot(target)
                for args_ in (
                    ({"file": "dst://images/link", "content": "tamper"},),
                    ({"file": "dst://images/link/child", "content": "tamper"},),
                    ({"file": "src://asset", "remove": True},),
                    ({"file": "dst://protected", "remove": True},),
                    ({"file": "dst://inline", "content": "would be rolled back"},
                     {"file": "dst://images", "remove": True}),
                    ({"file": "dst://images/link", "remove": True},
                     {"file": "dst://images/link", "hardlink": "dst://protected"}),
                    ({"file": "dst://images/link", "remove": True},
                     {"file": "dst://images/link", "symlink": "link"}),
                    ({"file": "dst://images/link", "remove": True},
                     {"file": "dst://images/link", "symlink": "../../workspace/dst/protected"}),
                    ({"file": "dst://inline", "content_base64": "?"},),
                ):
                    self.assertFalse(edit(first, *args_)["ok"])
                    self.assertEqual(repo_snapshot.snapshot(target), current)
                key = first.step(format_tool_call("context.handover", {"state": "Restore structural edits."})).tool_result["checkpoint"]
            with create_interactive_env(row, **args) as resumed:
                resumed.restore_checkpoint(key)
                target = resumed.workspace_dir / "dst"
                self.assertEqual(repo_snapshot.snapshot(target), current)
                self.assertEqual((target / "images").stat().st_mode & 0o777, 0o750)
                self.assertEqual((target / "images/copy").stat().st_ino, (target / "images/ref").stat().st_ino)
                self.assertEqual((target / "images/link").readlink().as_posix(), "../protected")
                self.assertTrue(edit(resumed, {"file": "dst://images/copy", "content": "replacement"},
                                     {"file": "dst://images/link", "remove": True},
                                     {"file": "dst://obsolete", "remove": True})["ok"])
                self.assertEqual((target / "images/ref").read_bytes(), b"\xff\x00")
                self.assertEqual((resumed.workspace_dir / "src/asset").read_bytes(), b"\xff\x00")
                self.assertFalse((target / "obsolete").exists())


def test_public_cli_world_feedback_is_path_specific_and_private_results_are_opaque(tmp_path):
    from tinker_multimodal import repo_snapshot, transform_cli, transform_script

    target = tmp_path / "target"
    target.mkdir()
    (target / "main.py").write_text("open('report', 'w').write('different')\n")
    expected = tmp_path / "expected"
    expected.mkdir()
    (expected / "report").write_text("native")
    (expected / "report").chmod(0o600)
    (expected / "missing").write_text("private fixture data")
    manifest = []
    case = {"expected": {"exit": 0, "stdout": "", "stderr": "",
                         "world_sha256": repo_snapshot.snapshot(expected, manifest_out=manifest)},
            "public_world_manifest": manifest}
    candidate = transform_script.prepare(target, {"language": "python", "entry": "main.py", "build_cmd": []})
    public = transform_cli.verify_cases(candidate, [case], True, None, {})
    paths = {change["path"]: change for change in public["public_diff"]["world_sha256"]["paths"]}
    assert paths["missing"]["actual"] is None
    assert paths["report"]["expected"]["mode"] == "0o600"
    assert paths["report"]["expected"]["value"] != paths["report"]["actual"]["value"]
    private = transform_cli.verify_cases(candidate, [case], False, None, {})
    assert private == {"passed": False, "reason": "semantic_mismatch", "case_index": 0, "mismatch": ["world_sha256"]}
    case["public_world_manifest"] = []
    public = transform_cli.verify_cases(candidate, [case], True, None, {})
    assert "paths" not in public["public_diff"]["world_sha256"]
