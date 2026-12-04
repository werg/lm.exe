"""Contract checks shared by the live Python, JS, polyglot and editable repository tools."""
import base64
import json
from pathlib import Path
import subprocess
import shutil
import tempfile
import unittest

from tinker_multilang.capture_v2 import grade_v2_episode
from tinker_multilang.causal_dag import grade_causal_effect_trace
from tinker_multilang.codebase import render_multilang_manifest, serve_multilang_code_load, serve_code_list
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, format_tool_call
from tinker_py.codebase import normalize_codebase_files, serve_code_load, serve_code_search
from tinker_py.repo_pages import wire_bytes

ROOT = Path(__file__).resolve().parents[2]


class RepositoryPaging(unittest.TestCase):
    def test_wire_pages(self):
        path = "src/min.txt"
        content = 'é😅"\\\r\n\x00' * 40 + 'end'
        request = {"path": path, "maxBytes": 53}
        files = {path: content}
        expected_pages = []
        for load in (serve_code_load, serve_multilang_code_load):
            pages = []
            req = dict(request)
            for _ in range(100):
                response = load(files, req, max_response_bytes=240)
                self.assertLessEqual(wire_bytes(response), 240)
                page, = response
                pages.append(page)
                if "nextCursor" not in page:
                    break
                req["cursor"] = page["nextCursor"]
            self.assertEqual("".join(p["content"] for p in pages), content)
            self.assertIn("stale", load({path: content+"x"}, req)[0]["error"])
            request_bad = {**request, "cursor": {**req["cursor"], "offset": 1}}
            self.assertIn("invalid", load(files, request_bad)[0]["error"])
            if expected_pages:
                self.assertEqual(pages, expected_pages)
            expected_pages = pages
        script = """
          import {serveCodeLoad} from './src/training/tinker-codebase.js';
          import {readFileSync} from 'node:fs';
          const {files, request} = JSON.parse(readFileSync(0, 'utf8'));
          const pages = [];
          do {
            const result = serveCodeLoad(files, request, {maxResponseBytes: 240});
            if (Buffer.byteLength(JSON.stringify(result)) > 240) throw Error('wire limit');
            pages.push(result[0]);
            request.cursor = result[0].nextCursor;
          } while (request.cursor && pages.length < 100);
          console.log(JSON.stringify(pages));
        """
        raw = subprocess.check_output(["node", "--input-type=module", "-e", script], cwd=ROOT,
                                      input=json.dumps({"files": files, "request": request}).encode())
        self.assertEqual(json.loads(raw), expected_pages)

    def test_large_entry_and_direct_seek(self):
        content = "// " + "A" * 22_000 + "find_me"
        files, _, loaded = normalize_codebase_files({"main.py": content}, "main.py", None)
        self.assertEqual(loaded, [])
        hit = serve_code_search(files, {"query": "find_me"})["matches"][0]
        self.assertIn("find_me", hit["text"])
        self.assertIn("find_me", serve_code_load(files, hit["loadRequest"])[0]["content"])

    def test_batch_and_navigation(self):
        files = {f"dir{i}/model.go": "package model\nfunc Apply() {}\n" for i in range(150)}
        for loader in (serve_code_load, serve_multilang_code_load):
            requests = [{"path": p} for p in files]
            paths = []
            while requests:
                result = loader(files, requests, max_response_bytes=550)
                self.assertLessEqual(wire_bytes(result), 550)
                paths.extend(r["path"] for r in result if "path" in r)
                requests = requests[result[-1]["retryFrom"]:] if "retryFrom" in result[-1] else []
            self.assertEqual(paths, list(files))
        manifest = render_multilang_manifest(files, "dir3/model.go", [], language="go")
        self.assertIn("adaptive directory summary", manifest)
        self.assertIn("Apply", manifest)
        self.assertNotIn("[loaded]", manifest)
        listed = serve_code_list(files, {"prefix": "dir3/", "includeSymbols": True})
        self.assertIn("Apply", listed["files"][0]["symbols"])

    def test_resume_on_live_workspace(self):
        files = {"app.py": "from lib import f\n", "lib.py": "def f(): pass\n",
                 "blob.bin": bytes(range(255)), "source.txt": "Ä" * 300}
        row = {"verifier": {"workspace_files": files}}
        with LargeRepoExecLoopEnv(row, max_turns=12) as env:
            def call(name, args):
                return env.step(format_tool_call(name, args)).tool_result
            deps = call("repo.read", {"path": "app.py", "mode": "imports"})
            self.assertIn("lib.py", deps["content"])
            req = {"path": "source.txt", "mode": "file", "maxBytes": 25}
            req["cursor"] = call("repo.read", req)["nextCursor"]
            self.assertTrue(call("repo.edit", {"write_file": {"file": "source.txt", "content": "new"}})["ok"])
            self.assertFalse(call("repo.read", req)["ok"])
            state = call("context.handover", {"state": "Check the exported function f in lib.py"})
            self.assertEqual(state["edited_files"], ["source.txt"])
            self.assertEqual(len(state["workspace_sha256"]), 64)
            self.assertLess(len(env.messages), 6)
            self.assertEqual(call("repo.read", {"path": "source.txt", "mode": "file"})["content"], "new")
            req = {"path": "blob.bin", "length": 130, "encoding": "base64"}
            page = call("artifact.slice", req)["slice"]
            tail = call("artifact.slice", {**req, "cursor": page["nextCursor"]})["slice"]
            self.assertTrue(env.compact_for_budget())
            self.assertFalse(env.compact_for_budget())
            self.assertEqual([e["reason"] for e in env.handover_events], ["requested", "budget"])
            for event in env.handover_events:
                self.assertEqual(event["pre_handover_messages"][-1]["role"], "assistant")
            self.assertIn("context.handover", env.handover_events[0]["pre_handover_messages"][-1]["content"])
            self.assertFalse(any(m["role"] == "assistant" for m in env.messages))
            self.assertIn("lib.py", json.dumps(env.messages))
            self.assertEqual(base64.b64decode(page["data"])+base64.b64decode(tail["data"]), files["blob.bin"])

    def test_workspace_batch_indexes_js_and_recovers_skipped_files(self):
        files = {"module.js": "export const total = 4;", "main.js": "import {total} from './module.js';",
                 "large.txt": "Ä" * 2800}
        with LargeRepoExecLoopEnv({"verifier": {"workspace_files": files}}) as env:
            requests = [{"path": "main.js", "mode": "imports"}, {"path": "large.txt"},
                        {"path": "module.js", "mode": "outline"}]
            page = env.step(format_tool_call("repo.read", {"requests": requests})).tool_result
            self.assertIn("module.js", page["results"][0]["content"])
            self.assertIn("nextCursor", page["results"][1])
            self.assertEqual(page["retryFrom"], 2)
            result = env.step(format_tool_call("repo.read", {"requests": requests[2:]})).tool_result
            self.assertIn("total", result["results"][0]["content"])

    @unittest.skipUnless(shutil.which("ninja") and shutil.which("bwrap"), "native Ninja inspection")
    def test_build_graph_reads_manifest_without_running_rules(self):
        manifest = "rule generate\n  command = touch unexpected\nbuild derived: generate source.txt\n"
        row = {"verifier": {"workspace_files": {"build.ninja": manifest, "source.txt": "input"}}}
        with LargeRepoExecLoopEnv(row) as env:
            def read(**args):
                return env.step(format_tool_call("repo.build_graph", args)).tool_result
            self.assertIn("derived", read(mode="query", target="source.txt")["content"])
            page = read(mode="query", target="derived", maxBytes=8)
            self.assertIn("nextCursor", page)
            self.assertIn("source.txt", read(mode="query", target="derived", cursor=page["nextCursor"])["content"])
            (env.workspace_dir / "build.ninja").write_text(manifest + "# edited\n")
            self.assertFalse(read(mode="query", target="derived", cursor=page["nextCursor"])["ok"])
            self.assertFalse((env.workspace_dir / "unexpected").exists())

    def test_durable_checkpoint(self):
        row = {"verifier": {"workspace_files": {"source.txt": "original", "image.bin": bytes(range(255))}}}
        with tempfile.TemporaryDirectory() as tmp:
            with LargeRepoExecLoopEnv(row, artifact_dir=Path(tmp)) as env:
                env.step(format_tool_call("repo.edit", {"write_file": {"file": "source.txt", "content": "changed"}}))
                (env.workspace_dir / "alias").symlink_to("source.txt")
                handle = env.step(format_tool_call("context.handover", {"state":"check new source"})).tool_result["checkpoint"]
            with LargeRepoExecLoopEnv(row, artifact_dir=Path(tmp)) as resumed:
                resumed.restore_checkpoint(handle)
                self.assertEqual(resumed.turn, 2)
                self.assertEqual(len(resumed.history), 2)
                from tinker_js.stage17b_unified_rl import _expand_handover_pool
                segments = _expand_handover_pool([{"id": "repair", "env_kind": "large_repo_loop",
                    "handover_events": resumed.handover_events, "messages": resumed.messages}])
                self.assertEqual(len(segments), 2)
                self.assertIn("repo.edit", json.dumps(segments[0]["messages"]))
                self.assertEqual(segments[-1]["messages"], resumed.messages)
                self.assertEqual((resumed.workspace_dir / "alias").read_text(), "changed")
                self.assertEqual((resumed.workspace_dir / "image.bin").read_bytes(), bytes(range(255)))
                self.assertIn("check new source", json.dumps(resumed.messages))
            with LargeRepoExecLoopEnv({"id": "other", **row}, artifact_dir=Path(tmp)) as other:
                with self.assertRaisesRegex(ValueError, "differ"):
                    other.restore_checkpoint(handle)

    def test_observation_boundary(self):
        write = lambda data: {"operation": "fs.writeText", "arguments": ["out", data]}
        append = {"operation": "fs.appendText", "arguments": ["out", "b"]}
        expected = {"expected_effects": [write("ab")], "final_world": {"fs": {"out": "ab"}},
                    "observationBoundary": {"privateTextFiles": ["out"]}}
        self.assertTrue(grade_v2_episode(expected, [write("a"),append], expected["final_world"])["passed"])
        self.assertFalse(grade_v2_episode(expected, [write("a")], {"fs": {"out":"a"}})["passed"])
        trace = [{"operation": "db.exec", "arguments": [f"DELETE FROM {table}"],
                  "observedResources":{"writes":["account"]}} for table in ("users","log")]
        self.assertFalse(grade_causal_effect_trace(trace[::-1], trace, observe_resources=True)["passed"])
