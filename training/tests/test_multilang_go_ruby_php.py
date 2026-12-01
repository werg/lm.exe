"""Comprehensive unit & live-bridge tests for Go, Ruby, and PHP first-class multilang support.

Covers:
  1. Registration in MULTILANG_LANGUAGES / labels / fences & minimal-PATH binary resolution fallback.
  2. Codebase indexing, outlines, import resolution, `code.load`, and normalized digests (.go, .rb, .php).
  3. Multi-file workspace CLI execution with stdout, exitCode, real stdlib FS read/write/overwrite/unlink,
     OS env, and loopback HTTP GET/POST side-effect capture via `strace -f`, plus 2x determinism,
     trace parity, live `MultilangExecutionSession` replay, and `Bridge` audit.
  4. Function-return execution returning structured JSON values (and error/exception throw capture).
  5. Clean compile/syntax error reporting without crashing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from tinker_js.runner import _step_action
from tinker_multilang.codebase import (
    build_multilang_imports,
    build_multilang_outline,
    index_multilang_file,
    normalized_multilang_source_digest,
    serve_multilang_code_load,
)
from tinker_multilang.execution import (
    MULTILANG_LANGUAGES,
    _LANG_FENCES,
    _LANG_LABELS,
    _resolve_go_bin,
    _resolve_php_bin,
    _resolve_ruby_bin,
    audit_multilang_supervision,
    create_multilang_session,
    export_multilang_example,
    is_multilang_language,
    prepare_multilang_task,
)
from tinker_py.codec import realize_graph

REPO_ROOT = Path(__file__).resolve().parents[2]


def _call_py_bridge_worker(requests: list[dict], *, minimal_path: bool = False) -> list[dict]:
    """Send JSONL requests directly to tools/tinker-execution-py.py (Bridge Python worker)."""
    env = dict(os.environ)
    if minimal_path:
        env["PATH"] = "/usr/bin:/bin"
    payload = "\n".join(json.dumps({"id": idx + 1, **req}) for idx, req in enumerate(requests)) + "\n"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "tinker-execution-py.py")],
        cwd=str(REPO_ROOT),
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Py bridge worker failed (rc={proc.returncode}): {proc.stderr}")
    responses = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    if len(responses) != len(requests):
        raise AssertionError(f"Expected {len(requests)} responses, got {len(responses)}: {proc.stdout}")
    return responses


def _replay_exported(exported: dict) -> dict:
    """Replay an exported example live through MultilangExecutionSession (verify_native=False)."""
    prepared = prepare_multilang_task(exported["task"], verify_native=False)
    session = create_multilang_session(prepared)
    messages = exported["messages"]
    pos = 0
    done = False
    grade: dict = {}
    while pos < len(messages):
        msg = messages[pos]
        if msg.get("role") != "assistant":
            pos += 1
            continue
        expected_obs = []
        look = pos + 1
        while look < len(messages) and messages[look].get("role") == "tool":
            expected_obs.append(messages[look])
            look += 1
        resp = session.step(_step_action(msg), total=0)
        actual_obs = resp.get("messages") or []
        if len(actual_obs) != len(expected_obs):
            raise AssertionError(f"obs len mismatch at {pos}: expected {len(expected_obs)}, got {len(actual_obs)}")
        for exp, act in zip(expected_obs, actual_obs):
            if exp["name"] != act["name"] or exp["content"] != act["content"]:
                raise AssertionError(f"obs mismatch at {pos}: expected {exp}, got {act}")
        if resp.get("done"):
            done = True
            grade = resp["grade"]
            break
        pos = look
    session.close()
    if not done or not grade.get("success"):
        raise AssertionError(f"Live session replay failed: done={done}, grade={grade}")
    return grade


class TestGoRubyPhpRegistrationAndCodebase(unittest.TestCase):
    def test_languages_registered_and_metadata(self) -> None:
        for lang, label, fence in (("go", "Go", "go"), ("ruby", "Ruby", "ruby"), ("php", "PHP", "php")):
            self.assertIn(lang, MULTILANG_LANGUAGES)
            self.assertTrue(is_multilang_language(lang))
            self.assertEqual(_LANG_LABELS[lang], label)
            self.assertEqual(_LANG_FENCES[lang], fence)

    def test_binary_resolution_with_minimal_path(self) -> None:
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}):
            go_bin = _resolve_go_bin()
            ruby_bin = _resolve_ruby_bin()
            php_bin = _resolve_php_bin()
        for bin_path in (go_bin, ruby_bin, php_bin):
            self.assertTrue(Path(bin_path).is_file(), f"Missing binary: {bin_path}")
            self.assertTrue(os.access(bin_path, os.X_OK), f"Not executable: {bin_path}")

    def test_go_codebase_index_outline_imports_and_digest(self) -> None:
        util_src = (
            "package util\n\n"
            "// Item holds a scored label.\n"
            "type Item struct {\n"
            "\tName  string\n"
            "\tScore int\n"
            "}\n\n"
            "func (it Item) Label() string {\n"
            "\treturn it.Name\n"
            "}\n\n"
            "func Double(n int) int {\n"
            "\treturn n * 2\n"
            "}\n"
        )
        main_src = (
            "package main\n\n"
            "import (\n"
            '\t"fmt"\n'
            '\t"demoapp/util"\n'
            ")\n\n"
            "func main() {\n"
            "\tfmt.Println(util.Double(5))\n"
            "}\n"
        )
        files = {"util/calc.go": util_src, "main.go": main_src}
        idx = index_multilang_file(util_src, "util/calc.go", "go")
        names = [s.name for s in idx.symbols]
        self.assertIn("Item", names)
        self.assertIn("Label", names)
        self.assertIn("Double", names)

        outline = build_multilang_outline(util_src, "util/calc.go", "go")
        self.assertIn("Double", outline["content"])

        imp = build_multilang_imports(files, main_src, "main.go", "go")
        resolved = [i.get("resolved_path") for i in imp["imports"]]
        self.assertIn("util/calc.go", resolved)

        loaded = serve_multilang_code_load(files, [{"path": "util/calc.go", "symbol": "Double"}], language="go")
        self.assertEqual(loaded[0]["symbol"], "Double")
        self.assertIn("return n * 2", loaded[0]["content"])

        d1 = normalized_multilang_source_digest("func f() int { return 1 } // hi\n", "go")
        d2 = normalized_multilang_source_digest("func   f()  int  {  return  1  } /* bye */\n", "go")
        self.assertEqual(d1, d2)

    def test_ruby_codebase_index_outline_imports_and_digest(self) -> None:
        lib_src = (
            "# Math helper\n"
            "module Calc\n"
            "  def self.scale(x, k)\n"
            "    x * k\n"
            "  end\n"
            "end\n"
        )
        main_src = (
            'require_relative "lib/calc"\n'
            "def main_run\n"
            "  puts Calc.scale(3, 4)\n"
            "end\n"
        )
        files = {"lib/calc.rb": lib_src, "main.rb": main_src}
        idx = index_multilang_file(lib_src, "lib/calc.rb", "ruby")
        names = [s.name for s in idx.symbols]
        self.assertIn("Calc", names)
        self.assertIn("scale", names)

        outline = build_multilang_outline(lib_src, "lib/calc.rb", "ruby")
        self.assertIn("scale", outline["content"])

        imp = build_multilang_imports(files, main_src, "main.rb", "ruby")
        self.assertEqual(imp["imports"][0]["resolved_path"], "lib/calc.rb")

        d1 = normalized_multilang_source_digest("def f(x)\n  x + 1 # comment\nend\n", "ruby")
        d2 = normalized_multilang_source_digest("=begin\nblock\n=end\ndef  f(x)\n x + 1\nend\n", "ruby")
        self.assertEqual(d1, d2)

    def test_php_codebase_index_outline_imports_and_digest(self) -> None:
        lib_src = (
            "<?php\n"
            "class Formatter {\n"
            "    public static function wrap(string $s): string {\n"
            "        return '[' . $s . ']';\n"
            "    }\n"
            "}\n"
            "function helper_add(int $a, int $b): int {\n"
            "    return $a + $b;\n"
            "}\n"
        )
        main_src = (
            "<?php\n"
            "require_once __DIR__ . '/lib/formatter.php';\n"
            "echo Formatter::wrap((string)helper_add(2, 3));\n"
        )
        files = {"lib/formatter.php": lib_src, "main.php": main_src}
        idx = index_multilang_file(lib_src, "lib/formatter.php", "php")
        names = [s.name for s in idx.symbols]
        self.assertIn("Formatter", names)
        self.assertIn("wrap", names)
        self.assertIn("helper_add", names)

        outline = build_multilang_outline(lib_src, "lib/formatter.php", "php")
        self.assertIn("helper_add", outline["content"])

        imp = build_multilang_imports(files, main_src, "main.php", "php")
        self.assertEqual(imp["imports"][0]["resolved_path"], "lib/formatter.php")

        d1 = normalized_multilang_source_digest("<?php\nfunction f($x) { return $x + 1; } // c\n", "php")
        d2 = normalized_multilang_source_digest("<?php\nfunction  f($x)  {  return  $x + 1;  } /* b */\n", "php")
        self.assertEqual(d1, d2)


class TestGoNativeExecution(unittest.TestCase):
    def test_go_multifile_cli_fs_overwrite_http_and_bridge(self) -> None:
        # Deliberately omit go.mod to test automatic go.mod generation + subpackage resolution
        task = {
            "id": "go-test-multifile-io-1",
            "family": "test/go-multifile-io",
            "language": "go",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "entryFile": "main.go",
            "files": {
                "pkg/codec.go": (
                    "package pkg\n\n"
                    'import "strings"\n\n'
                    "func Normalize(s string) string {\n"
                    "\treturn strings.ToUpper(strings.TrimSpace(s))\n"
                    "}\n"
                ),
                "main.go": (
                    "package main\n\n"
                    "import (\n"
                    '\t"fmt"\n'
                    '\t"io"\n'
                    '\t"net/http"\n'
                    '\t"os"\n'
                    '\t"strings"\n'
                    '\t"samplego/pkg"\n'
                    ")\n\n"
                    "func main() {\n"
                    '\tbase := os.Getenv("API_BASE_URL")\n'
                    '\traw, err := os.ReadFile("data/input.txt")\n'
                    "\tif err != nil { panic(err) }\n"
                    "\titem := pkg.Normalize(string(raw))\n"
                    '\tresp1, err := http.Get(base + "/v1/fetch?item=" + item)\n'
                    "\tif err != nil { panic(err) }\n"
                    "\tb1, _ := io.ReadAll(resp1.Body)\n"
                    "\tresp1.Body.Close()\n"
                    '\tos.MkdirAll("out", 0755)\n'
                    '\t// Intermediate write -> read -> overwrite\n'
                    '\tos.WriteFile("out/stage.txt", []byte("draft:" + item + "\\n"), 0644)\n'
                    '\tdraft, _ := os.ReadFile("out/stage.txt")\n'
                    '\tfinalLine := strings.TrimSpace(string(draft)) + "|" + string(b1) + "\\n"\n'
                    '\tos.WriteFile("out/stage.txt", []byte(finalLine), 0644)\n'
                    '\tresp2, err := http.Post(base + "/v1/commit", "text/plain", strings.NewReader(finalLine))\n'
                    "\tif err != nil { panic(err) }\n"
                    "\tb2, _ := io.ReadAll(resp2.Body)\n"
                    "\tresp2.Body.Close()\n"
                    '\tos.Remove("locks/job.lock")\n'
                    '\targ := "none"\n'
                    "\tif len(os.Args) > 1 { arg = os.Args[1] }\n"
                    '\tfmt.Printf("GO_DONE:%s:%s:%s\\n", arg, item, string(b2))\n'
                    "}\n"
                ),
            },
            "argv": ["run7"],
            "stdin": "",
            "initialWorld": {
                "env": {
                    "API_BASE_URL": "http://api.local",
                    "UNUSED_VAR": "ignore-me",
                },
                "fs": {
                    "data/input.txt": "alpha-7\n",
                    "locks/job.lock": "locked\n",
                    "distractor/keep.txt": "untouched\n",
                },
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/fetch", "query": {"item": "ALPHA-7"}, "status": 200, "body": "payload-7"},
                {"method": "POST", "path": "/v1/commit", "status": 200, "body": "ok-7"},
            ],
        }

        exported = export_multilang_example(task, trace_format="compact")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        self.assertEqual(
            exported["task"]["expectedCli"],
            {"exitCode": 0, "stdout": "GO_DONE:run7:ALPHA-7:ok-7\n", "stderr": ""},
        )

        calls = exported["task"]["fixture"]["calls"]
        sig = [
            (c["operation"], c["arguments"][0].get("method") if c["operation"] == "http.request" else c["arguments"][0])
            for c in calls
        ]
        self.assertEqual(
            sig,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "data/input.txt"),
                ("http.request", "GET"),
                ("fs.writeText", "out/stage.txt"),
                ("fs.readText", "out/stage.txt"),
                ("fs.writeText", "out/stage.txt"),
                ("http.request", "POST"),
                ("fs.unlink", "locks/job.lock"),
            ],
        )
        # Verify intermediate write content vs final overwritten content
        stage_writes = [c["arguments"][1] for c in calls if c["operation"] == "fs.writeText" and c["arguments"][0] == "out/stage.txt"]
        self.assertEqual(stage_writes, ["draft:ALPHA-7\n", "draft:ALPHA-7|payload-7\n"])

        final_fs = exported["task"]["expectedFinalWorld"]["fs"]
        self.assertEqual(final_fs["out/stage.txt"], "draft:ALPHA-7|payload-7\n")
        self.assertIn("distractor/keep.txt", final_fs)
        self.assertNotIn("locks/job.lock", final_fs)

        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])
        self.assertEqual(grade["matchedExternalCalls"], 2)

        audit = audit_multilang_supervision([exported["task"]], {"formats": ["compact"]})
        self.assertTrue(audit["valid"], json.dumps(audit))
        self.assertTrue(audit["allReplayed"], json.dumps(audit))

        # Verify Python Bridge worker handles Go end-to-end even with minimal PATH
        resps = _call_py_bridge_worker(
            [
                {"op": "health", "language": "go"},
                {"op": "audit", "tasks": [exported["task"]], "traceFormat": "compact"},
            ],
            minimal_path=True,
        )
        self.assertTrue(resps[0]["ok"], resps[0])
        self.assertEqual(resps[0]["result"]["language"], "go")
        self.assertTrue(resps[1]["ok"], resps[1])
        self.assertTrue(resps[1]["result"]["valid"])
        self.assertTrue(resps[1]["result"]["allReplayed"])

    def test_go_function_return_json_and_error(self) -> None:
        src = (
            "package main\n\n"
            'import "errors"\n\n'
            "type Summary struct {\n"
            '\tTotal int   `json:"total"`\n'
            '\tItems []int `json:"items"`\n'
            "}\n\n"
            "func Compute(nums []int, factor int) (Summary, error) {\n"
            "\tif factor < 0 {\n"
            '\t\treturn Summary{}, errors.New("negative factor")\n'
            "\t}\n"
            "\ttotal := 0\n"
            "\tout := make([]int, len(nums))\n"
            "\tfor i, v := range nums {\n"
            "\t\tout[i] = v * factor\n"
            "\t\ttotal += out[i]\n"
            "\t}\n"
            "\treturn Summary{Total: total, Items: out}, nil\n"
            "}\n"
        )
        task_ok = {
            "id": "go-fn-ok",
            "family": "test/go-fn",
            "language": "go",
            "executionKind": "function",
            "source": src,
            "entry": "Compute",
            "args": [[2, 3, 5], 10],
        }
        prepared = prepare_multilang_task(task_ok, trace_format="compact")
        self.assertEqual(prepared["outcome"]["kind"], "return")
        roots = realize_graph(prepared["outcome"]["graph"])
        self.assertEqual(roots[-1], {"total": 100, "items": [20, 30, 50]})

        exported = export_multilang_example(task_ok, trace_format="compact")
        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])

        task_err = {
            "id": "go-fn-err",
            "family": "test/go-fn",
            "language": "go",
            "executionKind": "function",
            "source": src,
            "entry": "Compute",
            "args": [[1, 2], -1],
        }
        prepared_err = prepare_multilang_task(task_err, trace_format="compact")
        self.assertEqual(prepared_err["outcome"]["kind"], "throw")
        err_roots = realize_graph(prepared_err["outcome"]["graph"])
        self.assertEqual(err_roots[-1], {"name": "GoError", "message": "negative factor"})

    def test_go_multifile_non_main_pkg_function_and_panic(self) -> None:
        task_pkg = {
            "id": "go-pkg-fn-1",
            "family": "test/go-pkg-fn",
            "language": "go",
            "executionKind": "function",
            "entryFile": "calc/math.go",
            "entry": "calc.SumScaled",
            "files": {
                "calc/math.go": (
                    "package calc\n\n"
                    "func SumScaled(xs []int, k int) int {\n"
                    "\tif k == 999 { panic(\"boom-999\") }\n"
                    "\ttotal := 0\n"
                    "\tfor _, x := range xs { total += x * k }\n"
                    "\treturn total\n"
                    "}\n"
                ),
            },
            "args": [[3, 4, 5], 2],
        }
        prepared = prepare_multilang_task(task_pkg, trace_format="compact")
        self.assertEqual(prepared["outcome"]["kind"], "return")
        self.assertEqual(realize_graph(prepared["outcome"]["graph"])[-1], 24)

        task_panic = {**task_pkg, "id": "go-pkg-fn-panic", "args": [[1], 999]}
        prepared_p = prepare_multilang_task(task_panic, trace_format="compact")
        self.assertEqual(prepared_p["outcome"]["kind"], "throw")
        self.assertEqual(realize_graph(prepared_p["outcome"]["graph"])[-1], {"name": "GoPanic", "message": "boom-999"})

    def test_go_compile_error_reports_cleanly(self) -> None:
        bad_task = {
            "id": "go-compile-err",
            "family": "test/go-err",
            "language": "go",
            "executionKind": "cli",
            "source": "package main\nfunc main() { invalid syntax !!! }\n",
            "argv": [],
            "stdin": "",
        }
        with self.assertRaises(RuntimeError) as ctx:
            prepare_multilang_task(bad_task, trace_format="actions-only")
        self.assertIn("go build failed", str(ctx.exception))


class TestRubyNativeExecution(unittest.TestCase):
    def test_ruby_multifile_cli_fs_overwrite_http_and_bridge(self) -> None:
        task = {
            "id": "ruby-test-multifile-io-1",
            "family": "test/ruby-multifile-io",
            "language": "ruby",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "entryFile": "main.rb",
            "files": {
                "lib/transform.rb": (
                    "module Transform\n"
                    "  def self.clean(s)\n"
                    "    s.strip.upcase\n"
                    "  end\n"
                    "end\n"
                ),
                "main.rb": (
                    'require "fileutils"\n'
                    'require "net/http"\n'
                    'require "uri"\n'
                    'require_relative "lib/transform"\n\n'
                    'base = ENV.fetch("API_BASE_URL")\n'
                    'item = Transform.clean(File.read("data/input.txt"))\n'
                    'r1 = Net::HTTP.get_response(URI("#{base}/v1/fetch?item=#{item}"))\n'
                    'FileUtils.mkdir_p("out")\n'
                    'File.write("out/stage.txt", "draft:#{item}\\n")\n'
                    'draft = File.read("out/stage.txt").strip\n'
                    'final_line = "#{draft}|#{r1.body}\\n"\n'
                    'File.write("out/stage.txt", final_line)\n'
                    'uri2 = URI("#{base}/v1/commit")\n'
                    'r2 = Net::HTTP.post(uri2, final_line, "Content-Type" => "text/plain")\n'
                    'File.delete("locks/job.lock")\n'
                    'puts "RUBY_DONE:#{ARGV[0]}:#{item}:#{r2.body}"\n'
                ),
            },
            "argv": ["r9"],
            "stdin": "",
            "initialWorld": {
                "env": {
                    "API_BASE_URL": "http://api.local",
                    "UNUSED_VAR": "ignore",
                },
                "fs": {
                    "data/input.txt": "beta-9\n",
                    "locks/job.lock": "held\n",
                    "distractor/keep.txt": "stay\n",
                },
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/fetch", "query": {"item": "BETA-9"}, "status": 200, "body": "rb-payload"},
                {"method": "POST", "path": "/v1/commit", "status": 200, "body": "rb-ok"},
            ],
        }

        exported = export_multilang_example(task, trace_format="compact")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        self.assertEqual(
            exported["task"]["expectedCli"],
            {"exitCode": 0, "stdout": "RUBY_DONE:r9:BETA-9:rb-ok\n", "stderr": ""},
        )

        calls = exported["task"]["fixture"]["calls"]
        sig = [
            (c["operation"], c["arguments"][0].get("method") if c["operation"] == "http.request" else c["arguments"][0])
            for c in calls
        ]
        self.assertEqual(
            sig,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "data/input.txt"),
                ("http.request", "GET"),
                ("fs.writeText", "out/stage.txt"),
                ("fs.readText", "out/stage.txt"),
                ("fs.writeText", "out/stage.txt"),
                ("http.request", "POST"),
                ("fs.unlink", "locks/job.lock"),
            ],
        )
        stage_writes = [c["arguments"][1] for c in calls if c["operation"] == "fs.writeText" and c["arguments"][0] == "out/stage.txt"]
        self.assertEqual(stage_writes, ["draft:BETA-9\n", "draft:BETA-9|rb-payload\n"])
        self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["out/stage.txt"], "draft:BETA-9|rb-payload\n")
        self.assertNotIn("locks/job.lock", exported["task"]["expectedFinalWorld"]["fs"])

        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])
        self.assertEqual(grade["matchedExternalCalls"], 2)

        audit = audit_multilang_supervision([exported["task"]], {"formats": ["compact"]})
        self.assertTrue(audit["valid"], json.dumps(audit))
        self.assertTrue(audit["allReplayed"], json.dumps(audit))

        # Verify Python Bridge worker handles Ruby end-to-end even with minimal PATH
        resps = _call_py_bridge_worker(
            [
                {"op": "health", "language": "ruby"},
                {"op": "audit", "tasks": [exported["task"]], "traceFormat": "compact"},
            ],
            minimal_path=True,
        )
        self.assertTrue(resps[0]["ok"], resps[0])
        self.assertEqual(resps[0]["result"]["language"], "ruby")
        self.assertTrue(resps[1]["ok"], resps[1])
        self.assertTrue(resps[1]["result"]["valid"])
        self.assertTrue(resps[1]["result"]["allReplayed"])

    def test_ruby_function_return_json_and_throw(self) -> None:
        src = (
            "def run(items, mult)\n"
            '  raise ArgumentError, "mult must be positive" if mult <= 0\n'
            "  scaled = items.map { |x| x * mult }\n"
            '  { "sum" => scaled.sum, "scaled" => scaled, "ok" => true }\n'
            "end\n"
        )
        task_ok = {
            "id": "ruby-fn-ok",
            "family": "test/ruby-fn",
            "language": "ruby",
            "executionKind": "function",
            "source": src,
            "entry": "run",
            "args": [[1, 4, 5], 3],
        }
        prepared = prepare_multilang_task(task_ok, trace_format="compact")
        self.assertEqual(prepared["outcome"]["kind"], "return")
        self.assertEqual(realize_graph(prepared["outcome"]["graph"])[-1], {"sum": 30, "scaled": [3, 12, 15], "ok": True})

        exported = export_multilang_example(task_ok, trace_format="compact")
        self.assertTrue(_replay_exported(exported)["success"])

        task_err = {
            "id": "ruby-fn-err",
            "family": "test/ruby-fn",
            "language": "ruby",
            "executionKind": "function",
            "source": src,
            "entry": "run",
            "args": [[1, 2], 0],
        }
        prepared_err = prepare_multilang_task(task_err, trace_format="compact")
        self.assertEqual(prepared_err["outcome"]["kind"], "throw")
        self.assertEqual(
            realize_graph(prepared_err["outcome"]["graph"])[-1],
            {"name": "ArgumentError", "message": "mult must be positive"},
        )

    def test_ruby_module_function_with_stateful_fs(self) -> None:
        task = {
            "id": "ruby-mod-fn-fs",
            "family": "test/ruby-mod-fn",
            "language": "ruby",
            "executionKind": "function",
            "worldMode": "stateful",
            "realIo": True,
            "source": (
                "module Worker\n"
                "  def self.process(prefix)\n"
                '    raw = File.read("in.txt").strip\n'
                '    out = "#{prefix}:#{raw}"\n'
                '    File.write("out.txt", out + "\\n")\n'
                '    { "written" => out, "len" => out.length }\n'
                "  end\n"
                "end\n"
            ),
            "entry": "Worker.process",
            "args": ["rb"],
            "initialWorld": {"fs": {"in.txt": "hello\n"}},
        }
        exported = export_multilang_example(task, trace_format="compact")
        self.assertEqual(exported["task"]["expectedOutcome"]["value"], {"written": "rb:hello", "len": 8})
        self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["out.txt"], "rb:hello\n")
        self.assertTrue(_replay_exported(exported)["success"])

    def test_ruby_syntax_error_reports_cleanly(self) -> None:
        bad_fn = {
            "id": "ruby-syntax-fn",
            "family": "test/ruby-err",
            "language": "ruby",
            "executionKind": "function",
            "source": "def run(x\n  x + 1\n",
            "entry": "run",
            "args": [1],
        }
        with self.assertRaises(RuntimeError) as ctx:
            prepare_multilang_task(bad_fn, trace_format="actions-only")
        self.assertIn("Ruby execution failed", str(ctx.exception))

        bad_cli = {
            "id": "ruby-syntax-cli",
            "family": "test/ruby-err",
            "language": "ruby",
            "executionKind": "cli",
            "source": "def broken(\n",
            "argv": [],
            "stdin": "",
        }
        prepared = prepare_multilang_task(bad_cli, trace_format="actions-only")
        self.assertNotEqual(prepared["outcome"]["exitCode"], 0)
        self.assertIn("syntax error", prepared["outcome"]["stderr"].lower())


class TestPhpNativeExecution(unittest.TestCase):
    def test_php_multifile_cli_fs_overwrite_http_and_bridge(self) -> None:
        task = {
            "id": "php-test-multifile-io-1",
            "family": "test/php-multifile-io",
            "language": "php",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "entryFile": "main.php",
            "files": {
                "lib/util.php": (
                    "<?php\n"
                    "function normalize_token(string $s): string {\n"
                    "    return strtoupper(trim($s));\n"
                    "}\n"
                ),
                "main.php": (
                    "<?php\n"
                    "require_once __DIR__ . '/lib/util.php';\n"
                    "$base = getenv('API_BASE_URL');\n"
                    "$item = normalize_token(file_get_contents('data/input.txt'));\n"
                    "$fetched = file_get_contents($base . '/v1/fetch?item=' . urlencode($item));\n"
                    "if (!is_dir('out')) { mkdir('out', 0755, true); }\n"
                    "file_put_contents('out/stage.txt', 'draft:' . $item . \"\\n\");\n"
                    "$draft = trim(file_get_contents('out/stage.txt'));\n"
                    "$finalLine = $draft . '|' . $fetched . \"\\n\";\n"
                    "file_put_contents('out/stage.txt', $finalLine);\n"
                    "$ctx = stream_context_create([\n"
                    "    'http' => [\n"
                    "        'method' => 'POST',\n"
                    "        'header' => \"Content-Type: text/plain\\r\\n\",\n"
                    "        'content' => $finalLine,\n"
                    "    ],\n"
                    "]);\n"
                    "$committed = file_get_contents($base . '/v1/commit', false, $ctx);\n"
                    "unlink('locks/job.lock');\n"
                    "$arg = $argv[1] ?? 'none';\n"
                    "echo \"PHP_DONE:{$arg}:{$item}:{$committed}\\n\";\n"
                ),
            },
            "argv": ["p3"],
            "stdin": "",
            "initialWorld": {
                "env": {
                    "API_BASE_URL": "http://api.local",
                    "UNUSED_VAR": "ignore",
                },
                "fs": {
                    "data/input.txt": "gamma-3\n",
                    "locks/job.lock": "held\n",
                    "distractor/keep.txt": "stay\n",
                },
            },
            "httpFixtures": [
                {"method": "GET", "path": "/v1/fetch", "query": {"item": "GAMMA-3"}, "status": 200, "body": "php-payload"},
                {"method": "POST", "path": "/v1/commit", "status": 200, "body": "php-ok"},
            ],
        }

        exported = export_multilang_example(task, trace_format="compact")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        self.assertEqual(
            exported["task"]["expectedCli"],
            {"exitCode": 0, "stdout": "PHP_DONE:p3:GAMMA-3:php-ok\n", "stderr": ""},
        )

        calls = exported["task"]["fixture"]["calls"]
        sig = [
            (c["operation"], c["arguments"][0].get("method") if c["operation"] == "http.request" else c["arguments"][0])
            for c in calls
        ]
        self.assertEqual(
            sig,
            [
                ("env.get", "API_BASE_URL"),
                ("fs.readText", "data/input.txt"),
                ("http.request", "GET"),
                ("fs.writeText", "out/stage.txt"),
                ("fs.readText", "out/stage.txt"),
                ("fs.writeText", "out/stage.txt"),
                ("http.request", "POST"),
                ("fs.unlink", "locks/job.lock"),
            ],
        )
        stage_writes = [c["arguments"][1] for c in calls if c["operation"] == "fs.writeText" and c["arguments"][0] == "out/stage.txt"]
        self.assertEqual(stage_writes, ["draft:GAMMA-3\n", "draft:GAMMA-3|php-payload\n"])
        self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["out/stage.txt"], "draft:GAMMA-3|php-payload\n")
        self.assertNotIn("locks/job.lock", exported["task"]["expectedFinalWorld"]["fs"])

        grade = _replay_exported(exported)
        self.assertTrue(grade["success"])
        self.assertEqual(grade["matchedExternalCalls"], 2)

        audit = audit_multilang_supervision([exported["task"]], {"formats": ["compact"]})
        self.assertTrue(audit["valid"], json.dumps(audit))
        self.assertTrue(audit["allReplayed"], json.dumps(audit))

        # Verify Python Bridge worker handles PHP end-to-end even with minimal PATH
        resps = _call_py_bridge_worker(
            [
                {"op": "health", "language": "php"},
                {"op": "audit", "tasks": [exported["task"]], "traceFormat": "compact"},
            ],
            minimal_path=True,
        )
        self.assertTrue(resps[0]["ok"], resps[0])
        self.assertEqual(resps[0]["result"]["language"], "php")
        self.assertTrue(resps[1]["ok"], resps[1])
        self.assertTrue(resps[1]["result"]["valid"])
        self.assertTrue(resps[1]["result"]["allReplayed"])

    def test_php_function_return_json_and_throw(self) -> None:
        src = (
            "<?php\n"
            "function run(array &$items, int $mult): array {\n"
            "    if ($mult <= 0) {\n"
            "        throw new InvalidArgumentException('mult must be positive');\n"
            "    }\n"
            "    $sum = 0;\n"
            "    foreach ($items as $i => $v) {\n"
            "        $items[$i] = $v * $mult;\n"
            "        $sum += $items[$i];\n"
            "    }\n"
            "    return ['sum' => $sum, 'count' => count($items), 'ok' => true];\n"
            "}\n"
        )
        task_ok = {
            "id": "php-fn-ok",
            "family": "test/php-fn",
            "language": "php",
            "executionKind": "function",
            "source": src,
            "entry": "run",
            "args": [[2, 3, 4], 5],
        }
        prepared = prepare_multilang_task(task_ok, trace_format="compact")
        self.assertEqual(prepared["outcome"]["kind"], "return")
        roots = realize_graph(prepared["outcome"]["graph"])
        # Verify pass-by-reference mutation AND structured JSON return value
        self.assertEqual(roots[0], [10, 15, 20])
        self.assertEqual(roots[-1], {"sum": 45, "count": 3, "ok": True})

        exported = export_multilang_example(task_ok, trace_format="compact")
        self.assertTrue(_replay_exported(exported)["success"])

        task_err = {
            "id": "php-fn-err",
            "family": "test/php-fn",
            "language": "php",
            "executionKind": "function",
            "source": src,
            "entry": "run",
            "args": [[1, 2], -2],
        }
        prepared_err = prepare_multilang_task(task_err, trace_format="compact")
        self.assertEqual(prepared_err["outcome"]["kind"], "throw")
        self.assertEqual(
            realize_graph(prepared_err["outcome"]["graph"])[-1],
            {"name": "InvalidArgumentException", "message": "mult must be positive"},
        )

    def test_php_class_method_function_with_stateful_fs(self) -> None:
        task = {
            "id": "php-cls-fn-fs",
            "family": "test/php-cls-fn",
            "language": "php",
            "executionKind": "function",
            "worldMode": "stateful",
            "realIo": True,
            "source": (
                "<?php\n"
                "class Processor {\n"
                "    public static function handle(string $prefix): array {\n"
                "        $raw = trim(file_get_contents('in.txt'));\n"
                "        $out = $prefix . ':' . $raw;\n"
                "        file_put_contents('out.txt', $out . \"\\n\");\n"
                "        return ['written' => $out, 'len' => strlen($out)];\n"
                "    }\n"
                "}\n"
            ),
            "entry": "Processor::handle",
            "args": ["php"],
            "initialWorld": {"fs": {"in.txt": "world\n"}},
        }
        exported = export_multilang_example(task, trace_format="compact")
        self.assertEqual(exported["task"]["expectedOutcome"]["value"], {"written": "php:world", "len": 9})
        self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["out.txt"], "php:world\n")
        self.assertTrue(_replay_exported(exported)["success"])

    def test_php_syntax_error_reports_cleanly(self) -> None:
        bad_fn = {
            "id": "php-syntax-fn",
            "family": "test/php-err",
            "language": "php",
            "executionKind": "function",
            "source": "<?php\nfunction run($x { return $x; }\n",
            "entry": "run",
            "args": [1],
        }
        with self.assertRaises(RuntimeError) as ctx:
            prepare_multilang_task(bad_fn, trace_format="actions-only")
        self.assertIn("PHP execution failed", str(ctx.exception))

        bad_cli = {
            "id": "php-syntax-cli",
            "family": "test/php-err",
            "language": "php",
            "executionKind": "cli",
            "source": "<?php\necho (1 + ;\n",
            "argv": [],
            "stdin": "",
        }
        prepared = prepare_multilang_task(bad_cli, trace_format="actions-only")
        self.assertNotEqual(prepared["outcome"]["exitCode"], 0)
        self.assertIn("parse error", prepared["outcome"]["stderr"].lower())


if __name__ == "__main__":
    unittest.main()
