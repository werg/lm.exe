"""Unit tests for Lean 4 & Dafny multi-file real-IO native execution, tracing, indexing, and bridge replay."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import unittest

from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket
from tinker_js.runner import Bridge
from tinker_multilang.codebase import (
    build_multilang_imports,
    build_multilang_outline,
    index_multilang_file,
    normalized_multilang_source_digest,
)
from tinker_multilang.execution import (
    MULTILANG_LANGUAGES,
    export_multilang_example,
    prepare_multilang_task,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _has_lean() -> bool:
    return (
        (Path.home() / ".elan/toolchains/leanprover--lean4---v4.36.0/bin/lean").is_file()
        or (Path.home() / ".elan/bin/lean").is_file()
        or bool(shutil.which("lean"))
    )


def _has_dafny() -> bool:
    return (
        (Path.home() / ".local/bin/dafny").is_file()
        or (Path.home() / ".local/opt/dafny/dafny").is_file()
        or bool(shutil.which("dafny"))
    )


class TestLeanDafnyRegistrationAndIndexing(unittest.TestCase):
    def test_languages_registered(self) -> None:
        self.assertIn("lean", MULTILANG_LANGUAGES)
        self.assertIn("dafny", MULTILANG_LANGUAGES)
        self.assertIn("lean", EVAL_BUCKETS)
        self.assertIn("dafny", EVAL_BUCKETS)
        self.assertEqual(task_eval_bucket({"id": "lean-cbor-1", "task": {"language": "lean"}}), "lean")
        self.assertEqual(task_eval_bucket({"id": "dafny-bptree-1", "task": {"language": "dafny"}}), "dafny")

    def test_lean_codebase_index_outline_imports_and_digest(self) -> None:
        lib_src = (
            "/- nested /- comment -/ -/\n"
            "namespace MathLib\n"
            "def addOne (n : Nat) : Nat :=\n"
            "  n + 1\n"
            "theorem addOne_pos (n : Nat) : addOne n > 0 := by\n"
            "  simp [addOne]\n"
            "end MathLib\n"
        )
        entry_src = (
            "import MathLib\n"
            "-- entry point\n"
            "def main (args : List String) : IO Unit := do\n"
            "  IO.println (MathLib.addOne 4)\n"
        )
        files = {"vendor/MathLib.lean": lib_src, "src/Main.lean": entry_src}
        idx = index_multilang_file(lib_src, "vendor/MathLib.lean", "lean")
        names = [s.name for s in idx.symbols]
        self.assertIn("addOne", names)
        self.assertIn("addOne_pos", names)

        outline = build_multilang_outline(lib_src, "vendor/MathLib.lean", "lean")
        self.assertIn("addOne", outline["content"])

        imp = build_multilang_imports(files, entry_src, "src/Main.lean", "lean")
        self.assertEqual(len(imp["imports"]), 1)
        self.assertEqual(imp["imports"][0]["resolved_path"], "vendor/MathLib.lean")

        d1 = normalized_multilang_source_digest("def x := 1 -- comment\n", "lean")
        d2 = normalized_multilang_source_digest("def   x  :=  1  /- block -/\n", "lean")
        self.assertEqual(d1, d2)

    def test_dafny_codebase_index_outline_imports(self) -> None:
        lib_src = (
            "module Acc {\n"
            "  function Double(n: int): int\n"
            "    ensures Double(n) == 2 * n\n"
            "  {\n"
            "    2 * n\n"
            "  }\n"
            "}\n"
        )
        entry_src = (
            'include "../vendor/Acc.dfy"\n'
            "method Main(args: seq<string>) {\n"
            "  print Acc.Double(7), \"\\n\";\n"
            "}\n"
        )
        files = {"vendor/Acc.dfy": lib_src, "src/Main.dfy": entry_src}
        idx = index_multilang_file(lib_src, "vendor/Acc.dfy", "dafny")
        names = [s.name for s in idx.symbols]
        self.assertIn("Acc", names)
        self.assertIn("Double", names)

        imp = build_multilang_imports(files, entry_src, "src/Main.dfy", "dafny")
        self.assertTrue(any(i.get("resolved_path") == "vendor/Acc.dfy" for i in imp["imports"]))


@unittest.skipUnless(_has_lean(), "Lean 4 toolchain not installed")
class TestLeanNativeExecution(unittest.TestCase):
    def test_multifile_real_io_strace_and_bridge_replay(self) -> None:
        task = {
            "id": "lean-test-multifile-io-1",
            "family": "test/lean-multifile-io",
            "language": "lean",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "entryFile": "src/Main.lean",
            "files": {
                "vendor/Codec.lean": (
                    "namespace Codec\n"
                    "def checksumList (xs : List Char) : Nat :=\n"
                    "  xs.foldl (fun acc c => acc + c.toNat) 0\n"
                    "theorem checksumList_nil : checksumList [] = 0 := rfl\n"
                    "def checksum (s : String) : Nat := checksumList s.toList\n"
                    "end Codec\n"
                ),
                "src/Main.lean": (
                    "import Codec\n"
                    "def main (args : List String) : IO Unit := do\n"
                    "  let tag := (← IO.getEnv \"TAG\").getD \"none\"\n"
                    "  let body ← IO.FS.readFile ⟨\"data/in.txt\"⟩\n"
                    "  let sum := Codec.checksum body\n"
                    "  let out := s!\"{tag}:{args.headD \"def\"}:{sum}\"\n"
                    "  IO.FS.writeFile ⟨\"out.txt\"⟩ (out ++ \"\\n\")\n"
                    "  IO.println out\n"
                ),
            },
            "argv": ["run1"],
            "stdin": "",
            "initialWorld": {
                "env": {"TAG": "v4"},
                "fs": {"data/in.txt": "AB"},
            },
            "fixture": {"calls": []},
            "declaredTools": ["code.load", "env.get", "fs.readText", "fs.writeText"],
        }
        prepared = prepare_multilang_task(task, trace_format="compact", verify_native=True)
        self.assertTrue(prepared["native2xVerified"])
        self.assertTrue(prepared["traceParityVerified"])
        self.assertEqual(prepared["outcome"], {"kind": "cli", "exitCode": 0, "stdout": "v4:run1:131\n", "stderr": ""})
        self.assertEqual(prepared["finalWorld"]["fs"]["out.txt"], "v4:run1:131\n")

        ops = [c["operation"] for c in prepared["fixture"]["calls"]]
        self.assertIn("env.get", ops)
        self.assertIn("fs.readText", ops)
        self.assertIn("fs.writeText", ops)

        exported = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        with Bridge(REPO_ROOT) as bridge:
            health = bridge.request("health", language="lean")
            self.assertIn("lean", health["languages"])
            audit = bridge.request("audit", tasks=[exported["task"]], traceFormat="compact")
            self.assertTrue(audit["valid"], json.dumps(audit))
            self.assertTrue(audit["allReplayed"], json.dumps(audit))


@unittest.skipUnless(_has_dafny(), "Dafny 4 toolchain not installed")
class TestDafnyNativeExecution(unittest.TestCase):
    def test_multifile_real_io_strace_and_bridge_replay(self) -> None:
        task = {
            "id": "dafny-test-multifile-io-1",
            "family": "test/dafny-multifile-io",
            "language": "dafny",
            "executionKind": "cli",
            "worldMode": "stateful",
            "realIo": True,
            "entryFile": "src/Main.dfy",
            "files": {
                "vendor/MathSpec.dfy": (
                    "module MathSpec {\n"
                    "  function SumLen(s: string): nat\n"
                    "    ensures SumLen(s) == |s|\n"
                    "  {\n"
                    "    |s|\n"
                    "  }\n"
                    "}\n"
                ),
                "vendor/host_env.py": (
                    "import os\n"
                    "import _dafny\n"
                    "class default__:\n"
                    "    @staticmethod\n"
                    "    def GetEnv(key):\n"
                    "        k = key.VerbatimString(False) if hasattr(key, 'VerbatimString') else str(key)\n"
                    "        return _dafny.SeqWithoutIsStrInference(os.environ.get(k, ''))\n"
                ),
                "src/Main.dfy": (
                    'include "../vendor/MathSpec.dfy"\n'
                    'module {:extern "host_env"} HostEnv {\n'
                    "  method {:extern} GetEnv(key: string) returns (val: string)\n"
                    "}\n"
                    "import Std.FileIO\n"
                    "method Main(args: seq<string>) {\n"
                    "  var tag := HostEnv.GetEnv(\"TAG\");\n"
                    "  var r := FileIO.ReadBytesFromFile(\"data/in.txt\");\n"
                    "  var n := if r.Success? then |r.value| else 0;\n"
                    "  var s := tag + \":\" + (if |args| > 1 then args[1] else \"none\");\n"
                    "  var w := FileIO.WriteBytesToFile(\"out.txt\", [65 as bv8, 10 as bv8]);\n"
                    "  print s, \":\", MathSpec.SumLen(s), \":\", n, \"\\n\";\n"
                    "}\n"
                ),
            },
            "argv": ["ok"],
            "stdin": "",
            "initialWorld": {
                "env": {"TAG": "dfy"},
                "fs": {"data/in.txt": "hello"},
            },
            "fixture": {"calls": []},
            "declaredTools": ["code.load", "env.get", "fs.readText", "fs.writeText"],
        }
        prepared = prepare_multilang_task(task, trace_format="compact", verify_native=True)
        self.assertTrue(prepared["native2xVerified"])
        self.assertTrue(prepared["traceParityVerified"])
        self.assertEqual(prepared["outcome"], {"kind": "cli", "exitCode": 0, "stdout": "dfy:ok:6:5\n", "stderr": ""})
        self.assertEqual(prepared["finalWorld"]["fs"]["out.txt"], "A\n")

        ops = [c["operation"] for c in prepared["fixture"]["calls"]]
        self.assertIn("env.get", ops)
        self.assertIn("fs.readText", ops)
        self.assertIn("fs.writeText", ops)

        exported = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        with Bridge(REPO_ROOT) as bridge:
            health = bridge.request("health", language="dafny")
            self.assertIn("dafny", health["languages"])
            audit = bridge.request("audit", tasks=[exported["task"]], traceFormat="compact")
            self.assertTrue(audit["valid"], json.dumps(audit))
            self.assertTrue(audit["allReplayed"], json.dumps(audit))


if __name__ == "__main__":
    unittest.main()
