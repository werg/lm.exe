"""Wave 14 unit & live-bridge integration tests:
- 16/16 healthy languages via live bridges (js, ts, wasm, py, sql, java, rust, c, cpp, bash, perl, tcl, awk, lua, jq, zig)
- Language #16: Native Zig 0.14.0 (`ZIG_TRACE_HELPER` / `instrument_zig_source` via `__TINKER_TRACE_FILE`,
  2x native determinism, untraced-vs-traced parity, comptime/error-unions/errdefer/optionals/packed structs,
  CLI, multi-file `@import` + `code.load`/`outline`/`imports`, and stateful host RPC)
- metrics.py bucket routing & learning.py `polyglot_boost` for `zig`
- Real C -> LLVM `wasm32-freestanding` `compact-ir` parity (including `-64` & `[p0+64]` edge cases) via live JS bridge
- PolyglotExecBench v1-Ext schema & `eval-polyglot-bench.py` compatibility
- Streaming 16-language Stage 13 corpus builder (`tools/build-stage13-16lang-corpus.py`) unit test
"""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tinker_js.learning import difficulty_weight
from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket
from tinker_js.polyglot_bench import (
    ALL_POLYGLOT_BENCH_TRACKS,
    POLYGLOT_BENCH_EXT_TRACKS,
    POLYGLOT_BENCH_TRACKS,
    summarize_polyglot_bench_records,
)
from tinker_js.runner import Bridge, _step_action
from tinker_multilang.codebase import (
    build_multilang_imports,
    index_multilang_file,
    serve_multilang_code_load,
)
from tinker_multilang.execution import (
    MULTILANG_LANGUAGES,
    _execute_zig_native,
    _resolve_zig_bin,
    export_multilang_example,
    normalize_multilang_task,
)
from tinker_multilang.tracers import ZIG_TRACE_HELPER, instrument_zig_source

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_16_LANGUAGES = (
    "js", "ts", "wasm", "py", "sql", "java", "rust", "c", "cpp", "bash", "perl", "tcl", "awk", "lua", "jq", "zig"
)


def _load_script_module(rel_path: str, name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _replay_exported_on_bridge(bridge: Bridge, exported: dict) -> dict:
    started = bridge.request("start", task=exported["task"])
    sid = started["sessionId"]
    try:
        messages = exported["messages"]
        pos = 0
        grade: dict = {}
        done = False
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
            resp = bridge.request("step", sessionId=sid, action=_step_action(msg), generatedTokens=0)
            actual_obs = resp.get("messages") or []
            if actual_obs != expected_obs:
                raise AssertionError(f"Observation mismatch at {pos}: {actual_obs!r} != {expected_obs!r}")
            if resp.get("done"):
                done = True
                grade = resp.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
                break
            pos = look
        if not done:
            raise AssertionError("Replay did not finish")
        return grade
    finally:
        bridge.request("close", sessionId=sid)


class TestWave14ZigOssWasmExtBench(unittest.TestCase):
    def test_01_all_16_languages_bridge_health(self) -> None:
        self.assertIn("zig", MULTILANG_LANGUAGES)
        self.assertTrue(Path(_resolve_zig_bin()).is_file())
        self.assertIn("__TINKER_TRACE_FILE", ZIG_TRACE_HELPER)

        with Bridge(REPO_ROOT, timeout=30) as bridge:
            for lang in ALL_16_LANGUAGES:
                res = bridge.request("health", language=lang)
                self.assertIsInstance(res, dict, f"Health response for {lang} must be dict")
                self.assertTrue(res.get("schema"), f"Health response for {lang} missing schema: {res}")

    def test_02_metrics_buckets_and_learning_polyglot_boost_for_zig(self) -> None:
        self.assertIn("zig", EVAL_BUCKETS)
        self.assertEqual(task_eval_bucket({"id": "zig-w14-1", "task": {"language": "zig"}}), "zig")
        self.assertEqual(task_eval_bucket({"id": "zig-custom-2"}), "zig")
        self.assertEqual(task_eval_bucket({"id": "x", "features": ["zig"]}), "zig")

        cfg = {"difficulty_sampling": {"enabled": True, "polyglot_boost": 2.5}}
        zig_row = {"id": "t-zig", "task": {"language": "zig"}, "metadata": {"language": "zig", "tier": 3, "features": ["zig"]}}
        py_row = {"id": "t-py", "task": {"language": "py"}, "metadata": {"language": "py", "tier": 3, "features": ["python"]}}
        self.assertAlmostEqual(difficulty_weight(zig_row, cfg, {}), 2.5)
        self.assertAlmostEqual(difficulty_weight(py_row, cfg, {}), 1.0)

    def test_03_zig_native_execution_semantic_tracer_2x_and_parity(self) -> None:
        source = """
const Header = packed struct(u32) {
    tag: u8,
    flags: u8,
    val: u16,
};

const CalcErr = error{ OverLimit };

fn addSat(comptime T: type, a: T, b: T) T {
    return a +| b;
}

pub fn run(nums: []i64, raw_hdr: u32, limit: i64) CalcErr!i64 {
    const h: Header = @bitCast(raw_hdr);
    var acc: i64 = @as(i64, addSat(u16, h.val, @as(u16, h.tag)));
    for (nums) |*x| {
        const prev = x.*;
        x.* = x.* *% 2;
        errdefer x.* = prev;
        acc += x.*;
        if (acc > limit) return error.OverLimit;
    }
    return acc;
}
""".strip()
        inst_src = instrument_zig_source(source)
        self.assertIn("__tinker_zig_trace.enter", inst_src)
        self.assertIn("__tinker_zig_trace.loopIter", inst_src)

        task = {
            "id": "test-zig-parity",
            "family": "test-zig-parity",
            "language": "zig",
            "entry": "run",
            "args": [[3, 4], 0x000A_00_05, 100],
            "source": source,
        }
        norm = normalize_multilang_task(task)
        uninst = _execute_zig_native(norm, instrument=False, runs=2)
        inst = _execute_zig_native(norm, instrument=True, runs=2)
        self.assertEqual(uninst["outcome"], inst["outcome"])
        self.assertTrue(inst["rawTrace"].strip(), "Expected non-empty Zig semantic trace")

        exported = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        self.assertTrue(exported["metadata"]["traceAudit"]["replayVerified"])
        self.assertGreater(exported["metadata"]["traceAudit"]["narrationLines"], 0)
        final_text = exported["messages"][-1]["content"][-1]["text"]
        self.assertIn('"arguments":[[6,8],', final_text)
        self.assertIn('"value":29', final_text)

        # Error union throw + errdefer rollback
        err_task = {**task, "id": "test-zig-err", "args": [[3, 4], 0x000A_00_05, 25]}
        err_exp = export_multilang_example(err_task)
        err_text = err_exp["messages"][-1]["content"][-1]["text"]
        self.assertIn('"kind":"throw"', err_text)
        self.assertIn('"name":"ZigError"', err_text)
        self.assertIn("OverLimit", err_text)
        # First element mutated (3->6), second rolled back by errdefer (4->4)
        self.assertIn('"arguments":[[6,4],', err_text)

    def test_04_zig_cli_multifile_code_load_and_stateful_host_rpc(self) -> None:
        cli_task = {
            "id": "test-zig-cli",
            "family": "test-zig-cli",
            "language": "zig",
            "executionKind": "cli",
            "argv": ["5"],
            "stdin": "10\n20\n",
            "source": """
const std = @import("std");
pub fn main() !void {
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const alloc = fba.allocator();
    const argv = try std.process.argsAlloc(alloc);
    const add = try std.fmt.parseInt(i64, argv[1], 10);
    const raw = try std.io.getStdIn().reader().readAllAlloc(alloc, 1024);
    var sum: i64 = 0;
    var it = std.mem.splitScalar(u8, raw, '\\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        sum += try std.fmt.parseInt(i64, line, 10);
    }
    try std.io.getStdOut().writer().print("sum={d}\\n", .{sum + add});
    if (sum < 50) {
        try std.io.getStdErr().writer().print("low\\n", .{});
        std.process.exit(3);
    }
}
""".strip(),
        }
        cli_exp = export_multilang_example(cli_task)
        self.assertTrue(cli_exp["metadata"]["traceAudit"]["replayVerified"])
        cli_text = cli_exp["messages"][-1]["content"][-1]["text"]
        self.assertIn('"exitCode":3', cli_text)
        self.assertIn('sum=35\\n', cli_text)
        self.assertIn('low\\n', cli_text)

        files = {
            "main.zig": """
const std = @import("std");
const host = @import("host.zig");
const helper = @import("lib/helper.zig");

pub fn run(alloc: std.mem.Allocator, tag: []const u8) !i64 {
    const mode = (try host.envGet(alloc, "MODE")) orelse "std";
    const cur = (try host.kvGetInt("acc")) orelse 0;
    const raw = if (try host.fsExists("inc.txt")) try host.fsReadText(alloc, "inc.txt") else "0";
    const inc = try std.fmt.parseInt(i64, std.mem.trim(u8, raw, " \\r\\n"), 10);
    const next_val = helper.step(cur, inc, mode);
    try host.kvSetInt("acc", next_val);
    const out = try std.fmt.allocPrint(alloc, "{s}:{s}={d}", .{ mode, tag, next_val });
    try host.fsWriteText("done.txt", out);
    return next_val;
}
""".strip(),
            "lib/helper.zig": """
const std = @import("std");

pub fn step(cur: i64, inc: i64, mode: []const u8) i64 {
    if (std.mem.eql(u8, mode, "fast")) return cur + inc * 2;
    return cur + inc;
}
""".strip(),
        }
        idx = index_multilang_file(files["lib/helper.zig"], "lib/helper.zig", "zig")
        self.assertEqual([s.name for s in idx.symbols], ["step"])
        imp = build_multilang_imports(files, files["main.zig"], "main.zig", "zig")
        self.assertEqual(imp["imports"][0]["resolved_path"], "lib/helper.zig")
        out_res = serve_multilang_code_load(files, [{"path": "lib/helper.zig", "mode": "outline"}], language="zig")
        self.assertIn("step", out_res[0]["content"])

        mf_task = {
            "id": "test-zig-mf-host",
            "family": "test-zig-mf-host",
            "language": "zig",
            "entry": "run",
            "entryFile": "main.zig",
            "files": files,
            "args": ["job9"],
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {"env": {"MODE": "fast"}, "fs": {"inc.txt": "6"}, "kv": {"acc": 10}},
            "codeLoadPlan": [[{"path": "lib/helper.zig"}]],
        }
        with Bridge(REPO_ROOT, timeout=60) as bridge:
            exported = bridge.request("export", task=mf_task)
            self.assertEqual(exported["metadata"]["codeLoadCalls"], 1)
            self.assertEqual(exported["task"]["expectedFinalWorld"]["kv"]["acc"], 22)
            self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["done.txt"], "fast:job9=22")
            grade = _replay_exported_on_bridge(bridge, exported)
            self.assertTrue(grade["success"])

    def test_05_oss_c_llvm_wasm_compact_ir_negative_and_offset64_parity(self) -> None:
        zig_bin = _resolve_zig_bin()
        c_src = r"""
#include <stdint.h>
__attribute__((export_name("check_offset64_mask")))
int32_t check_offset64_mask(const uint32_t *buf, uint32_t mask_byte) {
    uint32_t v = buf[16];
    int32_t masked = ((int32_t)mask_byte) & -64;
    return (int32_t)(v + (uint32_t)masked);
}
"""
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "k.c"
            w_path = Path(td) / "k.wasm"
            c_path.write_text(c_src, encoding="utf-8")
            comp = subprocess.run(
                [
                    zig_bin, "cc", "-target", "wasm32-freestanding", "-Os", "-nostdlib",
                    "-fno-builtin", "-Wl,--no-entry", "-Wl,--export=check_offset64_mask",
                    "-Wl,-z,stack-size=4096", "-Wl,--initial-memory=65536",
                    "-o", str(w_path), str(c_path),
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            wasm_b64 = base64.b64encode(w_path.read_bytes()).decode("ascii")

        # Put uint32 100 at 49152 + 64 = 49216
        task = {
            "id": "test-w14-wasm-offset64",
            "family": "test-w14-wasm-offset64",
            "language": "wasm",
            "format": "compact-ir",
            "wasmBase64": wasm_b64,
            "entry": "check_offset64_mask",
            "args": [49152, 0xC5],
            "initialMemory": [{"offset": 49152 + 64, "hex": "64000000"}],
        }
        with Bridge(REPO_ROOT, timeout=30) as bridge:
            exported = bridge.request("export", task=task)
            self.assertTrue(exported["metadata"]["v8Verified2x"])
            self.assertTrue(exported["metadata"]["traceAudit"]["replayVerified"])
            grade = _replay_exported_on_bridge(bridge, exported)
            self.assertTrue(grade["success"])
            # 100 + (0xC5 & -64 = 192) = 292
            final_text = exported["messages"][-1]["content"][-1]["text"]
            self.assertIn("292", final_text)

    def test_06_polyglot_bench_v1_ext_and_streaming_corpus_builder(self) -> None:
        self.assertEqual(len(POLYGLOT_BENCH_TRACKS), 8)
        self.assertEqual(len(POLYGLOT_BENCH_EXT_TRACKS), 8)
        self.assertGreaterEqual(len(ALL_POLYGLOT_BENCH_TRACKS), 16)
        self.assertIn("zig-native", POLYGLOT_BENCH_EXT_TRACKS)

        eval_cli = _load_script_module("tools/eval-polyglot-bench.py", "eval_polyglot_bench_cli")
        self.assertEqual(eval_cli._parse_tracks("zig-native,lua-native"), ["zig-native", "lua-native"])
        self.assertEqual(eval_cli._parse_tracks("rust-native,cpp-native"), ["rust-native", "cpp-native"])

        # Summary handles v1-ext track names cleanly
        summary = summarize_polyglot_bench_records([
            {
                "task_id": "peb-ext-zig-1",
                "family": "peb-ext-zig-f",
                "track": "zig-native",
                "language": "zig",
                "pair_id": "p1",
                "success": True,
                "grade": {"success": True, "reward": 1.0},
                "complete": True,
                "generated_tokens": 120,
                "turns": 1,
                "wall_clock_seconds": 0.2,
            }
        ])
        self.assertIn("zig-native", summary["by_track"])
        self.assertEqual(summary["by_track"]["zig-native"]["task_accuracy"], 1.0)

        # Unit-test streaming 16-lang corpus builder (audit-only + merge + leak detection)
        builder = _load_script_module("tools/build-stage13-16lang-corpus.py", "stage13_16lang_builder")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            base_shard = d / "base.jsonl"
            new_shard = d / "wave14.jsonl"
            bench_file = d / "bench.jsonl"
            out_file = d / "merged.jsonl"

            base_rows = [
                {"id": "b1", "family": "fb1", "split": "validation", "sourceHash": "sh1", "task": {"id": "b1", "language": "py", "source": "def f(): return 1"}},
                {"id": "b2", "family": "fb2", "split": "train", "sourceHash": "sh2", "task": {"id": "b2", "language": "js", "source": "function g(){return 2}"}},
            ]
            new_rows = [
                {"id": "z1", "family": "fz1", "sourceHash": "sh3", "task": {"id": "z1", "language": "zig", "source": "pub fn run() i64 { return 3; }"}},
            ]
            bench_rows = [
                {"id": "peb1", "family": "fpeb1", "sourceHash": "sh99", "task": {"id": "peb1", "language": "zig", "source": "pub fn run() i64 { return 99; }"}},
            ]
            for path, rows in ((base_shard, base_rows), (new_shard, new_rows), (bench_file, bench_rows)):
                path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # 1. --audit-only writes NO output file
            rep_audit = builder.build_or_audit_stage13_16lang(
                shards=[("stage13-11lang-base", base_shard), ("wave14-zig-osswasm", new_shard)],
                benchmarks=[bench_file],
                output_path=out_file,
                manifest_path=None,
                audit_only=True,
            )
            self.assertFalse(out_file.exists())
            self.assertTrue(rep_audit["zeroLeakage"])
            self.assertEqual(rep_audit["totalRows"], 3)
            self.assertEqual(rep_audit["valRowsPreserved"], 1)
            self.assertEqual(rep_audit["countsByLanguage"], {"js": 1, "py": 1, "zig": 1})

            # 2. Full merge preserves val=1 and sets wave14 row to split="train"
            rep_merge = builder.build_or_audit_stage13_16lang(
                shards=[("stage13-11lang-base", base_shard), ("wave14-zig-osswasm", new_shard)],
                benchmarks=[bench_file],
                output_path=out_file,
                manifest_path=d / "manifest.json",
                audit_only=False,
            )
            self.assertTrue(out_file.is_file())
            self.assertEqual(rep_merge["countsBySplit"], {"train": 2, "validation": 1})
            merged_lines = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(merged_lines[0]["split"], "validation")
            self.assertEqual(merged_lines[2]["split"], "train")


if __name__ == "__main__":
    unittest.main()
