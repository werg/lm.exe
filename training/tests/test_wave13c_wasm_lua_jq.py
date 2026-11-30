"""Wave 13C unit & live-bridge integration tests:
- 15/15 healthy languages via live bridges (js, ts, wasm, py, sql, java, rust, c, cpp, bash, perl, tcl, awk, lua, jq)
- Language #14: Native Lua 5.4.7 (`debug.sethook` semantic tracer, function/CLI/multifile/stateful host RPC, 2x + traced parity)
- Language #15: Native Standalone `jq` 1.8.1 (pipeline-stage tracer, `--arg`/`--argjson`/`-n`/`-s`/`-L` multifile, 2x + traced parity)
- metrics.py bucket routing & learning.py `polyglot_boost` for `lua` and `jq`
- Real LLVM-compiled C -> `wasm32-freestanding` `compact-ir` + linear-memory diff execution parity via live JS bridge
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tinker_js.learning import difficulty_weight
from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket
from tinker_js.runner import Bridge, _step_action
from tinker_multilang.codebase import (
    build_multilang_imports,
    build_multilang_outline,
    index_multilang_file,
    serve_multilang_code_load,
)
from tinker_multilang.execution import (
    MULTILANG_LANGUAGES,
    _execute_jq_native,
    _execute_lua_native,
    _resolve_jq_bin,
    _resolve_lua_bin,
    create_multilang_session,
    export_multilang_example,
    normalize_multilang_task,
    prepare_multilang_task,
)
from tinker_multilang.tracers import extract_jq_trace_and_stderr, instrument_jq_source

REPO_ROOT = Path(__file__).resolve().parents[2]
ALL_15_LANGUAGES = (
    "js", "ts", "wasm", "py", "sql", "java", "rust", "c", "cpp", "bash", "perl", "tcl", "awk", "lua", "jq"
)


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


class TestWave13CWasmLuaJq(unittest.TestCase):
    def test_01_all_15_languages_bridge_health(self) -> None:
        self.assertIn("lua", MULTILANG_LANGUAGES)
        self.assertIn("jq", MULTILANG_LANGUAGES)
        self.assertTrue(Path(_resolve_lua_bin()).is_file())
        self.assertTrue(Path(_resolve_jq_bin()).is_file())

        with Bridge(REPO_ROOT, timeout=30) as bridge:
            for lang in ALL_15_LANGUAGES:
                res = bridge.request("health", language=lang)
                self.assertIsInstance(res, dict, f"Health response for {lang} must be dict")
                self.assertTrue(res.get("schema"), f"Health response for {lang} missing schema: {res}")

    def test_02_metrics_buckets_and_learning_polyglot_boost(self) -> None:
        self.assertIn("lua", EVAL_BUCKETS)
        self.assertIn("jq", EVAL_BUCKETS)
        self.assertEqual(task_eval_bucket({"id": "lua-w13c-1", "task": {"language": "lua"}}), "lua")
        self.assertEqual(task_eval_bucket({"id": "jq-w13c-1", "task": {"language": "jq"}}), "jq")
        self.assertEqual(task_eval_bucket({"id": "x", "features": ["lua"]}), "lua")
        self.assertEqual(task_eval_bucket({"id": "y", "features": ["jq"]}), "jq")

        cfg = {"difficulty_sampling": {"enabled": True, "polyglot_boost": 2.25}}
        lua_row = {"id": "t-lua", "task": {"language": "lua"}, "metadata": {"language": "lua", "tier": 3, "features": ["lua"]}}
        jq_row = {"id": "t-jq", "task": {"language": "jq"}, "metadata": {"language": "jq", "tier": 3, "features": ["jq"]}}
        py_row = {"id": "t-py", "task": {"language": "py"}, "metadata": {"language": "py", "tier": 3, "features": ["python"]}}

        self.assertAlmostEqual(difficulty_weight(lua_row, cfg, {}), 2.25)
        self.assertAlmostEqual(difficulty_weight(jq_row, cfg, {}), 2.25)
        self.assertAlmostEqual(difficulty_weight(py_row, cfg, {}), 1.0)

    def test_03_lua_native_sethook_parity_metatables_coroutines_and_errors(self) -> None:
        source = """
local Vec = {}
Vec.__index = Vec
function Vec.new(x, y) return setmetatable({ x = x, y = y }, Vec) end
function Vec.__add(a, b) return Vec.new(a.x + b.x, a.y + b.y) end

function compute(arr, scale)
  if scale < 0 then error("negative scale", 0) end
  local co = coroutine.create(function()
    local acc = Vec.new(0, 0)
    for i = 1, #arr do
      arr[i] = arr[i] * scale
      acc = acc + Vec.new(arr[i], i)
      coroutine.yield(acc.x)
    end
    return acc
  end)
  local steps = {}
  local final_vec = nil
  while coroutine.status(co) ~= "dead" do
    local ok, v = coroutine.resume(co)
    if not ok then error(v, 0) end
    if type(v) == "table" then final_vec = v else steps[#steps + 1] = v end
  end
  return { steps = steps, x = final_vec.x, y = final_vec.y }
end
""".strip()
        task = {
            "id": "test-lua-vec-coro",
            "family": "test-lua-vec-coro",
            "language": "lua",
            "entry": "compute",
            "args": [[2, 3, 4], 2],
            "source": source,
        }
        norm = normalize_multilang_task(task)
        uninst = _execute_lua_native(norm, instrument=False, runs=2)
        inst = _execute_lua_native(norm, instrument=True, runs=2)
        self.assertEqual(uninst["outcome"], inst["outcome"])
        self.assertTrue(inst["rawTrace"].strip(), "Expected non-empty debug.sethook trace")

        exported = export_multilang_example(task, trace_format="compact", reasoning_channel="thinking")
        self.assertEqual(exported["metadata"]["traceRenderer"], "native-lua-sethook-compact")
        self.assertTrue(exported["metadata"]["native2xVerified"])
        self.assertTrue(exported["metadata"]["traceParityVerified"])
        self.assertTrue(exported["metadata"]["traceAudit"]["replayVerified"])
        self.assertGreater(exported["metadata"]["traceAudit"]["narrationLines"], 0)
        final_text = exported["messages"][-1]["content"][-1]["text"]
        self.assertIn('"arguments":[[4,6,8],2]', final_text)
        self.assertIn('"x":18', final_text)

        # Throw path
        throw_task = {**task, "id": "test-lua-vec-throw", "args": [[2, 3], -1]}
        exported_throw = export_multilang_example(throw_task)
        throw_text = exported_throw["messages"][-1]["content"][-1]["text"]
        self.assertIn('"kind":"throw"', throw_text)
        self.assertIn('"name":"LuaError"', throw_text)
        self.assertIn("negative scale", throw_text)

    def test_04_lua_cli_multifile_and_stateful_host_rpc_live_bridge(self) -> None:
        # 1. CLI mode with non-zero os.exit
        cli_task = {
            "id": "test-lua-cli",
            "family": "test-lua-cli",
            "language": "lua",
            "executionKind": "cli",
            "argv": ["3"],
            "stdin": "a\nb\n",
            "source": 'local n = tonumber(arg[1]); local c = 0; for _ in io.lines() do c = c + 1 end; print("count=" .. c); if c < n then io.stderr:write("short\\n"); os.exit(2) end',
        }
        cli_exp = export_multilang_example(cli_task)
        self.assertTrue(cli_exp["metadata"]["traceAudit"]["replayVerified"])
        cli_text = cli_exp["messages"][-1]["content"][-1]["text"]
        self.assertIn('"exitCode":2', cli_text)
        self.assertIn('count=2\\n', cli_text)

        # 2. Multi-file require + stateful host RPC + batched reads
        files = {
            "main.lua": """
local calc = require("lib.calc")

function run_job(name)
  local env = host.env_get("ENV")
  local prev = host.kv_get("total") or 0
  local txt = host.fs_exists("seed.txt") and host.fs_read_text("seed.txt") or "0"
  local next_val = calc.bump(prev, tonumber(txt))
  host.kv_set("total", next_val)
  host.fs_write_text("out.txt", env .. ":" .. name .. ":" .. tostring(next_val))
  return next_val
end
""".strip(),
            "lib/calc.lua": """
local M = {}

function M.bump(a, b)
  return a + b + 1
end

return M
""".strip(),
        }
        # Verify codebase indexer & outline/imports for Lua
        idx = index_multilang_file(files["lib/calc.lua"], "lib/calc.lua", "lua")
        self.assertEqual([s.name for s in idx.symbols], ["M.bump"])
        imp = build_multilang_imports(files, files["main.lua"], "main.lua", "lua")
        self.assertEqual(imp["imports"][0]["resolved_path"], "lib/calc.lua")
        out_res = serve_multilang_code_load(files, [{"path": "lib/calc.lua", "mode": "outline"}], language="lua")
        self.assertIn("M.bump", out_res[0]["content"])

        host_task = {
            "id": "test-lua-mf-host",
            "family": "test-lua-mf-host",
            "language": "lua",
            "entry": "run_job",
            "entryFile": "main.lua",
            "files": files,
            "args": ["nightly"],
            "worldMode": "stateful",
            "batchCommutativeReads": True,
            "initialWorld": {"env": {"ENV": "prod"}, "fs": {"seed.txt": "10"}, "kv": {"total": 5}},
        }
        with Bridge(REPO_ROOT, timeout=30) as bridge:
            exported = bridge.request("export", task=host_task)
            self.assertEqual(exported["metadata"]["codeLoadCalls"], 1)
            self.assertEqual(exported["task"]["expectedFinalWorld"]["kv"]["total"], 16)
            self.assertEqual(exported["task"]["expectedFinalWorld"]["fs"]["out.txt"], "prod:nightly:16")
            grade = _replay_exported_on_bridge(bridge, exported)
            self.assertTrue(grade["success"])

    def test_05_jq_native_tracer_parity_halt_error_and_multifile_live_bridge(self) -> None:
        # 1. Single-file jq with reduce, --argjson, and pipeline trace parity
        jq_src = """
def keep($m): select(.v >= $m);
[.[] | keep($min)] | reduce .[] as $x (0; . + $x.v)
""".strip()
        inst_src = instrument_jq_source(jq_src, is_library=False)
        self.assertIn("__tinker_tr", inst_src)

        jq_task = {
            "id": "test-jq-reduce",
            "family": "test-jq-reduce",
            "language": "jq",
            "executionKind": "cli",
            "argv": ["-c", "--argjson", "min", "10"],
            "stdin": '[{"v":4},{"v":12},{"v":18}]\n',
            "source": jq_src,
        }
        norm = normalize_multilang_task(jq_task)
        uninst = _execute_jq_native(norm, instrument=False, runs=2)
        inst = _execute_jq_native(norm, instrument=True, runs=2)
        self.assertEqual(uninst["outcome"], inst["outcome"])
        self.assertEqual(uninst["outcome"]["stdout"], "30\n")
        self.assertEqual(uninst["outcome"]["stderr"], "")
        self.assertTrue(inst["rawTrace"].strip(), "Expected non-empty jq pipeline trace")

        # 2. jq halt_error(3) preserving exact stderr & exitCode across untraced/traced
        err_task = {
            "id": "test-jq-halt",
            "family": "test-jq-halt",
            "language": "jq",
            "executionKind": "cli",
            "argv": ["-c"],
            "stdin": '{"ok":false}\n',
            "source": 'if .ok then "yes" else ("bad input\\n" | halt_error(3)) end',
        }
        err_exp = export_multilang_example(err_task)
        self.assertEqual(err_exp["metadata"]["traceRenderer"], "native-jq-pipeline-compact")
        self.assertTrue(err_exp["metadata"]["traceParityVerified"])
        err_text = err_exp["messages"][-1]["content"][-1]["text"]
        self.assertIn('"exitCode":3', err_text)
        self.assertIn("bad input\\n", err_text)

        # 3. Multi-file -L jq with include/import + codebase indexer + live bridge replay
        jq_files = {
            "main.jq": 'include "math";\nimport "fmt" as F;\nmap(sq) | add | F::tag(.)\n',
            "lib/math.jq": "def sq: . * .;\n",
            "lib/fmt.jq": r'def tag($n): "sum=\($n)";' + "\n",
        }
        outline = build_multilang_outline(jq_files["lib/math.jq"], "lib/math.jq", "jq")
        self.assertEqual([e["name"] for e in outline["entries"]], ["sq"])
        imps = build_multilang_imports(jq_files, jq_files["main.jq"], "main.jq", "jq")
        resolved = {item.get("resolved_path") for item in imps["imports"]}
        self.assertEqual(resolved, {"lib/math.jq", "lib/fmt.jq"})

        mf_jq_task = {
            "id": "test-jq-mf",
            "family": "test-jq-mf",
            "language": "jq",
            "executionKind": "cli",
            "entryFile": "main.jq",
            "files": jq_files,
            "argv": ["-c"],
            "stdin": "[2,3,4]\n",
        }
        with Bridge(REPO_ROOT, timeout=30) as bridge:
            exported = bridge.request("export", task=mf_jq_task)
            self.assertEqual(exported["metadata"]["codeLoadCalls"], 1)
            self.assertIn('sum=29', exported["messages"][-1]["content"][-1]["text"])
            grade = _replay_exported_on_bridge(bridge, exported)
            self.assertTrue(grade["success"])

    def test_06_llvm_compiled_wasm_compact_ir_and_memory_diff_parity(self) -> None:
        zig = shutil.which("zig") or str(Path.home() / ".local/bin/zig")
        if not Path(zig).is_file():
            self.skipTest("zig compiler not available")

        c_src = """
#include <stdint.h>
uint32_t pack_le_xor(uint8_t *out, uint32_t val, uint8_t mask) {
    out[0] = (uint8_t)(val & 0xFFu);
    out[1] = (uint8_t)((val >> 8) & 0xFFu);
    out[2] = (uint8_t)((val >> 16) & 0xFFu);
    out[3] = (uint8_t)((val >> 24) & 0xFFu);
    out[4] = (uint8_t)(out[0] ^ out[1] ^ out[2] ^ out[3] ^ mask);
    return out[4];
}
""".strip()
        with tempfile.TemporaryDirectory(prefix="test-w13c-llvm-") as td:
            p = Path(td)
            c_path = p / "pack.c"
            w_path = p / "pack.wasm"
            c_path.write_text(c_src, encoding="utf-8")
            subprocess.run(
                [
                    zig, "cc", "-target", "wasm32-freestanding", "-Os", "-nostdlib", "-fno-builtin",
                    "-Wl,--no-entry", "-Wl,--export=pack_le_xor",
                    "-Wl,-z,stack-size=4096", "-Wl,--initial-memory=65536",
                    "-o", str(w_path), str(c_path),
                ],
                check=True,
                capture_output=True,
            )
            wasm_b64 = base64.b64encode(w_path.read_bytes()).decode("ascii")

        task = {
            "id": "test-llvm-wasm-pack",
            "family": "test-llvm-wasm-pack",
            "language": "wasm",
            "format": "compact-ir",
            "wasmBase64": wasm_b64,
            "entry": "pack_le_xor",
            "args": [4096, 0x04030201, 0x55],
        }
        with Bridge(REPO_ROOT, timeout=30) as bridge:
            exported = bridge.request("export", task=task)
            self.assertTrue(exported["metadata"]["v8Verified2x"])
            self.assertTrue(exported["metadata"]["traceAudit"]["replayVerified"])
            self.assertEqual(exported["metadata"]["memoryDiffBytes"], 5)
            # 0x01 ^ 0x02 ^ 0x03 ^ 0x04 ^ 0x55 = 0x51 (81); bytes: 0102030451
            final_text = exported["messages"][-1]["content"][-1]["text"]
            self.assertIn("0102030451", final_text)

            # Wrong memory diff must fail with memory-diff-mismatch
            started = bridge.request("start", task=exported["task"])
            try:
                bad = bridge.request(
                    "step",
                    sessionId=started["sessionId"],
                    action='```json\n{"type":"complete","kind":"return","value":81,"memoryDiffs":[{"offset":4096,"hex":"0102030400"}]}\n```',
                    generatedTokens=10,
                )
                self.assertTrue(bad["done"])
                self.assertFalse(bad["grade"]["success"])
                self.assertEqual(bad["grade"]["failureCategory"], "memory-diff-mismatch")
            finally:
                bridge.request("close", sessionId=started["sessionId"])

            # Exact teacher replay must succeed
            grade = _replay_exported_on_bridge(bridge, exported)
            self.assertTrue(grade["success"])


if __name__ == "__main__":
    unittest.main()
