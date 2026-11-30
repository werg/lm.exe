"""Wave 16 unit tests:
- 18/18 healthy languages on live Bridge (`js`..`zig`, `racket`, `haskell`)
- Native Typed Racket (#17) & Haskell (#18) execution, semantic tracers, 2x determinism,
  untraced-vs-traced parity, multi-file code.load/outline/imports, CLI, and stateful host RPC
- Multi-language `context.handover` compaction (`enableHandover: True`)
- Multi-file SQL repository `code.list`/`code.search`/`code.load` + `db.*`
- `metrics.py` bucket routing & `learning.py` `polyglot_boost` for `racket` and `haskell`
- `polyglot_bench.py` FP track constants & `build-stage13-16lang-corpus.py` warm-start SFT /
  component-disjoint `polyglot_v1` validation slice helpers
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.learning import difficulty_weight  # noqa: E402
from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket  # noqa: E402
from tinker_js.polyglot_bench import (  # noqa: E402
    ALL_POLYGLOT_BENCH_TRACKS,
    POLYGLOT_BENCH_FP_TRACKS,
    POLYGLOT_BENCH_FP_VERSION,
)
from tinker_js.runner import Bridge  # noqa: E402
from tinker_multilang.codebase import build_multilang_imports, build_multilang_outline, serve_multilang_code_load  # noqa: E402
from tinker_multilang.execution import (  # noqa: E402
    MULTILANG_LANGUAGES,
    create_multilang_session,
    export_multilang_example,
    prepare_multilang_task,
)
from tinker_multilang.tracers import instrument_haskell_source, instrument_racket_source  # noqa: E402
from tinker_sql.execution import export_sql_example  # noqa: E402


ALL_18_LANGUAGES = (
    "js", "ts", "wasm", "py", "sql", "java", "rust", "c", "cpp", "bash",
    "perl", "tcl", "awk", "lua", "jq", "zig", "racket", "haskell",
)


def _load_stage13_builder():
    p = _REPO_ROOT / "tools" / "build-stage13-16lang-corpus.py"
    spec = importlib.util.spec_from_file_location("stage13_18lang_builder", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestWave16TypedFpAndLongPolyglot(unittest.TestCase):
    def test_01_all_18_languages_healthy_on_bridge(self) -> None:
        self.assertIn("racket", MULTILANG_LANGUAGES)
        self.assertIn("haskell", MULTILANG_LANGUAGES)
        with Bridge(_REPO_ROOT, timeout=30) as bridge:
            for lang in ALL_18_LANGUAGES:
                h = bridge.request("health", language=lang)
                self.assertIsInstance(h, dict)
                self.assertTrue(h.get("schema"), f"Missing schema for {lang}: {h}")

    def test_02_metrics_and_polyglot_boost_for_racket_and_haskell(self) -> None:
        self.assertIn("racket", EVAL_BUCKETS)
        self.assertIn("haskell", EVAL_BUCKETS)
        self.assertEqual(task_eval_bucket({"id": "racket-w16-1", "task": {"language": "racket"}}), "racket")
        self.assertEqual(task_eval_bucket({"id": "haskell-w16-1", "task": {"language": "haskell"}}), "haskell")

        cfg = {"difficulty_sampling": {"enabled": True, "polyglot_boost": 2.5}}
        w_rkt = difficulty_weight({"id": "r1", "task": {"language": "racket"}, "metadata": {"tier": 4}}, cfg, {})
        w_hs = difficulty_weight({"id": "h1", "task": {"language": "haskell"}, "metadata": {"tier": 4}}, cfg, {})
        w_py = difficulty_weight({"id": "p1", "task": {"language": "py"}, "metadata": {"tier": 4}}, cfg, {})
        self.assertAlmostEqual(w_rkt, 2.5)
        self.assertAlmostEqual(w_hs, 2.5)
        self.assertAlmostEqual(w_py, 1.0)

    def test_03_racket_typed_fn_tracer_determinism_and_parity(self) -> None:
        src = """#lang typed/racket
(struct Box ([n : Integer]) #:transparent)
(: dbl (-> Box Integer))
(define (dbl b)
  (match b
    [(Box k) (* k 2)]))
(: solve (-> Integer Integer))
(define (solve x)
  (+ (dbl (Box x)) 3))
"""
        inst = instrument_racket_source(src)
        self.assertIn("tinker-enter!", inst)
        self.assertIn("tinker-branch!", inst)
        ex = export_multilang_example({
            "id": "ut-rkt-fn",
            "family": "ut-rkt-fn",
            "language": "racket",
            "entry": "solve",
            "args": [11],
            "source": src,
        })
        self.assertEqual(ex["task"]["expectedOutcome"]["value"], 25)
        self.assertTrue(ex["metadata"]["native2xVerified"])
        self.assertTrue(ex["metadata"]["traceParityVerified"])
        self.assertTrue(ex["metadata"]["traceAudit"]["replayVerified"])

    def test_04_racket_stateful_host_rpc_and_cli(self) -> None:
        ex_host = export_multilang_example({
            "id": "ut-rkt-host",
            "family": "ut-rkt-host",
            "language": "racket",
            "entry": "bump",
            "args": ["cnt"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"cnt": 4}, "fs": {}},
            "source": """#lang typed/racket
(require/typed "host.rkt"
  [host-kv-get-int (-> String (U Integer False))]
  [host-kv-set (-> String Any Void)]
  [host-fs-write-text (-> String String Void)])
(: bump (-> String Integer))
(define (bump k)
  (define nxt (+ (or (host-kv-get-int k) 0) 3))
  (host-kv-set k nxt)
  (host-fs-write-text "/log.txt" (format "~a" nxt))
  nxt)
""",
        })
        self.assertEqual(ex_host["task"]["expectedOutcome"]["value"], 7)
        self.assertEqual(ex_host["task"]["expectedFinalWorld"]["kv"]["cnt"], 7)
        self.assertEqual(ex_host["task"]["expectedFinalWorld"]["fs"]["/log.txt"], "7")

        ex_cli = export_multilang_example({
            "id": "ut-rkt-cli",
            "family": "ut-rkt-cli",
            "language": "racket",
            "executionKind": "cli",
            "argv": ["hello"],
            "stdin": "world\n",
            "source": """#lang racket
(define arg (vector-ref (current-command-line-arguments) 0))
(define inp (string-trim (port->string (current-input-port))))
(printf "~a:~a\\n" arg inp)
""",
        })
        self.assertEqual(ex_cli["task"]["expectedCli"]["exitCode"], 0)
        self.assertEqual(ex_cli["task"]["expectedCli"]["stdout"], "hello:world\n")

    def test_05_haskell_fn_tracer_determinism_parity_and_host(self) -> None:
        src = """module Solution where

classify :: Int -> String
classify n
  | n < 0     = "neg"
  | n == 0    = "zero"
  | otherwise = "pos"

solve :: Int -> (Int, String)
solve x = (y, classify y)
  where y = x * 3 - 6
"""
        inst = instrument_haskell_source(src)
        self.assertIn("TinkerTrace.tEnter", inst)
        self.assertIn("TinkerTrace.tBranch", inst)
        ex = export_multilang_example({
            "id": "ut-hs-fn",
            "family": "ut-hs-fn",
            "language": "haskell",
            "entry": "solve",
            "args": [4],
            "source": src,
        })
        self.assertEqual(ex["task"]["expectedOutcome"]["value"], [6, "pos"])
        self.assertTrue(ex["metadata"]["native2xVerified"])
        self.assertTrue(ex["metadata"]["traceParityVerified"])
        self.assertTrue(ex["metadata"]["traceAudit"]["replayVerified"])

        ex_host = export_multilang_example({
            "id": "ut-hs-host",
            "family": "ut-hs-host",
            "language": "haskell",
            "entry": "bump",
            "args": ["cnt"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"cnt": 9}, "fs": {}},
            "source": """module Solution where
import qualified Host

bump :: String -> IO Int
bump k = do
  mv <- Host.kvGetInt k
  let nxt = maybe 0 id mv + 4
  Host.kvSet k nxt
  Host.fsWriteText "/hs.log" (show nxt)
  return nxt
""",
        })
        self.assertEqual(ex_host["task"]["expectedOutcome"]["value"], 13)
        self.assertEqual(ex_host["task"]["expectedFinalWorld"]["kv"]["cnt"], 13)
        self.assertEqual(ex_host["task"]["expectedFinalWorld"]["fs"]["/hs.log"], "13")

    def test_06_codebase_outline_imports_and_multilang_handover(self) -> None:
        files = {
            "src/Solution.hs": "module Solution where\nimport Helper (addOne)\nsolve :: Int -> Int\nsolve x = addOne x * 2\n",
            "src/Helper.hs": "module Helper where\naddOne :: Int -> Int\naddOne n = n + 1\n",
        }
        out = build_multilang_outline(files["src/Solution.hs"], "src/Solution.hs", "haskell")
        self.assertIn("solve", out["content"])
        imp = build_multilang_imports(files, files["src/Solution.hs"], "src/Solution.hs", "haskell")
        self.assertEqual(imp["imports"][0]["resolved_path"], "src/Helper.hs")

        prepared = prepare_multilang_task({
            "id": "ut-hs-ho",
            "family": "ut-hs-ho",
            "language": "haskell",
            "entry": "solve",
            "entryFile": "src/Solution.hs",
            "files": files,
            "args": [5],
            "enableHandover": True,
        }, trace_format="compact", verify_native=True)
        sess = create_multilang_session(prepared)
        try:
            res = sess.step({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "ho1",
                    "type": "function",
                    "function": {
                        "name": "context.handover",
                        "arguments": json.dumps({
                            "arguments": [{
                                "state": "Loaded Solution.hs; preloading Helper.hs",
                                "load": [{"path": "src/Helper.hs", "mode": "file"}],
                                "drop_previous_code": True,
                            }]
                        }),
                    },
                }],
            }, 10)
            self.assertTrue(res.get("compacted"))
            self.assertIn("[Context Handover #1]", res["compactedMessages"][-1]["content"])
            self.assertIn("addOne", res["compactedMessages"][-1]["content"])
            done = sess.step('```json\n{"type":"complete","kind":"return","arguments":[5],"value":12}\n```', 20)
            self.assertTrue(done["done"])
            self.assertTrue(done["grade"]["success"])
            self.assertEqual(done["grade"]["handoverCount"], 1)
        finally:
            sess.close()

    def test_07_multifile_sql_navigation(self) -> None:
        ex = export_sql_example({
            "id": "ut-sql-mf",
            "family": "ut-sql-mf",
            "language": "sql",
            "sqlMode": "ondemand",
            "worldMode": "readonly",
            "schema": "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER);",
            "initialTables": {"t": {"columns": ["id", "v"], "rows": [[1, 10], [2, 20]]}},
            "query": "SELECT SUM(v) AS s FROM t;",
            "files": {
                "queries/main.sql": "-- @include schema/t.sql\nSELECT SUM(v) AS s FROM t;\n",
                "schema/t.sql": "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER);\n",
            },
            "entryFile": "queries/main.sql",
            "enableCodeSearch": True,
            "teacherToolBatches": [
                [{"operation": "code.load", "arguments": [{"path": "schema/t.sql", "mode": "outline"}]}],
                [{"operation": "db.scan_table", "arguments": ["t", 0, 10]}],
            ],
        })
        self.assertTrue(ex["metadata"]["traceAudit"]["replayVerified"])

    def test_08_polyglot_bench_fp_constants_and_stage13_helpers(self) -> None:
        self.assertEqual(POLYGLOT_BENCH_FP_VERSION, "polyglot-bench-v1-fp")
        self.assertEqual(POLYGLOT_BENCH_FP_TRACKS, ("racket-typed-fp", "haskell-typed-fp"))
        self.assertIn("racket-typed-fp", ALL_POLYGLOT_BENCH_TRACKS)
        self.assertIn("haskell-typed-fp", ALL_POLYGLOT_BENCH_TRACKS)

        mod = _load_stage13_builder()
        recs = []
        # 260 core val rows + 20 components per language across all 18 languages
        for i in range(10):
            recs.append({
                "id": f"core-val-{i}",
                "shard": "stage13-11lang-base",
                "lang": "js",
                "base_split": "val",
                "final_split": "val",
                "val_slice": "core_260",
                "component": f"core_comp_{i}",
                "caps": {"handover": False, "compact_ir_wasm": False, "cli_stateful": False, "parallel_tools": False, "multifile": False},
            })
        for lang in ALL_18_LANGUAGES:
            for c in range(15):
                for m in range(2):
                    recs.append({
                        "id": f"{lang}-c{c}-m{m}",
                        "shard": "s",
                        "lang": lang,
                        "base_split": "train",
                        "final_split": "train",
                        "val_slice": None,
                        "component": f"{lang}_comp_{c}",
                        "caps": {
                            "handover": (c % 4 == 0),
                            "compact_ir_wasm": (lang == "wasm" and c % 2 == 0),
                            "cli_stateful": (c % 3 == 0),
                            "parallel_tools": (c % 2 == 1),
                            "multifile": (c % 2 == 0),
                        },
                    })
        val_comps = mod.select_component_disjoint_polyglot_val(recs, target_count=60)
        for r in recs:
            if r["base_split"] == "val":
                r["final_split"] = "val"
            elif r["component"] in val_comps:
                r["final_split"] = "val"
                r["val_slice"] = "polyglot_v1"
        train_comps = {r["component"] for r in recs if r["final_split"] == "train"}
        self.assertEqual(len(train_comps & val_comps), 0)
        pv_rows = [r for r in recs if r["val_slice"] == "polyglot_v1"]
        self.assertGreaterEqual(len(pv_rows), 58)
        self.assertLessEqual(len(pv_rows), 62)

        sft_ids, sft_stats = mod.select_warmstart_sft_ids(recs, target_total=200, polyglot_ratio=0.70)
        self.assertEqual(len(sft_ids), 200)
        # Ensure 0 val rows leaked into warm-start SFT
        val_ids = {r["id"] for r in recs if r["final_split"] == "val"}
        self.assertEqual(len(sft_ids & val_ids), 0)
        self.assertAlmostEqual(sft_stats["polyglotShare"], 0.70, places=2)
        self.assertIn("racket", sft_stats["countsByLanguage"])
        self.assertIn("haskell", sft_stats["countsByLanguage"])


if __name__ == "__main__":
    unittest.main()
