"""Unit tests for PolyglotExecBench v1: schema, 5-axis 0-leakage, 8-track bridge routing, and evaluator CLI.

Strictly offline: zero network or Tinker remote API calls.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tinker_js.polyglot_bench import (
    POLYGLOT_BENCH_TRACKS,
    audit_five_axis_zero_leakage,
    collect_five_axis_forbidden,
    compare_polyglot_bench_runs,
    evaluate_polyglot_bench,
    normalized_source_hashes,
    render_polyglot_scoreboard_markdown,
    summarize_polyglot_bench_records,
)
from tinker_js.runner import Bridge, read_jsonl, visible_text, write_jsonl

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BENCH_DIR = _REPO_ROOT / "runs" / "polyglot-bench-v1"
_BENCH_PATH = _BENCH_DIR / "benchmark.jsonl"
_AUDIT_PATH = _BENCH_DIR / "audit.json"


class _ScriptedFakeAdapter:
    """Offline fake adapter that replays scripted assistant turns per task or returns a deliberate wrong answer."""

    backend_name = "fake-polyglot-local"

    def __init__(
        self,
        rows_by_prompt_marker: dict[str, list[dict]],
        *,
        tokens_per_turn: int = 40,
        fail_task_ids: set[str] | None = None,
        infra_fail_marker: str | None = None,
    ):
        self._scripts = rows_by_prompt_marker
        self._tokens_per_turn = tokens_per_turn
        self._fail_task_ids = set(fail_task_ids or ())
        self._infra_fail_marker = infra_fail_marker
        self._cursors: dict[str, int] = {}
        self.saw_pressure_notice = False
        self.saw_compacted_window = False

    def _match_task_id(self, messages: list[dict]) -> str:
        blob = "\n".join(str(m.get("content", "")) for m in messages)
        if "[Context Budget Notice]" in blob:
            self.saw_pressure_notice = True
        if "Handover State" in blob or "HANDOVER" in blob or "handover" in blob.lower():
            if len(messages) <= 5 and any(
                m.get("role") == "user" and ("handover" in str(m.get("content", "")).lower() or "compacted" in str(m.get("content", "")).lower())
                for m in messages
            ):
                self.saw_compacted_window = True
        for marker in self._scripts:
            if marker in blob:
                return marker
        raise AssertionError(f"FakeAdapter could not match any scripted marker in prompt: {blob[:240]!r}")

    def sample(self, messages, max_tokens=2048, seed=0, temperature=1.0, clamp_to_context=False):
        tid = self._match_task_id(messages)
        if self._infra_fail_marker and self._infra_fail_marker == tid:
            raise RuntimeError("simulated transient sampler error")

        idx = self._cursors.get(tid, 0)
        script = self._scripts[tid]
        if tid in self._fail_task_ids:
            # Return a deliberate wrong final completion immediately
            msg = {"role": "assistant", "content": '```json\n{"type":"complete","kind":"return","arguments":[],"value":"WRONG"}\n```'}
            return {
                "message": msg,
                "text": msg["content"],
                "token_ids": [1] * self._tokens_per_turn,
                "prompt_tokens": [0] * 128,
                "complete": True,
                "stop_reason": "stop",
            }

        if idx >= len(script):
            raise AssertionError(f"FakeAdapter ran out of scripted turns for {tid} at idx={idx}")
        self._cursors[tid] = idx + 1
        asst = copy.deepcopy(script[idx])
        return {
            "message": asst,
            "text": visible_text(asst),
            "token_ids": [7] * self._tokens_per_turn,
            "prompt_tokens": [0] * 128,
            "complete": True,
            "stop_reason": "stop",
        }


def _extract_assistant_turns(row: dict) -> list[dict]:
    return [copy.deepcopy(m) for m in row["messages"] if m.get("role") == "assistant"]


class FiveAxisZeroLeakageTests(unittest.TestCase):
    def test_five_axis_zero_leakage_catches_all_five_axes(self):
        ref_rows = [
            {
                "id": "train-py-1",
                "family": "fam-py-alpha",
                "sourceHash": "sha-src-111",
                "split_component": "comp-111",
                "language": "py",
                "task": {"language": "py", "source": "def run(x):\n    return x + 1\n"},
            },
            {
                "id": "train-sql-1",
                "family": "fam-sql-beta",
                "sourceHash": "sha-src-222",
                "split_component": "comp-222",
                "language": "sql",
                "task": {
                    "language": "sql",
                    "schema": "CREATE TABLE items (id INTEGER PRIMARY KEY, val INT);",
                    "query": "SELECT id, val FROM items ORDER BY id;",
                },
            },
        ]
        forbidden, meta = collect_five_axis_forbidden(ref_rows)
        self.assertEqual(meta["total_reference_rows"], 2)

        # Clean row passes all 5 axes
        clean_row = {
            "id": "peb-clean-1",
            "family": "peb-fam-clean",
            "sourceHash": "sha-clean-999",
            "split_component": "comp-clean-999",
            "language": "py",
            "task": {"language": "py", "source": "def compute(a, b):\n    return a * b + 7\n"},
        }
        res = audit_five_axis_zero_leakage([clean_row], forbidden, raise_on_leak=True)
        self.assertTrue(res["passed"])
        self.assertEqual(sum(res["overlap_counts"].values()), 0)

        # Axis 1: task_id
        leak_id = copy.deepcopy(clean_row)
        leak_id["id"] = "train-py-1"
        with self.assertRaisesRegex(ValueError, "task_id=1"):
            audit_five_axis_zero_leakage([leak_id], forbidden, raise_on_leak=True)

        # Axis 2: family
        leak_fam = copy.deepcopy(clean_row)
        leak_fam["family"] = "fam-py-alpha"
        with self.assertRaisesRegex(ValueError, "family=1"):
            audit_five_axis_zero_leakage([leak_fam], forbidden, raise_on_leak=True)

        # Axis 3: sourceHash
        leak_sh = copy.deepcopy(clean_row)
        leak_sh["sourceHash"] = "sha-src-111"
        with self.assertRaisesRegex(ValueError, "sourceHash=1"):
            audit_five_axis_zero_leakage([leak_sh], forbidden, raise_on_leak=True)

        # Axis 4: split_component
        leak_sc = copy.deepcopy(clean_row)
        leak_sc["split_component"] = "comp-111"
        with self.assertRaisesRegex(ValueError, "split_component=1"):
            audit_five_axis_zero_leakage([leak_sc], forbidden, raise_on_leak=True)

        # Axis 5: normalized_source_sha256 (Python whitespace/comment variation)
        leak_py_norm = copy.deepcopy(clean_row)
        leak_py_norm["task"]["source"] = "# comment\ndef run(x):\n    return   x+1\n"
        with self.assertRaisesRegex(ValueError, "normalized_source_sha256"):
            audit_five_axis_zero_leakage([leak_py_norm], forbidden, raise_on_leak=True)

        # Axis 5: normalized_source_sha256 (SQL schema reuse with different casing/comments)
        leak_sql_norm = {
            "id": "peb-sql-clean",
            "family": "peb-sql-fam",
            "sourceHash": "sha-sql-unique",
            "split_component": "comp-sql-unique",
            "language": "sql",
            "task": {
                "language": "sql",
                "schema": "-- copied schema\ncreate table ITEMS(id integer primary key, val int);",
                "query": "SELECT COUNT(*) FROM items;",
            },
        }
        self.assertTrue(bool(normalized_source_hashes(leak_sql_norm)))
        with self.assertRaisesRegex(ValueError, "normalized_source_sha256"):
            audit_five_axis_zero_leakage([leak_sql_norm], forbidden, raise_on_leak=True)


class FrozenBenchmarkAndBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _BENCH_PATH.is_file():
            raise unittest.SkipTest(f"Frozen benchmark not built yet at {_BENCH_PATH}")
        cls.rows = read_jsonl(_BENCH_PATH)
        cls.audit = json.loads(_AUDIT_PATH.read_text(encoding="utf-8")) if _AUDIT_PATH.is_file() else {}

    def test_benchmark_schema_and_track_invariants(self):
        self.assertEqual(len(self.rows), 160)
        by_track: dict[str, list[dict]] = {t: [] for t in POLYGLOT_BENCH_TRACKS}
        for r in self.rows:
            self.assertIn("id", r)
            self.assertIn("family", r)
            self.assertIn("sourceHash", r)
            self.assertIn("split_component", r)
            self.assertIn("task", r)
            self.assertIn("messages", r)
            self.assertEqual(r.get("split"), "test")
            by_track[r["track"]].append(r)
            meta = r.get("metadata") or {}
            self.assertLessEqual(meta.get("initialPromptTokens", 0), 40_000)
            self.assertLessEqual(meta.get("totalContextTokens", 0), 64_000)
            self.assertLessEqual(meta.get("maxTurnTokens", 0), 18_000)

        total_pairs = 0
        for track in POLYGLOT_BENCH_TRACKS:
            grp = by_track[track]
            self.assertEqual(len(grp), 20, f"Track {track} must have 20 tasks")
            pair_ids = {r["pair_id"] for r in grp if r.get("pair_id")}
            total_pairs += len(pair_ids)
            self.assertGreaterEqual(len(pair_ids), 5, f"Track {track} must have >= 5 causal pairs")

        self.assertGreaterEqual(total_pairs, 40)

        # Track-specific requirements
        od_sql = [r for r in by_track["sql-planner-stateful"] if r["task"].get("sqlMode") == "ondemand"]
        self.assertEqual(len(od_sql), 8)

        wasm_formats = [r["metadata"].get("wasmFormat") for r in by_track["wasm-dual-format"]]
        self.assertEqual(wasm_formats.count("flat-wat"), 10)
        self.assertEqual(wasm_formats.count("compact-ir"), 10)

        for r in by_track["large-repo-code-search"]:
            self.assertGreater(len(r["task"].get("files") or {}), 120)

        for r in by_track["context-handover"]:
            self.assertTrue(r["task"].get("enableHandover"))
            pt = r["task"].get("handoverPressureTokens")
            self.assertIsInstance(pt, int)
            self.assertGreaterEqual(pt, 4096)
            self.assertLessEqual(pt, 8192)

        if self.audit:
            self.assertTrue(self.audit["passed"])
            self.assertTrue(self.audit["zero_leakage_audit"]["passed"])
            self.assertEqual(sum(self.audit["zero_leakage_audit"]["overlap_counts"].values()), 0)
            self.assertTrue(self.audit["live_bridge_replay_2x"]["passed"])

    def test_live_bridge_routing_across_all_eight_tracks(self):
        # Pick 1 representative task per track (including SQL on-demand, WASM compact-ir,
        # Java, Rust, C, JS CLI stateful, >120-file code.search, and context.handover!)
        by_track: dict[str, list[dict]] = {t: [] for t in POLYGLOT_BENCH_TRACKS}
        for r in self.rows:
            by_track[r["track"]].append(r)

        sample_rows = [
            next(r for r in by_track["sql-planner-stateful"] if r["task"].get("sqlMode") == "ondemand"),
            next(r for r in by_track["wasm-dual-format"] if r["metadata"].get("wasmFormat") == "compact-ir"),
            by_track["java-native"][0],
            by_track["rust-native"][0],
            by_track["c-native"][0],
            by_track["cli-stateful-world"][0],
            by_track["large-repo-code-search"][0],
            by_track["context-handover"][0],
        ]

        bridge = Bridge(_REPO_ROOT, timeout=120.0)
        try:
            for row in sample_rows:
                started = bridge.request("start", task=row["task"])
                sid = started["sessionId"]
                try:
                    init_len = len(started["messages"])
                    msgs = row["messages"]
                    self.assertEqual(msgs[:init_len], started["messages"], f"Prompt mismatch on {row['id']}")
                    idx = init_len
                    compacted_seen = 0
                    last_res = None
                    while idx < len(msgs):
                        asst = msgs[idx]
                        self.assertEqual(asst.get("role"), "assistant")
                        idx += 1
                        action = asst if asst.get("tool_calls") else visible_text(asst)
                        last_res = bridge.request("step", sessionId=sid, action=action, generatedTokens=0)
                        if last_res.get("compacted"):
                            compacted_seen += 1
                            self.assertIsInstance(last_res.get("compactedMessages"), list)
                            self.assertTrue(last_res["compactedMessages"])
                        for obs in last_res.get("messages") or []:
                            self.assertEqual(msgs[idx], obs)
                            idx += 1
                        if last_res.get("done"):
                            break
                    self.assertIsNotNone(last_res)
                    self.assertTrue(last_res["done"], f"{row['id']} did not finish")
                    grade = last_res.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
                    self.assertTrue(grade.get("success"), f"{row['id']} failed grade: {grade}")
                    if row["track"] == "context-handover":
                        self.assertGreaterEqual(compacted_seen, 1)
                finally:
                    bridge.request("close", sessionId=sid)
        finally:
            bridge.close()

    def test_evaluator_cli_fake_adapter_run_resume_handover_and_compare(self):
        by_track: dict[str, list[dict]] = {t: [] for t in POLYGLOT_BENCH_TRACKS}
        for r in self.rows:
            by_track[r["track"]].append(r)

        # Select 6 tasks covering:
        #   - Track 1 SQL on-demand (parallel batched db.* tool calls)
        #   - Track 2 WASM compact-ir
        #   - Track 6 CLI/stateful causal pair (2 tasks sharing pair_id!)
        #   - Track 8 context-handover (2 tasks: 1 JS + 1 Py, with lowered handoverPressureTokens
        #     on a copy to verify [Context Budget Notice] + compacted:true handling!)
        sql_od = copy.deepcopy(next(r for r in by_track["sql-planner-stateful"] if r["task"].get("sqlMode") == "ondemand"))
        wasm_row = copy.deepcopy(next(r for r in by_track["wasm-dual-format"] if r["metadata"].get("wasmFormat") == "compact-ir"))
        cli_pair_id = next(r["pair_id"] for r in by_track["cli-stateful-world"] if r.get("pair_id"))
        cli_pair = [copy.deepcopy(r) for r in by_track["cli-stateful-world"] if r.get("pair_id") == cli_pair_id][:2]
        ho_js = copy.deepcopy(next(r for r in by_track["context-handover"] if r["language"] != "py"))
        ho_py = copy.deepcopy(next(r for r in by_track["context-handover"] if r["language"] == "py"))
        # Lower pressure threshold in this synthetic test copy so [Context Budget Notice] triggers immediately
        ho_js["task"]["handoverPressureTokens"] = 64
        ho_py["task"]["handoverPressureTokens"] = 64

        mini_rows = [sql_od, wasm_row, *cli_pair, ho_js, ho_py]

        # Build unique substring markers per task (using unique user prompt snippets)
        # Note: causal pair has identical initial prompt, so match by unique script queue via task ID?
        # Even simpler: evaluate_polyglot_bench runs sequentially when concurrency=1!
        # Let's build an order-aware fake adapter keyed by prompt hash + invocation index.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mini_bench = tmp_dir / "mini-bench.jsonl"
            write_jsonl(mini_bench, mini_rows)

            def _make_seq_adapter(*, tokens_per_turn: int, fail_indices: set[int]) -> object:
                class _SeqAdapter:
                    backend_name = "fake-seq"

                    def __init__(self):
                        self.task_idx = -1
                        self.turn_idx = 0
                        self.saw_pressure = False
                        self.saw_compacted = False
                        self._active_scripts = [_extract_assistant_turns(r) for r in mini_rows]

                    def sample(self, messages, max_tokens=2048, seed=0, temperature=1.0, clamp_to_context=False):
                        first_user = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
                        is_compacted_start = (
                            not any(m.get("role") == "assistant" for m in messages)
                            and ("handover" in first_user.lower() or "compacted" in first_user.lower())
                            and self.task_idx >= 0
                            and self.turn_idx > 0
                            and self.turn_idx < len(self._active_scripts[self.task_idx])
                        )
                        if not any(m.get("role") == "assistant" for m in messages):
                            if is_compacted_start:
                                self.saw_compacted = True
                            else:
                                self.task_idx += 1
                                self.turn_idx = 0

                        if any("[Context Budget Notice]" in str(m.get("content", "")) for m in messages):
                            self.saw_pressure = True

                        if self.task_idx in fail_indices:
                            bad = {"role": "assistant", "content": '```json\n{"type":"complete","kind":"return","arguments":[],"value":"BAD"}\n```'}
                            self.turn_idx += 1
                            return {
                                "message": bad,
                                "text": bad["content"],
                                "token_ids": [1] * tokens_per_turn,
                                "prompt_tokens": [0] * 128,
                                "complete": True,
                                "stop_reason": "stop",
                            }

                        script = self._active_scripts[self.task_idx]
                        asst = copy.deepcopy(script[self.turn_idx])
                        self.turn_idx += 1
                        est_prompt = max(128, sum(len(str(m.get("content", ""))) for m in messages) // 3)
                        return {
                            "message": asst,
                            "text": visible_text(asst),
                            "token_ids": [2] * tokens_per_turn,
                            "prompt_tokens": [0] * est_prompt,
                            "complete": True,
                            "stop_reason": "stop",
                        }

                return _SeqAdapter()

            base_dir = tmp_dir / "eval-base"
            cand_dir = tmp_dir / "eval-cand"

            # Baseline: fails 2 tasks (one of the CLI pair + WASM), slower/more tokens
            base_adapter = _make_seq_adapter(tokens_per_turn=90, fail_indices={1, 2})
            base_summary = evaluate_polyglot_bench(
                benchmark_path=mini_bench,
                output_dir=base_dir,
                model="fake/base-model",
                adapter=base_adapter,
                repo=_REPO_ROOT,
                concurrency=1,
                label="Base-Fake",
            )
            self.assertEqual(base_summary["overall"]["executions"], 6)
            self.assertEqual(base_summary["overall"]["successes"], 4)
            self.assertEqual(base_summary["overall"]["causal_pairs_total"], 1)
            self.assertEqual(base_summary["overall"]["causal_pairs_passed"], 0)

            # Candidate: passes 6/6, fewer tokens, uses parallel tools & handover compaction!
            cand_adapter = _make_seq_adapter(tokens_per_turn=30, fail_indices=set())
            cand_summary = evaluate_polyglot_bench(
                benchmark_path=mini_bench,
                output_dir=cand_dir,
                model="fake/stage12-model",
                adapter=cand_adapter,
                repo=_REPO_ROOT,
                concurrency=1,
                label="Stage12-Fake",
            )
            self.assertTrue(cand_adapter.saw_pressure, "Expected handoverPressureTokens notice during rollout")
            self.assertTrue(cand_adapter.saw_compacted, "Expected compactedMessages fresh-window continuation")
            self.assertEqual(cand_summary["overall"]["executions"], 6)
            self.assertEqual(cand_summary["overall"]["successes"], 6)
            self.assertEqual(cand_summary["overall"]["causal_pairs_total"], 1)
            self.assertEqual(cand_summary["overall"]["causal_pairs_passed"], 1)
            self.assertGreater(cand_summary["overall"]["parallel_tool_call_turn_rate"], 0.0)
            self.assertEqual(cand_summary["overall"]["handover_enabled_tasks"], 2)
            self.assertEqual(cand_summary["overall"]["handover_used_tasks"], 2)
            self.assertEqual(cand_summary["overall"]["handover_success_rate"], 1.0)
            self.assertTrue((cand_dir / "scoreboard.md").is_file())

            # Test --resume skips already completed tasks cleanly
            resumed_summary = evaluate_polyglot_bench(
                benchmark_path=mini_bench,
                output_dir=cand_dir,
                model="fake/stage12-model",
                adapter=_make_seq_adapter(tokens_per_turn=30, fail_indices={0, 1, 2, 3, 4, 5}),
                repo=_REPO_ROOT,
                concurrency=1,
                resume=True,
                label="Stage12-Fake",
            )
            self.assertEqual(resumed_summary["overall"]["successes"], 6)

            # Test CLI `eval-polyglot-bench.py compare`
            lb_path = tmp_dir / "leaderboard.md"
            cmp_json = tmp_dir / "compare.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_REPO_ROOT / "tools" / "eval-polyglot-bench.py"),
                    "compare",
                    str(base_dir),
                    str(cand_dir),
                    "--bootstrap-samples",
                    "200",
                    "--output",
                    str(lb_path),
                    "--json-output",
                    str(cmp_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(lb_path.is_file())
            self.assertTrue(cmp_json.is_file())
            lb_text = lb_path.read_text(encoding="utf-8")
            self.assertIn("PolyglotExecBench v1 Multi-Model Leaderboard", lb_text)
            self.assertIn("Parallel Tool Rate", lb_text)
            self.assertIn("Handover Used", lb_text)
            self.assertIn("Handover Pass", lb_text)
            self.assertIn("Paired Bootstrap 95% CIs", lb_text)
            self.assertIn("Stage12-Fake", lb_text)
            report = json.loads(cmp_json.read_text(encoding="utf-8"))
            self.assertEqual(report["baseline"], "Base-Fake")
            self.assertGreater(report["paired_vs_baseline"]["Stage12-Fake"]["overall"]["accuracy_change"], 0.0)

            # Direct helper smoke check
            re_sum = summarize_polyglot_bench_records(read_jsonl(cand_dir / "results.jsonl"), meta={"label": "Check"})
            md = render_polyglot_scoreboard_markdown(re_sum)
            self.assertIn("PolyglotExecBench v1 Scoreboard", md)
            rep2, md2 = compare_polyglot_bench_runs([base_dir, cand_dir], bootstrap_samples=100)
            self.assertEqual(rep2["schema"], "polyglot-bench-compare/1")
            self.assertIn("Causal Pair Acc", md2)


if __name__ == "__main__":
    unittest.main()
