"""Tests for Wave 9A: parallel tool-call support across adapter, runner, JS/Py bridges,
exporters (`batchParallelReads` / `batch_parallel_reads`), causal dependency guard,
and `tools/tinker-coalesce-parallel-tools.py` CLI.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from test_adapter import Sampler, fake_adapter

from tinker_js.adapter import TinkerAdapter, _json_value
from tinker_js.learning import likelihood_advantages
from tinker_js.runner import Bridge, load_config, read_jsonl, train_rl, write_jsonl
from tinker_py.execution import (
    audit_python_conversation,
    coalesce_parallel_tool_messages,
    create_python_session,
    export_python_example,
    is_commutative_read_call,
    prepare_python_task,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_coalescer_module():
    path = REPO_ROOT / "tools" / "tinker-coalesce-parallel-tools.py"
    spec = importlib.util.spec_from_file_location("tinker_coalesce_parallel_tools", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["tinker_coalesce_parallel_tools"] = module
    spec.loader.exec_module(module)
    return module


coalescer_cli = _load_coalescer_module()


def _tc(name: str, args: list, call_id: str) -> dict:
    return {
        "type": "function",
        "id": call_id,
        "function": {"name": name, "arguments": json.dumps({"arguments": args}, separators=(",", ":"))},
    }


def _obs(name: str, value, call_id: str, status: str = "fulfilled") -> dict:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": json.dumps({"status": status, "value": value}, separators=(",", ":")),
    }


def _complete_msg(value, arguments=None, thinking: str | None = None) -> dict:
    block = "```json\n" + json.dumps(
        {"type": "complete", "kind": "return", "arguments": arguments if arguments is not None else [], "value": value},
        separators=(",", ":"),
    ) + "\n```"
    if thinking:
        return {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": block}]}
    return {"role": "assistant", "content": block}


class CausalCoalescerUnitTests(unittest.TestCase):
    def test_db_read_ops_are_commutative_reads(self):
        for op in ("db.table_stats", "db.index_lookup", "db.scan_table"):
            self.assertTrue(is_commutative_read_call(op, ["users"]))

    def test_coalesces_independent_reads_and_defers_intermediate_thinking(self):
        msgs = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Read AUTH_STRICT, SESSION_SECRET, DEFAULT_STATUS from env."},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "start config"}], "tool_calls": [_tc("env.get", ["AUTH_STRICT"], "call_1")]},
            _obs("env.get", "1", "call_1"),
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "authStrict = true"}], "tool_calls": [_tc("env.get", ["SESSION_SECRET"], "call_2")]},
            _obs("env.get", "secret-xyz", "call_2"),
            {"role": "assistant", "content": [{"type": "thinking", "thinking": 'sessionSecret = "secret-xyz"'}], "tool_calls": [_tc("env.get", ["DEFAULT_STATUS"], "call_3")]},
            _obs("env.get", "open", "call_3"),
            _complete_msg("ok", thinking='defaultStatus = "open"\nreturn "ok"'),
        ]
        res = coalesce_parallel_tool_messages(msgs, max_batch_size=6, reasoning_channel="thinking")
        out = res["messages"]
        self.assertEqual(res["turns_before"], 4)
        self.assertEqual(res["turns_after"], 2)
        self.assertEqual(res["parallel_turns"], 1)
        self.assertEqual(res["coalesced_calls"], 3)

        # Turn 0 has all 3 env.get calls and ONLY pre-observation thinking ("start config") — ZERO future leakage!
        turn0 = out[2]
        self.assertEqual(turn0["role"], "assistant")
        self.assertEqual([tc["id"] for tc in turn0["tool_calls"]], ["call_1", "call_2", "call_3"])
        self.assertEqual(turn0["content"], [{"type": "thinking", "thinking": "start config"}])

        # Followed by 3 consecutive tool observations in matching order.
        self.assertEqual([m["role"] for m in out[3:6]], ["tool", "tool", "tool"])
        self.assertEqual([m["tool_call_id"] for m in out[3:6]], ["call_1", "call_2", "call_3"])

        # Final completion turn receives deferred post-observation thinking strictly AFTER all 3 observations!
        final_turn = out[6]
        self.assertEqual(final_turn["role"], "assistant")
        think_text = final_turn["content"][0]["thinking"]
        self.assertIn("authStrict = true", think_text)
        self.assertIn('sessionSecret = "secret-xyz"', think_text)
        self.assertIn('defaultStatus = "open"', think_text)
        self.assertLess(think_text.index("authStrict = true"), think_text.index('defaultStatus = "open"'))

    def test_refuses_dependent_search_to_load(self):
        # Case A: path is novel (not in prompt) -> refused!
        msgs_novel = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Find computeTax and run it."},
            {"role": "assistant", "content": "", "tool_calls": [_tc("code.search", [{"query": "computeTax"}], "call_1")]},
            _obs("code.search", [{"path": "src/tax_engine.ts", "line": 12}], "call_1"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("code.load", [{"path": "src/tax_engine.ts"}], "call_2")]},
            _obs("code.load", [{"path": "src/tax_engine.ts", "content": "export const computeTax = () => 7;"}], "call_2"),
            _complete_msg(7),
        ]
        res_a = coalesce_parallel_tool_messages(msgs_novel)
        self.assertEqual(res_a["turns_before"], 3)
        self.assertEqual(res_a["turns_after"], 3)
        self.assertEqual(res_a["parallel_turns"], 0)

        # Case B: path WAS in repo manifest, yet code.search returned it -> still refused by probe guard!
        msgs_manifest = copy.deepcopy(msgs_novel)
        msgs_manifest[1]["content"] = "Manifest: src/tax_engine.ts, src/other.ts. Find computeTax and run it."
        res_b = coalesce_parallel_tool_messages(msgs_manifest)
        self.assertEqual(res_b["turns_after"], 3)
        self.assertEqual(res_b["parallel_turns"], 0)

        # Case C: independent code.search + code.load of a DIFFERENT already-known file -> allowed!
        msgs_indep = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Manifest: src/tax_engine.ts, src/constants.ts. Check both."},
            {"role": "assistant", "content": "", "tool_calls": [_tc("code.search", [{"query": "computeTax"}], "call_1")]},
            _obs("code.search", [{"path": "src/tax_engine.ts", "line": 12}], "call_1"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("code.load", [{"path": "src/constants.ts"}], "call_2")]},
            _obs("code.load", [{"path": "src/constants.ts", "content": "export const RATE = 0.1;"}], "call_2"),
            _complete_msg(7),
        ]
        res_c = coalesce_parallel_tool_messages(msgs_indep)
        self.assertEqual(res_c["turns_after"], 2)
        self.assertEqual(res_c["parallel_turns"], 1)

    def test_refuses_data_dependent_read_to_http_and_load_to_env(self):
        # fs.readText returns URL/port -> http.request GET uses that URL -> MUST NOT coalesce!
        msgs_url = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Read /cfg.json and fetch its endpoint."},
            {"role": "assistant", "content": "", "tool_calls": [_tc("fs.readText", ["/cfg.json"], "call_1")]},
            _obs("fs.readText", '{"endpoint":"http://127.0.0.1:41375/api/items"}', "call_1"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("http.request", ["http://127.0.0.1:41375/api/items", "GET", {}, None], "call_2")]},
            _obs("http.request", {"status": 200, "body": "[]"}, "call_2"),
            _complete_msg([]),
        ]
        res_url = coalesce_parallel_tool_messages(msgs_url)
        self.assertEqual(res_url["turns_after"], 3)
        self.assertEqual(res_url["parallel_turns"], 0)

        # code.load returns source referencing SECRET_TOKEN -> env.get("SECRET_TOKEN") -> MUST NOT coalesce!
        msgs_env = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Manifest: config.js"},
            {"role": "assistant", "content": "", "tool_calls": [_tc("code.load", [{"path": "config.js"}], "call_1")]},
            _obs("code.load", [{"path": "config.js", "content": "export const tok = process.env.SECRET_TOKEN;"}], "call_1"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("env.get", ["SECRET_TOKEN"], "call_2")]},
            _obs("env.get", "abc", "call_2"),
            _complete_msg("abc"),
        ]
        res_env = coalesce_parallel_tool_messages(msgs_env)
        self.assertEqual(res_env["turns_after"], 3)
        self.assertEqual(res_env["parallel_turns"], 0)

    def test_refuses_mutating_barriers_guard_reads_and_branches(self):
        # Read -> Write -> Read: never merge across write barrier!
        msgs_barrier = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Read a.txt, write b.txt, read c.txt"},
            {"role": "assistant", "content": "", "tool_calls": [_tc("fs.readText", ["a.txt"], "call_1")]},
            _obs("fs.readText", "A", "call_1"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("fs.writeText", ["b.txt", "B"], "call_2")]},
            _obs("fs.writeText", None, "call_2"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("fs.readText", ["c.txt"], "call_3")]},
            _obs("fs.readText", "C", "call_3"),
            _complete_msg("AC"),
        ]
        self.assertEqual(coalesce_parallel_tool_messages(msgs_barrier)["parallel_turns"], 0)

        # Guard-then-read: fs.exists("/x") -> fs.readText("/x") MUST NOT coalesce!
        msgs_guard = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "If /x exists read /x."},
            {"role": "assistant", "content": "", "tool_calls": [_tc("fs.exists", ["/x"], "call_1")]},
            _obs("fs.exists", True, "call_1"),
            {"role": "assistant", "content": "", "tool_calls": [_tc("fs.readText", ["/x"], "call_2")]},
            _obs("fs.readText", "hello", "call_2"),
            _complete_msg("hello"),
        ]
        self.assertEqual(coalesce_parallel_tool_messages(msgs_guard)["parallel_turns"], 0)

        # Control-flow branch in thinking between two reads MUST NOT coalesce!
        msgs_branch = [
            {"role": "system", "content": "Execute JS."},
            {"role": "user", "content": "Check FLAG then optionally read OPT."},
            {"role": "assistant", "content": "", "tool_calls": [_tc("env.get", ["FLAG"], "call_1")]},
            _obs("env.get", "1", "call_1"),
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "branch flag === '1' => true (then)"}],
             "tool_calls": [_tc("env.get", ["OPT"], "call_2")]},
            _obs("env.get", "yes", "call_2"),
            _complete_msg("yes"),
        ]
        self.assertEqual(coalesce_parallel_tool_messages(msgs_branch)["parallel_turns"], 0)

    def test_respects_max_batch_size(self):
        msgs = [
            {"role": "system", "content": "Execute."},
            {"role": "user", "content": "Read K1 K2 K3 K4 K5"},
        ]
        for i in range(1, 6):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [_tc("env.get", [f"K{i}"], f"call_{i}")]})
            msgs.append(_obs("env.get", str(i), f"call_{i}"))
        msgs.append(_complete_msg(15))
        res = coalesce_parallel_tool_messages(msgs, max_batch_size=3)
        tool_turns = [m for m in res["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
        self.assertEqual([len(m["tool_calls"]) for m in tool_turns], [3, 2])


class AdapterAndRunnerMultiToolTests(unittest.TestCase):
    def test_likelihood_advantages_applies_tool_turn_anchor_weight_to_parallel_turn(self):
        cfg = {
            "length_penalty": 0.25,
            "length_scale_tokens": 1000,
            "advantage_mode": "decoupled",
            "target_anchor_weight": 0.2,
            "tool_turn_anchor_weight": 0.75,
        }
        records = [
            {"terminated": True, "target_logprob_sum": -1.0, "generated_tokens": 50,
             "is_tool_call": True, "is_parallel_tool_call": True, "tool_call_count": 3},
            {"terminated": True, "target_logprob_sum": -1.0, "generated_tokens": 60,
             "is_tool_call": True, "is_parallel_tool_call": True, "tool_call_count": 3},
        ]
        sig = likelihood_advantages(records, cfg, coefficient=0.25)
        self.assertAlmostEqual(sum(sig["target_advantages"]), 0.75 * 2, places=6)

    def test_multiturn_opsd_parallel_tool_alignment_and_mismatch_guard(self):
        """Ensure runner.py aligns commutative reordered/batched tool prefixes and refuses partial mismatch."""
        init = [
            {"role": "system", "content": "Execute."},
            {"role": "user", "content": "Read A and B"},
        ]
        obs_a = _obs("env.get", "10", "c1")
        obs_b = _obs("env.get", "20", "c2")
        teacher_messages = [
            *init,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "read A and B"}],
             "tool_calls": [_tc("env.get", ["A"], "c1"), _tc("env.get", ["B"], "c2")]},
            obs_a,
            obs_b,
            _complete_msg(30, thinking="10+20=30"),
        ]
        row = {
            "id": "par-opsd-1",
            "family": "par-opsd",
            "sourceHash": "h-par",
            "split": "train",
            "task": {
                "id": "par-opsd-1",
                "family": "par-opsd",
                "source": "function run(){return 30;}",
                "entry": "run",
                "args": [],
                "fixture": {"calls": [
                    {"operation": "env.get", "arguments": ["A"], "result": "10"},
                    {"operation": "env.get", "arguments": ["B"], "result": "20"},
                ]},
            },
            "messages": teacher_messages,
            "metadata": {"tier": 4, "features": ["parallel-tool-calls"], "externalCalls": 2},
        }

        class MultiToolMockBridge:
            def __init__(self):
                self._sid = 0
                self._state = {}

            def request(self, op: str, **kw):
                if op == "start":
                    self._sid += 1
                    sid = f"s{self._sid}"
                    self._state[sid] = 0
                    return {"sessionId": sid, "messages": copy.deepcopy(init)}
                if op == "step":
                    action = kw["action"]
                    if isinstance(action, dict) and action.get("tool_calls"):
                        out_obs = []
                        for tc in action["tool_calls"]:
                            key = json.loads(tc["function"]["arguments"])["arguments"][0]
                            val = "10" if key == "A" else "20"
                            out_obs.append(_obs("env.get", val, tc["id"]))
                        return {"done": False, "messages": out_obs}
                    return {
                        "done": True,
                        "messages": [],
                        "grade": {"success": False, "reward": 0.0, "reason": "outcome-mismatch",
                                  "failureCategory": "wrong-return", "generatedTokens": kw["generatedTokens"],
                                  "externalCalls": 2, "complete": True},
                    }
                if op == "grade":
                    return {"success": False, "reward": 0.0, "reason": "incomplete", "generatedTokens": kw["totalGeneratedTokens"], "complete": False}
                if op == "close":
                    return {"closed": True}
                raise ValueError(op)

        # Rollout 0: student does only env.get(A) then wrongly completes (partial prefix: 1 obs != 2 obs) -> MUST skip OPSD/anchor!
        # Rollout 1: student does reversed parallel [env.get(B), env.get(A)] then fails completion (multiset matches!) -> MUST align to turn 1!
        queue = [
            {"role": "assistant", "content": "", "tool_calls": [_tc("env.get", ["A"], "s0_1")]},
            _complete_msg(999),
            {"role": "assistant", "content": "", "tool_calls": [_tc("env.get", ["B"], "s1_1"), _tc("env.get", ["A"], "s1_2")]},
            _complete_msg(999),
        ]
        scored_turn_indices: list[int] = []
        adapter, service, renderer = fake_adapter({"max_tokens": 64})
        adapter._thinking_ids = (10, 11, 99)
        adapter.sampling_client = service.sampler
        adapter.sampling_revision = "tinker://init/sample"
        adapter.create_sampling_client = lambda checkpoint=None: setattr(adapter, "sampling_revision", checkpoint or "base")
        adapter.checkpoint = lambda name, **kw: {
            "training_path": f"tinker://train/{name}",
            "sampler_path": f"tinker://sampler/{name}",
            "step": 1,
        }

        def scripted_sample(messages, max_tokens=None, seed=None, temperature=None, clamp_to_context=False):
            renderer.message = queue.pop(0)
            service.sampler.sequence = SimpleNamespace(tokens=[41, 42, 99], logprobs=[-0.2, -0.3, -0.1], stop_reason="stop")
            return TinkerAdapter.sample(adapter, messages, max_tokens=max_tokens, seed=seed, temperature=temperature)

        adapter.sample = scripted_sample
        adapter.extract_turn_targets = lambda msgs: [
            {"turn_index": 0, "message_index": 2, "is_tool_call": True, "operation": "env.get",
             "operations": ["env.get", "env.get"], "tool_call_count": 2, "is_parallel_tool_call": True},
            {"turn_index": 1, "message_index": 5, "is_tool_call": False, "operation": "complete",
             "operations": [], "tool_call_count": 0, "is_parallel_tool_call": False},
        ]

        def fake_score(fail_sample, prefix_messages, turn_target, **kwargs):
            scored_turn_indices.append(turn_target["turn_index"])
            return {
                "opsd_token_deltas": [0.1] * len(fail_sample["token_ids"]),
                "opsd_tokens_scored": len(fail_sample["token_ids"]),
                "opsd_mean_log_ratio": 0.2,
                "anchor_sample": None,
            }

        adapter.score_rollout_turn_failure = fake_score

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(overrides={
                "output_dir": tmp,
                "rl_objective": "likelihood",
                "rl_steps": 1,
                "group_size": 2,
                "max_turns": 4,
                "multiturn_rollout_fraction": 1.0,
                "multiturn_opsd_on_failure": True,
                "opsd_coef": 0.5,
                "validation_every": 0,
                "checkpoint_every": 1,
            })
            state = {"phase": "sft_done", "rl_steps_completed": 0,
                     "training_path": "tinker://train/sft", "sampler_path": "tinker://sampler/sft",
                     "compression_gate_open": True, "evaluations": []}
            train_rl(MultiToolMockBridge(), adapter, [row], cfg, Path(tmp), state, random.Random(17), training_ready=True)

        # Rollout 0 skipped (partial prefix mismatch); Rollout 1 aligned to completion turn 1 via multiset!
        self.assertEqual(scored_turn_indices, [1])


@unittest.skipUnless(
    importlib.util.find_spec("tinker") and importlib.util.find_spec("tinker_cookbook"),
    "optional pinned Tinker SDK is not installed",
)
class RealRendererParallelToolTests(unittest.TestCase):
    def test_real_tml_v0_sft_extract_and_sample_multi_tool_calls(self):
        adapter = TinkerAdapter({"effort": 0.5, "max_tokens": 512})
        sdk = adapter._sdk()
        tok = sdk.tokenizer
        msgs = [
            {"role": "system", "content": "Execute JS."},
            {"role": "tool_declare", "content": json.dumps([
                {"type": "function", "function": {"name": "code.load", "description": "load",
                 "parameters": {"type": "object", "properties": {"arguments": {"type": "array"}}, "required": ["arguments"]}}},
                {"type": "function", "function": {"name": "code.search", "description": "search",
                 "parameters": {"type": "object", "properties": {"arguments": {"type": "array"}}, "required": ["arguments"]}}},
                {"type": "function", "function": {"name": "env.get", "description": "env",
                 "parameters": {"type": "object", "properties": {"arguments": {"type": "array"}}, "required": ["arguments"]}}},
            ])},
            {"role": "user", "content": "Run multi-tool program."},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "load a.js and search foo"}],
             "tool_calls": [_tc("code.load", [{"path": "a.js"}], "call_1"), _tc("code.search", [{"query": "foo"}], "call_2")]},
            _obs("code.load", [{"path": "a.js", "content": "OBS_LOAD_SECRET"}], "call_1"),
            _obs("code.search", [{"path": "b.js", "line": 1, "snippet": "OBS_SEARCH_SECRET"}], "call_2"),
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "read env A and B"}],
             "tool_calls": [_tc("env.get", ["A"], "call_3"), _tc("env.get", ["B"], "call_4")]},
            _obs("env.get", "OBS_ENV_A", "call_3"),
            _obs("env.get", "OBS_ENV_B", "call_4"),
            _complete_msg("done", thinking="combine A and B"),
        ]

        # 1. render_sft masks ALL consecutive tool observations and trains on ALL parallel tool calls.
        datums = adapter.render_sft(msgs)
        self.assertGreater(len(datums), 0)
        for datum in datums:
            weighted_text = tok.decode([
                t for t, w in zip(datum.loss_fn_inputs["target_tokens"].data, datum.loss_fn_inputs["weights"].data) if w > 0
            ])
            for secret in ("OBS_LOAD_SECRET", "OBS_SEARCH_SECRET", "OBS_ENV_A", "OBS_ENV_B"):
                self.assertNotIn(secret, weighted_text)
            self.assertIn("code.load", weighted_text)
            self.assertIn("code.search", weighted_text)
            self.assertIn("env.get", weighted_text)
            layout = adapter._sft_layout(datum, {}, 0, 200)
            self.assertIn("call_request", layout["actions"])
            self.assertIn("completion", layout["actions"])

        # 2. extract_turn_targets captures both tool calls in each parallel turn + metadata.
        turns = adapter.extract_turn_targets(msgs)
        self.assertEqual(len(turns), 3)
        self.assertTrue(turns[0]["is_tool_call"])
        self.assertTrue(turns[0]["is_parallel_tool_call"])
        self.assertEqual(turns[0]["tool_call_count"], 2)
        self.assertEqual(turns[0]["operations"], ["code.load", "code.search"])
        self.assertEqual(turns[0]["operation"], "code.load")
        t0_decoded = tok.decode(turns[0]["target_action_tokens"])
        self.assertIn("code.load", t0_decoded)
        self.assertIn("code.search", t0_decoded)

        self.assertTrue(turns[1]["is_parallel_tool_call"])
        self.assertEqual(turns[1]["operations"], ["env.get", "env.get"])
        self.assertEqual(turns[1]["tool_call_count"], 2)
        t1_decoded = tok.decode(turns[1]["target_action_tokens"])
        self.assertIn('"A"', t1_decoded)
        self.assertIn('"B"', t1_decoded)

        self.assertFalse(turns[2]["is_tool_call"])
        self.assertFalse(turns[2]["is_parallel_tool_call"])
        self.assertEqual(turns[2]["tool_call_count"], 0)
        self.assertEqual(turns[2]["operation"], "complete")

        # 3. sample() roundtrip parses multi-tool_calls cleanly with zero unclassified tokens.
        prefix = msgs[:6]
        gen_prompt = sdk.renderer.build_generation_prompt(adapter._messages(prefix), effort=0.5).to_ints()
        sup_full = sdk.renderer.build_supervised_examples(adapter._messages(msgs[:7], training=True), effort=0.5)[0][0].to_ints()
        sampled_ids = sup_full[len(gen_prompt):]
        sampler = Sampler()
        sampler.sequence = SimpleNamespace(tokens=sampled_ids, logprobs=[-0.5] * len(sampled_ids), stop_reason="stop")
        adapter.sampling_client = sampler
        rec = adapter.sample(prefix)
        self.assertTrue(rec["complete"])
        self.assertEqual(len(rec["message"]["tool_calls"]), 2)
        self.assertEqual([tc["function"]["name"] for tc in rec["message"]["tool_calls"]], ["env.get", "env.get"])
        self.assertEqual(rec["token_accounting"]["unclassified"], 0)
        self.assertEqual(sum(rec["token_accounting"].values()), len(sampled_ids))


class LiveBridgeParallelToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bridge = Bridge(REPO_ROOT, timeout=60)

    @classmethod
    def tearDownClass(cls):
        cls.bridge.close()

    def _replay_turns(self, task: dict, assistant_turns: list[dict]) -> tuple[list[list[dict]], dict]:
        started = self.bridge.request("start", task=task)
        sid = started["sessionId"]
        all_obs: list[list[dict]] = []
        grade = {}
        try:
            for turn in assistant_turns:
                res = self.bridge.request("step", sessionId=sid, action=turn, generatedTokens=0)
                all_obs.append(res.get("messages") or [])
                if res.get("done"):
                    grade = res.get("grade") or self.bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
                    break
            if not grade:
                grade = self.bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
            return all_obs, grade
        finally:
            self.bridge.request("close", sessionId=sid)

    def test_js_live_session_parallel_code_load_search_and_commutative_reads(self):
        task = {
            "id": "js-par-multi-1",
            "family": "js-par-multi",
            "executionMode": "native",
            "enableCodeSearch": True,
            "files": {
                "index.js": (
                    "const fs = require('node:fs');\n"
                    "const {add} = require('./math.js');\n"
                    "const {tag} = require('./fmt.js');\n"
                    "async function run() {\n"
                    "  const a = Number(process.env.A);\n"
                    "  const b = Number(process.env.B);\n"
                    "  const f1 = fs.readFileSync('/x.txt', 'utf8');\n"
                    "  const f2 = fs.readFileSync('/y.txt', 'utf8');\n"
                    "  const r1 = await fetch('https://api.test/1').then(r => r.text());\n"
                    "  const r2 = await fetch('https://api.test/2').then(r => r.text());\n"
                    "  return tag(add(a, b), f1 + f2 + r1 + r2);\n"
                    "}\n"
                    "module.exports = {run};\n"
                ),
                "math.js": "function add(x, y) { return x + y; }\nmodule.exports = {add};\n",
                "fmt.js": "function tag(n, s) { return `${n}:${s}`; }\nmodule.exports = {tag};\n",
            },
            "entryFile": "index.js",
            "entry": "run",
            "args": [],
            "fixture": {
                "calls": [
                    {"operation": "env.get", "arguments": ["A"], "result": "2"},
                    {"operation": "env.get", "arguments": ["B"], "result": "5"},
                    {"operation": "fs.readText", "arguments": ["/x.txt"], "result": "X"},
                    {"operation": "fs.readText", "arguments": ["/y.txt"], "result": "Y"},
                    {"operation": "http.request", "arguments": ["https://api.test/1", "GET", {}, None],
                     "result": {"status": 200, "headers": {}, "body": "1"}},
                    {"operation": "http.request", "arguments": ["https://api.test/2", "GET", {}, None],
                     "result": {"status": 200, "headers": {}, "body": "2"}},
                ],
            },
        }
        # Turn 0: mixed code.load + code.search + second code.load!
        # Turn 1: 6 parallel commutative reads in REVERSED order (env.get B/A, fs.readText y/x, http GET 2/1)!
        obs, grade = self._replay_turns(task, [
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("code.load", [{"path": "math.js"}], "t0_a"),
                _tc("code.search", [{"query": "tag"}], "t0_b"),
                _tc("code.load", [{"path": "fmt.js"}], "t0_c"),
            ]},
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("env.get", ["B"], "t1_b"),
                _tc("env.get", ["A"], "t1_a"),
                _tc("fs.readText", ["/y.txt"], "t1_y"),
                _tc("fs.readText", ["/x.txt"], "t1_x"),
                _tc("http.request", ["https://api.test/2", "GET", {}, None], "t1_h2"),
                _tc("http.request", ["https://api.test/1", "GET", {}, None], "t1_h1"),
            ]},
            _complete_msg("7:XY12"),
        ])
        self.assertTrue(grade["success"], f"JS parallel replay failed: {grade}")
        self.assertEqual([o["tool_call_id"] for o in obs[0]], ["t0_a", "t0_b", "t0_c"])
        self.assertEqual([o["tool_call_id"] for o in obs[1]], ["t1_b", "t1_a", "t1_y", "t1_x", "t1_h2", "t1_h1"])

    def test_js_live_session_parallel_browser_storage_and_stateful_kv(self):
        # Browser storageGet parallel reads:
        browser_task = {
            "id": "js-par-browser-1",
            "family": "js-par-browser",
            "executionMode": "native",
            "environment": "browser",
            "source": "function run() { return localStorage.getItem('k1') + ':' + localStorage.getItem('k2'); }",
            "entry": "run",
            "args": [],
            "fixture": {
                "calls": [
                    {"operation": "browser.storageGet", "arguments": ["local", "k1"], "result": "v1"},
                    {"operation": "browser.storageGet", "arguments": ["local", "k2"], "result": "v2"},
                ],
            },
        }
        obs_b, grade_b = self._replay_turns(browser_task, [
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("browser.storageGet", ["local", "k2"], "bg_2"),
                _tc("browser.storageGet", ["local", "k1"], "bg_1"),
            ]},
            _complete_msg("v1:v2"),
        ])
        self.assertTrue(grade_b["success"], f"Browser storageGet parallel failed: {grade_b}")
        self.assertEqual([o["tool_call_id"] for o in obs_b[0]], ["bg_2", "bg_1"])

        # Stateful world kv.get parallel reads:
        kv_task = {
            "id": "js-par-kv-1",
            "family": "js-par-kv",
            "executionMode": "native",
            "worldMode": "stateful",
            "initialWorld": {"kv": {"a": 10, "b": 25}},
            "expectedFinalWorld": {"kv": {"a": 10, "b": 25}},
            "expectedOutcome": {"kind": "return", "arguments": [], "value": 35},
            "source": "function run() { return 35; }",
            "entry": "run",
            "args": [],
            "fixture": {"calls": []},
        }
        obs_k, grade_k = self._replay_turns(kv_task, [
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("kv.get", ["a"], "kv_1"),
                _tc("kv.get", ["b"], "kv_2"),
            ]},
            _complete_msg(35),
        ])
        self.assertTrue(grade_k["success"], f"Stateful kv.get parallel failed: {grade_k}")
        self.assertEqual([o["tool_call_id"] for o in obs_k[0]], ["kv_1", "kv_2"])
        self.assertEqual(json.loads(obs_k[0][0]["content"])["value"], 10)
        self.assertEqual(json.loads(obs_k[0][1]["content"])["value"], 25)

    def test_py_live_session_parallel_code_load_search_and_commutative_reads(self):
        task = {
            "id": "py-par-multi-1",
            "family": "py-par-multi",
            "language": "py",
            "enableCodeSearch": True,
            "files": {
                "main.py": (
                    "import os, urllib.request\n"
                    "from helper import combine\n"
                    "from fmt import label\n"
                    "def run():\n"
                    "    a = os.getenv('A')\n"
                    "    b = os.getenv('B')\n"
                    "    x = open('/x.txt').read()\n"
                    "    y = open('/y.txt').read()\n"
                    "    h1 = urllib.request.urlopen('https://api.test/1').read().decode()\n"
                    "    h2 = urllib.request.urlopen('https://api.test/2').read().decode()\n"
                    "    return label(combine(a, b), x + y + h1 + h2)\n"
                ),
                "helper.py": "def combine(a, b):\n    return f'{a}+{b}'\n",
                "fmt.py": "def label(left, right):\n    return f'{left}|{right}'\n",
            },
            "entryFile": "main.py",
            "entry": "run",
            "args": [],
            "fixture": {
                "calls": [
                    {"operation": "env.get", "arguments": ["A"], "result": "aa"},
                    {"operation": "env.get", "arguments": ["B"], "result": "bb"},
                    {"operation": "fs.readText", "arguments": ["/x.txt"], "result": "X"},
                    {"operation": "fs.readText", "arguments": ["/y.txt"], "result": "Y"},
                    {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.test/1"}],
                     "result": {"status": 200, "url": "https://api.test/1", "headers": {}, "body": "1"}},
                    {"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.test/2"}],
                     "result": {"status": 200, "url": "https://api.test/2", "headers": {}, "body": "2"}},
                ],
            },
        }
        obs, grade = self._replay_turns(task, [
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("code.load", [{"path": "helper.py"}], "p0_a"),
                _tc("code.search", [{"query": "label"}], "p0_b"),
                _tc("code.load", [{"path": "fmt.py"}], "p0_c"),
            ]},
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("env.get", ["B"], "p1_b"),
                _tc("env.get", ["A"], "p1_a"),
                _tc("fs.readText", ["/y.txt"], "p1_y"),
                _tc("fs.readText", ["/x.txt"], "p1_x"),
                _tc("http.request", [{"method": "GET", "url": "https://api.test/2"}], "p1_h2"),
                _tc("http.request", [{"method": "GET", "url": "https://api.test/1"}], "p1_h1"),
            ]},
            _complete_msg("aa+bb|XY12"),
        ])
        self.assertTrue(grade["success"], f"Python parallel replay failed: {grade}")
        self.assertEqual([o["tool_call_id"] for o in obs[0]], ["p0_a", "p0_b", "p0_c"])
        self.assertEqual([o["tool_call_id"] for o in obs[1]], ["p1_b", "p1_a", "p1_y", "p1_x", "p1_h2", "p1_h1"])

        # Python stateful kv.get parallel reads:
        kv_task = {
            "id": "py-par-kv-1",
            "family": "py-par-kv",
            "language": "py",
            "worldMode": "stateful",
            "initialWorld": {"kv": {"k1": "hello", "k2": "world"}},
            "expectedFinalWorld": {"kv": {"k1": "hello", "k2": "world"}},
            "expectedOutcome": {"kind": "return", "arguments": [], "value": "hello world"},
            "source": "def run():\n    return 'hello world'\n",
            "entry": "run",
            "args": [],
            "fixture": {"calls": []},
        }
        obs_k, grade_k = self._replay_turns(kv_task, [
            {"role": "assistant", "content": "", "tool_calls": [
                _tc("kv.get", ["k1"], "pk_1"),
                _tc("kv.get", ["k2"], "pk_2"),
            ]},
            _complete_msg("hello world"),
        ])
        self.assertTrue(grade_k["success"], f"Python stateful kv.get parallel failed: {grade_k}")
        self.assertEqual([o["tool_call_id"] for o in obs_k[0]], ["pk_1", "pk_2"])

    def test_js_and_py_exporters_batch_parallel_reads_opt_in(self):
        js_task = {
            "id": "js-export-batch-1",
            "family": "js-export-batch",
            "executionMode": "native",
            "source": (
                "function run() {\n"
                "  const a = process.env.ALPHA;\n"
                "  const b = process.env.BETA;\n"
                "  const c = process.env.GAMMA;\n"
                "  return a + ':' + b + ':' + c;\n"
                "}\n"
            ),
            "entry": "run",
            "args": [],
            "fixture": {
                "calls": [
                    {"operation": "env.get", "arguments": ["ALPHA"], "result": "1"},
                    {"operation": "env.get", "arguments": ["BETA"], "result": "2"},
                    {"operation": "env.get", "arguments": ["GAMMA"], "result": "3"},
                ],
            },
        }
        js_default = self.bridge.request("export", task=js_task, traceFormat="compact", reasoningChannel="thinking")
        js_batched = self.bridge.request(
            "export", task=js_task, traceFormat="compact", reasoningChannel="thinking",
            batchParallelReads=True, maxBatchSize=6,
        )
        default_tool_turns = [m for m in js_default["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
        batched_tool_turns = [m for m in js_batched["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
        self.assertEqual([len(m["tool_calls"]) for m in default_tool_turns], [1, 1, 1])
        self.assertEqual([len(m["tool_calls"]) for m in batched_tool_turns], [3])
        self.assertEqual(js_batched["metadata"]["traceAudit"]["calls"], 3)
        self.assertTrue(js_batched["metadata"]["traceAudit"]["replayVerified"])
        self.assertTrue(js_batched["metadata"]["batchParallelReads"])

        py_task = {
            "id": "py-export-batch-1",
            "family": "py-export-batch",
            "language": "py",
            "source": (
                "import os\n"
                "def run():\n"
                "    a = os.getenv('ALPHA')\n"
                "    b = os.getenv('BETA')\n"
                "    c = os.getenv('GAMMA')\n"
                "    return f'{a}:{b}:{c}'\n"
            ),
            "entry": "run",
            "args": [],
            "fixture": {
                "calls": [
                    {"operation": "env.get", "arguments": ["ALPHA"], "result": "1"},
                    {"operation": "env.get", "arguments": ["BETA"], "result": "2"},
                    {"operation": "env.get", "arguments": ["GAMMA"], "result": "3"},
                ],
            },
        }
        py_default = export_python_example(py_task, trace_format="compact", reasoning_channel="thinking")
        py_batched = export_python_example(
            py_task, trace_format="compact", reasoning_channel="thinking",
            batch_parallel_reads=True, max_batch_size=6,
        )
        py_def_turns = [m for m in py_default["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
        py_bat_turns = [m for m in py_batched["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
        self.assertEqual([len(m["tool_calls"]) for m in py_def_turns], [1, 1, 1])
        self.assertEqual([len(m["tool_calls"]) for m in py_bat_turns], [3])
        self.assertEqual(py_batched["metadata"]["traceAudit"]["calls"], 3)
        self.assertTrue(py_batched["metadata"]["traceAudit"]["replayVerified"])
        self.assertTrue(py_batched["metadata"]["batchParallelReads"])

    def test_coalescer_cli_end_to_end_mixed_js_and_py_with_live_verify(self):
        js_task = {
            "id": "cli-js-1",
            "family": "cli-js",
            "executionMode": "native",
            "source": "function run() { return process.env.X + '-' + process.env.Y; }",
            "entry": "run",
            "args": [],
            "fixture": {"calls": [
                {"operation": "env.get", "arguments": ["X"], "result": "foo"},
                {"operation": "env.get", "arguments": ["Y"], "result": "bar"},
            ]},
        }
        py_task = {
            "id": "cli-py-1",
            "family": "cli-py",
            "language": "py",
            "source": "import os\ndef run():\n    return os.getenv('P') + '-' + os.getenv('Q')\n",
            "entry": "run",
            "args": [],
            "fixture": {"calls": [
                {"operation": "env.get", "arguments": ["P"], "result": "baz"},
                {"operation": "env.get", "arguments": ["Q"], "result": "qux"},
            ]},
        }
        row_js = self.bridge.request("export", task=js_task, traceFormat="compact", reasoningChannel="thinking")
        row_py = export_python_example(py_task, trace_format="compact", reasoning_channel="thinking")

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "in.jsonl"
            out_path = Path(tmp) / "out.jsonl"
            write_jsonl(in_path, [row_js, row_py])
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "tinker-coalesce-parallel-tools.py"),
                    "--input", str(in_path),
                    "--output", str(out_path),
                    "--fraction", "1.0",
                    "--seed", "42",
                    "--max-batch", "6",
                    "--verify",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}")
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["input_rows"], 2)
            self.assertEqual(summary["eligible_rows"], 2)
            self.assertEqual(summary["coalesced_rows"], 2)
            self.assertEqual(summary["verified_checked"], 2)
            self.assertEqual(summary["verified_passed"], 2)
            self.assertEqual(summary["verified_failed"], 0)
            self.assertEqual(summary["verify_pass_rate"], 1.0)
            out_rows = read_jsonl(out_path)
            self.assertEqual(len(out_rows), 2)
            for r in out_rows:
                self.assertTrue(r["metadata"]["parallelCoalesced"])
                tool_turns = [m for m in r["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
                self.assertEqual(len(tool_turns), 1)
                self.assertEqual(len(tool_turns[0]["tool_calls"]), 2)

            # Verify --fraction 0.5 deterministically selects exactly 1 of 2 eligible rows!
            out_half_a = Path(tmp) / "half_a.jsonl"
            out_half_b = Path(tmp) / "half_b.jsonl"
            for dst in (out_half_a, out_half_b):
                p = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "tools" / "tinker-coalesce-parallel-tools.py"),
                        "--input", str(in_path),
                        "--output", str(dst),
                        "--fraction", "0.5",
                        "--seed", "42",
                        "--max-batch", "6",
                        "--verify",
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=True,
                )
                s = json.loads(p.stdout)
                self.assertEqual(s["coalesced_rows"], 1)
                self.assertEqual(s["verified_passed"], 1)
            self.assertEqual(out_half_a.read_text(), out_half_b.read_text())


if __name__ == "__main__":
    unittest.main()
