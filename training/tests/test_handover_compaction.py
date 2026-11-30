"""Tests for Wave 10: code.load outline/imports modes, context.handover compaction,
chained handover RL credit assignment, continuation-likelihood scoring, and
privileged-continuation OPSD.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

from tinker_js.adapter import (
    TinkerAdapter,
    build_handover_opsd_teacher_messages,
    score_handover_continuation,
)
from tinker_js.runner import (
    Bridge,
    load_config,
    rollout,
    train_rl,
    write_jsonl,
)
from tinker_py.codebase import (
    build_python_imports,
    build_python_outline,
    serve_code_load,
)
from tinker_py.execution import (
    CONTEXT_HANDOVER_OPERATION,
    create_python_session,
    prepare_python_task,
)


def _sample_py_repo() -> dict[str, str]:
    engine_lines = [
        "from __future__ import annotations",
        "import json",
        "from .helpers import clamp_score",
        "from pkg.models import LedgerEntry",
        "",
        "MAX_RETRIES = 3",
        "__all__ = ['ScoreEngine', 'summarize_ledger']",
        "",
        "class ScoreEngine:",
        "    def __init__(self, weight: float = 1.5) -> None:",
        "        self.weight = weight",
        "",
        "    def score_item(self, raw: int) -> int:",
        "        # commentary padding line 1",
        "        # commentary padding line 2",
        "        # commentary padding line 3",
        "        # commentary padding line 4",
        "        # commentary padding line 5",
        "        return clamp_score(int(raw * self.weight))",
        "",
        "    async def flush_async(self, items: list[int]) -> int:",
        "        # commentary padding line 1",
        "        # commentary padding line 2",
        "        # commentary padding line 3",
        "        return sum(self.score_item(x) for x in items)",
        "",
        "def summarize_ledger(entries: list[LedgerEntry]) -> str:",
        "    # summary padding line 1",
        "    # summary padding line 2",
        "    # summary padding line 3",
        "    return json.dumps([e.label for e in entries])",
    ]
    return {
        "pkg/__init__.py": "",
        "pkg/helpers.py": "def clamp_score(v: int) -> int:\n    return max(0, min(100, v))\n",
        "pkg/models.py": "class LedgerEntry:\n    def __init__(self, label: str):\n        self.label = label\n",
        "pkg/engine.py": "\n".join(engine_lines) + "\n",
    }


class CodeLoadOutlineImportsPyTests(unittest.TestCase):
    def test_outline_and_imports_modes_with_exact_ranges_and_resolved_paths(self) -> None:
        files = _sample_py_repo()
        res = serve_code_load(
            files,
            [
                {"path": "pkg/engine.py", "mode": "outline"},
                {"path": "pkg/engine.py", "mode": "imports"},
                {"path": "pkg/engine.py", "mode": "range", "startLine": 9, "endLine": 12},
            ],
        )
        self.assertEqual(len(res), 3)
        outline, imports_item, rng = res

        self.assertEqual(outline["mode"], "outline")
        self.assertLess(outline["bytes"], outline["fullBytes"] * 0.75)
        self.assertIn("class ScoreEngine [L9-L25]", outline["content"])
        self.assertIn("def score_item(self, raw: int) -> int [L13-L19]", outline["content"])
        self.assertIn("async def flush_async(self, items: list[int]) -> int [L21-L25]", outline["content"])
        self.assertIn("def summarize_ledger(entries: list[LedgerEntry]) -> str [L27-L31]", outline["content"])

        self.assertEqual(imports_item["mode"], "imports")
        by_mod = {i["module"]: i for i in imports_item["imports"]}
        self.assertEqual(by_mod[".helpers"]["resolvedPath"], "pkg/helpers.py")
        self.assertEqual(by_mod["pkg.models"]["resolvedPath"], "pkg/models.py")
        self.assertIsNone(by_mod["json"]["resolvedPath"])
        export_names = [e["name"] for e in imports_item["exports"]]
        self.assertEqual(export_names, ["ScoreEngine", "summarize_ledger"])

        self.assertEqual(rng["mode"], "range")
        self.assertEqual(rng["start_line"], 9)
        self.assertEqual(rng["end_line"], 12)
        self.assertIn("class ScoreEngine:", rng["content"])

        # Direct helpers
        direct_outline = build_python_outline(files["pkg/engine.py"], "pkg/engine.py")
        self.assertGreaterEqual(len(direct_outline["entries"]), 3)
        direct_imp = build_python_imports(files, files["pkg/engine.py"], "pkg/engine.py")
        self.assertEqual(len(direct_imp["imports"]), 4)

        # Invalid mode returns clean error dict without throwing
        bad = serve_code_load(files, [{"path": "pkg/engine.py", "mode": "invalid"}])
        self.assertIn("error", bad[0])


class PythonHandoverSessionTests(unittest.TestCase):
    def test_single_and_chained_handover_preserves_stateful_world_and_epochs(self) -> None:
        files = {
            "app/main.py": (
                "from .phase1 import step1\n"
                "from .phase2 import step2\n"
                "def run(bag):\n"
                "    ctx = step1(bag)\n"
                "    return step2(bag, ctx)\n"
            ),
            "app/phase1.py": "def step1(bag):\n    bag['seen'].append('p1')\n    return {'mult': 4}\n",
            "app/phase2.py": "def step2(bag, ctx):\n    bag['seen'].append('p2')\n    return bag['x'] * ctx['mult']\n",
        }
        # Disabled by default -> context.handover rejected
        disabled = prepare_python_task(
            {
                "id": "py-ho-disabled",
                "family": "py-ho-unit",
                "language": "py",
                "files": files,
                "entryFile": "app/main.py",
                "entry": "run",
                "args": [{"x": 5, "seen": []}],
                "fixture": {"calls": []},
            },
            trace_format="actions-only",
        )
        dsess = create_python_session(disabled)
        td_dis = json.loads(next(m["content"] for m in dsess.messages if m["role"] == "tool_declare"))
        self.assertFalse(any(t["function"]["name"] == CONTEXT_HANDOVER_OPERATION for t in td_dis))
        rej = dsess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "h0",
                        "type": "function",
                        "function": {"name": CONTEXT_HANDOVER_OPERATION, "arguments": json.dumps({"state": "s"})},
                    }
                ],
            },
            5,
        )
        self.assertTrue(rej["done"])
        self.assertFalse(rej["grade"]["success"])

        # Enabled stateful + scripted calls across 2 chained handovers
        prepared = prepare_python_task(
            {
                "id": "py-ho-stateful",
                "family": "py-ho-unit",
                "language": "py",
                "files": files,
                "entryFile": "app/main.py",
                "entry": "run",
                "enableHandover": True,
                "worldMode": "stateful",
                "initialWorld": {"fs": {"/in.txt": "alpha"}, "kv": {"stage": 0}, "env": {"ENV": "dev"}},
                "expectedFinalWorld": {"fs": {"/in.txt": "alpha", "/out.txt": "alpha:dev:1"}, "kv": {"stage": 1}},
                "declaredTools": ["platform.log"],
                "args": [{"x": 5, "seen": []}],
                "expectedOutcome": {"kind": "return", "arguments": [{"x": 5, "seen": ["p1", "p2"]}], "value": 20},
                "fixture": {
                    "calls": [
                        {"operation": "platform.log", "arguments": ["INFO", "p1"], "status": "fulfilled", "result": None},
                        {"operation": "platform.log", "arguments": ["INFO", "p2"], "status": "fulfilled", "result": None},
                    ]
                },
            },
            trace_format="actions-only",
        )
        sess = create_python_session(prepared)
        td = json.loads(next(m["content"] for m in sess.messages if m["role"] == "tool_declare"))
        self.assertTrue(any(t["function"]["name"] == CONTEXT_HANDOVER_OPERATION for t in td))

        # Phase 1 stateful mutation + external call 1
        sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "w1", "type": "function", "function": {"name": "kv.set", "arguments": json.dumps({"arguments": ["stage", 1]})}}
                ],
            },
            10,
        )
        sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "e1", "type": "function", "function": {"name": "platform.log", "arguments": json.dumps({"arguments": ["INFO", "p1"]})}}
                ],
            },
            20,
        )

        # Handover #1 (object-style)
        h1 = sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "h1",
                        "type": "function",
                        "function": {
                            "name": CONTEXT_HANDOVER_OPERATION,
                            "arguments": json.dumps({
                                "state": "Done step1, kv.set(stage,1), platform.log(INFO,p1). bag={'x':5,'seen':['p1']}, ctx={'mult':4}.",
                                "load": [
                                    {"path": "app/phase2.py", "mode": "outline"},
                                    {"path": "app/phase2.py", "mode": "range", "startLine": 1, "endLine": 3},
                                ],
                                "drop_previous_code": True,
                            }),
                        },
                    }
                ],
            },
            30,
        )
        self.assertTrue(h1["compacted"])
        self.assertEqual(h1["handoverCount"], 1)
        self.assertIn("[Context Handover #1]", h1["compactedMessages"][-1]["content"])
        self.assertIn("def step2(bag, ctx)", h1["compactedMessages"][-1]["content"])
        self.assertNotIn("from .phase1 import step1", h1["compactedMessages"][2]["content"])

        # Check world persisted across handover #1
        kv_obs = sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "w2", "type": "function", "function": {"name": "kv.get", "arguments": json.dumps({"arguments": ["stage"]})}}
                ],
            },
            40,
        )
        self.assertEqual(json.loads(kv_obs["messages"][0]["content"])["value"], 1)

        # Handover #2 (array-wrapped style, drop_previous_code=False)
        h2 = sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "h2",
                        "type": "function",
                        "function": {
                            "name": CONTEXT_HANDOVER_OPERATION,
                            "arguments": json.dumps({
                                "arguments": [{
                                    "state": "Confirmed stage=1. Next write /out.txt and log p2.",
                                    "load": [],
                                    "drop_previous_code": False,
                                }]
                            }),
                        },
                    }
                ],
            },
            50,
        )
        self.assertTrue(h2["compacted"])
        self.assertEqual(h2["handoverCount"], 2)
        self.assertIn("from .phase1 import step1", h2["compactedMessages"][2]["content"])

        # Phase 3 finish
        sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "w3", "type": "function", "function": {"name": "fs.writeText", "arguments": json.dumps({"arguments": ["/out.txt", "alpha:dev:1"]})}}
                ],
            },
            60,
        )
        sess.step(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "e2", "type": "function", "function": {"name": "platform.log", "arguments": json.dumps({"arguments": ["INFO", "p2"]})}}
                ],
            },
            70,
        )
        fin = sess.step(
            '```json\n{"type":"complete","kind":"return","arguments":[{"x":5,"seen":["p1","p2"]}],"value":20}\n```',
            85,
        )
        self.assertTrue(fin["done"])
        self.assertTrue(fin["grade"]["success"])
        self.assertEqual(fin["grade"]["handoverCount"], 2)
        self.assertEqual(fin["grade"]["codeLoadCalls"], 1)
        self.assertEqual(fin["grade"]["worldCalls"], 3)
        self.assertEqual(fin["grade"]["externalCalls"], 2)


class _FakeModelInput:
    def __init__(self, tokens):
        self.tokens = list(tokens)

    @classmethod
    def from_ints(cls, tokens):
        return cls(tokens)

    def to_ints(self):
        return list(self.tokens)


class _FakeTokenizer:
    def __init__(self):
        self._id_to_str = {901: "<|message_model|>", 902: "<|content_thinking|>", 903: "<|end_message|>"}

    def decode(self, ids):
        return "".join(self._id_to_str.get(i, f"t{i}") for i in ids)


class _FakeRenderer:
    def __init__(self):
        self.prompts_seen = []

    def build_generation_prompt(self, messages, effort):
        self.prompts_seen.append(copy.deepcopy(messages))
        # Deterministic length-sensitive token list
        n = max(4, sum(len(str(m.get("content", ""))) // 20 + 1 for m in messages))
        return _FakeModelInput([10 + (i % 50) for i in range(n)])

    def build_supervised_example(self, messages):
        # First probe call in thinking_token_ids()
        if len(messages) == 2 and messages[0].get("content") == "x":
            return _FakeModelInput([1, 901, 902, 5, 903, 6]), [0, 0, 0, 1, 1, 1]
        prefix = self.build_generation_prompt(messages[:-1], 0.5).to_ints()
        target_len = max(3, len(json.dumps(messages[-1])) // 15)
        target = [100 + i for i in range(target_len)]
        return _FakeModelInput(prefix + target), [0] * len(prefix) + [1] * len(target)


class _FakeSampler:
    def __init__(self, per_token_lp=-0.25):
        self.per_token_lp = per_token_lp
        self.scored_calls = []

    def compute_logprobs(self, model_input, prompt_logprobs_last_n=None):
        toks = model_input.to_ints()
        self.scored_calls.append((len(toks), prompt_logprobs_last_n))
        return SimpleNamespace(result=lambda timeout=None: [None] + [self.per_token_lp] * (len(toks) - 1))


class ChainedHandoverRLAndOPSDTests(unittest.TestCase):
    def test_rollout_pressure_notice_and_multi_segment_credit_assignment(self) -> None:
        class HandoverBridge:
            def __init__(self):
                self.steps = 0

            def request(self, op, **kwargs):
                if op == "start":
                    self.steps = 0
                    return {
                        "sessionId": "s1",
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "initial task " + ("x" * 120)},
                        ],
                    }
                if op == "step":
                    self.steps += 1
                    act = kwargs["action"]
                    if isinstance(act, dict) and act.get("tool_calls"):
                        tc = act["tool_calls"][0]
                        if tc["function"]["name"] == "context.handover":
                            return {
                                "messages": [{"role": "tool", "name": "context.handover", "content": '{"status":"fulfilled","value":{"compacted":true}}'}],
                                "done": False,
                                "compacted": True,
                                "handoverCount": 1,
                                "compactedMessages": [
                                    {"role": "system", "content": "sys"},
                                    {"role": "user", "content": "compact manifest"},
                                    {"role": "user", "content": "[Context Handover #1]\nstate=ok"},
                                ],
                            }
                        return {
                            "messages": [{"role": "tool", "name": "code.load", "content": '{"status":"fulfilled","value":[{"content":"' + ("y" * 200) + '"}]}'}],
                            "done": False,
                        }
                    ok = act == "COMPLETE_OK"
                    return {
                        "messages": [],
                        "done": True,
                        "grade": {"success": ok, "reward": 1.0 if ok else 0.0, "reason": "ok" if ok else "bad", "handoverCount": 1},
                    }
                if op == "close":
                    return {"closed": True}
                raise AssertionError(op)

        def make_sample(msg, text, n_toks=4, prompt_len=20):
            return {
                "message": msg,
                "text": text,
                "prompt_tokens": [1] * prompt_len,
                "token_ids": [10 + i for i in range(n_toks)],
                "logprobs": [-0.5] * n_toks,
                "complete": True,
                "stop_reason": "stop",
                "sampler_revision": "tinker://fixture/sampler/rl-initial",
            }

        code_load_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "code.load", "arguments": '{"arguments":[{"path":"a.py","mode":"outline"}]}'}}],
        }
        handover_msg = {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "Need to compact now."}],
            "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "context.handover", "arguments": '{"state":"x=7","load":[]}'}}],
        }
        good_final = {"role": "assistant", "content": "COMPLETE_OK"}
        bad_final = {"role": "assistant", "content": "COMPLETE_WRONG"}

        class MultiSegAdapter:
            backend_name = "fixture"

            def __init__(self, sample_queue):
                self.queue = list(sample_queue)
                self.histories = []
                self.trained = []
                self.opsd_calls = []
                self.sampling_revision = "tinker://fixture/sampler/rl-initial"

            def sample(self, messages, **kwargs):
                self.histories.append(copy.deepcopy(messages))
                return copy.deepcopy(self.queue.pop(0))

            def create_training_client(self, checkpoint=None):
                pass

            def create_sampling_client(self, checkpoint=None):
                pass

            def checkpoint(self, name):
                return {"training_path": f"tinker://fixture/state/{name}", "sampler_path": f"tinker://fixture/sampler/{name}"}

            def score_handover_opsd(self, handover_sample, pre_prefix, remaining_gold, **kwargs):
                self.opsd_calls.append((handover_sample, pre_prefix, remaining_gold, kwargs))
                n = len(handover_sample["token_ids"])
                return {
                    "opsd_token_deltas": [0.25] * n,
                    "opsd_tokens_scored": n,
                    "opsd_mean_log_ratio": 0.5,
                    "teacher_prompt_tokens": 30,
                }

            def rl_train(self, trajectories, **kwargs):
                self.trained.append(copy.deepcopy(trajectories))
                return {"trained": len(trajectories)}

        # Rollout test with handover_pressure_tokens
        cfg = load_config(overrides={"handover_pressure_tokens": 80, "max_turns": 6})
        task = {"id": "t1", "family": "fam1", "enableHandover": True}
        adapter = MultiSegAdapter([
            make_sample(code_load_msg, "", n_toks=4, prompt_len=20),
            make_sample(handover_msg, "", n_toks=5, prompt_len=85),
            make_sample(good_final, "COMPLETE_OK", n_toks=3, prompt_len=12),
        ])
        rec = rollout(HandoverBridge(), adapter, task, cfg, seed=7)
        self.assertTrue(rec["grade"]["success"])
        self.assertEqual(rec["handover_count"], 1)
        # All 3 turns (pre-handover code.load, context.handover call, post-handover completion) are in samples!
        self.assertEqual(len(rec["samples"]), 3)
        self.assertEqual(rec["samples"][0]["segment_index"], 0)
        self.assertTrue(rec["samples"][1]["is_handover_turn"])
        self.assertEqual(rec["samples"][2]["segment_index"], 1)
        # Turn 2 saw the injected Context Budget Notice; Turn 3 saw compactedMessages!
        self.assertTrue(any("[Context Budget Notice]" in str(m.get("content", "")) for m in adapter.histories[1]))
        self.assertEqual(len(adapter.histories[2]), 3)
        self.assertIn("[Context Handover #1]", adapter.histories[2][-1]["content"])

        # End-to-end RL with handover_continuation_opsd=True: failing rollout after handover gets OPSD on handover turn
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            rl_cfg = load_config(overrides={
                "rl_objective": "correctness",
                "rl_steps": 1,
                "group_size": 2,
                "handover_continuation_opsd": True,
                "opsd_coef": 0.5,
                "checkpoint_every_update": False,
                "validation_every": 0,
            })
            row = {
                "id": "t1",
                "family": "fam1",
                "sourceHash": "h1",
                "split": "train",
                "task": task,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "task"},
                    handover_msg,
                    {"role": "tool", "name": "context.handover", "content": '{"status":"fulfilled","value":{"compacted":true}}'},
                    good_final,
                ],
                "metadata": {
                    "handoverSegments": {
                        "segment0": [{"role": "user", "content": "task"}, handover_msg],
                        "segment1": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "[Context Handover #1]"},
                            good_final,
                        ],
                    }
                },
            }
            rl_adapter = MultiSegAdapter([
                # Rollout 1: fails after handover
                make_sample(handover_msg, "", n_toks=5, prompt_len=20),
                make_sample(bad_final, "COMPLETE_WRONG", n_toks=3, prompt_len=12),
                # Rollout 2: fails after handover too (all-failure group rescued by handover OPSD!)
                make_sample(handover_msg, "", n_toks=5, prompt_len=20),
                make_sample(bad_final, "COMPLETE_WRONG", n_toks=3, prompt_len=12),
            ])
            state = {
                "phase": "sft_done",
                "training_path": "tinker://fixture/state/rl-initial",
                "sampler_path": "tinker://fixture/sampler/rl-initial",
                "rl_steps_completed": 0,
                "sft_batches_completed": 0,
                "dataset_hash": "d1",
                "implementation_hash": "i1",
                "config_hash": "c1",
                "evaluations": [],
            }
            write_jsonl(out_dir / "dataset.jsonl", [row])
            (out_dir / "state.json").write_text(json.dumps(state))
            train_rl(HandoverBridge(), rl_adapter, [row], rl_cfg, out_dir, state, random.Random(17))
            self.assertEqual(len(rl_adapter.opsd_calls), 2)
            self.assertEqual(len(rl_adapter.trained), 1)
            # Both failing trajectories trained with OPSD token deltas directly on the handover turn!
            trained_trajs = rl_adapter.trained[0]
            self.assertEqual(len(trained_trajs), 2)
            for traj in trained_trajs:
                self.assertEqual(len(traj["samples"]), 2)
                self.assertEqual(traj["samples"][0]["opsd_token_deltas"], [0.25] * 5)
                self.assertTrue(traj["samples"][0]["is_handover_turn"])

    def test_score_handover_continuation_and_privileged_teacher_opsd(self) -> None:
        renderer = _FakeRenderer()
        sampler = _FakeSampler(per_token_lp=-0.3)
        runtime = SimpleNamespace(
            types=SimpleNamespace(ModelInput=_FakeModelInput),
            renderer=renderer,
            renderer_name="fake",
            tokenizer=_FakeTokenizer(),
            datum_builder=None,
            customized=None,
            service_factory=None,
            rest_factory=None,
        )
        adapter = TinkerAdapter({"effort": 0.5, "max_context_tokens": 4096}, runtime=runtime)
        adapter.sampling_client = sampler
        adapter.sampling_revision = "rev-1"

        compacted = [
            {"role": "system", "content": "Execute program."},
            {"role": "user", "content": "Compact manifest"},
            {"role": "user", "content": "[Context Handover #1]\nx=42"},
        ]
        remaining_gold = [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "should be stripped"}],
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "fs.writeText", "arguments": '{"arguments":["/out","42"]}'}}],
            },
            {"role": "tool", "name": "fs.writeText", "content": '{"status":"fulfilled","value":null}'},
            {"role": "assistant", "content": '```json\n{"type":"complete","kind":"return","arguments":[42],"value":42}\n```'},
        ]

        # Zero-variance continuation likelihood scoring
        s1 = score_handover_continuation(adapter, compacted, remaining_gold)
        s2 = score_handover_continuation(adapter, compacted, remaining_gold)
        self.assertEqual(s1, s2)
        self.assertEqual(s1["action_count"], 2)
        self.assertGreater(s1["total_tokens"], 0)
        self.assertAlmostEqual(s1["mean_logprob"], -0.3, places=6)
        self.assertEqual([a["operation"] for a in s1["per_action"]], ["fs.writeText", "complete"])

        # Privileged-continuation OPSD prompt + scoring
        pre_prefix = [
            {"role": "system", "content": "Execute program."},
            {"role": "user", "content": "Original task prompt"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "x became 42 in phase1"}]},
        ]
        teacher_msgs = build_handover_opsd_teacher_messages(pre_prefix, remaining_gold)
        self.assertIn("<handover_continuation_oracle>", teacher_msgs[1]["content"])
        self.assertIn("x became 42 in phase1", teacher_msgs[1]["content"])
        self.assertIn("fs.writeText", teacher_msgs[1]["content"])

        ho_sample = {
            "prompt_tokens": [1, 2, 3],
            "token_ids": [11, 12, 13, 14],
            "logprobs": [-0.8, -0.8, -0.8, -0.8],
        }
        opsd_res = adapter.score_handover_opsd(
            ho_sample,
            pre_prefix,
            remaining_gold,
            opsd_coef=0.4,
            opsd_clip=5.0,
        )
        self.assertEqual(opsd_res["opsd_tokens_scored"], 4)
        # Teacher lp (-0.3) - Student lp (-0.8) = +0.5; * 0.4 = +0.2 per token
        for delta in opsd_res["opsd_token_deltas"]:
            self.assertAlmostEqual(delta, 0.2, places=6)

    def test_live_mixed_language_bridge_replay_js_and_py(self) -> None:
        repo = Path(__file__).resolve().parents[2]
        py_task = {
            "id": "bridge-py-handover-1",
            "family": "bridge-py-ho-unit",
            "language": "py",
            "enableHandover": True,
            "files": {
                "pkg/main.py": "from .calc import triple\ndef run(v):\n    return triple(v) + 2\n",
                "pkg/calc.py": "def triple(v):\n    return v * 3\n",
            },
            "entryFile": "pkg/main.py",
            "entry": "run",
            "args": [4],
            "fixture": {"calls": []},
        }
        with Bridge(repo, timeout=30) as bridge:
            started = bridge.request("start", task=py_task)
            sid = started["sessionId"]
            r1 = bridge.request(
                "step",
                sessionId=sid,
                action={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "cl1",
                            "type": "function",
                            "function": {
                                "name": "code.load",
                                "arguments": json.dumps({"arguments": [{"path": "pkg/main.py", "mode": "imports"}, {"path": "pkg/calc.py", "mode": "outline"}]}),
                            },
                        }
                    ],
                },
                generatedTokens=12,
            )
            loaded = json.loads(r1["messages"][0]["content"])["value"]
            self.assertEqual(loaded[0]["mode"], "imports")
            self.assertEqual(loaded[0]["imports"][0]["resolvedPath"], "pkg/calc.py")
            self.assertEqual(loaded[1]["mode"], "outline")

            r2 = bridge.request(
                "step",
                sessionId=sid,
                action={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "ho1",
                            "type": "function",
                            "function": {
                                "name": "context.handover",
                                "arguments": json.dumps({
                                    "state": "In run(4), next call triple(4) + 2.",
                                    "load": [{"path": "pkg/calc.py", "mode": "file"}],
                                    "drop_previous_code": True,
                                }),
                            },
                        }
                    ],
                },
                generatedTokens=24,
            )
            self.assertTrue(r2["compacted"])
            self.assertEqual(r2["handoverCount"], 1)
            # Single merged user turn (no consecutive user messages) + harness-verified tally
            roles = [m["role"] for m in r2["compactedMessages"]]
            self.assertEqual(roles.count("user"), 1)
            self.assertIn("Completed runtime summary (harness-verified):", r2["compactedMessages"][-1]["content"])

            r3 = bridge.request(
                "step",
                sessionId=sid,
                action='```json\n{"type":"complete","kind":"return","arguments":[4],"value":14}\n```',
                generatedTokens=36,
            )
            self.assertTrue(r3["done"])
            self.assertTrue(r3["grade"]["success"])
            self.assertEqual(r3["grade"]["handoverCount"], 1)
            bridge.request("close", sessionId=sid)

    def test_expand_handover_sft_examples_splits_flat_transcript_into_fresh_windows(self) -> None:
        from tinker_js.runner import expand_handover_sft_examples

        flat_row = {
            "id": "demo-ho-sft",
            "family": "demo-ho",
            "sourceHash": "h1",
            "metadata": {"tier": 5, "features": ["handover", "multifile"]},
            "messages": [
                {"role": "system", "content": "Execute program."},
                {"role": "tool_declare", "content": "[]"},
                {"role": "user", "content": "Execute repo.\nFile: main.js (10 lines)\n```javascript\nconst a = 1;\n```\nEntry: run([1])"},
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "Pre-handover work."}],
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "kv.get", "arguments": '{"arguments":["k"]}'}}],
                },
                {"role": "tool", "name": "kv.get", "content": '{"status":"fulfilled","value":7}'},
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "Compact now."}],
                    "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "context.handover", "arguments": '{"state":"k=7"}'}}],
                },
                {"role": "tool", "name": "context.handover", "content": '{"status":"fulfilled","value":{"compacted":true}}'},
                {"role": "user", "content": "[Context Handover #1]\n### Handover State\nk=7"},
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": "Finish from fresh window."}],
                    "tool_calls": None,
                },
            ],
        }
        expanded = expand_handover_sft_examples(flat_row)
        self.assertEqual(len(expanded), 2)
        seg0, seg1 = expanded[0]["messages"], expanded[1]["messages"]
        # Segment 0 ends on the context.handover assistant call
        self.assertEqual(seg0[-1]["role"], "assistant")
        self.assertEqual(seg0[-1]["tool_calls"][0]["function"]["name"], "context.handover")
        # Segment 1 is a true wiped fresh window: [system, tool_declare, single merged user, post-handover assistant]
        self.assertEqual([m["role"] for m in seg1], ["system", "tool_declare", "user", "assistant"])
        self.assertNotIn("Pre-handover work.", json.dumps(seg1))
        self.assertNotIn("const a = 1;", seg1[2]["content"])
        self.assertIn("Entry: run([1])", seg1[2]["content"])
        self.assertIn("[Context Handover #1]", seg1[2]["content"])


if __name__ == "__main__":
    unittest.main()
