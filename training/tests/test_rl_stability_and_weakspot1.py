"""Tests for RL stability fixes (clamped trajectory scale, capped difficulty weight,
centered OPSD deltas, disabled empty-thinking multiturn anchors) and Weak Spot 1
C/C++ getaddrinfo socket + semantic HTTP header fixes.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from tinker_js.adapter import TinkerAdapter
from tinker_js.learning import DIFFICULTY_SAMPLING_DEFAULTS, difficulty_weight, likelihood_advantages
from tinker_js.runner import load_config
from tinker_py.codec import describe_graph
from tinker_py.execution import _expected_arguments_match
import tempfile


class _FakeTensor:
    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return list(self.values)


class _FakeDatum:
    def __init__(self, model_input, loss_fn_inputs):
        self.model_input = model_input
        self.loss_fn_inputs = dict(loss_fn_inputs)


class _FakeModelInput:
    def __init__(self, ints):
        self._ints = list(ints)

    @classmethod
    def from_ints(cls, ints):
        return cls(ints)

    def to_ints(self):
        return list(self._ints)


class _FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self, timeout=None):
        return self._value


class _FakeTrainer:
    def __init__(self):
        self.calls = []

    def forward_backward(self, datums, loss_fn="importance_sampling", **kwargs):
        self.calls.append((loss_fn, list(datums)))
        return _FakeFuture(SimpleNamespace(metrics={"loss:sum": 0.0}, loss_fn_outputs=[]))

    def optim_step(self, params):
        return _FakeFuture(SimpleNamespace())


def _fake_adapter(config: dict) -> tuple[TinkerAdapter, _FakeTrainer]:
    trainer = _FakeTrainer()
    sdk = SimpleNamespace(
        types=SimpleNamespace(
            Datum=_FakeDatum,
            ModelInput=_FakeModelInput,
            AdamParams=lambda **kw: kw,
        ),
        tokenizer=None,
        renderer=None,
    )
    adapter = TinkerAdapter(config, runtime=sdk)
    adapter.training_client = trainer
    return adapter, trainer


class TestRlStabilityAndWeakSpot1(unittest.TestCase):
    def test_trajectory_length_scale_clamped_for_tiny_turn(self):
        """A 5-token turn mixed with a 15,000-token rollout must NOT explode to 597x."""
        adapter, trainer = _fake_adapter({
            "rl_token_normalization": "trajectory",
            "rl_max_length_scale": 4.0,
            "rl_min_length_scale": 0.25,
            "rl_length_norm_floor_tokens": 64,
            "opsd_norm_mode": "sqrt",
        })
        short_sample = {
            "prompt_tokens": [1, 2],
            "token_ids": [10, 11, 12, 13, 14],  # 5 tokens
            "logprobs": [-0.5] * 5,
            "opsd_token_deltas": [-0.1] * 5,
        }
        long_sample = {
            "prompt_tokens": [1, 2],
            "token_ids": [20] * 15000,
            "logprobs": [-0.5] * 15000,
        }
        adapter.rl_train([
            {"samples": [short_sample], "advantage": 1.5},
            {"samples": [short_sample], "advantage": 0.0},
            {"samples": [short_sample], "advantage": 0.0},
            {"samples": [short_sample], "advantage": 0.0},
            {"samples": [short_sample], "advantage": 0.0},
            {"samples": [long_sample], "advantage": -1.5},
        ])
        datums = trainer.calls[0][1]
        short_advs = datums[0].loss_fn_inputs["advantages"][1:]  # skip 1 prefix token
        long_advs = datums[-1].loss_fn_inputs["advantages"][1:]
        # mean_traj_len = (5*5 + 15000)/6 = 2504.17; 2504.17/64 = 39.1 -> clamped to 4.0!
        # advantage = 1.5 * 4.0 = 6.0, opsd = -0.1 * sqrt(4.0) = -0.2 -> 5.8
        for v in short_advs:
            self.assertAlmostEqual(v, 5.8, places=5)
        # Long trajectory raw scale = 2504.17 / 15000 = 0.167 -> clamped to min 0.25 -> -1.5 * 0.25 = -0.375
        for v in long_advs[:10]:
            self.assertAlmostEqual(v, -0.375, places=5)

    def test_difficulty_weight_capped_by_max_weight(self):
        """Multiplicative boosts across polyglot + spec_to_exec + cli + effectful + tier5 + hard are capped."""
        row = {
            "id": "spec2exec::poly-hard",
            "language": "rust",
            "task": {"language": "rust", "executionKind": "cli", "worldMode": "stateful", "enableHandover": True},
            "metadata": {
                "tier": 5,
                "externalCalls": 4,
                "taskMode": "spec_to_exec",
                "specToExec": True,
                "features": ["spec-to-exec", "handover", "cli", "stateful-world", "longer-execution"],
            },
        }
        cfg = {
            "difficulty_sampling": {
                **DIFFICULTY_SAMPLING_DEFAULTS,
                "enabled": True,
                "effectful_boost": 2.4,
                "tier5_boost": 2.3,
                "long_boost": 2.4,
                "polyglot_boost": 3.5,
                "handover_boost": 3.5,
                "cli_stateful_boost": 2.2,
                "spec_to_exec_boost": 3.5,
                "hard_weight": 4.0,
                "max_weight": 8.0,
            }
        }
        state = {"task_difficulty": {"spec2exec::poly-hard": {"visits": 2, "last_term_rate": 0.0, "last_best_ll": -25.0}}}
        self.assertAlmostEqual(difficulty_weight(row, cfg, state), 8.0, places=6)

    def test_opsd_center_deltas_removes_uniform_negative_bias(self):
        """Centering OPSD token deltas turns uniformly negative Gibbs log-ratios into zero-mean relative credit."""
        records = [
            {
                "terminated": True,
                "target_logprob_sum": -5.0,
                "generated_tokens": 4,
                "samples": [{
                    "logprobs": [-0.5, -0.5, -0.5, -0.5],
                    # All teacher logprobs lower than student (-0.9, -0.7, -0.6, -1.0 -> diffs -0.4, -0.2, -0.1, -0.5)
                    "teacher_logprobs": [-0.9, -0.7, -0.6, -1.0],
                }],
            },
            {
                "terminated": True,
                "target_logprob_sum": -5.0,
                "generated_tokens": 4,
                "samples": [{
                    "logprobs": [-0.5, -0.5, -0.5, -0.5],
                    "teacher_logprobs": [-0.9, -0.7, -0.6, -1.0],
                }],
            },
        ]
        cfg = {
            "length_penalty": 0.0,
            "length_scale_tokens": 2048,
            "opsd_coef": 0.5,
            "opsd_clip": 5.0,
            "opsd_ll_threshold": -0.5,
            "opsd_center_deltas": True,
        }
        sig = likelihood_advantages(records, cfg)
        deltas = sig["opsd_token_deltas"][0]
        self.assertIsNotNone(deltas)
        self.assertAlmostEqual(sum(deltas) / len(deltas), 0.0, places=6)
        # Token 2 (diff -0.1, best relative to mean -0.3) gets positive credit; token 3 (diff -0.5) gets negative credit.
        self.assertGreater(deltas[2], 0.0)
        self.assertLess(deltas[3], 0.0)

    def test_config_validation_new_rl_stability_fields(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps({
                "rl_max_length_scale": 4.0,
                "rl_min_length_scale": 0.25,
                "rl_length_norm_floor_tokens": 64,
                "opsd_center_deltas": True,
                "multiturn_failure_anchor_weight": 0.0,
                "difficulty_sampling": {"enabled": True, "max_weight": 8.0},
            }))
            cfg = load_config(p)
        self.assertEqual(cfg["rl_max_length_scale"], 4.0)
        self.assertEqual(cfg["rl_min_length_scale"], 0.25)
        self.assertEqual(cfg["rl_length_norm_floor_tokens"], 64)
        self.assertTrue(cfg["opsd_center_deltas"])
        self.assertEqual(cfg["multiturn_failure_anchor_weight"], 0.0)
        self.assertEqual(cfg["difficulty_sampling"]["max_weight"], 8.0)

    def test_weakspot1_c_cpp_http_clients_use_getaddrinfo_not_inet_pton(self):
        import wave17a_lang_c
        import wave17a_lang_cpp
        import wave19_lang_c

        for label, src in [
            ("wave17a_c", wave17a_lang_c.C_HTTP_CLIENT_C),
            ("wave17a_cpp", wave17a_lang_cpp.CPP_HTTP_CLIENT_CPP),
            ("wave19_c", wave19_lang_c.C_HTTP_C),
        ]:
            self.assertIn("getaddrinfo", src, f"{label} must use getaddrinfo to resolve api.local")
            self.assertNotIn("inet_pton", src, f"{label} must not reject hostname api.local via inet_pton")

    def test_weakspot1_semantic_http_headers_case_and_curl_default(self):
        # Perl Title-Case Content-Type vs recorded lowercase content-type
        perl_exp = [{"method": "POST", "url": "http://api.local/v1/deliver",
                     "headers": {"content-type": "text/plain"}, "body": "route=finance"}]
        cand_perl = {"operation": "http.request", "arguments": perl_exp, "argumentGraph": describe_graph(perl_exp)}
        perl_act = [{"method": "POST", "url": "http://api.local/v1/deliver",
                     "headers": {"Content-Type": "text/plain"}, "body": "route=finance"}]
        self.assertTrue(_expected_arguments_match("http.request", perl_act, describe_graph(perl_act), cand_perl))
        # Bash Title-Case Authorization vs recorded lowercase authorization
        bash_exp = [{"method": "GET", "url": "http://api.local/v1/project?name=atlas",
                     "headers": {"authorization": "Bearer expired-1"}}]
        cand_bash = {"operation": "http.request", "arguments": bash_exp, "argumentGraph": describe_graph(bash_exp)}
        bash_act = [{"method": "GET", "url": "http://api.local/v1/project?name=atlas",
                     "headers": {"Authorization": "Bearer expired-1"}}]
        self.assertTrue(_expected_arguments_match("http.request", bash_act, describe_graph(bash_act), cand_bash))
        # Lua/Bash curl --data omitted content-type vs recorded application/x-www-form-urlencoded
        curl_exp = [{"method": "POST", "url": "http://api.local/v1/report",
                     "headers": {"content-type": "application/x-www-form-urlencoded"}, "body": "total=45"}]
        cand_curl = {"operation": "http.request", "arguments": curl_exp, "argumentGraph": describe_graph(curl_exp)}
        curl_act = [{"method": "POST", "url": "http://api.local/v1/report", "body": "total=45"}]
        self.assertTrue(_expected_arguments_match("http.request", curl_act, describe_graph(curl_act), cand_curl))


if __name__ == "__main__":
    unittest.main()
