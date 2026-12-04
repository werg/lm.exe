"""Unit tests for Track A 2-step iterative residual-feedback readout (`#5`)."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_js.multimodal_stage17 import readout_linear_system_iterative  # noqa: E402
from tinker_num.log_odds_head import LogOddsReadoutSpec  # noqa: E402
from tinker_num.track_a_linalg_qp import (  # noqa: E402
    TrackATask,
    build_linear_system_refine_task,
    compute_track_a_loss,
    evaluate_linear_system_residual,
    generate_track_a_scaled_and_refine_tasks,
)


def _make_spd_task(dim: int = 6, seed: int = 42, x_init: np.ndarray | None = None) -> TrackATask:
    rng = np.random.default_rng(seed)
    M = rng.normal(0.0, 1.0, size=(dim, dim))
    A = (M @ M.T / dim + 0.5 * np.eye(dim)).astype(np.float32)
    b = rng.normal(0.0, 1.0, size=dim).astype(np.float32)
    x_true = np.linalg.solve(A.astype(np.float64), b.astype(np.float64)).astype(np.float32)
    x_star = (x_true - x_init).astype(np.float32) if x_init is not None else x_true
    return TrackATask(
        task_id=f"test-spd-{dim}",
        kind="linear_system",
        family="test_spd",
        dim=dim,
        prompt="Solve A x = b.",
        A=A,
        b=b,
        x_star=x_star,
        source_dataset="unit_test",
        x_init=x_init,
    )


class _DummyTokenizer:
    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [101, 102, 103]


class _DummyChunk:
    def __init__(self, tokens: list[int]) -> None:
        self.tokens = tokens


class _DummyModelInput:
    def __init__(self, chunks: list[Any]) -> None:
        self.chunks = chunks


class _DummyRenderer:
    tokenizer = _DummyTokenizer()

    def build_generation_prompt(self, messages, effort: float = 0.0):
        # Not called directly when monkeypatched; see test below.
        return _DummyModelInput([_DummyChunk([1, 2, 3])])


class TestTrackAIterativeReadout(unittest.TestCase):
    def test_build_refine_task_exact_residual_and_chaining(self) -> None:
        base = _make_spd_task(dim=6, seed=7)
        x0 = (base.x_star + 0.3).astype(np.float32)
        ref1 = build_linear_system_refine_task(base, x0, suffix="iter1")
        self.assertEqual(ref1.kind, "linear_system")
        self.assertEqual(ref1.dim, 6)
        self.assertIsNotNone(ref1.input_image)
        self.assertIsNotNone(ref1.x_init)
        np.testing.assert_allclose(ref1.x_init + ref1.x_star, base.x_star, atol=1e-5)
        self.assertIn("Iterative Residual Refinement", ref1.prompt)
        self.assertIn("q10(x0,", ref1.prompt)
        self.assertIn("q10(r0,", ref1.prompt)

        # Chaining a second refinement on top of an already-refine task preserves x_true!
        x1 = (base.x_star - 0.1).astype(np.float32)
        ref2 = build_linear_system_refine_task(ref1, x1, suffix="iter2")
        np.testing.assert_allclose(ref2.x_init + ref2.x_star, base.x_star, atol=1e-5)

    def test_iterative_readout_improves_residual_and_guard_protects(self) -> None:
        import tinker_js.multimodal_stage17 as ms17

        base = _make_spd_task(dim=6, seed=11)
        spec = LogOddsReadoutSpec(num_slots=1, floats_per_slot=16, output_dim=6)

        orig_prepare = ms17.prepare_num_task_datum

        def _fake_prepare(renderer, task, candidate_pool, **kwargs):
            return ("mi", [0], spec, "datum")

        ms17.prepare_num_task_datum = _fake_prepare
        try:
            # Case 1: Step 1 rough guess (half of x_star), Step 2 accurate residual correction (90% of remaining error)
            calls = []

            def _good_readout(sampler, mi, pos, sp):
                idx = len(calls)
                calls.append(idx)
                if idx == 0:
                    return torch.from_numpy((0.5 * base.x_star).astype(np.float32))
                # Predict 90% of true correction
                return torch.from_numpy((0.45 * base.x_star).astype(np.float32))

            z_out, info = readout_linear_system_iterative(
                sampler=None,
                renderer=None,
                task=base,
                mi="mi0",
                pos=[0],
                safe_spec=spec,
                candidate_pool=tuple(range(17)),
                iterative_steps=2,
                residual_guard=True,
                readout_fn=_good_readout,
            )
            self.assertTrue(info["iterative_used"])
            self.assertEqual(info["steps_run"], 2)
            self.assertEqual(info["accepted_steps"], 1)
            self.assertEqual(info["total_readout_tokens"], 2)
            self.assertLess(info["final_rel_residual"], 0.15 * info["one_shot_rel_residual"])
            self.assertLess(info["final_loss"], 0.1 * info["one_shot_loss"])
            loss_final, _ = compute_track_a_loss(z_out, base)
            self.assertAlmostEqual(float(loss_final.item()), info["final_loss"], places=4)

            # Case 2: Step 2 is noisy/divergent -> residual guard rejects Step 2 cleanly without peeking at x_star!
            calls.clear()

            def _bad_step2_readout(sampler, mi, pos, sp):
                idx = len(calls)
                calls.append(idx)
                if idx == 0:
                    return torch.from_numpy((0.8 * base.x_star).astype(np.float32))
                return torch.full((6,), 10.0, dtype=torch.float32)

            z_guarded, info_g = readout_linear_system_iterative(
                sampler=None,
                renderer=None,
                task=base,
                mi="mi0",
                pos=[0],
                safe_spec=spec,
                candidate_pool=tuple(range(17)),
                iterative_steps=2,
                residual_guard=True,
                readout_fn=_bad_step2_readout,
            )
            self.assertEqual(info_g["accepted_steps"], 0)
            self.assertAlmostEqual(info_g["final_rel_residual"], info_g["one_shot_rel_residual"], places=5)
            self.assertGreater(info_g["raw_final_rel_residual"], 5.0 * info_g["final_rel_residual"])
            np.testing.assert_allclose(z_guarded.numpy(), 0.8 * base.x_star, atol=1e-5)

            # Case 3: Chaining on a task that already has x_init != None keeps output in task's dx space
            x0 = (0.4 * base.x_star).astype(np.float32)
            ref_task = build_linear_system_refine_task(base, x0, suffix="init")
            calls.clear()

            def _chained_readout(sampler, mi, pos, sp):
                idx = len(calls)
                calls.append(idx)
                if idx == 0:
                    return torch.from_numpy((0.3 * base.x_star).astype(np.float32))
                return torch.from_numpy((0.3 * base.x_star).astype(np.float32))

            z_chain, info_c = readout_linear_system_iterative(
                sampler=None,
                renderer=None,
                task=ref_task,
                mi="mi0",
                pos=[0],
                safe_spec=spec,
                candidate_pool=tuple(range(17)),
                iterative_steps=2,
                residual_guard=True,
                readout_fn=_chained_readout,
            )
            self.assertEqual(info_c["accepted_steps"], 1)
            # x0 + z_chain should equal 0.4 + 0.3 + 0.3 = 1.0 * x_star!
            np.testing.assert_allclose(x0 + z_chain.numpy(), base.x_star, atol=1e-5)
            self.assertLess(evaluate_linear_system_residual(ref_task, x0 + z_chain.numpy()), 1e-4)
        finally:
            ms17.prepare_num_task_datum = orig_prepare

    def test_eval_split_refine_tasks_deterministic(self) -> None:
        t1 = generate_track_a_scaled_and_refine_tasks(num_multislot=2, num_refine=3, seed=109, split="eval")
        t2 = generate_track_a_scaled_and_refine_tasks(num_multislot=2, num_refine=3, seed=109, split="eval")
        self.assertEqual([t.task_id for t in t1], [t.task_id for t in t2])
        for a, b in zip(t1, t2):
            self.assertEqual(a.prompt, b.prompt)
            np.testing.assert_allclose(a.x_star, b.x_star)

    def test_onpolicy_step2_refine_loader_strict_train_only(self) -> None:
        import json
        import tempfile
        from tinker_num.train_prototype import load_onpolicy_linear_refine_tasks

        t_train = _make_spd_task(dim=6, seed=17)
        t_eval = _make_spd_task(dim=6, seed=19)
        t_eval = TrackATask(**{**t_eval.__dict__, "task_id": "test-eval-spd-6"})
        x1 = (0.6 * t_train.x_star + 0.1).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            jp = Path(td) / "onpolicy.jsonl"
            jp.write_text(
                "\n".join(
                    [
                        json.dumps({"base_task_id": t_train.task_id, "x_step1": x1.tolist()}),
                        json.dumps({"base_task_id": t_eval.task_id, "x_step1": x1.tolist()}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            loaded = load_onpolicy_linear_refine_tasks(
                [t_train, t_eval],
                jsonl_path=jp,
                eval_task_ids={t_eval.task_id},
            )
            self.assertEqual(len(loaded), 1)
            self.assertIn("onpolicy-step2", loaded[0].task_id)
            np.testing.assert_allclose(loaded[0].x_init, x1, atol=1e-5)
            np.testing.assert_allclose(loaded[0].x_init + loaded[0].x_star, t_train.x_star, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
