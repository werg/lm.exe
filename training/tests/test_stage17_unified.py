"""Unit tests for Stage 17 Unified Multimodal + Differentiable Numerical Integration."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import torch

from tinker_num.autonomous_protocol import (
    AutonomousNumController,
    NumToolObservation,
    build_autonomous_sft_messages,
    format_num_readout_trigger,
    parse_num_readout_trigger,
)
from tinker_num.log_odds_head import (
    DEFAULT_BASE_TOKEN_ID,
    SAFE_UNUSED_SPECIAL_IDS,
    LogOddsReadoutSpec,
)
from tinker_num.track_a_linalg_qp import compute_track_a_loss, generate_track_a_scaled_and_refine_tasks
from tinker_num.track_f_3d import GAUSS_3D_HD_PARAMS, compute_track_f_loss, generate_track_f_tasks
from tinker_js.multimodal_stage17 import (
    Stage17MixConfig,
    dispatch_unified_verifier,
    hydrate_multimodal_messages,
    run_stage17_unified_sft,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestSafeVocabAndAutonomousProtocol(unittest.TestCase):
    def test_safe_tail_vocab_and_unused_markers(self) -> None:
        self.assertGreaterEqual(DEFAULT_BASE_TOKEN_ID, 190000)
        spec = LogOddsReadoutSpec(num_slots=20, floats_per_slot=16, output_dim=320)
        markers = spec.slot_marker_ids()
        self.assertEqual(len(markers), 20)
        self.assertEqual(len(set(markers)), 20)
        self.assertTrue(all(m in SAFE_UNUSED_SPECIAL_IDS for m in markers))
        all_cands = {cid for s in range(20) for cid in spec.slot_candidate_ids(s)}
        self.assertEqual(len(all_cands), 20 * 17)
        self.assertEqual(all_cands & set(markers), set())

    def test_autonomous_trigger_parse_and_controller_dispatch(self) -> None:
        tag = format_num_readout_trigger("track_a_linear_system", dim=32)
        self.assertEqual(tag, '<|num_readout kind="track_a_linear_system" dim="32" slots="2"|>')
        trig = parse_num_readout_trigger(f"Let's solve this via continuous readout:\n{tag}\n")
        self.assertIsNotNone(trig)
        assert trig is not None
        self.assertEqual(trig.kind, "track_a_linear_system")
        self.assertEqual(trig.dim, 32)
        self.assertEqual(trig.slots, 2)

        ctrl = AutonomousNumController()
        ctrl.register(
            "track_a_linear_system",
            lambda z, t: NumToolObservation(ok=True, summary={"norm": round(float(z.norm().item()), 4), "dim": t.dim}),
        )
        hit, parsed, vec, obs = ctrl.step_from_generated_text(
            messages=[{"role": "user", "content": "Solve Ax=b"}],
            generated_text=f"Computing solution: {tag}",
            mock_vector_fn=lambda t: torch.ones(t.dim),
        )
        self.assertTrue(hit)
        self.assertIsNotNone(parsed)
        self.assertEqual(tuple(vec.shape), (32,))
        self.assertIsNotNone(obs)
        assert obs is not None
        self.assertTrue(obs.ok)
        self.assertAlmostEqual(obs.summary["norm"], float(32 ** 0.5), places=3)

        msgs = build_autonomous_sft_messages(
            user_prompt="Solve 32x32 SPD system",
            thinking_trace="Use 2-slot continuous readout.",
            kind="track_a_linear_system",
            dim=32,
        )
        self.assertEqual(len(msgs), 2)
        self.assertIn(tag, msgs[1]["content"][1]["text"])


class TestScaledNumericalTracks(unittest.TestCase):
    def test_track_a_multislot_and_iterative_refinement(self) -> None:
        tr = generate_track_a_scaled_and_refine_tasks(num_multislot=3, num_refine=3, seed=109, split="train")
        ev = generate_track_a_scaled_and_refine_tasks(num_multislot=2, num_refine=2, seed=109, split="eval")
        self.assertEqual(len(tr), 6)
        self.assertEqual(len(ev), 4)
        # Strict dataset disjointness!
        tr_ds = {t.source_dataset for t in tr}
        ev_ds = {t.source_dataset for t in ev}
        self.assertEqual(tr_ds & ev_ds, set(), f"Dataset leakage: {tr_ds & ev_ds}")
        # Multi-slot tasks have dim >= 24 (2-3 slots); refine tasks carry x_init!
        self.assertTrue(any(t.dim >= 24 and t.readout_spec.num_slots >= 2 for t in tr))
        self.assertTrue(any(t.x_init is not None for t in tr))
        for task in tr + ev:
            gt = torch.from_numpy(task.x_star).clone().requires_grad_(True)
            loss, _ = compute_track_a_loss(gt, task)
            self.assertLess(float(loss.item()), 1e-4)
            z0 = torch.zeros(task.dim, requires_grad=True)
            l0, _ = compute_track_a_loss(z0, task)
            l0.backward()
            self.assertTrue(torch.isfinite(z0.grad).all())

    def test_track_f_3dgs_hd_32_gaussians_on_real_meshes(self) -> None:
        tasks = generate_track_f_tasks(num_per_subtrack=2, seed=606, split="eval", include_hd=True)
        hd = [t for t in tasks if t.subtrack == "3dgs_hd"]
        self.assertGreaterEqual(len(hd), 1)
        t0 = hd[0]
        self.assertEqual(t0.readout_spec.num_slots, 20)
        self.assertEqual(t0.readout_spec.effective_dim, GAUSS_3D_HD_PARAMS)
        z = torch.zeros(GAUSS_3D_HD_PARAMS, requires_grad=True)
        loss, m = compute_track_f_loss(z, t0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertIn("mv_ssim", m)


class TestStage17UnifiedDryRun(unittest.TestCase):
    def test_stage17_multimodal_hydration_and_dry_run(self) -> None:
        cfg_path = _REPO_ROOT / "training" / "configs" / "inkling-v15-stage17-unified.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = Stage17MixConfig(
            model=raw["model"],
            sft_sources=tuple(raw["sft_sources"]),
        )
        rep = run_stage17_unified_sft(cfg, dry_run=True)
        self.assertEqual(rep["mode"], "dry_run")
        self.assertGreater(rep["sft_pool_size"], 400)
        self.assertGreater(rep["sft_checked"], 0)
        self.assertLessEqual(rep["max_sft_len"], 65536)
        self.assertGreater(rep["num_checked"], 0)
        self.assertGreaterEqual(rep["candidate_pool_size"], 24 * 17)
        self.assertGreater(rep["candidate_pool_min_id"], 180000)


if __name__ == "__main__":
    unittest.main()
