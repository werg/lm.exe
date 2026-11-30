"""Unit tests for `tinker_num` — Differentiable Numerical Computing Prototype (Tracks A, B, C)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from tinker_num.log_odds_head import (
    MAX_DENSE_K,
    LogOddsReadoutSpec,
    extract_multislot_log_odds,
    readout_single_prefill,
)
from tinker_num.track_a_linalg_qp import compute_track_a_loss, generate_track_a_tasks
from tinker_num.track_b_ode_pde import (
    CHEB_MODES,
    compute_track_b_loss,
    eval_cheb_trajectory_torch,
    generate_track_b_tasks,
)
from tinker_num.track_c_vision_graphics import (
    DCT_TOTAL_COEFFS,
    NUM_GAUSSIANS,
    apply_affine_grade_warp_torch,
    compute_track_c_loss,
    decode_dct_coeffs_torch,
    encode_image_to_dct_coeffs,
    generate_track_c_tasks,
    render_2dgs_torch,
)
from tinker_num.eval_compare import evaluate_text_baseline_response, format_comparison_markdown
from tinker_num.rl_optimize import run_local_rl_dry_run
from tinker_num.scalar_token_codec import decode_floats_q10, encode_floats_q10
from tinker_num.tensor_image_codec import (
    decode_image_to_tensor,
    encode_named_tensors_to_sheet,
    encode_tensor_to_image,
    format_tensor_sheet_header,
)
from tinker_num.track_0_calibration import (
    compute_track_0_loss,
    compute_track_0_rl_reward,
    generate_track_0_tasks,
)
from tinker_num.track_d_ml import compute_track_d_loss, compute_track_d_rl_reward, generate_track_d_tasks
from tinker_num.track_e_weight_space import compute_track_e_loss, compute_track_e_rl_reward, generate_track_e_tasks
from tinker_num.track_f_3d import (
    apply_3d_pose_edit_and_render,
    compute_track_f_loss,
    compute_track_f_rl_reward,
    generate_track_f_tasks,
    render_3dgs_multiview_torch,
)
from tinker_num.train_prototype import compute_any_rl_reward, run_local_dry_run


class TestLogOddsHead(unittest.TestCase):
    def test_exact_partition_cancellation_and_multislot_extraction(self) -> None:
        spec = LogOddsReadoutSpec(num_slots=4, floats_per_slot=16, output_dim=61)
        self.assertEqual(spec.k_width, 17)
        self.assertEqual(spec.capacity, 64)
        # Disjoint candidate IDs across slots
        all_ids = [cid for s in range(spec.num_slots) for cid in spec.slot_candidate_ids(s)]
        self.assertEqual(len(all_ids), len(set(all_ids)))

        logits = torch.randn(10, spec.k_width, requires_grad=True)
        # Adding an arbitrary per-row constant C must not change z (exact partition cancellation)
        shift = torch.randn(10, 1) * 100.0
        lp1 = torch.log_softmax(logits, dim=-1)
        lp2 = torch.log_softmax(logits + shift, dim=-1)
        positions = [6, 7, 8, 9]
        z1 = extract_multislot_log_odds(lp1, positions, spec)
        z2 = extract_multislot_log_odds(lp2, positions, spec)
        self.assertEqual(tuple(z1.shape), (61,))
        self.assertLess(float(torch.max(torch.abs(z1 - z2)).item()), 5e-5)

        # Backprop works cleanly
        (z1 ** 2).mean().backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_readout_single_prefill_chunking_and_shared_ids(self) -> None:
        from types import SimpleNamespace
        from tinker import types as ttypes

        class _FakeFuture:
            def __init__(self, tlp: torch.Tensor) -> None:
                self._tlp = tlp

            def result(self) -> SimpleNamespace:
                return SimpleNamespace(target_prompt_logprobs=ttypes.TensorData.from_torch(self._tlp))

        class _FakeClient:
            def __init__(self, expected_fn) -> None:
                self.calls = 0
                self._expected_fn = expected_fn

            def sample(self, prompt, target_prompt_logprobs, **_kw):
                self.calls += 1
                t_ids = target_prompt_logprobs.to_torch()
                distinct = {int(v) for v in t_ids.flatten().tolist() if int(v) >= 0}
                assert len(distinct) <= MAX_DENSE_K, f"exceeded MAX_DENSE_K: {len(distinct)}"
                tlp = torch.zeros(t_ids.shape, dtype=torch.float32)
                for r in range(t_ids.shape[0]):
                    for c in range(t_ids.shape[1]):
                        tid = int(t_ids[r, c].item())
                        if tid >= 0:
                            tlp[r, c] = float(self._expected_fn(r, c, tid))
                return _FakeFuture(tlp)

        mi = ttypes.ModelInput(chunks=[ttypes.EncodedTextChunk(tokens=[1, 2, 3, 4, 5, 6])])
        positions = [2, 3, 4, 5]

        # 1) Disjoint 4-slot spec -> 4 batched calls, each <= 20 distinct IDs, exact values
        spec_disjoint = LogOddsReadoutSpec(num_slots=4, floats_per_slot=16, output_dim=61)
        client_d = _FakeClient(lambda r, c, tid: 0.0 if c == 0 else float(r * 100 + c))
        vec_d = readout_single_prefill(client_d, mi, positions, spec_disjoint)
        self.assertEqual(client_d.calls, 4)
        self.assertEqual(tuple(vec_d.shape), (61,))
        self.assertAlmostEqual(float(vec_d[0].item()), 201.0, places=5)
        self.assertAlmostEqual(float(vec_d[16].item()), 301.0, places=5)
        self.assertAlmostEqual(float(vec_d[60].item()), 513.0, places=5)

        # 2) Shared-ID 4-slot spec -> 1 single prefill call for all 4 slots!
        spec_shared = LogOddsReadoutSpec(
            num_slots=4, floats_per_slot=16, output_dim=61, shared_candidate_ids=True
        )
        client_s = _FakeClient(lambda r, c, tid: 0.0 if c == 0 else float(r * 100 + c))
        vec_s = readout_single_prefill(client_s, mi, positions, spec_shared)
        self.assertEqual(client_s.calls, 1)
        self.assertTrue(torch.allclose(vec_d, vec_s, atol=1e-5))


class TestTrackALinalgQP(unittest.TestCase):
    def test_exact_solutions_and_zero_loss_at_optimum(self) -> None:
        tasks = generate_track_a_tasks(num_tasks=10, seed=7, split="train")
        self.assertEqual(len(tasks), 10)
        kinds = {t.kind for t in tasks}
        self.assertEqual(kinds, {"linear_system", "box_qp"})
        for task in tasks:
            x_star_t = torch.from_numpy(task.x_star).clone().requires_grad_(True)
            loss, m = compute_track_a_loss(x_star_t, task)
            self.assertLess(float(loss.item()), 1e-5, f"Nonzero optimal loss for {task.task_id}: {m}")
            # Perturbed point has positive gradient pointing back toward optimum
            x_pert = (torch.from_numpy(task.x_star) + 0.3).detach().requires_grad_(True)
            loss_p, _ = compute_track_a_loss(x_pert, task)
            loss_p.backward()
            self.assertGreater(float(loss_p.item()), float(loss.item()))
            self.assertTrue(torch.isfinite(x_pert.grad).all())


class TestTrackBOdeChebyshev(unittest.TestCase):
    def test_spectral_accuracy_and_physics_residual(self) -> None:
        tasks = generate_track_b_tasks(num_tasks=6, seed=13, split="train")
        self.assertEqual(len(tasks), 6)
        self.assertEqual(len({t.system_name for t in tasks}), 6)
        for task in tasks:
            self.assertEqual(task.readout_spec.num_slots, 1)
            self.assertEqual(task.readout_spec.effective_dim, 2 * CHEB_MODES)
            c_true = torch.from_numpy(task.cheb_true.ravel()).clone().requires_grad_(True)
            loss, m = compute_track_b_loss(c_true, task)
            # 8-mode Chebyshev projection on real ODEBench trajectories achieves tight relative RMSE
            scale = max(float(np.std(task.u_true)), 1.0)
            self.assertLess(m["traj_rmse"] / scale, 0.15, f"High spectral proj RMSE for {task.system_name}: {m}")
            self.assertLess(m["ic_err"] / scale, 0.35, f"High IC error for {task.system_name}: {m}")
            loss.backward()
            self.assertTrue(torch.isfinite(c_true.grad).all())


class TestTrackCVisionGraphics(unittest.TestCase):
    def test_affine_identity_dct_roundtrip_and_2dgs_grad(self) -> None:
        tasks = generate_track_c_tasks(num_per_subtrack=2, split="train", allow_unit_test_fallback=True)
        self.assertEqual(len(tasks), 6)
        by_sub = {t.subtrack: t for t in tasks}

        # C3: Zero operator is exact identity on input image
        t_grade = by_sub["affine_grade_warp"]
        in_t = torch.from_numpy(t_grade.input_tensor)
        out_id = apply_affine_grade_warp_torch(in_t, torch.zeros(16))
        self.assertLess(float(torch.max(torch.abs(out_id - in_t)).item()), 1e-4)
        # Ground-truth operator recovers target with ~0 pixel L1
        gt_p = torch.from_numpy(t_grade.target_params).clone().requires_grad_(True)
        loss_g, mg = compute_track_c_loss(gt_p, t_grade)
        self.assertLess(mg["pixel_l1"], 1e-5)
        self.assertGreater(mg["ssim"], 0.999)

        # C2: 4-token DCT encode/decode round-trip preserves smooth structure
        t_dct = by_sub["dct_rgb"]
        coeffs = encode_image_to_dct_coeffs(t_dct.target_tensor)
        self.assertEqual(len(coeffs), DCT_TOTAL_COEFFS)
        rec = decode_dct_coeffs_torch(torch.from_numpy(coeffs))
        self.assertEqual(tuple(rec.shape), (3, 64, 64))
        c_t = torch.from_numpy(coeffs).clone().requires_grad_(True)
        loss_d, md = compute_track_c_loss(c_t, t_dct)
        loss_d.backward()
        self.assertTrue(torch.isfinite(c_t.grad).all())
        self.assertGreater(md["ssim"], 0.65)

        # C1: 4-token 2DGS rasterizer produces valid RGB and finite gradients
        t_gs = by_sub["2dgs"]
        p64 = torch.zeros(NUM_GAUSSIANS * 8, requires_grad=True)
        img_gs = render_2dgs_torch(p64)
        self.assertEqual(tuple(img_gs.shape), (3, 64, 64))
        loss_gs, _ = compute_track_c_loss(p64, t_gs)
        loss_gs.backward()
        self.assertTrue(torch.isfinite(p64.grad).all())


class TestTrackDMachineLearning(unittest.TestCase):
    def test_real_dataset_split_and_differentiable_losses_and_rl_rewards(self) -> None:
        tr = generate_track_d_tasks(num_per_subtrack=2, seed=404, split="train")
        ev = generate_track_d_tasks(num_per_subtrack=2, seed=404, split="eval")
        self.assertEqual(len(tr), 8)
        self.assertEqual(len(ev), 8)
        # Strict dataset-level disjointness between train and eval!
        tr_ds = {t.dataset_name for t in tr}
        ev_ds = {t.dataset_name for t in ev}
        self.assertEqual(tr_ds & ev_ds, set(), f"Dataset leakage between train and eval: {tr_ds & ev_ds}")
        for task in tr + ev:
            z = torch.zeros(task.readout_spec.effective_dim, requires_grad=True)
            loss, metrics = compute_track_d_loss(z, task)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(z.grad)
            self.assertTrue(torch.isfinite(z.grad).all())
            rew = compute_track_d_rl_reward(z, task)
            self.assertGreaterEqual(rew, 0.0)
            self.assertLessEqual(rew, 1.0)


class TestTrackEWeightSpaceProgramming(unittest.TestCase):
    def test_large_step_weight_updates_and_visual_feedback(self) -> None:
        tr = generate_track_e_tasks(num_per_subtrack=2, seed=505, split="train")
        ev = generate_track_e_tasks(num_per_subtrack=2, seed=505, split="eval")
        self.assertEqual(len(tr), 8)
        self.assertEqual(len(ev), 8)
        # Visual feedback tasks carry real rendered PIL RGB images
        vis_tasks = [t for t in tr + ev if t.subtrack in ("wsp_visual_feedback_inr", "wsp_visual_boundary_patch")]
        self.assertEqual(len(vis_tasks), 8)
        for t in vis_tasks:
            self.assertIsNotNone(t.input_image)
            self.assertEqual(t.input_image.size, (128, 128))
        for task in tr + ev:
            z = torch.zeros(task.readout_spec.effective_dim, requires_grad=True)
            loss, _ = compute_track_e_loss(z, task)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(z.grad)
            self.assertTrue(torch.isfinite(z.grad).all())
            rew = compute_track_e_rl_reward(z, task)
            self.assertGreaterEqual(rew, 0.0)
            self.assertLessEqual(rew, 1.0)


class TestTrackF3DDifferentiable(unittest.TestCase):
    def test_3dgs_pose_edit_identity_and_sdf_gradients(self) -> None:
        tr = generate_track_f_tasks(num_per_subtrack=2, seed=606, split="train")
        ev = generate_track_f_tasks(num_per_subtrack=2, seed=606, split="eval")
        self.assertEqual(len(tr), 7)
        self.assertEqual(len(ev), 7)
        # Strict real-OSS repo disjointness between train and eval meshes!
        tr_repos = {t.oss_repo for t in tr}
        ev_repos = {t.oss_repo for t in ev}
        self.assertTrue(all(t.oss_repo and t.mesh_slug for t in tr + ev))
        self.assertEqual(tr_repos & ev_repos, set(), f"3D repo leakage: {tr_repos & ev_repos}")
        by_sub = {t.subtrack: t for t in tr}

        # Zero 16-float operator must be exact identity on 3D scene
        t_pose = by_sub["3d_pose_edit"]
        base_t = torch.from_numpy(t_pose.base_3d_params)
        v_base = render_3dgs_multiview_torch(base_t)
        v_id = apply_3d_pose_edit_and_render(base_t, torch.zeros(16))
        self.assertLess(float(torch.max(torch.abs(v_base - v_id)).item()), 1e-5)

        for task in tr + ev:
            self.assertEqual(task.input_image.size, (128, 128))
            z = torch.zeros(task.readout_spec.effective_dim, requires_grad=True)
            loss, _ = compute_track_f_loss(z, task)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(z.grad)
            self.assertTrue(torch.isfinite(z.grad).all())
            rew = compute_track_f_rl_reward(z, task)
            self.assertGreaterEqual(rew, 0.0)
            self.assertLessEqual(rew, 1.0)


class TestScalarTokenCodecAndCalibration(unittest.TestCase):
    def test_q10_linear_and_symlog_roundtrip(self) -> None:
        rng = np.random.default_rng(19)
        vec = rng.uniform(-3.5, 4.2, size=(16,)).astype(np.float32)
        s_lin, meta_lin = encode_floats_q10(vec, name="b", mode="linear")
        rec_lin, _ = decode_floats_q10(s_lin)
        self.assertEqual(rec_lin.shape, (16,))
        self.assertEqual(len(meta_lin["digits"]), 16 * 3)
        self.assertLess(float(np.max(np.abs(rec_lin - vec))) / (4.2 - (-3.5)), 0.002)

        wide = np.array([-100.0, -2.5, -0.05, 0.0, 0.08, 1.2, 42.0, 250.0], dtype=np.float32)
        s_log, _ = encode_floats_q10(wide, name="w", mode="symlog")
        rec_log, _ = decode_floats_q10(s_log)
        self.assertEqual(rec_log.shape, wide.shape)
        self.assertLess(float(np.max(np.abs(rec_log - wide) / (np.abs(wide) + 1.0))), 0.025)

    def test_track_0_calibration_real_data_disjoint_and_gradients(self) -> None:
        tr = generate_track_0_tasks(num_per_subtrack=3, seed=100, split="train")
        ev = generate_track_0_tasks(num_per_subtrack=2, seed=100, split="eval")
        self.assertEqual(len(tr), 9)
        self.assertEqual(len(ev), 6)
        self.assertEqual({t.subtrack for t in tr}, {"calib_visual_readback", "calib_visual_spectral", "calib_q10_decode"})
        tr_ds = {t.source_dataset for t in tr if t.source_dataset}
        ev_ds = {t.source_dataset for t in ev if t.source_dataset}
        self.assertEqual(tr_ds & ev_ds, set(), f"Calibration dataset leakage: {tr_ds & ev_ds}")
        for task in tr + ev:
            if task.subtrack == "calib_q10_decode":
                self.assertIn("q10(v,", task.prompt)
            else:
                self.assertIsNotNone(task.input_image)
                self.assertEqual(task.input_image.size, (128, 128))
            gt = torch.from_numpy(task.target_vec).clone().requires_grad_(True)
            loss_gt, m_gt = compute_track_0_loss(gt, task)
            self.assertLess(float(loss_gt.item()), 1e-6, f"Nonzero optimal loss for {task.task_id}: {m_gt}")
            z0 = torch.zeros(task.readout_spec.effective_dim, requires_grad=True)
            loss0, _ = compute_track_0_loss(z0, task)
            loss0.backward()
            self.assertTrue(torch.isfinite(z0.grad).all())
            rew = compute_track_0_rl_reward(gt, task)
            self.assertGreater(rew, 0.999)


class TestVisualTensorImageCodec(unittest.TestCase):
    def test_divergent_log_and_coarse_fine_roundtrip_and_task_attachment(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.normal(0.0, 2.5, size=(16, 16)).astype(np.float32)

        # divergent_log round-trip accuracy (< 2% of scale)
        img_dl, meta_dl = encode_tensor_to_image(mat, out_size=(128, 128), mode="divergent_log")
        rec_dl = decode_image_to_tensor(img_dl, meta_dl)
        self.assertEqual(rec_dl.shape, mat.shape)
        self.assertLess(float(np.max(np.abs(rec_dl - mat))) / float(meta_dl["scale"]), 0.02)

        # coarse_fine_rgb high-precision round-trip (< 1e-4 of scale!)
        img_cf, meta_cf = encode_tensor_to_image(mat, out_size=(128, 128), mode="coarse_fine_rgb")
        rec_cf = decode_image_to_tensor(img_cf, meta_cf)
        self.assertLess(float(np.max(np.abs(rec_cf - mat))) / float(meta_cf["scale"]), 1e-4)

        # Multi-tensor sheet + header
        sheet, smeta = encode_named_tensors_to_sheet([("A", mat), ("b", mat[:, 0:1])], sheet_size=128)
        self.assertEqual(sheet.size, (128, 128))
        hdr = format_tensor_sheet_header(smeta)
        self.assertIn("A:shape=[16, 16]", hdr)

        # Real Track A, Track D, Track E tasks carry calibrated visual tensor-image inputs
        ta = generate_track_a_tasks(num_tasks=2, split="eval")
        self.assertTrue(all(t.input_image is not None and t.input_image.size == (128, 128) for t in ta))
        td = generate_track_d_tasks(num_per_subtrack=1, split="eval")
        self.assertTrue(any(t.input_image is not None for t in td))
        te = generate_track_e_tasks(num_per_subtrack=1, split="eval")
        self.assertTrue(all(t.input_image is not None and t.input_image.size == (128, 128) for t in te))


class TestEndToEndLocalDryRun(unittest.TestCase):
    def test_all_tracks_converge_locally(self) -> None:
        report = run_local_dry_run({"0", "a", "b", "c", "d", "e", "f"}, steps=40)
        subs = report["subtracks"]
        self.assertGreaterEqual(len(subs), 20)
        for name, stats in subs.items():
            self.assertGreater(
                stats["reduction_ratio"],
                1.2,
                f"Subtrack {name} did not converge in local dry run: {stats}",
            )

    def test_text_baseline_evaluator_and_scoreboard(self) -> None:
        task = generate_track_a_tasks(num_tasks=1, seed=99, split="eval")[0]
        arr_str = "[" + ", ".join(f"{float(v):.6f}" for v in task.x_star) + "]"
        res = evaluate_text_baseline_response(task, f"Solution:\n```json\n{arr_str}\n```", generated_tokens=42)
        self.assertTrue(res["parsed"])
        self.assertLess(res["loss"], 1e-5)
        md = format_comparison_markdown(
            {"track_a/linear_system": {"readout_tokens": 1, "continuous_floats": 4, "loss": 0.01, "rel_residual": 0.05, "max_abs_err": 0.02}},
            {"track_a/linear_system": {"generated_tokens": 42, "loss": 0.01}},
        )
        self.assertIn("42.0x", md)

    def test_continuous_grpo_rl_improves_rewards(self) -> None:
        rep = run_local_rl_dry_run({"a", "d"}, steps=25, group_size=16)
        subs = rep["subtracks"]
        self.assertIn("track_d/ml_logreg", subs)
        self.assertIn("track_a/box_qp", subs)
        improved = sum(1 for s in subs.values() if s["final_reward"] > s["initial_reward"])
        self.assertGreaterEqual(improved, len(subs) - 1, f"RL rewards did not improve cleanly: {subs}")


if __name__ == "__main__":
    unittest.main()
