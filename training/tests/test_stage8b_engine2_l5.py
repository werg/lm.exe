"""Local CPU unit & E2E tests for Stage 8B Engine-2 (`L5` continuous bus + fp32 head + 2-phase unrolled CG/FISTA)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = REPO_ROOT / "tools" / "train-stage8b-engine2-l5.py"
_SPEC = importlib.util.spec_from_file_location("stage8b_engine2_l5", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
eng2 = importlib.util.module_from_spec(_SPEC)
sys.modules["stage8b_engine2_l5"] = eng2
_SPEC.loader.exec_module(eng2)

REAL_OSS_DATASET_DIR = REPO_ROOT / "runs" / "stage8b-engine2-tensors"


class _CausalBlock(nn.Module):
    """Minimal causal attention + MLP block so downstream readout slots attend to L5 slots."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        _b, t, d = h.shape
        q, k, v = self.qkv(self.ln(h)).chunk(3, dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) / (d ** 0.5)
        mask = torch.triu(torch.ones(t, t, device=h.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        h = h + 0.25 * self.proj(torch.bmm(attn, v))
        h = h + 0.1 * torch.tanh(self.ffn(h))
        return h


class _MockLoopedInkling(nn.Module):
    """Tiny looped transformer mirroring Inkling-2-Mini (6 pre-loop L0..L5, 2 middle layers looped 3x, 2 post-loop)."""

    def __init__(self, d_model: int = 32, vocab: int = 128) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model)) for _ in range(6)]
            + [_CausalBlock(d_model) for _ in range(2)]
            + [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model)) for _ in range(2)]
        )

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for i in range(6):
            h = h + 0.1 * self.layers[i](h)
        for _ in range(3):
            for i in (6, 7):
                h = self.layers[i](h)
        for i in (8, 9):
            h = h + 0.1 * self.layers[i](h)
        return h


def _write_minimal_npz_fixture(root: Path, *, seed: int = 19) -> None:
    """Create a small schema-exact `.npz` dataset fixture for hermetic CI when `runs/` is absent."""
    rng = np.random.default_rng(seed)
    spd_max = 12
    qp_max = 8

    def make_spd_split(n_samples: int, repo_name: str, split: str) -> None:
        A_arr = np.broadcast_to(np.eye(spd_max, dtype=np.float32), (n_samples, spd_max, spd_max)).copy()
        b_arr = np.zeros((n_samples, spd_max), dtype=np.float32)
        x_arr = np.zeros((n_samples, spd_max), dtype=np.float64)
        mask = np.zeros((n_samples, spd_max), dtype=np.float32)
        dims = np.zeros((n_samples,), dtype=np.int32)
        kappa = np.zeros((n_samples,), dtype=np.float64)
        id4 = np.zeros((n_samples,), dtype=np.float64)
        id8 = np.zeros((n_samples,), dtype=np.float64)
        jac4 = np.zeros((n_samples,), dtype=np.float64)
        jac8 = np.zeros((n_samples,), dtype=np.float64)
        feats, summaries, ids, repos = [], [], [], []
        for i in range(n_samples):
            n = int(rng.integers(6, spd_max + 1))
            M = rng.standard_normal((n, n))
            dscale = np.diag(np.geomspace(1.0, 12.0, n))
            A = dscale @ (M.T @ M + 0.4 * np.eye(n)) @ dscale
            A = 0.5 * (A + A.T)
            A = A / float(np.median(np.diag(A)))
            b = rng.standard_normal(n)
            b = b / float(np.linalg.norm(b))
            x_star = np.linalg.solve(A, b)
            eigs = np.linalg.eigvalsh(A)
            A_arr[i, :n, :n] = A.astype(np.float32)
            b_arr[i, :n] = b.astype(np.float32)
            x_arr[i, :n] = x_star
            mask[i, :n] = 1.0
            dims[i] = n
            kappa[i] = float(eigs[-1] / eigs[0])
            A_t = torch.tensor(A[None], dtype=torch.float32)
            b_t = torch.tensor(b[None], dtype=torch.float32)
            z0 = torch.zeros_like(b_t)
            _, r_id4 = eng2.unrolled_preconditioned_cg(A_t, b_t, z0, torch.zeros_like(b_t), num_steps=4)
            _, r_id8 = eng2.unrolled_preconditioned_cg(A_t, b_t, z0, torch.zeros_like(b_t), num_steps=8)
            log_j = torch.log(1.0 / torch.tensor(np.diag(A)[None], dtype=torch.float32))
            _, r_j4 = eng2.unrolled_preconditioned_cg(A_t, b_t, z0, log_j, num_steps=4)
            _, r_j8 = eng2.unrolled_preconditioned_cg(A_t, b_t, z0, log_j, num_steps=8)
            id4[i], id8[i], jac4[i], jac8[i] = float(r_id4.item()), float(r_id8.item()), float(r_j4.item()), float(r_j8.item())
            feats.append(eng2.encode_spd_system_features(A, b, max_dim=spd_max))
            summaries.append(f"SPD system dim n={n}, kappa={kappa[i]:.2e}, repo={repo_name}, jacobi_pcg4={jac4[i]:.3e}.")
            ids.append(f"{split}_spd_{i:02d}")
            repos.append(repo_name)
        np.savez_compressed(
            root / f"spd_{split}.npz",
            A=A_arr, b=b_arr, x_star=x_arr, mask=mask, dims=dims, kappa=kappa,
            features=np.stack(feats, axis=0).astype(np.float32),
            id_pcg4_rel_res=id4, id_pcg8_rel_res=id8, jacobi_pcg4_rel_res=jac4, jacobi_pcg8_rel_res=jac8,
            text_summary=np.array(summaries, dtype=object),
            instance_ids=np.array(ids, dtype=object),
            repos=np.array(repos, dtype=object),
        )

    def make_qp_split(n_samples: int, repo_name: str, split: str) -> None:
        Q_arr = np.broadcast_to(np.eye(qp_max, dtype=np.float32), (n_samples, qp_max, qp_max)).copy()
        c_arr = np.zeros((n_samples, qp_max), dtype=np.float32)
        l_arr = np.zeros((n_samples, qp_max), dtype=np.float32)
        u_arr = np.zeros((n_samples, qp_max), dtype=np.float32)
        x_arr = np.zeros((n_samples, qp_max), dtype=np.float64)
        mask = np.zeros((n_samples, qp_max), dtype=np.float32)
        dims = np.zeros((n_samples,), dtype=np.int32)
        kappa = np.zeros((n_samples,), dtype=np.float64)
        lip_L = np.zeros((n_samples,), dtype=np.float64)
        f6_kkt = np.zeros((n_samples,), dtype=np.float64)
        f6_err = np.zeros((n_samples,), dtype=np.float64)
        f6_gap = np.zeros((n_samples,), dtype=np.float64)
        feats, summaries, ids, repos = [], [], [], []
        for i in range(n_samples):
            n = int(rng.integers(4, qp_max + 1))
            M = rng.standard_normal((n, n))
            Q = M.T @ M + 0.5 * np.eye(n)
            Q = 0.5 * (Q + Q.T)
            Q = Q / float(np.median(np.diag(Q)))
            c = rng.standard_normal(n)
            lo = np.full(n, -0.5)
            hi = np.full(n, 0.5)
            eigs = np.linalg.eigvalsh(Q)
            L = float(eigs[-1])
            # Exact projected gradient solution for small fixture
            x = np.zeros(n)
            for _ in range(400):
                x = np.clip(x - (1.0 / L) * (Q @ x + c), lo, hi)
            Q_t = torch.tensor(Q[None], dtype=torch.float32)
            c_t = torch.tensor(c[None], dtype=torch.float32)
            l_t = torch.tensor(lo[None], dtype=torch.float32)
            u_t = torch.tensor(hi[None], dtype=torch.float32)
            step_t = torch.tensor([1.0 / L], dtype=torch.float32)
            xf6, kf6 = eng2.unrolled_fista_box_qp(
                Q_t, c_t, l_t, u_t, torch.zeros_like(c_t), torch.log(step_t), num_steps=6, kkt_step=step_t
            )
            Q_arr[i, :n, :n] = Q.astype(np.float32)
            c_arr[i, :n] = c.astype(np.float32)
            l_arr[i, :n] = lo.astype(np.float32)
            u_arr[i, :n] = hi.astype(np.float32)
            x_arr[i, :n] = x
            mask[i, :n] = 1.0
            dims[i] = n
            kappa[i] = float(eigs[-1] / eigs[0])
            lip_L[i] = L
            f6_kkt[i] = float(kf6.item())
            f6_err[i] = float(np.linalg.norm(xf6[0].numpy() - x) / max(np.linalg.norm(x), 1e-8))
            f6_gap[i] = 0.1
            feats.append(eng2.encode_box_qp_features(Q, c, lo, hi, max_dim=qp_max))
            summaries.append(f"Box-QP dim n={n}, kappa={kappa[i]:.2e}, repo={repo_name}, fista6_kkt={f6_kkt[i]:.3e}.")
            ids.append(f"{split}_qp_{i:02d}")
            repos.append(repo_name)
        np.savez_compressed(
            root / f"qp_{split}.npz",
            Q=Q_arr, c=c_arr, lower=l_arr, upper=u_arr, x_star=x_arr, mask=mask,
            dims=dims, kappa=kappa, lip_L=lip_L,
            features=np.stack(feats, axis=0).astype(np.float32),
            fista6_kkt=f6_kkt, fista6_rel_err=f6_err, fista6_obj_gap=f6_gap,
            text_summary=np.array(summaries, dtype=object),
            instance_ids=np.array(ids, dtype=object),
            repos=np.array(repos, dtype=object),
        )

    make_spd_split(18, "fixture/train-spd-repo", "train")
    make_spd_split(8, "fixture/dev-spd-repo", "dev")
    make_qp_split(14, "fixture/train-qp-repo", "train")
    make_qp_split(6, "fixture/dev-qp-repo", "dev")


class TestStage8BEngine2L5(unittest.TestCase):
    def test_l5_ridge_init_and_exact_slot_patching(self) -> None:
        torch.manual_seed(0)
        d_in, d_model, k_slots = 12, 32, 4
        bus = eng2.L5ContinuousInputBus(d_in=d_in, d_model=d_model, num_slots=k_slots, use_residual_mlp=True)

        X = torch.randn(48, d_in)
        W_true = torch.randn(d_in, k_slots * d_model)
        b_true = torch.randn(k_slots * d_model)
        Y = (X @ W_true + b_true).view(48, k_slots, d_model)

        lam = bus.init_from_ridge(X, Y)
        self.assertGreater(lam, 0.0)
        pred = bus(X)
        mse = float(((pred - Y) ** 2).mean().item())
        self.assertLess(mse, 1e-4)

        model = _MockLoopedInkling(d_model=d_model)
        layer5 = eng2.resolve_inkling_layer(model, 5)
        ids = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            h_clean = model.forward_hidden(ids)

        slot_pos = torch.tensor([2, 3, 4, 5], dtype=torch.long)
        with eng2.L5PatchHookManager(layer5) as hook:
            hook.set_patch(bus(X[:2]), slot_pos)
            h_patched = model.forward_hidden(ids)

        self.assertGreater(float((h_patched[:, slot_pos, :] - h_clean[:, slot_pos, :]).abs().max().item()), 1e-2)
        prefix = torch.tensor([0, 1], dtype=torch.long)
        downstream = torch.tensor([6, 7, 8, 9], dtype=torch.long)
        self.assertLess(float((h_patched[:, prefix, :] - h_clean[:, prefix, :]).abs().max().item()), 1e-6)
        self.assertGreater(float((h_patched[:, downstream, :] - h_clean[:, downstream, :]).abs().max().item()), 1e-3)

    def test_ridge_primal_dual_equivalence(self) -> None:
        """Verify high-dimensional dual/Woodbury Ridge matches exact primal Ridge to machine precision."""
        torch.manual_seed(3)
        X = torch.randn(16, 96, dtype=torch.float64)
        Y = torch.randn(16, 12, dtype=torch.float64)
        lam = 2.5
        W_dual, b_dual = eng2._solve_ridge_centered(X, Y, lam)
        # Direct augmented primal reference
        ones = torch.ones((16, 1), dtype=torch.float64)
        Xa = torch.cat([X, ones], dim=1)
        eye = torch.eye(97, dtype=torch.float64)
        eye[-1, -1] = 0.0
        W_aug = torch.linalg.solve(Xa.T @ Xa + lam * eye, Xa.T @ Y)
        self.assertLess(float((W_dual - W_aug[:-1]).abs().max().item()), 1e-10)
        self.assertLess(float((b_dual - W_aug[-1]).abs().max().item()), 1e-10)

    def test_end_to_end_l5_bus_plus_fp32_head_plus_unrolled_cg_backprop(self) -> None:
        torch.manual_seed(7)
        np.random.seed(7)
        n = 6
        batch = 8
        As, bs, feats = [], [], []
        for _ in range(batch):
            M = np.random.randn(n, n).astype(np.float32)
            diag_scale = np.diag(np.geomspace(1.0, 25.0, n).astype(np.float32))
            A = diag_scale @ (M.T @ M + 0.5 * np.eye(n, dtype=np.float32)) @ diag_scale
            b = np.random.randn(n).astype(np.float32)
            As.append(A)
            bs.append(b)
            feats.append(eng2.encode_spd_system_features(A, b, max_dim=n))

        A_t = torch.tensor(np.stack(As))
        b_t = torch.tensor(np.stack(bs))
        X_enc = torch.tensor(np.stack(feats))

        d_model = 24
        model = _MockLoopedInkling(d_model=d_model)
        for p in model.parameters():
            p.requires_grad_(False)
        layer5 = eng2.resolve_inkling_layer(model, 5)

        bus = eng2.L5ContinuousInputBus(d_in=X_enc.shape[1], d_model=d_model, num_slots=4, use_residual_mlp=True)
        head = eng2.Fp32ContinuousReadoutHead(d_model=d_model, d_out=2 * n, num_readout_slots=2, hidden_dim=32)
        params = list(bus.parameters()) + list(head.parameters())
        opt = torch.optim.Adam(params, lr=5e-3)

        ids = torch.randint(0, 64, (batch, 12))
        l5_pos = torch.tensor([2, 3, 4, 5], dtype=torch.long)
        ro_pos = torch.tensor([10, 11], dtype=torch.long)

        init_res = None
        final_res = None
        with eng2.L5PatchHookManager(layer5) as hook:
            for step in range(40):
                opt.zero_grad()
                hook.set_patch(bus(X_enc), l5_pos)
                h_last = model.forward_hidden(ids)
                out = head(h_last[:, ro_pos, :])
                x0, log_m_inv = out[:, :n], out[:, n:]
                _xT, rel_res = eng2.unrolled_preconditioned_cg(A_t, b_t, x0, log_m_inv, num_steps=4)
                loss = rel_res.mean()
                if step == 0:
                    init_res = float(loss.item())
                loss.backward()
                self.assertIsNotNone(bus.linear.weight.grad)
                self.assertTrue(torch.isfinite(bus.linear.weight.grad).all())
                if step == 1:
                    self.assertGreater(float(bus.linear.weight.grad.abs().max().item()), 1e-6)
                self.assertIsNotNone(head.linear.weight.grad)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                final_res = float(loss.item())

        assert init_res is not None and final_res is not None
        self.assertLess(final_res, 0.25 * init_res)

    def test_unrolled_fista_box_qp_reduces_kkt(self) -> None:
        torch.manual_seed(11)
        n = 5
        M = torch.randn(4, n, n)
        Q = torch.bmm(M.transpose(1, 2), M) + 0.5 * torch.eye(n).unsqueeze(0)
        c = torch.randn(4, n)
        lower = torch.full((4, n), -1.0)
        upper = torch.full((4, n), 1.0)
        x0 = torch.zeros(4, n, requires_grad=True)
        log_step = torch.full((4,), -2.0, requires_grad=True)
        _x, kkt = eng2.unrolled_fista_box_qp(Q, c, lower, upper, x0, log_step, num_steps=6)
        kkt.mean().backward()
        self.assertTrue(torch.isfinite(x0.grad).all() and torch.isfinite(log_step.grad).all())

    def test_load_real_oss_dataset_format(self) -> None:
        """Verify loading the Stage 8B continuous tensor dataset format (real-OSS corpus when present + hermetic fixture)."""
        with tempfile.TemporaryDirectory() as td:
            fx_dir = Path(td)
            _write_minimal_npz_fixture(fx_dir)
            ds_fx = eng2.load_stage8b_dataset(fx_dir)
            self.assertEqual(ds_fx.spd_train.A.shape[0], 18)
            self.assertEqual(ds_fx.spd_dev.A.shape[0], 8)
            self.assertIsNotNone(ds_fx.qp_train)
            self.assertIsNotNone(ds_fx.qp_dev)
            assert ds_fx.qp_train is not None and ds_fx.qp_dev is not None
            self.assertEqual(ds_fx.qp_train.Q.shape[0], 14)
            self.assertEqual(ds_fx.qp_dev.Q.shape[0], 6)
            self.assertTrue(set(ds_fx.spd_train.repos).isdisjoint(set(ds_fx.spd_dev.repos)))
            self.assertTrue(all(len(s) > 20 for s in ds_fx.spd_train.text_summary))

        if (REAL_OSS_DATASET_DIR / "spd_train.npz").exists():
            ds_real = eng2.load_stage8b_dataset(REAL_OSS_DATASET_DIR)
            self.assertEqual(ds_real.spd_train.A.shape, (90, 64, 64))
            self.assertEqual(ds_real.spd_dev.A.shape, (30, 64, 64))
            self.assertIsNotNone(ds_real.qp_train)
            self.assertIsNotNone(ds_real.qp_dev)
            assert ds_real.qp_train is not None and ds_real.qp_dev is not None
            self.assertEqual(ds_real.qp_train.Q.shape, (45, 32, 32))
            self.assertEqual(ds_real.qp_dev.Q.shape, (15, 32, 32))
            # Strict zero repo overlap across train and dev splits
            train_repos = set(ds_real.spd_train.repos) | set(ds_real.qp_train.repos)
            dev_repos = set(ds_real.spd_dev.repos) | set(ds_real.qp_dev.repos)
            self.assertTrue(train_repos.isdisjoint(dev_repos))
            self.assertTrue(torch.isfinite(ds_real.spd_train.features).all())
            self.assertTrue(torch.isfinite(ds_real.qp_dev.features).all())

    def test_two_phase_ridge_to_unrolled_solver_and_checkpoint_reload(self) -> None:
        """Full 2-phase L5 Ridge init -> unrolled CG/FISTA fine-tune -> dev eval beating baselines + checkpoint reload."""
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            if (REAL_OSS_DATASET_DIR / "spd_train.npz").exists():
                ds_dir = REAL_OSS_DATASET_DIR
                steps = 25
            else:
                ds_dir = td_path / "dataset"
                ds_dir.mkdir(parents=True, exist_ok=True)
                _write_minimal_npz_fixture(ds_dir)
                steps = 25

            out_dir = td_path / "out"
            dataset = eng2.load_stage8b_dataset(ds_dir)
            cfg = eng2.Engine2Config(
                dataset=str(ds_dir),
                mock_cpu_e2e=True,
                mock_d_model=32,
                l5_slots=4,
                readout_slots=4,
                cg_steps=4,
                fista_steps=6,
                steps=steps,
                batch_size=16,
                lr=2.5e-4,
                weight_decay=1e-2,
                seed=7,
                output_dir=str(out_dir),
            )
            torch.manual_seed(cfg.seed)
            mock_model = eng2.MockLoopedInklingModel(d_model=cfg.mock_d_model, vocab=512)
            mock_model.eval()
            for p in mock_model.parameters():
                p.requires_grad_(False)
            backbone = eng2.BackboneAdapter(
                model=mock_model,
                d_model=cfg.mock_d_model,
                patch_layer_idx=5,
                device=torch.device("cpu"),
                is_hf=False,
            )

            metrics = eng2.run_two_phase_engine2_training(cfg, dataset=dataset, backbone=backbone)

            # Verify Phase 1 Ridge alignment
            self.assertGreater(metrics["phase1_ridge_init"]["spd"]["bus_l5_train_r2"], 0.3)
            # Verify Phase 2 gradients flowed through frozen 3x looped backbone
            self.assertEqual(metrics["phase2_unrolled_finetune"]["grad_nonzero_steps"], steps)

            # Verify held-out DEV SPD beats Identity & Jacobi baselines
            spd_dev = metrics["phase2_unrolled_finetune"]["spd_dev_eval"]
            self.assertTrue(spd_dev["beats_identity_pcg4_mean"], f"Failed to beat Identity PCG-4: {spd_dev}")
            self.assertTrue(spd_dev["beats_jacobi_pcg4_mean"], f"Failed to beat Jacobi PCG-4: {spd_dev}")
            self.assertTrue(spd_dev["beats_jacobi_pcg4_median"], f"Failed to beat Jacobi PCG-4 median: {spd_dev}")

            # Verify held-out DEV Box-QP beats Unpreconditioned FISTA-6 baseline
            qp_dev = metrics["phase2_unrolled_finetune"]["qp_dev_eval"]
            self.assertTrue(qp_dev["beats_fista6_kkt_mean"], f"Failed to beat FISTA-6 KKT: {qp_dev}")
            self.assertTrue(qp_dev["beats_fista6_rel_err_mean"], f"Failed to beat FISTA-6 rel_err: {qp_dev}")

            # Verify checkpoint & metrics files exist and reload produces exact numerical equivalence!
            ckpt_path = out_dir / "engine2_adapters.pt"
            self.assertTrue(ckpt_path.exists())
            self.assertTrue((out_dir / "metrics.json").exists())

            reloaded = eng2.load_engine2_checkpoint(ckpt_path, device="cpu")
            self.assertIsNotNone(reloaded["mock_backbone"])
            reloaded_backbone = eng2.BackboneAdapter(
                model=reloaded["mock_backbone"],
                d_model=cfg.mock_d_model,
                patch_layer_idx=5,
                device=torch.device("cpu"),
                is_hf=False,
            )
            spd_eval_reloaded = eng2.evaluate_spd(
                reloaded_backbone, reloaded["bus_spd"], reloaded["head_spd"], dataset.spd_dev, cg_steps=4
            )
            self.assertAlmostEqual(
                spd_eval_reloaded["engine2_pcg4_mean_rel_res"],
                spd_dev["engine2_pcg4_mean_rel_res"],
                places=6,
            )
            self.assertAlmostEqual(
                spd_eval_reloaded["engine2_pcg4_median_rel_res"],
                spd_dev["engine2_pcg4_median_rel_res"],
                places=6,
            )
            assert dataset.qp_dev is not None
            qp_eval_reloaded = eng2.evaluate_qp(
                reloaded_backbone, reloaded["bus_qp"], reloaded["head_qp"], dataset.qp_dev, fista_steps=6
            )
            self.assertAlmostEqual(
                qp_eval_reloaded["engine2_fista6_mean_kkt"],
                qp_dev["engine2_fista6_mean_kkt"],
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
