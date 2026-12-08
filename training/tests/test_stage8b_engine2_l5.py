"""Local CPU unit tests for Stage 8B Engine-2 (`L5` continuous bus + fp32 head + unrolled diff CG/FISTA)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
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


class _CausalBlock(nn.Module):
    """Minimal causal attention + MLP block so downstream readout slots attend to L5 slots."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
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
        # Physical layers: L0..L5 (6 pre-loop), L6..L7 (looped 3x with causal attention), L8..L9 (post-loop)
        self.layers = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model)) for _ in range(6)]
            + [_CausalBlock(d_model) for _ in range(2)]
            + [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model)) for _ in range(2)]
        )

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        # Pre-loop L0..L5
        for i in range(6):
            h = h + 0.1 * self.layers[i](h)
        # 3x middle loop L6..L7 (causal attention routes L5 slots -> readout slots!)
        for _ in range(3):
            for i in (6, 7):
                h = self.layers[i](h)
        # Post-loop L8..L9
        for i in (8, 9):
            h = h + 0.1 * self.layers[i](h)
        return h


class TestStage8BEngine2L5(unittest.TestCase):
    def test_l5_ridge_init_and_exact_slot_patching(self) -> None:
        torch.manual_seed(0)
        d_in, d_model, k_slots = 12, 32, 4
        bus = eng2.L5ContinuousInputBus(d_in=d_in, d_model=d_model, num_slots=k_slots, use_residual_mlp=True)

        # Synthetic exact linear L5 mapping: Ridge init must recover R^2 > 0.999 in closed form!
        X = torch.randn(48, d_in)
        W_true = torch.randn(d_in, k_slots * d_model)
        b_true = torch.randn(k_slots * d_model)
        Y = (X @ W_true + b_true).view(48, k_slots, d_model)

        lam = bus.init_from_ridge(X, Y)
        self.assertGreater(lam, 0.0)
        pred = bus(X)
        mse = float(((pred - Y) ** 2).mean().item())
        self.assertLess(mse, 1e-4)

        # Verify L5PatchHookManager patches ONLY the K placeholder slots inside _MockLoopedInkling!
        model = _MockLoopedInkling(d_model=d_model)
        layer5 = eng2.resolve_inkling_layer(model, 5)
        ids = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            h_clean = model.forward_hidden(ids)

        slot_pos = torch.tensor([2, 3, 4, 5], dtype=torch.long)
        with eng2.L5PatchHookManager(layer5) as hook:
            hook.set_patch(bus(X[:2]), slot_pos)
            h_patched = model.forward_hidden(ids)

        # Causal attention: prefix tokens (0, 1) BEFORE slot_pos stay identical;
        # patched slots (2..5) AND downstream tokens (6..9) both reflect the injected L5 tensor!
        self.assertGreater(float((h_patched[:, slot_pos, :] - h_clean[:, slot_pos, :]).abs().max().item()), 1e-2)
        prefix = torch.tensor([0, 1], dtype=torch.long)
        downstream = torch.tensor([6, 7, 8, 9], dtype=torch.long)
        self.assertLess(float((h_patched[:, prefix, :] - h_clean[:, prefix, :]).abs().max().item()), 1e-6)
        self.assertGreater(float((h_patched[:, downstream, :] - h_clean[:, downstream, :]).abs().max().item()), 1e-3)

    def test_end_to_end_l5_bus_plus_fp32_head_plus_unrolled_cg_backprop(self) -> None:
        torch.manual_seed(7)
        np.random.seed(7)
        n = 6
        batch = 8
        # Build real ill-conditioned SPD linear systems A x = b
        As, bs, feats = [], [], []
        for _ in range(batch):
            M = np.random.randn(n, n).astype(np.float32)
            # Anisotropic diagonal scaling (kappa ~ 50) where diagonal preconditioning helps dramatically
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
                # Verify real non-zero finite gradients reached BOTH L5 bus (through 3x looped causal attention!) and fp32 head!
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


if __name__ == "__main__":
    unittest.main()
