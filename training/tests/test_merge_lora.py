"""Unit tests for Selective Rank-Exact LoRA Merging (`tools/merge-lora-adapters.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import torch

_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "merge-lora-adapters.py"
_SPEC = importlib.util.spec_from_file_location("merge_lora_adapters", _TOOL_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["merge_lora_adapters"] = _MOD
_SPEC.loader.exec_module(_MOD)


class TestMergeLoraAdapters(unittest.TestCase):
    def test_qr_svd_exact_when_rank_fits_and_optimal_on_truncation(self) -> None:
        torch.manual_seed(7)
        d_out, d_in, r = 64, 48, 8
        A1 = torch.randn(r, d_in)
        B1 = torch.randn(d_out, r)
        A2 = torch.randn(r, d_in)
        B2 = torch.randn(d_out, r)

        # Full rank 2r -> exact reconstruction (< 1e-5)
        Am_full, Bm_full, diag_full = _MOD.qr_svd_merge_lora_pair(A1, B1, A2, B2, w_main=1.0, w_spec=0.5, rank=2 * r)
        ref = B1 @ A1 + 0.5 * (B2 @ A2)
        err_full = (Bm_full @ Am_full - ref).norm().item() / ref.norm().item()
        self.assertLess(err_full, 1e-5)
        self.assertLess(diag_full["rel_err"], 1e-5)

        # Truncated rank r -> matches exact dense SVD optimum!
        Am_r, Bm_r, _ = _MOD.qr_svd_merge_lora_pair(A1, B1, A2, B2, w_main=1.0, w_spec=0.5, rank=r)
        U, S, Vh = torch.linalg.svd(ref, full_matrices=False)
        opt_r = (U[:, :r] * S[:r]) @ Vh[:r, :]
        diff_vs_opt = (Bm_r @ Am_r - opt_r).norm().item() / opt_r.norm().item()
        self.assertLess(diff_vs_opt, 1e-4)

    def test_unused_unembed_graft_preserves_normal_vocab_and_grafts_exact_rows(self) -> None:
        torch.manual_seed(11)
        d_vocab, d_in, r = 256, 64, 16
        graft_ids = tuple(range(230, 240))  # 10 disjoint `<|unused_*|>` rows
        normal_ids = [i for i in range(d_vocab) if i not in graft_ids]

        # Realistic low-effective-rank main unembed + specialist unembed
        A1 = torch.randn(r, d_in) * 0.1
        B1 = torch.randn(d_vocab, r) * 0.1
        # Make main effective rank 6 so rank 16 easily holds both main + 10 grafted rows!
        B1[:, 6:] = 0.0
        A2 = torch.randn(r, d_in) * 0.5
        B2 = torch.randn(d_vocab, r) * 0.5

        main_sd = {
            "base_model.model.lm_head.lora_A.weight": A1,
            "base_model.model.lm_head.lora_B.weight": B1,
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, d_in),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(d_in, r),
        }
        spec_sd = {
            "base_model.model.lm_head.lora_A.weight": A2,
            "base_model.model.lm_head.lora_B.weight": B2,
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(r, d_in),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.randn(d_in, r),
        }
        cfg = _MOD.MergeConfig(
            main_weight=1.0,
            alpha_attn=0.0,
            alpha_mlp=0.0,
            alpha_unembed=1.0,
            graft_unused_unembed=True,
            graft_row_boost=8.0,
            graft_row_ids=graft_ids,
        )
        merged, report = _MOD.merge_lora_state_dicts(main_sd, spec_sd, cfg)
        W_merged = merged["base_model.model.lm_head.lora_B.weight"] @ merged["base_model.model.lm_head.lora_A.weight"]
        W_main = B1 @ A1
        W_spec = B2 @ A2

        # Normal vocab rows match main with < 1e-4 relative error!
        norm_err = (W_merged[normal_ids] - W_main[normal_ids]).norm().item() / W_main[normal_ids].norm().item()
        self.assertLess(norm_err, 1e-4)
        # Grafted unused rows match specialist with < 1e-4 relative error!
        graft_err = (W_merged[list(graft_ids)] - W_spec[list(graft_ids)]).norm().item() / W_spec[list(graft_ids)].norm().item()
        self.assertLess(graft_err, 1e-4)
        self.assertLess(report["graft_rel_err"], 1e-4)
        # Attention untouched when alpha_attn=0.0
        self.assertTrue(
            torch.equal(
                merged["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"],
                main_sd["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"],
            )
        )


if __name__ == "__main__":
    unittest.main()
