from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch

_TOOL_PATH = Path(__file__).resolve().parents[2] / "tools" / "merge-lora-adapters.py"
_SPEC = importlib.util.spec_from_file_location("merge_lora_adapters", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_extract_residual_2d_exact_when_low_rank():
    torch.manual_seed(0)
    d_out, d_in = 64, 48
    r_gen, r_true = 16, 6

    a_gen = torch.randn(r_gen, d_in)
    b_gen = torch.randn(d_out, r_gen)
    a_true = torch.randn(r_true, d_in) * 0.25
    b_true = torch.randn(d_out, r_true) * 0.25

    # Construct W_spec = W_gen + B_true @ A_true represented in a rank-32 LoRA
    a_spec, b_spec, _ = _MOD.qr_svd_merge_lora_pair(
        a_gen, b_gen, a_true, b_true, w_main=1.0, w_spec=1.0, rank=32
    )

    a_res, b_res, diag = _MOD.qr_svd_extract_residual_lora_pair(
        a_gen, b_gen, a_spec, b_spec, target_rank=8, spectrum_ranks=(4, 8, 16)
    )
    assert a_res.shape == (8, d_in)
    assert b_res.shape == (d_out, 8)
    assert diag["rel_err"] < 1e-4
    assert diag["energy_by_rank"]["8"] >= 0.9999
    assert diag["energy_by_rank"]["4"] <= diag["energy_by_rank"]["8"]

    # Stacked forward equivalence: (B_gen @ A_gen) + (B_res @ A_res) == B_spec @ A_spec
    w_stacked = (b_gen @ a_gen) + (b_res @ a_res)
    w_spec = b_spec @ a_spec
    assert torch.allclose(w_stacked, w_spec, atol=1e-4, rtol=1e-4)


def test_extract_residual_3d_moe_shared_a_and_shared_b():
    torch.manual_seed(7)
    experts, d_out, d_in, r_gen, r_spec = 4, 24, 20, 16, 8

    # Shared-A (w1/w3): A=[1, r, d_in], B=[E, d_out, r]
    a_gen_sa = torch.randn(1, r_gen, d_in)
    b_gen_sa = torch.randn(experts, d_out, r_gen)
    a_delta_sa = torch.randn(1, 4, d_in) * 0.2
    b_delta_sa = torch.randn(experts, d_out, 4) * 0.2
    a_spec_sa, b_spec_sa, _ = _MOD.qr_svd_merge_lora_pair(
        a_gen_sa, b_gen_sa, a_delta_sa, b_delta_sa, rank=24
    )

    # Shared-B (w2): A=[E, r, d_in], B=[1, d_out, r]
    a_gen_sb = torch.randn(experts, r_gen, d_in)
    b_gen_sb = torch.randn(1, d_out, r_gen)
    a_delta_sb = torch.randn(experts, 4, d_in) * 0.2
    b_delta_sb = torch.randn(1, d_out, 4) * 0.2
    a_spec_sb, b_spec_sb, _ = _MOD.qr_svd_merge_lora_pair(
        a_gen_sb, b_gen_sb, a_delta_sb, b_delta_sb, rank=24
    )

    gen_sd = {
        "model.layers.0.mlp.experts.w1.lora_A.weight": a_gen_sa,
        "model.layers.0.mlp.experts.w1.lora_B.weight": b_gen_sa,
        "model.layers.0.mlp.experts.w2.lora_A.weight": a_gen_sb,
        "model.layers.0.mlp.experts.w2.lora_B.weight": b_gen_sb,
    }
    spec_sd = {
        "model.layers.0.mlp.experts.w1.lora_A.weight": a_spec_sa,
        "model.layers.0.mlp.experts.w1.lora_B.weight": b_spec_sa,
        "model.layers.0.mlp.experts.w2.lora_A.weight": a_spec_sb,
        "model.layers.0.mlp.experts.w2.lora_B.weight": b_spec_sb,
    }

    res_sd, report = _MOD.extract_specialist_residual_state_dict(
        gen_sd, spec_sd, target_rank=r_spec, spectrum_ranks=(4, 8, 16)
    )
    assert report["mode"] == "extract_residual"
    assert report["target_rank"] == r_spec
    assert report["mean_svd_rel_err_by_kind"]["mlp"] < 1e-4
    assert res_sd["model.layers.0.mlp.experts.w1.lora_A.weight"].shape == (1, r_spec, d_in)
    assert res_sd["model.layers.0.mlp.experts.w1.lora_B.weight"].shape == (experts, d_out, r_spec)
    assert res_sd["model.layers.0.mlp.experts.w2.lora_A.weight"].shape == (experts, r_spec, d_in)
    assert res_sd["model.layers.0.mlp.experts.w2.lora_B.weight"].shape == (1, d_out, r_spec)

    # Verify per-expert exact additive stacking for both shared-A and shared-B
    for e in range(experts):
        w1_stack = (b_gen_sa[e] @ a_gen_sa[0]) + (
            res_sd["model.layers.0.mlp.experts.w1.lora_B.weight"][e]
            @ res_sd["model.layers.0.mlp.experts.w1.lora_A.weight"][0]
        )
        w1_spec = b_spec_sa[e] @ a_spec_sa[0]
        assert torch.allclose(w1_stack, w1_spec, atol=1e-4, rtol=1e-4)

        w2_stack = (b_gen_sb[0] @ a_gen_sb[e]) + (
            res_sd["model.layers.0.mlp.experts.w2.lora_B.weight"][0]
            @ res_sd["model.layers.0.mlp.experts.w2.lora_A.weight"][e]
        )
        w2_spec = b_spec_sb[0] @ a_spec_sb[e]
        assert torch.allclose(w2_stack, w2_spec, atol=1e-4, rtol=1e-4)
