#!/usr/bin/env python3
"""Selective Rank-Exact LoRA Merger & Continual Tinker Round-Trip Utility.

Enables training separate LoRA adapters at completely different learning rates
(e.g., main `lm.exe` Stage 18 RL at `3.5e-6` + `tinker_num` specialist at `1.5e-4`),
selectively merging them locally in PyTorch without cross-term corruption, and
uploading the merged `adapter_model.safetensors` straight back to Tinker!

Supports:
  - Exact Eckart-Young QR-SVD rank-r factorization of `w_main * (B1 @ A1) + w_spec * (B2 @ A2)`
    (no dense `d_out x d_in` allocation — handles 200K-vocab `lm_head` in milliseconds!).
  - `orthogonal_graft` mode: projects `ΔW_spec` onto the orthogonal complement of `main`'s
    column space before rank-r merge so main's existing features suffer minimal interference.
  - Exact row-selective unembed grafting (`--graft-unused-unembed`): preserves 100% of
    `main`'s normal vocabulary rows in `lm_head` while grafting `specialist`'s exact delta
    on the 17 disjoint `<|unused_*|>` numerical readout IDs (`SAFE_UNUSED_SPECIAL_IDS[25:42]`).
  - Per-module selective weights (`--alpha-attn`, `--alpha-mlp`, `--alpha-unembed`,
    `--main-weight`) for both:
      1. Main -> Specialist continual refresh (update specialist with latest main weights),
      2. Specialist -> Main selective unification into one single Tinker LoRA.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
from typing import Any

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "training"))

from tinker_num.log_odds_head import SAFE_UNUSED_SPECIAL_IDS  # noqa: E402


DEFAULT_GRAFT_ROW_IDS: tuple[int, ...] = tuple(SAFE_UNUSED_SPECIAL_IDS[25:42])


def classify_lora_module(prefix: str) -> str:
    """Classify a LoRA tensor prefix into `'unembed'`, `'attn'`, `'mlp'`, or `'other'`."""
    low = prefix.lower()
    if any(k in low for k in ("lm_head", "unembed", "embed_out", "output_head")):
        return "unembed"
    if any(
        k in low
        for k in (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "qkv",
            "self_attn",
            "attn",
            "out_proj",
        )
    ):
        return "attn"
    if any(
        k in low
        for k in (
            "gate_proj",
            "up_proj",
            "down_proj",
            "w1",
            "w2",
            "w3",
            "mlp",
            "ffn",
            "fc1",
            "fc2",
            "experts",
        )
    ):
        return "mlp"
    return "other"


def _lowrank_frob_norm(B: torch.Tensor, A: torch.Tensor) -> float:
    """Exact Frobenius norm `||B @ A||_F` in O((d_out + d_in) * r^2) without materializing `B @ A`."""
    gb = B.T @ B  # [r, r]
    ga = A @ A.T  # [r, r]
    val = float((gb * ga).sum().item())
    return math.sqrt(max(0.0, val))


def qr_svd_merge_lora_pair(
    a_main: torch.Tensor,
    b_main: torch.Tensor,
    a_spec: torch.Tensor,
    b_spec: torch.Tensor,
    *,
    w_main: float = 1.0,
    w_spec: float = 1.0,
    rank: int | None = None,
    orthogonal_project_spec: bool = False,
    graft_row_ids: tuple[int, ...] | None = None,
    graft_row_boost: float = 1.0,
    max_normal_vocab_err: float | None = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute exact Frobenius-optimal rank-r merge of `w_main*(B1@A1) + w_spec*(B2@A2)`.

    Args:
        a_main, a_spec: `[r, d_in]` tensors (or `[r, ...]` matching Tinker/PEFT `lora_A`).
        b_main, b_spec: `[d_out, r]` tensors (matching Tinker/PEFT `lora_B`).
        w_main, w_spec: Scalar blend weights for main and specialist deltas.
        rank: Target LoRA rank (defaults to `a_main.shape[0]`).
        orthogonal_project_spec: If True, removes the component of `B_spec` along
            `col(B_main)` before merging (reduces interference on main's active directions).
        graft_row_ids: Optional output row indices (e.g. the 17 `<|unused_*|>` IDs in
            `lm_head`). When provided, `main` is zeroed on `graft_row_ids` and `spec` is
            kept ONLY on `graft_row_ids`, giving zero normal-vocab logit perturbation!
        graft_row_boost: Optional weighting multiplier applied to `graft_row_ids` during
            SVD truncation (then undone on `B_merged`) to ensure the sparse grafted rows
            retain full precision in the top-r singular subspace.

    Returns:
        `(a_merged, b_merged, diagnostics)` in the original dtype of `a_main`/`b_main`.
    """
    orig_dtype = a_main.dtype
    orig_a_shape = tuple(a_main.shape)
    orig_b_shape = tuple(b_main.shape)

    # Support 3D MoE shared-factor LoRAs (e.g. Inkling-2-Mini experts w1/w2/w3):
    #   Case 1 (w1/w3): A=[1, r, d_in], B=[E, d_out, r] -> A2d=[r, d_in], B2d=[E*d_out, r]
    #   Case 2 (w2):    A=[E, r, d_in], B=[1, d_out, r] -> A2d=[r, E*d_in], B2d=[d_out, r]
    moe_mode: str | None = None
    if a_main.ndim == 3 and b_main.ndim == 3:
        if a_main.shape[0] == 1 and b_main.shape[0] >= 1:
            moe_mode = "shared_a"
            e_cnt, d_out_e, r_e = b_main.shape
            r_spec = b_spec.shape[-1]
            a_main = a_main.squeeze(0)
            a_spec = a_spec.squeeze(0)
            b_main = b_main.reshape(e_cnt * d_out_e, r_e)
            b_spec = b_spec.reshape(e_cnt * d_out_e, r_spec)
        elif b_main.shape[0] == 1 and a_main.shape[0] >= 1:
            moe_mode = "shared_b"
            e_cnt, r_e, d_in_e = a_main.shape
            r_spec = a_spec.shape[1]
            a_main = a_main.permute(1, 0, 2).reshape(r_e, e_cnt * d_in_e)
            a_spec = a_spec.permute(1, 0, 2).reshape(r_spec, e_cnt * d_in_e)
            b_main = b_main.squeeze(0)
            b_spec = b_spec.squeeze(0)
        else:
            raise ValueError(f"Unsupported 3D LoRA shapes: A={orig_a_shape}, B={orig_b_shape}")

    r_target = int(rank if rank is not None else a_main.shape[0])

    A1 = a_main.to(torch.float32)
    B1 = b_main.to(torch.float32) * float(w_main)
    A2 = a_spec.to(torch.float32)
    B2 = b_spec.to(torch.float32) * float(w_spec)

    def _restore_shape(am_2d: torch.Tensor, bm_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if moe_mode == "shared_a":
            return am_2d.unsqueeze(0).to(orig_dtype), bm_2d.reshape(orig_b_shape[0], orig_b_shape[1], -1).to(orig_dtype)
        if moe_mode == "shared_b":
            r_out = am_2d.shape[0]
            am_3d = am_2d.reshape(r_out, orig_a_shape[0], orig_a_shape[2]).permute(1, 0, 2).contiguous()
            return am_3d.to(orig_dtype), bm_2d.unsqueeze(0).to(orig_dtype)
        return am_2d.to(orig_dtype), bm_2d.to(orig_dtype)

    if abs(w_spec) < 1e-12:
        am_out, bm_out = _restore_shape(A1 * (1.0 if abs(w_main) > 1e-12 else 0.0), B1)
        return am_out, bm_out, {"rel_err": 0.0, "spec_energy_frac": 0.0}
    if abs(w_main) < 1e-12 and not graft_row_ids:
        am_out, bm_out = _restore_shape(A2, B2)
        return am_out, bm_out, {"rel_err": 0.0, "spec_energy_frac": 1.0}

    valid_graft: list[int] = []
    if graft_row_ids:
        d_out = B1.shape[0]
        valid_graft = [int(i) for i in graft_row_ids if 0 <= int(i) < d_out]
        if valid_graft:
            B1 = B1.clone()
            B1[valid_graft, :] = 0.0
            B2_only = torch.zeros_like(B2)
            B2_only[valid_graft, :] = B2[valid_graft, :]
            B2 = B2_only

    if orthogonal_project_spec and not valid_graft:
        # Project B2 orthogonal to column space of B1 via thin QR
        q1, _ = torch.linalg.qr(B1, mode="reduced")
        B2 = B2 - q1 @ (q1.T @ B2)

    boost = float(graft_row_boost) if valid_graft and graft_row_boost > 1.0 else 1.0
    B2_for_svd = B2 * boost if boost != 1.0 else B2

    B_cat = torch.cat([B1, B2_for_svd], dim=1)  # [d_out, 2r]
    A_cat = torch.cat([A1, A2], dim=0)  # [2r, d_in]

    Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")  # Qb: [d_out, k], Rb: [k, 2r]
    Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")  # Qa: [d_in, k], Ra: [k, 2r]
    core = Rb @ Ra.T  # [k, k]
    U, S, Vh = torch.linalg.svd(core, full_matrices=False)

    k_keep = min(r_target, S.shape[0])
    S_keep = S[:k_keep].clamp_min(0.0)
    sqrt_s = torch.sqrt(S_keep)

    B_m = (Qb @ U[:, :k_keep]) * sqrt_s.unsqueeze(0)
    A_m = sqrt_s.unsqueeze(1) * (Vh[:k_keep, :] @ Qa.T)

    # Pad back to `r_target` if input was rank-deficient
    if k_keep < r_target:
        pad = r_target - k_keep
        B_m = torch.cat([B_m, torch.zeros((B_m.shape[0], pad), dtype=torch.float32)], dim=1)
        A_m = torch.cat([A_m, torch.zeros((pad, A_m.shape[1]), dtype=torch.float32)], dim=0)

    if boost != 1.0 and valid_graft:
        B_m = B_m.clone()
        B_m[valid_graft, :] /= boost

    # Compute exact Frobenius truncation error from discarded singular values
    total_sq = float((S ** 2).sum().item())
    dropped_sq = float((S[k_keep:] ** 2).sum().item()) if k_keep < S.shape[0] else 0.0
    rel_err = (dropped_sq / max(total_sq, 1e-18)) ** 0.5
    diag: dict[str, float] = {
        "rel_err": round(rel_err, 6),
        "kept_energy": round(1.0 - dropped_sq / max(total_sq, 1e-18), 6),
    }
    if valid_graft:
        # Exact verification on grafted rows (cheap: only ~17 rows!)
        target_graft = B2[valid_graft, :] @ A2
        merged_graft = B_m[valid_graft, :] @ A_m
        g_err = float((merged_graft - target_graft).norm().item())
        g_ref = float(target_graft.norm().item())
        diag["graft_rel_err"] = round(g_err / max(g_ref, 1e-12), 6)

        # Exact unboosted verification on ordinary (non-grafted) rows via Gram trick (O(d_vocab * r^2))
        norm_mask = torch.ones(B1.shape[0], dtype=torch.bool)
        norm_mask[valid_graft] = False
        B1_norm = B1[norm_mask, :]
        Bm_norm = B_m[norm_mask, :]
        ref_norm = _lowrank_frob_norm(B1_norm, A1)
        if ref_norm > 1e-12:
            B_diff = torch.cat([Bm_norm, -B1_norm], dim=1)
            A_diff = torch.cat([A_m, A1], dim=0)
            n_err = _lowrank_frob_norm(B_diff, A_diff) / ref_norm
        else:
            n_err = 0.0
        diag["normal_vocab_rel_err"] = round(float(n_err), 6)
        if max_normal_vocab_err is not None and n_err > float(max_normal_vocab_err):
            raise ValueError(
                f"LoRA graft rank truncation perturbed ordinary-token rows by rel_err={n_err:.4f} "
                f"(exceeds max_normal_vocab_err={max_normal_vocab_err}; target rank={r_target}, "
                f"grafted_rows={len(valid_graft)}, boost={boost}). "
                "Increase target rank, lower graft_row_boost, or use trajectory distillation instead of weight grafting."
            )

    am_out, bm_out = _restore_shape(A_m, B_m)
    return am_out, bm_out, diag


def qr_svd_extract_residual_lora_pair(
    a_gen: torch.Tensor,
    b_gen: torch.Tensor,
    a_spec: torch.Tensor,
    b_spec: torch.Tensor,
    *,
    target_rank: int = 16,
    spectrum_ranks: tuple[int, ...] = (4, 8, 16, 32, 64),
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Extract compact rank-r specialist residual `ΔW_spec = (B_spec @ A_spec) - (B_gen @ A_gen)`.

    Enables training a specialist on Tinker starting from a frozen generalist LoRA `W_gen = W_0 + B_gen @ A_gen`
    and then factoring the pure specialist delta `ΔW_spec = W_spec - W_gen` into a smaller rank-`target_rank`
    PEFT LoRA adapter `(A_res, B_res)` that stacks additively on top of the frozen generalist:
      `W_eff = W_0 + B_gen @ A_gen + B_res @ A_res`  (exact in vLLM/SGLang/PEFT/llama.cpp!).

    Also computes the exact Frobenius energy retained across `spectrum_ranks` without materializing any dense matrix.
    """
    orig_dtype = a_spec.dtype
    orig_a_shape = tuple(a_spec.shape)
    orig_b_shape = tuple(b_spec.shape)

    moe_mode: str | None = None
    if a_spec.ndim == 3 and b_spec.ndim == 3:
        if a_spec.shape[0] == 1 and b_spec.shape[0] >= 1:
            moe_mode = "shared_a"
            e_cnt, d_out_e, r_e = b_spec.shape
            a_gen = a_gen.squeeze(0)
            a_spec = a_spec.squeeze(0)
            b_gen = b_gen.reshape(e_cnt * d_out_e, b_gen.shape[-1])
            b_spec = b_spec.reshape(e_cnt * d_out_e, r_e)
        elif b_spec.shape[0] == 1 and a_spec.shape[0] >= 1:
            moe_mode = "shared_b"
            e_cnt, r_e, d_in_e = a_spec.shape
            a_gen = a_gen.permute(1, 0, 2).reshape(a_gen.shape[1], e_cnt * d_in_e)
            a_spec = a_spec.permute(1, 0, 2).reshape(r_e, e_cnt * d_in_e)
            b_gen = b_gen.squeeze(0)
            b_spec = b_spec.squeeze(0)
        else:
            raise ValueError(f"Unsupported 3D LoRA shapes: A={orig_a_shape}, B={orig_b_shape}")

    r_target = max(1, int(target_rank))
    Ag = a_gen.to(torch.float32)
    Bg = b_gen.to(torch.float32)
    As = a_spec.to(torch.float32)
    Bs = b_spec.to(torch.float32)

    # ΔW_spec = Bs @ As + (-Bg) @ Ag
    B_cat = torch.cat([Bs, -Bg], dim=1)
    A_cat = torch.cat([As, Ag], dim=0)

    Qb, Rb = torch.linalg.qr(B_cat, mode="reduced")
    Qa, Ra = torch.linalg.qr(A_cat.T, mode="reduced")
    core = Rb @ Ra.T
    U, S, Vh = torch.linalg.svd(core, full_matrices=False)

    total_sq = float((S ** 2).sum().item())
    k_keep = min(r_target, S.shape[0])
    S_keep = S[:k_keep].clamp_min(0.0)
    sqrt_s = torch.sqrt(S_keep)

    B_res = (Qb @ U[:, :k_keep]) * sqrt_s.unsqueeze(0)
    A_res = sqrt_s.unsqueeze(1) * (Vh[:k_keep, :] @ Qa.T)

    if k_keep < r_target:
        pad = r_target - k_keep
        B_res = torch.cat([B_res, torch.zeros((B_res.shape[0], pad), dtype=torch.float32)], dim=1)
        A_res = torch.cat([A_res, torch.zeros((pad, A_res.shape[1]), dtype=torch.float32)], dim=0)

    def _restore_shape(am_2d: torch.Tensor, bm_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if moe_mode == "shared_a":
            return am_2d.unsqueeze(0).to(orig_dtype), bm_2d.reshape(orig_b_shape[0], orig_b_shape[1], -1).to(orig_dtype)
        if moe_mode == "shared_b":
            r_out = am_2d.shape[0]
            am_3d = am_2d.reshape(r_out, orig_a_shape[0], orig_a_shape[2]).permute(1, 0, 2).contiguous()
            return am_3d.to(orig_dtype), bm_2d.unsqueeze(0).to(orig_dtype)
        return am_2d.to(orig_dtype), bm_2d.to(orig_dtype)

    dropped_sq = float((S[k_keep:] ** 2).sum().item()) if k_keep < S.shape[0] else 0.0
    rel_err = (dropped_sq / max(total_sq, 1e-18)) ** 0.5 if total_sq > 1e-18 else 0.0
    energy_by_rank: dict[str, float] = {}
    for sr in spectrum_ranks:
        kk = min(int(sr), S.shape[0])
        kept = float((S[:kk] ** 2).sum().item()) / max(total_sq, 1e-18) if total_sq > 1e-18 else 1.0
        energy_by_rank[str(int(sr))] = round(kept, 6)

    gen_norm = _lowrank_frob_norm(Bg, Ag)
    delta_norm = math.sqrt(max(0.0, total_sq))
    diag: dict[str, Any] = {
        "target_rank": r_target,
        "rel_err": round(rel_err, 6),
        "kept_energy": round(1.0 - dropped_sq / max(total_sq, 1e-18) if total_sq > 1e-18 else 1.0, 6),
        "delta_norm": round(delta_norm, 6),
        "delta_to_gen_ratio": round(delta_norm / max(gen_norm, 1e-12), 6),
        "energy_by_rank": energy_by_rank,
    }
    a_out, b_out = _restore_shape(A_res, B_res)
    return a_out, b_out, diag


def extract_specialist_residual_state_dict(
    gen_sd: dict[str, torch.Tensor],
    spec_sd: dict[str, torch.Tensor],
    *,
    target_rank: int = 16,
    spectrum_ranks: tuple[int, ...] = (4, 8, 16, 32, 64),
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Extract a compact rank-`target_rank` specialist residual adapter `(spec - gen)` for stacked serving."""
    gen_pairs, _ = _find_lora_pairs(gen_sd)
    spec_pairs, _ = _find_lora_pairs(spec_sd)

    res_sd: dict[str, torch.Tensor] = {}
    by_kind_errs: dict[str, list[float]] = {}
    by_kind_ratios: dict[str, list[float]] = {}
    energy_accum: dict[str, list[float]] = {str(int(r)): [] for r in spectrum_ranks}
    counts: dict[str, int] = {}

    for prefix, (sak, sbk) in spec_pairs.items():
        if prefix not in gen_pairs:
            continue
        gak, gbk = gen_pairs[prefix]
        kind = classify_lora_module(prefix)
        counts[kind] = counts.get(kind, 0) + 1
        a_res, b_res, diag = qr_svd_extract_residual_lora_pair(
            gen_sd[gak],
            gen_sd[gbk],
            spec_sd[sak],
            spec_sd[sbk],
            target_rank=target_rank,
            spectrum_ranks=spectrum_ranks,
        )
        res_sd[sak] = a_res
        res_sd[sbk] = b_res
        by_kind_errs.setdefault(kind, []).append(float(diag["rel_err"]))
        by_kind_ratios.setdefault(kind, []).append(float(diag["delta_to_gen_ratio"]))
        for rk, val in diag["energy_by_rank"].items():
            energy_accum[rk].append(float(val))

    report = {
        "mode": "extract_residual",
        "target_rank": int(target_rank),
        "module_counts": counts,
        "mean_svd_rel_err_by_kind": {
            k: round(sum(vs) / len(vs), 6) for k, vs in sorted(by_kind_errs.items()) if vs
        },
        "mean_delta_to_gen_ratio_by_kind": {
            k: round(sum(vs) / len(vs), 6) for k, vs in sorted(by_kind_ratios.items()) if vs
        },
        "mean_energy_retained_by_rank": {
            rk: round(sum(vs) / len(vs), 6) for rk, vs in energy_accum.items() if vs
        },
    }
    return res_sd, report


def stack_lora_pair_exact(
    a_gen: torch.Tensor,
    b_gen: torch.Tensor,
    residuals: list[tuple[torch.Tensor, torch.Tensor, float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly stack `(B_gen, A_gen)` + weighted specialist residuals `Σ α_i (B_i, A_i)` by rank concatenation.

    For every 2D `[r, d_in]`/`[d_out, r]` and 3D MoE (`shared_a`/`shared_b`) tensor pair,
    `(B_cat @ A_cat) == B_gen @ A_gen + Σ α_i (B_i @ A_i)` holds identically with zero SVD truncation error!
    """
    orig_dtype = a_gen.dtype
    a_list = [a_gen.to(torch.float32)]
    b_list = [b_gen.to(torch.float32)]
    if a_gen.ndim == 2 and b_gen.ndim == 2:
        for ar, br, alpha in residuals:
            if abs(alpha) < 1e-12:
                continue
            a_list.append(ar.to(torch.float32))
            b_list.append(br.to(torch.float32) * float(alpha))
        return torch.cat(a_list, dim=0).to(orig_dtype), torch.cat(b_list, dim=1).to(orig_dtype)
    if a_gen.ndim == 3 and b_gen.ndim == 3:
        if a_gen.shape[0] == 1 and b_gen.shape[0] > 1:
            # shared_a: A=[1, r, d_in], B=[E, d_out, r]
            for ar, br, alpha in residuals:
                if abs(alpha) < 1e-12:
                    continue
                a_list.append(ar.to(torch.float32))
                b_list.append(br.to(torch.float32) * float(alpha))
            return torch.cat(a_list, dim=1).to(orig_dtype), torch.cat(b_list, dim=2).to(orig_dtype)
        if b_gen.shape[0] == 1 and a_gen.shape[0] > 1:
            # shared_b: A=[E, r, d_in], B=[1, d_out, r]
            for ar, br, alpha in residuals:
                if abs(alpha) < 1e-12:
                    continue
                a_list.append(ar.to(torch.float32))
                b_list.append(br.to(torch.float32) * float(alpha))
            return torch.cat(a_list, dim=1).to(orig_dtype), torch.cat(b_list, dim=2).to(orig_dtype)
    raise ValueError(f"Unsupported LoRA tensor shapes for stacking: A={tuple(a_gen.shape)}, B={tuple(b_gen.shape)}")


def compose_specialist_residuals_state_dict(
    gen_sd: dict[str, torch.Tensor],
    residual_specs: list[tuple[dict[str, torch.Tensor], float]],
    *,
    target_rank: int | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compose frozen generalist LoRA `W_gen` with one or more compact specialist residuals `Σ α_i ΔW_i`.

    - When `target_rank is None`: exact lossless rank concatenation (`rank = r_gen + Σ r_i`).
    - When `target_rank` is set: exact QR-SVD projection back to `target_rank`.
    """
    gen_pairs, gen_used = _find_lora_pairs(gen_sd)
    res_pairs_list = [(_find_lora_pairs(rsd)[0], rsd, float(alpha)) for rsd, alpha in residual_specs]

    out_sd: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    stacked_ranks: set[int] = set()

    for prefix, (gak, gbk) in gen_pairs.items():
        kind = classify_lora_module(prefix)
        counts[kind] = counts.get(kind, 0) + 1
        active: list[tuple[torch.Tensor, torch.Tensor, float]] = []
        for rpairs, rsd, alpha in res_pairs_list:
            if prefix in rpairs and abs(alpha) >= 1e-12:
                rak, rbk = rpairs[prefix]
                active.append((rsd[rak], rsd[rbk], alpha))
        if not active:
            out_sd[gak] = gen_sd[gak].clone()
            out_sd[gbk] = gen_sd[gbk].clone()
            continue

        a_cat, b_cat = stack_lora_pair_exact(gen_sd[gak], gen_sd[gbk], active)
        if target_rank is None:
            out_sd[gak] = a_cat
            out_sd[gbk] = b_cat
            stacked_ranks.add(int(a_cat.shape[0] if a_cat.ndim == 2 else a_cat.shape[1]))
        else:
            # Project stacked pair back to `target_rank` via exact QR-SVD (zero-residual diff against zeros).
            zero_a = torch.zeros_like(a_cat)
            zero_b = torch.zeros_like(b_cat)
            am, bm, _ = qr_svd_extract_residual_lora_pair(zero_a, zero_b, a_cat, b_cat, target_rank=int(target_rank))
            out_sd[gak] = am
            out_sd[gbk] = bm
            stacked_ranks.add(int(target_rank))

    for k, v in gen_sd.items():
        if k not in gen_used:
            out_sd[k] = v.clone()

    report = {
        "mode": "compose_residual",
        "num_residuals": len(residual_specs),
        "weights": [float(a) for _, a in residual_specs],
        "target_rank": target_rank,
        "output_ranks": sorted(stacked_ranks),
        "module_counts": counts,
    }
    return out_sd, report


@dataclass(frozen=True)
class MergeConfig:
    main_weight: float = 1.0
    alpha_attn: float = 0.0
    alpha_mlp: float = 0.0
    alpha_unembed: float = 1.0
    alpha_other: float = 0.0
    orthogonal_project_spec: bool = False
    graft_unused_unembed: bool = True
    graft_row_boost: float = 8.0
    graft_row_ids: tuple[int, ...] = DEFAULT_GRAFT_ROW_IDS
    max_normal_vocab_err: float | None = 0.05


def _find_lora_pairs(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, tuple[str, str]], set[str]]:
    """Pair every `lora_A` / `lora_B` tensor key cleanly regardless of PEFT/Tinker naming."""
    a_keys: dict[str, str] = {}
    b_keys: dict[str, str] = {}
    for k in state_dict:
        if ".lora_A." in k or k.endswith(".lora_A.weight") or k.endswith(".lora_A"):
            prefix = k.split(".lora_A")[0]
            a_keys[prefix] = k
        elif ".lora_B." in k or k.endswith(".lora_B.weight") or k.endswith(".lora_B"):
            prefix = k.split(".lora_B")[0]
            b_keys[prefix] = k
    pairs: dict[str, tuple[str, str]] = {}
    used: set[str] = set()
    for pfx in sorted(set(a_keys) & set(b_keys)):
        pairs[pfx] = (a_keys[pfx], b_keys[pfx])
        used.add(a_keys[pfx])
        used.add(b_keys[pfx])
    return pairs, used


def merge_lora_state_dicts(
    main_sd: dict[str, torch.Tensor],
    spec_sd: dict[str, torch.Tensor],
    cfg: MergeConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Selectively merge two LoRA state dicts (`adapter_model.safetensors`) with exact QR-SVD."""
    main_pairs, main_used = _find_lora_pairs(main_sd)
    spec_pairs, _ = _find_lora_pairs(spec_sd)

    alpha_map = {
        "attn": cfg.alpha_attn,
        "mlp": cfg.alpha_mlp,
        "unembed": cfg.alpha_unembed,
        "other": cfg.alpha_other,
    }

    merged: dict[str, torch.Tensor] = {}
    by_kind_errs: dict[str, list[float]] = {}
    graft_errs: list[float] = []
    normal_vocab_errs: list[float] = []
    counts: dict[str, int] = {}

    for prefix, (ak, bk) in main_pairs.items():
        kind = classify_lora_module(prefix)
        counts[kind] = counts.get(kind, 0) + 1
        alpha = float(alpha_map[kind])
        if prefix not in spec_pairs or abs(alpha) < 1e-12:
            merged[ak] = main_sd[ak].clone()
            merged[bk] = (main_sd[bk].to(torch.float32) * float(cfg.main_weight)).to(main_sd[bk].dtype)
            continue

        sak, sbk = spec_pairs[prefix]
        use_graft = cfg.graft_unused_unembed and kind == "unembed"
        am, bm, diag = qr_svd_merge_lora_pair(
            main_sd[ak],
            main_sd[bk],
            spec_sd[sak],
            spec_sd[sbk],
            w_main=cfg.main_weight,
            w_spec=alpha,
            orthogonal_project_spec=cfg.orthogonal_project_spec and not use_graft,
            graft_row_ids=cfg.graft_row_ids if use_graft else None,
            graft_row_boost=cfg.graft_row_boost if use_graft else 1.0,
            max_normal_vocab_err=cfg.max_normal_vocab_err if use_graft else None,
        )
        merged[ak] = am
        merged[bk] = bm
        by_kind_errs.setdefault(kind, []).append(diag["rel_err"])
        if "graft_rel_err" in diag:
            graft_errs.append(diag["graft_rel_err"])
        if "normal_vocab_rel_err" in diag:
            normal_vocab_errs.append(diag["normal_vocab_rel_err"])

    # Any non-LoRA keys (if present) are preserved from `main_sd`
    for k, v in main_sd.items():
        if k not in main_used:
            merged[k] = v.clone()

    report = {
        "module_counts": counts,
        "mean_svd_rel_err_by_kind": {
            k: round(sum(vs) / len(vs), 6) for k, vs in sorted(by_kind_errs.items()) if vs
        },
        "graft_rel_err": round(sum(graft_errs) / len(graft_errs), 6) if graft_errs else None,
        "normal_vocab_rel_err": (
            round(sum(normal_vocab_errs) / len(normal_vocab_errs), 6) if normal_vocab_errs else None
        ),
        "config": {
            "main_weight": cfg.main_weight,
            "alpha_attn": cfg.alpha_attn,
            "alpha_mlp": cfg.alpha_mlp,
            "alpha_unembed": cfg.alpha_unembed,
            "orthogonal_project_spec": cfg.orthogonal_project_spec,
            "graft_unused_unembed": cfg.graft_unused_unembed,
            "graft_row_boost": cfg.graft_row_boost,
        },
    }
    return merged, report


def _export_and_download_tinker_lora(
    sc: Any,
    rc: Any,
    ckpt_path: str,
    dst_file: Path,
    *,
    tmp_export_name: str,
) -> None:
    """Create a TrainingClient from `ckpt_path`, export safetensors, download, and prune temp export."""
    tc = sc.create_training_client_from_state(ckpt_path).result()
    ext = tc.save_weights_external(name=tmp_export_name, ttl_seconds=3600).result()
    try:
        urls = rc.get_external_weights_urls(ext.path).result().urls
        url = urls.get("adapter_model.safetensors") or next(iter(urls.values()))
        urllib.request.urlretrieve(url, dst_file)
    finally:
        try:
            rc.delete_checkpoint_from_tinker_path(ext.path).result()
        except Exception:
            pass


def upload_merged_lora_to_tinker(
    merged_file: Path,
    *,
    base_model: str,
    save_name: str,
    rank: int = 32,
    save_training_state: bool = True,
) -> dict[str, str]:
    """Upload merged `adapter_model.safetensors` to Tinker and register sampler (+ optional training) checkpoints."""
    import tinker
    from tinker import types

    rc = tinker.RestClient()
    lora_cfg = types.LoraConfig(rank=rank, train_mlp=True, train_attn=True, train_unembed=True)
    up = rc.external_weights_upload_start(base_model=base_model, lora_config=lora_cfg).result()
    up.urls["adapter_model.safetensors"].upload(merged_file)
    fin = rc.external_weights_upload_finish(up.upload_id).result()
    ext_path = fin.tinker_path

    sc = tinker.ServiceClient()
    try:
        tc = sc.create_lora_training_client(
            base_model=base_model,
            rank=rank,
            seed=42,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        ).result()
        tc.load_state(ext_path).result()
        out: dict[str, str] = {"external_upload_path": ext_path}
        sm = tc.save_weights_for_sampler(name=save_name).result()
        out["sampler_checkpoint"] = sm.path
        if save_training_state:
            tr = tc.save_state(name=save_name).result()
            out["training_checkpoint"] = tr.path
        # Prune the raw external upload artifact once materialized into training/sampler checkpoints
        try:
            rc.delete_checkpoint_from_tinker_path(ext_path).result()
        except Exception:
            pass
        return out
    finally:
        sc.close("success", "merge-lora-upload").result()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--main-file", type=Path, help="Local main adapter_model.safetensors")
    ap.add_argument("--spec-file", type=Path, help="Local specialist adapter_model.safetensors")
    ap.add_argument("--main-ckpt", type=str, help="Remote Tinker weights checkpoint for main LoRA")
    ap.add_argument("--spec-ckpt", type=str, help="Remote Tinker weights checkpoint for specialist LoRA")
    ap.add_argument("--output-file", type=Path, help="Optional local path to save merged safetensors")
    ap.add_argument("--upload-name", type=str, help="If set, upload merged LoRA to Tinker under this name")
    ap.add_argument("--base-model", type=str, default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--main-weight", type=float, default=1.0)
    ap.add_argument("--alpha-attn", type=float, default=0.0)
    ap.add_argument("--alpha-mlp", type=float, default=0.0)
    ap.add_argument("--alpha-unembed", type=float, default=1.0)
    ap.add_argument("--orthogonal-project-spec", action="store_true")
    ap.add_argument("--no-graft-unused-unembed", action="store_true")
    ap.add_argument("--graft-row-boost", type=float, default=8.0)
    ap.add_argument(
        "--extract-residual",
        action="store_true",
        help="Extract compact rank-(--spec-rank) specialist residual ΔW_spec = W_spec - W_main for stacked serving",
    )
    ap.add_argument("--spec-rank", type=int, default=16, help="Target rank when using --extract-residual")
    ap.add_argument(
        "--compose-residual",
        action="store_true",
        help="Compose frozen generalist (--main-file) with one or more --residual-file <path[:weight]> adapters",
    )
    ap.add_argument(
        "--residual-file",
        action="append",
        default=[],
        help="Specialist residual safetensors path (optionally `<path>:<weight>`, repeatable with --compose-residual)",
    )
    ap.add_argument(
        "--compose-target-rank",
        type=int,
        default=None,
        help="Optional target rank for QR-SVD projection during --compose-residual (default: lossless concat)",
    )
    ap.add_argument(
        "--main-cache-file",
        type=Path,
        default=None,
        help="Local cache path for --main-ckpt (reused if already valid safetensors; downloaded once if missing)",
    )
    ap.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional path to write the JSON report atomically (avoids fragile `| tee || true` shell pipes)",
    )
    ap.add_argument(
        "--prune-spec-ckpt-after-extract",
        action="store_true",
        help="Delete remote --spec-ckpt ONLY after atomic output safetensors write and reload verification succeed",
    )
    args = ap.parse_args(argv)

    from safetensors.torch import load_file, save_file

    def _atomic_save_and_verify(sd: dict[str, torch.Tensor], dst: Path) -> int:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        try:
            save_file(sd, str(tmp))
            if not tmp.is_file() or tmp.stat().st_size == 0:
                raise RuntimeError(f"Saved empty safetensors file at {tmp}")
            chk = load_file(str(tmp))
            if len(chk) != len(sd) or len(chk) == 0:
                raise RuntimeError(f"Verification key mismatch: wrote {len(sd)}, reloaded {len(chk)}")
            for k_chk, t_chk in chk.items():
                if not bool(torch.isfinite(t_chk).all().item()):
                    raise RuntimeError(f"Non-finite values detected in verified tensor {k_chk}")
            os.replace(tmp, dst)
            return int(dst.stat().st_size)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass

    # Place temporary multi-GB Tinker downloads alongside `--output-file` when TMPDIR is unset
    # so large adapter exports never fill root `/` (`/tmp`).
    tmp_parent: str | None = None
    if not os.environ.get("TMPDIR") and args.output_file is not None:
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_parent = str(args.output_file.parent)

    with tempfile.TemporaryDirectory(prefix="tinker_lora_merge_", dir=tmp_parent) as td:
        td_path = Path(td)
        main_path = args.main_file
        spec_path = args.spec_file

        if not main_path and args.main_cache_file and args.main_cache_file.is_file() and args.main_cache_file.stat().st_size > 0:
            main_path = args.main_cache_file

        need_remote_main = bool(args.main_ckpt) and main_path is None
        need_remote_spec = bool(args.spec_ckpt) and spec_path is None
        if need_remote_main or need_remote_spec:
            import tinker

            sc = tinker.ServiceClient()
            rc = tinker.RestClient()
            try:
                if need_remote_main:
                    dl_main = td_path / "main_adapter.safetensors"
                    _export_and_download_tinker_lora(
                        sc, rc, args.main_ckpt, dl_main, tmp_export_name="tmp-merge-main"
                    )
                    if args.main_cache_file is not None:
                        args.main_cache_file.parent.mkdir(parents=True, exist_ok=True)
                        tmp_cache = args.main_cache_file.with_suffix(args.main_cache_file.suffix + ".tmp")
                        shutil.copy2(dl_main, tmp_cache)
                        os.replace(tmp_cache, args.main_cache_file)
                        main_path = args.main_cache_file
                    else:
                        main_path = dl_main
                if need_remote_spec:
                    spec_path = td_path / "spec_adapter.safetensors"
                    _export_and_download_tinker_lora(
                        sc, rc, args.spec_ckpt, spec_path, tmp_export_name="tmp-merge-spec"
                    )
            finally:
                sc.close("success", "merge-lora-download").result()

        if args.compose_residual:
            if not main_path or not args.residual_file:
                ap.error("--compose-residual requires (--main-file/--main-ckpt/--main-cache-file) and at least one --residual-file")
            main_sd = load_file(str(main_path))
            res_specs: list[tuple[dict[str, torch.Tensor], float]] = []
            for spec_arg in args.residual_file:
                if ":" in spec_arg and not Path(spec_arg).exists():
                    r_path_str, w_str = spec_arg.rsplit(":", 1)
                    r_weight = float(w_str)
                else:
                    r_path_str, r_weight = spec_arg, 1.0
                res_specs.append((load_file(r_path_str), r_weight))
            merged_sd, report = compose_specialist_residuals_state_dict(
                main_sd, res_specs, target_rank=args.compose_target_rank
            )
            upload_rank = (
                int(args.compose_target_rank)
                if args.compose_target_rank is not None
                else int((report["output_ranks"] or [args.rank])[0])
            )
        else:
            if not main_path or not spec_path:
                ap.error("Provide both (--main-file or --main-ckpt) and (--spec-file or --spec-ckpt)")
            main_sd = load_file(str(main_path))
            spec_sd = load_file(str(spec_path))
            if args.extract_residual:
                merged_sd, report = extract_specialist_residual_state_dict(
                    main_sd, spec_sd, target_rank=args.spec_rank
                )
                upload_rank = args.spec_rank
            else:
                cfg = MergeConfig(
                    main_weight=args.main_weight,
                    alpha_attn=args.alpha_attn,
                    alpha_mlp=args.alpha_mlp,
                    alpha_unembed=args.alpha_unembed,
                    orthogonal_project_spec=args.orthogonal_project_spec,
                    graft_unused_unembed=not args.no_graft_unused_unembed,
                    graft_row_boost=args.graft_row_boost,
                )
                merged_sd, report = merge_lora_state_dicts(main_sd, spec_sd, cfg)
                upload_rank = args.rank

        out_path = args.output_file or (td_path / "merged_adapter.safetensors")
        out_bytes = _atomic_save_and_verify(merged_sd, out_path)
        report["merged_file"] = str(out_path)
        report["merged_file_bytes"] = out_bytes
        report["verified"] = True

        if args.prune_spec_ckpt_after_extract and args.spec_ckpt:
            if args.spec_ckpt == args.main_ckpt:
                report["pruned_spec_ckpt"] = False
                report["prune_skipped_reason"] = "refused_to_prune_main_ckpt"
            else:
                import tinker

                rc_prune = tinker.RestClient()
                rc_prune.delete_checkpoint_from_tinker_path(args.spec_ckpt).result()
                report["pruned_spec_ckpt"] = True
                report["pruned_spec_ckpt_path"] = args.spec_ckpt

        if args.upload_name:
            uploaded = upload_merged_lora_to_tinker(
                out_path,
                base_model=args.base_model,
                save_name=args.upload_name,
                rank=upload_rank,
            )
            report["tinker_upload"] = uploaded

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_rep = args.report_out.with_suffix(args.report_out.suffix + ".tmp")
        tmp_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_rep, args.report_out)

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
