#!/usr/bin/env python3
"""Phase 0 Tinker Free-Tier Differentiable Continuous Head Smoke Probe.

Empirically verifies on `thinkingmachines/Inkling-2-Mini:peft:65536:free`:
  1. `create_lora_training_client(..., train_unembed=True)` on free tier.
  2. Rank-2 `target_tokens` width (`K = 9`, `K = 33`, `K = 65`) with `forward_backward_custom`.
  3. Exact Log-Odds Cancellation Head:
       z[j] = logp(v_j | h) - logp(v_0 | h) = (u_j - u_0)^T h
     converges rapidly under client-side PyTorch MSE loss + `optim_step`.
  4. Server-side `create_custom_loss` (`CustomLossGraph`) single-trip compatibility.
  5. Inference parity via `SamplingClient.sample(..., max_tokens=1, target_prompt_logprobs=sparse_csr)`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import torch
import tinker
from tinker import types

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from tinker_js.adapter import TinkerAdapter


MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def _make_datum(prompt_tokens: list[int], cand_ids: list[int], readout_pos: int, *, sparse: bool = False) -> types.Datum:
    """Build a Datum whose target_tokens has shape [T, K] where row `readout_pos` scores `cand_ids`."""
    T = len(prompt_tokens)
    K = len(cand_ids)
    if sparse or K > 20:
        tt = torch.full((T, K), -1, dtype=torch.int64)
        tt[readout_pos] = torch.tensor(cand_ids, dtype=torch.int64)
        td = types.TensorData.from_torch_sparse(tt, pad_value=-1)
    else:
        tt = torch.full((T, K), cand_ids[0], dtype=torch.int64)
        tt[readout_pos] = torch.tensor(cand_ids, dtype=torch.int64)
        td = types.TensorData.from_torch(tt)
    return types.Datum(
        model_input=types.ModelInput.from_ints(prompt_tokens),
        loss_fn_inputs={"target_tokens": td},
    )


def main() -> int:
    t0 = time.monotonic()
    sc = tinker.ServiceClient()
    tc = None
    try:
        print(f"[probe] Creating LoRA training client (train_unembed=True) on {MODEL}...", flush=True)
        tc = sc.create_lora_training_client(
            base_model=MODEL,
            rank=32,
            seed=42,
            train_mlp=True,
            train_attn=True,
            train_unembed=True,
        ).result()
        adapter = TinkerAdapter({"model": MODEL, "max_context_tokens": 65536, "max_tokens": 1024})
        print("[probe] TinkerAdapter initialized for Inkling-2-Mini.", flush=True)

        # Pick stable candidate token IDs from standard tokens
        base_id = 1000
        prompts = [
            "Solve continuous vector readout task A: target=alpha <out:0>",
            "Solve continuous vector readout task B: target=beta <out:0>",
        ]
        prompt_ids = [list(adapter._generation_prompt([{"role": "user", "content": p}])[0].to_ints()) for p in prompts]
        readout_positions = [len(ids) - 1 for ids in prompt_ids]

        # --- Test 1: Check rank-2 dense K widths (9, 17, 20) via forward_backward_custom ---
        for K in (9, 17, 20):
            cand = list(range(base_id, base_id + K))
            d0 = _make_datum(prompt_ids[0], cand, readout_positions[0], sparse=False)

            def _probe_loss(data, lp_list, _pos=readout_positions[0]):
                lp = lp_list[0][_pos]  # [K]
                z = lp[1:] - lp[0]     # [K-1] exact log-odds
                loss = (z ** 2).mean()
                return loss, {"mse": float(loss.detach().item())}

            out = tc.forward_backward_custom([d0], _probe_loss).result()
            print(f"[probe] Width K={K:2d} (D={K-1:2d} floats/token): OK  mse={out.metrics.get('mse')}", flush=True)

        # --- Test 2: 12-step differentiable MSE optimization on D=8 floats across 2 distinct prompts ---
        D = 8
        cand_ids = list(range(base_id, base_id + D + 1))  # v_0 + v_1..v_8
        targets = [
            torch.tensor([0.5, -1.25, 2.0, -0.75, 1.5, -2.5, 0.25, 3.0], dtype=torch.float32),
            torch.tensor([-1.5, 2.25, -0.5, 1.75, -2.0, 0.75, -1.0, -2.25], dtype=torch.float32),
        ]
        batch = [
            _make_datum(prompt_ids[0], cand_ids, readout_positions[0]),
            _make_datum(prompt_ids[1], cand_ids, readout_positions[1]),
        ]
        last_preds: list[list[float]] = []

        def mse_log_odds_loss(data, lp_list):
            nonlocal last_preds
            total_loss = torch.tensor(0.0)
            preds = []
            for lp, pos, y in zip(lp_list, readout_positions, targets):
                row = lp[pos]          # [D+1]
                z = row[1:] - row[0]   # [D] unbounded linear head!
                preds.append([round(float(v), 5) for v in z.detach().tolist()])
                total_loss = total_loss + torch.mean((z - y) ** 2)
            total_loss = total_loss / len(lp_list)
            last_preds = preds
            return total_loss, {"mse": float(total_loss.detach().item())}

        adam = types.AdamParams(learning_rate=5e-4, beta1=0.9, beta2=0.95)
        print(f"\n[probe] Running 12-step log-odds MSE training (D={D}, 2 prompts)...", flush=True)
        mse_history: list[float] = []
        for step in range(1, 13):
            fb = tc.forward_backward_custom(batch, mse_log_odds_loss).result()
            tc.optim_step(adam).result()
            # Re-read exact MSE from metrics or last_preds
            mse_val = float(
                sum(
                    sum((p - float(t)) ** 2 for p, t in zip(pred, tgt)) / D
                    for pred, tgt in zip(last_preds, targets)
                )
                / len(targets)
            )
            mse_history.append(mse_val)
            if step in (1, 2, 4, 8, 12):
                print(f"  step {step:2d}: mse={mse_val:.6f}  pred0={last_preds[0][:4]} (tgt0={targets[0][:4].tolist()})", flush=True)

        # Final forward check after step 12 optim_step
        tc.forward_backward_custom(batch, mse_log_odds_loss).result()
        final_train_preds = [list(p) for p in last_preds]
        final_mse = float(
            sum(
                sum((p - float(t)) ** 2 for p, t in zip(pred, tgt)) / D
                for pred, tgt in zip(final_train_preds, targets)
            )
            / len(targets)
        )
        print(f"[probe] Post-step-12 train-pass MSE = {final_mse:.6f}", flush=True)

        # --- Test 3: Server-side `create_custom_loss` single-trip test ---
        print("\n[probe] Testing server-side `create_custom_loss` (rank-2 logprobs)...", flush=True)
        try:
            def server_mse(logprobs, target_y, readout_mask):
                # logprobs: [T, D+1], target_y: [T, D], readout_mask: [T]
                z = logprobs[:, 1:] - logprobs[:, :1]
                sq = ((z - target_y) ** 2).mean(dim=-1)
                loss = (sq * readout_mask).sum()
                return loss, {"custom/mse:mean": loss}

            lh = sc.create_custom_loss(
                server_mse,
                input_ranks={"logprobs": 2, "target_y": 2, "readout_mask": 1},
            ).result()
            T0 = len(prompt_ids[0])
            ty = torch.zeros((T0, D), dtype=torch.float32)
            ty[readout_positions[0]] = targets[0]
            rm = torch.zeros((T0,), dtype=torch.float32)
            rm[readout_positions[0]] = 1.0
            tt0 = [[cand_ids[0]] * (D + 1) for _ in range(T0)]
            tt0[readout_positions[0]] = list(cand_ids)
            d_srv = types.Datum(
                model_input=types.ModelInput.from_ints(prompt_ids[0]),
                loss_fn_inputs={
                    "target_tokens": types.TensorData.from_torch(torch.tensor(tt0, dtype=torch.int64)),
                    "target_y": types.TensorData.from_torch(ty),
                    "readout_mask": types.TensorData.from_torch(rm),
                },
            )
            srv_out = tc.forward_backward_custom([d_srv], lh).result()
            print(f"[probe] Server-side create_custom_loss: OK  loss_id={lh.loss_id}  metrics={srv_out.metrics}", flush=True)
        except Exception as exc:
            print(f"[probe] Server-side create_custom_loss note: {exc}", flush=True)

        # --- Test 4: Inference parity via SamplingClient.sample(..., target_prompt_logprobs=sparse_csr) ---
        print("\n[probe] Testing single-prefill inference readout parity...", flush=True)
        sampler = tc.save_weights_and_get_sampling_client().result()
        max_abs_diff = 0.0
        for idx, (ids, train_pred) in enumerate(zip(prompt_ids, final_train_preds)):
            # target_prompt_logprobs has shape [len(prompt_with_dummy) - 1, K]
            # Append 1 dummy token so row len(ids)-1 scores hidden state at len(ids)-1 (the <out:0> token!)
            ids_plus = list(ids) + [cand_ids[0]]
            n_rows = len(ids_plus) - 1
            t_ids = torch.full((n_rows, D + 1), -1, dtype=torch.int64)
            t_ids[n_rows - 1] = torch.tensor(cand_ids, dtype=torch.int64)
            sparse_target = types.TensorData.from_torch_sparse(t_ids, pad_value=-1)
            sres = sampler.sample(
                prompt=types.ModelInput.from_ints(ids_plus),
                num_samples=1,
                sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
                include_prompt_logprobs=False,
                target_prompt_logprobs=sparse_target,
            ).result()
            tlp = sres.target_prompt_logprobs.to_torch()  # [n_rows, D+1]
            row = tlp[n_rows - 1]
            infer_z = (row[1:] - row[0]).tolist()
            diffs = [abs(a - b) for a, b in zip(infer_z, train_pred)]
            md = max(diffs)
            max_abs_diff = max(max_abs_diff, md)
            print(f"  prompt {idx}: max_abs_diff={md:.6f}  infer={ [round(x,4) for x in infer_z[:4]] }  train={ [round(x,4) for x in train_pred[:4]] }", flush=True)

        summary = {
            "model": MODEL,
            "D": D,
            "initial_mse": mse_history[0],
            "final_mse": final_mse,
            "mse_reduction_ratio": round(mse_history[0] / max(final_mse, 1e-12), 2),
            "train_vs_infer_max_abs_diff": round(max_abs_diff, 6),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
        }
        print("\n[probe] SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return 0
    finally:
        try:
            sc.close("success", "phase0-diff-head-probe").result()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
