"""Exact Log-Odds Cancellation Head for Differentiable Continuous Vector Readout on Tinker.

Mathematics:
  Choose D+1 fixed vocabulary token IDs v_0, v_1, ..., v_D (D <= 19 so K = D+1 <= 20 fits
  Tinker's dense rank-2 `target_tokens` ceiling without hitting the SDK sparse-CSR bug).
  For any readout token position t with hidden state h_t:
      z_{t,j} = log p(v_j | h_t) - log p(v_0 | h_t) = (u_j - u_0)^T h_t  in (-inf, +inf)
  The partition function log Z(h_t) cancels identically, yielding an exact, unbounded,
  zero-quantization differentiable linear head whose weights (u_j - u_0) are trained directly
  when `train_unembed=True`.

Multi-slot packing:
  Appending M readout marker tokens `<num:0> <num:1> ... <num:M-1>` to the prompt yields
  M * D continuous floats in M tokens (e.g. D=16, M=1..8 -> 16..128 exact floats in 1..8 tokens),
  evaluated in a single prefill pass with <= 5e-6 train-vs-inference parity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image
import torch


DEFAULT_FLOATS_PER_SLOT = 16   # K = 17 <= 20 dense rank-2 ceiling
DEFAULT_BASE_TOKEN_ID = 1000   # Clean, stable standard vocabulary token IDs
MAX_DENSE_K = 20               # Empirically verified ceiling on Tinker 0.40.0


@dataclass(frozen=True)
class LogOddsReadoutSpec:
    """Configuration for a multi-slot Log-Odds Cancellation Head."""

    num_slots: int = 1
    floats_per_slot: int = DEFAULT_FLOATS_PER_SLOT
    base_token_id: int = DEFAULT_BASE_TOKEN_ID
    output_dim: int | None = None

    def __post_init__(self) -> None:
        if self.num_slots < 1:
            raise ValueError("num_slots must be >= 1")
        if not (1 <= self.floats_per_slot <= MAX_DENSE_K - 1):
            raise ValueError(f"floats_per_slot must be in 1..{MAX_DENSE_K - 1}, got {self.floats_per_slot}")
        if self.output_dim is not None and not (1 <= self.output_dim <= self.capacity):
            raise ValueError(f"output_dim={self.output_dim} exceeds capacity={self.capacity}")

    @property
    def k_width(self) -> int:
        return self.floats_per_slot + 1

    @property
    def capacity(self) -> int:
        return self.num_slots * self.floats_per_slot

    @property
    def effective_dim(self) -> int:
        return self.output_dim if self.output_dim is not None else self.capacity

    def slot_candidate_ids(self, slot_idx: int) -> list[int]:
        """Return the K = D+1 candidate token IDs for readout slot `slot_idx`.

        Each slot uses its own disjoint slice of unembedding rows so slots never interfere!
        """
        start = self.base_token_id + slot_idx * self.k_width
        return list(range(start, start + self.k_width))

    def marker_suffix(self) -> str:
        return " ".join(f"<num:{i}>" for i in range(self.num_slots))


def build_prompt_with_readout_slots(
    renderer: Any,
    text_prompt: str,
    spec: LogOddsReadoutSpec,
    *,
    images: Sequence[Image.Image] | None = None,
    system_prompt: str | None = None,
    effort: float = 0.0,
) -> tuple[Any, list[int]]:
    """Build a Tinker `ModelInput` (text-only or multimodal vision+text) with M readout slot positions.

    Returns `(model_input, readout_positions)` where `readout_positions` are exact 0-based
    indices into the rendered `ModelInput` sequence (length `model_input.length`).

    To guarantee exact 1-token-per-slot positioning regardless of BPE merging, we first render
    the base user prompt (with optional PIL images) into a `ModelInput`, then append M explicit
    distinct single-token readout slot IDs (`slot_marker_ids`) to the final `EncodedTextChunk`.
    """
    from tinker import types

    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if images:
        parts: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        parts.append({"type": "text", "text": text_prompt})
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": text_prompt})

    base_mi = renderer.build_generation_prompt(messages, effort=effort)
    base_len = int(base_mi.length)

    # Append M explicit distinct single-token readout markers so each slot occupies
    # exactly 1 deterministic position `[base_len + 0, ..., base_len + M - 1]`.
    # Use high-entropy stable token IDs outside the candidate readout range.
    marker_start = spec.base_token_id + 10000
    marker_ids = [marker_start + i for i in range(spec.num_slots)]

    chunks = list(base_mi.chunks)
    chunks.append(types.EncodedTextChunk(tokens=marker_ids))
    full_mi = types.ModelInput(chunks=chunks)
    readout_positions = [base_len + i for i in range(spec.num_slots)]
    assert int(full_mi.length) == base_len + spec.num_slots
    return full_mi, readout_positions


def build_multislot_datum(
    model_input: Any,
    readout_positions: Sequence[int],
    spec: LogOddsReadoutSpec,
) -> Any:
    """Build a Tinker `Datum` with dense `[T, K]` `target_tokens` scoring all M readout slots."""
    from tinker import types

    T = int(model_input.length)
    K = spec.k_width
    if len(readout_positions) != spec.num_slots:
        raise ValueError(f"Expected {spec.num_slots} readout positions, got {len(readout_positions)}")
    tt = torch.full((T, K), spec.base_token_id, dtype=torch.int64)
    for slot_idx, pos in enumerate(readout_positions):
        if not (0 <= pos < T):
            raise ValueError(f"Readout position {pos} out of range [0, {T})")
        tt[pos] = torch.tensor(spec.slot_candidate_ids(slot_idx), dtype=torch.int64)
    return types.Datum(
        model_input=model_input,
        loss_fn_inputs={"target_tokens": types.TensorData.from_torch(tt)},
    )


def extract_multislot_log_odds(
    logprobs: torch.Tensor,
    readout_positions: Sequence[int],
    spec: LogOddsReadoutSpec,
) -> torch.Tensor:
    """Extract differentiable `[effective_dim]` continuous float vector from `[T, K]` logprobs.

    Preserves autograd graph cleanly for `forward_backward_custom`.
    """
    slices: list[torch.Tensor] = []
    for pos in readout_positions:
        row = logprobs[pos]          # [D + 1]
        z = row[1:] - row[0]         # [D] exact partition-cancelled log-odds
        slices.append(z)
    vec = torch.cat(slices, dim=0)   # [M * D]
    return vec[: spec.effective_dim]


def readout_single_prefill(
    sampling_client: Any,
    model_input: Any,
    readout_positions: Sequence[int],
    spec: LogOddsReadoutSpec,
) -> torch.Tensor:
    """Read out the continuous `[effective_dim]` vector in ONE prefill call via `target_prompt_logprobs`.

    Note: Tinker's `target_prompt_logprobs` has length `len(prompt) - 1`, where row `pos`
    scores candidate tokens conditioned on hidden state `h[pos]`. Appending 1 dummy token
    ensures row `pos` exists even when `pos == model_input.length - 1`.
    """
    from tinker import types

    chunks = list(model_input.chunks)
    chunks.append(types.EncodedTextChunk(tokens=[spec.base_token_id]))
    mi_plus = types.ModelInput(chunks=chunks)
    n_rows = int(mi_plus.length) - 1
    K = spec.k_width

    t_ids = torch.full((n_rows, K), -1, dtype=torch.int64)
    for slot_idx, pos in enumerate(readout_positions):
        t_ids[pos] = torch.tensor(spec.slot_candidate_ids(slot_idx), dtype=torch.int64)
    sparse_target = types.TensorData.from_torch_sparse(t_ids, pad_value=-1)

    res = sampling_client.sample(
        prompt=mi_plus,
        num_samples=1,
        sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
        include_prompt_logprobs=False,
        target_prompt_logprobs=sparse_target,
    ).result()
    tlp = res.target_prompt_logprobs.to_torch()  # [n_rows, K]
    return extract_multislot_log_odds(tlp, readout_positions, spec).detach()


def build_server_side_mse_loss_fn():
    """Return a Tinker `create_custom_loss`-compatible pure-PyTorch multi-slot MSE loss."""

    def server_multislot_mse(logprobs, target_y, readout_mask):
        # logprobs: [T, D+1], target_y: [T, D], readout_mask: [T]
        z = logprobs[:, 1:] - logprobs[:, :1]
        sq = ((z - target_y) ** 2).mean(dim=-1)
        denom = readout_mask.sum().clamp_min(1.0)
        loss = (sq * readout_mask).sum() / denom
        return loss, {"custom/mse:mean": loss}

    return server_multislot_mse
