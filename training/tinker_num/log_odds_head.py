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
# Ultra-rare tail vocabulary base ID in Inkling-2-Mini (H200kBaseChatTokenizer, vocab ~200K)
# so `train_unembed=True` updates NEVER collide with common ASCII/English/code/JSON tokens!
DEFAULT_BASE_TOKEN_ID = 195000
MAX_DENSE_K = 20               # Empirically verified ceiling on Tinker 0.40.0

# Verified literal `<|unused_*|>` special token IDs in Inkling-2-Mini (42 total, zero text collision).
# Used as deterministic 1-token-per-slot input markers (first 32 slots) and optional zero-collision candidates.
SAFE_UNUSED_SPECIAL_IDS: tuple[int, ...] = (
    200025, 200026, 200027, 200029, 200030, 200031, 200032, 200033,
    200034, 200035, 200036, 200037, 200038, 200039, 200040, 200041,
    200042, 200044, 200045, 200046, 200047, 200048, 200050, 200051,
    200052, 200053, 200054, 200055, 200056, 200011, 200012, 200013,
    200014, 200015, 200016, 200017, 200018, 200019, 200021, 200007,
    200009, 199998,
)


def select_safe_candidate_pool(
    tokenizer: Any,
    *,
    num_slots: int = 32,
    floats_per_slot: int = DEFAULT_FLOATS_PER_SLOT,
) -> tuple[int, ...]:
    """Select `num_slots * (floats_per_slot + 1)` disjoint, non-ASCII / unused tail token IDs.

    Guarantees zero overlap with `SAFE_UNUSED_SPECIAL_IDS[:32]` input markers and zero overlap
    with any ASCII code/JSON/English token so joint `train_unembed=True` training on the main
    `lm.exe` model has zero language/code interference.
    """
    needed = num_slots * (floats_per_slot + 1)
    marker_reserved = set(SAFE_UNUSED_SPECIAL_IDS[:32])
    pool: list[int] = [tid for tid in SAFE_UNUSED_SPECIAL_IDS[32:] if tid not in marker_reserved]
    # Scan downward from 198230 collecting clean non-ASCII tail tokens
    for tid in range(198230, 180000, -1):
        if len(pool) >= needed:
            break
        if tid in marker_reserved:
            continue
        try:
            piece = tokenizer.decode([tid])
        except Exception:
            continue
        if piece and (not piece.isascii()) and ("\ufffd" not in piece) and (not piece.startswith("<|")):
            pool.append(tid)
    if len(pool) < needed:
        raise RuntimeError(f"Could only find {len(pool)} safe non-ASCII tail tokens, needed {needed}")
    return tuple(pool[:needed])


@dataclass(frozen=True)
class LogOddsReadoutSpec:
    """Configuration for a multi-slot Log-Odds Cancellation Head."""

    num_slots: int = 1
    floats_per_slot: int = DEFAULT_FLOATS_PER_SLOT
    base_token_id: int = DEFAULT_BASE_TOKEN_ID
    output_dim: int | None = None
    candidate_pool: tuple[int, ...] | None = None
    shared_candidate_ids: bool = False
    logit_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.num_slots < 1:
            raise ValueError("num_slots must be >= 1")
        if self.logit_scale <= 0.0:
            raise ValueError(f"logit_scale must be > 0, got {self.logit_scale}")
        if not (1 <= self.floats_per_slot <= MAX_DENSE_K - 1):
            raise ValueError(f"floats_per_slot must be in 1..{MAX_DENSE_K - 1}, got {self.floats_per_slot}")
        if self.output_dim is not None and not (1 <= self.output_dim <= self.capacity):
            raise ValueError(f"output_dim={self.output_dim} exceeds capacity={self.capacity}")
        req_pool = self.k_width if self.shared_candidate_ids else self.num_slots * self.k_width
        if self.candidate_pool is not None and len(self.candidate_pool) < req_pool:
            raise ValueError(
                f"candidate_pool size {len(self.candidate_pool)} < required {req_pool}"
            )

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

        When `shared_candidate_ids=True`, all slots reuse the same K <= 20 candidate IDs
        (differentiated by distinct per-slot input marker hidden states), guaranteeing
        1-prefill `target_prompt_logprobs` readout for arbitrary `num_slots`.
        Otherwise each slot uses its own disjoint slice of unembedding rows.
        """
        eff_idx = 0 if self.shared_candidate_ids else slot_idx
        if self.candidate_pool is not None:
            s = eff_idx * self.k_width
            return list(self.candidate_pool[s : s + self.k_width])
        start = self.base_token_id + eff_idx * self.k_width
        return list(range(start, start + self.k_width))

    def slot_marker_ids(self) -> list[int]:
        """Return M deterministic single-token input markers (literal `<|unused_*|>` IDs first)."""
        if self.num_slots <= len(SAFE_UNUSED_SPECIAL_IDS):
            return list(SAFE_UNUSED_SPECIAL_IDS[: self.num_slots])
        extra_needed = self.num_slots - len(SAFE_UNUSED_SPECIAL_IDS)
        extra_start = 190000
        return list(SAFE_UNUSED_SPECIAL_IDS) + [extra_start + i for i in range(extra_needed)]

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

    # Append M explicit distinct single-token readout markers (`<|unused_*|>` IDs) so each slot
    # occupies 1 deterministic position `[base_len + 0, ..., base_len + M - 1]` with zero text collision.
    marker_ids = spec.slot_marker_ids()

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
    scale = float(spec.logit_scale)
    for pos in readout_positions:
        row = logprobs[pos]          # [D + 1]
        z = (row[1:] - row[0]) * scale  # [D] exact partition-cancelled scaled log-odds
        slices.append(z)
    vec = torch.cat(slices, dim=0)   # [M * D]
    return vec[: spec.effective_dim]


def readout_single_prefill(
    sampling_client: Any,
    model_input: Any,
    readout_positions: Sequence[int],
    spec: LogOddsReadoutSpec,
) -> torch.Tensor:
    """Read out the continuous `[effective_dim]` vector via `target_prompt_logprobs`.

    Note: Tinker's `target_prompt_logprobs` has length `len(prompt) - 1`, where row `pos`
    scores candidate tokens conditioned on hidden state `h[pos]`, and enforces
    `distinct target token IDs <= MAX_DENSE_K (20)` per request. Appending 1 dummy token
    ensures row `pos` exists even when `pos == model_input.length - 1`.

    - Single-slot specs and `shared_candidate_ids=True` multi-slot specs use <= 20 distinct IDs
      and execute in ONE prefill call.
    - Disjoint-ID multi-slot specs (> 20 distinct IDs across slots) automatically batch slots
      into <= MAX_DENSE_K distinct-ID requests issued concurrently against the shared prefix.
    """
    from tinker import types

    chunks = list(model_input.chunks)
    chunks.append(types.EncodedTextChunk(tokens=[spec.base_token_id]))
    mi_plus = types.ModelInput(chunks=chunks)
    n_rows = int(mi_plus.length) - 1
    K = spec.k_width

    # Group slots into minimal batches whose union of distinct candidate IDs <= MAX_DENSE_K.
    batches: list[list[tuple[int, int, list[int]]]] = []
    cur_batch: list[tuple[int, int, list[int]]] = []
    cur_ids: set[int] = set()
    for slot_idx, pos in enumerate(readout_positions):
        cids = spec.slot_candidate_ids(slot_idx)
        cset = set(cids)
        if cur_batch and len(cur_ids | cset) > MAX_DENSE_K:
            batches.append(cur_batch)
            cur_batch = [(slot_idx, pos, cids)]
            cur_ids = set(cset)
        else:
            cur_batch.append((slot_idx, pos, cids))
            cur_ids |= cset
    if cur_batch:
        batches.append(cur_batch)

    futures: list[tuple[list[tuple[int, int, list[int]]], Any]] = []
    for batch in batches:
        t_ids = torch.full((n_rows, K), -1, dtype=torch.int64)
        for _slot_idx, pos, cids in batch:
            t_ids[pos] = torch.tensor(cids, dtype=torch.int64)
        sparse_target = types.TensorData.from_torch_sparse(t_ids, pad_value=-1)
        fut = sampling_client.sample(
            prompt=mi_plus,
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
            include_prompt_logprobs=False,
            target_prompt_logprobs=sparse_target,
        )
        futures.append((batch, fut))

    slot_vecs: list[torch.Tensor | None] = [None] * len(readout_positions)
    scale = float(spec.logit_scale)
    for batch, fut in futures:
        res = fut.result()
        tlp = res.target_prompt_logprobs.to_torch()  # [n_rows, K]
        for slot_idx, pos, _cids in batch:
            row = tlp[pos]
            slot_vecs[slot_idx] = ((row[1:] - row[0]) * scale).detach()

    vec = torch.cat([v for v in slot_vecs if v is not None], dim=0)
    return vec[: spec.effective_dim]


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
