"""Separate Differentiable Numerical Computing Prototype (`tinker_num`) for Tinker free tier.

Implements the Exact Log-Odds Cancellation Head (`z_j = logp(v_j|h) - logp(v_0|h)`) on
`thinkingmachines/Inkling-2-Mini:peft:65536:free` with `train_unembed=True`:
  - Track A: Linear Systems (`Ax = b`) & Box-Constrained Convex QP (differentiable residual + KKT loss)
  - Track B: Dynamical Systems (Strogatz / ODEBench real physical ODEs -> Chebyshev spectral trajectory in 1 token)
  - Track C: Differentiable 2D Graphics & Compressed Numerical Image Output (`image + description -> 1..8 readout tokens`:
             2D Gaussian Splatting, 2D DCT image spectrum, and 1-token continuous affine color-grade + warp)
"""

from .autonomous_protocol import (
    AutonomousNumController,
    NumReadoutTrigger,
    NumToolObservation,
    build_autonomous_sft_messages,
    format_num_readout_trigger,
    parse_num_readout_trigger,
)
from .log_odds_head import (
    DEFAULT_BASE_TOKEN_ID,
    DEFAULT_FLOATS_PER_SLOT,
    SAFE_UNUSED_SPECIAL_IDS,
    LogOddsReadoutSpec,
    build_multislot_datum,
    build_prompt_with_readout_slots,
    extract_multislot_log_odds,
    readout_single_prefill,
    select_safe_candidate_pool,
)
from .scalar_token_codec import (
    decode_floats_q10,
    encode_floats_q10,
    encode_vector_q10_inline,
    verify_q10_tokenization,
)
from .tensor_image_codec import (
    decode_image_to_tensor,
    encode_named_tensors_to_sheet,
    encode_tensor_to_image,
    format_tensor_sheet_header,
)

__all__ = [
    "DEFAULT_BASE_TOKEN_ID",
    "DEFAULT_FLOATS_PER_SLOT",
    "LogOddsReadoutSpec",
    "build_multislot_datum",
    "build_prompt_with_readout_slots",
    "decode_floats_q10",
    "decode_image_to_tensor",
    "encode_floats_q10",
    "encode_named_tensors_to_sheet",
    "encode_tensor_to_image",
    "encode_vector_q10_inline",
    "extract_multislot_log_odds",
    "format_tensor_sheet_header",
    "readout_single_prefill",
    "verify_q10_tokenization",
]
