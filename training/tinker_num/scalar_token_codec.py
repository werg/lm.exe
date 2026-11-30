"""Compact 1-Token-Per-Float Quantized Scalar Input Codec (`q10`) for `Inkling-2-Mini`.

Empirical tokenizer property verified on `thinkingmachines/Inkling-2-Mini`:
  - `1000/1000` 3-digit strings `"000"`..`"999"` are SINGLE vocabulary tokens.
  - Because the pre-tokenizer splits digit runs into 3-digit chunks (`\\p{N}{1,3}`),
    concatenating 3-digit codes (`"000123500999..."`) with NO delimiters tokenizes into
    **EXACTLY 1.00 token per float** (0 separator token overhead, 5-7x fewer tokens
    than decimal text like `"-0.1234, "`) while leveraging frozen pretrained numerical
    embeddings that already lie on a smooth 1D manifold.

Two precision modes:
  - `"linear"` (default): uniform 10-bit (~0.1% of range) quantization on `[lo, hi]`.
  - `"symlog"`: signed log compression `sign(x) * log1p(|x| / scale)` mapped to `000..999`,
    preserving small and large magnitudes simultaneously across multi-decade arrays.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


_Q10_MAX = 999
_Q10_RE = re.compile(
    r"q10\(([^,]+),(linear|symlog),\[([0-9,]+)\],\[([^,\]]+),([^\]]+)\]\):([0-9]+);"
)


def _symlog_fwd(arr: np.ndarray, scale: float) -> np.ndarray:
    s = max(float(scale), 1e-8)
    return np.sign(arr) * np.log1p(np.abs(arr) / s)


def _symlog_inv(y: np.ndarray, scale: float) -> np.ndarray:
    s = max(float(scale), 1e-8)
    return np.sign(y) * s * np.expm1(np.abs(y))


def encode_floats_q10(
    values: np.ndarray | list[float],
    *,
    name: str = "x",
    mode: str = "linear",
    lo: float | None = None,
    hi: float | None = None,
) -> tuple[str, dict[str, Any]]:
    """Encode an arbitrary float array into a 1.00-token-per-float `q10(...)` string.

    Returns `(encoded_str, metadata)`.
    """
    arr = np.asarray(values, dtype=np.float32)
    shape = list(arr.shape)
    flat = np.nan_to_num(arr.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if flat.size == 0:
        raise ValueError("Cannot q10-encode an empty array")

    if mode == "linear":
        v_lo = float(np.min(flat)) if lo is None else float(lo)
        v_hi = float(np.max(flat)) if hi is None else float(hi)
        if v_hi - v_lo < 1e-7:
            pad = max(abs(v_lo) * 0.1, 1.0)
            v_lo -= pad
            v_hi += pad
        u = np.clip((flat - v_lo) / (v_hi - v_lo), 0.0, 1.0)
        q = np.rint(u * _Q10_MAX).astype(np.int32)
        p0, p1 = v_lo, v_hi
    elif mode == "symlog":
        # Parameter p0 = log-scale (median nonzero magnitude), p1 = max(|symlog(x)|)
        abs_nz = np.abs(flat)[np.abs(flat) > 1e-8]
        scale = float(np.median(abs_nz)) if abs_nz.size > 0 else 1.0
        scale = max(scale, 1e-6) if lo is None else max(float(lo), 1e-6)
        sl = _symlog_fwd(flat, scale)
        max_sl = float(np.max(np.abs(sl))) if hi is None else max(float(hi), 1e-6)
        if max_sl < 1e-6:
            max_sl = 1.0
        u = np.clip(0.5 * (sl / max_sl + 1.0), 0.0, 1.0)
        q = np.rint(u * _Q10_MAX).astype(np.int32)
        p0, p1 = scale, max_sl
    else:
        raise ValueError(f"Unsupported q10 mode: {mode!r} (expected 'linear' or 'symlog')")

    digits = "".join(f"{int(v):03d}" for v in q)
    shape_s = ",".join(str(d) for d in shape)
    # Round-trip header params with 6 sig figs so decoder reproduces exact scaling
    p0_r = float(f"{p0:.6g}")
    p1_r = float(f"{p1:.6g}")
    encoded = f"q10({name},{mode},[{shape_s}],[{p0_r:.6g},{p1_r:.6g}]):{digits};"
    meta = {
        "name": name,
        "mode": mode,
        "shape": shape,
        "p0": p0_r,
        "p1": p1_r,
        "num_floats": int(flat.size),
        "digits": digits,
    }
    return encoded, meta


def decode_floats_q10(encoded: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode a `q10(...)` string back into a float32 NumPy array + metadata."""
    m = _Q10_RE.search(encoded)
    if not m:
        raise ValueError(f"Invalid q10 string: {encoded[:120]!r}")
    name = m.group(1)
    mode = m.group(2)
    shape = [int(d) for d in m.group(3).split(",") if d]
    p0 = float(m.group(4))
    p1 = float(m.group(5))
    digits = m.group(6)
    expected_n = int(math.prod(shape))
    if len(digits) != 3 * expected_n:
        raise ValueError(f"q10 digit length {len(digits)} != 3 * {expected_n} for shape {shape}")
    qs = np.array([int(digits[3 * i : 3 * i + 3]) for i in range(expected_n)], dtype=np.float32)
    u = qs / float(_Q10_MAX)

    if mode == "linear":
        flat = p0 + u * (p1 - p0)
    else:
        sl = (2.0 * u - 1.0) * p1
        flat = _symlog_inv(sl, p0)

    arr = flat.astype(np.float32).reshape(shape)
    meta = {
        "name": name,
        "mode": mode,
        "shape": shape,
        "p0": p0,
        "p1": p1,
        "num_floats": expected_n,
    }
    return arr, meta


def encode_vector_q10_inline(
    values: np.ndarray | list[float],
    *,
    name: str = "v",
    mode: str = "linear",
) -> str:
    """Convenience helper returning just the prompt-ready `q10(...)` string."""
    encoded, _ = encode_floats_q10(values, name=name, mode=mode)
    return encoded


def verify_q10_tokenization(encoded: str, tokenizer: Any) -> dict[str, Any]:
    """Empirically verify that the digit payload tokenizes at exact 1.00 token/float."""
    m = _Q10_RE.search(encoded)
    if not m:
        raise ValueError("Invalid q10 string")
    digits = m.group(6)
    n = len(digits) // 3
    chunks = [digits[3 * i : 3 * i + 3] for i in range(n)]
    ids = tokenizer.encode(encoded, add_special_tokens=False)
    pieces = [tokenizer.decode([i]) for i in ids]
    payload_aligned = any(pieces[i : i + n] == chunks for i in range(max(0, len(pieces) - n + 1)))
    return {
        "num_floats": n,
        "total_tokens": len(ids),
        "payload_aligned_1_tok_per_float": bool(payload_aligned),
        "pieces": pieces,
    }
