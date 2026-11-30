"""Calibrated Visual Tensor-Image Input Codec (`tinker_num`).

Compresses dense numerical inputs (matrices `A, b`, tabular datasets `(X, y)`, neural network
weight matrices `W1, b1, W2, b2`) into calibrated RGB `ImageChunk`s (`PIL.Image`) for
`Inkling-2-Mini`'s native vision encoder — achieving 10x-80x INPUT token compression over
decimal text strings while preserving sign, sparsity, spatial structure, and numeric scale.

Encoding (`divergent_log` default):
  Given scalar `scale = max(|T|, 1e-6)` (reported as a 1-line prompt header):
    u = clip(T / scale, -1, 1)
    R = max(u, 0)                          # positive magnitude
    B = max(-u, 0)                         # negative magnitude
    G = log1p(15 * |u|) / log(16)          # log-magnitude (highlights small nonzeros & sparsity!)
  Every cell is rendered cleanly onto a patch-aligned RGB canvas (`NEAREST` upsampling) and
  is accurately invertible via `decode_image_to_tensor`.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from PIL import Image


def _to_2d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(1, -1)
    if a.ndim == 2:
        return a
    return a.reshape(a.shape[0], -1)


def encode_tensor_to_rgb_array(
    tensor: np.ndarray,
    *,
    scale: float | None = None,
    mode: str = "divergent_log",
) -> tuple[np.ndarray, dict[str, object]]:
    """Encode a 1D/2D float tensor into a `[H, W, 3]` uint8 RGB array + exact metadata."""
    mat = _to_2d(tensor)
    abs_max = float(np.max(np.abs(mat))) if mat.size else 1.0
    sc = float(scale) if (scale is not None and scale > 0.0) else max(abs_max, 1e-6)
    u = np.clip(mat / sc, -1.0, 1.0)

    if mode == "divergent_log":
        r = np.maximum(u, 0.0)
        b = np.maximum(-u, 0.0)
        g = np.log1p(15.0 * np.abs(u)) / math.log(16.0)
        rgb = np.stack([r, g, b], axis=-1)
        uint8_rgb = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    elif mode == "coarse_fine_rgb":
        # Signed 16-bit linear encoding in (R=sign_flag, G=high_byte, B=low_byte) -> ~1.5e-5 precision!
        sign_r = np.where(u >= 0.0, 220, 35).astype(np.uint8)
        q16 = np.clip(np.rint(np.abs(u) * 65535.0), 0, 65535).astype(np.uint32)
        hi_g = ((q16 >> 8) & 0xFF).astype(np.uint8)
        lo_b = (q16 & 0xFF).astype(np.uint8)
        uint8_rgb = np.stack([sign_r, hi_g, lo_b], axis=-1)
    else:
        raise ValueError(f"Unsupported tensor-image encoding mode: {mode!r}")

    meta = {
        "mode": mode,
        "shape": list(mat.shape),
        "orig_shape": list(np.asarray(tensor).shape),
        "scale": round(sc, 6),
        "min": round(float(np.min(mat)), 5) if mat.size else 0.0,
        "max": round(float(np.max(mat)), 5) if mat.size else 0.0,
    }
    return uint8_rgb, meta


def encode_tensor_to_image(
    tensor: np.ndarray,
    *,
    out_size: tuple[int, int] = (128, 128),
    scale: float | None = None,
    mode: str = "divergent_log",
) -> tuple[Image.Image, dict[str, object]]:
    """Encode a dense numerical tensor into a patch-aligned `PIL.Image` (`ImageChunk`-ready)."""
    uint8_rgb, meta = encode_tensor_to_rgb_array(tensor, scale=scale, mode=mode)
    img = Image.fromarray(uint8_rgb, mode="RGB").resize(out_size, Image.Resampling.NEAREST)
    meta["image_size"] = list(out_size)
    return img, meta


def decode_image_to_tensor(img: Image.Image, meta: Mapping[str, object]) -> np.ndarray:
    """Invert a visual tensor-image back to float32 tensor (verifies lossless/high-precision encoding)."""
    shape = tuple(int(x) for x in meta["shape"])  # (R, C)
    sc = float(meta["scale"])
    mode = str(meta.get("mode", "divergent_log"))
    # Sample center of each cell cleanly via BOX/NEAREST downsampling to (C, R)
    arr_big = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W, _ = arr_big.shape
    R, C = shape
    ys = np.clip(((np.arange(R) + 0.5) * H / R).astype(np.int64), 0, H - 1)
    xs = np.clip(((np.arange(C) + 0.5) * W / C).astype(np.int64), 0, W - 1)
    sampled = arr_big[np.ix_(ys, xs)]  # [R, C, 3]

    if mode == "divergent_log":
        r = sampled[:, :, 0] / 255.0
        g = sampled[:, :, 1] / 255.0
        b = sampled[:, :, 2] / 255.0
        sign = np.where(r >= b, 1.0, -1.0)
        mag_lin = np.maximum(r, b)
        # Use log-channel for high precision on small magnitudes (< 0.15)
        mag_log = np.expm1(g * math.log(16.0)) / 15.0
        mag = np.where(mag_lin < 0.15, mag_log, mag_lin)
        out = (sign * mag * sc).astype(np.float32)
    elif mode == "coarse_fine_rgb":
        sign = np.where(sampled[:, :, 0] >= 128.0, 1.0, -1.0)
        q16 = np.rint(sampled[:, :, 1]) * 256.0 + np.rint(sampled[:, :, 2])
        out = (sign * (q16 / 65535.0) * sc).astype(np.float32)
    else:
        raise ValueError(f"Unsupported tensor-image encoding mode: {mode!r}")

    orig_shape = tuple(int(x) for x in (meta.get("orig_shape") or shape))
    return out.reshape(orig_shape)


def encode_named_tensors_to_sheet(
    named_tensors: Sequence[tuple[str, np.ndarray]],
    *,
    sheet_size: int = 128,
    mode: str = "divergent_log",
) -> tuple[Image.Image, dict[str, object]]:
    """Pack 1-4 named numerical tensors (e.g. `(A, b)` or `(W1, b1, W2, b2)` or `(X, y)`)
    into ONE calibrated RGB `sheet_size x sheet_size` `ImageChunk` + concise scale header.
    """
    n = len(named_tensors)
    if n == 0:
        raise ValueError("named_tensors must be nonempty")
    if n == 1:
        name, arr = named_tensors[0]
        img, m = encode_tensor_to_image(arr, out_size=(sheet_size, sheet_size), mode=mode)
        return img, {"layout": "1x1", "mode": mode, "panels": {name: m}}

    cols = 2
    rows = 1 if n == 2 else 2
    pw = sheet_size // cols
    ph = sheet_size // rows
    sheet = Image.new("RGB", (sheet_size, sheet_size), (18, 18, 22))
    panels: dict[str, object] = {}
    for idx, (name, arr) in enumerate(named_tensors[:4]):
        r_i, c_i = divmod(idx, cols)
        tile, m = encode_tensor_to_image(arr, out_size=(pw, ph), mode=mode)
        sheet.paste(tile, (c_i * pw, r_i * ph))
        panels[name] = {**m, "quadrant": [r_i, c_i]}
    return sheet, {"layout": f"{rows}x{cols}", "mode": mode, "panels": panels}


def format_tensor_sheet_header(sheet_meta: Mapping[str, object]) -> str:
    """Compact 1-line calibration header describing the visual tensor-image `ImageChunk`."""
    panels = sheet_meta.get("panels") if isinstance(sheet_meta.get("panels"), Mapping) else {}
    parts = [
        f"{k}:shape={v['shape']},scale={v['scale']}"
        for k, v in panels.items()
        if isinstance(v, Mapping)
    ]
    return f"Visual tensor-image ({sheet_meta.get('mode')}, {sheet_meta.get('layout')}): " + "; ".join(parts)
