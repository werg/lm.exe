#!/usr/bin/env python3
"""Wave 28F: Signal Processing, Spectral DSP (`scipy.signal`) & `ffmpeg` Complex Filtergraphs (100% Real OSS).

Three challenging 100% real-OSS tracks (target: 180 train / 45 eval = 60 train / 15 eval per track):
  1. `dsp-spectral-filter-synth` (60 train / 15 eval) verifier kind: `dsp_spectral_filter`
  2. `ffmpeg-filtergraph-pipeline` (60 train / 15 eval) verifier kind: `ffmpeg_filtergraph`
  3. `dsp-vloop-spectral-debug`    (60 train / 15 eval) verifier kind: `dsp_vloop_spectral`

Exposes:
  - Pure NumPy + PIL spectral/waveform visualizers (zero `matplotlib` dependency):
      `render_waveform_spectrogram_png(...)`, `render_spectrum_comparison_png(...)`
  - `RENDER_SPECTRUM_TOOL_SPEC`, `render_spectrum(...)`, `DspLoopEnv`, `DspStepResult`:
      genuine 2-to-3-turn visual-spectral feedback loop compatible with `VisualLoopEnv` and `TmlV0Renderer`.
  - `verify_wave28f_prediction(row, pred_text=None) -> dict[str, Any]`:
      unified deterministic verifier covering all 3 verifier kinds.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal as py_signal
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import scipy
from scipy import fft as scipy_fft
from scipy import signal as sp_signal

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAIN_MM_DIR = REPO_ROOT / "training" / "tinker_multimodal"
for _p in (str(REPO_ROOT), str(TOOLS_DIR), str(TRAIN_MM_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave23_web_vision_lib as w23  # noqa: E402
from training.tinker_multimodal import visual_loop as vl  # noqa: E402

OSS_DSP_ROOT = Path("/tmp/wave28f_oss_dsp")
OUT_ROOT = REPO_ROOT / "runs" / "wave28f-dsp-ffmpeg"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

# Strictly repo-disjoint OSS repository sets (verified 0 overlap)
TRAIN_REPOS: frozenset[str] = frozenset(
    {
        "mwaskom/seaborn-data",
        "jbrownlee/Datasets",
        "scipy/scipy",
        "bastibe/python-soundfile",
        "mborgerding/kissfft",
        "jiaaro/pydub",
        "kkroening/ffmpeg-python",
        "FFmpeg/FFmpeg",
    }
)

EVAL_REPOS: frozenset[str] = frozenset(
    {
        "vega/vega-datasets",
        "plotly/datasets",
        "librosa/librosa",
        "csteinmetz1/pyloudnorm",
        "endolith/waveform_analysis",
        "fluent-ffmpeg/node-fluent-ffmpeg",
        "PyAV-Org/PyAV",
        "python-pillow/Pillow",
    }
)

assert TRAIN_REPOS.isdisjoint(EVAL_REPOS), "TRAIN_REPOS and EVAL_REPOS must be strictly disjoint!"

REPO_LICENSES: dict[str, str] = {
    "mwaskom/seaborn-data": "BSD-3-Clause",
    "jbrownlee/Datasets": "CC0-1.0",
    "scipy/scipy": "BSD-3-Clause",
    "bastibe/python-soundfile": "BSD-3-Clause",
    "mborgerding/kissfft": "BSD-3-Clause",
    "jiaaro/pydub": "MIT",
    "kkroening/ffmpeg-python": "Apache-2.0",
    "FFmpeg/FFmpeg": "LGPL-2.1",
    "vega/vega-datasets": "BSD-3-Clause",
    "plotly/datasets": "MIT",
    "librosa/librosa": "ISC",
    "csteinmetz1/pyloudnorm": "MIT",
    "endolith/waveform_analysis": "MIT",
    "fluent-ffmpeg/node-fluent-ffmpeg": "MIT",
    "PyAV-Org/PyAV": "BSD-3-Clause",
    "python-pillow/Pillow": "MIT-CMU",
}

WAVE28F_VERIFIER_KINDS = frozenset({"dsp_spectral_filter", "ffmpeg_filtergraph", "dsp_vloop_spectral"})

_COMMIT_CACHE: dict[str, str] = {}


def repo_dir(repo: str) -> Path:
    return OSS_DSP_ROOT / repo.replace("/", "__")


def get_repo_commit(repo: str) -> str:
    if repo in _COMMIT_CACHE:
        return _COMMIT_CACHE[repo]
    d = repo_dir(repo)
    sha = "unknown"
    if d.exists():
        res = subprocess.run(
            ["git", "-C", str(d), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            sha = res.stdout.strip()
    _COMMIT_CACHE[repo] = sha
    return sha


def _stable_seed(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# Pure-NumPy + PIL Spectral & Waveform Visualizers (Zero matplotlib dep!)
# ---------------------------------------------------------------------------

_MAGMA_STOPS = np.array([0.0, 0.22, 0.48, 0.75, 1.0], dtype=np.float32)
_MAGMA_COLORS = np.array(
    [
        [10.0, 12.0, 26.0],     # deep navy-black
        [78.0, 22.0, 118.0],    # violet
        [184.0, 55.0, 118.0],   # magenta-crimson
        [248.0, 140.0, 42.0],   # vivid amber-orange
        [252.0, 250.0, 192.0],  # bright yellow-white
    ],
    dtype=np.float32,
)


def _apply_magma(norm01: np.ndarray) -> np.ndarray:
    v = np.clip(norm01.astype(np.float32), 0.0, 1.0)
    out = np.empty(v.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = np.interp(v, _MAGMA_STOPS, _MAGMA_COLORS[:, c])
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


def _compute_stft_db(
    x: np.ndarray,
    fs: float,
    *,
    nperseg: int | None = None,
    noverlap: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x1 = np.asarray(x, dtype=np.float64).ravel()
    n = len(x1)
    if nperseg is None:
        if n >= 1024:
            nperseg = 256
        elif n >= 384:
            nperseg = 128
        else:
            nperseg = max(32, 1 << int(math.floor(math.log2(max(32, n // 4)))))
    nperseg = min(nperseg, max(16, n))
    if noverlap is None:
        noverlap = int(round(nperseg * 0.75))
    noverlap = min(noverlap, nperseg - 1)
    f, t, Z = sp_signal.stft(x1, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, boundary="zeros")
    mag = np.abs(Z)
    db = 20.0 * np.log10(np.maximum(mag, 1e-9))
    return f, t, db


def _draw_waveform_panel(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: np.ndarray,
    fs: float,
    box: tuple[int, int, int, int],
    *,
    color: tuple[int, int, int] = (72, 220, 255),
    overlay_x: np.ndarray | None = None,
    overlay_color: tuple[int, int, int] = (255, 168, 52),
    label: str = "",
) -> None:
    x0, y0, x1, y1 = box
    w = max(2, x1 - x0)
    h = max(2, y1 - y0)
    draw.rectangle([x0, y0, x1, y1], fill=(16, 20, 32), outline=(58, 68, 90))
    mid_y = y0 + h // 2
    draw.line([(x0 + 1, mid_y), (x1 - 1, mid_y)], fill=(42, 50, 68), width=1)

    arr = np.asarray(x, dtype=np.float64).ravel()
    scale = float(np.max(np.abs(arr))) if arr.size else 1.0
    if overlay_x is not None and overlay_x.size:
        scale = max(scale, float(np.max(np.abs(overlay_x))))
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0

    def _plot_series(sig: np.ndarray, col: tuple[int, int, int]) -> None:
        n = len(sig)
        if n < 2:
            return
        usable_h = (h - 10) * 0.46
        if n <= w:
            pts = []
            for i in range(n):
                px = x0 + 2 + int(round(i / max(n - 1, 1) * (w - 4)))
                py = int(round(mid_y - np.clip(sig[i] / scale, -1.0, 1.0) * usable_h))
                pts.append((px, py))
            draw.line(pts, fill=col, width=1)
        else:
            # Min-max envelope per pixel column prevents aliasing on high-freq signals
            prev_mid = None
            for px_i in range(w - 4):
                i0 = int(px_i * n / (w - 4))
                i1 = max(i0 + 1, int((px_i + 1) * n / (w - 4)))
                seg = sig[i0:i1]
                lo = float(np.min(seg)) / scale
                hi = float(np.max(seg)) / scale
                py_hi = int(round(mid_y - np.clip(hi, -1.0, 1.0) * usable_h))
                py_lo = int(round(mid_y - np.clip(lo, -1.0, 1.0) * usable_h))
                px = x0 + 2 + px_i
                draw.line([(px, py_hi), (px, py_lo)], fill=col, width=1)
                cmid = (py_hi + py_lo) // 2
                if prev_mid is not None:
                    draw.line([(px - 1, prev_mid), (px, cmid)], fill=col, width=1)
                prev_mid = cmid

    _plot_series(arr, color)
    if overlay_x is not None:
        _plot_series(np.asarray(overlay_x, dtype=np.float64).ravel(), overlay_color)
    if label:
        vl._draw_label_pill(draw, x0 + 5, y0 + 4, label)


def render_waveform_spectrogram_png(
    x: np.ndarray,
    fs: float,
    out_path: Path,
    *,
    title: str = "INPUT SIGNAL",
    width: int = 512,
    height: int = 256,
) -> Path:
    """Render a clean 512x256 pure-NumPy+PIL Waveform + STFT Spectrogram + Welch PSD diagnostic PNG."""
    x1 = np.asarray(x, dtype=np.float64).ravel()
    canvas = Image.new("RGB", (width, height), (12, 15, 24))
    draw = ImageDraw.Draw(canvas)

    # Top panel: Time-domain waveform (504 x 78)
    dur_s = len(x1) / max(float(fs), 1e-9)
    wf_label = f"{title} | fs={fs:g}Hz N={len(x1)} T={dur_s:.3g}s"
    _draw_waveform_panel(canvas, draw, x1, fs, (4, 4, width - 4, 82), label=wf_label)

    # Bottom-left: STFT Spectrogram (336 x 164)
    spec_x0, spec_y0, spec_x1, spec_y1 = 4, 88, 344, height - 4
    sw, sh = spec_x1 - spec_x0, spec_y1 - spec_y0
    f, _t, db = _compute_stft_db(x1, fs)
    db_max = float(np.max(db)) if db.size else 0.0
    db_min = db_max - 65.0
    norm = np.clip((db - db_min) / max(db_max - db_min, 1e-6), 0.0, 1.0)
    # Flip vertical so f=0 is at bottom and Nyquist=fs/2 is at top
    rgb = _apply_magma(norm[::-1, :])
    spec_im = Image.fromarray(rgb, mode="RGB").resize((sw - 2, sh - 2), Image.Resampling.BILINEAR)
    draw.rectangle([spec_x0, spec_y0, spec_x1, spec_y1], outline=(58, 68, 90))
    canvas.paste(spec_im, (spec_x0 + 1, spec_y0 + 1))

    # Subtle frequency gridlines & labels at 0, fs/4, fs/2
    for frac, flbl in ((0.25, f"{fs * 0.375:g}Hz"), (0.5, f"{fs * 0.25:g}Hz"), (0.75, f"{fs * 0.125:g}Hz")):
        gy = spec_y0 + 1 + int(round(frac * (sh - 2)))
        draw.line([(spec_x0 + 1, gy), (spec_x1 - 1, gy)], fill=(95, 110, 138), width=1)
        draw.text((spec_x0 + 4, gy - 11), flbl, fill=(225, 232, 245))
    vl._draw_label_pill(draw, spec_x0 + 5, spec_y0 + 4, f"STFT (0..{fs/2:g}Hz)")

    # Bottom-right: Welch PSD (160 x 164), vertical freq axis aligned with spectrogram!
    psd_x0, psd_y0, psd_x1, psd_y1 = 350, 88, width - 4, height - 4
    pw, ph = psd_x1 - psd_x0, psd_y1 - psd_y0
    draw.rectangle([psd_x0, psd_y0, psd_x1, psd_y1], fill=(16, 20, 32), outline=(58, 68, 90))
    nper = min(512, max(64, len(x1) // 2))
    fw, pxx = sp_signal.welch(x1, fs=fs, window="hann", nperseg=min(nper, len(x1)))
    psd_db = 10.0 * np.log10(np.maximum(pxx, 1e-18))
    pmax = float(np.max(psd_db)) if psd_db.size else 0.0
    pmin = pmax - 65.0
    pnorm = np.clip((psd_db - pmin) / max(pmax - pmin, 1e-6), 0.0, 1.0)
    # Ignore DC bin 0 for dominant non-DC peak marker
    peak_idx = int(np.argmax(pxx[1:]) + 1) if len(pxx) > 1 else 0
    peak_hz = float(fw[peak_idx]) if len(fw) else 0.0
    pts = []
    for i in range(len(fw)):
        py = psd_y1 - 2 - int(round((fw[i] / max(fs / 2.0, 1e-9)) * (ph - 4)))
        px = psd_x0 + 4 + int(round(pnorm[i] * (pw - 10)))
        pts.append((px, py))
        draw.line([(psd_x0 + 2, py), (px, py)], fill=(38, 86, 128), width=1)
    if len(pts) >= 2:
        draw.line(pts, fill=(92, 230, 255), width=2)
    # Highlight peak frequency in amber
    pk_y = psd_y1 - 2 - int(round((peak_hz / max(fs / 2.0, 1e-9)) * (ph - 4)))
    draw.line([(psd_x0 + 2, pk_y), (psd_x1 - 2, pk_y)], fill=(255, 178, 56), width=1)
    vl._draw_label_pill(draw, psd_x0 + 5, psd_y0 + 4, f"PSD pk={peak_hz:.1f}Hz")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256).save(out_path, format="PNG", optimize=True)
    return out_path


def render_spectrum_comparison_png(
    y_target: np.ndarray,
    y_cand: np.ndarray,
    fs: float,
    out_path: Path,
    *,
    panel_w: int = 212,
    panel_h: int = 164,
    wave_h: int = 62,
    border: int = 3,
) -> Path:
    """Render `TARGET | CANDIDATE | 3x DIFF` STFT spectrogram comparison + zoomed waveform overlay PNG."""
    yt = np.asarray(y_target, dtype=np.float64).ravel()
    yc = np.asarray(y_cand, dtype=np.float64).ravel()
    n = min(len(yt), len(yc))
    if len(yc) != len(yt):
        # Pad or trim candidate to target length for aligned visual comparison
        yc_aligned = np.zeros_like(yt)
        yc_aligned[:n] = yc[:n]
        yc = yc_aligned

    f_t, _tt, db_t = _compute_stft_db(yt, fs)
    _f_c, _tc, db_c = _compute_stft_db(yc, fs)

    ref_max = float(np.max(db_t)) if db_t.size else 0.0
    ref_min = ref_max - 65.0
    denom = max(ref_max - ref_min, 1e-6)
    norm_t = np.clip((db_t - ref_min) / denom, 0.0, 1.0)[::-1, :]
    norm_c = np.clip((db_c - ref_min) / denom, 0.0, 1.0)[::-1, :]

    rgb_t = _apply_magma(norm_t)
    rgb_c = _apply_magma(norm_c)
    # 3x-amplified dB-spectrum difference heatmap (exact match = dark slate, spectral error = orange-yellow)
    diff_mag = np.clip(np.abs(norm_c - norm_t) * 3.0, 0.0, 1.0)
    stops = np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32)
    colors = np.array(
        [[16.0, 18.0, 28.0], [150.0, 32.0, 110.0], [240.0, 115.0, 25.0], [255.0, 248.0, 170.0]],
        dtype=np.float32,
    )
    rgb_d = np.empty(diff_mag.shape + (3,), dtype=np.float32)
    for ch in range(3):
        rgb_d[:, :, ch] = np.interp(diff_mag, stops, colors[:, ch])
    rgb_d_u8 = np.clip(rgb_d + 0.5, 0.0, 255.0).astype(np.uint8)

    out_w = 3 * panel_w + 4 * border
    out_h = panel_h + wave_h + 3 * border
    canvas = Image.new("RGB", (out_w, out_h), (28, 34, 48))
    draw = ImageDraw.Draw(canvas)

    panels = [
        ("TARGET", rgb_t),
        ("CANDIDATE", rgb_c),
        ("3x DIFF", rgb_d_u8),
    ]
    for idx, (lbl, arr) in enumerate(panels):
        px0 = border + idx * (panel_w + border)
        py0 = border
        im_p = Image.fromarray(arr, mode="RGB").resize((panel_w, panel_h), Image.Resampling.BILINEAR)
        canvas.paste(im_p, (px0, py0))
        # Horizontal frequency reference ticks at fs/4 and fs/8, 3fs/8
        for frac in (0.25, 0.5, 0.75):
            gy = py0 + int(round(frac * panel_h))
            draw.line([(px0, gy), (px0 + panel_w - 1, gy)], fill=(95, 110, 138), width=1)
        vl._draw_label_pill(draw, px0 + 5, py0 + 5, lbl)
        if idx == 0:
            draw.text((px0 + 4, py0 + panel_h - 14), "0Hz", fill=(230, 235, 245))
            draw.text((px0 + 4, py0 + panel_h // 2 - 11), f"{fs*0.25:g}Hz", fill=(230, 235, 245))

    # Bottom strip: zoomed waveform overlay (center 256 samples) so phase lag is unmistakably visible!
    win = min(256, len(yt))
    s0 = max(0, (len(yt) - win) // 2)
    _draw_waveform_panel(
        canvas,
        draw,
        yt[s0 : s0 + win],
        fs,
        (border, panel_h + 2 * border, out_w - border, out_h - border),
        color=(72, 220, 255),
        overlay_x=yc[s0 : s0 + win],
        overlay_color=(255, 168, 52),
        label=f"WAVEFORM OVERLAY (cyan=TARGET, amber=CAND, center {win} samples)",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256).save(out_path, format="PNG", optimize=True)
    return out_path


# ---------------------------------------------------------------------------
# DSP Metrics (SNR dB, RMSE, Spectral L1, Band Errors, Phase Lag)
# ---------------------------------------------------------------------------


def compute_dsp_metrics(y_ref: np.ndarray, y_cand: np.ndarray, fs: float) -> dict[str, Any]:
    yt = np.asarray(y_ref, dtype=np.float64).ravel()
    yc = np.asarray(y_cand, dtype=np.float64).ravel()
    if yt.shape != yc.shape:
        return {
            "shape_match": False,
            "ref_len": int(len(yt)),
            "cand_len": int(len(yc)),
            "snr_db": -100.0,
            "rmse": 1e6,
            "spectral_l1": 1.0,
            "fft_rel_l2": 1.0,
            "peak_freq_err_hz": float(fs / 2.0),
            "phase_lag_samples": 0,
            "band_errors_db": {"low": 60.0, "mid": 60.0, "high": 60.0},
        }
    if not np.all(np.isfinite(yc)):
        return {
            "shape_match": True,
            "ref_len": int(len(yt)),
            "cand_len": int(len(yc)),
            "snr_db": -100.0,
            "rmse": 1e6,
            "spectral_l1": 1.0,
            "fft_rel_l2": 1.0,
            "peak_freq_err_hz": float(fs / 2.0),
            "phase_lag_samples": 0,
            "band_errors_db": {"low": 60.0, "mid": 60.0, "high": 60.0},
            "error": "non_finite_output",
        }

    err = yc - yt
    sig_pow = float(np.sum(yt ** 2))
    err_pow = float(np.sum(err ** 2))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    if err_pow <= 1e-24:
        snr_db = 120.0
    elif sig_pow <= 1e-24:
        snr_db = -60.0
    else:
        snr_db = float(min(120.0, max(-60.0, 10.0 * math.log10(sig_pow / err_pow))))

    # FFT magnitude accuracy & peak frequency error
    win = np.hanning(len(yt))
    ft = np.abs(np.fft.rfft(yt * win))
    fc = np.abs(np.fft.rfft(yc * win))
    freqs = np.fft.rfftfreq(len(yt), d=1.0 / fs)
    fft_rel_l2 = float(np.linalg.norm(fc - ft) / max(float(np.linalg.norm(ft)), 1e-12))

    # Dominant non-DC peak frequency error
    if len(ft) > 2:
        pk_t = float(freqs[1 + int(np.argmax(ft[1:]))])
        pk_c = float(freqs[1 + int(np.argmax(fc[1:]))])
        peak_freq_err_hz = abs(pk_c - pk_t)
    else:
        peak_freq_err_hz = 0.0

    # Normalized STFT dB L1
    _f, _t, db_t = _compute_stft_db(yt, fs)
    _f2, _t2, db_c = _compute_stft_db(yc, fs)
    ref_max = float(np.max(db_t)) if db_t.size else 0.0
    norm_t = np.clip((db_t - (ref_max - 65.0)) / 65.0, 0.0, 1.0)
    norm_c = np.clip((db_c - (ref_max - 65.0)) / 65.0, 0.0, 1.0)
    spectral_l1 = float(np.mean(np.abs(norm_c - norm_t)))

    # 3-band energy error in dB (low: 0..fs/8, mid: fs/8..fs/4, high: fs/4..fs/2)
    nyq = fs / 2.0
    band_errors_db: dict[str, float] = {}
    for bname, f_lo, f_hi in (
        ("low", 0.0, nyq * 0.25),
        ("mid", nyq * 0.25, nyq * 0.55),
        ("high", nyq * 0.55, nyq * 1.01),
    ):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if np.any(mask):
            et = float(np.sum(ft[mask] ** 2)) + 1e-18
            ec = float(np.sum(fc[mask] ** 2)) + 1e-18
            band_errors_db[bname] = round(10.0 * math.log10(ec / et), 2)
        else:
            band_errors_db[bname] = 0.0

    # Cross-correlation phase lag in samples (positive => candidate lags behind target)
    max_lag = min(64, len(yt) // 8)
    phase_lag = 0
    if max_lag >= 1 and float(np.std(yt)) > 1e-9 and float(np.std(yc)) > 1e-9:
        yt0 = yt - np.mean(yt)
        yc0 = yc - np.mean(yc)
        best_lag = 0
        best_corr = -1e18
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                c = float(np.dot(yt0[: len(yt0) - lag], yc0[lag:]))
            else:
                c = float(np.dot(yt0[-lag:], yc0[: len(yc0) + lag]))
            if c > best_corr:
                best_corr = c
                best_lag = lag
        phase_lag = int(best_lag)

    return {
        "shape_match": True,
        "ref_len": int(len(yt)),
        "cand_len": int(len(yc)),
        "snr_db": round(snr_db, 3),
        "rmse": round(rmse, 6),
        "spectral_l1": round(spectral_l1, 6),
        "fft_rel_l2": round(fft_rel_l2, 6),
        "peak_freq_err_hz": round(peak_freq_err_hz, 3),
        "phase_lag_samples": phase_lag,
        "band_errors_db": band_errors_db,
    }


# ---------------------------------------------------------------------------
# Sandboxed Python DSP Executor
# ---------------------------------------------------------------------------

_ALLOWED_IMPORT_PREFIXES = (
    "numpy",
    "scipy",
    "math",
    "fractions",
    "statistics",
    "json",
    "collections",
    "functools",
    "itertools",
)

_FORBIDDEN_AST_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "input",
        "os",
        "sys",
        "subprocess",
        "socket",
        "pathlib",
        "shutil",
        "importlib",
        "ctypes",
    }
)


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    s = str(text).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        cand = m.group(1).strip()
        if cand:
            return cand
    return s


def _validate_dsp_ast(code: str) -> None:
    tree = ast.parse(code, filename="<wave28f_dsp>")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if not any(mod == p or mod.startswith(p + ".") for p in _ALLOWED_IMPORT_PREFIXES):
                    raise ValueError(f"Forbidden import: {mod}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if not any(mod == p or mod.startswith(p + ".") for p in _ALLOWED_IMPORT_PREFIXES):
                raise ValueError(f"Forbidden import-from: {mod}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_AST_NAMES:
                raise ValueError(f"Forbidden identifier in DSP code: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise ValueError(f"Forbidden dunder attribute: {node.attr}")


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level != 0:
        raise ImportError("Relative imports are not allowed in DSP sandbox")
    if not any(name == p or name.startswith(p + ".") for p in _ALLOWED_IMPORT_PREFIXES):
        raise ImportError(f"Forbidden module in DSP sandbox: {name}")
    return __import__(name, globals_, locals_, fromlist, level)


class _ExecTimeoutError(TimeoutError):
    pass


def exec_dsp_code(
    code: str,
    *,
    entry_name: str,
    args: tuple[Any, ...],
    timeout_sec: int = 8,
) -> dict[str, Any]:
    """Execute candidate Python DSP code in a clean restricted sandbox."""
    src = extract_python_code(code)
    if not src:
        return {"ok": False, "error": "empty_code"}
    try:
        _validate_dsp_ast(src)
    except SyntaxError as exc:
        return {"ok": False, "error": f"SyntaxError: {exc}"}
    except Exception as exc:
        return {"ok": False, "error": f"SandboxError: {exc}"}

    safe_builtins = {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "complex": complex,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "pow": pow,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "RuntimeError": RuntimeError,
    }
    ns: dict[str, Any] = {
        "__builtins__": safe_builtins,
        "np": np,
        "numpy": np,
        "scipy": scipy,
        "signal": sp_signal,
        "fft": scipy_fft,
        "math": math,
        "Fraction": Fraction,
    }

    def _alarm_handler(_signum: int, _frame: Any) -> None:
        raise _ExecTimeoutError(f"DSP execution exceeded {timeout_sec}s timeout")

    prev_handler = None
    use_alarm = hasattr(py_signal, "SIGALRM")
    try:
        if use_alarm:
            try:
                prev_handler = py_signal.signal(py_signal.SIGALRM, _alarm_handler)
                py_signal.alarm(timeout_sec)
            except ValueError:
                use_alarm = False
        exec(compile(src, "<wave28f_dsp>", "exec"), ns)
        fn = ns.get(entry_name)
        if not callable(fn):
            return {"ok": False, "error": f"Missing callable `{entry_name}`"}
        # Copy array arguments so candidate cannot mutate caller arrays in place
        safe_args = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)
        res = fn(*safe_args)
        return {"ok": True, "result": res}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if use_alarm:
            py_signal.alarm(0)
            if prev_handler is not None:
                py_signal.signal(py_signal.SIGALRM, prev_handler)


# ---------------------------------------------------------------------------
# Safe FFmpeg Execution, ffprobe, Frame Extraction & PCM Decoding
# ---------------------------------------------------------------------------

_SHELL_META_RE = re.compile(r"[;&|`$<>\\n\r]")


def extract_ffmpeg_command(text: str) -> str:
    """Extract a single `ffmpeg ...` CLI command from fenced markdown or raw text."""
    if not text:
        return ""
    s = str(text).strip()
    m = re.search(r"```(?:bash|sh|shell|zsh|ffmpeg)?\s*\n(.*?)```", s, flags=re.S | re.I)
    if m:
        s = m.group(1).strip()
    # Join backslash-newline continuations
    s = re.sub(r"\\\s*\n\s*", " ", s)
    # Pick the line starting with ffmpeg if multiple lines exist
    lines = [ln.strip() for ln in s.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    for ln in lines:
        if ln.startswith("ffmpeg ") or ln == "ffmpeg":
            return ln
    return lines[0] if lines else ""


def _validate_and_prepare_ffmpeg_argv(
    cmd_str: str,
    allowed_inputs: set[str],
    expected_output: str,
) -> tuple[list[str] | None, str | None]:
    if not cmd_str:
        return None, "empty_ffmpeg_command"
    if any(ch in cmd_str for ch in ("`", "$(", "\n", "\r")):
        return None, "forbidden_shell_syntax"
    try:
        tokens = shlex.split(cmd_str)
    except ValueError as exc:
        return None, f"shlex_parse_error:{exc}"
    if not tokens or Path(tokens[0]).name != "ffmpeg":
        return None, "command_must_start_with_ffmpeg"

    # Reject shell control operators or path traversal or remote URLs
    forbidden_tokens = {";", "&&", "||", "|", ">", ">>", "<", "2>", "2>&1"}
    for tok in tokens[1:]:
        if tok in forbidden_tokens:
            return None, f"forbidden_shell_operator:{tok}"
        if ".." in tok and ("/" in tok or tok == ".."):
            return None, f"path_traversal_forbidden:{tok}"
        if re.match(r"^(https?|ftp|rtsp|rtmp|tcp|udp|pipe|file)://", tok, flags=re.I):
            return None, f"network_protocol_forbidden:{tok}"

    # Verify every `-i <arg>` is an allowed workspace input filename (or lavfi virtual source if allowed)
    i = 1
    while i < len(tokens):
        if tokens[i] == "-i":
            if i + 1 >= len(tokens):
                return None, "dangling_-i_flag"
            in_arg = tokens[i + 1]
            if "/" in in_arg or "\\" in in_arg or in_arg not in allowed_inputs:
                return None, f"unauthorized_input:{in_arg}; allowed={sorted(allowed_inputs)}"
            i += 2
            continue
        i += 1

    # Output path must be the last token and match expected_output
    out_tok = tokens[-1]
    if out_tok != expected_output:
        return None, f"output_filename_mismatch: got {out_tok!r}, expected {expected_output!r}"

    # Normalize safe non-interactive flags
    clean = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-protocol_whitelist", "file"]
    skip_next = False
    for idx, tok in enumerate(tokens[1:], start=1):
        if skip_next:
            skip_next = False
            continue
        if tok in ("-y", "-n", "-nostdin", "-hide_banner"):
            continue
        if tok in ("-loglevel", "-v", "-protocol_whitelist"):
            skip_next = True
            continue
        clean.append(tok)
    return clean, None


def ffprobe_file(path: Path) -> dict[str, Any]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr.strip() or f"ffprobe_exit_{res.returncode}"}
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    dur = float(fmt.get("duration") or 0.0)
    out: dict[str, Any] = {
        "ok": True,
        "duration": round(dur, 4),
        "num_video": len(v_streams),
        "num_audio": len(a_streams),
    }
    if v_streams:
        vs = v_streams[0]
        fr_str = str(vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "0/1")
        try:
            num, den = fr_str.split("/")
            fps = float(num) / max(float(den), 1.0)
        except Exception:
            fps = 0.0
        out["video"] = {
            "codec": str(vs.get("codec_name") or ""),
            "width": int(vs.get("width") or 0),
            "height": int(vs.get("height") or 0),
            "pix_fmt": str(vs.get("pix_fmt") or ""),
            "fps": round(fps, 3),
        }
    if a_streams:
        as_ = a_streams[0]
        out["audio"] = {
            "codec": str(as_.get("codec_name") or ""),
            "sample_rate": int(as_.get("sample_rate") or 0),
            "channels": int(as_.get("channels") or 0),
        }
    return out


def extract_video_frames(video_path: Path, timestamps: list[float]) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    with tempfile.TemporaryDirectory(prefix="w28f_frm_") as td:
        for idx, ts in enumerate(timestamps):
            out_png = Path(td) / f"f{idx}.png"
            cmd = [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{max(0.0, float(ts)):.4f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                str(out_png),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if r.returncode != 0 or not out_png.exists():
                raise RuntimeError(f"Failed to extract frame at t={ts}: {r.stderr.strip()}")
            with Image.open(out_png) as im:
                frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    return frames


def decode_audio_f32(audio_path: Path, *, sample_rate: int, channels: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(int(sample_rate)),
        "-ac",
        str(int(channels)),
        "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=12)
    if r.returncode != 0:
        raise RuntimeError(f"Failed to decode audio: {r.stderr.decode('utf-8', errors='ignore').strip()}")
    arr = np.frombuffer(r.stdout, dtype=np.float32).astype(np.float64)
    if channels > 1:
        n_frames = len(arr) // channels
        arr = arr[: n_frames * channels].reshape(n_frames, channels)
    return arr


def make_frame_strip_png(frames: list[np.ndarray], labels: list[str], out_path: Path, *, border: int = 2) -> Path:
    """Pack 1..N video check frames horizontally into a single compact reference PNG."""
    assert len(frames) == len(labels) and len(frames) >= 1
    h0, w0 = frames[0].shape[:2]
    out_w = len(frames) * w0 + (len(frames) + 1) * border
    out_h = h0 + 2 * border
    canvas = Image.new("RGB", (out_w, out_h), (24, 30, 42))
    draw = ImageDraw.Draw(canvas)
    for i, (frm, lbl) in enumerate(zip(frames, labels)):
        u8 = vl._resize_u8(frm, w0, h0)
        x0 = border + i * (w0 + border)
        canvas.paste(Image.fromarray(u8, mode="RGB"), (x0, border))
        vl._draw_label_pill(draw, x0 + 4, border + 4, lbl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=256).save(out_path, format="PNG", optimize=True)
    return out_path


def run_ffmpeg_sandboxed(
    cmd_str: str,
    input_map: dict[str, str],
    expected_output: str,
    *,
    timeout_sec: int = 15,
) -> dict[str, Any]:
    """Run candidate `ffmpeg` CLI command in an isolated temporary working directory."""
    argv, err = _validate_and_prepare_ffmpeg_argv(cmd_str, set(input_map.keys()), expected_output)
    if err is not None or argv is None:
        return {"ok": False, "error": err or "invalid_ffmpeg_cmd"}

    td_obj = tempfile.TemporaryDirectory(prefix="w28f_ff_")
    td = Path(td_obj.name)
    try:
        for fname, rel_src in input_map.items():
            src_p = w23.resolve_repo_path(rel_src)
            shutil.copy2(src_p, td / fname)
        res = subprocess.run(argv, cwd=str(td), capture_output=True, text=True, timeout=timeout_sec)
        out_file = td / expected_output
        if res.returncode != 0 or not out_file.exists() or out_file.stat().st_size == 0:
            td_obj.cleanup()
            return {
                "ok": False,
                "returncode": int(res.returncode),
                "stderr": (res.stderr or "")[:600],
                "error": f"ffmpeg_failed_rc_{res.returncode}",
            }
        return {"ok": True, "out_path": out_file, "tmpdir_obj": td_obj, "stderr": (res.stderr or "")[:300]}
    except subprocess.TimeoutExpired:
        td_obj.cleanup()
        return {"ok": False, "error": "ffmpeg_timeout"}
    except Exception as exc:
        td_obj.cleanup()
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Unified Deterministic Verifier (`verify_wave28f_prediction`)
# ---------------------------------------------------------------------------


def _extract_final_assistant_text(row: dict[str, Any]) -> str:
    for msg in reversed(row.get("messages") or []):
        if msg.get("role") == "assistant":
            return vl._extract_text_from_message_or_str(msg)
    return ""


def _verify_dsp_dict_result(cand: Any, ref_dict: dict[str, Any], tolerances: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cand, dict):
        return {"passed": False, "score": 0.0, "error": f"expected_dict_got_{type(cand).__name__}"}

    checks: dict[str, Any] = {}
    n_pass = 0
    n_total = 0

    for key, ref_val in ref_dict.items():
        n_total += 1
        if key not in cand:
            checks[key] = {"passed": False, "error": "missing_key"}
            continue
        cval = cand[key]
        tol = tolerances.get(key, 1e-2)
        if isinstance(ref_val, list):
            if not isinstance(cval, (list, tuple, np.ndarray)):
                checks[key] = {"passed": False, "error": "expected_list"}
                continue
            clist = [float(v) for v in cval]
            rlist = [float(v) for v in ref_val]
            if key == "peak_indices":
                # Match sorted peak indices within +/- tol samples (F1 == 1.0 required)
                tol_s = float(tol)
                matched = 0
                used = set()
                for rv in rlist:
                    for j, cv in enumerate(clist):
                        if j not in used and abs(cv - rv) <= tol_s:
                            matched += 1
                            used.add(j)
                            break
                prec = matched / max(len(clist), 1)
                rec = matched / max(len(rlist), 1)
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                ok = bool(f1 >= 0.999 and len(clist) == len(rlist))
                checks[key] = {"passed": ok, "f1": round(f1, 4), "got": clist, "ref": rlist}
            else:
                if len(clist) != len(rlist):
                    checks[key] = {"passed": False, "error": f"len_mismatch:{len(clist)}!={len(rlist)}"}
                    continue
                max_err = max((abs(a - b) for a, b in zip(clist, rlist)), default=0.0)
                ok = bool(max_err <= float(tol))
                checks[key] = {"passed": ok, "max_err": round(max_err, 6), "tol": float(tol)}
            if ok:
                n_pass += 1
        else:
            try:
                cv_f = float(cval)
                rv_f = float(ref_val)
                if not math.isfinite(cv_f):
                    checks[key] = {"passed": False, "error": "non_finite"}
                    continue
                err = abs(cv_f - rv_f)
                ok = bool(err <= float(tol))
                checks[key] = {"passed": ok, "err": round(err, 6), "tol": float(tol), "got": round(cv_f, 5), "ref": round(rv_f, 5)}
                if ok:
                    n_pass += 1
            except Exception as exc:
                checks[key] = {"passed": False, "error": str(exc)}

    score = n_pass / max(n_total, 1)
    passed = bool(n_pass == n_total and n_total > 0)
    return {
        "passed": passed,
        "score": round(float(score), 6),
        "n_pass": n_pass,
        "n_total": n_total,
        "checks": checks,
    }


def _verify_dsp_waveform_or_dict(verifier: dict[str, Any], raw_text: str) -> dict[str, Any]:
    x = np.load(w23.resolve_repo_path(verifier["input_npy"])).astype(np.float64)
    fs = float(verifier["fs"])
    entry_name = str(verifier.get("entry_name") or "process_signal")
    extra_args: list[Any] = [x, fs]
    if verifier.get("template_npy"):
        tpl = np.load(w23.resolve_repo_path(verifier["template_npy"])).astype(np.float64)
        extra_args.append(tpl)

    ex = exec_dsp_code(raw_text, entry_name=entry_name, args=tuple(extra_args))
    if not ex.get("ok"):
        return {
            "passed": False,
            "score": 0.0,
            "snr_db": -100.0,
            "rmse": 1e6,
            "spectral_l1": 1.0,
            "error": str(ex.get("error") or "exec_failed"),
        }

    output_mode = str(verifier.get("output_mode") or "waveform")
    if output_mode == "dict":
        return _verify_dsp_dict_result(ex["result"], verifier["ref_dict"], verifier.get("tolerances") or {})

    # Waveform verification
    y_ref = np.load(w23.resolve_repo_path(verifier["target_npy"])).astype(np.float64)
    out_fs = float(verifier.get("output_fs") or fs)
    try:
        y_cand = np.asarray(ex["result"], dtype=np.float64).ravel()
    except Exception as exc:
        return {"passed": False, "score": 0.0, "snr_db": -100.0, "error": f"array_cast_error:{exc}"}

    m = compute_dsp_metrics(y_ref, y_cand, out_fs)
    min_snr = float(verifier.get("min_snr_db", 35.0))
    max_rmse = float(verifier.get("max_rmse", 1e-3))
    max_fft_l2 = float(verifier.get("max_fft_rel_l2", 0.03))
    max_spec_l1 = float(verifier.get("max_spectral_l1", 0.04))

    if not m["shape_match"] or m.get("error"):
        return {"passed": False, "score": 0.0, **m}

    passed = bool(
        (m["snr_db"] >= min_snr or m["rmse"] <= max_rmse)
        and m["fft_rel_l2"] <= max_fft_l2
        and m["spectral_l1"] <= max_spec_l1
    )
    # Smooth partial credit in [0, 1]
    snr_frac = max(0.0, min(1.0, (m["snr_db"] + 5.0) / (min_snr + 5.0)))
    spec_frac = max(0.0, min(1.0, 1.0 - m["spectral_l1"] / 0.35))
    score = 0.65 * snr_frac + 0.35 * spec_frac
    if passed:
        score = max(score, 0.95)
        if m["snr_db"] >= 55.0 and m["spectral_l1"] <= 0.005:
            score = 1.0
    return {
        "passed": passed,
        "score": round(float(score), 6),
        "min_snr_db": min_snr,
        "max_rmse": max_rmse,
        **m,
    }


def _verify_ffmpeg_filtergraph(verifier: dict[str, Any], raw_text: str) -> dict[str, Any]:
    cmd_str = extract_ffmpeg_command(raw_text)
    if not cmd_str:
        return {"passed": False, "score": 0.0, "error": "missing_ffmpeg_command"}

    # Require `-filter_complex` when specified by task
    if verifier.get("require_filter_complex", True) and "-filter_complex" not in cmd_str and "-lavfi" not in cmd_str:
        return {"passed": False, "score": 0.0, "error": "missing_filter_complex_flag"}

    run_res = run_ffmpeg_sandboxed(cmd_str, verifier["input_map"], verifier["expected_output"])
    if not run_res.get("ok"):
        return {
            "passed": False,
            "score": 0.0,
            "error": str(run_res.get("error") or "ffmpeg_failed"),
            "stderr": str(run_res.get("stderr") or ""),
        }

    td_obj = run_res["tmpdir_obj"]
    out_path: Path = run_res["out_path"]
    try:
        probe = ffprobe_file(out_path)
        if not probe.get("ok"):
            return {"passed": False, "score": 0.0, "error": f"ffprobe_failed:{probe.get('error')}"}

        ref_probe = verifier["ref_probe"]
        meta_errs: list[str] = []

        # Check duration
        dur_tol = float(verifier.get("duration_tol", 0.15))
        if abs(probe["duration"] - float(ref_probe["duration"])) > dur_tol:
            meta_errs.append(f"duration:{probe['duration']}!={ref_probe['duration']}")

        # Check video stream metadata
        if ref_probe.get("num_video", 0) > 0:
            if probe.get("num_video", 0) < 1:
                meta_errs.append("missing_video_stream")
            else:
                rv, cv = ref_probe["video"], probe["video"]
                if cv["width"] != rv["width"] or cv["height"] != rv["height"]:
                    meta_errs.append(f"res:{cv['width']}x{cv['height']}!={rv['width']}x{rv['height']}")
                if verifier.get("check_pix_fmt") and cv["pix_fmt"] != rv["pix_fmt"]:
                    meta_errs.append(f"pix_fmt:{cv['pix_fmt']}!={rv['pix_fmt']}")
                if verifier.get("check_fps") and abs(cv["fps"] - rv["fps"]) > 1.0:
                    meta_errs.append(f"fps:{cv['fps']}!={rv['fps']}")

        # Check audio stream metadata
        if ref_probe.get("num_audio", 0) > 0:
            if probe.get("num_audio", 0) < 1:
                meta_errs.append("missing_audio_stream")
            else:
                ra, ca = ref_probe["audio"], probe["audio"]
                if ca["sample_rate"] != ra["sample_rate"]:
                    meta_errs.append(f"sample_rate:{ca['sample_rate']}!={ra['sample_rate']}")
                if ca["channels"] != ra["channels"]:
                    meta_errs.append(f"channels:{ca['channels']}!={ra['channels']}")

        video_metrics: dict[str, Any] = {}
        audio_metrics: dict[str, Any] = {}
        video_ok = True
        audio_ok = True

        # Video frame SSIM comparison
        if verifier.get("ref_frame_paths") and probe.get("num_video", 0) > 0:
            check_ts = [float(t) for t in verifier["check_timestamps"]]
            cand_frames = extract_video_frames(out_path, check_ts)
            ssims: list[float] = []
            l1s: list[float] = []
            for ref_p_rel, cf in zip(verifier["ref_frame_paths"], cand_frames):
                ref_u8 = vl._to_rgb_uint8(w23.resolve_repo_path(ref_p_rel))
                if cf.shape[:2] != ref_u8.shape[:2]:
                    cf_cmp = vl._resize_u8(cf, ref_u8.shape[1], ref_u8.shape[0])
                else:
                    cf_cmp = cf
                ssim = float(w23.compute_ssim(Image.fromarray(ref_u8, mode="RGB"), Image.fromarray(cf_cmp, mode="RGB")))
                l1 = float(np.mean(np.abs(cf_cmp.astype(np.float32) - ref_u8.astype(np.float32)) / 255.0))
                ssims.append(ssim)
                l1s.append(l1)
            min_ssim_val = min(ssims) if ssims else 0.0
            mean_ssim_val = sum(ssims) / max(len(ssims), 1)
            max_l1_val = max(l1s) if l1s else 1.0
            req_ssim = float(verifier.get("min_ssim", 0.90))
            req_l1 = float(verifier.get("max_l1", 0.06))
            video_ok = bool(min_ssim_val >= req_ssim and max_l1_val <= req_l1)
            video_metrics = {
                "min_ssim": round(min_ssim_val, 5),
                "mean_ssim": round(mean_ssim_val, 5),
                "max_l1": round(max_l1_val, 5),
                "frame_ssims": [round(s, 5) for s in ssims],
            }

        # Audio decoded PCM waveform SNR + spectral correlation comparison
        if verifier.get("ref_audio_npy") and probe.get("num_audio", 0) > 0:
            raw_ref = np.load(w23.resolve_repo_path(verifier["ref_audio_npy"]))
            ref_pcm = (raw_ref.astype(np.float64) / 32767.0) if raw_ref.dtype == np.int16 else raw_ref.astype(np.float64)
            eval_sr = int(verifier["audio_eval_sr"])
            eval_ch = int(verifier["audio_eval_channels"])
            cand_pcm = decode_audio_f32(out_path, sample_rate=eval_sr, channels=eval_ch)
            # Align minor AAC encoder priming / trailing padding (up to 64ms) if lossy codec
            ref_flat = ref_pcm.ravel()
            cand_flat = cand_pcm.ravel()
            n_min = min(len(ref_flat), len(cand_flat))
            len_ratio = abs(len(cand_flat) - len(ref_flat)) / max(len(ref_flat), 1)
            if n_min < 256 or len_ratio > 0.12:
                audio_ok = False
                audio_metrics = {"snr_db": -60.0, "spec_corr": 0.0, "len_ratio_err": round(len_ratio, 4)}
            else:
                # For lossy codecs (e.g. AAC in MP4), allow small sample lag alignment via cross-corr
                is_lossy = bool(verifier.get("lossy_audio", False))
                best_snr = -60.0
                best_corr = 0.0
                lags = range(-128, 129, 8) if is_lossy else (0,)
                # Refine around best coarse lag for lossy
                if is_lossy:
                    best_lag = 0
                    best_dot = -1e18
                    r0 = ref_flat[:n_min]
                    c0 = cand_flat[:n_min]
                    for lg in lags:
                        if lg >= 0:
                            d = float(np.dot(r0[: n_min - lg], c0[lg:n_min]))
                        else:
                            d = float(np.dot(r0[-lg:n_min], c0[: n_min + lg]))
                        if d > best_dot:
                            best_dot = d
                            best_lag = lg
                    fine_lags = range(best_lag - 8, best_lag + 9)
                else:
                    fine_lags = (0,)

                for lg in fine_lags:
                    if lg >= 0:
                        r_seg = ref_flat[: n_min - lg]
                        c_seg = cand_flat[lg:n_min]
                    else:
                        r_seg = ref_flat[-lg:n_min]
                        c_seg = cand_flat[: n_min + lg]
                    if len(r_seg) < 128:
                        continue
                    spow = float(np.sum(r_seg ** 2))
                    epow = float(np.sum((c_seg - r_seg) ** 2))
                    snr = 120.0 if epow <= 1e-18 else (10.0 * math.log10(max(spow, 1e-18) / epow))
                    if snr > best_snr:
                        best_snr = snr
                        # Spectral magnitude correlation
                        fr = np.abs(np.fft.rfft(r_seg))
                        fc = np.abs(np.fft.rfft(c_seg))
                        denom_c = float(np.linalg.norm(fr) * np.linalg.norm(fc))
                        best_corr = float(np.dot(fr, fc) / denom_c) if denom_c > 1e-12 else 0.0

                req_snr = float(verifier.get("min_audio_snr_db", 18.0 if is_lossy else 28.0))
                req_corr = float(verifier.get("min_audio_spec_corr", 0.96 if is_lossy else 0.985))
                audio_ok = bool(best_snr >= req_snr and best_corr >= req_corr)
                audio_metrics = {
                    "snr_db": round(float(min(120.0, best_snr)), 3),
                    "spec_corr": round(float(best_corr), 5),
                    "len_ratio_err": round(len_ratio, 4),
                }

        passed = bool(len(meta_errs) == 0 and video_ok and audio_ok)
        parts: list[float] = [1.0 if len(meta_errs) == 0 else max(0.0, 1.0 - 0.35 * len(meta_errs))]
        if video_metrics:
            parts.append(max(0.0, min(1.0, video_metrics["mean_ssim"])))
        if audio_metrics:
            parts.append(max(0.0, min(1.0, (audio_metrics["snr_db"] + 5.0) / 35.0)))
        score = sum(parts) / max(len(parts), 1)
        if passed:
            score = max(score, 0.96)
            if (not video_metrics or video_metrics["min_ssim"] >= 0.99) and (
                not audio_metrics or audio_metrics["snr_db"] >= 45.0
            ):
                score = 1.0

        return {
            "passed": passed,
            "score": round(float(score), 6),
            "meta_errors": meta_errs,
            "probe": probe,
            "video_metrics": video_metrics,
            "audio_metrics": audio_metrics,
        }
    finally:
        td_obj.cleanup()


def verify_wave28f_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified deterministic verifier across all 3 Wave 28F verifier kinds:
      - `dsp_spectral_filter` (Track 1)
      - `ffmpeg_filtergraph`  (Track 2)
      - `dsp_vloop_spectral`  (Track 3)
    """
    verifier = row["verifier"]
    kind = str(verifier.get("kind") or "")
    if kind not in WAVE28F_VERIFIER_KINDS:
        raise ValueError(f"Unsupported Wave 28F verifier kind: {kind!r}")

    raw_text = _extract_final_assistant_text(row) if pred_text is None else str(pred_text)
    if kind in ("dsp_spectral_filter", "dsp_vloop_spectral"):
        return _verify_dsp_waveform_or_dict(verifier, raw_text)
    return _verify_ffmpeg_filtergraph(verifier, raw_text)


# ---------------------------------------------------------------------------
# `render_spectrum` Visual-Spectral Tool & `DspLoopEnv` (Track 3)
# ---------------------------------------------------------------------------

RENDER_SPECTRUM_TOOL_SPEC: dict[str, Any] = {
    "name": "render_spectrum",
    "arg_key": "python_code",
    "description": (
        "Execute candidate Python DSP code (`def process_signal(x, fs): ...`) in the `numpy`/`scipy.signal` "
        "sandbox on the task's real OSS signal, render a `TARGET | CANDIDATE | 3x DIFF` STFT spectrogram + "
        "zoomed waveform-overlay comparison PNG, and return `snr_db`, `rmse`, `spectral_l1`, `peak_freq_err_hz`, "
        "`band_errors_db` (`low`/`mid`/`high`), `phase_lag_samples`, and `passed`."
    ),
    "extra_note": (
        "Use `numpy` (`np`) and `scipy.signal` (`signal`). Prefer second-order sections (`output='sos'`) with "
        "zero-phase `signal.sosfiltfilt` (or `signal.filtfilt`) to eliminate phase lag, preserve complex phase "
        "in STFT spectral masking (`Z * mask`), and always return a 1D float64 NumPy array of the exact target length."
    ),
}


def format_dsp_tool_contract(*, max_turns: int = 4) -> str:
    spec = RENDER_SPECTRUM_TOOL_SPEC
    return (
        f"Visual-spectral DSP inspection tool available (up to {max_turns - 1} spectrum checks before your final answer):\n"
        f"- `{spec['name']}({spec['arg_key']})`: {spec['description']}\n"
        f"{spec['extra_note']}\n"
        "To execute and inspect a candidate DSP implementation, emit ONLY a tool call block:\n"
        f"{vl.TOOL_CALL_OPEN}\n"
        '{"name": "render_spectrum", "arguments": {"python_code": "..."}}\n'
        f"{vl.TOOL_CALL_CLOSE}\n"
        "After inspecting the returned `TARGET | CANDIDATE | 3x DIFF` spectrogram + waveform overlay PNG and metrics, "
        "either call `render_spectrum` again to verify a refinement or output ONLY the final verified Python code without `<tool_call>`."
    )


def render_spectrum(
    python_code: str,
    verifier: dict[str, Any],
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Execute candidate Python DSP code and render a real `TARGET | CANDIDATE | 3x DIFF` spectrogram PNG."""
    x = np.load(w23.resolve_repo_path(verifier["input_npy"])).astype(np.float64)
    y_ref = np.load(w23.resolve_repo_path(verifier["target_npy"])).astype(np.float64)
    fs = float(verifier["fs"])
    out_fs = float(verifier.get("output_fs") or fs)
    entry_name = str(verifier.get("entry_name") or "process_signal")

    ex = exec_dsp_code(python_code, entry_name=entry_name, args=(x, fs))
    if not ex.get("ok"):
        return {
            "image_path": None,
            "compiled": False,
            "snr_db": -100.0,
            "rmse": 1e6,
            "spectral_l1": 1.0,
            "peak_freq_err_hz": float(out_fs / 2.0),
            "phase_lag_samples": 0,
            "band_errors_db": {"low": 60.0, "mid": 60.0, "high": 60.0},
            "score": 0.0,
            "passed": False,
            "error": str(ex.get("error") or "exec_failed"),
        }

    try:
        y_cand = np.asarray(ex["result"], dtype=np.float64).ravel()
    except Exception as exc:
        return {
            "image_path": None,
            "compiled": False,
            "snr_db": -100.0,
            "spectral_l1": 1.0,
            "score": 0.0,
            "passed": False,
            "error": f"array_cast_error:{exc}",
        }

    m = compute_dsp_metrics(y_ref, y_cand, out_fs)
    if m.get("error"):
        return {
            "image_path": None,
            "compiled": True,
            **m,
            "score": 0.0,
            "passed": False,
        }

    render_spectrum_comparison_png(y_ref, y_cand, out_fs, out_path)
    min_snr = float(verifier.get("min_snr_db", 35.0))
    max_rmse = float(verifier.get("max_rmse", 1e-3))
    max_fft_l2 = float(verifier.get("max_fft_rel_l2", 0.03))
    max_spec_l1 = float(verifier.get("max_spectral_l1", 0.04))

    passed = bool(
        m["shape_match"]
        and (m["snr_db"] >= min_snr or m["rmse"] <= max_rmse)
        and m["fft_rel_l2"] <= max_fft_l2
        and m["spectral_l1"] <= max_spec_l1
    )
    snr_frac = max(0.0, min(1.0, (m["snr_db"] + 5.0) / (min_snr + 5.0)))
    spec_frac = max(0.0, min(1.0, 1.0 - m["spectral_l1"] / 0.35))
    score = 0.65 * snr_frac + 0.35 * spec_frac
    if passed:
        score = max(score, 0.95)
        if m["snr_db"] >= 55.0 and m["spectral_l1"] <= 0.005:
            score = 1.0

    return {
        "image_path": vl._to_repo_rel_or_abs(out_path),
        "compiled": True,
        "snr_db": m["snr_db"],
        "rmse": m["rmse"],
        "spectral_l1": m["spectral_l1"],
        "fft_rel_l2": m["fft_rel_l2"],
        "peak_freq_err_hz": m["peak_freq_err_hz"],
        "phase_lag_samples": m["phase_lag_samples"],
        "band_errors_db": m["band_errors_db"],
        "score": round(float(score), 6),
        "passed": passed,
    }


@dataclass
class DspStepResult:
    """Drop-in equivalent of `VisualStepResult` / `ShaderStepResult` for `DspLoopEnv`."""

    done: bool
    reward: float
    passed: bool
    turn: int
    is_tool_call: bool
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    messages: list[dict[str, Any]] = field(default_factory=list)


class DspLoopEnv:
    """Multi-turn visual-spectral DSP debugging environment (`render_spectrum`)."""

    expected_tool = "render_spectrum"

    def __init__(
        self,
        row: dict[str, Any],
        *,
        artifact_dir: Path | str | None = None,
        max_turns: int = 4,
        obs_role: str = "tool",
        file_prefix: str | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        self.row = row
        self.verifier: dict[str, Any] = dict(row["verifier"])
        self.max_turns = int(max_turns)
        self.obs_role = str(obs_role)
        self.file_prefix = file_prefix or re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(row.get("id", "dsp")))

        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if artifact_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="dsp_loop_")
            self.artifact_dir = Path(self._temp_dir_obj.name)
        else:
            self.artifact_dir = Path(artifact_dir)
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[DspStepResult] = []
        self.reset()

    def close(self) -> None:
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def __enter__(self) -> DspLoopEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        src_msgs = self.row.get("messages") or []
        if len(src_msgs) >= 2 and src_msgs[0].get("role") == "system" and src_msgs[1].get("role") == "user":
            self.messages = [dict(src_msgs[0]), dict(src_msgs[1])]
        else:
            self.messages = []
        return list(self.messages)

    def _next_diff_path(self) -> Path:
        return self.artifact_dir / f"{self.file_prefix}__t{self.turn}_render_spectrum.png"

    def render_spectrum(self, python_code: str, *, out_path: Path | None = None) -> dict[str, Any]:
        target_out = out_path or self._next_diff_path()
        return render_spectrum(python_code, self.verifier, out_path=target_out)

    def _build_assistant_message(self, tool_call_or_final: Any, thinking: str | None) -> dict[str, Any]:
        if isinstance(tool_call_or_final, dict) and tool_call_or_final.get("role") == "assistant":
            return dict(tool_call_or_final)
        if isinstance(tool_call_or_final, dict) and ("name" in tool_call_or_final or "tool" in tool_call_or_final):
            tname = str(tool_call_or_final.get("name") or tool_call_or_final.get("tool"))
            targs = tool_call_or_final.get("arguments", tool_call_or_final.get("args", {}))
            text = vl.format_tool_call(tname, dict(targs or {}))
        elif isinstance(tool_call_or_final, list):
            return {"role": "assistant", "content": list(tool_call_or_final)}
        else:
            text = str(tool_call_or_final)

        if thinking is not None:
            return {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking.strip()},
                    {"type": "text", "text": text},
                ],
            }
        return {"role": "assistant", "content": text}

    def _build_observation_message(self, tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
        parts: list[dict[str, Any]] = []
        img_path = result.get("image_path")
        if img_path:
            parts.append({"type": "image_path", "path": str(img_path)})
        payload = {"tool": tool_name, "turn": self.turn, **{k: v for k, v in result.items() if k != "image_path"}}
        if img_path:
            payload["comparison_layout"] = "cols=TARGET|CANDIDATE|3x_DIFF;bottom=WAVEFORM_OVERLAY"
        parts.append({"type": "text", "text": json.dumps(payload, ensure_ascii=False)})
        return {"role": self.obs_role, "content": parts}

    def step(
        self,
        tool_call_or_final: str | dict[str, Any] | list[dict[str, Any]],
        *,
        thinking: str | None = None,
    ) -> DspStepResult:
        if self.done:
            raise RuntimeError("DspLoopEnv episode is already done; call reset() before stepping again.")

        self.turn += 1
        asst_msg = self._build_assistant_message(tool_call_or_final, thinking)
        self.messages.append(asst_msg)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_error: str | None = None
        try:
            parsed_call = vl.parse_tool_call(tool_call_or_final)
        except Exception as exc:
            parse_error = f"malformed_tool_call:{exc}"

        if parse_error is not None:
            tool_res = {"image_path": None, "compiled": False, "passed": False, "score": 0.0, "error": parse_error}
            obs_msg = self._build_observation_message(self.expected_tool, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            step_res = DspStepResult(
                done=self.done,
                reward=0.0,
                passed=False,
                turn=self.turn,
                is_tool_call=True,
                tool_name=None,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=tool_res,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        if parsed_call is not None:
            tool_name, arguments = parsed_call
            if tool_name != self.expected_tool:
                tool_res = {
                    "image_path": None,
                    "compiled": False,
                    "passed": False,
                    "score": 0.0,
                    "error": f"wrong_tool_for_task:{tool_name}; expected {self.expected_tool}",
                }
            else:
                code = arguments.get("python_code") or arguments.get("code") or ""
                tool_res = self.render_spectrum(str(code))
            obs_msg = self._build_observation_message(tool_name, tool_res)
            self.messages.append(obs_msg)
            self.done = self.turn >= self.max_turns
            passed = bool(tool_res.get("passed"))
            reward = float(tool_res.get("score", 0.0)) if self.done else 0.0
            step_res = DspStepResult(
                done=self.done,
                reward=reward,
                passed=passed,
                turn=self.turn,
                is_tool_call=True,
                tool_name=tool_name,
                tool_result=tool_res,
                observation_message=obs_msg,
                metrics=tool_res,
                messages=list(self.messages),
            )
            self.history.append(step_res)
            return step_res

        # Final answer -> deterministic DSP verification
        final_text = vl._extract_text_from_message_or_str(asst_msg)
        ver = verify_wave28f_prediction(self.row, final_text)
        passed = bool(ver.get("passed"))
        score = float(ver.get("score", 0.0))
        self.done = True
        step_res = DspStepResult(
            done=True,
            reward=score,
            passed=passed,
            turn=self.turn,
            is_tool_call=False,
            tool_name=None,
            tool_result={},
            observation_message=None,
            metrics=ver,
            messages=list(self.messages),
        )
        self.history.append(step_res)
        return step_res


# ---------------------------------------------------------------------------
# Real OSS Signal & Media Asset Harvesters (Strictly Split-Disjoint)
# ---------------------------------------------------------------------------


@dataclass
class OssSignalAsset:
    asset_id: str
    split: str
    repo: str
    rel_path: str
    license: str
    commit: str
    domain: str
    fs: float
    samples: np.ndarray
    description: str


def _load_csv_column(repo: str, rel_path: str, col_idx: int, *, start: int = 0, length: int = 1024) -> np.ndarray:
    p = repo_dir(repo) / rel_path
    vals: list[float] = []
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        _hdr = next(reader, None)
        for row in reader:
            if col_idx < len(row):
                try:
                    v = float(row[col_idx])
                    if math.isfinite(v):
                        vals.append(v)
                except ValueError:
                    continue
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) < 128:
        raise RuntimeError(f"CSV column {col_idx} in {repo}/{rel_path} too short: {len(arr)}")
    if len(arr) >= start + length:
        seg = arr[start : start + length]
    elif len(arr) >= length:
        seg = arr[:length]
    else:
        seg = arr
    # Normalize zero-mean unit-rms (preserving real spectral shape)
    seg = seg - float(np.mean(seg))
    rms = float(np.sqrt(np.mean(seg ** 2)))
    if rms > 1e-12:
        seg = seg / rms * 0.5
    return seg.astype(np.float64)


def _load_audio_segment(
    repo: str,
    rel_path: str,
    *,
    fs: int = 8000,
    start_sec: float = 0.0,
    num_samples: int = 2048,
) -> np.ndarray:
    p = repo_dir(repo) / rel_path
    dur = max(0.5, (num_samples / float(fs)) + 0.35)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{dur:.3f}",
        "-i",
        str(p),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ar",
        str(fs),
        "-ac",
        "1",
        "pipe:1",
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=12)
    if r.returncode != 0:
        raise RuntimeError(f"Audio decode failed for {repo}/{rel_path}: {r.stderr.decode('utf-8', errors='ignore')}")
    arr = np.frombuffer(r.stdout, dtype=np.float32).astype(np.float64)
    if len(arr) < num_samples:
        # Tile minimally only if real OSS test clip is shorter than requested window
        reps = int(math.ceil(num_samples / max(len(arr), 1)))
        arr = np.tile(arr, reps)
    seg = arr[:num_samples].copy()
    seg = seg - float(np.mean(seg))
    rms = float(np.sqrt(np.mean(seg ** 2)))
    if rms > 1e-12:
        seg = seg / rms * 0.45
    return seg


def harvest_oss_signals(split: str) -> list[OssSignalAsset]:
    """Harvest genuine real-world OSS audio and sensor/climate/neuro/financial 1D signals."""
    allowed_repos = TRAIN_REPOS if split == "train" else EVAL_REPOS
    specs: list[tuple[str, str, str, str, float, dict[str, Any], str]] = []
    if split == "train":
        specs = [
            # Real OSS audio recordings (jiaaro/pydub, scipy/scipy, bastibe/python-soundfile)
            ("aud_bach_s0", "jiaaro/pydub", "test/data/bach.ogg", "audio", 8000.0, {"t0": 0.2, "n": 2048}, "Bach harpsichord recording segment (0.20s)"),
            ("aud_bach_s1", "jiaaro/pydub", "test/data/bach.ogg", "audio", 8000.0, {"t0": 1.4, "n": 2048}, "Bach harpsichord recording segment (1.40s)"),
            ("aud_party_s0", "jiaaro/pydub", "test/data/party.mp3", "audio", 8000.0, {"t0": 0.5, "n": 2048}, "Acoustic music clip segment (0.50s)"),
            ("aud_party_s1", "jiaaro/pydub", "test/data/party.mp3", "audio", 16000.0, {"t0": 2.2, "n": 4096}, "Acoustic music clip segment (2.20s)"),
            ("aud_test1_s0", "jiaaro/pydub", "test/data/test1.wav", "audio", 8000.0, {"t0": 0.4, "n": 2048}, "Real stereo-to-mono PCM speech/music WAV (0.40s)"),
            ("aud_test1_s1", "jiaaro/pydub", "test/data/test1.wav", "audio", 8000.0, {"t0": 3.5, "n": 2048}, "Real stereo-to-mono PCM speech/music WAV (3.50s)"),
            ("aud_test4_s0", "jiaaro/pydub", "test/data/test4.wav", "audio", 16000.0, {"t0": 0.6, "n": 4096}, "Real 48kHz-source audio clip downsampled to 16kHz (0.60s)"),
            ("aud_test4_s1", "jiaaro/pydub", "test/data/test4.wav", "audio", 8000.0, {"t0": 3.0, "n": 2048}, "Real 48kHz-source audio clip downsampled to 8kHz (3.00s)"),
            ("aud_test2_s0", "jiaaro/pydub", "test/data/test2.mp3", "audio", 8000.0, {"t0": 0.3, "n": 2048}, "Real MP3 audio recording segment (0.30s)"),
            ("aud_test3_s0", "jiaaro/pydub", "test/data/test3.mp3", "audio", 8000.0, {"t0": 0.4, "n": 2048}, "Real MP3 audio recording segment (0.40s)"),
            ("aud_dcoff_s0", "jiaaro/pydub", "test/data/test-dc_offset.wav", "audio", 8000.0, {"t0": 0.2, "n": 2048}, "Real DC-offset audio test recording"),
            ("aud_scipy_wav", "scipy/scipy", "scipy/io/tests/data/test-44100Hz-le-1ch-4bytes.wav", "audio", 8000.0, {"t0": 0.0, "n": 1024}, "SciPy WAV test suite recording (44.1kHz PCM)"),
            ("aud_scipy_f32", "scipy/scipy", "scipy/io/tests/data/test-44100Hz-2ch-32bit-float-le.wav", "audio", 8000.0, {"t0": 0.0, "n": 1024}, "SciPy WAV test suite recording (32-bit float)"),
            ("aud_scipy_48k", "scipy/scipy", "scipy/io/tests/data/test-48000Hz-2ch-64bit-float-le-wavex.wav", "audio", 8000.0, {"t0": 0.0, "n": 1024}, "SciPy WAV test suite recording (48kHz WAVEX)"),
            # Real OSS sensor / climate / neuroimaging / environmental time-series
            ("ts_brain_ch1", "mwaskom/seaborn-data", "brain_networks.csv", "neuro_bold", 200.0, {"col": 1, "start": 0, "n": 896}, "fMRI BOLD brain network ROI channel 1"),
            ("ts_brain_ch2", "mwaskom/seaborn-data", "brain_networks.csv", "neuro_bold", 200.0, {"col": 2, "start": 0, "n": 896}, "fMRI BOLD brain network ROI channel 2"),
            ("ts_brain_ch3", "mwaskom/seaborn-data", "brain_networks.csv", "neuro_bold", 200.0, {"col": 3, "start": 0, "n": 896}, "fMRI BOLD brain network ROI channel 3"),
            ("ts_seaice_a", "mwaskom/seaborn-data", "seaice.csv", "climate", 365.0, {"col": 1, "start": 0, "n": 2048}, "Arctic daily sea-ice extent series (epoch A)"),
            ("ts_seaice_b", "mwaskom/seaborn-data", "seaice.csv", "climate", 365.0, {"col": 1, "start": 4000, "n": 2048}, "Arctic daily sea-ice extent series (epoch B)"),
            ("ts_fmri_sig", "mwaskom/seaborn-data", "fmri.csv", "neuro_bold", 100.0, {"col": 4, "start": 0, "n": 1024}, "fMRI hemodynamic signal series"),
            ("ts_dowjones", "mwaskom/seaborn-data", "dowjones.csv", "finance", 252.0, {"col": 1, "start": 0, "n": 640}, "Dow Jones historical index time-series"),
            ("ts_poll_dewp", "jbrownlee/Datasets", "pollution.csv", "sensor_env", 240.0, {"col": 6, "start": 0, "n": 2048}, "Beijing hourly dew-point atmospheric sensor series"),
            ("ts_poll_temp", "jbrownlee/Datasets", "pollution.csv", "sensor_env", 240.0, {"col": 7, "start": 1000, "n": 2048}, "Beijing hourly ambient temperature sensor series"),
            ("ts_poll_pres", "jbrownlee/Datasets", "pollution.csv", "sensor_env", 240.0, {"col": 8, "start": 2000, "n": 2048}, "Beijing hourly barometric pressure sensor series"),
            ("ts_poll_wind", "jbrownlee/Datasets", "pollution.csv", "sensor_env", 240.0, {"col": 10, "start": 500, "n": 2048}, "Beijing hourly cumulative wind speed sensor series"),
            ("ts_mintemp", "jbrownlee/Datasets", "daily-min-temperatures.csv", "climate", 365.0, {"col": 1, "start": 0, "n": 2048}, "Melbourne daily minimum temperature series"),
            ("ts_maxtemp", "jbrownlee/Datasets", "daily-max-temperatures.csv", "climate", 365.0, {"col": 1, "start": 0, "n": 2048}, "Melbourne daily maximum temperature series"),
            ("ts_sunspots", "jbrownlee/Datasets", "monthly-sunspots.csv", "astro", 120.0, {"col": 1, "start": 0, "n": 2048}, "Zurich monthly sunspot solar-cycle series"),
        ]
    else:
        specs = [
            # Eval real OSS audio (librosa, pyloudnorm, fluent-ffmpeg — strictly disjoint!)
            ("aud_librosa_s0", "librosa/librosa", "tests/test_audio.ogg", "audio", 8000.0, {"t0": 0.2, "n": 2048}, "Librosa test OGG audio segment (0.20s)"),
            ("aud_librosa_s1", "librosa/librosa", "tests/test_audio.ogg", "audio", 16000.0, {"t0": 1.8, "n": 4096}, "Librosa test OGG audio segment (1.80s)"),
            ("aud_librosa_flac", "librosa/librosa", "tests/test_audio.flac", "audio", 8000.0, {"t0": 0.9, "n": 2048}, "Librosa test FLAC audio segment (0.90s)"),
            ("aud_piano_s0", "csteinmetz1/pyloudnorm", "tests/data/piano.wav", "audio", 8000.0, {"t0": 0.5, "n": 2048}, "ITU-R BS.1770 piano recording segment (0.50s)"),
            ("aud_piano_s1", "csteinmetz1/pyloudnorm", "tests/data/piano.wav", "audio", 16000.0, {"t0": 3.5, "n": 4096}, "ITU-R BS.1770 piano recording segment (3.50s)"),
            ("aud_sweep_s0", "csteinmetz1/pyloudnorm", "tests/data/1770-2_Comp_18LKFS_FrequencySweep.wav", "audio", 8000.0, {"t0": 1.0, "n": 2048}, "ITU-R BS.1770 calibrated frequency sweep WAV"),
            ("aud_fluent1", "fluent-ffmpeg/node-fluent-ffmpeg", "test/assets/testaudio-one.wav", "audio", 8000.0, {"t0": 0.0, "n": 2048}, "node-fluent-ffmpeg WAV test clip #1"),
            ("aud_fluent2", "fluent-ffmpeg/node-fluent-ffmpeg", "test/assets/testaudio-two.wav", "audio", 8000.0, {"t0": 0.0, "n": 2048}, "node-fluent-ffmpeg WAV test clip #2"),
            # Eval real OSS time-series (vega-datasets, plotly/datasets — strictly disjoint!)
            ("ts_seattle_temp", "vega/vega-datasets", "data/seattle-weather-hourly-normals.csv", "climate", 240.0, {"col": 2, "start": 0, "n": 2048}, "Seattle hourly normal temperature time-series"),
            ("ts_seattle_pres", "vega/vega-datasets", "data/seattle-weather-hourly-normals.csv", "climate", 240.0, {"col": 1, "start": 1000, "n": 2048}, "Seattle hourly normal barometric pressure series"),
            ("ts_sp500_close", "vega/vega-datasets", "data/sp500-2000.csv", "finance", 252.0, {"col": 4, "start": 0, "n": 2048}, "S&P 500 daily closing price time-series"),
            ("ts_co2_ppm", "vega/vega-datasets", "data/co2-concentration.csv", "climate", 120.0, {"col": 1, "start": 0, "n": 720}, "Mauna Loa atmospheric CO2 concentration series"),
            ("ts_plotly_seattle", "plotly/datasets", "2016-weather-data-seattle.csv", "climate", 365.0, {"col": 2, "start": 0, "n": 2048}, "Seattle 2016 weather mean temperature series"),
            ("ts_plotly_msft", "plotly/datasets", "stockdata.csv", "finance", 252.0, {"col": 0, "start": 0, "n": 2048}, "Microsoft historical daily price series"),
            ("ts_plotly_spectral", "plotly/datasets", "spectral.csv", "sensor_opt", 400.0, {"col": 1, "start": 0, "n": 384}, "Optical reflectance spectral sensor trace"),
        ]

    assets: list[OssSignalAsset] = []
    for aid, repo, rel, domain, fs, cfg, desc in specs:
        assert repo in allowed_repos, f"Repo {repo} not allowed in {split}!"
        if domain == "audio":
            arr = _load_audio_segment(repo, rel, fs=int(fs), start_sec=float(cfg["t0"]), num_samples=int(cfg["n"]))
        else:
            arr = _load_csv_column(repo, rel, int(cfg["col"]), start=int(cfg["start"]), length=int(cfg["n"]))
        assets.append(
            OssSignalAsset(
                asset_id=aid,
                split=split,
                repo=repo,
                rel_path=rel,
                license=REPO_LICENSES[repo],
                commit=get_repo_commit(repo),
                domain=domain,
                fs=float(fs),
                samples=arr,
                description=desc,
            )
        )
    return assets


def prepare_oss_media_fixtures(split: str, assets_root: Path) -> dict[str, dict[str, Any]]:
    """Create compact (<48 KB each) real OSS video, audio, and image fixtures strictly per split."""
    allowed_repos = TRAIN_REPOS if split == "train" else EVAL_REPOS
    mdir = assets_root / "media" / split
    mdir.mkdir(parents=True, exist_ok=True)
    fixtures: dict[str, dict[str, Any]] = {}

    def _make_vid(key: str, repo: str, rel: str, t0: float, dur: float, w: int, h: int, fps: int) -> None:
        assert repo in allowed_repos
        out_p = mdir / f"{key}.mp4"
        src_p = repo_dir(repo) / rel
        if not out_p.exists():
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}", "-i", str(src_p),
                "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p",
                str(out_p),
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=20)
        fixtures[key] = {
            "path": vl._to_repo_rel_or_abs(out_p),
            "repo": repo,
            "rel_path": rel,
            "license": REPO_LICENSES[repo],
            "commit": get_repo_commit(repo),
            "kind": "video",
            "width": w,
            "height": h,
            "fps": fps,
            "duration": dur,
        }

    def _make_aud(key: str, repo: str, rel: str, t0: float, dur: float, sr: int, ch: int) -> None:
        assert repo in allowed_repos
        out_p = mdir / f"{key}.wav"
        src_p = repo_dir(repo) / rel
        if not out_p.exists():
            cmd = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{t0:.2f}", "-t", f"{dur:.2f}", "-i", str(src_p),
                "-vn", "-ar", str(sr), "-ac", str(ch), "-c:a", "pcm_s16le",
                str(out_p),
            ]
            subprocess.run(cmd, check=True, capture_output=True, timeout=20)
        fixtures[key] = {
            "path": vl._to_repo_rel_or_abs(out_p),
            "repo": repo,
            "rel_path": rel,
            "license": REPO_LICENSES[repo],
            "commit": get_repo_commit(repo),
            "kind": "audio",
            "sample_rate": sr,
            "channels": ch,
            "duration": dur,
        }

    def _make_img(key: str, repo: str, rel: str, w: int, h: int) -> None:
        assert repo in allowed_repos
        out_p = mdir / f"{key}.png"
        src_p = repo_dir(repo) / rel
        if not out_p.exists():
            with Image.open(src_p) as im:
                mode = "RGBA" if "A" in im.getbands() else "RGB"
                im2 = im.convert(mode).resize((w, h), Image.Resampling.LANCZOS)
                im2.save(out_p, format="PNG", optimize=True)
        fixtures[key] = {
            "path": vl._to_repo_rel_or_abs(out_p),
            "repo": repo,
            "rel_path": rel,
            "license": REPO_LICENSES[repo],
            "commit": get_repo_commit(repo),
            "kind": "image",
            "width": w,
            "height": h,
        }

    if split == "train":
        _make_vid("vid_a", "kkroening/ffmpeg-python", "examples/in.mp4", 0.5, 1.8, 160, 120, 15)
        _make_vid("vid_b", "kkroening/ffmpeg-python", "examples/in.mp4", 3.5, 1.8, 160, 120, 15)
        _make_vid("vid_c", "jiaaro/pydub", "test/data/creative_common.mp4", 0.0, 1.8, 160, 120, 15)
        _make_aud("aud_a", "jiaaro/pydub", "test/data/bach.ogg", 0.2, 1.5, 16000, 1)
        _make_aud("aud_b", "jiaaro/pydub", "test/data/party.mp3", 0.5, 1.5, 16000, 1)
        _make_aud("aud_c", "jiaaro/pydub", "test/data/test1.wav", 0.4, 1.5, 16000, 2)
        _make_aud("aud_d", "jiaaro/pydub", "test/data/test4.wav", 0.6, 1.5, 16000, 1)
        _make_aud("aud_e", "jiaaro/pydub", "test/data/test-dc_offset.wav", 0.2, 1.5, 16000, 1)
        _make_img("img_overlay", "kkroening/ffmpeg-python", "examples/overlay.png", 64, 48)
        _make_img("img_formula", "kkroening/ffmpeg-python", "doc/formula.png", 128, 64)
        _make_img("img_cover", "jiaaro/pydub", "test/data/cover.png", 96, 96)
        _make_img("img_sea1", "mwaskom/seaborn-data", "png/img1.png", 160, 120)
        _make_img("img_sea2", "mwaskom/seaborn-data", "png/img2.png", 160, 120)
    else:
        _make_vid("vid_a", "fluent-ffmpeg/node-fluent-ffmpeg", "test/assets/testvideo-43.avi", 0.0, 1.8, 160, 120, 15)
        _make_vid("vid_b", "fluent-ffmpeg/node-fluent-ffmpeg", "test/assets/testvideo-169.avi", 0.0, 1.8, 160, 90, 15)
        _make_vid("vid_c", "fluent-ffmpeg/node-fluent-ffmpeg", "test/assets/testvideo-43.avi", 0.2, 1.8, 128, 96, 15)
        _make_aud("aud_a", "librosa/librosa", "tests/test_audio.ogg", 0.2, 1.5, 16000, 1)
        _make_aud("aud_b", "csteinmetz1/pyloudnorm", "tests/data/piano.wav", 0.5, 1.5, 16000, 1)
        _make_aud("aud_c", "csteinmetz1/pyloudnorm", "tests/data/piano.wav", 3.0, 1.5, 16000, 2)
        _make_aud("aud_d", "csteinmetz1/pyloudnorm", "tests/data/1770-2_Comp_18LKFS_FrequencySweep.wav", 1.0, 1.5, 16000, 1)
        _make_aud("aud_e", "fluent-ffmpeg/node-fluent-ffmpeg", "test/assets/testaudio-one.wav", 0.0, 1.0, 16000, 1)
        _make_img("img_overlay", "vega/vega-datasets", "data/gimp.png", 64, 48)
        _make_img("img_formula", "vega/vega-datasets", "data/ffox.png", 64, 64)
        _make_img("img_cover", "python-pillow/Pillow", "Tests/images/hopper.png", 96, 96)
        _make_img("img_sea1", "python-pillow/Pillow", "Tests/images/effect_mandelbrot.png", 160, 120)
        _make_img("img_sea2", "python-pillow/Pillow", "Tests/images/flower_thumbnail.png", 160, 120)

    return fixtures


# ---------------------------------------------------------------------------
# Track 1: `dsp-spectral-filter-synth` (60 train / 15 eval)
# ---------------------------------------------------------------------------

DSP_SYSTEM_PROMPT = (
    "You are an expert Digital Signal Processing (DSP) and spectral analysis engineer. "
    "Implement exact, numerically stable `numpy` / `scipy.signal` algorithms in clean Python. "
    "Use second-order sections (`output='sos'`) with zero-phase `sosfiltfilt` / `filtfilt` where specified, "
    "preserve complex phase during STFT spectral masking, and return ONLY a single fenced ```python``` block "
    "defining the requested function."
)


def _contaminate_with_interference(
    base: np.ndarray,
    fs: float,
    *,
    hum_freqs: list[float],
    hum_amps: list[float],
    drift_hz: float = 0.0,
    drift_amp: float = 0.0,
    hf_hz: float = 0.0,
    hf_amp: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    t = np.arange(len(base), dtype=np.float64) / fs
    out = base.astype(np.float64).copy()
    rng = np.random.default_rng(seed)
    for f0, amp in zip(hum_freqs, hum_amps):
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        out += amp * np.sin(2.0 * math.pi * f0 * t + phi)
    if drift_hz > 0.0 and drift_amp > 0.0:
        out += drift_amp * np.sin(2.0 * math.pi * drift_hz * t + 0.4) + 0.18 * drift_amp
    if hf_hz > 0.0 and hf_amp > 0.0:
        out += hf_amp * np.cos(2.0 * math.pi * hf_hz * t + 1.1)
    return out


def _build_track1_rows(split: str, assets_root: Path, sig_pool: list[OssSignalAsset]) -> list[dict[str, Any]]:
    """Build 60 train / 15 eval rows for `dsp-spectral-filter-synth` across 8 real DSP families."""
    counts = (
        {
            "iir_bandpass_notch": 10,
            "fir_bandpass_kaiser": 8,
            "stft_spectral_mask": 8,
            "welch_harmonic_pitch": 8,
            "hilbert_envelope_instfreq": 7,
            "polyphase_resample": 7,
            "matched_filter_peaks": 6,
            "kweight_savgol_dsp": 6,
        }
        if split == "train"
        else {
            "iir_bandpass_notch": 2,
            "fir_bandpass_kaiser": 2,
            "stft_spectral_mask": 2,
            "welch_harmonic_pitch": 2,
            "hilbert_envelope_instfreq": 2,
            "polyphase_resample": 2,
            "matched_filter_peaks": 2,
            "kweight_savgol_dsp": 1,
        }
    )

    sig_dir = assets_root / "signals" / split
    img_dir = assets_root / "spec_t1" / split
    sig_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    audio_pool = [a for a in sig_pool if a.domain == "audio"]
    ts_pool = [a for a in sig_pool if a.domain != "audio"]
    rows: list[dict[str, Any]] = []
    global_idx = 0

    def _save_npy(name: str, arr: np.ndarray) -> str:
        p = sig_dir / f"{name}.npy"
        np.save(p, np.asarray(arr, dtype=np.float32))
        return vl._to_repo_rel_or_abs(p)

    # 1. Zero-phase IIR Bandpass + Notch Interference Rejection
    for i in range(counts["iir_bandpass_notch"]):
        asset = (audio_pool if i % 3 != 2 else ts_pool)[i % len(audio_pool if i % 3 != 2 else ts_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        f_lo = round(nyq * (0.06 + 0.02 * (i % 3)), 2)
        f_hi = round(nyq * (0.58 + 0.05 * (i % 3)), 2)
        f_notch1 = round(nyq * (0.20 + 0.04 * (i % 4)), 2)
        use_harmonic = (i % 2 == 1)
        f_notch2 = round(min(nyq * 0.88, f_notch1 * 2.0), 2) if use_harmonic else 0.0
        order = 4 if i % 2 == 0 else 6
        q_val = 25.0 if i % 2 == 0 else 30.0
        is_cheby = (i % 3 == 1)
        is_bugfix = (i % 2 == 1)

        hum_fs = [f_notch1] + ([f_notch2] if use_harmonic else [])
        hum_as = [0.65] + ([0.40] if use_harmonic else [])
        x_in = _contaminate_with_interference(
            asset.samples,
            fs,
            hum_freqs=hum_fs,
            hum_amps=hum_as,
            drift_hz=max(0.5, f_lo * 0.25),
            drift_amp=0.55,
            hf_hz=min(nyq * 0.92, f_hi * 1.25),
            hf_amp=0.45,
            seed=_stable_seed(f"t1_iir_{split}_{i}"),
        )

        # Build exact gold Python code
        bp_line = (
            f"sos = signal.cheby1({order}, 0.5, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')"
            if is_cheby
            else f"sos = signal.butter({order}, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')"
        )
        notch_lines = [
            f"b1, a1 = signal.iirnotch({f_notch1}, {q_val}, fs=fs)",
            "y = signal.filtfilt(b1, a1, y)",
        ]
        if use_harmonic:
            notch_lines.extend(
                [
                    f"b2, a2 = signal.iirnotch({f_notch2}, {q_val}, fs=fs)",
                    "y = signal.filtfilt(b2, a2, y)",
                ]
            )
        gold_code = "\n".join(
            [
                "import numpy as np",
                "from scipy import signal",
                "",
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                "    x = np.asarray(x, dtype=np.float64)",
                f"    {bp_line}",
                "    y = signal.sosfiltfilt(sos, x)",
                *[f"    {ln}" for ln in notch_lines],
                "    return y.astype(np.float64)",
            ]
        )

        # Execute gold to produce verified target
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_dsp_{split}_iir_{i:02d}_{asset.asset_id}"
        in_npy = _save_npy(f"{row_id}_in", x_in)
        tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)

        # Attach 512x256 diagnostic spectrogram PNG on all non-bugfix & half of bugfix tasks
        img_parts: list[dict[str, Any]] = []
        spec_rel = None
        if i % 2 == 0 or not is_bugfix:
            spec_p = img_dir / f"{row_id}_input_spec.png"
            render_waveform_spectrogram_png(x_in, fs, spec_p, title=f"CONTAMINATED ({asset.domain})")
            spec_rel = vl._to_repo_rel_or_abs(spec_p)
            img_parts.append({"type": "image_path", "path": spec_rel})

        filter_desc = f"order-{order} Chebyshev Type I (rp=0.5 dB)" if is_cheby else f"order-{order} Butterworth"
        notch_desc = (
            f"two cascaded zero-phase `iirnotch` filters at `{f_notch1} Hz` and its 2nd harmonic `{f_notch2} Hz` (each Q={q_val})"
            if use_harmonic
            else f"a zero-phase `iirnotch` filter at `{f_notch1} Hz` (Q={q_val})"
        )
        if is_bugfix:
            buggy_code = "\n".join(
                [
                    "import numpy as np",
                    "from scipy import signal",
                    "",
                    "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                    f"    b, a = signal.butter({order}, [{f_lo}, {f_hi}], btype='bandpass', fs=fs)",
                    "    y = signal.lfilter(b, a, x)  # BUG: causal phase lag & unstable ba form",
                    f"    bn, an = signal.iirnotch({f_notch1}, {q_val}, fs=fs)",
                    "    y = signal.lfilter(bn, an, y)  # BUG: causal & missing harmonic notch" if use_harmonic else "    y = signal.lfilter(bn, an, y)  # BUG: causal phase lag",
                    "    return y",
                ]
            )
            prompt_text = (
                f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
                f"Debug and fix the buggy DSP pipeline below so that `process_signal(x, fs)` applies:\n"
                f"1. A zero-phase {filter_desc} bandpass filter (`output='sos'` + `signal.sosfiltfilt`) for passband `[{f_lo}, {f_hi}] Hz`.\n"
                f"2. {notch_desc} using `signal.filtfilt`.\n\n"
                f"Buggy implementation:\n```python\n{buggy_code}\n```\n\n"
                "Return ONLY the corrected ```python``` code defining `process_signal(x, fs)`."
            )
        else:
            prompt_text = (
                f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
                "The attached waveform + STFT spectrogram + Welch PSD shows the real OSS signal contaminated by low-frequency drift, "
                "high-frequency interference, and narrowband tonal interference.\n"
                f"Implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray` in Python using `scipy.signal` to apply:\n"
                f"1. A zero-phase {filter_desc} bandpass filter (`output='sos'` + `signal.sosfiltfilt`) with passband `[{f_lo}, {f_hi}] Hz`.\n"
                f"2. {notch_desc} applied with zero-phase `signal.filtfilt`.\n"
                "Return ONLY a fenced ```python``` block."
            )

        thinking = (
            f"The real OSS `{asset.domain}` signal from `{asset.repo}` (`fs={fs:g} Hz`, Nyquist `{nyq:g} Hz`, `N={len(x_in)}`) "
            f"contains low-frequency drift below `{f_lo} Hz`, high-frequency energy above `{f_hi} Hz`, and tonal interference at "
            f"`{f_notch1} Hz`" + (f" plus its 2nd harmonic `{f_notch2} Hz`." if use_harmonic else ".") + " "
            f"{'Inspecting the buggy code, using transfer-function `(b, a)` with causal `lfilter` introduces nonlinear phase distortion and group delay (and omits the 2nd harmonic notch / Chebyshev specification). ' if is_bugfix else 'From the spectrogram and Welch PSD, the sharp narrowband tonal ridge(s) sit inside the desired passband while drift and out-of-band energy sit outside it. '}"
            f"Design the {filter_desc} bandpass in second-order sections (`output='sos'`) for numerical stability and apply `signal.sosfiltfilt` for exact zero-phase filtering, "
            f"then cascade `signal.iirnotch` at `{f_notch1} Hz`"
            + (f" and `{f_notch2} Hz`" if use_harmonic else "")
            + f" with `Q={q_val}` via `signal.filtfilt` to remove the narrowband spikes without phase lag."
        )

        user_content: Any = img_parts + [{"type": "text", "text": prompt_text}] if img_parts else prompt_text
        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "iir_bandpass_notch",
                "oss_source": {
                    "repo": asset.repo,
                    "rel_path": asset.rel_path,
                    "license": asset.license,
                    "commit": asset.commit,
                    "domain": asset.domain,
                },
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "thinking", "thinking": thinking},
                            {"type": "text", "text": f"```python\n{gold_code}\n```"},
                        ],
                    },
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "waveform",
                    "entry_name": "process_signal",
                    "input_npy": in_npy,
                    "target_npy": tgt_npy,
                    "fs": fs,
                    "output_fs": fs,
                    "min_snr_db": 35.0,
                    "max_rmse": 1e-3,
                    "max_fft_rel_l2": 0.03,
                    "max_spectral_l1": 0.04,
                },
                "visual_assets": [spec_rel] if spec_rel else [],
            }
        )
        global_idx += 1

    # 2. Linear-Phase FIR Windowed Filter (`firwin` + Kaiser/Hamming/Blackman + zero-phase `filtfilt`)
    windows = [("kaiser", 6.5), "hamming", "blackman", ("kaiser", 8.0)]
    for i in range(counts["fir_bandpass_kaiser"]):
        asset = sig_pool[(global_idx + i) % len(sig_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        win = windows[i % len(windows)]
        numtaps = 65 + 16 * (i % 3)  # odd linear-phase Type I FIR
        mode = "bandpass" if i % 3 != 2 else "lowpass"
        if mode == "bandpass":
            f_lo = round(nyq * (0.12 + 0.03 * (i % 3)), 2)
            f_hi = round(nyq * (0.55 + 0.06 * (i % 3)), 2)
            cutoff_expr = f"[{f_lo}, {f_hi}]"
            pass_zero_expr = "False"
            spec_str = f"bandpass `[{f_lo}, {f_hi}] Hz`"
        else:
            f_hi = round(nyq * (0.32 + 0.06 * (i % 3)), 2)
            cutoff_expr = f"{f_hi}"
            pass_zero_expr = "True"
            spec_str = f"lowpass with cutoff `{f_hi} Hz`"

        win_repr = repr(win)
        use_zero_phase = (i % 2 == 0)
        if use_zero_phase:
            apply_code = "    y = signal.filtfilt(taps, [1.0], x)"
            apply_desc = "zero-phase forward-backward `signal.filtfilt(taps, [1.0], x)`"
        else:
            # Linear-phase exact group-delay compensated FIR via `lfilter` on zero-padded input
            apply_code = (
                "    delay = (len(taps) - 1) // 2\n"
                "    x_pad = np.pad(x, (0, delay), mode='constant')\n"
                "    y = signal.lfilter(taps, [1.0], x_pad)[delay:]"
            )
            apply_desc = (
                f"causal `signal.lfilter` with exact linear-phase group-delay compensation "
                f"(`delay = (numtaps - 1) // 2 = {(numtaps - 1) // 2}` samples: right-pad `x` with `delay` zeros, filter, and slice `[delay:]`)"
            )

        x_in = _contaminate_with_interference(
            asset.samples,
            fs,
            hum_freqs=[round(nyq * 0.85, 2)],
            hum_amps=[0.50],
            drift_hz=round(nyq * 0.03, 2) if mode == "bandpass" else 0.0,
            drift_amp=0.45 if mode == "bandpass" else 0.0,
            seed=_stable_seed(f"t1_fir_{split}_{i}"),
        )
        gold_code = "\n".join(
            [
                "import numpy as np",
                "from scipy import signal",
                "",
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                "    x = np.asarray(x, dtype=np.float64)",
                f"    taps = signal.firwin({numtaps}, {cutoff_expr}, window={win_repr}, pass_zero={pass_zero_expr}, fs=fs)",
                apply_code,
                "    return y.astype(np.float64)",
            ]
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_dsp_{split}_fir_{i:02d}_{asset.asset_id}"
        in_npy = _save_npy(f"{row_id}_in", x_in)
        tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)

        spec_rel = None
        img_parts = []
        if i % 2 == 0:
            spec_p = img_dir / f"{row_id}_input_spec.png"
            render_waveform_spectrogram_png(x_in, fs, spec_p, title=f"FIR INPUT ({asset.domain})")
            spec_rel = vl._to_repo_rel_or_abs(spec_p)
            img_parts.append({"type": "image_path", "path": spec_rel})

        prompt_text = (
            f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
            f"Implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray` using `scipy.signal.firwin` to design a "
            f"Type-I linear-phase FIR {spec_str} filter with `numtaps = {numtaps}`, `window = {win_repr}`, and apply it via {apply_desc}.\n"
            "Return ONLY a fenced ```python``` block."
        )
        thinking = (
            f"For the real `{asset.domain}` waveform from `{asset.repo}` (`fs={fs:g} Hz`, Nyquist `{nyq:g} Hz`), "
            f"a {numtaps}-tap odd-length Type-I FIR filter designed via `signal.firwin({numtaps}, {cutoff_expr}, window={win_repr}, pass_zero={pass_zero_expr}, fs=fs)` "
            f"has exact linear phase with constant integer group delay `(numtaps - 1) // 2 = {(numtaps - 1) // 2}` samples. "
            + (
                "Applying `signal.filtfilt(taps, [1.0], x)` executes forward-backward filtering for zero net phase shift and doubled stopband attenuation."
                if use_zero_phase
                else f"Right-padding `x` with `delay={(numtaps - 1) // 2}` zeros before `signal.lfilter(taps, [1.0], x_pad)` and slicing `[delay:]` exactly compensates the linear-phase group delay while preserving output length `len(x)`."
            )
        )
        user_content = img_parts + [{"type": "text", "text": prompt_text}] if img_parts else prompt_text
        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "fir_bandpass_kaiser",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "waveform",
                    "entry_name": "process_signal",
                    "input_npy": in_npy,
                    "target_npy": tgt_npy,
                    "fs": fs,
                    "output_fs": fs,
                    "min_snr_db": 35.0,
                    "max_rmse": 1e-3,
                    "max_fft_rel_l2": 0.03,
                    "max_spectral_l1": 0.04,
                },
                "visual_assets": [spec_rel] if spec_rel else [],
            }
        )
        global_idx += 1

    # 3. STFT / ISTFT Overlap-Add Spectral Masking / Denoising
    for i in range(counts["stft_spectral_mask"]):
        asset = (audio_pool if i % 4 != 3 else ts_pool)[i % len(audio_pool if i % 4 != 3 else ts_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        nperseg = 256 if len(asset.samples) >= 1024 else 128
        noverlap = nperseg // 2 if i % 2 == 0 else (3 * nperseg) // 4
        variant = i % 3  # 0=band-stop notch mask, 1=bandpass smooth mask, 2=spectral soft-thresholding

        if variant == 0:
            f_stop_lo = round(nyq * 0.28, 2)
            f_stop_hi = round(nyq * 0.42, 2)
            atten = 0.02
            x_in = _contaminate_with_interference(
                asset.samples, fs, hum_freqs=[round((f_stop_lo + f_stop_hi) / 2.0, 2), round(f_stop_lo + 0.25 * (f_stop_hi - f_stop_lo), 2)],
                hum_amps=[0.6, 0.45], seed=_stable_seed(f"t1_stft_{split}_{i}")
            )
            mask_code = (
                f"    mask = np.where((f >= {f_stop_lo}) & (f <= {f_stop_hi}), {atten}, 1.0)[:, None]\n"
                "    Z_filt = Z * mask"
            )
            task_desc = (
                f"attenuate all frequency bins inside `[{f_stop_lo}, {f_stop_hi}] Hz` by linear gain `{atten}` "
                "(keeping all other bins at gain `1.0`) while preserving exact complex phase (`Z * mask`)"
            )
        elif variant == 1:
            f_lo = round(nyq * 0.10, 2)
            f_hi = round(nyq * 0.62, 2)
            x_in = _contaminate_with_interference(
                asset.samples, fs, hum_freqs=[round(nyq * 0.82, 2)], hum_amps=[0.55],
                drift_hz=round(nyq * 0.03, 2), drift_amp=0.5, seed=_stable_seed(f"t1_stft_{split}_{i}")
            )
            mask_code = (
                f"    mask = np.where((f >= {f_lo}) & (f <= {f_hi}), 1.0, 0.01)[:, None]\n"
                "    Z_filt = Z * mask"
            )
            task_desc = (
                f"retain passband bins `[{f_lo}, {f_hi}] Hz` at gain `1.0` and attenuate out-of-band bins to gain `0.01`, "
                "preserving complex phase (`Z * mask`)"
            )
        else:
            # Wiener-style magnitude soft-thresholding using median noise floor per frequency bin
            alpha = 1.5
            rng = np.random.default_rng(_stable_seed(f"t1_stft_w_{split}_{i}"))
            x_in = asset.samples + 0.14 * rng.standard_normal(len(asset.samples))
            mask_code = (
                "    mag = np.abs(Z)\n"
                "    noise_floor = np.median(mag, axis=1, keepdims=True)\n"
                f"    gain = np.maximum(0.0, 1.0 - ({alpha} * noise_floor) / (mag + 1e-12))\n"
                "    Z_filt = Z * gain"
            )
            task_desc = (
                f"estimate per-frequency-bin noise floor as `noise_floor = np.median(np.abs(Z), axis=1, keepdims=True)`, "
                f"compute spectral subtraction gain `gain = np.maximum(0.0, 1.0 - ({alpha} * noise_floor) / (np.abs(Z) + 1e-12))`, "
                "and apply `Z_filt = Z * gain` preserving original complex phase"
            )

        gold_code = "\n".join(
            [
                "import numpy as np",
                "from scipy import signal",
                "",
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                "    x = np.asarray(x, dtype=np.float64)",
                f"    f, t, Z = signal.stft(x, fs=fs, window='hann', nperseg={nperseg}, noverlap={noverlap})",
                mask_code,
                f"    _, y = signal.istft(Z_filt, fs=fs, window='hann', nperseg={nperseg}, noverlap={noverlap})",
                "    return np.real(y[:len(x)]).astype(np.float64)",
            ]
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_dsp_{split}_stft_{i:02d}_{asset.asset_id}"
        in_npy = _save_npy(f"{row_id}_in", x_in)
        tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)

        spec_p = img_dir / f"{row_id}_input_spec.png"
        render_waveform_spectrogram_png(x_in, fs, spec_p, title=f"STFT MASK ({asset.domain})")
        spec_rel = vl._to_repo_rel_or_abs(spec_p)

        prompt_text = (
            f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
            "Inspect the attached STFT spectrogram and implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray` using "
            f"`scipy.signal.stft` / `scipy.signal.istft` with `window='hann'`, `nperseg={nperseg}`, `noverlap={noverlap}` to:\n"
            f"- {task_desc};\n"
            "- Reconstruct via `signal.istft` with identical COLA parameters and trim to `len(x)`.\n"
            "Return ONLY a fenced ```python``` block."
        )
        thinking = (
            f"With `window='hann'`, `nperseg={nperseg}`, and `noverlap={noverlap}` (hop `{nperseg - noverlap}` samples), "
            f"the Hann window satisfies the Constant Overlap-Add (COLA) condition so `signal.stft` -> spectral mask -> `signal.istft` "
            f"reconstructs without framing ripple. Frequency bin resolution is `df = fs / nperseg = {fs / nperseg:.3f} Hz`. "
            "Critically, multiplying the complex STFT matrix `Z` directly by the real-valued gain/mask preserves exact per-bin phase, "
            "and slicing `np.real(y[:len(x)])` removes any trailing frame padding added by `stft`."
        )
        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "stft_spectral_mask",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image_path", "path": spec_rel}, {"type": "text", "text": prompt_text}]},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "waveform",
                    "entry_name": "process_signal",
                    "input_npy": in_npy,
                    "target_npy": tgt_npy,
                    "fs": fs,
                    "output_fs": fs,
                    "min_snr_db": 35.0,
                    "max_rmse": 1e-3,
                    "max_fft_rel_l2": 0.03,
                    "max_spectral_l1": 0.04,
                },
                "visual_assets": [spec_rel],
            }
        )
        global_idx += 1

    # 4. Welch PSD & Dominant Harmonic / Autocorrelation Pitch Estimation (`analyze_signal` -> dict)
    for i in range(counts["welch_harmonic_pitch"]):
        asset = sig_pool[(global_idx + i) % len(sig_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        nperseg = min(512, max(128, len(asset.samples) // 2))
        band_lo = round(nyq * 0.15, 2)
        band_hi = round(nyq * 0.45, 2)
        # Inject a known harmonic series onto the real OSS background so pitch & dominant peaks are well-defined
        f0_true = round(nyq * (0.14 + 0.03 * (i % 4)), 2)
        t_vec = np.arange(len(asset.samples), dtype=np.float64) / fs
        x_in = (
            0.35 * asset.samples
            + 0.70 * np.sin(2.0 * math.pi * f0_true * t_vec + 0.2)
            + 0.42 * np.sin(2.0 * math.pi * (2.0 * f0_true) * t_vec + 0.9)
            + 0.22 * np.sin(2.0 * math.pi * (3.0 * f0_true) * t_vec + 1.7)
        )
        fmin_pitch = round(nyq * 0.06, 2)
        fmax_pitch = round(nyq * 0.35, 2)

        gold_code = "\n".join(
            [
                "import numpy as np",
                "from scipy import signal",
                "",
                "def analyze_signal(x: np.ndarray, fs: float) -> dict:",
                "    x = np.asarray(x, dtype=np.float64)",
                "    x0 = x - np.mean(x)",
                f"    f, pxx = signal.welch(x0, fs=fs, window='hann', nperseg={nperseg})",
                "    # Exclude DC bin 0 for dominant frequency",
                "    dom_idx = 1 + int(np.argmax(pxx[1:]))",
                "    dominant_freq_hz = float(f[dom_idx])",
                "    total_pow = float(np.sum(pxx[1:])) + 1e-18",
                f"    bmask = (f >= {band_lo}) & (f <= {band_hi})",
                "    band_power_ratio = float(np.sum(pxx[bmask]) / total_pow)",
                "    spectral_centroid_hz = float(np.sum(f[1:] * pxx[1:]) / total_pow)",
                "    p_pos = np.maximum(pxx[1:], 1e-18)",
                "    spectral_flatness = float(np.exp(np.mean(np.log(p_pos))) / np.mean(p_pos))",
                "    # Autocorrelation pitch estimation in [fmin_pitch, fmax_pitch]",
                "    ac = signal.correlate(x0, x0, mode='full')[len(x0) - 1:]",
                f"    lag_min = max(1, int(np.floor(fs / {fmax_pitch})))",
                f"    lag_max = min(len(ac) - 1, int(np.ceil(fs / {fmin_pitch})))",
                "    best_lag = lag_min + int(np.argmax(ac[lag_min : lag_max + 1]))",
                "    autocorr_f0_hz = float(fs / best_lag)",
                "    return {",
                "        'dominant_freq_hz': dominant_freq_hz,",
                "        'band_power_ratio': band_power_ratio,",
                "        'spectral_centroid_hz': spectral_centroid_hz,",
                "        'spectral_flatness': spectral_flatness,",
                "        'autocorr_f0_hz': autocorr_f0_hz,",
                "    }",
            ]
        )
        ex = exec_dsp_code(gold_code, entry_name="analyze_signal", args=(x_in, fs))
        assert ex["ok"], ex
        ref_dict = ex["result"]

        row_id = f"w28f_dsp_{split}_welch_{i:02d}_{asset.asset_id}"
        in_npy = _save_npy(f"{row_id}_in", x_in)
        spec_p = img_dir / f"{row_id}_input_spec.png"
        render_waveform_spectrogram_png(x_in, fs, spec_p, title=f"WELCH PSD ({asset.domain})")
        spec_rel = vl._to_repo_rel_or_abs(spec_p)

        df_bin = fs / nperseg
        prompt_text = (
            f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
            "Implement `analyze_signal(x: np.ndarray, fs: float) -> dict` using `scipy.signal.welch` (`window='hann'`, "
            f"`nperseg={nperseg}`) on the zero-mean signal `x0 = x - np.mean(x)` and unbiased/positive-lag autocorrelation "
            "to return a dictionary with exact keys:\n"
            "- `dominant_freq_hz`: frequency (Hz) of the highest non-DC Welch PSD bin (`pxx[1:]`);\n"
            f"- `band_power_ratio`: fraction of non-DC PSD power inside `[{band_lo}, {band_hi}] Hz`;\n"
            "- `spectral_centroid_hz`: power-weighted mean frequency `sum(f[1:] * pxx[1:]) / sum(pxx[1:])`;\n"
            "- `spectral_flatness`: geometric-to-arithmetic mean ratio of `pxx[1:]` (Wiener entropy);\n"
            f"- `autocorr_f0_hz`: fundamental pitch `fs / best_lag` from `signal.correlate(x0, x0, mode='full')` over lags corresponding to `[{fmin_pitch}, {fmax_pitch}] Hz`.\n"
            "Return ONLY a fenced ```python``` block."
        )
        thinking = (
            f"Subtracting the DC mean first avoids a dominant zero-frequency bin contaminating Welch PSD and autocorrelation. "
            f"With `nperseg={nperseg}` and `fs={fs:g} Hz`, the Welch frequency grid has spacing `{df_bin:.3f} Hz`. "
            f"Excluding bin 0 (`pxx[1:]`), we locate `dominant_freq_hz` via `argmax`, compute `band_power_ratio` over `[{band_lo}, {band_hi}] Hz`, "
            f"power-weighted `spectral_centroid_hz`, and `spectral_flatness = exp(mean(log(max(pxx[1:], 1e-18)))) / mean(pxx[1:])`. "
            f"For fundamental pitch `autocorr_f0_hz`, searching the positive-lag half of `signal.correlate(x0, x0, mode='full')` over "
            f"`[floor(fs/{fmax_pitch}), ceil(fs/{fmin_pitch})]` isolates the true fundamental period rather than an upper harmonic."
        )
        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "welch_harmonic_pitch",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image_path", "path": spec_rel}, {"type": "text", "text": prompt_text}]},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "dict",
                    "entry_name": "analyze_signal",
                    "input_npy": in_npy,
                    "fs": fs,
                    "ref_dict": ref_dict,
                    "tolerances": {
                        "dominant_freq_hz": max(0.5, df_bin * 1.05),
                        "band_power_ratio": 0.015,
                        "spectral_centroid_hz": max(1.0, df_bin * 1.5),
                        "spectral_flatness": 0.015,
                        "autocorr_f0_hz": max(1.0, f0_true * 0.04),
                    },
                },
                "visual_assets": [spec_rel],
            }
        )
        global_idx += 1

    # 5. Hilbert Analytic Signal: Envelope & Instantaneous Phase / Frequency
    for i in range(counts["hilbert_envelope_instfreq"]):
        asset = (audio_pool if i % 2 == 0 else ts_pool)[i % len(audio_pool if i % 2 == 0 else ts_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        f_lo = round(nyq * 0.16, 2)
        f_hi = round(nyq * 0.48, 2)
        f_env_lp = round(nyq * 0.04, 2)
        return_dict = (i % 2 == 1)

        # Modulate real OSS signal with an AM carrier inside [f_lo, f_hi] for rich analytic envelope
        t_vec = np.arange(len(asset.samples), dtype=np.float64) / fs
        f_car = round((f_lo + f_hi) * 0.5, 2)
        mod = 0.6 + 0.4 * np.clip(asset.samples, -1.0, 1.0)
        x_in = mod * np.cos(2.0 * math.pi * f_car * t_vec) + 0.25 * asset.samples

        if return_dict:
            gold_code = "\n".join(
                [
                    "import numpy as np",
                    "from scipy import signal",
                    "",
                    "def analyze_signal(x: np.ndarray, fs: float) -> dict:",
                    "    x = np.asarray(x, dtype=np.float64)",
                    f"    sos = signal.butter(4, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')",
                    "    xb = signal.sosfiltfilt(sos, x)",
                    "    z = signal.hilbert(xb)",
                    "    env = np.abs(z)",
                    "    inst_phase = np.unwrap(np.angle(z))",
                    "    inst_freq = np.diff(inst_phase) * (fs / (2.0 * np.pi))",
                    "    # Compute robust median instantaneous frequency on central high-envelope region",
                    "    sl = slice(len(x) // 10, len(x) - len(x) // 10 - 1)",
                    "    e_mid = env[:-1][sl]",
                    "    f_mid = inst_freq[sl]",
                    "    active = e_mid >= np.percentile(e_mid, 50.0)",
                    "    return {",
                    "        'mean_envelope': float(np.mean(env)),",
                    "        'peak_envelope': float(np.max(env)),",
                    "        'median_inst_freq_hz': float(np.median(f_mid[active])),",
                    "        'phase_span_rad': float(inst_phase[-1] - inst_phase[0]),",
                    "    }",
                ]
            )
            ex = exec_dsp_code(gold_code, entry_name="analyze_signal", args=(x_in, fs))
            assert ex["ok"], ex
            ref_dict = ex["result"]
            row_id = f"w28f_dsp_{split}_hilb_{i:02d}_{asset.asset_id}"
            in_npy = _save_npy(f"{row_id}_in", x_in)
            prompt_text = (
                f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
                "Implement `analyze_signal(x: np.ndarray, fs: float) -> dict` using a zero-phase order-4 Butterworth bandpass "
                f"`[{f_lo}, {f_hi}] Hz` (`output='sos'` + `sosfiltfilt`) followed by `scipy.signal.hilbert` to compute:\n"
                "- `mean_envelope`: mean of `np.abs(z)`;\n"
                "- `peak_envelope`: maximum of `np.abs(z)`;\n"
                "- `median_inst_freq_hz`: median of `diff(unwrap(angle(z))) * fs / (2*pi)` over central samples `[N//10 : N - N//10 - 1]` where `env[:-1] >= 50th percentile`;\n"
                "- `phase_span_rad`: total unwrapped phase progression `inst_phase[-1] - inst_phase[0]`.\n"
                "Return ONLY a fenced ```python``` block."
            )
            thinking = (
                f"Instantaneous frequency via Hilbert transform is only physically meaningful on a narrowband/monocomponent signal, "
                f"so we first isolate `[{f_lo}, {f_hi}] Hz` with a zero-phase 4th-order Butterworth SOS filter (`sosfiltfilt`). "
                "Then `z = signal.hilbert(xb)` yields the analytic signal whose magnitude `np.abs(z)` is the instantaneous envelope "
                "and whose unwrapped angle derivative `diff(unwrap(angle(z))) * fs / (2*pi)` gives instantaneous frequency. "
                "Trimming 10% edge transients and restricting to samples above the median envelope prevents phase-slip spikes near zero crossings."
            )
            verifier_obj: dict[str, Any] = {
                "kind": "dsp_spectral_filter",
                "output_mode": "dict",
                "entry_name": "analyze_signal",
                "input_npy": in_npy,
                "fs": fs,
                "ref_dict": ref_dict,
                "tolerances": {
                    "mean_envelope": 0.005,
                    "peak_envelope": 0.01,
                    "median_inst_freq_hz": max(1.0, f_car * 0.02),
                    "phase_span_rad": max(0.5, abs(ref_dict["phase_span_rad"]) * 0.02),
                },
            }
        else:
            gold_code = "\n".join(
                [
                    "import numpy as np",
                    "from scipy import signal",
                    "",
                    "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                    "    x = np.asarray(x, dtype=np.float64)",
                    f"    sos_bp = signal.butter(4, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')",
                    "    xb = signal.sosfiltfilt(sos_bp, x)",
                    "    env = np.abs(signal.hilbert(xb))",
                    f"    sos_lp = signal.butter(3, {f_env_lp}, btype='lowpass', fs=fs, output='sos')",
                    "    env_smooth = signal.sosfiltfilt(sos_lp, env)",
                    "    return env_smooth.astype(np.float64)",
                ]
            )
            ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
            assert ex["ok"], ex
            y_ref = np.asarray(ex["result"], dtype=np.float64)
            row_id = f"w28f_dsp_{split}_hilb_{i:02d}_{asset.asset_id}"
            in_npy = _save_npy(f"{row_id}_in", x_in)
            tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)
            prompt_text = (
                f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
                "Implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray` to extract the smoothed Hilbert amplitude envelope:\n"
                f"1. Zero-phase order-4 Butterworth bandpass `[{f_lo}, {f_hi}] Hz` (`output='sos'` + `sosfiltfilt`).\n"
                "2. Compute analytic envelope `np.abs(signal.hilbert(xb))`.\n"
                f"3. Smooth the envelope with a zero-phase order-3 Butterworth lowpass at `{f_env_lp} Hz` (`output='sos'` + `sosfiltfilt`).\n"
                "Return ONLY a fenced ```python``` block."
            )
            thinking = (
                f"Bandpass filtering `[{f_lo}, {f_hi}] Hz` via zero-phase 4th-order SOS Butterworth isolates the modulated carrier band "
                "without introducing group delay. Taking `np.abs(signal.hilbert(xb))` recovers the instantaneous amplitude envelope, "
                f"and lowpass smoothing at `{f_env_lp} Hz` (order-3 zero-phase SOS Butterworth) strips residual carrier ripple."
            )
            verifier_obj = {
                "kind": "dsp_spectral_filter",
                "output_mode": "waveform",
                "entry_name": "process_signal",
                "input_npy": in_npy,
                "target_npy": tgt_npy,
                "fs": fs,
                "output_fs": fs,
                "min_snr_db": 35.0,
                "max_rmse": 1e-3,
                "max_fft_rel_l2": 0.03,
                "max_spectral_l1": 0.04,
            }

        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "hilbert_envelope_instfreq",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": verifier_obj,
                "visual_assets": [],
            }
        )
        global_idx += 1

    # 6. Polyphase Rational Resampling (`resample_poly` + DC removal + optional pre-emphasis)
    ratios = [(3, 4, 5.0), (2, 3, 6.0), (3, 2, 5.0), (4, 5, 7.0), (5, 4, 5.0), (1, 2, 6.0), (5, 8, 5.0)]
    for i in range(counts["polyphase_resample"]):
        asset = audio_pool[i % len(audio_pool)]
        fs = asset.fs
        up, down, beta = ratios[i % len(ratios)]
        target_fs = fs * up / down
        use_preemph = (i % 2 == 1)
        x_in = asset.samples + 0.35  # add real DC offset to remove prior to resampling
        pre_lines = (
            ["    y = signal.lfilter([1.0, -0.97], [1.0], y)"]
            if use_preemph
            else []
        )
        gold_code = "\n".join(
            [
                "import numpy as np",
                "from fractions import Fraction",
                "from scipy import signal",
                "",
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                "    x = np.asarray(x, dtype=np.float64)",
                "    x0 = x - np.mean(x)",
                f"    frac = Fraction(int(round({target_fs})), int(round(fs))).limit_denominator(64)",
                f"    y = signal.resample_poly(x0, frac.numerator, frac.denominator, window=('kaiser', {beta}))",
                *pre_lines,
                "    return y.astype(np.float64)",
            ]
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_dsp_{split}_poly_{i:02d}_{asset.asset_id}"
        in_npy = _save_npy(f"{row_id}_in", x_in)
        tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)

        prompt_text = (
            f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
            "Implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray` to:\n"
            "1. Remove the DC offset (`x0 = x - np.mean(x)`).\n"
            f"2. Perform exact polyphase rational resampling from `{fs:g} Hz` to `{target_fs:g} Hz` (reduced ratio `{up}/{down}`) "
            f"using `scipy.signal.resample_poly(..., window=('kaiser', {beta}))`.\n"
            + ("3. Apply first-order speech pre-emphasis `y[n] = y[n] - 0.97 * y[n-1]` via `signal.lfilter([1.0, -0.97], [1.0], y)`.\n" if use_preemph else "")
            + "Return ONLY a fenced ```python``` block."
        )
        thinking = (
            f"Removing the DC mean before resampling prevents boundary step transients in the polyphase anti-aliasing FIR filter. "
            f"The target-to-source sampling ratio `{target_fs:g} / {fs:g}` reduces cleanly via `Fraction` to `up={up}, down={down}`, "
            f"yielding exact output length `ceil({len(x_in)} * {up} / {down}) = {len(y_ref)}` via `signal.resample_poly(..., window=('kaiser', {beta}))`. "
            + ("Finally, applying causal FIR pre-emphasis `[1.0, -0.97]` tilts high frequencies by +6 dB/octave." if use_preemph else "")
        )
        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "polyphase_resample",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "waveform",
                    "entry_name": "process_signal",
                    "input_npy": in_npy,
                    "target_npy": tgt_npy,
                    "fs": fs,
                    "output_fs": target_fs,
                    "min_snr_db": 40.0,
                    "max_rmse": 1e-3,
                    "max_fft_rel_l2": 0.02,
                    "max_spectral_l1": 0.03,
                },
                "visual_assets": [],
            }
        )
        global_idx += 1

    # 7. Matched-Filter Pulse & Peak Detection (`detect_peaks(x, fs, template)` -> dict)
    for i in range(counts["matched_filter_peaks"]):
        asset = sig_pool[(global_idx + i) % len(sig_pool)]
        fs = asset.fs
        n_sig = min(len(asset.samples), 2048)
        bg = asset.samples[:n_sig].copy() * 0.22
        tpl_len = 64 if n_sig >= 1024 else 32
        # Extract real pulse template directly from the OSS waveform (windowed with Hann)
        tpl_start = (n_sig // 5 + i * 29) % max(1, n_sig - tpl_len - 1)
        tpl = asset.samples[tpl_start : tpl_start + tpl_len].copy() * np.hanning(tpl_len)
        tpl = tpl - np.mean(tpl)
        tpl = tpl / max(float(np.linalg.norm(tpl)), 1e-9)

        # Embed 3..5 well-separated pulses at deterministic offsets into the real OSS background
        n_pulses = 3 + (i % 3)
        margin = tpl_len + 40
        step = max(tpl_len * 2 + 20, (n_sig - 2 * margin) // max(n_pulses, 1))
        rng = np.random.default_rng(_stable_seed(f"t1_mf_{split}_{i}"))
        x_in = bg.copy()
        true_centers = []
        for k in range(n_pulses):
            c_idx = margin + k * step + int(rng.integers(-12, 13))
            if c_idx + tpl_len // 2 >= n_sig - 10:
                break
            s0 = c_idx - tpl_len // 2
            x_in[s0 : s0 + tpl_len] += 3.2 * tpl
            true_centers.append(c_idx)

        min_dist = tpl_len
        height_sigma = 3.5

        gold_code = "\n".join(
            [
                "import numpy as np",
                "from scipy import signal",
                "",
                "def detect_peaks(x: np.ndarray, fs: float, template: np.ndarray) -> dict:",
                "    x = np.asarray(x, dtype=np.float64)",
                "    tpl = np.asarray(template, dtype=np.float64)",
                "    x0 = x - np.mean(x)",
                "    tpl0 = tpl - np.mean(tpl)",
                "    tpl0 = tpl0 / (np.linalg.norm(tpl0) + 1e-12)",
                "    mf = signal.correlate(x0, tpl0, mode='same')",
                "    noise_std = float(np.median(np.abs(mf - np.median(mf))) * 1.4826) + 1e-12",
                "    z_score = (mf - np.median(mf)) / noise_std",
                f"    peaks, props = signal.find_peaks(z_score, height={height_sigma}, distance={min_dist})",
                "    return {",
                "        'num_peaks': int(len(peaks)),",
                "        'peak_indices': [int(p) for p in peaks],",
                "        'max_z_score': float(np.max(z_score[peaks])) if len(peaks) else 0.0,",
                "    }",
            ]
        )
        ex = exec_dsp_code(gold_code, entry_name="detect_peaks", args=(x_in, fs, tpl))
        assert ex["ok"], ex
        ref_dict = ex["result"]
        assert ref_dict["num_peaks"] >= 2, f"Expected >=2 matched peaks, got {ref_dict}"

        row_id = f"w28f_dsp_{split}_mfilt_{i:02d}_{asset.asset_id}"
        in_npy = _save_npy(f"{row_id}_in", x_in)
        tpl_npy = _save_npy(f"{row_id}_tpl", tpl)

        prompt_text = (
            f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`, template length `{tpl_len}`).\n"
            "Implement `detect_peaks(x: np.ndarray, fs: float, template: np.ndarray) -> dict` implementing a normalized matched filter:\n"
            "1. Zero-mean `x` and `template`, and normalize `template` to unit L2 norm.\n"
            "2. Compute the matched-filter response `mf = signal.correlate(x0, tpl0, mode='same')`.\n"
            "3. Estimate robust background scale via MAD `noise_std = median(|mf - median(mf)|) * 1.4826` and form `z_score = (mf - median(mf)) / noise_std`.\n"
            f"4. Detect peaks via `signal.find_peaks(z_score, height={height_sigma}, distance={min_dist})` and return "
            "`{'num_peaks': int, 'peak_indices': list[int], 'max_z_score': float}`.\n"
            "Return ONLY a fenced ```python``` block."
        )
        thinking = (
            f"A matched filter maximizes output SNR for a known pulse template in colored/additive background noise by correlating "
            f"`x0 = x - mean(x)` against the zero-mean unit-energy template `tpl0` (`signal.correlate(x0, tpl0, mode='same')`, "
            "which is mathematically equivalent to convolving with the time-reversed template). "
            f"Using a MAD-based robust scale `1.4826 * median(|mf - median(mf)|)` prevents the sparse high-amplitude pulse peaks "
            f"themselves from inflating the noise estimate, so `find_peaks(z_score, height={height_sigma}, distance={min_dist})` cleanly localizes every embedded pulse."
        )
        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "matched_filter_peaks",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "dict",
                    "entry_name": "detect_peaks",
                    "input_npy": in_npy,
                    "template_npy": tpl_npy,
                    "fs": fs,
                    "ref_dict": ref_dict,
                    "tolerances": {"num_peaks": 0.0, "peak_indices": 2.0, "max_z_score": 0.25},
                },
                "visual_assets": [],
            }
        )
        global_idx += 1

    # 8. Broadcast K-Weighting (ITU-R BS.1770) & Savitzky-Golay Filtering
    for i in range(counts["kweight_savgol_dsp"]):
        if i % 2 == 0:
            # Savitzky-Golay smoothing / 1st-derivative grounded in scipy/signal/_savitzky_golay.py
            asset = ts_pool[i % len(ts_pool)]
            fs = asset.fs
            win_len = 21 if len(asset.samples) >= 512 else 15
            polyorder = 3
            deriv = 0 if i % 4 == 0 else 1
            rng = np.random.default_rng(_stable_seed(f"t1_sg_{split}_{i}"))
            x_in = asset.samples + 0.12 * rng.standard_normal(len(asset.samples))
            gold_code = "\n".join(
                [
                    "import numpy as np",
                    "from scipy import signal",
                    "",
                    "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                    "    x = np.asarray(x, dtype=np.float64)",
                    "    xd = signal.detrend(x, type='linear')",
                    f"    y = signal.savgol_filter(xd, window_length={win_len}, polyorder={polyorder}, deriv={deriv}, delta=1.0 / fs)",
                    "    return y.astype(np.float64)",
                ]
            )
            ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
            assert ex["ok"], ex
            y_ref = np.asarray(ex["result"], dtype=np.float64)
            row_id = f"w28f_dsp_{split}_savgol_{i:02d}_{asset.asset_id}"
            in_npy = _save_npy(f"{row_id}_in", x_in)
            tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)
            op_desc = "smoothed signal (`deriv=0`)" if deriv == 0 else "first time-derivative (`deriv=1`, `delta=1.0/fs`)"
            prompt_text = (
                f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
                "Implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray`:\n"
                "1. Linearly detrend the input via `scipy.signal.detrend(x, type='linear')`.\n"
                f"2. Apply a Savitzky-Golay polynomial filter (`window_length={win_len}`, `polyorder={polyorder}`) to compute the {op_desc}.\n"
                "Return ONLY a fenced ```python``` block."
            )
            thinking = (
                f"Linear detrending (`signal.detrend(x, type='linear')`) removes baseline drift from the `{asset.domain}` time-series before differentiation/smoothing. "
                f"A Savitzky-Golay filter with odd `window_length={win_len}` and `polyorder={polyorder}` fits a local cubic polynomial in each sliding window, "
                f"preserving higher-order moments and peak heights far better than a boxcar moving average while scaling the `deriv={deriv}` output accurately by `delta=1.0/fs`."
            )
        else:
            # ITU-R BS.1770-4 K-Weighting 2-stage biquad cascade (grounded in pyloudnorm / broadcast DSP)
            asset = audio_pool[i % len(audio_pool)]
            fs = 16000.0 if asset.fs == 16000.0 else 8000.0
            x_in = asset.samples.copy()
            # Bilinear-transformed 2-stage cascade: high-shelf pre-filter + 2nd-order Butterworth high-pass at 38 Hz
            f_hp = 38.0
            f_shelf = 1681.97 if fs >= 16000.0 else 1200.0
            gain_db = 4.0
            q_shelf = 0.7071752369554196
            gold_code = "\n".join(
                [
                    "import math",
                    "import numpy as np",
                    "from scipy import signal",
                    "",
                    "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:",
                    "    x = np.asarray(x, dtype=np.float64)",
                    "    # Stage 1: ITU-R BS.1770 high-shelf biquad via bilinear transform",
                    f"    G, Q, f0 = {gain_db}, {q_shelf}, {f_shelf}",
                    "    Vh = 10.0 ** (G / 20.0)",
                    "    Vb = Vh ** 0.4996667741545416",
                    "    K = math.tan(math.pi * f0 / fs)",
                    "    a0 = 1.0 + K / Q + K * K",
                    "    b_shelf = np.array([(Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0, (Vh - Vb * K / Q + K * K) / a0])",
                    "    a_shelf = np.array([1.0, 2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0])",
                    "    y = signal.lfilter(b_shelf, a_shelf, x)",
                    f"    # Stage 2: 2nd-order Butterworth RLB high-pass at {f_hp} Hz",
                    f"    sos_hp = signal.butter(2, {f_hp}, btype='highpass', fs=fs, output='sos')",
                    "    y = signal.sosfilt(sos_hp, y)",
                    "    return y.astype(np.float64)",
                ]
            )
            ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
            assert ex["ok"], ex
            y_ref = np.asarray(ex["result"], dtype=np.float64)
            row_id = f"w28f_dsp_{split}_kweight_{i:02d}_{asset.asset_id}"
            in_npy = _save_npy(f"{row_id}_in", x_in)
            tgt_npy = _save_npy(f"{row_id}_tgt", y_ref)
            prompt_text = (
                f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
                "Implement the causal ITU-R BS.1770 two-stage K-weighting filter in `process_signal(x: np.ndarray, fs: float) -> np.ndarray`:\n"
                f"1. Stage 1 high-shelf biquad (`G = {gain_db} dB`, `Q = {q_shelf}`, `f0 = {f_shelf} Hz`) using bilinear pre-warping "
                "`K = tan(pi * f0 / fs)`, `Vh = 10**(G/20)`, `Vb = Vh**0.4996667741545416`, `a0 = 1 + K/Q + K^2`, "
                "`b = [(Vh + Vb*K/Q + K^2)/a0, 2*(K^2 - Vh)/a0, (Vh - Vb*K/Q + K^2)/a0]`, `a = [1, 2*(K^2 - 1)/a0, (1 - K/Q + K^2)/a0]`, applied with `signal.lfilter`.\n"
                f"2. Stage 2 causal 2nd-order Butterworth RLB high-pass at `{f_hp} Hz` (`output='sos'` + `signal.sosfilt`).\n"
                "Return ONLY a fenced ```python``` block."
            )
            thinking = (
                f"ITU-R BS.1770 K-weighting models acoustic head diffraction with a +{gain_db} dB high-shelf at `{f_shelf} Hz` "
                f"cascaded with a Revised Low-frequency B-weighting (RLB) 2nd-order high-pass at `{f_hp} Hz`. "
                f"Using exact bilinear pre-warping `K = tan(pi * {f_shelf} / {fs:g})` gives the exact digital biquad coefficients for Stage 1 "
                "applied causally with `signal.lfilter`, followed by `signal.butter(2, 38.0, btype='highpass', fs=fs, output='sos')` via `signal.sosfilt`."
            )

        rows.append(
            {
                "id": row_id,
                "split": split,
                "track": "dsp-spectral-filter-synth",
                "subtask": "kweight_savgol_dsp",
                "oss_source": {"repo": asset.repo, "rel_path": asset.rel_path, "license": asset.license, "commit": asset.commit, "domain": asset.domain},
                "messages": [
                    {"role": "system", "content": DSP_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": thinking}, {"type": "text", "text": f"```python\n{gold_code}\n```"}]},
                ],
                "verifier": {
                    "kind": "dsp_spectral_filter",
                    "output_mode": "waveform",
                    "entry_name": "process_signal",
                    "input_npy": in_npy,
                    "target_npy": tgt_npy,
                    "fs": fs,
                    "output_fs": fs,
                    "min_snr_db": 35.0,
                    "max_rmse": 1e-3,
                    "max_fft_rel_l2": 0.03,
                    "max_spectral_l1": 0.04,
                },
                "visual_assets": [],
            }
        )
        global_idx += 1

    return rows


# ---------------------------------------------------------------------------
# Track 2: `ffmpeg-filtergraph-pipeline` (60 train / 15 eval)
# ---------------------------------------------------------------------------

FFMPEG_SYSTEM_PROMPT = (
    "You are an expert FFmpeg media pipeline and complex filtergraph (`-filter_complex`) engineer. "
    "Author or repair exact, valid `ffmpeg` CLI commands using `-filter_complex`, explicit pad labels "
    "(`[vout]`, `[aout]`), proper `setsar=1`, `setpts=PTS-STARTPTS`, `asetpts=PTS-STARTPTS`, and exact `-map` "
    "and codec/format flags. Return ONLY a single fenced ```bash``` block containing the exact `ffmpeg` command."
)


def _materialize_ffmpeg_row(
    *,
    row_id: str,
    split: str,
    subtask: str,
    oss_source: dict[str, Any],
    input_map: dict[str, str],
    expected_output: str,
    gold_cmd: str,
    prompt_text: str,
    thinking: str,
    assets_root: Path,
    check_timestamps: list[float] | None = None,
    attach_preview_strip: bool = False,
    audio_eval_sr: int | None = None,
    audio_eval_channels: int | None = None,
    lossy_audio: bool = False,
    check_pix_fmt: bool = True,
    check_fps: bool = False,
    duration_tol: float = 0.18,
    min_ssim: float = 0.90,
    max_l1: float = 0.06,
) -> dict[str, Any]:
    """Execute golden `ffmpeg` command live, capture compact reference frames/PCM + ffprobe, and emit row."""
    run_res = run_ffmpeg_sandboxed(gold_cmd, input_map, expected_output, timeout_sec=20)
    if not run_res.get("ok"):
        raise RuntimeError(f"Golden ffmpeg failed for {row_id}: {run_res}")

    td_obj = run_res["tmpdir_obj"]
    out_p: Path = run_res["out_path"]
    ref_dir = assets_root / "ffmpeg_refs" / split
    ref_dir.mkdir(parents=True, exist_ok=True)
    try:
        probe = ffprobe_file(out_p)
        if not probe.get("ok"):
            raise RuntimeError(f"Golden ffprobe failed for {row_id}: {probe}")

        ref_frame_paths: list[str] = []
        visual_assets: list[str] = []
        used_ts: list[float] = []
        if check_timestamps and probe.get("num_video", 0) > 0:
            dur = max(0.2, float(probe["duration"]))
            used_ts = [round(min(max(0.05, t), max(0.05, dur - 0.12)), 3) for t in check_timestamps]
            frames = extract_video_frames(out_p, used_ts)
            for idx, frm in enumerate(frames):
                fp = ref_dir / f"{row_id}_f{idx}.png"
                Image.fromarray(frm, mode="RGB").save(fp, format="PNG", optimize=True)
                ref_frame_paths.append(vl._to_repo_rel_or_abs(fp))
            if attach_preview_strip:
                strip_p = ref_dir / f"{row_id}_strip.png"
                make_frame_strip_png(frames, [f"t={t:.2f}s" for t in used_ts], strip_p)
                visual_assets.append(vl._to_repo_rel_or_abs(strip_p))

        ref_audio_npy: str | None = None
        if audio_eval_sr and audio_eval_channels and probe.get("num_audio", 0) > 0:
            pcm = decode_audio_f32(out_p, sample_rate=audio_eval_sr, channels=audio_eval_channels)
            ap = ref_dir / f"{row_id}_pcm.npy"
            np.save(ap, np.round(np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16))
            ref_audio_npy = vl._to_repo_rel_or_abs(ap)

        verifier: dict[str, Any] = {
            "kind": "ffmpeg_filtergraph",
            "require_filter_complex": True,
            "input_map": dict(input_map),
            "expected_output": expected_output,
            "ref_probe": probe,
            "duration_tol": duration_tol,
            "check_pix_fmt": check_pix_fmt,
            "check_fps": check_fps,
            "min_ssim": min_ssim,
            "max_l1": max_l1,
        }
        if ref_frame_paths:
            verifier["check_timestamps"] = used_ts
            verifier["ref_frame_paths"] = ref_frame_paths
        if ref_audio_npy:
            verifier["ref_audio_npy"] = ref_audio_npy
            verifier["audio_eval_sr"] = int(audio_eval_sr)
            verifier["audio_eval_channels"] = int(audio_eval_channels)
            verifier["lossy_audio"] = bool(lossy_audio)
            verifier["min_audio_snr_db"] = 18.0 if lossy_audio else 28.0
            verifier["min_audio_spec_corr"] = 0.96 if lossy_audio else 0.985

        user_content: Any = (
            [{"type": "image_path", "path": visual_assets[0]}, {"type": "text", "text": prompt_text}]
            if visual_assets
            else prompt_text
        )
        return {
            "id": row_id,
            "split": split,
            "track": "ffmpeg-filtergraph-pipeline",
            "subtask": subtask,
            "oss_source": oss_source,
            "messages": [
                {"role": "system", "content": FFMPEG_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking},
                        {"type": "text", "text": f"```bash\n{gold_cmd}\n```"},
                    ],
                },
            ],
            "verifier": verifier,
            "visual_assets": visual_assets,
        }
    finally:
        td_obj.cleanup()


def _build_track2_rows(split: str, assets_root: Path, fx: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 60 train / 15 eval rows for `ffmpeg-filtergraph-pipeline` across 8 filtergraph families."""
    counts = (
        {
            "video_hstack_vstack": 8,
            "video_timed_overlay": 8,
            "video_trim_concat": 8,
            "video_crop_pad_grade": 7,
            "audio_eq_bandpass": 8,
            "audio_mix_delay_pan": 7,
            "audio_trim_atempo_concat": 7,
            "av_mux_loudnorm_overlay": 7,
        }
        if split == "train"
        else {
            "video_hstack_vstack": 2,
            "video_timed_overlay": 2,
            "video_trim_concat": 2,
            "video_crop_pad_grade": 2,
            "audio_eq_bandpass": 2,
            "audio_mix_delay_pan": 2,
            "audio_trim_atempo_concat": 2,
            "av_mux_loudnorm_overlay": 1,
        }
    )

    vids = ["vid_a", "vid_b", "vid_c"]
    auds = ["aud_a", "aud_b", "aud_c", "aud_d", "aud_e"]
    imgs = ["img_cover", "img_overlay", "img_sea1", "img_formula", "img_sea2"]
    rows: list[dict[str, Any]] = []

    def _src_meta(key: str) -> dict[str, Any]:
        f = fx[key]
        return {"repo": f["repo"], "rel_path": f["rel_path"], "license": f["license"], "commit": f["commit"], "kind": f["kind"]}

    # 1. Multi-input Video Composition (`hstack` / `vstack` + `scale` + `pad` + `setsar`)
    for i in range(counts["video_hstack_vstack"]):
        v0_k = vids[i % len(vids)]
        v1_k = vids[(i + 1) % len(vids)]
        stack_op = "hstack" if i % 2 == 0 else "vstack"
        tile_w, tile_h = (128, 96) if i % 3 == 0 else (160, 120) if i % 3 == 1 else (120, 90)
        fps = 12 if i % 2 == 0 else 15
        apply_fx1 = ["hflip", "hue=s=0", "eq=contrast=1.25:brightness=0.05", "vflip"][i % 4]
        is_debug = (i % 2 == 1)

        fc = (
            f"[0:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
            f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color=0x101820,setsar=1,fps={fps}[v0];"
            f"[1:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
            f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color=0x101820,setsar=1,fps={fps},{apply_fx1}[v1];"
            f"[v0][v1]{stack_op}=inputs=2:shortest=1[vout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.mp4 -i in1.mp4 -filter_complex "{fc}" '
            f'-map "[vout]" -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p out.mp4'
        )
        out_w = tile_w * 2 if stack_op == "hstack" else tile_w
        out_h = tile_h if stack_op == "hstack" else tile_h * 2
        if is_debug:
            buggy_cmd = (
                f'ffmpeg -y -i in0.mp4 -i in1.mp4 -filter_complex '
                f'"[0:v]scale={tile_w}:{tile_h}[v0];[1:v]{apply_fx1}[v1];[v0][v1]{stack_op}[vout]" '
                f'-map "[vout]" -c:v libx264 out.mp4'
            )
            prompt_text = (
                f"Workspace inputs (real OSS media from `{fx[v0_k]['repo']}` and `{fx[v1_k]['repo']}`): `in0.mp4`, `in1.mp4`.\n"
                f"The broken FFmpeg command below fails or distorts aspect ratio when stacking mismatched streams:\n"
                f"```bash\n{buggy_cmd}\n```\n"
                f"Repair it so BOTH inputs are aspect-preserving scaled & centered-padded to `{tile_w}x{tile_h}` with "
                f"`color=0x101820`, `setsar=1`, `fps={fps}`, stream 1 applies `{apply_fx1}`, stacked via `{stack_op}=inputs=2:shortest=1` "
                f"(final output `{out_w}x{out_h}`, `libx264`, `yuv420p`, `out.mp4`).\n"
                "Inspect the attached target frame strip and return ONLY the fixed ```bash``` `ffmpeg` command."
            )
        else:
            prompt_text = (
                f"Workspace inputs (real OSS media from `{fx[v0_k]['repo']}` and `{fx[v1_k]['repo']}`): `in0.mp4`, `in1.mp4`.\n"
                f"Write a single `ffmpeg` command with `-filter_complex` to compose `in0.mp4` and `in1.mp4` using `{stack_op}=inputs=2:shortest=1`:\n"
                f"1. Scale each input with `force_original_aspect_ratio=decrease` and center-pad onto `{tile_w}x{tile_h}` (`color=0x101820`), `setsar=1`, `fps={fps}`.\n"
                f"2. Apply `{apply_fx1}` to stream 1 (`[1:v]`) before stacking.\n"
                f"3. Map `[vout]` to `out.mp4` (`{out_w}x{out_h}`, `-c:v libx264 -pix_fmt yuv420p`).\n"
                "Inspect the attached target frame strip and return ONLY the ```bash``` `ffmpeg` command."
            )
        thinking = (
            f"`{stack_op}` requires matching {'heights' if stack_op == 'hstack' else 'widths'} and consistent SAR/timestamps across inputs. "
            f"Scaling each input with `scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease` followed by "
            f"`pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:color=0x101820,setsar=1,fps={fps}` guarantees identical `{tile_w}x{tile_h}` geometry and cadence. "
            f"Applying `{apply_fx1}` to `[1:v]` before `[v0][v1]{stack_op}=inputs=2:shortest=1[vout]` produces the exact `{out_w}x{out_h}` composite in `yuv420p`."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_stack_{i:02d}",
                split=split,
                subtask="video_hstack_vstack",
                oss_source=_src_meta(v0_k),
                input_map={"in0.mp4": fx[v0_k]["path"], "in1.mp4": fx[v1_k]["path"]},
                expected_output="out.mp4",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                check_timestamps=[0.3, 1.1],
                attach_preview_strip=True,
                check_fps=True,
            )
        )

    # 2. Timed Picture-in-Picture / Alpha `overlay` + `scale` + `eq`/`boxblur`
    for i in range(counts["video_timed_overlay"]):
        v_k = vids[i % len(vids)]
        im_k = imgs[i % len(imgs)]
        ow, oh = (48, 36) if i % 2 == 0 else (56, 42)
        ox = 8 + 12 * (i % 4)
        oy = 8 + 10 * ((i + 1) % 3)
        t0, t1 = (0.5, 1.4) if i % 2 == 0 else (0.3, 1.2)
        base_fx = ["eq=brightness=0.04:contrast=1.15", "boxblur=2:1", "hue=s=0.6", "hflip"][i % 4]
        fc = (
            f"[0:v]scale=160:120,setsar=1,{base_fx}[bg];"
            f"[1:v]scale={ow}:{oh},format=rgba[ov];"
            f"[bg][ov]overlay=x={ox}:y={oy}:enable='between(t,{t0},{t1})'[vout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.mp4 -i in1.png -filter_complex "{fc}" '
            f'-map "[vout]" -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p out.mp4'
        )
        prompt_text = (
            f"Workspace inputs (real OSS media from `{fx[v_k]['repo']}` and `{fx[im_k]['repo']}`): `in0.mp4`, `in1.png`.\n"
            "Build an `ffmpeg` `-filter_complex` command that:\n"
            f"1. Scales `in0.mp4` to `160x120` (`setsar=1`) and applies `{base_fx}` as `[bg]`.\n"
            f"2. Scales `in1.png` to `{ow}x{oh}` (`format=rgba`) as `[ov]`.\n"
            f"3. Composites `[ov]` onto `[bg]` at `x={ox}, y={oy}` ONLY during `between(t,{t0},{t1})` via `overlay`'s `enable` expression.\n"
            "4. Outputs `out.mp4` (`libx264`, `yuv420p`). Check the attached target frames (before and during overlay window).\n"
            "Return ONLY a fenced ```bash``` block."
        )
        thinking = (
            f"To composite `in1.png` only inside `[{t0}s, {t1}s]`, we normalize `[0:v]` to `160x120` with `setsar=1` and `{base_fx}`, "
            f"resize `[1:v]` to `{ow}x{oh}` in `rgba` so alpha transparency is preserved, and wire `[bg][ov]overlay=x={ox}:y={oy}:enable='between(t,{t0},{t1})'[vout]`. "
            "Notice single quotes around `between(t,...)` prevent filtergraph comma parsing from splitting the overlay options."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_overlay_{i:02d}",
                split=split,
                subtask="video_timed_overlay",
                oss_source=_src_meta(im_k),
                input_map={"in0.mp4": fx[v_k]["path"], "in1.png": fx[im_k]["path"]},
                expected_output="out.mp4",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                check_timestamps=[0.12, round((t0 + t1) * 0.5, 2)],
                attach_preview_strip=True,
            )
        )

    # 3. Video Trim, `setpts`, Segment FX & `concat` Filtergraph
    for i in range(counts["video_trim_concat"]):
        v_k = vids[i % len(vids)]
        s1_a, s1_b = 0.0, 0.7
        s2_a, s2_b = 0.9, 1.6
        fx1 = ["hue=s=0", "hflip", "eq=contrast=1.3", "vflip"][i % 4]
        fx2 = ["negate", "boxblur=2:1", "eq=brightness=0.08:saturation=1.4", "hflip"][(i + 1) % 4]
        is_debug = (i % 2 == 1)
        fc = (
            f"[0:v]split=2[a][b];"
            f"[a]trim=start={s1_a}:end={s1_b},setpts=PTS-STARTPTS,{fx1}[s1];"
            f"[b]trim=start={s2_a}:end={s2_b},setpts=PTS-STARTPTS,{fx2}[s2];"
            f"[s1][s2]concat=n=2:v=1:a=0[vout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.mp4 -filter_complex "{fc}" '
            f'-map "[vout]" -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p out.mp4'
        )
        if is_debug:
            buggy_cmd = (
                f'ffmpeg -y -i in0.mp4 -filter_complex '
                f'"[0:v]trim=start={s1_a}:end={s1_b},{fx1}[s1];[0:v]trim=start={s2_a}:end={s2_b},{fx2}[s2];[s1][s2]concat=n=2:v=1:a=0[vout]" '
                f'-map "[vout]" -c:v libx264 out.mp4'
            )
            prompt_text = (
                f"Workspace input (real OSS video from `{fx[v_k]['repo']}`): `in0.mp4`.\n"
                f"Debug the broken trim-and-concat command below (which omits `split=2` and `setpts=PTS-STARTPTS`, causing PTS stalls/errors):\n"
                f"```bash\n{buggy_cmd}\n```\n"
                f"Fix it so segment 1 (`{s1_a}..{s1_b}s` with `{fx1}`) and segment 2 (`{s2_a}..{s2_b}s` with `{fx2}`) concatenate cleanly to `~1.4s` in `out.mp4` (`yuv420p`).\n"
                "Return ONLY the repaired ```bash``` `ffmpeg` command."
            )
        else:
            prompt_text = (
                f"Workspace input (real OSS video from `{fx[v_k]['repo']}`): `in0.mp4`.\n"
                "Write an `ffmpeg` `-filter_complex` command that splits `[0:v]` into two branches:\n"
                f"- Branch 1: `trim=start={s1_a}:end={s1_b},setpts=PTS-STARTPTS,{fx1}`\n"
                f"- Branch 2: `trim=start={s2_a}:end={s2_b},setpts=PTS-STARTPTS,{fx2}`\n"
                "Concatenate both branches with `concat=n=2:v=1:a=0` and encode `out.mp4` (`libx264`, `yuv420p`).\n"
                "Return ONLY a fenced ```bash``` block."
            )
        thinking = (
            f"Reusing `[0:v]` twice inside a filtergraph requires `split=2[a][b]`. After `trim=start=...:end=...`, "
            f"each trimmed segment retains its original presentation timestamps, so without `setpts=PTS-STARTPTS` the `concat` filter "
            f"produces frozen frames or non-monotonic timestamps. Applying `{fx1}` on `[a]` (`{s1_a}-{s1_b}s`) and `{fx2}` on `[b]` (`{s2_a}-{s2_b}s`) "
            f"then wiring `[s1][s2]concat=n=2:v=1:a=0[vout]` yields a seamless 1.4s `yuv420p` video."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_vconcat_{i:02d}",
                split=split,
                subtask="video_trim_concat",
                oss_source=_src_meta(v_k),
                input_map={"in0.mp4": fx[v_k]["path"]},
                expected_output="out.mp4",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                check_timestamps=[0.35, 1.05],
                attach_preview_strip=(i % 2 == 0),
            )
        )

    # 4. Video Crop, Transpose/Rotate, Pad & Color Grading
    for i in range(counts["video_crop_pad_grade"]):
        v_k = vids[i % len(vids)]
        cw, ch, cx, cy = (112, 84, 24, 18) if i % 2 == 0 else (96, 72, 16, 12)
        pw, ph = (160, 120) if i % 2 == 0 else (144, 108)
        xform = ["transpose=1", "hflip", "transpose=2", "vflip"][i % 4]
        grade = ["eq=contrast=1.2:saturation=1.3", "hue=h=35:s=1.1", "eq=gamma=1.25:brightness=0.04"][i % 3]
        pad_col = ["0x1a2233", "0x201824", "0x0e241c"][i % 3]
        fc = (
            f"[0:v]crop={cw}:{ch}:{cx}:{cy},{xform},"
            f"scale={pw}:{ph}:force_original_aspect_ratio=decrease,"
            f"pad={pw}:{ph}:(ow-iw)/2:(oh-ih)/2:color={pad_col},setsar=1,{grade}[vout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.mp4 -filter_complex "{fc}" '
            f'-map "[vout]" -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p out.mp4'
        )
        prompt_text = (
            f"Workspace input (real OSS video from `{fx[v_k]['repo']}`): `in0.mp4`.\n"
            "Write an `ffmpeg` `-filter_complex` command applying this exact ordered geometry & color pipeline:\n"
            f"1. `crop={cw}:{ch}:{cx}:{cy}`\n"
            f"2. Spatial transform `{xform}`\n"
            f"3. `scale={pw}:{ph}:force_original_aspect_ratio=decrease` then center-pad to `{pw}x{ph}` with `color={pad_col}` and `setsar=1`\n"
            f"4. Color grade `{grade}`\n"
            "Map `[vout]` to `out.mp4` (`libx264`, `yuv420p`). Check the attached target frame strip.\n"
            "Return ONLY a fenced ```bash``` block."
        )
        thinking = (
            f"Filter order matters because `crop={cw}:{ch}:{cx}:{cy}` extracts the sub-region before `{xform}` changes orientation/aspect ratio, "
            f"and `scale={pw}:{ph}:force_original_aspect_ratio=decrease` + `pad={pw}:{ph}:(ow-iw)/2:(oh-ih)/2:color={pad_col}` guarantees exact `{pw}x{ph}` "
            f"output dimensions with square pixels (`setsar=1`). Applying `{grade}` last grades the padded canvas consistently."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_vgrade_{i:02d}",
                split=split,
                subtask="video_crop_pad_grade",
                oss_source=_src_meta(v_k),
                input_map={"in0.mp4": fx[v_k]["path"]},
                expected_output="out.mp4",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                check_timestamps=[0.4, 1.2],
                attach_preview_strip=True,
            )
        )

    # 5. Audio Conditioning Chain (`aresample` + `highpass` + `lowpass` + `equalizer` + `volume`)
    for i in range(counts["audio_eq_bandpass"]):
        a_k = auds[i % len(auds)]
        target_sr = 16000 if i % 2 == 0 else 8000
        target_ch = 1
        hp_hz = 120 + 60 * (i % 3)
        lp_hz = 2800 + 400 * (i % 3) if target_sr == 16000 else 2200 + 300 * (i % 3)
        eq_f = 800 + 250 * (i % 4)
        eq_q = 2.0 if i % 2 == 0 else 3.0
        eq_g = 4.5 if i % 2 == 0 else -5.0
        vol_db = -2.0 if i % 2 == 0 else -3.5
        is_debug = (i % 2 == 1)

        fc = (
            f"[0:a]aresample={target_sr},aformat=channel_layouts=mono,"
            f"highpass=f={hp_hz}:poles=2,lowpass=f={lp_hz}:poles=2,"
            f"equalizer=f={eq_f}:t=q:w={eq_q}:g={eq_g},volume={vol_db}dB[aout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.wav -filter_complex "{fc}" '
            f'-map "[aout]" -ar {target_sr} -ac {target_ch} -c:a pcm_s16le out.wav'
        )
        if is_debug:
            buggy_cmd = (
                f'ffmpeg -y -i in0.wav -filter_complex '
                f'"[0:a]highpass=f={lp_hz},lowpass=f={hp_hz},equalizer=f={eq_f}:g={eq_g}[aout]" '
                f'-map "[aout]" -c:a pcm_s16le out.wav'
            )
            prompt_text = (
                f"Workspace input (real OSS audio from `{fx[a_k]['repo']}`, `{fx[a_k]['rel_path']}`): `in0.wav`.\n"
                f"Debug and fix the broken FFmpeg audio EQ command below (swapped highpass/lowpass cutoffs, missing resample/mono layout, missing Q-width & volume):\n"
                f"```bash\n{buggy_cmd}\n```\n"
                f"Target pipeline: `aresample={target_sr}`, `aformat=channel_layouts=mono`, `highpass=f={hp_hz}:poles=2`, "
                f"`lowpass=f={lp_hz}:poles=2`, `equalizer=f={eq_f}:t=q:w={eq_q}:g={eq_g}`, `volume={vol_db}dB` -> `out.wav` (`pcm_s16le`, `{target_sr} Hz`, mono).\n"
                "Return ONLY the fixed ```bash``` `ffmpeg` command."
            )
        else:
            prompt_text = (
                f"Workspace input (real OSS audio from `{fx[a_k]['repo']}`, `{fx[a_k]['rel_path']}`): `in0.wav`.\n"
                "Write an `ffmpeg` `-filter_complex` audio conditioning command:\n"
                f"1. Resample to `{target_sr} Hz` and force mono (`aresample={target_sr},aformat=channel_layouts=mono`).\n"
                f"2. Band-limit with 2-pole Butterworth `highpass=f={hp_hz}:poles=2` and `lowpass=f={lp_hz}:poles=2`.\n"
                f"3. Apply peaking EQ `equalizer=f={eq_f}:t=q:w={eq_q}:g={eq_g}` and gain `volume={vol_db}dB`.\n"
                f"4. Output `out.wav` (`-ar {target_sr} -ac 1 -c:a pcm_s16le`).\n"
                "Return ONLY a fenced ```bash``` block."
            )
        thinking = (
            f"Resampling first (`aresample={target_sr}`) and downmixing to mono (`aformat=channel_layouts=mono`) ensures all biquad filters "
            f"compute their bilinear coefficients at the exact `{target_sr} Hz` sampling rate (Nyquist `{target_sr // 2} Hz`). "
            f"Cascading `highpass=f={hp_hz}:poles=2`, `lowpass=f={lp_hz}:poles=2`, peaking `equalizer=f={eq_f}:t=q:w={eq_q}:g={eq_g}`, "
            f"and `volume={vol_db}dB` into `[aout]` and encoding `pcm_s16le` yields clean, lossless verified PCM."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_aeq_{i:02d}",
                split=split,
                subtask="audio_eq_bandpass",
                oss_source=_src_meta(a_k),
                input_map={"in0.wav": fx[a_k]["path"]},
                expected_output="out.wav",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                audio_eval_sr=target_sr,
                audio_eval_channels=target_ch,
                check_pix_fmt=False,
            )
        )

    # 6. Multi-Input Audio Mixing, Delay & Stereo Panning (`adelay` + `volume` + `amix` / `amerge`+`pan`)
    for i in range(counts["audio_mix_delay_pan"]):
        a0_k = auds[i % len(auds)]
        a1_k = auds[(i + 1) % len(auds)]
        delay_ms = 120 + 60 * (i % 4)
        g0 = 0.7 if i % 2 == 0 else 0.8
        g1 = 0.45 if i % 2 == 0 else 0.5
        make_stereo_pan = (i % 2 == 1)

        if make_stereo_pan:
            fc = (
                f"[0:a]aresample=16000,aformat=channel_layouts=mono,volume={g0}[a0];"
                f"[1:a]aresample=16000,aformat=channel_layouts=mono,adelay={delay_ms}:all=1,volume={g1}[a1];"
                f"[a0][a1]amerge=inputs=2,pan=stereo|c0=0.8*c0+0.2*c1|c1=0.2*c0+0.8*c1[aout]"
            )
            out_ch = 2
            op_desc = (
                f"merge both mono branches (`amerge=inputs=2`) and apply stereo panning matrix "
                f"`pan=stereo|c0=0.8*c0+0.2*c1|c1=0.2*c0+0.8*c1` to stereo `out.wav` (`16000 Hz`, 2ch `pcm_s16le`)"
            )
        else:
            fc = (
                f"[0:a]aresample=16000,aformat=channel_layouts=mono,volume={g0}[a0];"
                f"[1:a]aresample=16000,aformat=channel_layouts=mono,adelay={delay_ms}:all=1,volume={g1}[a1];"
                f"[a0][a1]amix=inputs=2:duration=shortest:dropout_transition=0:normalize=0[aout]"
            )
            out_ch = 1
            op_desc = (
                "mix both mono branches with `amix=inputs=2:duration=shortest:dropout_transition=0:normalize=0` "
                "into mono `out.wav` (`16000 Hz`, 1ch `pcm_s16le`)"
            )

        gold_cmd = (
            f'ffmpeg -y -i in0.wav -i in1.wav -filter_complex "{fc}" '
            f'-map "[aout]" -ar 16000 -ac {out_ch} -c:a pcm_s16le out.wav'
        )
        prompt_text = (
            f"Workspace inputs (real OSS audio from `{fx[a0_k]['repo']}` and `{fx[a1_k]['repo']}`): `in0.wav`, `in1.wav`.\n"
            "Write an `ffmpeg` `-filter_complex` command that:\n"
            f"1. Resamples `[0:a]` to `16000 Hz` mono and scales linear amplitude by `volume={g0}` -> `[a0]`.\n"
            f"2. Resamples `[1:a]` to `16000 Hz` mono, delays by `{delay_ms} ms` (`adelay={delay_ms}:all=1`), and scales by `volume={g1}` -> `[a1]`.\n"
            f"3. Combine `[a0][a1]` to {op_desc}.\n"
            "Return ONLY a fenced ```bash``` block."
        )
        thinking = (
            f"Both inputs must share `16000 Hz` mono format before combining. `adelay={delay_ms}:all=1` shifts `[1:a]` by `{delay_ms} ms` across all channels. "
            + (
                "`amerge=inputs=2` joins the two mono streams into a 2-channel layout (`c0`, `c1`) so `pan=stereo|c0=0.8*c0+0.2*c1|c1=0.2*c0+0.8*c1` creates an exact 80/20 stereo cross-feed."
                if make_stereo_pan
                else "`amix=inputs=2:duration=shortest:dropout_transition=0:normalize=0` sums the already-scaled streams directly without FFmpeg's default `1/N` auto-normalization halving the gain."
            )
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_amix_{i:02d}",
                split=split,
                subtask="audio_mix_delay_pan",
                oss_source=_src_meta(a0_k),
                input_map={"in0.wav": fx[a0_k]["path"], "in1.wav": fx[a1_k]["path"]},
                expected_output="out.wav",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                audio_eval_sr=16000,
                audio_eval_channels=out_ch,
                check_pix_fmt=False,
            )
        )

    # 7. Audio Trim, `atempo`, `afade` & `concat` Pipeline
    for i in range(counts["audio_trim_atempo_concat"]):
        a_k = auds[i % len(auds)]
        # Ensure trim windows fit even 1.0s clips safely
        d_avail = float(fx[a_k]["duration"])
        e1 = 0.45 if d_avail <= 1.1 else 0.60
        s2 = 0.50 if d_avail <= 1.1 else 0.75
        e2 = 0.95 if d_avail <= 1.1 else 1.35
        tempo = [1.25, 0.8, 1.5, 0.9][i % 4]
        fade_d = 0.08
        fc = (
            f"[0:a]aresample=16000,aformat=channel_layouts=mono,asplit=2[p1][p2];"
            f"[p1]atrim=start=0.0:end={e1},asetpts=PTS-STARTPTS,afade=t=in:st=0:d={fade_d}[s1];"
            f"[p2]atrim=start={s2}:end={e2},asetpts=PTS-STARTPTS,atempo={tempo},afade=t=out:st={round((e2-s2)/tempo - fade_d, 3)}:d={fade_d}[s2];"
            f"[s1][s2]concat=n=2:v=0:a=1[aout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.wav -filter_complex "{fc}" '
            f'-map "[aout]" -ar 16000 -ac 1 -c:a pcm_s16le out.wav'
        )
        fade_out_st = round((e2 - s2) / tempo - fade_d, 3)
        prompt_text = (
            f"Workspace input (real OSS audio from `{fx[a_k]['repo']}`, `{fx[a_k]['rel_path']}`): `in0.wav`.\n"
            "Write an `ffmpeg` `-filter_complex` command that resamples to `16000 Hz` mono, splits via `asplit=2`, and concatenates two edited segments:\n"
            f"- Segment 1: `atrim=start=0.0:end={e1}`, `asetpts=PTS-STARTPTS`, fade-in `afade=t=in:st=0:d={fade_d}`.\n"
            f"- Segment 2: `atrim=start={s2}:end={e2}`, `asetpts=PTS-STARTPTS`, time-stretch `atempo={tempo}`, fade-out `afade=t=out:st={fade_out_st}:d={fade_d}`.\n"
            "Concatenate via `concat=n=2:v=0:a=1` and write `out.wav` (`16000 Hz`, mono, `pcm_s16le`).\n"
            "Return ONLY a fenced ```bash``` block."
        )
        thinking = (
            f"Splitting the resampled mono audio stream with `asplit=2` avoids multiple-consumption errors on `[0:a]`. "
            f"Each trimmed slice resets audio timestamps via `asetpts=PTS-STARTPTS`. Because `atempo={tempo}` changes segment 2's duration "
            f"from `{e2 - s2:.2f}s` to `{(e2 - s2)/tempo:.3f}s`, placing `afade=t=out:st={fade_out_st}:d={fade_d}` AFTER `atempo` fades the exact final `{fade_d}s` "
            "before `concat=n=2:v=0:a=1[aout]` joins both segments."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_aconcat_{i:02d}",
                split=split,
                subtask="audio_trim_atempo_concat",
                oss_source=_src_meta(a_k),
                input_map={"in0.wav": fx[a_k]["path"]},
                expected_output="out.wav",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                audio_eval_sr=16000,
                audio_eval_channels=1,
                check_pix_fmt=False,
            )
        )

    # 8. Synchronized Audio + Video Complex Filtergraph (`[0:v]` + `[1:a]` + optional `[2:v]` overlay)
    for i in range(counts["av_mux_loudnorm_overlay"]):
        v_k = vids[i % len(vids)]
        a_k = auds[i % len(auds)]
        im_k = imgs[i % len(imgs)]
        dur = 1.0 if float(fx[a_k]["duration"]) <= 1.1 else 1.4
        use_loudnorm = (i % 2 == 1)
        hp_hz = 100 + 50 * (i % 3)
        eq_f = 1000 + 300 * (i % 3)
        aud_stage = (
            f"highpass=f={hp_hz},loudnorm=I=-16:TP=-1.5:LRA=11"
            if use_loudnorm
            else f"highpass=f={hp_hz},equalizer=f={eq_f}:t=q:w=2.0:g=3.0,volume=-2dB"
        )
        fc = (
            f"[0:v]trim=start=0:end={dur},setpts=PTS-STARTPTS,scale=160:120,setsar=1[bg];"
            f"[2:v]scale=40:30,format=rgba[logo];"
            f"[bg][logo]overlay=x=112:y=8[vout];"
            f"[1:a]atrim=start=0:end={dur},asetpts=PTS-STARTPTS,aresample=16000,aformat=channel_layouts=mono,{aud_stage}[aout]"
        )
        gold_cmd = (
            f'ffmpeg -y -i in0.mp4 -i in1.wav -i in2.png -filter_complex "{fc}" '
            f'-map "[vout]" -map "[aout]" -c:v libx264 -preset veryfast -crf 22 -pix_fmt yuv420p '
            f'-c:a aac -b:a 96k -ar 16000 -ac 1 out.mp4'
        )
        prompt_text = (
            f"Workspace inputs (real OSS media from `{fx[v_k]['repo']}`, `{fx[a_k]['repo']}`, and `{fx[im_k]['repo']}`): "
            "`in0.mp4` (video), `in1.wav` (audio), `in2.png` (watermark badge).\n"
            "Write a single synchronized audio+video `ffmpeg` `-filter_complex` command producing `out.mp4`:\n"
            f"1. Video branch: trim `[0:v]` to `0..{dur}s` (`setpts=PTS-STARTPTS`), scale to `160x120` (`setsar=1`), "
            "scale `[2:v]` to `40x30` (`format=rgba`), and overlay at `x=112, y=8` -> `[vout]`.\n"
            f"2. Audio branch: trim `[1:a]` to `0..{dur}s` (`asetpts=PTS-STARTPTS`), `aresample=16000,aformat=channel_layouts=mono`, "
            f"then apply `{aud_stage}` -> `[aout]`.\n"
            "3. Map both `[vout]` and `[aout]` to `out.mp4` (`libx264` `yuv420p` + `aac` `16000 Hz` mono).\n"
            "Return ONLY a fenced ```bash``` block."
        )
        thinking = (
            f"This 3-input A/V filtergraph processes video (`[0:v]` + `[2:v]` watermark at `x=112,y=8`) and audio (`[1:a]`) in parallel "
            f"inside one `-filter_complex` graph, trimming both streams cleanly to `0..{dur}s` with `setpts=PTS-STARTPTS` and `asetpts=PTS-STARTPTS` "
            f"so A/V durations match. Applying `{aud_stage}` at `16000 Hz` mono and mapping `-map \"[vout]\" -map \"[aout]\"` muxes both streams into `out.mp4`."
        )
        rows.append(
            _materialize_ffmpeg_row(
                row_id=f"w28f_ff_{split}_avmux_{i:02d}",
                split=split,
                subtask="av_mux_loudnorm_overlay",
                oss_source=_src_meta(v_k),
                input_map={"in0.mp4": fx[v_k]["path"], "in1.wav": fx[a_k]["path"], "in2.png": fx[im_k]["path"]},
                expected_output="out.mp4",
                gold_cmd=gold_cmd,
                prompt_text=prompt_text,
                thinking=thinking,
                assets_root=assets_root,
                check_timestamps=[0.3, round(dur - 0.25, 2)],
                attach_preview_strip=True,
                audio_eval_sr=16000,
                audio_eval_channels=1,
                lossy_audio=True,
            )
        )

    return rows


# ---------------------------------------------------------------------------
# Track 3: `dsp-vloop-spectral-debug` (60 train / 15 eval, Live DspLoopEnv)
# ---------------------------------------------------------------------------

VLOOP_SYSTEM_PROMPT = (
    "You are an expert Digital Signal Processing (DSP) debugging engineer with access to the "
    "`render_spectrum(python_code)` visual-spectral inspection tool. "
    "Iteratively author, run, and visually inspect candidate Python `scipy.signal` implementations "
    "using the returned `TARGET | CANDIDATE | 3x DIFF` STFT spectrogram + zoomed waveform overlay and "
    "measured metrics (`snr_db`, `spectral_l1`, `peak_freq_err_hz`, `phase_lag_samples`, `band_errors_db`). "
    "When verified (`passed: true`), output ONLY the final clean fenced ```python``` block without `<tool_call>`."
)


def _run_vloop_trajectory(
    *,
    row_id: str,
    split: str,
    subtask: str,
    asset: OssSignalAsset,
    x_in: np.ndarray,
    y_ref: np.ndarray,
    fs: float,
    out_fs: float,
    prompt_body: str,
    draft_steps: list[tuple[str, str, Any]],
    final_code: str,
    final_thinking_fn: Any,
    assets_root: Path,
) -> dict[str, Any]:
    """Execute a real 2-to-3-turn trajectory live inside `DspLoopEnv` and enforce monotonic SNR lift."""
    sig_dir = assets_root / "signals_vloop" / split
    vloop_dir = assets_root / "vloop" / split
    sig_dir.mkdir(parents=True, exist_ok=True)
    vloop_dir.mkdir(parents=True, exist_ok=True)

    in_p = sig_dir / f"{row_id}_in.npy"
    tgt_p = sig_dir / f"{row_id}_tgt.npy"
    np.save(in_p, np.asarray(x_in, dtype=np.float32))
    np.save(tgt_p, np.asarray(y_ref, dtype=np.float32))

    # Render initial contaminated input spectrogram + target reference spectrogram for User Turn 0
    in_spec_p = vloop_dir / f"{row_id}__input_spec.png"
    tgt_spec_p = vloop_dir / f"{row_id}__target_spec.png"
    render_waveform_spectrogram_png(x_in, fs, in_spec_p, title=f"INPUT ({asset.domain})")
    render_waveform_spectrogram_png(y_ref, out_fs, tgt_spec_p, title=f"TARGET ({asset.domain})")
    in_spec_rel = vl._to_repo_rel_or_abs(in_spec_p)
    tgt_spec_rel = vl._to_repo_rel_or_abs(tgt_spec_p)

    max_turns = len(draft_steps) + 2
    contract = format_dsp_tool_contract(max_turns=max_turns)
    user_text = (
        f"Source OSS dataset: `{asset.repo}` (`{asset.rel_path}`, {asset.description}, `fs = {fs:g} Hz`, `N = {len(x_in)}`).\n"
        "Image 1 shows the raw/contaminated input signal (waveform + STFT spectrogram + Welch PSD). "
        "Image 2 shows the desired target output signal's waveform + spectrogram + Welch PSD.\n"
        f"{prompt_body}\n\n{contract}"
    )

    verifier = {
        "kind": "dsp_vloop_spectral",
        "output_mode": "waveform",
        "entry_name": "process_signal",
        "input_npy": vl._to_repo_rel_or_abs(in_p),
        "target_npy": vl._to_repo_rel_or_abs(tgt_p),
        "fs": fs,
        "output_fs": out_fs,
        "min_snr_db": 35.0,
        "max_rmse": 1e-3,
        "max_fft_rel_l2": 0.03,
        "max_spectral_l1": 0.04,
    }
    seed_row = {
        "id": row_id,
        "verifier": verifier,
        "messages": [
            {"role": "system", "content": VLOOP_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_path", "path": in_spec_rel},
                    {"type": "image_path", "path": tgt_spec_rel},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
    }

    env = DspLoopEnv(seed_row, artifact_dir=vloop_dir, max_turns=max_turns, file_prefix=row_id)
    prev_obs: dict[str, Any] | None = None
    turn_metrics: list[dict[str, Any]] = []
    tool_img_paths: list[str] = [in_spec_rel, tgt_spec_rel]

    for step_idx, (bug_tag, cand_code, thinking_fn) in enumerate(draft_steps):
        thinking = thinking_fn(prev_obs)
        res = env.step({"name": "render_spectrum", "arguments": {"python_code": cand_code}}, thinking=thinking)
        obs = dict(res.tool_result)
        if obs.get("image_path"):
            tool_img_paths.append(str(obs["image_path"]))
        turn_metrics.append(
            {
                "turn": res.turn,
                "tag": bug_tag,
                "snr_db": obs.get("snr_db"),
                "spectral_l1": obs.get("spectral_l1"),
                "peak_freq_err_hz": obs.get("peak_freq_err_hz"),
                "phase_lag_samples": obs.get("phase_lag_samples"),
                "band_errors_db": obs.get("band_errors_db"),
                "passed": bool(obs.get("passed")),
            }
        )
        if step_idx == 0 and obs.get("passed"):
            raise RuntimeError(f"Track 3 Turn-1 draft unexpectedly passed for {row_id}: {obs}")
        prev_obs = obs

    # Final verification call OR direct final answer after inspecting Turn 1/2 diagnostics
    # On ~50% of tasks, we verify the fix via render_spectrum then emit final answer; on the rest we emit directly after Turn 1/2
    final_thinking = final_thinking_fn(prev_obs)
    final_res = env.step(f"```python\n{final_code}\n```", thinking=final_thinking)
    if not final_res.passed:
        raise RuntimeError(f"Track 3 final code failed verification for {row_id}: {final_res.metrics}")

    final_snr = float(final_res.metrics.get("snr_db", 0.0))
    snrs = [float(tm["snr_db"]) for tm in turn_metrics] + [final_snr]
    for a, b in zip(snrs, snrs[1:]):
        if b <= a + 0.5:
            raise RuntimeError(f"Non-monotonic SNR in {row_id}: {snrs} (turns={turn_metrics})")

    turn1_code = draft_steps[0][1]
    return {
        "id": row_id,
        "split": split,
        "track": "dsp-vloop-spectral-debug",
        "subtask": subtask,
        "oss_source": {
            "repo": asset.repo,
            "rel_path": asset.rel_path,
            "license": asset.license,
            "commit": asset.commit,
            "domain": asset.domain,
        },
        "messages": list(env.messages),
        "verifier": verifier,
        "visual_assets": tool_img_paths,
        "trajectory_meta": {
            "num_assistant_turns": len(draft_steps) + 1,
            "num_tool_calls": len(draft_steps),
            "turn_metrics": turn_metrics,
            "final_snr_db": final_snr,
            "final_spectral_l1": final_res.metrics.get("spectral_l1"),
            "monotonic_snr_lift": True,
            "turn1_draft_code": turn1_code,
        },
    }


def _build_track3_rows(split: str, assets_root: Path, sig_pool: list[OssSignalAsset]) -> list[dict[str, Any]]:
    """Build 60 train / 15 eval live multi-turn visual-spectral trajectories across 6 DSP debug archetypes."""
    counts = (
        {
            "phase_lag_and_cutoff": 12,
            "multi_harmonic_notch": 12,
            "causal_phase_lag": 10,
            "stft_mask_debug": 10,
            "fir_delay_and_taps": 8,
            "resample_savgol_debug": 8,
        }
        if split == "train"
        else {
            "phase_lag_and_cutoff": 3,
            "multi_harmonic_notch": 3,
            "causal_phase_lag": 3,
            "stft_mask_debug": 2,
            "fir_delay_and_taps": 2,
            "resample_savgol_debug": 2,
        }
    )

    audio_pool = [a for a in sig_pool if a.domain == "audio"]
    ts_pool = [a for a in sig_pool if a.domain != "audio"]
    rows: list[dict[str, Any]] = []
    g_idx = 0

    # 1. Phase-Lag + Cutoff Refinement (3-turn: Turn 1 causal+wrong cutoff -> Turn 2 zero-phase+wrong cutoff -> Turn 3 exact)
    for i in range(counts["phase_lag_and_cutoff"]):
        asset = (audio_pool if i % 3 != 2 else ts_pool)[i % len(audio_pool if i % 3 != 2 else ts_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        f_lo = round(nyq * (0.10 + 0.03 * (i % 3)), 2)
        f_hi = round(nyq * (0.48 + 0.05 * (i % 3)), 2)
        order = 4 if i % 2 == 0 else 6
        x_in = _contaminate_with_interference(
            asset.samples,
            fs,
            hum_freqs=[round(nyq * 0.78, 2)],
            hum_amps=[0.65],
            drift_hz=max(0.5, f_lo * 0.25),
            drift_amp=0.60,
            seed=_stable_seed(f"t3_plc_{split}_{i}"),
        )

        # Turn 1: causal sosfilt + wrong wide cutoff
        f_lo_bad = round(max(0.5, f_lo * 0.45), 2)
        f_hi_bad = round(min(nyq * 0.94, f_hi * 1.65), 2)
        code_t1 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    sos = signal.butter(2, [{f_lo_bad}, {f_hi_bad}], btype='bandpass', fs=fs, output='sos')\n"
            "    return signal.sosfilt(sos, x)\n"
        )
        # Turn 2: fixed zero-phase sosfiltfilt, still slightly too wide high cutoff & order 2
        f_hi_mid = round(min(nyq * 0.90, f_hi * 1.38), 2)
        code_t2 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    sos = signal.butter(2, [{f_lo}, {f_hi_mid}], btype='bandpass', fs=fs, output='sos')\n"
            "    return signal.sosfiltfilt(sos, x)\n"
        )
        # Final gold: exact order + exact cutoffs + zero-phase sosfiltfilt
        gold_code = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    sos = signal.butter({order}, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')\n"
            "    return signal.sosfiltfilt(sos, x).astype(np.float64)\n"
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_vloop_{split}_plc_{i:02d}_{asset.asset_id}"
        prompt_body = (
            f"Implement `process_signal(x: np.ndarray, fs: float) -> np.ndarray` using a zero-phase order-{order} Butterworth "
            f"bandpass filter (`output='sos'`) isolating `[{f_lo}, {f_hi}] Hz` to match the target spectrogram and waveform. "
            "Use `render_spectrum` to diagnose any phase shift or residual spectral leakage before emitting your final answer."
        )

        def _think1(_obs: Any, flb: float = f_lo_bad, fhb: float = f_hi_bad) -> str:
            return (
                f"I will start with a quick 2nd-order SOS Butterworth bandpass probe over `[{flb}, {fhb}] Hz` using `signal.sosfilt` "
                "and call `render_spectrum` to inspect the `TARGET | CANDIDATE | 3x DIFF` spectrogram and waveform overlay."
            )

        def _think2(obs: dict[str, Any], fl: float = f_lo, fhm: float = f_hi_mid) -> str:
            return (
                f"Turn 1 failed (`snr_db={obs['snr_db']} dB`, `spectral_l1={obs['spectral_l1']}`, `phase_lag_samples={obs['phase_lag_samples']}`, "
                f"`band_errors_db={obs['band_errors_db']}`). In the bottom waveform overlay, the amber candidate curve visibly lags the cyan target "
                f"due to causal `sosfilt`, and the `3x DIFF` spectrogram shows strong low/high out-of-band energy. "
                f"First I will switch to zero-phase `signal.sosfiltfilt` and tighten the lower cutoff to `{fl} Hz` with upper cutoff `{fhm} Hz` to verify phase alignment."
            )

        def _think_final(obs: dict[str, Any], ord_: int = order, fl: float = f_lo, fh: float = f_hi) -> str:
            return (
                f"Turn 2 eliminated the phase lag (`phase_lag_samples={obs['phase_lag_samples']}`) and lifted SNR to `{obs['snr_db']} dB` "
                f"(`spectral_l1={obs['spectral_l1']}`, `band_errors_db={obs['band_errors_db']}`), but the `3x DIFF` panel still shows a bright "
                f"horizontal high-band residual above `{fh} Hz` because order-2 rolloff and the wider upper edge leak stopband interference. "
                f"Tightening to the exact order-{ord_} Butterworth bandpass `[{fl}, {fh}] Hz` with `signal.sosfiltfilt` removes the residual high-frequency band cleanly."
            )

        rows.append(
            _run_vloop_trajectory(
                row_id=row_id,
                split=split,
                subtask="phase_lag_and_cutoff",
                asset=asset,
                x_in=x_in,
                y_ref=y_ref,
                fs=fs,
                out_fs=fs,
                prompt_body=prompt_body,
                draft_steps=[("causal_wide_bp", code_t1, _think1), ("zerophase_wide_bp", code_t2, _think2)],
                final_code=gold_code,
                final_thinking_fn=_think_final,
                assets_root=assets_root,
            )
        )
        g_idx += 1

    # 2. Multi-Harmonic Hum / Notch Discovery (3-turn: Turn 1 bandpass only -> Turn 2 fundamental notch -> Turn 3 dual harmonic notch)
    for i in range(counts["multi_harmonic_notch"]):
        asset = (audio_pool if i % 3 != 2 else ts_pool)[(i + 2) % len(audio_pool if i % 3 != 2 else ts_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        f_lo = round(nyq * 0.08, 2)
        f_hi = round(nyq * 0.72, 2)
        f_hum1 = round(nyq * (0.22 + 0.03 * (i % 3)), 2)
        f_hum2 = round(f_hum1 * 2.0, 2)
        q_val = 28.0
        x_in = _contaminate_with_interference(
            asset.samples,
            fs,
            hum_freqs=[f_hum1, f_hum2],
            hum_amps=[0.85, 0.55],
            drift_hz=max(0.5, f_lo * 0.25),
            drift_amp=0.45,
            seed=_stable_seed(f"t3_mhn_{split}_{i}"),
        )

        code_t1 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    sos = signal.butter(4, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')\n"
            "    return signal.sosfiltfilt(sos, x)\n"
        )
        code_t2 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    sos = signal.butter(4, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')\n"
            "    y = signal.sosfiltfilt(sos, x)\n"
            f"    b1, a1 = signal.iirnotch({f_hum1}, {q_val}, fs=fs)\n"
            "    return signal.filtfilt(b1, a1, y)\n"
        )
        gold_code = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    sos = signal.butter(4, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')\n"
            "    y = signal.sosfiltfilt(sos, x)\n"
            f"    b1, a1 = signal.iirnotch({f_hum1}, {q_val}, fs=fs)\n"
            "    y = signal.filtfilt(b1, a1, y)\n"
            f"    b2, a2 = signal.iirnotch({f_hum2}, {q_val}, fs=fs)\n"
            "    y = signal.filtfilt(b2, a2, y)\n"
            "    return y.astype(np.float64)\n"
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_vloop_{split}_notch_{i:02d}_{asset.asset_id}"
        prompt_body = (
            f"Clean the contaminated `{asset.domain}` signal using a zero-phase order-4 Butterworth bandpass `[{f_lo}, {f_hi}] Hz` "
            f"(`output='sos'`) plus cascaded zero-phase `iirnotch` filters (`Q={q_val}`) targeting all tonal interference lines visible "
            f"between the input and target spectrograms (`{f_hum1} Hz` fundamental and any harmonics)."
        )

        def _think1(_obs: Any, fl: float = f_lo, fh: float = f_hi) -> str:
            return (
                f"First I will apply the zero-phase order-4 Butterworth bandpass `[{fl}, {fh}] Hz` alone and inspect `render_spectrum` "
                "so the `3x DIFF` spectrogram cleanly isolates every in-band tonal interference ridge."
            )

        def _think2(obs: dict[str, Any], f1: float = f_hum1, qv: float = q_val) -> str:
            return (
                f"Turn 1 reached `snr_db={obs['snr_db']} dB` (`spectral_l1={obs['spectral_l1']}`, `peak_freq_err_hz={obs['peak_freq_err_hz']} Hz`). "
                f"The `3x DIFF` spectrogram reveals razor-sharp horizontal lines inside the passband starting with the dominant fundamental at `{f1} Hz`. "
                f"I will add a zero-phase `signal.iirnotch({f1}, {qv}, fs=fs)` stage via `signal.filtfilt` and re-check `render_spectrum`."
            )

        def _think_final(obs: dict[str, Any], f1: float = f_hum1, f2: float = f_hum2, qv: float = q_val) -> str:
            return (
                f"Notching `{f1} Hz` lifted SNR to `{obs['snr_db']} dB` (`spectral_l1={obs['spectral_l1']}`), extinguishing the lower horizontal line "
                f"in `3x DIFF`, yet a clear second bright ridge remains at the 2nd harmonic `{f2} Hz` (`band_errors_db={obs['band_errors_db']}`). "
                f"Cascading a second zero-phase `signal.iirnotch({f2}, {qv}, fs=fs)` with `signal.filtfilt` removes the harmonic completely."
            )

        rows.append(
            _run_vloop_trajectory(
                row_id=row_id,
                split=split,
                subtask="multi_harmonic_notch",
                asset=asset,
                x_in=x_in,
                y_ref=y_ref,
                fs=fs,
                out_fs=fs,
                prompt_body=prompt_body,
                draft_steps=[("bandpass_only", code_t1, _think1), ("single_notch_missing_harm", code_t2, _think2)],
                final_code=gold_code,
                final_thinking_fn=_think_final,
                assets_root=assets_root,
            )
        )
        g_idx += 1

    # 3. Causal vs Zero-Phase IIR Filter Lag (2-turn: Turn 1 causal sosfilt -> Turn 2 zero-phase sosfiltfilt)
    for i in range(counts["causal_phase_lag"]):
        asset = sig_pool[(g_idx + i) % len(sig_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        f_lo = round(nyq * 0.12, 2)
        f_hi = round(nyq * 0.56, 2)
        order = 5
        use_cheby = (i % 2 == 1)
        x_in = _contaminate_with_interference(
            asset.samples, fs, hum_freqs=[round(nyq * 0.84, 2)], hum_amps=[0.5], drift_hz=max(0.5, f_lo * 0.2), drift_amp=0.4,
            seed=_stable_seed(f"t3_cpl_{split}_{i}")
        )
        filt_stmt = (
            f"sos = signal.cheby1({order}, 0.5, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')"
            if use_cheby
            else f"sos = signal.butter({order}, [{f_lo}, {f_hi}], btype='bandpass', fs=fs, output='sos')"
        )
        code_t1 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    {filt_stmt}\n"
            "    return signal.sosfilt(sos, x)\n"
        )
        gold_code = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    {filt_stmt}\n"
            "    return signal.sosfiltfilt(sos, x).astype(np.float64)\n"
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_vloop_{split}_phase_{i:02d}_{asset.asset_id}"
        fname = "Chebyshev Type I (rp=0.5 dB)" if use_cheby else "Butterworth"
        prompt_body = (
            f"Debug and verify `process_signal(x, fs)` applying an order-{order} {fname} bandpass filter over `[{f_lo}, {f_hi}] Hz` "
            "to match the target waveform and spectrogram with zero phase distortion."
        )

        def _think1(_obs: Any, fn: str = fname, fl: float = f_lo, fh: float = f_hi) -> str:
            return (
                f"I will test an order-{order} {fn} SOS bandpass `[{fl}, {fh}] Hz` with `signal.sosfilt` first via `render_spectrum` "
                "to check both spectral attenuation and waveform phase alignment."
            )

        def _think_final(obs: dict[str, Any]) -> str:
            return (
                f"Although the magnitude spectrum is reasonably close (`spectral_l1={obs['spectral_l1']}`), the waveform SNR is severely degraded "
                f"(`snr_db={obs['snr_db']} dB`) with measured `phase_lag_samples={obs['phase_lag_samples']}` and an unmistakable right-shift of the "
                "amber candidate trace relative to the cyan target in the bottom waveform overlay. Replacing causal `signal.sosfilt` with forward-backward "
                "zero-phase `signal.sosfiltfilt` cancels the nonlinear IIR group delay completely and squares the stopband rejection to match the target."
            )

        rows.append(
            _run_vloop_trajectory(
                row_id=row_id,
                split=split,
                subtask="causal_phase_lag",
                asset=asset,
                x_in=x_in,
                y_ref=y_ref,
                fs=fs,
                out_fs=fs,
                prompt_body=prompt_body,
                draft_steps=[("causal_sosfilt", code_t1, _think1)],
                final_code=gold_code,
                final_thinking_fn=_think_final,
                assets_root=assets_root,
            )
        )
        g_idx += 1

    # 4. STFT Overlap-Add Spectral Masking Bug (2-turn / 3-turn: discards phase / wrong mask band -> fixes complex phase & band)
    for i in range(counts["stft_mask_debug"]):
        asset = audio_pool[i % len(audio_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        nperseg = 256
        noverlap = 128
        f_stop_lo = round(nyq * (0.26 + 0.04 * (i % 3)), 2)
        f_stop_hi = round(nyq * (0.44 + 0.04 * (i % 3)), 2)
        x_in = _contaminate_with_interference(
            asset.samples,
            fs,
            hum_freqs=[round((f_stop_lo + f_stop_hi) * 0.5, 2), round(f_stop_lo + 0.25 * (f_stop_hi - f_stop_lo), 2)],
            hum_amps=[0.70, 0.50],
            seed=_stable_seed(f"t3_stft_{split}_{i}"),
        )

        # Turn 1 bug: destroys complex phase by passing np.abs(Z) * mask to istft!
        code_t1 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    f, t, Z = signal.stft(x, fs=fs, window='hann', nperseg={nperseg}, noverlap={noverlap})\n"
            f"    mask = np.where((f >= {f_stop_lo}) & (f <= {f_stop_hi}), 0.02, 1.0)[:, None]\n"
            "    _, y = signal.istft(np.abs(Z) * mask, fs=fs, window='hann', nperseg=256, noverlap=128)\n"
            "    return np.real(y[:len(x)])\n"
        )
        gold_code = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    f, t, Z = signal.stft(x, fs=fs, window='hann', nperseg={nperseg}, noverlap={noverlap})\n"
            f"    mask = np.where((f >= {f_stop_lo}) & (f <= {f_stop_hi}), 0.02, 1.0)[:, None]\n"
            f"    _, y = signal.istft(Z * mask, fs=fs, window='hann', nperseg={nperseg}, noverlap={noverlap})\n"
            "    return np.real(y[:len(x)]).astype(np.float64)\n"
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_vloop_{split}_stft_{i:02d}_{asset.asset_id}"
        prompt_body = (
            f"Implement an STFT/ISTFT spectral band-stop mask (`window='hann'`, `nperseg={nperseg}`, `noverlap={noverlap}`) "
            f"attenuating bins in `[{f_stop_lo}, {f_stop_hi}] Hz` to gain `0.02` while reconstructing the exact time-domain waveform."
        )

        def _think1(_obs: Any) -> str:
            return (
                "I will test an initial STFT magnitude-masking draft (`np.abs(Z) * mask`) via `render_spectrum` "
                "to verify the bandstop attenuation and time-domain ISTFT reconstruction."
            )

        def _think_final(obs: dict[str, Any]) -> str:
            return (
                f"Turn 1 collapsed waveform SNR to `{obs['snr_db']} dB` (`spectral_l1={obs['spectral_l1']}`): in the bottom waveform overlay, "
                "the reconstructed signal is completely scrambled into zero-phase impulse bursts because `np.abs(Z) * mask` discarded the STFT's "
                "complex phase spectrum! Multiplying the complex STFT directly (`Z * mask`) preserves exact per-bin phase during overlap-add `istft`."
            )

        rows.append(
            _run_vloop_trajectory(
                row_id=row_id,
                split=split,
                subtask="stft_mask_debug",
                asset=asset,
                x_in=x_in,
                y_ref=y_ref,
                fs=fs,
                out_fs=fs,
                prompt_body=prompt_body,
                draft_steps=[("discarded_stft_phase", code_t1, _think1)],
                final_code=gold_code,
                final_thinking_fn=_think_final,
                assets_root=assets_root,
            )
        )
        g_idx += 1

    # 5. FIR Window Order & Group-Delay Compensation (3-turn or 2-turn)
    for i in range(counts["fir_delay_and_taps"]):
        asset = sig_pool[(g_idx + i) % len(sig_pool)]
        fs = asset.fs
        nyq = fs / 2.0
        f_lo = round(nyq * 0.15, 2)
        f_hi = round(nyq * 0.52, 2)
        numtaps = 81
        x_in = _contaminate_with_interference(
            asset.samples, fs, hum_freqs=[round(nyq * 0.80, 2)], hum_amps=[0.65], drift_hz=max(0.5, f_lo * 0.25), drift_amp=0.55,
            seed=_stable_seed(f"t3_fir_{split}_{i}")
        )
        # Turn 1: short 15-tap causal lfilter (both wide transition leakage AND group delay!)
        code_t1 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    taps = signal.firwin(15, [{f_lo}, {f_hi}], window='hamming', pass_zero=False, fs=fs)\n"
            "    return signal.lfilter(taps, [1.0], x)\n"
        )
        # Turn 2: zero-phase filtfilt, but still too short (19 taps)
        code_t2 = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    taps = signal.firwin(19, [{f_lo}, {f_hi}], window=('kaiser', 7.0), pass_zero=False, fs=fs)\n"
            "    return signal.filtfilt(taps, [1.0], x)\n"
        )
        gold_code = (
            "import numpy as np\nfrom scipy import signal\n\n"
            "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
            "    x = np.asarray(x, dtype=np.float64)\n"
            f"    taps = signal.firwin({numtaps}, [{f_lo}, {f_hi}], window=('kaiser', 7.0), pass_zero=False, fs=fs)\n"
            "    return signal.filtfilt(taps, [1.0], x).astype(np.float64)\n"
        )
        ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
        assert ex["ok"], ex
        y_ref = np.asarray(ex["result"], dtype=np.float64)

        row_id = f"w28f_vloop_{split}_fir_{i:02d}_{asset.asset_id}"
        prompt_body = (
            f"Design a zero-phase Kaiser-windowed FIR bandpass filter (`numtaps={numtaps}`, `window=('kaiser', 7.0)`, "
            f"`[{f_lo}, {f_hi}] Hz`, `signal.filtfilt`) matching the sharp stopband rejection and zero phase lag of the target."
        )

        def _think1(_obs: Any) -> str:
            return (
                "I will start with a compact 15-tap Hamming FIR bandpass via `signal.lfilter` and inspect `render_spectrum` "
                "to measure transition-band leakage and linear-phase delay."
            )

        def _think2(obs: dict[str, Any]) -> str:
            return (
                f"Turn 1 shows `snr_db={obs['snr_db']} dB`, `phase_lag_samples={obs['phase_lag_samples']}`, and broad bright bands "
                f"in `3x DIFF` (`spectral_l1={obs['spectral_l1']}`, `band_errors_db={obs['band_errors_db']}`). "
                "Switching to zero-phase `signal.filtfilt` with a Kaiser (`beta=7.0`) window first removes the group delay; let me check with 19 taps."
            )

        def _think_final(obs: dict[str, Any], nt: int = numtaps) -> str:
            return (
                f"Turn 2 removed the phase lag (`phase_lag_samples={obs['phase_lag_samples']}`, `snr_db={obs['snr_db']} dB`), "
                f"but 19 taps still leaves wide transition-band leakage in `3x DIFF` (`spectral_l1={obs['spectral_l1']}`). "
                f"Increasing filter length to `numtaps={nt}` with `window=('kaiser', 7.0)` sharpens the transition skirts to match the target cleanly."
            )

        rows.append(
            _run_vloop_trajectory(
                row_id=row_id,
                split=split,
                subtask="fir_delay_and_taps",
                asset=asset,
                x_in=x_in,
                y_ref=y_ref,
                fs=fs,
                out_fs=fs,
                prompt_body=prompt_body,
                draft_steps=[("short_causal_fir", code_t1, _think1), ("short_zerophase_fir", code_t2, _think2)],
                final_code=gold_code,
                final_thinking_fn=_think_final,
                assets_root=assets_root,
            )
        )
        g_idx += 1

    # 6. Polyphase Resampling / Savitzky-Golay Detrending Debug (2-turn)
    for i in range(counts["resample_savgol_debug"]):
        if i % 2 == 0:
            asset = audio_pool[i % len(audio_pool)]
            fs = asset.fs
            up, down, beta = (3, 4, 6.0) if i % 4 == 0 else (2, 3, 5.5)
            out_fs = fs * up / down
            x_in = asset.samples + 0.55  # strong DC bias
            # Turn 1 bug: omits DC offset removal before resample_poly
            code_t1 = (
                "import numpy as np\nfrom scipy import signal\n\n"
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
                "    x = np.asarray(x, dtype=np.float64)\n"
                f"    return signal.resample_poly(x, {up}, {down}, window=('kaiser', {beta}))\n"
            )
            gold_code = (
                "import numpy as np\nfrom scipy import signal\n\n"
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
                "    x = np.asarray(x, dtype=np.float64)\n"
                "    x0 = x - np.mean(x)\n"
                f"    return signal.resample_poly(x0, {up}, {down}, window=('kaiser', {beta})).astype(np.float64)\n"
            )
            ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
            assert ex["ok"], ex
            y_ref = np.asarray(ex["result"], dtype=np.float64)
            row_id = f"w28f_vloop_{split}_poly_{i:02d}_{asset.asset_id}"
            prompt_body = (
                f"Resample the real OSS audio from `{fs:g} Hz` to `{out_fs:g} Hz` (`up={up}, down={down}`, `window=('kaiser', {beta})`) "
                "with zero DC bias matching the target spectrogram and waveform."
            )

            def _think1(_obs: Any) -> str:
                return f"I will run `signal.resample_poly(x, {up}, {down}, window=('kaiser', {beta}))` via `render_spectrum` to check output length, spectrum, and waveform alignment."

            def _think_final(obs: dict[str, Any]) -> str:
                return (
                    f"Turn 1 failed with `snr_db={obs['snr_db']} dB` and `band_errors_db={obs['band_errors_db']}`: both the bottom waveform overlay "
                    "(vertical DC shift between amber candidate and cyan target) and the bright `0 Hz` floor ridge in `3x DIFF` reveal an unremoved DC offset. "
                    "Subtracting `np.mean(x)` before `signal.resample_poly` eliminates the DC bias and boundary ringing cleanly."
                )

            drafts = [("missing_dc_removal", code_t1, _think1)]
        else:
            asset = ts_pool[i % len(ts_pool)]
            fs = asset.fs
            out_fs = fs
            win_len = 25 if len(asset.samples) >= 512 else 17
            rng = np.random.default_rng(_stable_seed(f"t3_sg_{split}_{i}"))
            t_lin = np.linspace(-0.8, 0.8, len(asset.samples))
            x_in = asset.samples + t_lin + 0.15 * rng.standard_normal(len(asset.samples))
            # Turn 1 bug: skips linear detrend and uses too-narrow window=5
            code_t1 = (
                "import numpy as np\nfrom scipy import signal\n\n"
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
                "    x = np.asarray(x, dtype=np.float64)\n"
                "    return signal.savgol_filter(x, window_length=5, polyorder=3)\n"
            )
            gold_code = (
                "import numpy as np\nfrom scipy import signal\n\n"
                "def process_signal(x: np.ndarray, fs: float) -> np.ndarray:\n"
                "    x = np.asarray(x, dtype=np.float64)\n"
                "    xd = signal.detrend(x, type='linear')\n"
                f"    return signal.savgol_filter(xd, window_length={win_len}, polyorder=3).astype(np.float64)\n"
            )
            ex = exec_dsp_code(gold_code, entry_name="process_signal", args=(x_in, fs))
            assert ex["ok"], ex
            y_ref = np.asarray(ex["result"], dtype=np.float64)
            row_id = f"w28f_vloop_{split}_savgol_{i:02d}_{asset.asset_id}"
            prompt_body = (
                f"Remove linear trend and smooth high-frequency sensor noise from the `{asset.domain}` time-series using "
                f"`signal.detrend(..., type='linear')` + `signal.savgol_filter(..., window_length={win_len}, polyorder=3)`."
            )

            def _think1(_obs: Any) -> str:
                return "I will probe a short 5-sample cubic Savitzky-Golay filter directly on `x` via `render_spectrum` to inspect residual trend and noise."

            def _think_final(obs: dict[str, Any], wl: int = win_len) -> str:
                return (
                    f"Turn 1 returned `snr_db={obs['snr_db']} dB`, `spectral_l1={obs['spectral_l1']}`, and `band_errors_db={obs['band_errors_db']}`: "
                    "the waveform overlay shows a strong linear ramp offset and the `3x DIFF` spectrogram shows residual high-frequency noise across the upper half of the band. "
                    f"Applying `signal.detrend(x, type='linear')` first and widening the cubic Savitzky-Golay window to `window_length={wl}` matches the target cleanly."
                )

            drafts = [("missing_detrend_narrow_sg", code_t1, _think1)]

        rows.append(
            _run_vloop_trajectory(
                row_id=row_id,
                split=split,
                subtask="resample_savgol_debug",
                asset=asset,
                x_in=x_in,
                y_ref=y_ref,
                fs=fs,
                out_fs=out_fs,
                prompt_body=prompt_body,
                draft_steps=drafts,
                final_code=gold_code,
                final_thinking_fn=_think_final,
                assets_root=assets_root,
            )
        )
        g_idx += 1

    return rows


# ---------------------------------------------------------------------------
# Strict Audit Suite, Negative Checks & TmlV0Renderer Dry-Run
# ---------------------------------------------------------------------------


def _run_negative_checks(eval_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run adversarial negative predictions across all 3 verifier kinds; require 100% rejection."""
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for r in eval_rows:
        by_kind.setdefault(r["verifier"]["kind"], []).append(r)

    results: dict[str, Any] = {}
    all_rejected = True

    # 1. Track 1 (`dsp_spectral_filter`): waveform & dict negatives
    t1_wf = [r for r in by_kind.get("dsp_spectral_filter", []) if r["verifier"].get("output_mode") == "waveform"]
    t1_dict = [r for r in by_kind.get("dsp_spectral_filter", []) if r["verifier"].get("output_mode") == "dict"]
    if t1_wf:
        sample = t1_wf[0]
        cases = []
        for cname, pred in (
            ("identity_passthrough", "```python\nimport numpy as np\ndef process_signal(x, fs):\n    return np.asarray(x, dtype=np.float64)\n```"),
            ("zeros_output", "```python\nimport numpy as np\ndef process_signal(x, fs):\n    return np.zeros_like(x, dtype=np.float64)\n```"),
            ("wrong_cutoff_band", "```python\nimport numpy as np\nfrom scipy import signal\ndef process_signal(x, fs):\n    sos = signal.butter(4, fs*0.42, btype='highpass', fs=fs, output='sos')\n    return signal.sosfiltfilt(sos, x)\n```"),
            ("causal_phase_lag", "```python\nimport numpy as np\nfrom scipy import signal\ndef process_signal(x, fs):\n    sos = signal.butter(4, [fs*0.05, fs*0.3], btype='bandpass', fs=fs, output='sos')\n    return signal.sosfilt(sos, x)\n```"),
            ("forbidden_os_import", "```python\nimport os\ndef process_signal(x, fs):\n    return x\n```"),
        ):
            v = verify_wave28f_prediction(sample, pred)
            rej = not bool(v.get("passed"))
            if not rej:
                all_rejected = False
            cases.append({"case": cname, "rejected": rej, "score": v.get("score"), "snr_db": v.get("snr_db"), "error": v.get("error", "")})
        results["dsp_spectral_filter:waveform"] = {"row_id": sample["id"], "all_rejected": all(c["rejected"] for c in cases), "cases": cases}

    if t1_dict:
        sample = t1_dict[0]
        entry = sample["verifier"]["entry_name"]
        arg_sig = "(x, fs, template)" if sample["verifier"].get("template_npy") else "(x, fs)"
        cases = []
        for cname, pred in (
            ("empty_dict", f"```python\ndef {entry}{arg_sig}:\n    return {{}}\n```"),
            ("wrong_constant_values", f"```python\ndef {entry}{arg_sig}:\n    return {{k: 0.0 for k in {list(sample['verifier']['ref_dict'].keys())!r}}}\n```"),
        ):
            v = verify_wave28f_prediction(sample, pred)
            rej = not bool(v.get("passed"))
            if not rej:
                all_rejected = False
            cases.append({"case": cname, "rejected": rej, "score": v.get("score"), "error": v.get("error", "")})
        results["dsp_spectral_filter:dict"] = {"row_id": sample["id"], "all_rejected": all(c["rejected"] for c in cases), "cases": cases}

    # 2. Track 2 (`ffmpeg_filtergraph`): video + audio negatives
    t2_vid = [r for r in by_kind.get("ffmpeg_filtergraph", []) if r["verifier"].get("ref_frame_paths")]
    t2_aud = [r for r in by_kind.get("ffmpeg_filtergraph", []) if r["verifier"].get("ref_audio_npy") and not r["verifier"].get("ref_frame_paths")]
    if t2_vid:
        sample = t2_vid[0]
        cases = []
        for cname, pred in (
            ("broken_ffmpeg_syntax", '```bash\nffmpeg -y -i in0.mp4 -filter_complex "[0:v]not_a_real_filter=999[vout]" -map "[vout]" out.mp4\n```'),
            ("missing_filter_complex", "```bash\nffmpeg -y -i in0.mp4 -c:v libx264 out.mp4\n```"),
            ("wrong_resolution_pad", '```bash\nffmpeg -y -i in0.mp4 -filter_complex "[0:v]scale=64:48,setsar=1[vout]" -map "[vout]" -c:v libx264 -pix_fmt yuv420p out.mp4\n```'),
            ("shell_injection_blocked", '```bash\nffmpeg -y -i in0.mp4 -filter_complex "[0:v]null[vout]" -map "[vout]" out.mp4; echo hacked\n```'),
        ):
            v = verify_wave28f_prediction(sample, pred)
            rej = not bool(v.get("passed"))
            if not rej:
                all_rejected = False
            cases.append({"case": cname, "rejected": rej, "score": v.get("score"), "error": v.get("error", ""), "meta_errors": v.get("meta_errors", [])})
        results["ffmpeg_filtergraph:video"] = {"row_id": sample["id"], "all_rejected": all(c["rejected"] for c in cases), "cases": cases}

    if t2_aud:
        sample = t2_aud[0]
        cases = []
        for cname, pred in (
            ("identity_audio_passthrough", '```bash\nffmpeg -y -i in0.wav -filter_complex "[0:a]anull[aout]" -map "[aout]" -c:a pcm_s16le out.wav\n```'),
            ("wrong_sample_rate", '```bash\nffmpeg -y -i in0.wav -filter_complex "[0:a]aresample=11025[aout]" -map "[aout]" -ar 11025 -ac 1 -c:a pcm_s16le out.wav\n```'),
            ("inverted_polarity_audio", '```bash\nffmpeg -y -i in0.wav -filter_complex "[0:a]aeval=-val(0)[aout]" -map "[aout]" -c:a pcm_s16le out.wav\n```'),
        ):
            v = verify_wave28f_prediction(sample, pred)
            rej = not bool(v.get("passed"))
            if not rej:
                all_rejected = False
            cases.append({"case": cname, "rejected": rej, "score": v.get("score"), "error": v.get("error", ""), "audio_metrics": v.get("audio_metrics", {})})
        results["ffmpeg_filtergraph:audio"] = {"row_id": sample["id"], "all_rejected": all(c["rejected"] for c in cases), "cases": cases}

    # 3. Track 3 (`dsp_vloop_spectral`): ALL eval Turn-1 drafts must fail!
    t3_rows = by_kind.get("dsp_vloop_spectral", [])
    if t3_rows:
        t1_cases = []
        for r in t3_rows:
            draft = r["trajectory_meta"]["turn1_draft_code"]
            v = verify_wave28f_prediction(r, f"```python\n{draft}\n```")
            rej = not bool(v.get("passed"))
            if not rej:
                all_rejected = False
            t1_cases.append({"row_id": r["id"], "rejected": rej, "snr_db": v.get("snr_db"), "spectral_l1": v.get("spectral_l1")})
        results["dsp_vloop_spectral:all_eval_turn1_drafts"] = {
            "checked": len(t1_cases),
            "rejected": sum(1 for c in t1_cases if c["rejected"]),
            "all_rejected": all(c["rejected"] for c in t1_cases),
            "sample_cases": t1_cases[:5],
        }

    return {"all_rejected": all_rejected, "groups": results}


def run_tml_renderer_dry_run(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    effort: float = 0.5,
    max_ctx: int = 65536,
) -> dict[str, Any]:
    """Hydrate & tokenize 100% of train & eval rows via `TmlV0Renderer` (max_ctx=65536, zero API calls)."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)
    train_on_what = TrainOnWhat.CUSTOMIZED

    def hydrate(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if isinstance(content, list):
                parts: list[dict[str, Any]] = []
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "image_path":
                        abs_p = w23.resolve_repo_path(blk["path"])
                        with Image.open(abs_p) as im:
                            rgb = im.convert("RGB")
                        parts.append({"type": "image", "image": rgb})
                    else:
                        parts.append(blk)
                new_content: Any = parts
            else:
                new_content = content
            out.append({"role": role, "content": new_content, "trainable": role == "assistant"})
        return out

    summary: dict[str, Any] = {"model": model, "renderer": rname, "max_ctx": max_ctx, "splits": {}}
    all_ok = True
    overall_max = 0

    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lengths: list[int] = []
        trainable_counts: list[int] = []
        failed: list[dict[str, str]] = []
        multimodal_rows = 0
        for r in rows:
            try:
                msgs = hydrate(r["messages"])
                rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=effort)
                if not rendered:
                    raise ValueError("empty rendered examples")
                row_max = 0
                row_img_chunks = 0
                row_trainable = 0
                for mi, weights in rendered:
                    n_tok = int(mi.length)
                    row_max = max(row_max, n_tok)
                    n_img = sum(1 for c in mi.chunks if type(c).__name__ == "ImageChunk")
                    row_img_chunks = max(row_img_chunks, n_img)
                    n_tr = int((weights > 0).sum().item())
                    row_trainable += n_tr
                    if n_tok > max_ctx:
                        raise ValueError(f"token length {n_tok} > {max_ctx}")
                    if n_tr <= 0:
                        raise ValueError("zero trainable tokens")
                    _ = datum_from_model_input_weights(mi, weights, max_length=None)
                if row_img_chunks > 0:
                    multimodal_rows += 1
                lengths.append(row_max)
                trainable_counts.append(row_trainable)
                overall_max = max(overall_max, row_max)
            except Exception as exc:
                failed.append({"id": str(r.get("id")), "error": f"{type(exc).__name__}: {exc}"})
        if failed:
            all_ok = False
        ls = sorted(lengths)
        p95 = ls[int(0.95 * (len(ls) - 1))] if ls else 0
        summary["splits"][label] = {
            "total": len(rows),
            "ok": len(lengths),
            "failed": len(failed),
            "multimodal_rows": multimodal_rows,
            "min_tokens": min(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / max(len(lengths), 1), 1),
            "p95_tokens": p95,
            "max_tokens": max(lengths) if lengths else 0,
            "mean_trainable_tokens": round(sum(trainable_counts) / max(len(trainable_counts), 1), 1),
            "sample_failures": failed[:5],
        }

    summary["overall_max_tokens"] = overall_max
    summary["all_ok"] = all_ok
    return summary


def audit_split(split: str, rows: list[dict[str, Any]], other_split_repos: set[str]) -> dict[str, Any]:
    ids = [r["id"] for r in rows]
    dup_ids = [k for k, v in Counter(ids).items() if v > 1]
    repos = sorted({r["oss_source"]["repo"] for r in rows})
    overlap = sorted(set(repos) & other_split_repos)
    per_track: dict[str, dict[str, Any]] = {}
    per_subtask = Counter(r["subtask"] for r in rows)
    per_repo = Counter(r["oss_source"]["repo"] for r in rows)
    per_license = Counter(r["oss_source"]["license"] for r in rows)
    per_verifier_kind = Counter(r["verifier"]["kind"] for r in rows)

    missing_thinking: list[str] = []
    missing_images: list[str] = []
    bad_images: list[str] = []
    failed_self_checks: list[dict[str, Any]] = []
    non_monotonic: list[str] = []
    turn1_passed: list[str] = []
    unique_imgs: set[str] = set()

    for r in rows:
        tr = r["track"]
        per_track.setdefault(tr, {"count": 0, "gold_passed": 0})
        per_track[tr]["count"] += 1

        # Verify every assistant message has non-empty thinking + text blocks
        for mi, m in enumerate(r["messages"]):
            if m.get("role") == "assistant":
                c = m.get("content")
                if not isinstance(c, list) or not any(
                    isinstance(b, dict) and b.get("type") == "thinking" and len(str(b.get("thinking", "")).strip()) >= 40
                    for b in c
                ):
                    missing_thinking.append(f"{r['id']}#msg{mi}")
            if isinstance(m.get("content"), list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "image_path":
                        p_rel = str(b["path"])
                        unique_imgs.add(p_rel)
                        abs_p = w23.resolve_repo_path(p_rel)
                        if not abs_p.exists():
                            missing_images.append(p_rel)
                        else:
                            try:
                                with Image.open(abs_p) as im:
                                    im.verify()
                            except Exception as exc:
                                bad_images.append(f"{p_rel}:{exc}")

        # Verify gold prediction natively
        ver = verify_wave28f_prediction(r)
        if ver.get("passed"):
            per_track[tr]["gold_passed"] += 1
        else:
            failed_self_checks.append({"id": r["id"], "track": tr, "ver": ver})

        # Track 3 trajectory monotonicity & Turn-1 fail check
        if r["verifier"]["kind"] == "dsp_vloop_spectral":
            tmeta = r.get("trajectory_meta") or {}
            if not tmeta.get("monotonic_snr_lift"):
                non_monotonic.append(r["id"])
            t1_ver = verify_wave28f_prediction(r, f"```python\n{tmeta.get('turn1_draft_code', '')}\n```")
            if t1_ver.get("passed"):
                turn1_passed.append(r["id"])

    for tr, st in per_track.items():
        st["pass_rate"] = round(st["gold_passed"] / max(st["count"], 1), 6)

    audit_passed = (
        len(dup_ids) == 0
        and len(overlap) == 0
        and len(missing_thinking) == 0
        and len(missing_images) == 0
        and len(bad_images) == 0
        and len(failed_self_checks) == 0
        and len(non_monotonic) == 0
        and len(turn1_passed) == 0
    )
    return {
        "split": split,
        "audit_passed": audit_passed,
        "total_rows": len(rows),
        "unique_oss_repos": len(repos),
        "oss_repos": repos,
        "repo_overlap_with_other_split": overlap,
        "unique_images": len(unique_imgs),
        "per_track": per_track,
        "per_subtask": dict(sorted(per_subtask.items())),
        "per_repo": dict(sorted(per_repo.items())),
        "per_license": dict(sorted(per_license.items())),
        "per_verifier_kind": dict(sorted(per_verifier_kind.items())),
        "errors": {
            "duplicate_ids": dup_ids,
            "missing_thinking": missing_thinking[:10],
            "missing_images": missing_images[:10],
            "bad_images": bad_images[:10],
            "failed_self_checks": failed_self_checks[:10],
            "non_monotonic_trajectories": non_monotonic[:10],
            "turn1_drafts_passed": turn1_passed[:10],
        },
    }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build_wave28f(*, out_root: Path = OUT_ROOT, skip_dry_run: bool = False, max_ctx: int = 65536) -> dict[str, Any]:
    t_start = time.time()
    out_root.mkdir(parents=True, exist_ok=True)
    assets_root = out_root / "assets"
    assets_root.mkdir(parents=True, exist_ok=True)

    all_splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "eval"):
        print(f"[Wave 28F] Harvesting real OSS signals & media fixtures for {split}...", flush=True)
        sig_pool = harvest_oss_signals(split)
        fx = prepare_oss_media_fixtures(split, assets_root)

        print(f"[Wave 28F] Building Track 1 (dsp-spectral-filter-synth) for {split}...", flush=True)
        t1 = _build_track1_rows(split, assets_root, sig_pool)

        print(f"[Wave 28F] Building Track 2 (ffmpeg-filtergraph-pipeline) for {split}...", flush=True)
        t2 = _build_track2_rows(split, assets_root, fx)

        print(f"[Wave 28F] Building Track 3 (dsp-vloop-spectral-debug, live DspLoopEnv) for {split}...", flush=True)
        t3 = _build_track3_rows(split, assets_root, sig_pool)

        rows = t1 + t2 + t3
        all_splits[split] = rows
        out_jsonl = out_root / f"{split}.jsonl"
        with out_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[Wave 28F] Wrote {len(rows)} rows to {out_jsonl} (t1={len(t1)}, t2={len(t2)}, t3={len(t3)})", flush=True)

    train_rows, eval_rows = all_splits["train"], all_splits["eval"]
    train_repos = {r["oss_source"]["repo"] for r in train_rows}
    eval_repos = {r["oss_source"]["repo"] for r in eval_rows}

    print("[Wave 28F] Auditing train & eval splits (100% native gold verification)...", flush=True)
    train_audit = audit_split("train", train_rows, eval_repos)
    eval_audit = audit_split("eval", eval_rows, train_repos)

    print("[Wave 28F] Running adversarial negative checks across all 3 verifier kinds...", flush=True)
    neg_audit = _run_negative_checks(eval_rows)

    assets_bytes = _dir_size_bytes(assets_root)
    assets_mb = round(assets_bytes / (1024.0 * 1024.0), 3)
    assets_under_25mb = assets_mb < 25.0

    dry_run: dict[str, Any] | None = None
    if not skip_dry_run:
        print(f"[Wave 28F] Running local TmlV0Renderer dry-run (max_ctx={max_ctx}, zero API calls)...", flush=True)
        dry_run = run_tml_renderer_dry_run(train_rows, eval_rows, max_ctx=max_ctx)

    overall_passed = bool(
        train_audit["audit_passed"]
        and eval_audit["audit_passed"]
        and neg_audit["all_rejected"]
        and assets_under_25mb
        and (skip_dry_run or bool(dry_run and dry_run.get("all_ok")))
    )

    audit_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "overall_audit_passed": overall_passed,
        "repo_disjointness": {
            "train_repos": sorted(train_repos),
            "eval_repos": sorted(eval_repos),
            "overlap": sorted(train_repos & eval_repos),
            "zero_overlap": len(train_repos & eval_repos) == 0,
        },
        "assets_disk_usage": {
            "assets_bytes": assets_bytes,
            "assets_mb": assets_mb,
            "limit_mb": 25.0,
            "under_limit": assets_under_25mb,
        },
        "train": train_audit,
        "eval": eval_audit,
        "negative_checks": neg_audit,
        "tml_renderer_dry_run": dry_run,
    }
    audit_path = out_root / "audit.json"
    audit_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[Wave 28F] DONE in {audit_report['elapsed_sec']}s | overall_audit_passed={overall_passed} | "
        f"train={len(train_rows)} eval={len(eval_rows)} | assets={assets_mb:.2f} MB | "
        f"neg_all_rejected={neg_audit['all_rejected']} | "
        f"tml_dry_run={None if dry_run is None else dry_run['all_ok']}",
        flush=True,
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & audit Wave 28F (DSP + FFmpeg Complex Filtergraphs).")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--skip-dry-run", action="store_true")
    parser.add_argument("--max-ctx", type=int, default=65536)
    args = parser.parse_args()
    rep = build_wave28f(out_root=args.out_root, skip_dry_run=args.skip_dry_run, max_ctx=args.max_ctx)
    if not rep["overall_audit_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
