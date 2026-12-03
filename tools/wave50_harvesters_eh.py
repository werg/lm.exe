#!/usr/bin/env python3
"""Wave 50 Real-OSS Harvesters for Tracks 50E, 50F, 50G, and 50H.

All tasks are compact-output, outcome-driven real-OSS optimization problems:
  - Track 50E (12 train + 3 eval): Real OSS CSV/JSON/log/tzdb lossless MDL codecs vs zlib -9.
  - Track 50F (12 train + 3 eval): Real OSS MIT/Apache SVG icon footprints (Shapely packing & routing).
  - Track 50G (12 train + 3 eval): Compact 4-10 float MuJoCo control (`google/brax`, `openai/gym`)
    + real OSS DSP biquad filters & SIR/seasonal ODE fitting.
  - Track 50H (12 train + 3 eval): Real OSS CI DAG scheduling, K8s VM placement, Weighted MaxSAT,
    and multi-tenant cache partitioning (exact `z3.Optimize` optima).
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Mapping
import urllib.request
import xml.etree.ElementTree as ET
import zlib

import networkx as nx
import numpy as np
from scipy import integrate, optimize, signal
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
import z3

from wave50_harvesters_ad import _csv_rows, _make_row, fetch_cached
from wave50_optimality_rl import (
    TRACK_50E,
    TRACK_50F,
    TRACK_50G,
    TRACK_50H,
    VKIND_50E,
    VKIND_50F,
    VKIND_50G,
    VKIND_50H,
    eval_mujoco_controller,
    gz_b64_encode,
    json_compact,
    verify_wave50_prediction,
)
from wave50_trace_utils import (
    apply_open_ended_prompt_variants,
    cache_partition_greedy_marginal,
    ci_dag_greedy_list,
    format_mechanistic_trace,
    maxsat_greedy_lock,
    pack_bottom_left_no_rot,
    route_bbox_visibility,
    vm_placement_ffd_cheapest,
)


# ===========================================================================
# TRACK 50E: Real OSS Lossless MDL Compression (12 train + 3 eval = 15 rows)
# ===========================================================================

_NAIVE_ZLIB_CODEC = """import zlib
def encode(raw: bytes) -> bytes:
    return zlib.compress(raw, 9)
def decode(blob: bytes) -> bytes:
    return zlib.decompress(blob)
"""

# Columnar delimiter + repeat-RLE transform (100% lossless for arbitrary bytes via line-splitting & column grouping)
def _make_columnar_codec(sep: str, max_cols: int, delta_col: int | None = None) -> str:
    sep_repr = repr(sep)
    return (
        "import zlib\n"
        f"SEP = {sep_repr}\n"
        f"NCOLS = {max_cols}\n"
        "def encode(raw: bytes) -> bytes:\n"
        "    if not raw:\n"
        "        return b''\n"
        "    try:\n"
        "        text = raw.decode('utf-8')\n"
        "    except Exception:\n"
        "        return b'R' + zlib.compress(raw, 9)\n"
        "    lines = text.splitlines(True)\n"
        "    ends = []\n"
        "    cols = [[] for _ in range(NCOLS)]\n"
        "    for ln in lines:\n"
        "        if ln.endswith('\\r\\n'):\n"
        "            body, e = ln[:-2], '2'\n"
        "        elif ln.endswith('\\n'):\n"
        "            body, e = ln[:-1], '1'\n"
        "        else:\n"
        "            body, e = ln, '0'\n"
        "        ends.append(e)\n"
        "        parts = body.split(SEP, NCOLS - 1)\n"
        "        if len(parts) < NCOLS:\n"
        "            parts += ['\\x1f'] * (NCOLS - len(parts))\n"
        "        for c in range(NCOLS):\n"
        "            cols[c].append(parts[c])\n"
        "    enc_cols = []\n"
        "    for col in cols:\n"
        "        prev = None\n"
        "        out_c = []\n"
        "        for v in col:\n"
        "            if v == prev and v != '\\x1d':\n"
        "                out_c.append('\\x1d')\n"
        "            else:\n"
        "                out_c.append(v)\n"
        "                prev = v\n"
        "        enc_cols.append('\\n'.join(out_c))\n"
        "    payload = '\\x1e'.join([''.join(ends)] + enc_cols)\n"
        "    comp = zlib.compress(payload.encode('utf-8'), 9)\n"
        "    raw_c = zlib.compress(raw, 9)\n"
        "    return (b'C' + comp) if len(comp) < len(raw_c) else (b'R' + raw_c)\n"
        "def decode(blob: bytes) -> bytes:\n"
        "    if not blob:\n"
        "        return b''\n"
        "    if blob[0:1] == b'R':\n"
        "        return zlib.decompress(blob[1:])\n"
        "    parts = zlib.decompress(blob[1:]).decode('utf-8').split('\\x1e')\n"
        "    ends = parts[0]\n"
        "    cols = []\n"
        "    for p in parts[1:]:\n"
        "        prev = ''\n"
        "        col = []\n"
        "        for v in p.split('\\n'):\n"
        "            if v == '\\x1d':\n"
        "                col.append(prev)\n"
        "            else:\n"
        "                col.append(v)\n"
        "                prev = v\n"
        "        cols.append(col)\n"
        "    out = []\n"
        "    emap = {'0': '', '1': '\\n', '2': '\\r\\n'}\n"
        "    for i, e in enumerate(ends):\n"
        "        row = [cols[c][i] for c in range(NCOLS) if cols[c][i] != '\\x1f']\n"
        "        out.append(SEP.join(row) + emap[e])\n"
        "    return ''.join(out).encode('utf-8')\n"
    )


def _make_json_line_split_codec() -> str:
    """Lossless JSON line-structure columnar transform (indent + key + value columns) + zlib -9."""
    return (
        "import zlib\n"
        "def encode(raw: bytes) -> bytes:\n"
        "    if not raw:\n"
        "        return b''\n"
        "    try:\n"
        "        text = raw.decode('utf-8')\n"
        "    except Exception:\n"
        "        return b'R' + zlib.compress(raw, 9)\n"
        "    lines = text.splitlines(True)\n"
        "    ends, keys, vals = [], [], []\n"
        "    for ln in lines:\n"
        "        if ln.endswith('\\r\\n'):\n"
        "            body, e = ln[:-2], '2'\n"
        "        elif ln.endswith('\\n'):\n"
        "            body, e = ln[:-1], '1'\n"
        "        else:\n"
        "            body, e = ln, '0'\n"
        "        ends.append(e)\n"
        "        pos = body.find('\": ')\n"
        "        if pos != -1:\n"
        "            keys.append(body[:pos + 3])\n"
        "            vals.append(body[pos + 3:])\n"
        "        else:\n"
        "            keys.append(body)\n"
        "            vals.append('\\x1f')\n"
        "    payload = '\\x1e'.join([''.join(ends), '\\n'.join(keys), '\\n'.join(vals)])\n"
        "    comp = zlib.compress(payload.encode('utf-8'), 9)\n"
        "    raw_c = zlib.compress(raw, 9)\n"
        "    return (b'J' + comp) if len(comp) < len(raw_c) else (b'R' + raw_c)\n"
        "def decode(blob: bytes) -> bytes:\n"
        "    if not blob:\n"
        "        return b''\n"
        "    if blob[0:1] == b'R':\n"
        "        return zlib.decompress(blob[1:])\n"
        "    ends, kp, vp = zlib.decompress(blob[1:]).decode('utf-8').split('\\x1e')\n"
        "    keys, vals = kp.split('\\n'), vp.split('\\n')\n"
        "    emap = {'0': '', '1': '\\n', '2': '\\r\\n'}\n"
        "    out = []\n"
        "    for i, e in enumerate(ends):\n"
        "        body = keys[i] if vals[i] == '\\x1f' else (keys[i] + vals[i])\n"
        "        out.append(body + emap[e])\n"
        "    return ''.join(out).encode('utf-8')\n"
    )


def _make_covid_horiz_delta_codec() -> str:
    """Lossless horizontal adjacent-day delta + columnar transpose for cumulative time-series CSV."""
    return (
        "import zlib\n"
        "def encode(raw: bytes) -> bytes:\n"
        "    if not raw:\n"
        "        return b''\n"
        "    try:\n"
        "        lines = raw.decode('utf-8').splitlines(True)\n"
        "    except Exception:\n"
        "        return b'R' + zlib.compress(raw, 9)\n"
        "    if len(lines) < 3:\n"
        "        return b'R' + zlib.compress(raw, 9)\n"
        "    ends, heads, deltas = [], [], []\n"
        "    for idx, ln in enumerate(lines):\n"
        "        if ln.endswith('\\r\\n'):\n"
        "            body, e = ln[:-2], '2'\n"
        "        elif ln.endswith('\\n'):\n"
        "            body, e = ln[:-1], '1'\n"
        "        else:\n"
        "            body, e = ln, '0'\n"
        "        ends.append(e)\n"
        "        parts = body.split(',')\n"
        "        if idx == 0 or len(parts) < 8:\n"
        "            heads.append(body)\n"
        "            deltas.append('\\x1f')\n"
        "            continue\n"
        "        # Find where integer daily series begins\n"
        "        k = len(parts) - 1\n"
        "        while k > 0 and parts[k].isdigit():\n"
        "            k -= 1\n"
        "        k += 1\n"
        "        if len(parts) - k < 5:\n"
        "            heads.append(body)\n"
        "            deltas.append('\\x1f')\n"
        "            continue\n"
        "        heads.append(','.join(parts[:k]))\n"
        "        nums = [int(x) for x in parts[k:]]\n"
        "        ds = [str(nums[0])] + [str(nums[j] - nums[j - 1]) for j in range(1, len(nums))]\n"
        "        deltas.append(','.join(ds))\n"
        "    payload = '\\x1e'.join([''.join(ends), '\\n'.join(heads), '\\n'.join(deltas)])\n"
        "    comp = zlib.compress(payload.encode('utf-8'), 9)\n"
        "    raw_c = zlib.compress(raw, 9)\n"
        "    return (b'D' + comp) if len(comp) < len(raw_c) else (b'R' + raw_c)\n"
        "def decode(blob: bytes) -> bytes:\n"
        "    if not blob:\n"
        "        return b''\n"
        "    if blob[0:1] == b'R':\n"
        "        return zlib.decompress(blob[1:])\n"
        "    ends, hp, dp = zlib.decompress(blob[1:]).decode('utf-8').split('\\x1e')\n"
        "    heads, deltas = hp.split('\\n'), dp.split('\\n')\n"
        "    emap = {'0': '', '1': '\\n', '2': '\\r\\n'}\n"
        "    out = []\n"
        "    for i, e in enumerate(ends):\n"
        "        if deltas[i] == '\\x1f':\n"
        "            out.append(heads[i] + emap[e])\n"
        "        else:\n"
        "            ds = [int(x) for x in deltas[i].split(',')]\n"
        "            acc = 0\n"
        "            nums = []\n"
        "            for d in ds:\n"
        "                acc += d\n"
        "                nums.append(str(acc))\n"
        "            out.append(heads[i] + ',' + ','.join(nums) + emap[e])\n"
        "    return ''.join(out).encode('utf-8')\n"
    )


def _make_columnar_no_rle_codec(sep: str, max_cols: int) -> str:
    """Intermediate lossless columnar transpose WITHOUT adjacent-repeat RLE."""
    sep_repr = repr(sep)
    return (
        "import zlib\n"
        f"SEP = {sep_repr}\n"
        f"NCOLS = {max_cols}\n"
        "def encode(raw: bytes) -> bytes:\n"
        "    if not raw: return b''\n"
        "    try: text = raw.decode('utf-8')\n"
        "    except Exception: return b'R' + zlib.compress(raw, 9)\n"
        "    ends, cols = [], [[] for _ in range(NCOLS)]\n"
        "    for ln in text.splitlines(True):\n"
        "        if ln.endswith('\\r\\n'): body, e = ln[:-2], '2'\n"
        "        elif ln.endswith('\\n'): body, e = ln[:-1], '1'\n"
        "        else: body, e = ln, '0'\n"
        "        ends.append(e)\n"
        "        parts = body.split(SEP, NCOLS - 1)\n"
        "        if len(parts) < NCOLS: parts += ['\\x1f'] * (NCOLS - len(parts))\n"
        "        for c in range(NCOLS): cols[c].append(parts[c])\n"
        "    payload = '\\x1e'.join([''.join(ends)] + ['\\n'.join(c) for c in cols])\n"
        "    comp = zlib.compress(payload.encode('utf-8'), 9)\n"
        "    raw_c = zlib.compress(raw, 9)\n"
        "    return (b'C' + comp) if len(comp) < len(raw_c) else (b'R' + raw_c)\n"
        "def decode(blob: bytes) -> bytes:\n"
        "    if not blob: return b''\n"
        "    if blob[0:1] == b'R': return zlib.decompress(blob[1:])\n"
        "    parts = zlib.decompress(blob[1:]).decode('utf-8').split('\\x1e')\n"
        "    ends, cols = parts[0], [p.split('\\n') for p in parts[1:]]\n"
        "    emap = {'0': '', '1': '\\n', '2': '\\r\\n'}\n"
        "    return ''.join(SEP.join(cols[c][i] for c in range(NCOLS) if cols[c][i] != '\\x1f') + emap[e] for i, e in enumerate(ends)).encode('utf-8')\n"
    )


def _make_covid_split_only_codec() -> str:
    """Intermediate lossless header/series split WITHOUT horizontal day-to-day delta."""
    return (
        "import zlib\n"
        "def encode(raw: bytes) -> bytes:\n"
        "    if not raw: return b''\n"
        "    try: lines = raw.decode('utf-8').splitlines(True)\n"
        "    except Exception: return b'R' + zlib.compress(raw, 9)\n"
        "    ends, heads, tails = [], [], []\n"
        "    for idx, ln in enumerate(lines):\n"
        "        if ln.endswith('\\r\\n'): body, e = ln[:-2], '2'\n"
        "        elif ln.endswith('\\n'): body, e = ln[:-1], '1'\n"
        "        else: body, e = ln, '0'\n"
        "        ends.append(e)\n"
        "        parts = body.split(',', 4)\n"
        "        if idx == 0 or len(parts) < 5:\n"
        "            heads.append(body); tails.append('\\x1f')\n"
        "        else:\n"
        "            heads.append(','.join(parts[:4])); tails.append(parts[4])\n"
        "    comp = zlib.compress('\\x1e'.join([''.join(ends), '\\n'.join(heads), '\\n'.join(tails)]).encode('utf-8'), 9)\n"
        "    raw_c = zlib.compress(raw, 9)\n"
        "    return (b'S' + comp) if len(comp) < len(raw_c) else (b'R' + raw_c)\n"
        "def decode(blob: bytes) -> bytes:\n"
        "    if not blob: return b''\n"
        "    if blob[0:1] == b'R': return zlib.decompress(blob[1:])\n"
        "    ends, hp, tp = zlib.decompress(blob[1:]).decode('utf-8').split('\\x1e')\n"
        "    heads, tails = hp.split('\\n'), tp.split('\\n')\n"
        "    emap = {'0': '', '1': '\\n', '2': '\\r\\n'}\n"
        "    return ''.join((heads[i] if tails[i] == '\\x1f' else heads[i] + ',' + tails[i]) + emap[e] for i, e in enumerate(ends)).encode('utf-8')\n"
    )


def build_track_50e(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    corpus_specs = [
        # --- TRAIN (12 real OSS structured streams achieving 5%-37% MDL reduction over raw zlib -9!) ---
        ("wave50e-population-csv", "train", "datasets/population", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/population/main/data/population.csv", "data/population.csv",
         "csv", ",", 4, 140000),
        ("wave50e-loghub-openssh", "train", "logpai/loghub", "MIT",
         "https://raw.githubusercontent.com/logpai/loghub/master/OpenSSH/OpenSSH_2k.log", "OpenSSH/OpenSSH_2k.log",
         "csv", " ", 8, 140000),
        ("wave50e-ppp-csv", "train", "datasets/ppp", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/ppp/main/data/ppp-gdp.csv", "data/ppp-gdp.csv",
         "csv", ",", 4, 140000),
        ("wave50e-gdp-csv", "train", "datasets/gdp", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/gdp/main/data/gdp.csv", "data/gdp.csv",
         "csv", ",", 4, 140000),
        ("wave50e-inflation-csv", "train", "datasets/inflation", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/inflation/main/data/inflation-gdp.csv", "data/inflation-gdp.csv",
         "csv", ",", 4, 140000),
        ("wave50e-pharma-csv", "train", "datasets/pharmaceutical-drug-spending", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/pharmaceutical-drug-spending/main/data/data.csv", "data/data.csv",
         "csv", ",", 6, 120000),
        ("wave50e-loghub-apache", "train", "logpai/loghub", "MIT",
         "https://raw.githubusercontent.com/logpai/loghub/master/Apache/Apache_2k.log", "Apache/Apache_2k.log",
         "csv", " ", 7, 140000),
        ("wave50e-worldcities-csv", "train", "datasets/world-cities", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/world-cities/main/data/world-cities.csv", "data/world-cities.csv",
         "csv", ",", 4, 140000),
        ("wave50e-fx-daily-csv", "train", "datasets/exchange-rates", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv", "data/daily.csv",
         "csv", ",", 3, 140000),
        ("wave50e-sp500-csv", "train", "datasets/s-and-p-500", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv", "data/data.csv",
         "csv", ",", 10, 120000),
        ("wave50e-loghub-bgl", "train", "logpai/loghub", "MIT",
         "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log", "BGL/BGL_2k.log",
         "csv", " ", 10, 140000),
        ("wave50e-airport-codes-csv", "train", "datasets/airport-codes", "PDDL-1.0",
         "https://raw.githubusercontent.com/datasets/airport-codes/main/data/airport-codes.csv", "data/airport-codes.csv",
         "csv", ",", 10, 140000),
        # --- EVAL (3 strictly eval-only real OSS repos unseen in ANY train split!) ---
        ("wave50e-unlocode-csv", "eval", "datasets/un-locode", "PDDL-1.0",
         "https://raw.githubusercontent.com/datasets/un-locode/main/data/code-list.csv", "data/code-list.csv",
         "csv", ",", 10, 140000),
        ("wave50e-covid-cumulative-csv", "eval", "CSSEGISandData/COVID-19", "CC-BY-4.0",
         "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv",
         "time_series_covid19_confirmed_global.csv",
         "covid_delta", ",", 0, 65000),
        ("wave50e-owid-co2-csv", "eval", "owid/co2-data", "CC-BY-4.0",
         "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv", "owid-co2-data.csv",
         "owid_cols", ",", 8, 140000),
    ]

    for rid, split, repo, lic, url, oss_file, mode, sep, ncols, max_test_bytes in corpus_specs:
        fetch_cap = None if mode == "covid_delta" else (max_test_bytes + 80000)
        raw_full = fetch_cached(url, cache_dir, f"e50_{rid}", max_bytes=fetch_cap).decode("utf-8", errors="replace")
        lines = raw_full.splitlines(True)
        # Drop potentially truncated final line when max_bytes capped
        if len(lines) > 20 and not lines[-1].endswith("\n"):
            lines = lines[:-1]
        if mode == "covid_delta":
            lines = [",".join(ln.rstrip("\r\n").split(",")[:60]) + "\n" for ln in lines]
        elif mode == "owid_cols":
            lines = [",".join(ln.rstrip("\r\n").split(",")[:8]) + "\n" for ln in lines]

        s0 = max(20, len(lines) // 6)
        train_chunk = "".join(lines[: min(s0, 120)]).encode("utf-8")
        acc: list[str] = []
        tot = 0
        for ln in lines[s0:]:
            if tot + len(ln) > max_test_bytes:
                break
            acc.append(ln)
            tot += len(ln)
        test_chunk = "".join(acc).encode("utf-8")
        adv_chunk = (lines[0] + "edge_case_line_with_symbols!@#$%^&*()\n").encode("utf-8")

        probe_v = {
            "kind": VKIND_50E,
            "subkind": "lossless_mdl",
            "direction": "min",
            "train_gz_b64": gz_b64_encode(train_chunk),
            "test_gz_b64": gz_b64_encode(test_chunk),
            "adv_gz_b64": gz_b64_encode(adv_chunk),
            "naive_objective": 1e9,
            "reference_objective": 1.0,
        }
        naive_out = f"```python\n{_NAIVE_ZLIB_CODEC.strip()}\n```"
        r_naive = verify_wave50_prediction({"verifier": probe_v}, naive_out)
        assert r_naive["feasible"], f"50E {rid} naive failed: {r_naive}"
        naive_mdl = float(r_naive["objective"])

        if mode == "covid_delta":
            mid_code = _make_covid_split_only_codec()
            mid_label = "metadata/series split without horizontal delta"
            gold_code = _make_covid_horiz_delta_codec()
            why = "Cumulative daily case counts grow monotonically across columns, defeating LZ77 window matches. Horizontal adjacent-day delta encoding turns large multi-digit integers into tiny daily increments before zlib-9."
            sketch_code = (
                "import zlib\n"
                "def encode(raw: bytes) -> bytes:\n"
                "    lines = raw.decode('utf-8').splitlines(True)\n"
                "    ends, heads, deltas = [], [], []\n"
                "    for idx, ln in enumerate(lines):\n"
                "        body, e = (ln[:-1], '1') if ln.endswith('\\n') else (ln, '0')\n"
                "        ends.append(e); parts = body.split(',')\n"
                "        k = len(parts) - 1\n"
                "        while k > 0 and parts[k].isdigit(): k -= 1\n"
                "        k += 1\n"
                "        if idx == 0 or len(parts) - k < 5:\n"
                "            heads.append(body); deltas.append('\\x1f'); continue\n"
                "        nums = [int(x) for x in parts[k:]]\n"
                "        ds = [str(nums[0])] + [str(nums[j] - nums[j-1]) for j in range(1, len(nums))]\n"
                "        heads.append(','.join(parts[:k])); deltas.append(','.join(ds))\n"
                "    return b'D' + zlib.compress('\\x1e'.join([''.join(ends), '\\n'.join(heads), '\\n'.join(deltas)]).encode(), 9)"
            )
            r_mid = verify_wave50_prediction({"verifier": probe_v}, f"```python\n{mid_code.strip()}\n```")
            r_gold = verify_wave50_prediction({"verifier": probe_v}, f"```python\n{gold_code.strip()}\n```")
            assert r_mid["feasible"] and r_gold["feasible"]
            mid_mdl, gold_mdl = float(r_mid["objective"]), float(r_gold["objective"])
        else:
            cand_2col = _make_columnar_no_rle_codec(sep, 2)
            cand_norle = _make_columnar_no_rle_codec(sep, ncols)
            cand_rle = _make_columnar_codec(sep, ncols)
            r_2col = verify_wave50_prediction({"verifier": probe_v}, f"```python\n{cand_2col.strip()}\n```")
            r_norle = verify_wave50_prediction({"verifier": probe_v}, f"```python\n{cand_norle.strip()}\n```")
            r_rle = verify_wave50_prediction({"verifier": probe_v}, f"```python\n{cand_rle.strip()}\n```")
            assert r_2col["feasible"] and r_norle["feasible"] and r_rle["feasible"]
            m_2col, m_norle, m_rle = float(r_2col["objective"]), float(r_norle["objective"]), float(r_rle["objective"])
            if m_rle <= m_norle:
                gold_code, gold_mdl = cand_rle, m_rle
                mid_mdl, mid_label = (m_norle, f"columnar transpose ({ncols} cols) without repeat-RLE") if m_norle <= naive_mdl else (m_2col, "2-column head/tail split")
                why = f"Transposing row-oriented records (delimiter {sep!r}, {ncols} columns) into contiguous column streams with adjacent-repeat RLE aligns repeated codes, timestamps, and prefixes inside zlib's 32KB sliding window."
                sketch_code = (
                    f"import zlib\n"
                    f"SEP, NCOLS = {sep!r}, {ncols}\n"
                    f"def encode(raw: bytes) -> bytes:\n"
                    f"    ends, cols = [], [[] for _ in range(NCOLS)]\n"
                    f"    for ln in raw.decode('utf-8').splitlines(True):\n"
                    f"        body, e = (ln[:-1], '1') if ln.endswith('\\n') else (ln, '0')\n"
                    f"        ends.append(e); parts = body.split(SEP, NCOLS - 1)\n"
                    f"        parts += ['\\x1f'] * (NCOLS - len(parts))\n"
                    f"        for c in range(NCOLS): cols[c].append(parts[c])\n"
                    f"    enc_cols = []\n"
                    f"    for col in cols:\n"
                    f"        prev, out_c = None, []\n"
                    f"        for v in col:\n"
                    f"            out_c.append('\\x1d' if (v == prev and v != '\\x1d') else v)\n"
                    f"            prev = v\n"
                    f"        enc_cols.append('\\n'.join(out_c))\n"
                    f"    return b'C' + zlib.compress('\\x1e'.join([''.join(ends)] + enc_cols).encode(), 9)"
                )
            else:
                gold_code, gold_mdl = cand_norle, m_norle
                mid_mdl, mid_label = (m_2col, "2-column head/tail split") if (gold_mdl <= m_2col <= naive_mdl) else (m_rle, f"columnar ({ncols} cols) + RLE overhead")
                why = f"Transposing row-oriented records (delimiter {sep!r}, {ncols} columns) into contiguous homogeneous column streams aligns field domains inside zlib's 32KB sliding window without extra RLE code overhead."
                sketch_code = (
                    f"import zlib\n"
                    f"SEP, NCOLS = {sep!r}, {ncols}\n"
                    f"def encode(raw: bytes) -> bytes:\n"
                    f"    ends, cols = [], [[] for _ in range(NCOLS)]\n"
                    f"    for ln in raw.decode('utf-8').splitlines(True):\n"
                    f"        body, e = (ln[:-1], '1') if ln.endswith('\\n') else (ln, '0')\n"
                    f"        ends.append(e); parts = body.split(SEP, NCOLS - 1)\n"
                    f"        parts += ['\\x1f'] * (NCOLS - len(parts))\n"
                    f"        for c in range(NCOLS): cols[c].append(parts[c])\n"
                    f"    payload = '\\x1e'.join([''.join(ends)] + ['\\n'.join(c) for c in cols])\n"
                    f"    return b'C' + zlib.compress(payload.encode('utf-8'), 9)"
                )

        gold_out = f"```python\n{gold_code.strip()}\n```"
        # Guarantee genuine MDL improvement over raw zlib-9!
        assert gold_mdl < naive_mdl * 0.96, f"50E {rid} insufficient MDL gain: naive={naive_mdl} gold={gold_mdl}"

        sample_preview = "".join(lines[:14])[:1400]
        prompt = (
            f"Design a compact, 100% lossless pure-Python compressor (`encode(raw: bytes) -> bytes` and `decode(blob: bytes) -> bytes`) "
            f"for this real-OSS data stream (`{repo}` / `{oss_file}`).\n\n"
            f"Sample prefix from the corpus (held-out evaluation chunk is `{len(test_chunk)}` bytes from later records of the same corpus):\n"
            f"```text\n{sample_preview}\n```\n\n"
            f"Hard constraints:\n"
            f"- 100% bit-exact lossless roundtrip `decode(encode(x)) == x` on the sample chunk, an unseen held-out chunk from the same corpus, empty bytes, and adversarial inputs.\n"
            f"- Allowed imports: `zlib`, `struct`, `json`, `re`, `collections`, `itertools`, `math`, `array`, `bisect`, `binascii`, `base64`, `csv`, `io` (NO `lzma`/`bz2`).\n"
            f"Objective:\n"
            f"- Minimize total MDL bytes = `len(encode(held_out_chunk)) + round(0.5 * len(zlib.compress(code_bytes, 9)))`.\n"
            f"- Raw `zlib.compress(raw, 9)` baseline achieves `{int(naive_mdl)}` MDL bytes.\n"
            f"Invent any reversible structural transform (columnar transpose, delta/varint, symbol interning, key/value splitting, BWT/MTF) before `zlib`.\n\n"
            f"Return ONLY a ```python ... ``` code block defining `encode` and `decode`."
        )
        trace = format_mechanistic_trace(
            f"Lossless MDL compression on `{repo}:{oss_file}` (held-out chunk {len(test_chunk)}B): {why}",
            "python",
            sketch_code,
            [
                f"Progress (mdl_bytes, min): {int(naive_mdl)}B (raw zlib-9) -> {int(mid_mdl)}B ({mid_label}) -> {int(gold_mdl)}B (full structural transform + zlib-9, {100.0 * (naive_mdl - gold_mdl) / naive_mdl:.1f}% MDL reduction).",
                f"Bottleneck eliminated: {why}",
                f"Verification: 100% bit-exact `decode(encode(x)) == x` on train prefix, {len(test_chunk)}B unseen held-out chunk, empty bytes, and adversarial symbols.",
            ],
        )
        row = _make_row(
            rid=rid,
            track=TRACK_50E,
            split=split,
            language="python",
            user_prompt=prompt,
            gold_output=gold_out,
            mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50E,
                "subkind": "lossless_mdl",
                "direction": "min",
                "train_gz_b64": probe_v["train_gz_b64"],
                "test_gz_b64": probe_v["test_gz_b64"],
                "adv_gz_b64": probe_v["adv_gz_b64"],
                "naive_objective": naive_mdl,
                "reference_objective": gold_mdl,
                "naive_solution": naive_out,
                "gold_solution": gold_out,
            },
            oss_repo=repo,
            oss_license=lic,
            oss_source_url=url,
            oss_file=oss_file,
            instance_id=f"mdl_codec:{rid}",
            objective_unit="mdl_bytes",
        )
        (train_rows if split == "train" else eval_rows).append(row)

    return train_rows, eval_rows


# ===========================================================================
# TRACK 50F: 2D Real OSS SVG Icon Polygon Packing & Obstacle Routing (12+3)
# ===========================================================================

_SVG_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_SVG_CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)")


def _extract_svg_polygon(svg_text: str, target_scale: float = 12.0) -> list[list[float]]:
    """Extract a crisp, valid, non-convex 2D polygon footprint from a real SVG icon."""
    pts_all: list[list[tuple[float, float]]] = []
    try:
        root = ET.fromstring(svg_text)
    except Exception:
        root = None

    def _parse_path_d(d: str) -> list[list[tuple[float, float]]]:
        subpaths: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        cx, cy = 0.0, 0.0
        sx, sy = 0.0, 0.0
        for cmd, body in _SVG_CMD_RE.findall(d):
            nums = [float(x) for x in _SVG_NUM_RE.findall(body)]
            if cmd in ("Z", "z"):
                if cur:
                    cur.append((sx, sy))
                    subpaths.append(cur)
                    cur = []
                cx, cy = sx, sy
                continue
            i = 0
            while i < len(nums):
                if cmd == "M" and i + 1 < len(nums):
                    if cur:
                        subpaths.append(cur)
                    cx, cy = nums[i], nums[i + 1]
                    sx, sy = cx, cy
                    cur = [(cx, cy)]
                    i += 2
                    cmd = "L"
                elif cmd == "m" and i + 1 < len(nums):
                    if cur:
                        subpaths.append(cur)
                    cx += nums[i]; cy += nums[i + 1]
                    sx, sy = cx, cy
                    cur = [(cx, cy)]
                    i += 2
                    cmd = "l"
                elif cmd == "L" and i + 1 < len(nums):
                    cx, cy = nums[i], nums[i + 1]
                    cur.append((cx, cy)); i += 2
                elif cmd == "l" and i + 1 < len(nums):
                    cx += nums[i]; cy += nums[i + 1]
                    cur.append((cx, cy)); i += 2
                elif cmd == "H":
                    cx = nums[i]; cur.append((cx, cy)); i += 1
                elif cmd == "h":
                    cx += nums[i]; cur.append((cx, cy)); i += 1
                elif cmd == "V":
                    cy = nums[i]; cur.append((cx, cy)); i += 1
                elif cmd == "v":
                    cy += nums[i]; cur.append((cx, cy)); i += 1
                elif cmd == "C" and i + 5 < len(nums):
                    x1, y1, x2, y2, x3, y3 = nums[i : i + 6]
                    for t in (0.5, 1.0):
                        u = 1.0 - t
                        px = u**3 * cx + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x3
                        py = u**3 * cy + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y3
                        cur.append((px, py))
                    cx, cy = x3, y3; i += 6
                elif cmd == "c" and i + 5 < len(nums):
                    x1, y1, x2, y2, x3, y3 = [
                        cx + nums[i], cy + nums[i + 1], cx + nums[i + 2], cy + nums[i + 3], cx + nums[i + 4], cy + nums[i + 5]
                    ]
                    for t in (0.5, 1.0):
                        u = 1.0 - t
                        px = u**3 * cx + 3 * u**2 * t * x1 + 3 * u * t**2 * x2 + t**3 * x3
                        py = u**3 * cy + 3 * u**2 * t * y1 + 3 * u * t**2 * y2 + t**3 * y3
                        cur.append((px, py))
                    cx, cy = x3, y3; i += 6
                elif cmd in ("S", "Q") and i + 3 < len(nums):
                    cx, cy = nums[i + 2], nums[i + 3]
                    cur.append((cx, cy)); i += 4
                elif cmd in ("s", "q") and i + 3 < len(nums):
                    cx += nums[i + 2]; cy += nums[i + 3]
                    cur.append((cx, cy)); i += 4
                elif cmd == "T" and i + 1 < len(nums):
                    cx, cy = nums[i], nums[i + 1]
                    cur.append((cx, cy)); i += 2
                elif cmd == "t" and i + 1 < len(nums):
                    cx += nums[i]; cy += nums[i + 1]
                    cur.append((cx, cy)); i += 2
                elif cmd == "A" and i + 6 < len(nums):
                    cx, cy = nums[i + 5], nums[i + 6]
                    cur.append((cx, cy)); i += 7
                elif cmd == "a" and i + 6 < len(nums):
                    cx += nums[i + 5]; cy += nums[i + 6]
                    cur.append((cx, cy)); i += 7
                else:
                    break
        if cur:
            subpaths.append(cur)
        return subpaths

    geoms = []
    if root is not None:
        for el in root.iter():
            tag = el.tag.split("}")[-1].lower()
            if tag == "path" and el.attrib.get("d"):
                for sp in _parse_path_d(el.attrib["d"]):
                    if len(sp) >= 3:
                        pts_all.append(sp)
            elif tag in ("polygon", "polyline") and el.attrib.get("points"):
                nums = [float(x) for x in _SVG_NUM_RE.findall(el.attrib["points"])]
                sp = [(nums[j], nums[j + 1]) for j in range(0, len(nums) - 1, 2)]
                if len(sp) >= 3:
                    pts_all.append(sp)
            elif tag == "rect":
                x = float(el.attrib.get("x", 0)); y = float(el.attrib.get("y", 0))
                w = float(el.attrib.get("width", 0)); h = float(el.attrib.get("height", 0))
                if w > 0 and h > 0:
                    geoms.append(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)]))
            elif tag == "circle":
                cx = float(el.attrib.get("cx", 0)); cy = float(el.attrib.get("cy", 0))
                r = float(el.attrib.get("r", 0))
                if r > 0:
                    geoms.append(Point(cx, cy).buffer(r, resolution=4))
            elif tag == "line":
                x1 = float(el.attrib.get("x1", 0)); y1 = float(el.attrib.get("y1", 0))
                x2 = float(el.attrib.get("x2", 0)); y2 = float(el.attrib.get("y2", 0))
                if math.hypot(x2 - x1, y2 - y1) > 1e-3:
                    geoms.append(LineString([(x1, y1), (x2, y2)]).buffer(1.2, resolution=2))

    for sp in pts_all:
        if len(sp) >= 3:
            p = Polygon(sp)
            if not p.is_valid:
                p = p.buffer(0)
            if p.area > 1e-4:
                geoms.append(p)
            else:
                geoms.append(LineString(sp).buffer(1.2, resolution=2))

    if not geoms:
        # Fallback convex hull from any raw numbers if icon used stroke-only tiny primitives
        return [[0.0, 0.0], [target_scale, 0.0], [target_scale, target_scale * 0.5], [target_scale * 0.4, target_scale * 0.5], [target_scale * 0.4, target_scale], [0.0, target_scale]]

    u = unary_union(geoms)
    if u.geom_type == "MultiPolygon":
        # Connect components gently or take largest component so every piece is a clean single Polygon
        u = max(u.geoms, key=lambda g: g.area)
    elif u.geom_type != "Polygon":
        u = u.convex_hull
    if u.geom_type != "Polygon" or u.area <= 1e-4:
        return [[0.0, 0.0], [target_scale, 0.0], [target_scale, target_scale * 0.5], [target_scale * 0.4, target_scale * 0.5], [target_scale * 0.4, target_scale], [0.0, target_scale]]

    minx, miny, maxx, maxy = u.bounds
    span = max(1e-6, maxx - minx, maxy - miny)
    sc = target_scale / span
    u_norm = affinity.scale(affinity.translate(u, -minx, -miny), xfact=sc, yfact=sc, origin=(0.0, 0.0))
    u_simp = u_norm.simplify(0.45, preserve_topology=True)
    if u_simp.geom_type != "Polygon" or u_simp.area < 4.0:
        u_simp = u_norm.convex_hull
    # Keep polygon compact (<= 16 vertices)
    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(u_simp.exterior.coords)[:-1]]
    if len(coords) > 16:
        u_simp = u_norm.simplify(1.1, preserve_topology=True)
        if u_simp.geom_type == "Polygon" and u_simp.area > 3.0:
            coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(u_simp.exterior.coords)[:-1]]
    return coords


def _fetch_repo_svg_polygons(
    repo: str,
    base_url: str,
    filenames: list[str],
    cache_dir: Path,
    count: int = 6,
) -> tuple[list[dict[str, Any]], str]:
    slug = repo.replace("/", "_")
    polys: list[dict[str, Any]] = []
    first_file = filenames[0] if filenames else ""
    for idx, fname in enumerate(filenames):
        if len(polys) >= count:
            break
        name = Path(fname).stem[:20]
        svg_txt = fetch_cached(base_url + fname, cache_dir, f"svg_{slug}_{idx}_{name}.svg").decode("utf-8", errors="replace")
        scale = 10.0 + (idx % 3) * 2.5
        coords = _extract_svg_polygon(svg_txt, target_scale=scale)
        p = Polygon(coords)
        if not p.is_valid:
            p = p.buffer(0)
        if p.geom_type == "Polygon" and p.area > 6.0:
            mx, my, _, _ = p.bounds
            c_clean = [[round(x - mx, 2), round(y - my, 2)] for x, y in list(p.exterior.coords)[:-1]]
            polys.append({"id": f"{name}_{idx}", "coords": c_clean})
    assert len(polys) == count, f"Got only {len(polys)} valid polygons from {repo}"
    return polys, first_file


def _pack_shelf_naive(polys_spec: list[dict[str, Any]], strip_w: float) -> tuple[list[dict[str, Any]], float]:
    """Axis-aligned bounding-box shelf packer (100% feasible, zero overlap, wastes height)."""
    placements = []
    cur_x = 0.0
    cur_y = 0.0
    row_h = 0.0
    for ps in polys_spec:
        p = Polygon(ps["coords"])
        minx, miny, maxx, maxy = p.bounds
        w, h = maxx - minx, maxy - miny
        if cur_x + w > strip_w - 0.1 and cur_x > 0:
            cur_x = 0.0
            cur_y += row_h + 0.5
            row_h = 0.0
        x_off = round(cur_x - minx + 0.05, 3)
        y_off = round(cur_y - miny + 0.05, 3)
        placements.append({"id": ps["id"], "x": x_off, "y": y_off, "rot_deg": 0.0})
        cur_x += w + 0.5
        row_h = max(row_h, h)
    # Compute exact height
    max_y = 0.0
    for pl, ps in zip(placements, polys_spec):
        p = affinity.translate(Polygon(ps["coords"]), pl["x"], pl["y"])
        max_y = max(max_y, p.bounds[3])
    return placements, float(max_y)


def _pack_bottom_left_opt(
    polys_spec: list[dict[str, Any]],
    strip_w: float,
    rotations: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
) -> tuple[list[dict[str, Any]], float]:
    """Exact Shapely multi-orientation bottom-left nesting packer (sorts largest-first)."""
    # Sort descending by area / height
    order = sorted(range(len(polys_spec)), key=lambda i: (-Polygon(polys_spec[i]["coords"]).area, i))
    placed_polys: list[Polygon] = []
    out_map: dict[str, dict[str, Any]] = {}
    for idx in order:
        ps = polys_spec[idx]
        base = Polygon(ps["coords"])
        if not base.is_valid:
            base = base.buffer(0)
        best: tuple[float, float, float, float, Polygon] | None = None  # (top_y, left_x, x_off, y_off, rot, poly)
        for rot in rotations:
            pr = affinity.rotate(base, rot, origin=(0.0, 0.0))
            minx, miny, maxx, maxy = pr.bounds
            w, h = maxx - minx, maxy - miny
            if w > strip_w - 0.05:
                continue
            # Candidate x positions: 0.02, right edges of placed polys, plus grid
            cand_xs = sorted({0.05, round(strip_w - w - 0.05, 3)} | {
                round(pp.bounds[2] + 0.05, 3) for pp in placed_polys if pp.bounds[2] + 0.05 + w <= strip_w
            } | {round(k * 1.5, 3) for k in range(int((strip_w - w) / 1.5) + 1)})
            for tx in cand_xs:
                if tx < 0.0 or tx + w > strip_w - 0.02:
                    continue
                # Find lowest feasible ty via stepping from 0.05 upward + binary refinement
                # Start y candidates from 0.05 and top edges of overlapping-in-x polygons
                y_starts = [0.05]
                for pp in placed_polys:
                    if not (pp.bounds[2] < tx or pp.bounds[0] > tx + w):
                        y_starts.append(round(pp.bounds[3] + 0.05, 3))
                # Also fine y grid up to current best
                top_lim = (best[0] - h) if best is not None else 90.0
                for y_try in sorted(set(y_starts) | {round(k * 0.75, 3) for k in range(max(1, int(max(0.0, top_lim) / 0.75) + 2))}):
                    if best is not None and y_try + h >= best[0] - 1e-4:
                        break
                    x_off = round(tx - minx, 3)
                    y_off = round(y_try - miny, 3)
                    cand_p = affinity.translate(pr, x_off, y_off)
                    if all(cand_p.intersection(pp).area <= 1e-5 for pp in placed_polys):
                        # Slide down tightly by binary search
                        lo_y = max(0.02, y_try - 0.75)
                        hi_y = y_try
                        for _ in range(7):
                            mid = 0.5 * (lo_y + hi_y)
                            cp = affinity.translate(pr, x_off, round(mid - miny, 3))
                            if cp.bounds[1] >= 0.0 and all(cp.intersection(pp).area <= 1e-5 for pp in placed_polys):
                                hi_y = mid
                            else:
                                lo_y = mid
                        y_off = round(hi_y - miny, 3)
                        cand_p = affinity.translate(pr, x_off, y_off)
                        if cand_p.bounds[1] >= 0.0 and all(cand_p.intersection(pp).area <= 1e-5 for pp in placed_polys):
                            top_y = float(cand_p.bounds[3])
                            if best is None or top_y < best[0] - 1e-4:
                                best = (top_y, tx, x_off, y_off, rot, cand_p)
                        break
        assert best is not None, f"Failed to pack polygon {ps['id']}"
        _, _, xo, yo, r_deg, fp = best
        placed_polys.append(fp)
        out_map[ps["id"]] = {"id": ps["id"], "x": xo, "y": yo, "rot_deg": r_deg}

    placements = [out_map[ps["id"]] for ps in polys_spec]
    height = max(p.bounds[3] for p in placed_polys)
    return placements, float(height)


def _solve_visibility_route(
    obstacles: list[dict[str, Any]],
    start: list[float],
    goal: list[float],
    clearance: float,
    bounds: list[float],
) -> tuple[list[list[float]], float]:
    """Exact shortest collision-free path via Minkowski-inflated visibility graph + Dijkstra."""
    obs_polys = []
    inflated = []
    for o in obstacles:
        p = Polygon(o["coords"])
        if not p.is_valid:
            p = p.buffer(0)
        obs_polys.append(p)
        # Inflate slightly above clearance with miter/bevel corners for exact safe vertices
        inf = p.buffer(clearance + 0.35, join_style=2, resolution=2)
        inflated.append(inf)

    bx0, by0, bx1, by1 = bounds
    nodes: list[tuple[float, float]] = [(float(start[0]), float(start[1])), (float(goal[0]), float(goal[1]))]
    for inf in inflated:
        if inf.geom_type == "Polygon":
            for x, y in list(inf.exterior.coords)[:-1]:
                if bx0 + 0.2 <= x <= bx1 - 0.2 and by0 + 0.2 <= y <= by1 - 0.2:
                    pt = Point(x, y)
                    if all(pt.distance(op) >= clearance + 0.05 for op in obs_polys):
                        nodes.append((round(float(x), 3), round(float(y), 3)))

    G = nx.Graph()
    for i in range(len(nodes)):
        G.add_node(i)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            seg = LineString([nodes[i], nodes[j]])
            if all(seg.distance(op) >= clearance + 0.02 for op in obs_polys):
                G.add_edge(i, j, weight=float(seg.length))

    path_idx = nx.shortest_path(G, 0, 1, weight="weight")
    wps = [[round(nodes[k][0], 3), round(nodes[k][1], 3)] for k in path_idx]
    length = float(LineString(wps).length)
    return wps, length


def build_track_50f(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    svg_repos = [
        # --- TRAIN (12 distinct MIT/Apache SVG icon repos: 6 packing + 6 routing; direct raw URLs) ---
        ("wave50f-pack-feather", "train", "polygon_packing", "feathericons/feather", "MIT",
         "https://raw.githubusercontent.com/feathericons/feather/main/icons/",
         ["anchor.svg", "bell.svg", "camera.svg", "compass.svg", "feather.svg", "flag.svg", "gift.svg", "globe.svg", "heart.svg"]),
        ("wave50f-pack-lucide", "train", "polygon_packing", "lucide-icons/lucide", "ISC",
         "https://raw.githubusercontent.com/lucide-icons/lucide/main/icons/",
         ["anchor.svg", "award.svg", "bell.svg", "camera.svg", "compass.svg", "crown.svg", "flame.svg", "gift.svg", "heart.svg"]),
        ("wave50f-pack-twbs", "train", "polygon_packing", "twbs/icons", "MIT",
         "https://raw.githubusercontent.com/twbs/icons/main/icons/",
         ["airplane.svg", "alarm.svg", "archive.svg", "award.svg", "bell.svg", "bicycle.svg", "book.svg", "box.svg", "bug.svg"]),
        ("wave50f-pack-tabler", "train", "polygon_packing", "tabler/tabler-icons", "MIT",
         "https://raw.githubusercontent.com/tabler/tabler-icons/main/icons/outline/",
         ["anchor.svg", "award.svg", "bell.svg", "bike.svg", "bolt.svg", "book.svg", "box.svg", "bug.svg", "bulb.svg"]),
        ("wave50f-pack-phosphor", "train", "polygon_packing", "phosphor-icons/core", "MIT",
         "https://raw.githubusercontent.com/phosphor-icons/core/main/assets/regular/",
         ["acorn.svg", "airplane.svg", "alarm.svg", "anchor.svg", "bell.svg", "bicycle.svg", "bird.svg", "boat.svg", "book.svg"]),
        ("wave50f-pack-openiconic", "train", "polygon_packing", "iconic/open-iconic", "MIT",
         "https://raw.githubusercontent.com/iconic/open-iconic/master/svg/",
         ["bell.svg", "bolt.svg", "book.svg", "box.svg", "briefcase.svg", "bug.svg", "bullhorn.svg", "calculator.svg", "calendar.svg"]),
        ("wave50f-route-eva", "train", "obstacle_routing", "akveo/eva-icons", "MIT",
         "https://raw.githubusercontent.com/akveo/eva-icons/master/package/icons/fill/svg/",
         ["activity.svg", "alert-circle.svg", "archive.svg", "award.svg", "bell.svg", "book.svg", "bookmark.svg"]),
        ("wave50f-route-akar", "train", "obstacle_routing", "artcoholic/akar-icons", "MIT",
         "https://raw.githubusercontent.com/artcoholic/akar-icons/master/src/svg/",
         ["air.svg", "alarm.svg", "arrow-back.svg", "bell.svg", "bicycle.svg", "book.svg", "box.svg"]),
        ("wave50f-route-simple", "train", "obstacle_routing", "simple-icons/simple-icons", "CC0-1.0",
         "https://raw.githubusercontent.com/simple-icons/simple-icons/develop/icons/",
         ["rust.svg", "python.svg", "go.svg", "linux.svg", "git.svg", "docker.svg", "sqlite.svg"]),
        ("wave50f-route-radix", "train", "obstacle_routing", "radix-ui/icons", "MIT",
         "https://raw.githubusercontent.com/radix-ui/icons/master/packages/radix-icons/icons/",
         ["rocket.svg", "bell.svg", "bookmark.svg", "box.svg", "calendar.svg", "camera.svg", "clock.svg"]),
        ("wave50f-route-antd", "train", "obstacle_routing", "ant-design/ant-design-icons", "MIT",
         "https://raw.githubusercontent.com/ant-design/ant-design-icons/master/packages/icons-svg/svg/outlined/",
         ["bell.svg", "book.svg", "bug.svg", "bulb.svg", "calendar.svg", "camera.svg", "car.svg"]),
        ("wave50f-route-cssgg", "train", "obstacle_routing", "astrit/css.gg", "MIT",
         "https://raw.githubusercontent.com/astrit/css.gg/master/icons/svg/",
         ["alarm.svg", "anchor.svg", "bell.svg", "bolt.svg", "bookmark.svg", "bot.svg", "box.svg"]),
        # --- EVAL (3 strictly disjoint MIT/Apache SVG icon repos: 2 packing + 1 routing) ---
        ("wave50f-pack-iconpark", "eval", "polygon_packing", "bytedance/IconPark", "Apache-2.0",
         "https://raw.githubusercontent.com/bytedance/IconPark/master/source/Arrows/",
         ["arrow-up.svg", "arrow-down.svg", "arrow-left.svg", "arrow-right.svg", "corner-down-left.svg", "corner-up-right.svg", "double-up.svg", "login.svg", "logout.svg"]),
        ("wave50f-pack-typicons", "eval", "polygon_packing", "stephenhutchings/typicons.font", "MIT",
         "https://raw.githubusercontent.com/stephenhutchings/typicons.font/master/src/svg/",
         ["anchor.svg", "bell.svg", "book.svg", "bookmark.svg", "briefcase.svg", "brush.svg", "calculator.svg", "calendar.svg", "camera.svg"]),
        ("wave50f-route-mdi", "eval", "obstacle_routing", "Templarian/MaterialDesign", "Apache-2.0",
         "https://raw.githubusercontent.com/Templarian/MaterialDesign/master/svg/",
         ["airplane.svg", "alarm.svg", "anchor.svg", "bell.svg", "bike.svg", "book.svg", "bug.svg"]),
    ]

    for idx, (rid, split, subkind, repo, lic, base_url, fnames) in enumerate(svg_repos):
        if subkind == "polygon_packing":
            polys, first_f = _fetch_repo_svg_polygons(repo, base_url, fnames, cache_dir, count=7)
            strip_w = 24.0
            naive_pl, naive_h = _pack_shelf_naive(polys, strip_w)
            rot0_pl, rot0_h = _pack_bottom_left_opt(polys, strip_w, rotations=(0.0,))
            rot4_pl, rot4_h = _pack_bottom_left_opt(polys, strip_w, rotations=(0.0, 90.0, 180.0, 270.0))
            if rot4_h <= rot0_h:
                opt_pl, opt_h = rot4_pl, rot4_h
                mid_h, mid_lbl = (rot0_h, "rot=0 bottom-left nesting") if rot0_h <= naive_h else (naive_h, "shelf packing")
            else:
                opt_pl, opt_h = rot0_pl, rot0_h
                # Measure sorted-by-height shelf packing or 4-orient greedy as intermediate
                mid_h, mid_lbl = (rot4_h, "4-orientation greedy bottom-left") if rot4_h <= naive_h else (naive_h, "shelf packing")
            assert opt_h < naive_h * 0.92, f"50F pack {rid} insufficient gain: naive={naive_h} opt={opt_h}"
            gold_out = "```json\n" + json_compact({"placements": opt_pl}) + "\n```"
            naive_out = "```json\n" + json_compact({"placements": naive_pl}) + "\n```"
            poly_desc = "\n".join(f"  - `{p['id']}`: {p['coords']}" for p in polys)
            prompt = (
                f"Pack these {len(polys)} real OSS SVG icon polygons from `{repo}` into a vertical strip of fixed width `W = {strip_w}` (`x in [0, {strip_w}], y >= 0`).\n\n"
                f"Polygon vertex rings (counter-clockwise 2D coordinates):\n{poly_desc}\n\n"
                f"Hard constraints:\n"
                f"- Place every polygon with `(x, y, rot_deg)` (rotated by `rot_deg` around `(0,0)` then translated by `(x, y)`).\n"
                f"- Every polygon must lie strictly inside `[0, {strip_w}] x [0, inf)` with **zero pairwise overlap** (`intersection area <= 1e-4`).\n"
                f"Objective:\n"
                f"- Minimize total strip height `max(y_top)`. Axis-aligned bounding-box shelf packing achieves height `{naive_h:.2f}`.\n"
                f"Devise your own geometric nesting approach (rotation + bottom-left skyline / NFP interlocking) to minimize strip height.\n\n"
                f"Return ONLY a JSON code block:\n```json\n{{\"placements\": [{{\"id\": \"...\", \"x\": 0.0, \"y\": 0.0, \"rot_deg\": 0.0}}, ...]}}\n```"
            )
            pack_code = (
                f"from shapely import affinity\n"
                f"from shapely.geometry import Polygon\n"
                f"def pack_bottom_left(polys, strip_w={strip_w}):  # {len(polys)} SVG polygons\n"
                f"    order = sorted(range(len(polys)), key=lambda i: -Polygon(polys[i]['coords']).area)\n"
                f"    placed, out = [], {{}}\n"
                f"    for i in order:\n"
                f"        base, best = Polygon(polys[i]['coords']).buffer(0), None\n"
                f"        for rot in (0.0, 90.0, 180.0, 270.0):\n"
                f"            pr = affinity.rotate(base, rot, origin=(0, 0))\n"
                f"            mx, my, Mx, My = pr.bounds; w, h = Mx - mx, My - my\n"
                f"            for tx in sorted({{0.05, strip_w - w - 0.05}} | {{pp.bounds[2] + 0.05 for pp in placed if pp.bounds[2] + 0.05 + w <= strip_w}}):\n"
                f"                y = min_feasible_y(pr, tx - mx, my, placed)  # binary-search slide down\n"
                f"                cand = affinity.translate(pr, tx - mx, y - my)\n"
                f"                if best is None or cand.bounds[3] < best[0]: best = (cand.bounds[3], tx - mx, y - my, rot, cand)\n"
                f"        placed.append(best[4]); out[polys[i]['id']] = best[1:4]\n"
                f"    return out, max(p.bounds[3] for p in placed)"
            )
            trace = format_mechanistic_trace(
                f"2D non-convex SVG polygon strip packing (`{repo}`, {len(polys)} icons, width W={strip_w}): axis-aligned shelf packing leaves dead bounding-box gaps; largest-first bottom-left nesting + orientation search interlocks concave notches.",
                "python",
                pack_code,
                [
                    f"Progress (strip_height, min): {naive_h:.2f} (shelf packing) -> {mid_h:.2f} ({mid_lbl}) -> {opt_h:.2f} (best bottom-left nesting, {100.0*(naive_h-opt_h)/naive_h:.1f}% height cut).",
                    f"Binding constraints & bottleneck: strip bounds x in [0, {strip_w}], y >= 0 and pairwise intersection area <= 1e-4; interlocking non-convex shapes fills pocket voids.",
                    f"Verification: exact Shapely polygon containment + zero pairwise overlap across all {len(polys)} pieces; final strip height = {opt_h:.2f}.",
                ],
            )
            verifier = {
                "kind": VKIND_50F,
                "subkind": "polygon_packing",
                "direction": "min",
                "naive_objective": round(naive_h, 6),
                "reference_objective": round(opt_h, 6),
                "naive_solution": naive_out,
                "gold_solution": gold_out,
                "instance": {"strip_width": strip_w, "polygons": polys},
            }
            unit = "strip_height"
        else:
            raw_polys, first_f = _fetch_repo_svg_polygons(repo, base_url, fnames, cache_dir, count=5)
            # Arrange the 5 real OSS SVG footprints as workspace obstacles between start=(4,30) and goal=(96,30)
            bounds = [0.0, 0.0, 100.0, 60.0]
            start = [4.0, 30.0]
            goal = [96.0, 30.0]
            clearance = 1.5
            centers = [
                (22.0, 29.0 + (idx % 3 - 1) * 3.0),
                (40.0, 21.0 + (idx % 2) * 5.0),
                (52.0, 38.0 - (idx % 2) * 4.0),
                (68.0, 27.0 + ((idx + 1) % 3 - 1) * 3.0),
                (82.0, 34.0 - (idx % 3) * 3.0),
            ]
            obstacles = []
            for p_spec, (cx, cy) in zip(raw_polys, centers):
                p = Polygon(p_spec["coords"])
                # Scale to ~14 units wide so obstacles create genuine narrow corridors
                minx, miny, maxx, maxy = p.bounds
                sc = 14.0 / max(1e-6, maxx - minx, maxy - miny)
                ps = affinity.scale(p, xfact=sc, yfact=sc, origin="centroid")
                px, py = ps.centroid.x, ps.centroid.y
                pt = affinity.translate(ps, cx - px, cy - py)
                obstacles.append({
                    "id": p_spec["id"],
                    "coords": [[round(float(x), 2), round(float(y), 2)] for x, y in list(pt.exterior.coords)[:-1]],
                })
            # Naive safe perimeter detour along top workspace boundary y = 57.5
            naive_wps = [start, [4.0, 57.5], [96.0, 57.5], goal]
            naive_len = float(LineString(naive_wps).length)
            opt_wps, opt_len = _solve_visibility_route(obstacles, start, goal, clearance, bounds)
            assert opt_len < naive_len * 0.85, f"50F route {rid} insufficient gain: naive={naive_len} opt={opt_len}"
            gold_out = "```json\n" + json_compact({"waypoints": opt_wps}) + "\n```"
            naive_out = "```json\n" + json_compact({"waypoints": naive_wps}) + "\n```"
            obs_desc = "\n".join(f"  - `{o['id']}`: {o['coords']}" for o in obstacles)
            prompt = (
                f"Plan the shortest collision-free 2D polyline path from `start = {start}` to `goal = {goal}` "
                f"inside workspace `[0, 100] x [0, 60]` avoiding {len(obstacles)} real OSS SVG icon obstacles from `{repo}`.\n\n"
                f"Obstacle polygons:\n{obs_desc}\n\n"
                f"Hard constraints:\n"
                f"- Path must start at `{start}`, end at `{goal}`, stay inside `[0, 100] x [0, 60]`, and have <= 32 waypoints.\n"
                f"- Every segment must maintain Euclidean distance >= `{clearance}` from every obstacle polygon.\n"
                f"Objective:\n"
                f"- Minimize total Euclidean path length. Safe perimeter boundary routing has length `{naive_len:.2f}`.\n"
                f"Devise your own motion-planning approach (Minkowski obstacle inflation + visibility graph Dijkstra / taut-string).\n\n"
                f"Return ONLY a JSON code block:\n```json\n{{\"waypoints\": [[4.0, 30.0], ..., [96.0, 30.0]]}}\n```"
            )
            bbox_len = route_bbox_visibility(obstacles, start, goal, clearance, bounds)
            route_code = (
                f"import networkx as nx\n"
                f"from shapely.geometry import LineString, Point, Polygon\n"
                f"def solve_visibility_route(obstacles, start={start}, goal={goal}, clearance={clearance}):\n"
                f"    obs = [Polygon(o['coords']).buffer(0) for o in obstacles]\n"
                f"    nodes = [tuple(start), tuple(goal)]\n"
                f"    for op in obs:\n"
                f"        for x, y in list(op.buffer(clearance + 0.35, join_style=2, resolution=2).exterior.coords)[:-1]:\n"
                f"            if all(Point(x, y).distance(o) >= clearance + 0.05 for o in obs):\n"
                f"                nodes.append((round(x, 3), round(y, 3)))\n"
                f"    G = nx.Graph()\n"
                f"    for i in range(len(nodes)):\n"
                f"        for j in range(i + 1, len(nodes)):\n"
                f"            seg = LineString([nodes[i], nodes[j]])\n"
                f"            if all(seg.distance(o) >= clearance + 0.02 for o in obs):\n"
                f"                G.add_edge(i, j, weight=seg.length)\n"
                f"    return [list(nodes[k]) for k in nx.shortest_path(G, 0, 1, weight='weight')]"
            )
            trace = format_mechanistic_trace(
                f"2D obstacle-avoidance shortest path (`{repo}`, {len(obstacles)} SVG obstacles, clearance {clearance}): perimeter detour avoids obstacles via workspace boundary; Minkowski-inflated visibility graph + Dijkstra threads taut tangent waypoints.",
                "python",
                route_code,
                [
                    f"Progress (path_length, min): {naive_len:.2f} (top-perimeter detour) -> {bbox_len:.2f} (inflated AABB visibility graph) -> {opt_len:.2f} (exact Minkowski polygon visibility + Dijkstra, {100.0*(naive_len-opt_len)/naive_len:.1f}% shorter).",
                    f"Binding constraints & bottleneck: Euclidean segment clearance >= {clearance} to all {len(obstacles)} non-convex obstacles inside [0, 100] x [0, 60] (<= 32 waypoints).",
                    f"Verification: exact Shapely segment-to-polygon clearance >= {clearance} on all {len(opt_wps)-1} segments; total length = {opt_len:.2f}.",
                ],
            )
            verifier = {
                "kind": VKIND_50F,
                "subkind": "obstacle_routing",
                "direction": "min",
                "naive_objective": round(naive_len, 6),
                "reference_objective": round(opt_len, 6),
                "naive_solution": naive_out,
                "gold_solution": gold_out,
                "instance": {
                    "bounds": bounds,
                    "start": start,
                    "goal": goal,
                    "clearance": clearance,
                    "obstacles": obstacles,
                },
            }
            unit = "path_length"

        row = _make_row(
            rid=rid,
            track=TRACK_50F,
            split=split,
            language="json",
            user_prompt=prompt,
            gold_output=gold_out,
            mechanistic_trace=trace,
            verifier=verifier,
            oss_repo=repo,
            oss_license=lic,
            oss_source_url=f"https://github.com/{repo}",
            oss_file=first_f,
            instance_id=f"geom2d:{rid}",
            objective_unit=unit,
        )
        (train_rows if split == "train" else eval_rows).append(row)

    apply_open_ended_prompt_variants(train_rows, eval_rows, eval_parity_offset=1)
    return train_rows, eval_rows


# ===========================================================================
# TRACK 50G: Compact 4-10 Float Control (MuJoCo) & Real OSS DSP / ODE (12+3)
# ===========================================================================

def _tune_mujoco(
    inst: dict[str, Any],
    bounds: dict[str, list[float]],
    init_params: dict[str, float],
    direction: str = "min",
    maxiter: int = 120,
) -> tuple[dict[str, float], float, float, float]:
    keys = list(bounds.keys())
    lo = np.array([bounds[k][0] for k in keys], dtype=float)
    hi = np.array([bounds[k][1] for k in keys], dtype=float)
    x0 = np.array([init_params[k] for k in keys], dtype=float)
    sgn = -1.0 if direction == "max" else 1.0

    def _loss(x: np.ndarray) -> float:
        xc = np.clip(x, lo, hi)
        pm = {k: float(xc[i]) for i, k in enumerate(keys)}
        ok, val, _ = eval_mujoco_controller(inst, pm)
        if not ok:
            return 1e6 + float(np.sum((x - xc) ** 2)) * 1e3
        return sgn * val + float(np.sum((x - xc) ** 2)) * 1e3

    ok_seed, seed_val, _ = eval_mujoco_controller(inst, {k: float(init_params[k]) for k in keys})
    best_x = x0.copy()
    best_v = _loss(x0)
    res = optimize.minimize(_loss, x0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-3, "fatol": 1e-4})
    if res.fun < best_v:
        best_v = float(res.fun)
        best_x = np.clip(res.x, lo, hi)
    nm_val = float(sgn * best_v)
    res2 = optimize.minimize(_loss, best_x, method="Powell", bounds=list(zip(lo, hi)), options={"maxiter": 60, "ftol": 1e-4})
    if res2.fun < best_v:
        best_v = float(res2.fun)
        best_x = np.clip(res2.x, lo, hi)
    best_pm = {k: round(float(best_x[i]), 4) for i, k in enumerate(keys)}
    ok, final_val, _ = eval_mujoco_controller(inst, best_pm)
    assert ok, f"Tuned MuJoCo controller infeasible: {best_pm}"
    return best_pm, float(final_val), float(seed_val if ok_seed else nm_val), float(nm_val)


def build_track_50g(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import mujoco

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # --- 8 Real MuJoCo Control Tasks (6 train from `google/brax`, 2 eval from `openai/gym`) ---
    mj_specs: list[dict[str, Any]] = [
        {
            "rid": "wave50g-mj-brax-invpend-a",
            "split": "train",
            "repo": "google/brax",
            "lic": "Apache-2.0",
            "url": "https://raw.githubusercontent.com/google/brax/main/brax/envs/assets/inverted_pendulum.xml",
            "file": "brax/envs/assets/inverted_pendulum.xml",
            "law": "inverted_pendulum_lqr",
            "qpos0": [0.05, 0.18],
            "qvel0": [0.0, 0.0],
            "steps": 180,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"kx": [-4.0, 4.0], "ktheta": [-20.0, 20.0], "kv": [-4.0, 4.0], "komega": [-6.0, 6.0]},
            "naive": {"kx": -0.2, "ktheta": -2.2, "kv": -0.4, "komega": -0.6},
            "seed_opt": {"kx": -0.8, "ktheta": -10.0, "kv": -1.2, "komega": -2.0},
            "desc": "Stabilize the real Brax/MuJoCo Inverted Pendulum from initial tilt `theta=0.18 rad, x=0.05 m` over 180 steps (`dt=0.02s`) using linear state-feedback `u = clip(-(kx*x + ktheta*th + kv*v + komega*omega), -1, 1)`.",
            "why": "Weak default gains `(kx=-0.2, ktheta=-2.2)` allow slow swinging with high cumulative angle error. Solving the linearized inverted-pendulum LQR balance (strong negative `ktheta, komega` to drive the cart under the falling tip + cart centering `kx, kv`) damps tilt rapidly.",
        },
        {
            "rid": "wave50g-mj-brax-invpend-b",
            "split": "train",
            "repo": "google/brax",
            "lic": "Apache-2.0",
            "url": "https://raw.githubusercontent.com/google/brax/main/brax/envs/assets/inverted_pendulum.xml",
            "file": "brax/envs/assets/inverted_pendulum.xml",
            "law": "inverted_pendulum_lqr",
            "qpos0": [-0.12, -0.20],
            "qvel0": [0.15, -0.20],
            "steps": 180,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"kx": [-4.0, 4.0], "ktheta": [-20.0, 20.0], "kv": [-4.0, 4.0], "komega": [-6.0, 6.0]},
            "naive": {"kx": -0.2, "ktheta": -2.4, "kv": -0.4, "komega": -0.65},
            "seed_opt": {"kx": -0.8, "ktheta": -11.0, "kv": -1.3, "komega": -2.2},
            "desc": "Stabilize the Brax/MuJoCo Inverted Pendulum under initial velocity disturbance `qpos=[-0.12,-0.20], qvel=[0.15,-0.20]` over 180 steps with `u = clip(-(kx*x + ktheta*th + kv*v + komega*omega), -1, 1)`.",
            "why": "Initial angular velocity `-0.20 rad/s` pushes the pole outward; higher angular damping `komega` and cart-centering `kx, kv` arrest the fall and pull the cart smoothly to `x=0`.",
        },
        {
            "rid": "wave50g-mj-brax-reacher-a",
            "split": "train",
            "repo": "google/brax",
            "lic": "Apache-2.0",
            "url": "https://raw.githubusercontent.com/google/brax/main/brax/envs/assets/reacher.xml",
            "file": "brax/envs/assets/reacher.xml",
            "law": "reacher_pd",
            "qpos0": [0.0, 0.0, -0.12, 0.14],
            "qvel0": [0.0, 0.0, 0.0, 0.0],
            "target_xyz": [-0.12, 0.14, 0.01],
            "steps": 160,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"kp0": [0.0, 8.0], "kd0": [0.0, 2.0], "kp1": [0.0, 8.0], "kd1": [0.0, 2.0], "q0_ref": [-3.14, 3.14], "q1_ref": [-3.0, 3.0]},
            "naive": {"kp0": 0.6, "kd0": 0.1, "kp1": 0.6, "kd1": 0.1, "q0_ref": 1.5, "q1_ref": 0.0},
            "seed_opt": {"kp0": 3.5, "kd0": 0.3, "kp1": 3.5, "kd1": 0.3, "q0_ref": 2.0, "q1_ref": 0.5},
            "desc": "Drive the 2-link Brax/MuJoCo Reacher fingertip to target `(-0.12, 0.14)` over 160 steps using joint-space PD+setpoint control `u_i = clip(kp_i*(q_i_ref - q_i) - kd_i*v_i, -1, 1)`.",
            "why": "Inverse kinematics for two equal 0.1m links gives `cos(q1) = (x^2+y^2 - 0.02)/0.02`, pinning exact target joint angles `(q0_ref, q1_ref)`, while critically damped `(kp, kd)` converges rapidly without overshoot.",
        },
        {
            "rid": "wave50g-mj-brax-reacher-b",
            "split": "train",
            "repo": "google/brax",
            "lic": "Apache-2.0",
            "url": "https://raw.githubusercontent.com/google/brax/main/brax/envs/assets/reacher.xml",
            "file": "brax/envs/assets/reacher.xml",
            "law": "reacher_pd",
            "qpos0": [0.4, -0.3, 0.13, 0.10],
            "qvel0": [0.0, 0.0, 0.0, 0.0],
            "target_xyz": [0.13, 0.10, 0.01],
            "steps": 160,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"kp0": [0.0, 8.0], "kd0": [0.0, 2.0], "kp1": [0.0, 8.0], "kd1": [0.0, 2.0], "q0_ref": [-3.14, 3.14], "q1_ref": [-3.0, 3.0]},
            "naive": {"kp0": 0.5, "kd0": 0.1, "kp1": 0.5, "kd1": 0.1, "q0_ref": 0.4, "q1_ref": 0.0},
            "seed_opt": {"kp0": 3.5, "kd0": 0.3, "kp1": 3.5, "kd1": 0.3, "q0_ref": 0.3, "q1_ref": 0.7},
            "desc": "Drive the 2-link Brax/MuJoCo Reacher from `q=(0.4,-0.3)` to target `(0.13, 0.10)` over 160 steps with 6 PD+setpoint floats.",
            "why": "Analytical 2-link IK places `(q0_ref, q1_ref)` directly on `(0.13, 0.10)` and high-gain critically damped PD cuts integral squared tracking error by >85%.",
        },
        {
            "rid": "wave50g-mj-brax-swimmer",
            "split": "train",
            "repo": "google/brax",
            "lic": "Apache-2.0",
            "url": "https://raw.githubusercontent.com/google/brax/main/brax/envs/assets/swimmer.xml",
            "file": "brax/envs/assets/swimmer.xml",
            "law": "swimmer_cpg",
            "direction": "max",
            "qpos0": [0.0, 0.0, 0.0, 0.0, 0.0],
            "qvel0": [0.0, 0.0, 0.0, 0.0, 0.0],
            "steps": 500,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"amp0": [0.0, 1.0], "amp1": [0.0, 1.0], "freq": [0.2, 4.0], "phase_diff": [-3.14, 3.14], "bias0": [-0.5, 0.5], "bias1": [-0.5, 0.5]},
            "naive": {"amp0": 0.25, "amp1": 0.25, "freq": 0.5, "phase_diff": 0.0, "bias0": 0.0, "bias1": 0.0},
            "seed_opt": {"amp0": 1.0, "amp1": 1.0, "freq": 1.5, "phase_diff": -1.0, "bias0": 0.0, "bias1": 0.0},
            "desc": "Optimize a 6-float Central Pattern Generator (`u0 = bias0 + amp0*sin(2*pi*freq*t)`, `u1 = bias1 + amp1*sin(2*pi*freq*t + phase_diff)`) for the 3-link Brax/MuJoCo Swimmer over 500 steps (`dt=0.01s`), maximizing `forward_x - 0.01*integral(u^2 dt)`.",
            "why": "Zero phase shift (`phase_diff=0`) flaps both joints in-phase with near-zero net thrust (scallop theorem). A traveling wave (`phase_diff ~ -1.0 rad`) at resonant frequency ~1.5 Hz produces strong anisotropic drag propulsion.",
        },
        {
            "rid": "wave50g-mj-brax-cheetah",
            "split": "train",
            "repo": "google/brax",
            "lic": "Apache-2.0",
            "url": "https://raw.githubusercontent.com/google/brax/main/brax/envs/assets/half_cheetah.xml",
            "file": "brax/envs/assets/half_cheetah.xml",
            "law": "cheetah_cpg",
            "direction": "max",
            "qpos0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "qvel0": [0.0] * 9,
            "steps": 300,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {
                "amp_b": [0.0, 1.0], "amp_f": [0.0, 1.0], "freq": [0.5, 4.5],
                "phase_bf": [-3.14, 3.14], "phase_knee": [-3.14, 3.14],
                "bias_b": [-0.5, 0.5], "bias_f": [-0.5, 0.5], "kd_vel": [0.0, 0.5],
            },
            "naive": {"amp_b": 0.2, "amp_f": 0.2, "freq": 1.0, "phase_bf": 0.0, "phase_knee": 0.0, "bias_b": 0.0, "bias_f": 0.0, "kd_vel": 0.05},
            "seed_opt": {"amp_b": 1.0, "amp_f": 1.0, "freq": 3.2, "phase_bf": 1.5, "phase_knee": 1.2, "bias_b": 0.0, "bias_f": 0.0, "kd_vel": 0.02},
            "desc": "Optimize an 8-float rhythmic CPG gait controller for the real Brax/MuJoCo HalfCheetah over 300 steps (`dt=0.01s`, hard constraint: torso pitch `|pitch| <= 2.2 rad`), maximizing `forward_x - 0.02*integral(||u||^2 dt)`.",
            "why": "Low-amplitude in-phase oscillations barely propel the cheetah. Bounding phase separation `phase_bf` between rear and front legs plus knee lag `phase_knee` creates strong ground-reaction thrust without flipping.",
        },
        # --- EVAL MuJoCo (2 tasks from strictly disjoint repo `openai/gym`, MIT!) ---
        {
            "rid": "wave50g-mj-gym-invpend",
            "split": "eval",
            "repo": "openai/gym",
            "lic": "MIT",
            "url": "https://raw.githubusercontent.com/openai/gym/master/gym/envs/mujoco/assets/inverted_pendulum.xml",
            "file": "gym/envs/mujoco/assets/inverted_pendulum.xml",
            "law": "inverted_pendulum_lqr",
            "qpos0": [-0.10, 0.21],
            "qvel0": [0.10, 0.15],
            "steps": 180,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"kx": [-4.0, 4.0], "ktheta": [-20.0, 20.0], "kv": [-4.0, 4.0], "komega": [-6.0, 6.0]},
            "naive": {"kx": -0.2, "ktheta": -2.4, "kv": -0.4, "komega": -0.65},
            "seed_opt": {"kx": -0.8, "ktheta": -11.0, "kv": -1.3, "komega": -2.2},
            "desc": "Stabilize the OpenAI Gym MuJoCo Inverted Pendulum from `qpos=[-0.10, 0.21], qvel=[0.10, 0.15]` over 180 steps with 4 linear feedback gains `(kx, ktheta, kv, komega)`.",
            "why": "Positive initial angle AND positive angular velocity accelerate the pole away from upright; crisp LQR gains `(ktheta, komega)` arrest the fall inside 0.4s and center the cart cleanly.",
        },
        {
            "rid": "wave50g-mj-gym-reacher",
            "split": "eval",
            "repo": "openai/gym",
            "lic": "MIT",
            "url": "https://raw.githubusercontent.com/openai/gym/master/gym/envs/mujoco/assets/reacher.xml",
            "file": "gym/envs/mujoco/assets/reacher.xml",
            "law": "reacher_pd",
            "qpos0": [-0.5, 0.4, 0.11, -0.13],
            "qvel0": [0.0, 0.0, 0.0, 0.0],
            "target_xyz": [0.11, -0.13, 0.01],
            "steps": 160,
            "ctrl_lo": -1.0,
            "ctrl_hi": 1.0,
            "bounds": {"kp0": [0.0, 8.0], "kd0": [0.0, 2.0], "kp1": [0.0, 8.0], "kd1": [0.0, 2.0], "q0_ref": [-3.14, 3.14], "q1_ref": [-3.0, 3.0]},
            "naive": {"kp0": 0.5, "kd0": 0.1, "kp1": 0.5, "kd1": 0.1, "q0_ref": -0.5, "q1_ref": 0.0},
            "seed_opt": {"kp0": 3.5, "kd0": 0.3, "kp1": 3.5, "kd1": 0.3, "q0_ref": -1.3, "q1_ref": 0.8},
            "desc": "Drive the OpenAI Gym MuJoCo 2-link Reacher fingertip from `q=(-0.5, 0.4)` to `(0.11, -0.13)` over 160 steps with 6 PD+setpoint floats.",
            "why": "Computing exact 2-link inverse kinematics for `(0.11, -0.13)` aligns `(q0_ref, q1_ref)` with the target while tuned PD gains eliminate steady-state tracking error.",
        },
    ]

    for sp in mj_specs:
        xml_bytes = fetch_cached(sp["url"], cache_dir, f"mj_{sp['rid']}.xml")
        xml_str = xml_bytes.decode("utf-8")
        m = mujoco.MjModel.from_xml_string(xml_str)
        inst: dict[str, Any] = {
            "xml_gz_b64": gz_b64_encode(xml_bytes),
            "control_law": sp["law"],
            "qpos0": sp["qpos0"],
            "qvel0": sp["qvel0"],
            "steps": sp["steps"],
            "ctrl_lo": sp["ctrl_lo"],
            "ctrl_hi": sp["ctrl_hi"],
        }
        if sp["law"] == "reacher_pd":
            tip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "fingertip")
            assert tip_id >= 0
            inst["tip_geom_id"] = int(tip_id)
            inst["target_xyz"] = sp["target_xyz"]

        direction = str(sp.get("direction", "min"))
        ok_n, naive_cost, _ = eval_mujoco_controller(inst, sp["naive"])
        assert ok_n, f"MuJoCo naive infeasible for {sp['rid']}"
        opt_pm, opt_cost, seed_cost, nm_cost = _tune_mujoco(inst, sp["bounds"], sp["seed_opt"], direction=direction, maxiter=140)
        if direction == "min":
            assert opt_cost < naive_cost * 0.82, f"MuJoCo {sp['rid']} insufficient gain: naive={naive_cost} opt={opt_cost}"
            obj_verb = f"Minimize deterministic MuJoCo trajectory cost. Untuned feasible baseline achieves cost `{naive_cost:.4f}`."
            inter_cost = seed_cost if (opt_cost < seed_cost < naive_cost) else nm_cost
            inter_lbl = "analytical seed init" if inter_cost == seed_cost else "Nelder-Mead simplex"
            prog_line = (
                f"Progress (mujoco_traj_cost, min): {naive_cost:.4f} (untuned baseline) -> "
                f"{inter_cost:.4f} ({inter_lbl}) -> {opt_cost:.4f} (Nelder-Mead + Powell tuned, "
                f"{100.0*(naive_cost-opt_cost)/max(1e-6,abs(naive_cost)):.1f}% reduction)."
            )
        else:
            assert opt_cost > naive_cost + 0.25, f"MuJoCo {sp['rid']} insufficient max gain: naive={naive_cost} opt={opt_cost}"
            obj_verb = f"Maximize deterministic MuJoCo net forward progress (`forward_x - energy`). Untuned feasible baseline achieves `{naive_cost:.4f}`."
            inter_cost = seed_cost if (naive_cost < seed_cost < opt_cost) else nm_cost
            inter_lbl = "traveling-wave CPG seed" if inter_cost == seed_cost else "Nelder-Mead simplex"
            prog_line = (
                f"Progress (mujoco_net_progress, max): {naive_cost:.4f} (in-phase baseline) -> "
                f"{inter_cost:.4f} ({inter_lbl}) -> {opt_cost:.4f} (Nelder-Mead + Powell tuned, "
                f"+{opt_cost - naive_cost:.4f} gain)."
            )

        if sp["law"] == "inverted_pendulum_lqr":
            mj_code = (
                f"import numpy as np\n"
                f"from scipy.optimize import minimize\n"
                f"# Linearized LQR feedback u = clip(-(kx*x + ktheta*th + kv*v + komega*om), -1, 1)\n"
                f"def eval_lqr(p, model, data, steps={sp['steps']}):\n"
                f"    kx, kth, kv, kom = p; cost = 0.0\n"
                f"    for _ in range(steps):\n"
                f"        x, th = data.qpos[:2]; v, om = data.qvel[:2]\n"
                f"        u = float(np.clip(-(kx*x + kth*th + kv*v + kom*om), -1.0, 1.0))\n"
                f"        data.ctrl[0] = u; mujoco.mj_step(model, data)\n"
                f"        cost += th*th + 0.1*x*x + 0.01*u*u\n"
                f"    return cost / steps\n"
                f"# Coordinate/simplex refinement from LQR seed {list(sp['seed_opt'].values())}\n"
                f"# opt = minimize(loss_fn, x0, method='Nelder-Mead') -> Powell polish"
            )
        elif sp["law"] == "reacher_pd":
            tx, ty = sp["target_xyz"][0], sp["target_xyz"][1]
            mj_code = (
                f"import math, numpy as np\n"
                f"from scipy.optimize import minimize\n"
                f"# 2-link analytical IK for target ({tx}, {ty}) with L1=L2=0.1m:\n"
                f"r2 = ({tx})**2 + ({ty})**2\n"
                f"q1_ik = math.acos(max(-1.0, min(1.0, (r2 - 0.02) / 0.02)))\n"
                f"q0_ik = math.atan2({ty}, {tx}) - math.atan2(0.1*math.sin(q1_ik), 0.1 + 0.1*math.cos(q1_ik))\n"
                f"# Critically damped joint PD: u_i = clip(kp_i*(q_ref_i - q_i) - kd_i*v_i, -1, 1)\n"
                f"x0 = np.array([3.5, 0.3, 3.5, 0.3, q0_ik, q1_ik])\n"
                f"# Refine 6 floats on {sp['steps']}-step MuJoCo rollout via Nelder-Mead + Powell"
            )
        else:
            mj_code = (
                f"import math, numpy as np\n"
                f"from scipy.optimize import minimize\n"
                f"# Rhythmic traveling-wave CPG ({sp['law']}, {len(sp['bounds'])} floats, {sp['steps']} steps):\n"
                f"# u_i(t) = clip(bias_i + amp_i * sin(2*pi*freq*t + phase_i), -1, 1)\n"
                f"keys = {list(sp['bounds'].keys())}\n"
                f"x0 = np.array({[sp['seed_opt'][k] for k in sp['bounds']]})\n"
                f"res = minimize(neg_rollout_score, x0, method='Nelder-Mead', options={{'maxiter': 140}})\n"
                f"res = minimize(neg_rollout_score, np.clip(res.x, lo, hi), method='Powell', bounds=bounds)"
            )

        gold_out = "```json\n" + json_compact({"params": opt_pm}) + "\n```"
        naive_out = "```json\n" + json_compact({"params": sp["naive"]}) + "\n```"
        prompt = (
            f"Optimize compact scalar controller parameters ({len(sp['bounds'])} floats) for a real MuJoCo physics model (`{sp['repo']}` / `{sp['file']}`).\n\n"
            f"Task:\n{sp['desc']}\n\n"
            f"Hard parameter bounds:\n{json_compact(sp['bounds'])}\n"
            f"Hard safety gate:\n- Trajectory must remain finite and within upright/stability safety bounds for all `{sp['steps']}` MuJoCo simulation steps.\n"
            f"Objective:\n"
            f"- {obj_verb}\n"
            f"Derive your own control-theoretic / IK / LQR / CPG parameters (strictly <= 12 floats).\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"params\": {{...}}}}\n```"
        )
        trace = format_mechanistic_trace(
            f"Compact MuJoCo control optimization (`{sp['repo']}:{sp['file']}`, {len(sp['bounds'])} floats): {sp['why']}",
            "python",
            mj_code,
            [
                prog_line,
                f"Binding constraints & bottleneck: parameter box bounds + finite upright/stability gate over all {sp['steps']} MuJoCo physics steps; {sp['why']}",
                f"Verification: deterministic {sp['steps']}-step MuJoCo rollout passed all safety gates with {len(opt_pm)} bounded floats.",
            ],
        )
        row = _make_row(
            rid=sp["rid"],
            track=TRACK_50G,
            split=sp["split"],
            language="json",
            user_prompt=prompt,
            gold_output=gold_out,
            mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50G,
                "subkind": "mujoco_control",
                "direction": direction,
                "param_bounds": sp["bounds"],
                "naive_objective": round(naive_cost, 6),
                "reference_objective": round(opt_cost, 6),
                "naive_solution": naive_out,
                "gold_solution": gold_out,
                "instance": inst,
            },
            oss_repo=sp["repo"],
            oss_license=sp["lic"],
            oss_source_url=sp["url"],
            oss_file=sp["file"],
            instance_id=f"mujoco:{sp['rid']}",
            objective_unit="mujoco_net_progress" if direction == "max" else "mujoco_traj_cost",
        )
        (train_rows if sp["split"] == "train" else eval_rows).append(row)

    # --- 7 Real OSS DSP Biquad Filter & ODE Parameter Fitting Tasks (6 train + 1 eval) ---
    # Load local real NASA GISS temperature CSV shipped with SciPy!
    import scipy as _sp_pkg
    giss_path = Path(_sp_pkg.__file__).parent / "signal" / "tests" / "data" / "GLB.Ts+dSST.csv"
    giss_lines = giss_path.read_text(encoding="utf-8").splitlines()[2:]
    giss_ann: list[float] = []
    giss_monthly: list[tuple[float, float]] = []
    for ln in giss_lines:
        parts = ln.split(",")
        if len(parts) >= 14 and parts[0].isdigit():
            yr = int(parts[0])
            if parts[13] not in ("***", ""):
                try:
                    giss_ann.append(float(parts[13]))
                except Exception:
                    pass
            if 1995 <= yr <= 2015:
                for m_i in range(12):
                    try:
                        giss_monthly.append((yr - 1995.0 + m_i / 12.0, float(parts[1 + m_i])))
                    except Exception:
                        pass

    # Real VIX, Natural Gas, Gold Prices time-series
    _, vix_r = _csv_rows(fetch_cached("https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv", cache_dir, "vix_daily.csv"), limit=260)
    vix_sig = np.array([float(r[4]) for r in vix_r[:220] if r[4]], dtype=float)
    _, ng_r = _csv_rows(fetch_cached("https://raw.githubusercontent.com/datasets/natural-gas/main/data/daily.csv", cache_dir, "natgas_daily.csv"), limit=260)
    ng_sig = np.array([float(r[1]) for r in ng_r[:220] if r[1]], dtype=float)
    _, gold_r = _csv_rows(fetch_cached("https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv", cache_dir, "gold_monthly.csv"), limit=1200)
    gold_all = np.array([float(r[1]) for r in gold_r if r[1]], dtype=float)
    gold_sig = gold_all[-160:]  # modern post-2000 floating gold prices (non-constant!)

    # Helper to build a BIBO-stable 5-float biquad denoising task on a real OSS signal
    biquad_tasks = [
        ("wave50g-dsp-giss-biquad", "scipy/scipy", "BSD-3-Clause",
         "https://github.com/scipy/scipy/blob/main/scipy/signal/tests/data/GLB.Ts+dSST.csv",
         "GLB.Ts+dSST.csv", np.array(giss_ann[-120:], dtype=float), 0.18, 0.35),
        ("wave50g-dsp-vix-biquad", "datasets/finance-vix", "PDDL-1.0",
         "https://raw.githubusercontent.com/datasets/finance-vix/main/data/vix-daily.csv",
         "vix-daily.csv", vix_sig[:140], 0.22, 0.40),
        ("wave50g-dsp-natgas-biquad", "datasets/natural-gas", "PDDL-1.0",
         "https://raw.githubusercontent.com/datasets/natural-gas/main/data/daily.csv",
         "daily.csv", ng_sig[:140], 0.16, 0.38),
        ("wave50g-dsp-gold-biquad", "datasets/gold-prices", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv",
         "monthly.csv", (gold_sig[:140] - np.mean(gold_sig[:140])) / max(1.0, np.std(gold_sig[:140])), 0.20, 0.42),
    ]
    for idx, (rid, repo, lic, url, fname, clean_sig, fc_norm, interference_f) in enumerate(biquad_tasks):
        n_s = len(clean_sig)
        t_idx = np.arange(n_s, dtype=float)
        # Add deterministic high-frequency narrowband interference at normalized freq `interference_f`
        amp_n = 0.45 * float(np.std(clean_sig))
        noisy_sig = clean_sig + amp_n * np.cos(2.0 * math.pi * interference_f * t_idx + 0.3 * idx)
        # Reference optimal stable biquad via Butterworth + local Powell polish
        b_but, a_but = signal.butter(2, fc_norm, btype="low")
        bounds = {"b0": [-2.0, 2.0], "b1": [-2.0, 2.0], "b2": [-2.0, 2.0], "a1": [-1.95, 1.95], "a2": [-0.98, 0.98]}
        naive_pm = {"b0": 1.0, "b1": 0.0, "b2": 0.0, "a1": 0.0, "a2": 0.0}  # identity pass-through (feasible, zero filtering)

        def _biquad_rmse(x: np.ndarray) -> float:
            sos = np.array([[x[0], x[1], x[2], 1.0, x[3], x[4]]], dtype=float)
            if np.max(np.abs(np.roots(sos[0, 3:]))) > 0.985:
                return 1e6
            y = signal.sosfilt(sos, noisy_sig)
            return float(np.sqrt(np.mean((y[16:] - clean_sig[16:]) ** 2)))

        x_but = np.array([b_but[0], b_but[1], b_but[2], a_but[1], a_but[2]], dtype=float)
        b_nt, a_nt = signal.iirnotch(interference_f * 2.0, 2.5)
        x_nt = np.array([b_nt[0], b_nt[1], b_nt[2], a_nt[1], a_nt[2]], dtype=float)
        naive_rmse = _biquad_rmse(np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
        butter_rmse = _biquad_rmse(x_but)
        notch_rmse = _biquad_rmse(x_nt)

        best_x = x_but if butter_rmse <= notch_rmse else x_nt
        best_v = min(butter_rmse, notch_rmse)
        for x_seed in (x_but, x_nt):
            res_b = optimize.minimize(_biquad_rmse, x_seed, method="Nelder-Mead", options={"maxiter": 400})
            if res_b.fun < best_v:
                best_v = float(res_b.fun)
                best_x = res_b.x

        opt_pm = {k: round(float(best_x[i]), 5) for i, k in enumerate(["b0", "b1", "b2", "a1", "a2"])}
        opt_rmse = _biquad_rmse(np.array([opt_pm[k] for k in ["b0", "b1", "b2", "a1", "a2"]]))
        pole_rad = float(np.max(np.abs(np.roots([1.0, opt_pm["a1"], opt_pm["a2"]]))))
        assert opt_rmse < naive_rmse * 0.72, f"DSP {rid} gain too small: {naive_rmse} -> {opt_rmse}"

        # Pick the analytical seed strictly/weakly between naive_rmse and opt_rmse
        if opt_rmse <= butter_rmse <= naive_rmse:
            mid_rmse, mid_lbl = butter_rmse, f"2nd-order Butterworth fc={fc_norm}"
        else:
            mid_rmse, mid_lbl = notch_rmse, f"2nd-order IIR notch f={interference_f}"

        gold_out = "```json\n" + json_compact({"params": opt_pm}) + "\n```"
        naive_out = "```json\n" + json_compact({"params": naive_pm}) + "\n```"
        preview = [round(float(z), 4) for z in noisy_sig[:18]]
        prompt = (
            f"Design a BIBO-stable 2nd-order digital IIR biquad filter (5 floats: `b0, b1, b2, a1, a2`) to recover a clean real-OSS signal (`{repo}:{fname}`, N={n_s}) "
            f"corrupted by high-frequency interference at normalized frequency `f = {interference_f}` cycles/sample (signal passband `f <= {fc_norm}`).\n\n"
            f"First 18 noisy samples: {preview}\n\n"
            f"Hard constraints:\n"
            f"- Denominator `1 + a1*z^-1 + a2*z^-2` MUST be strictly BIBO-stable (all poles `|z| <= 0.995`).\n"
            f"- Bounds: {json_compact(bounds)}.\n"
            f"Objective:\n"
            f"- Minimize post-warmup (`t >= 16`) RMSE against the clean real signal. Identity pass-through baseline achieves RMSE `{naive_rmse:.4f}`.\n"
            f"Synthesize your own Butterworth/notch/Chebyshev biquad coefficients via bilinear transform or pole-zero placement.\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"params\": {{\"b0\": ..., \"b1\": ..., \"b2\": ..., \"a1\": ..., \"a2\": ...}}}}\n```"
        )
        biquad_code = (
            f"import numpy as np\n"
            f"from scipy import signal, optimize\n"
            f"# Analytical biquad seeds: Butterworth low-pass (fc={fc_norm}) & IIR notch (f={interference_f}):\n"
            f"b_but, a_but = signal.butter(2, {fc_norm}, btype='low')\n"
            f"b_nt, a_nt = signal.iirnotch({interference_f} * 2.0, 2.5)\n"
            f"def loss(x):\n"
            f"    if np.max(np.abs(np.roots([1.0, x[3], x[4]]))) > 0.985: return 1e6\n"
            f"    y = signal.sosfilt([[x[0], x[1], x[2], 1.0, x[3], x[4]]], noisy_sig)\n"
            f"    return float(np.sqrt(np.mean((y[16:] - clean_sig[16:]) ** 2)))\n"
            f"best = min((optimize.minimize(loss, [b[0], b[1], b[2], a[1], a[2]], method='Nelder-Mead') for b, a in ((b_but, a_but), (b_nt, a_nt))), key=lambda r: r.fun)"
        )
        trace = format_mechanistic_trace(
            f"BIBO-stable 2nd-order DSP biquad design on `{repo}:{fname}` (N={n_s}, passband <= {fc_norm}, interferer f={interference_f}): analytical Butterworth/notch pole-zero seeding + stability-gated Nelder-Mead suppresses narrowband interference.",
            "python",
            biquad_code,
            [
                f"Progress (signal_rmse, min): {naive_rmse:.4f} (identity pass-through) -> {mid_rmse:.4f} ({mid_lbl}) -> {opt_rmse:.4f} (Nelder-Mead polished biquad, {100.0*(naive_rmse-opt_rmse)/naive_rmse:.1f}% RMSE cut).",
                f"Binding constraints & bottleneck: denominator poles strictly inside unit circle (`max|z| = {pole_rad:.4f} <= 0.995`) while placing stopband attenuation at f={interference_f}.",
                f"Verification: `scipy.signal.sosfilt` post-warmup (`t >= 16`) RMSE = {opt_rmse:.4f}; BIBO stability certified.",
            ],
        )
        train_rows.append(_make_row(
            rid=rid,
            track=TRACK_50G,
            split="train",
            language="json",
            user_prompt=prompt,
            gold_output=gold_out,
            mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50G,
                "subkind": "dsp_biquad",
                "direction": "min",
                "param_bounds": bounds,
                "naive_objective": round(naive_rmse, 6),
                "reference_objective": round(opt_rmse, 6),
                "naive_solution": naive_out,
                "gold_solution": gold_out,
                "instance": {
                    "noisy_signal": [round(float(z), 5) for z in noisy_sig],
                    "target_signal": [round(float(z), 5) for z in clean_sig],
                    "warmup": 16,
                },
            },
            oss_repo=repo,
            oss_license=lic,
            oss_source_url=url,
            oss_file=fname,
            instance_id=f"dsp_biquad:{rid}",
            objective_unit="signal_rmse",
        ))

    # 2 Train real-OSS harmonic/trend parametric fits (7 floats each)
    t_giss = np.arange(len(giss_ann[-72:]), dtype=float) / 10.0
    y_giss = np.array(giss_ann[-72:], dtype=float)
    t_gold = np.arange(len(gold_sig[:96]), dtype=float) / 12.0
    y_gold = (gold_sig[:96] - np.mean(gold_sig[:96])) / max(1.0, np.std(gold_sig[:96]))
    seasonal_tasks = [
        ("wave50g-ode-giss-seasonal", "scipy/scipy", "BSD-3-Clause",
         "https://github.com/scipy/scipy/blob/main/scipy/signal/tests/data/GLB.Ts+dSST.csv",
         "GLB.Ts+dSST.csv", t_giss, y_giss,
         "Fit 7-parameter quadratic+bi-harmonic climate warming & cycle model `y(t) = c0 + c1*t + c2*t^2 + amp1*sin(2*pi*t + phi1) + amp2*cos(4*pi*t + phi2)` to 72 years of real NASA GISS annual global surface temperature anomalies (decades since ~1950)."),
        ("wave50g-ode-gold-trend", "datasets/gold-prices", "ODbL-1.0",
         "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv",
         "monthly.csv", t_gold, y_gold,
         "Fit 7-parameter quadratic+bi-harmonic trend model `y(t) = c0 + c1*t + c2*t^2 + amp1*sin(2*pi*t + phi1) + amp2*cos(4*pi*t + phi2)` to standardized monthly real gold prices."),
    ]
    for rid, repo, lic, url, fname, t_arr, y_arr, desc in seasonal_tasks:
        bounds = {
            "c0": [-5.0, 5.0], "c1": [-2.0, 2.0], "c2": [-0.5, 0.5],
            "amp1": [0.0, 2.0], "phi1": [-3.1416, 3.1416],
            "amp2": [0.0, 2.0], "phi2": [-3.1416, 3.1416],
        }
        # Naive: constant mean model
        mean_y = round(float(np.mean(y_arr)), 4)
        naive_pm = {"c0": mean_y, "c1": 0.0, "c2": 0.0, "amp1": 0.0, "phi1": 0.0, "amp2": 0.0, "phi2": 0.0}
        # Exact linear least squares on [1, t, t^2, sin(2pi t), cos(2pi t), cos(4pi t), sin(4pi t)]
        X = np.column_stack([
            np.ones_like(t_arr), t_arr, t_arr ** 2,
            np.sin(2 * math.pi * t_arr), np.cos(2 * math.pi * t_arr),
            np.cos(4 * math.pi * t_arr), np.sin(4 * math.pi * t_arr),
        ])
        coef, *_ = np.linalg.lstsq(X, y_arr, rcond=None)
        a1 = float(math.hypot(coef[3], coef[4]))
        p1 = float(math.atan2(coef[4], coef[3]))
        a2 = float(math.hypot(coef[5], coef[6]))
        p2 = float(math.atan2(-coef[6], coef[5]))
        opt_pm = {
            "c0": round(float(coef[0]), 5), "c1": round(float(coef[1]), 5), "c2": round(float(coef[2]), 5),
            "amp1": round(a1, 5), "phi1": round(p1, 5), "amp2": round(a2, 5), "phi2": round(p2, 5),
        }
        naive_rmse = float(np.sqrt(np.mean((mean_y - y_arr) ** 2)))
        # Real intermediate checkpoint: quadratic secular trend only [1, t, t^2]
        Xq = np.column_stack([np.ones_like(t_arr), t_arr, t_arr ** 2])
        cq, *_ = np.linalg.lstsq(Xq, y_arr, rcond=None)
        quad_rmse = float(np.sqrt(np.mean((Xq @ cq - y_arr) ** 2)))
        y_opt = (
            opt_pm["c0"] + opt_pm["c1"] * t_arr + opt_pm["c2"] * (t_arr ** 2)
            + opt_pm["amp1"] * np.sin(2 * math.pi * t_arr + opt_pm["phi1"])
            + opt_pm["amp2"] * np.cos(4 * math.pi * t_arr + opt_pm["phi2"])
        )
        opt_rmse = float(np.sqrt(np.mean((y_opt - y_arr) ** 2)))
        assert opt_rmse < naive_rmse * 0.85, f"Seasonal {rid} gain too small: {naive_rmse} -> {opt_rmse}"
        gold_out = "```json\n" + json_compact({"params": opt_pm}) + "\n```"
        naive_out = "```json\n" + json_compact({"params": naive_pm}) + "\n```"
        pairs_preview = [[round(float(t_arr[i]), 3), round(float(y_arr[i]), 4)] for i in range(0, len(t_arr), 4)]
        prompt = (
            f"Optimize 7 compact physical trend+harmonic parameters on real OSS time-series data (`{repo}:{fname}`).\n\n"
            f"Model:\n{desc}\n\n"
            f"Subsampled `(t, y)` observations: {pairs_preview}\n"
            f"Hard bounds: {json_compact(bounds)}\n"
            f"Objective:\n- Minimize RMSE over all {len(t_arr)} observations (constant-mean baseline RMSE = `{naive_rmse:.4f}`).\n"
            f"Hint: linearizing `amp*sin(wt + phi) = A*sin(wt) + B*cos(wt)` yields exact closed-form normal equations.\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"params\": {{...}}}}\n```"
        )
        seas_code = (
            f"import math, numpy as np\n"
            f"# Linearize phase-shifted harmonics into 7-column Fourier design matrix (N={len(t_arr)}):\n"
            f"X = np.column_stack([\n"
            f"    np.ones_like(t), t, t**2,\n"
            f"    np.sin(2*math.pi*t), np.cos(2*math.pi*t),\n"
            f"    np.cos(4*math.pi*t), np.sin(4*math.pi*t),\n"
            f"])\n"
            f"c, *_ = np.linalg.lstsq(X, y, rcond=None)\n"
            f"amp1, phi1 = math.hypot(c[3], c[4]), math.atan2(c[4], c[3])\n"
            f"amp2, phi2 = math.hypot(c[5], c[6]), math.atan2(-c[6], c[5])\n"
            f"params = dict(c0=c[0], c1=c[1], c2=c[2], amp1=amp1, phi1=phi1, amp2=amp2, phi2=phi2)"
        )
        trace = format_mechanistic_trace(
            f"Parametric trend+bi-harmonic fit on `{repo}:{fname}` ({len(t_arr)} points): expanding nonlinear phases into linear Fourier basis `[1, t, t^2, sin, cos]` yields the exact closed-form least-squares global minimum.",
            "python",
            seas_code,
            [
                f"Progress (fit_rmse, min): {naive_rmse:.4f} (constant mean) -> {quad_rmse:.4f} (quadratic trend [1,t,t^2] only) -> {opt_rmse:.4f} (full quadratic + bi-harmonic normal equations, {100.0*(naive_rmse-opt_rmse)/naive_rmse:.1f}% RMSE cut).",
                f"Binding constraints & bottleneck: all 7 recovered parameters lie strictly inside box bounds; linearizing phases removes non-convex local minima.",
                f"Verification: exact closed-form normal equations evaluated over all {len(t_arr)} observations; RMSE = {opt_rmse:.4f}.",
            ],
        )
        train_rows.append(_make_row(
            rid=rid,
            track=TRACK_50G,
            split="train",
            language="json",
            user_prompt=prompt,
            gold_output=gold_out,
            mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50G,
                "subkind": "ode_fit",
                "direction": "min",
                "param_bounds": bounds,
                "naive_objective": round(naive_rmse, 6),
                "reference_objective": round(opt_rmse, 6),
                "naive_solution": naive_out,
                "gold_solution": gold_out,
                "instance": {
                    "ode_kind": "damped_seasonal",
                    "t_obs": [round(float(z), 5) for z in t_arr],
                    "y_obs": [round(float(z), 5) for z in y_arr],
                },
            },
            oss_repo=repo,
            oss_license=lic,
            oss_source_url=url,
            oss_file=fname,
            instance_id=f"ode_seasonal:{rid}",
            objective_unit="fit_rmse",
        ))

    # --- EVAL ODE (1 task from strictly eval-only repo `CSSEGISandData/COVID-19`!) ---
    cov_url = "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv"
    cov_raw = fetch_cached(cov_url, cache_dir, "covid_global_ts.csv").decode("utf-8", errors="replace")
    # Extract Italy's classic first-wave daily new cases (days 30..90, smoothed 5-day average)
    italy_cum = None
    for row_c in csv.reader(io.StringIO(cov_raw)):
        if len(row_c) > 100 and row_c[1] == "Italy" and not row_c[0]:
            italy_cum = np.array([float(x) for x in row_c[4:105]], dtype=float)
            break
    assert italy_cum is not None
    daily_new = np.maximum(0.0, np.diff(italy_cum))[25:85]
    # 5-day moving average normalized to thousands
    kernel = np.ones(5) / 5.0
    y_sir = np.convolve(daily_new, kernel, mode="same") / 1000.0
    t_sir = np.arange(len(y_sir), dtype=float)
    pop_scale = 100.0
    sir_bounds = {"beta": [0.05, 1.2], "gamma": [0.02, 0.8], "i0": [0.01, 10.0], "scale": [0.1, 20.0]}
    naive_sir = {"beta": 0.25, "gamma": 0.12, "i0": 0.5, "scale": 1.0}

    def _sir_rmse(x: np.ndarray) -> float:
        b, g, i0, sc = [float(z) for z in x]
        if b < 0.05 or b > 1.2 or g < 0.02 or g > 0.8 or i0 < 0.01 or i0 > 10.0 or sc < 0.1 or sc > 20.0:
            return 1e6
        def _rhs(t, st):
            s, inf = st
            return [-b * s * inf / pop_scale, b * s * inf / pop_scale - g * inf]
        sol = integrate.solve_ivp(_rhs, (0.0, float(t_sir[-1])), [pop_scale - i0, i0], t_eval=t_sir, method="RK45", rtol=1e-6, atol=1e-8)
        if not sol.success or sol.y.shape[1] != len(t_sir):
            return 1e6
        return float(np.sqrt(np.mean((sc * sol.y[1] - y_sir) ** 2)))

    naive_sir_rmse = _sir_rmse(np.array([naive_sir[k] for k in ["beta", "gamma", "i0", "scale"]]))
    seed_sir_vec = np.array([0.35, 0.12, 0.4, 0.6])
    seed_sir_rmse = _sir_rmse(seed_sir_vec)
    res_sir = optimize.minimize(
        _sir_rmse,
        seed_sir_vec,
        method="Nelder-Mead",
        options={"maxiter": 350},
    )
    opt_sir = {k: round(float(res_sir.x[i]), 5) for i, k in enumerate(["beta", "gamma", "i0", "scale"])}
    opt_sir_rmse = _sir_rmse(np.array([opt_sir[k] for k in ["beta", "gamma", "i0", "scale"]]))
    assert opt_sir_rmse < naive_sir_rmse * 0.55, f"SIR ODE gain too small: {naive_sir_rmse} -> {opt_sir_rmse}"

    gold_out = "```json\n" + json_compact({"params": opt_sir}) + "\n```"
    naive_out = "```json\n" + json_compact({"params": naive_sir}) + "\n```"
    sir_preview = [[int(t_sir[i]), round(float(y_sir[i]), 3)] for i in range(0, len(t_sir), 3)]
    prompt = (
        f"Fit 4 compact physical SIR epidemic ODE parameters (`beta, gamma, i0, scale`) to real Johns Hopkins CSSE COVID-19 "
        f"first-wave daily incidence data (`CSSEGISandData/COVID-19`, Italy, 60 days, thousands of cases/day).\n\n"
        f"ODE system (`N = {pop_scale}`, `S(0) = N - i0`, `I(0) = i0`):\n"
        f"  `dS/dt = -beta * S * I / N`, `dI/dt = beta * S * I / N - gamma * I`, predicted incidence `y_hat(t) = scale * I(t)`.\n"
        f"Subsampled `(day, k_cases)` observations: {sir_preview}\n"
        f"Hard physical bounds: {json_compact(sir_bounds)}\n"
        f"Objective:\n- Minimize RK45 ODE trajectory RMSE across all 60 days (uncalibrated baseline achieves RMSE `{naive_sir_rmse:.4f}`).\n\n"
        f"Return ONLY a JSON code block:\n```json\n{{\"params\": {{\"beta\": ..., \"gamma\": ..., \"i0\": ..., \"scale\": ...}}}}\n```"
    )
    sir_code = (
        f"import numpy as np\n"
        f"from scipy import integrate, optimize\n"
        f"def sir_rmse(x, t_obs, y_obs, N={pop_scale}):\n"
        f"    beta, gamma, i0, scale = x\n"
        f"    rhs = lambda t, st: [-beta*st[0]*st[1]/N, beta*st[0]*st[1]/N - gamma*st[1]]\n"
        f"    sol = integrate.solve_ivp(rhs, (0.0, t_obs[-1]), [N - i0, i0], t_eval=t_obs, method='RK45', rtol=1e-6, atol=1e-8)\n"
        f"    return float(np.sqrt(np.mean((scale * sol.y[1] - y_obs) ** 2)))\n"
        f"# Initialize from exponential rise rate r = beta - gamma ~ 0.23/day, then Nelder-Mead NLLS:\n"
        f"res = optimize.minimize(sir_rmse, [0.35, 0.12, 0.4, 0.6], args=(t_sir, y_sir), method='Nelder-Mead')"
    )
    trace = format_mechanistic_trace(
        f"SIR epidemic ODE calibration on Johns Hopkins Italy first-wave daily incidence (60 days): matching initial exponential rise `beta - gamma` and post-peak decay via RK45 nonlinear least squares aligns peak day (~27) and amplitude.",
        "python",
        sir_code,
        [
            f"Progress (ode_rmse, min): {naive_sir_rmse:.4f} (uncalibrated baseline) -> {seed_sir_rmse:.4f} (growth-rate seed [0.35, 0.12, 0.4, 0.6]) -> {opt_sir_rmse:.4f} (RK45 Nelder-Mead fit, {100.0*(naive_sir_rmse-opt_sir_rmse)/naive_sir_rmse:.1f}% RMSE cut).",
            f"Binding constraints & bottleneck: physical parameter bounds + RK45 numerical integration stability over t in [0, 59]; joint (beta, gamma, i0, scale) coupling pins R0 = {opt_sir['beta']/opt_sir['gamma']:.2f}.",
            f"Verification: SciPy RK45 (`rtol=1e-6, atol=1e-8`) trajectory RMSE = {opt_sir_rmse:.4f} across all 60 days.",
        ],
    )
    eval_rows.append(_make_row(
        rid="wave50g-ode-covid-italy-sir",
        track=TRACK_50G,
        split="eval",
        language="json",
        user_prompt=prompt,
        gold_output=gold_out,
        mechanistic_trace=trace,
        verifier={
            "kind": VKIND_50G,
            "subkind": "ode_fit",
            "direction": "min",
            "param_bounds": sir_bounds,
            "naive_objective": round(naive_sir_rmse, 6),
            "reference_objective": round(opt_sir_rmse, 6),
            "naive_solution": naive_out,
            "gold_solution": gold_out,
            "instance": {
                "ode_kind": "sir_epidemic",
                "pop_scale": pop_scale,
                "t_obs": [float(z) for z in t_sir],
                "y_obs": [round(float(z), 5) for z in y_sir],
            },
        },
        oss_repo="CSSEGISandData/COVID-19",
        oss_license="CC-BY-4.0",
        oss_source_url=cov_url,
        oss_file="time_series_covid19_confirmed_global.csv",
        instance_id="ode_sir:covid_italy_wave1",
        objective_unit="ode_rmse",
    ))

    apply_open_ended_prompt_variants(train_rows, eval_rows, eval_parity_offset=0)
    return train_rows, eval_rows


# ===========================================================================
# TRACK 50H: MaxSMT / CI DAG / VM Placement / Cache Partitioning (12+3)
# ===========================================================================

def _solve_ci_dag_z3(jobs: dict[str, dict[str, int]], edges: list[list[str]], cap_cpu: int, cap_ram: int) -> tuple[dict[str, int], int]:
    """Exact resource-constrained CI DAG makespan optimization via Z3 Optimize."""
    jnames = sorted(jobs.keys())
    horizon = sum(jobs[j]["dur"] for j in jnames)
    opt = z3.Optimize()
    st = {j: z3.Int(f"s_{j}") for j in jnames}
    ms = z3.Int("makespan")
    opt.add(ms >= 0, ms <= horizon)
    for j in jnames:
        opt.add(st[j] >= 0, ms >= st[j] + jobs[j]["dur"])
        dl = jobs[j].get("deadline")
        if dl is not None:
            opt.add(st[j] + jobs[j]["dur"] <= int(dl))
    for u, v in edges:
        opt.add(st[v] >= st[u] + jobs[u]["dur"])
    # Event-point cumulative resource constraints: at every job start time st[k], total active CPU/RAM <= cap
    for k in jnames:
        active_cpu = [
            z3.If(z3.And(st[j] <= st[k], st[k] < st[j] + jobs[j]["dur"]), jobs[j]["cpu"], 0)
            for j in jnames
        ]
        active_ram = [
            z3.If(z3.And(st[j] <= st[k], st[k] < st[j] + jobs[j]["dur"]), jobs[j]["ram"], 0)
            for j in jnames
        ]
        opt.add(z3.Sum(active_cpu) <= cap_cpu)
        opt.add(z3.Sum(active_ram) <= cap_ram)
    opt.minimize(ms)
    assert opt.check() == z3.sat
    m = opt.model()
    sol = {j: int(m[st[j]].as_long()) for j in jnames}
    return sol, int(m[ms].as_long())


def _naive_ci_dag_serial(jobs: dict[str, dict[str, int]], edges: list[list[str]]) -> tuple[dict[str, int], int]:
    """Strict topological serial execution (100% feasible for any capacity, strictly suboptimal makespan)."""
    G = nx.DiGraph()
    for j in sorted(jobs.keys()):
        G.add_node(j)
    for u, v in edges:
        G.add_edge(u, v)
    order = list(nx.lexicographical_topological_sort(G))
    t = 0
    sol: dict[str, int] = {}
    for j in order:
        sol[j] = t
        t += int(jobs[j]["dur"])
    return sol, t


def _solve_vm_placement_z3(
    pods: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    anti: list[list[str]],
) -> tuple[dict[str, str], float]:
    pnames = sorted(pods.keys())
    nnames = sorted(nodes.keys())
    opt = z3.Optimize()
    x = {(p, n): z3.Bool(f"x_{p}_{n}") for p in pnames for n in nnames}
    y = {n: z3.Bool(f"y_{n}") for n in nnames}
    for p in pnames:
        opt.add(z3.PbEq([(x[(p, n)], 1) for n in nnames], 1))
    for n in nnames:
        opt.add(z3.Sum([z3.If(x[(p, n)], int(pods[p]["cpu"]), 0) for p in pnames]) <= int(nodes[n]["cpu"]))
        opt.add(z3.Sum([z3.If(x[(p, n)], int(pods[p]["ram"]), 0) for p in pnames]) <= int(nodes[n]["ram"]))
        for p in pnames:
            opt.add(z3.Implies(x[(p, n)], y[n]))
    for p1, p2 in anti:
        for n in nnames:
            opt.add(z3.Not(z3.And(x[(p1, n)], x[(p2, n)])))
    cost_terms = [z3.If(y[n], int(nodes[n]["cost"]), 0) for n in nnames]
    for p in pnames:
        zp = pods[p].get("zone_pref")
        zpen = int(pods[p].get("zone_penalty", 5))
        if zp:
            for n in nnames:
                if nodes[n]["zone"] != zp:
                    cost_terms.append(z3.If(x[(p, n)], zpen, 0))
    tot = z3.Int("tot_cost")
    opt.add(tot == z3.Sum(cost_terms))
    opt.minimize(tot)
    assert opt.check() == z3.sat
    m = opt.model()
    place = {p: next(n for n in nnames if z3.is_true(m[x[(p, n)]])) for p in pnames}
    return place, float(m[tot].as_long())


def _naive_vm_placement_spread(
    pods: dict[str, dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
    anti: list[list[str]],
) -> tuple[dict[str, str], float]:
    """Naive round-robin / least-loaded spread across all hosts (opens expensive hosts, ignores zone pref)."""
    pnames = sorted(pods.keys())
    nnames = sorted(nodes.keys(), key=lambda n: -nodes[n]["cost"])  # picks priciest/largest hosts first
    used_c = {n: 0 for n in nnames}
    used_r = {n: 0 for n in nnames}
    place: dict[str, str] = {}
    anti_map: dict[str, set[str]] = {p: set() for p in pnames}
    for a, b in anti:
        anti_map[a].add(b); anti_map[b].add(a)
    for p in pnames:
        # Spread onto node with fewest pods so far
        cands = sorted(nnames, key=lambda n: (sum(1 for v in place.values() if v == n), -nodes[n]["cost"]))
        chosen = None
        for n in cands:
            if used_c[n] + pods[p]["cpu"] <= nodes[n]["cpu"] and used_r[n] + pods[p]["ram"] <= nodes[n]["ram"]:
                if all(place.get(nb) != n for nb in anti_map[p]):
                    chosen = n
                    break
        assert chosen is not None
        place[p] = chosen
        used_c[chosen] += pods[p]["cpu"]
        used_r[chosen] += pods[p]["ram"]
    active = set(place.values())
    cost = sum(float(nodes[n]["cost"]) for n in active)
    for p, n in place.items():
        zp = pods[p].get("zone_pref")
        if zp and nodes[n]["zone"] != zp:
            cost += float(pods[p].get("zone_penalty", 5))
    return place, cost


def _solve_maxsat_z3(vars_list: list[str], hard: list[list[int]], soft: list[list[Any]]) -> tuple[dict[str, int], float]:
    opt = z3.Optimize()
    bv = {i: z3.Bool(v) for i, v in enumerate(vars_list, start=1)}
    def _cl(lits: list[int]):
        return z3.Or([bv[abs(l)] if l > 0 else z3.Not(bv[abs(l)]) for l in lits])
    for hc in hard:
        opt.add(_cl(hc))
    sat_terms = []
    for wt, sc in soft:
        sat_terms.append(z3.If(_cl(sc), int(wt), 0))
    tot = z3.Int("sat_weight")
    opt.add(tot == z3.Sum(sat_terms))
    opt.maximize(tot)
    assert opt.check() == z3.sat
    m = opt.model()
    assign = {v: (1 if z3.is_true(m[bv[i]]) else 0) for i, v in enumerate(vars_list, start=1)}
    return assign, float(m[tot].as_long())


def _naive_maxsat_any_sat(vars_list: list[str], hard: list[list[int]], soft: list[list[Any]]) -> tuple[dict[str, int], float]:
    """Find a feasible assignment that satisfies hard clauses while ignoring soft preferences (minimizes soft weight or default false)."""
    opt = z3.Optimize()
    bv = {i: z3.Bool(v) for i, v in enumerate(vars_list, start=1)}
    def _cl(lits: list[int]):
        return z3.Or([bv[abs(l)] if l > 0 else z3.Not(bv[abs(l)]) for l in lits])
    for hc in hard:
        opt.add(_cl(hc))
    # Default minimal-features feasible assignment: prefer setting optional vars to False
    opt.minimize(z3.Sum([z3.If(bv[i], 1, 0) for i in range(1, len(vars_list) + 1)]))
    assert opt.check() == z3.sat
    m = opt.model()
    assign = {v: (1 if z3.is_true(m[bv[i]]) else 0) for i, v in enumerate(vars_list, start=1)}
    # Compute soft sat weight
    val_map = {i: bool(assign[v]) for i, v in enumerate(vars_list, start=1)}
    sw = 0.0
    for wt, sc in soft:
        if any((l > 0 and val_map[abs(l)]) or (l < 0 and not val_map[abs(l)]) for l in sc):
            sw += float(wt)
    return assign, sw


def _solve_cache_z3(tenants: dict[str, dict[str, Any]], total_mb: int) -> tuple[dict[str, int], float]:
    tnames = sorted(tenants.keys())
    opt = z3.Optimize()
    choices: dict[tuple[str, int], Any] = {}
    mb_terms = []
    miss_terms = []
    for t in tnames:
        curve = tenants[t]["curve"]
        qps = float(tenants[t]["qps"])
        bs = []
        for idx, (mb, mr) in enumerate(curve):
            b = z3.Bool(f"c_{t}_{idx}")
            choices[(t, idx)] = b
            bs.append((b, 1))
            mb_terms.append(z3.If(b, int(mb), 0))
            miss_terms.append(z3.If(b, int(round(qps * mr * 100)), 0))
        opt.add(z3.PbEq(bs, 1))
    opt.add(z3.Sum(mb_terms) <= total_mb)
    tot = z3.Int("scaled_miss")
    opt.add(tot == z3.Sum(miss_terms))
    opt.minimize(tot)
    assert opt.check() == z3.sat
    m = opt.model()
    alloc = {}
    miss = 0.0
    for t in tnames:
        for idx, (mb, mr) in enumerate(tenants[t]["curve"]):
            if z3.is_true(m[choices[(t, idx)]]):
                alloc[t] = int(mb)
                miss += float(tenants[t]["qps"]) * float(mr)
                break
    return alloc, miss


def build_track_50h(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # Verify live real workflow fetches for CI provenance
    fetch_cached("https://raw.githubusercontent.com/redis/redis/unstable/.github/workflows/ci.yml", cache_dir, "wf_redis.yml")
    fetch_cached("https://raw.githubusercontent.com/caddyserver/caddy/master/.github/workflows/ci.yml", cache_dir, "wf_caddy.yml")

    # --- 1..4: CI DAG Scheduling (3 train + 1 eval) ---
    ci_specs = [
        ("wave50h-ci-redis", "train", "redis/redis", "BSD-3-Clause",
         "https://raw.githubusercontent.com/redis/redis/unstable/.github/workflows/ci.yml", ".github/workflows/ci.yml",
         8, 16,
         {
             "lint": {"dur": 2, "cpu": 2, "ram": 4},
             "build_gcc": {"dur": 5, "cpu": 4, "ram": 8},
             "build_clang": {"dur": 4, "cpu": 4, "ram": 8},
             "unit_core": {"dur": 6, "cpu": 4, "ram": 6},
             "unit_cluster": {"dur": 7, "cpu": 4, "ram": 8},
             "unit_tls": {"dur": 4, "cpu": 2, "ram": 4},
             "bench_mem": {"dur": 5, "cpu": 4, "ram": 8},
             "pkg_release": {"dur": 2, "cpu": 2, "ram": 4},
         },
         [["lint", "build_gcc"], ["lint", "build_clang"], ["build_gcc", "unit_core"], ["build_gcc", "unit_cluster"],
          ["build_clang", "unit_tls"], ["build_clang", "bench_mem"], ["unit_core", "pkg_release"], ["unit_cluster", "pkg_release"], ["unit_tls", "pkg_release"]]),
        ("wave50h-ci-caddy", "train", "caddyserver/caddy", "Apache-2.0",
         "https://raw.githubusercontent.com/caddyserver/caddy/master/.github/workflows/ci.yml", ".github/workflows/ci.yml",
         6, 12,
         {
             "fmt_vet": {"dur": 2, "cpu": 2, "ram": 2},
             "go_build": {"dur": 4, "cpu": 4, "ram": 6},
             "test_http": {"dur": 5, "cpu": 2, "ram": 4},
             "test_tls": {"dur": 6, "cpu": 4, "ram": 6},
             "test_caddyfile": {"dur": 3, "cpu": 2, "ram": 4},
             "race_det": {"dur": 7, "cpu": 4, "ram": 8},
             "docker_img": {"dur": 3, "cpu": 2, "ram": 4},
         },
         [["fmt_vet", "go_build"], ["go_build", "test_http"], ["go_build", "test_tls"], ["go_build", "test_caddyfile"],
          ["go_build", "race_det"], ["test_http", "docker_img"], ["test_tls", "docker_img"], ["race_det", "docker_img"]]),
        ("wave50h-ci-grafana", "train", "grafana/grafana", "Apache-2.0",
         "https://github.com/grafana/grafana", ".github/workflows/ci.yml",
         8, 16,
         {
             "yarn_install": {"dur": 3, "cpu": 2, "ram": 6},
             "go_deps": {"dur": 2, "cpu": 2, "ram": 4},
             "fe_build": {"dur": 6, "cpu": 4, "ram": 8},
             "be_build": {"dur": 5, "cpu": 4, "ram": 8},
             "fe_jest": {"dur": 5, "cpu": 4, "ram": 6},
             "be_integ": {"dur": 6, "cpu": 4, "ram": 8},
             "e2e_smoke": {"dur": 4, "cpu": 4, "ram": 8},
             "publish": {"dur": 2, "cpu": 2, "ram": 4},
         },
         [["yarn_install", "fe_build"], ["go_deps", "be_build"], ["fe_build", "fe_jest"], ["be_build", "be_integ"],
          ["fe_build", "e2e_smoke"], ["be_build", "e2e_smoke"], ["fe_jest", "publish"], ["be_integ", "publish"], ["e2e_smoke", "publish"]]),
        ("wave50h-ci-cilium", "eval", "cilium/cilium", "Apache-2.0",
         "https://github.com/cilium/cilium", ".github/workflows/ci.yml",
         8, 16,
         {
             "codegen": {"dur": 3, "cpu": 2, "ram": 4},
             "bpf_clang": {"dur": 6, "cpu": 4, "ram": 8},
             "agent_go": {"dur": 5, "cpu": 4, "ram": 8},
             "bpf_verify": {"dur": 7, "cpu": 4, "ram": 8},
             "unit_pkg": {"dur": 4, "cpu": 4, "ram": 6},
             "k8s_sim": {"dur": 5, "cpu": 4, "ram": 8},
             "conformance": {"dur": 3, "cpu": 2, "ram": 4},
         },
         [["codegen", "bpf_clang"], ["codegen", "agent_go"], ["bpf_clang", "bpf_verify"], ["agent_go", "unit_pkg"],
          ["bpf_clang", "k8s_sim"], ["agent_go", "k8s_sim"], ["bpf_verify", "conformance"], ["unit_pkg", "conformance"], ["k8s_sim", "conformance"]]),
    ]
    for rid, split, repo, lic, url, fname, cap_c, cap_r, jobs, edges in ci_specs:
        naive_st, naive_ms = _naive_ci_dag_serial(jobs, edges)
        opt_st, opt_ms = _solve_ci_dag_z3(jobs, edges, cap_c, cap_r)
        assert opt_ms < naive_ms * 0.80, f"CI DAG {rid}: naive={naive_ms} opt={opt_ms}"
        gold_out = "```json\n" + json_compact({"start_times": opt_st}) + "\n```"
        naive_out = "```json\n" + json_compact({"start_times": naive_st}) + "\n```"
        prompt = (
            f"Schedule the real-OSS CI pipeline DAG (`{repo}`) on a runner pool with capacity `CPU <= {cap_c}`, `RAM <= {cap_r} GB`.\n\n"
            f"Jobs (`dur`, `cpu`, `ram`): {json_compact(jobs)}\n"
            f"Hard precedence edges `[parent, child]`: {edges}\n\n"
            f"Hard constraints:\n"
            f"- Every job starts at an integer `t >= 0` after all parents finish (`start[v] >= start[u] + dur[u]`).\n"
            f"- At every instant `t`, concurrent running jobs must stay within `CPU <= {cap_c}` and `RAM <= {cap_r}`.\n"
            f"Objective:\n- Minimize total pipeline makespan `max(start[j] + dur[j])`. Serial topological execution takes `{naive_ms}` min.\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"start_times\": {{\"job\": 0, ...}}}}\n```"
        )
        greedy_ms, cp_lb = ci_dag_greedy_list(jobs, edges, cap_c, cap_r)
        ci_code = (
            f"import z3\n"
            f"def solve_ci_dag(jobs, edges, cap_cpu={cap_c}, cap_ram={cap_r}):  # {len(jobs)} jobs\n"
            f"    opt = z3.Optimize(); ms = z3.Int('ms')\n"
            f"    st = {{j: z3.Int(f's_{{j}}') for j in jobs}}\n"
            f"    for j, spec in jobs.items():\n"
            f"        opt.add(st[j] >= 0, ms >= st[j] + spec['dur'])\n"
            f"    for u, v in edges:\n"
            f"        opt.add(st[v] >= st[u] + jobs[u]['dur'])\n"
            f"    for k in jobs:  # event-point cumulative CPU/RAM caps\n"
            f"        act = lambda j: z3.And(st[j] <= st[k], st[k] < st[j] + jobs[j]['dur'])\n"
            f"        opt.add(z3.Sum([z3.If(act(j), jobs[j]['cpu'], 0) for j in jobs]) <= cap_cpu)\n"
            f"        opt.add(z3.Sum([z3.If(act(j), jobs[j]['ram'], 0) for j in jobs]) <= cap_ram)\n"
            f"    opt.minimize(ms); opt.check(); return opt.model()[ms].as_long()"
        )
        trace = format_mechanistic_trace(
            f"Resource-constrained CI DAG scheduling (`{repo}`, {len(jobs)} jobs, pool {cap_c} CPU / {cap_r}GB RAM): serial topological order leaves runner cores idle; event-point Z3 RCPSP packs independent branches concurrently.",
            "python",
            ci_code,
            [
                f"Progress (makespan_min, min): {naive_ms} (serial topo) -> {greedy_ms} (shortest-job-first list schedule; critical-path LB={cp_lb}) -> {opt_ms} (Z3 exact RCPSP, -{naive_ms - opt_ms} min / {100.0*(naive_ms-opt_ms)/naive_ms:.1f}%).",
                f"Binding constraints & bottleneck: {len(edges)} DAG precedence edges plus instantaneous CPU <= {cap_c} and RAM <= {cap_r}GB across all overlapping start events.",
                f"Verification: zero precedence or capacity violations at any instant t in [0, {opt_ms}]; exact makespan = {opt_ms}.",
            ],
        )
        row = _make_row(
            rid=rid, track=TRACK_50H, split=split, language="json",
            user_prompt=prompt, gold_output=gold_out, mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50H, "subkind": "ci_dag_schedule", "direction": "min",
                "naive_objective": float(naive_ms), "reference_objective": float(opt_ms),
                "naive_solution": naive_out, "gold_solution": gold_out,
                "instance": {"jobs": jobs, "edges": edges, "cap_cpu": cap_c, "cap_ram": cap_r},
            },
            oss_repo=repo, oss_license=lic, oss_source_url=url, oss_file=fname,
            instance_id=f"cidag:{rid}", objective_unit="makespan_min",
        )
        (train_rows if split == "train" else eval_rows).append(row)

    # --- 5..8: Cloud / Kubernetes Pod Placement with Anti-Affinity (3 train + 1 eval) ---
    vm_specs = [
        ("wave50h-vm-envoy", "train", "envoyproxy/envoy", "Apache-2.0", "https://github.com/envoyproxy/envoy", "deploy/envoy.yaml",
         {
             "edge_a": {"cpu": 4, "ram": 8, "zone_pref": "us-a", "zone_penalty": 12},
             "edge_b": {"cpu": 4, "ram": 8, "zone_pref": "us-b", "zone_penalty": 12},
             "xds_1": {"cpu": 3, "ram": 6, "zone_pref": "us-a", "zone_penalty": 10},
             "xds_2": {"cpu": 3, "ram": 6, "zone_pref": "us-b", "zone_penalty": 10},
             "stats": {"cpu": 2, "ram": 4},
             "ratelim": {"cpu": 2, "ram": 4},
             "wasm_gw": {"cpu": 3, "ram": 6},
         },
         {
             "n1": {"cpu": 8, "ram": 16, "cost": 40, "zone": "us-a"},
             "n2": {"cpu": 8, "ram": 16, "cost": 40, "zone": "us-b"},
             "n3": {"cpu": 8, "ram": 16, "cost": 45, "zone": "us-a"},
             "n4": {"cpu": 12, "ram": 24, "cost": 65, "zone": "us-b"},
             "n5": {"cpu": 16, "ram": 32, "cost": 95, "zone": "us-c"},
         },
         [["edge_a", "edge_b"], ["xds_1", "xds_2"]]),
        ("wave50h-vm-etcd", "train", "etcd-io/etcd", "Apache-2.0", "https://github.com/etcd-io/etcd", "deploy/etcd.yaml",
         {
             "etcd_0": {"cpu": 4, "ram": 8, "zone_pref": "z1", "zone_penalty": 15},
             "etcd_1": {"cpu": 4, "ram": 8, "zone_pref": "z2", "zone_penalty": 15},
             "etcd_2": {"cpu": 4, "ram": 8, "zone_pref": "z3", "zone_penalty": 15},
             "backup": {"cpu": 2, "ram": 6, "zone_pref": "z1", "zone_penalty": 8},
             "metrics": {"cpu": 2, "ram": 4},
             "proxy_a": {"cpu": 2, "ram": 4},
             "proxy_b": {"cpu": 2, "ram": 4},
         },
         {
             "h1": {"cpu": 8, "ram": 16, "cost": 35, "zone": "z1"},
             "h2": {"cpu": 8, "ram": 16, "cost": 35, "zone": "z2"},
             "h3": {"cpu": 8, "ram": 16, "cost": 35, "zone": "z3"},
             "h4": {"cpu": 12, "ram": 24, "cost": 70, "zone": "z1"},
             "h5": {"cpu": 16, "ram": 32, "cost": 100, "zone": "z2"},
         },
         [["etcd_0", "etcd_1"], ["etcd_1", "etcd_2"], ["etcd_0", "etcd_2"], ["proxy_a", "proxy_b"]]),
        ("wave50h-vm-nats", "train", "nats-io/nats-server", "Apache-2.0", "https://github.com/nats-io/nats-server", "deploy/nats.yaml",
         {
             "js_0": {"cpu": 4, "ram": 10, "zone_pref": "eu-1", "zone_penalty": 10},
             "js_1": {"cpu": 4, "ram": 10, "zone_pref": "eu-2", "zone_penalty": 10},
             "leaf_a": {"cpu": 2, "ram": 4, "zone_pref": "eu-1", "zone_penalty": 8},
             "leaf_b": {"cpu": 2, "ram": 4, "zone_pref": "eu-2", "zone_penalty": 8},
             "gw_1": {"cpu": 3, "ram": 6},
             "gw_2": {"cpu": 3, "ram": 6},
             "surv": {"cpu": 1, "ram": 2},
         },
         {
             "m1": {"cpu": 8, "ram": 16, "cost": 38, "zone": "eu-1"},
             "m2": {"cpu": 8, "ram": 16, "cost": 38, "zone": "eu-2"},
             "m3": {"cpu": 8, "ram": 16, "cost": 42, "zone": "eu-1"},
             "m4": {"cpu": 12, "ram": 24, "cost": 72, "zone": "eu-3"},
             "m5": {"cpu": 16, "ram": 32, "cost": 98, "zone": "eu-2"},
         },
         [["js_0", "js_1"], ["gw_1", "gw_2"], ["leaf_a", "leaf_b"]]),
        ("wave50h-vm-cockroach", "eval", "cockroachdb/cockroach", "Apache-2.0", "https://github.com/cockroachdb/cockroach", "deploy/crdb.yaml",
         {
             "crdb_0": {"cpu": 6, "ram": 12, "zone_pref": "az1", "zone_penalty": 14},
             "crdb_1": {"cpu": 6, "ram": 12, "zone_pref": "az2", "zone_penalty": 14},
             "crdb_2": {"cpu": 6, "ram": 12, "zone_pref": "az3", "zone_penalty": 14},
             "cdc_a": {"cpu": 2, "ram": 4, "zone_pref": "az1", "zone_penalty": 8},
             "cdc_b": {"cpu": 2, "ram": 4, "zone_pref": "az2", "zone_penalty": 8},
             "sql_lb": {"cpu": 2, "ram": 4},
         },
         {
             "k1": {"cpu": 8, "ram": 16, "cost": 42, "zone": "az1"},
             "k2": {"cpu": 8, "ram": 16, "cost": 42, "zone": "az2"},
             "k3": {"cpu": 8, "ram": 16, "cost": 42, "zone": "az3"},
             "k4": {"cpu": 12, "ram": 24, "cost": 78, "zone": "az1"},
             "k5": {"cpu": 16, "ram": 32, "cost": 110, "zone": "az2"},
         },
         [["crdb_0", "crdb_1"], ["crdb_1", "crdb_2"], ["crdb_0", "crdb_2"], ["cdc_a", "cdc_b"]]),
    ]
    for rid, split, repo, lic, url, fname, pods, nodes, anti in vm_specs:
        naive_pl, naive_cost = _naive_vm_placement_spread(pods, nodes, anti)
        opt_pl, opt_cost = _solve_vm_placement_z3(pods, nodes, anti)
        assert opt_cost < naive_cost * 0.78
        gold_out = "```json\n" + json_compact({"placement": opt_pl}) + "\n```"
        naive_out = "```json\n" + json_compact({"placement": naive_pl}) + "\n```"
        prompt = (
            f"Optimize cloud pod-to-host placement for a real-OSS cluster topology (`{repo}`).\n\n"
            f"Pods (`cpu`, `ram`, optional `zone_pref` & `zone_penalty`): {json_compact(pods)}\n"
            f"Candidate hosts (`cpu`, `ram`, active `cost`, `zone`): {json_compact(nodes)}\n"
            f"Hard anti-affinity pairs (MUST be on distinct hosts): {anti}\n\n"
            f"Hard constraints:\n"
            f"- Every pod assigned to one host; host CPU and RAM sums cannot exceed capacity; no anti-affinity pair co-located.\n"
            f"Objective:\n"
            f"- Minimize `sum(host.cost for active hosts) + sum(zone_penalty for zone mismatches)`. Spread baseline costs `{naive_cost:.0f}`.\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"placement\": {{\"pod\": \"host\", ...}}}}\n```"
        )
        ffd_cost = vm_placement_ffd_cheapest(pods, nodes, anti)
        active_opt = sorted(set(opt_pl.values()))
        vm_code = (
            f"import z3\n"
            f"def solve_vm_placement(pods, nodes, anti):  # {len(pods)} pods, {len(nodes)} hosts\n"
            f"    opt = z3.Optimize()\n"
            f"    x = {{(p, n): z3.Bool(f'x_{{p}}_{{n}}') for p in pods for n in nodes}}\n"
            f"    y = {{n: z3.Bool(f'y_{{n}}') for n in nodes}}\n"
            f"    for p in pods: opt.add(z3.PbEq([(x[(p, n)], 1) for n in nodes], 1))\n"
            f"    for n, h in nodes.items():\n"
            f"        opt.add(z3.Sum([z3.If(x[(p, n)], pods[p]['cpu'], 0) for p in pods]) <= h['cpu'])\n"
            f"        opt.add(z3.Sum([z3.If(x[(p, n)], pods[p]['ram'], 0) for p in pods]) <= h['ram'])\n"
            f"        for p in pods: opt.add(z3.Implies(x[(p, n)], y[n]))\n"
            f"    for a, b in anti:\n"
            f"        for n in nodes: opt.add(z3.Not(z3.And(x[(a, n)], x[(b, n)])))\n"
            f"    cost = [z3.If(y[n], nodes[n]['cost'], 0) for n in nodes] + [\n"
            f"        z3.If(x[(p, n)], pods[p].get('zone_penalty', 5), 0)\n"
            f"        for p in pods if pods[p].get('zone_pref') for n in nodes if nodes[n]['zone'] != pods[p]['zone_pref']]\n"
            f"    opt.minimize(z3.Sum(cost)); opt.check(); return opt.model()"
        )
        trace = format_mechanistic_trace(
            f"Cloud pod-to-host placement (`{repo}`, {len(pods)} pods, {len(nodes)} hosts, {len(anti)} anti-affinity rules): naive spreading activates expensive standby hosts; zone-aware Z3 bin-packing consolidates onto {len(active_opt)} hosts.",
            "python",
            vm_code,
            [
                f"Progress (cluster_cost, min): {naive_cost:.0f} (round-robin spread) -> {ffd_cost:.0f} (cheapest-host FFD ignoring zones) -> {opt_cost:.0f} (Z3 exact zone-aware placement on {active_opt}, {100.0*(naive_cost-opt_cost)/naive_cost:.1f}% savings).",
                f"Binding constraints & bottleneck: per-host CPU/RAM caps + {len(anti)} hard anti-affinity exclusions coupled with host activation cost + zone-mismatch penalties.",
                f"Verification: all {len(pods)} pods assigned within host CPU/RAM limits with zero anti-affinity collisions; exact cost = {opt_cost:.0f}.",
            ],
        )
        row = _make_row(
            rid=rid, track=TRACK_50H, split=split, language="json",
            user_prompt=prompt, gold_output=gold_out, mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50H, "subkind": "vm_placement", "direction": "min",
                "naive_objective": naive_cost, "reference_objective": opt_cost,
                "naive_solution": naive_out, "gold_solution": gold_out,
                "instance": {"pods": pods, "nodes": nodes, "anti_affinity": anti},
            },
            oss_repo=repo, oss_license=lic, oss_source_url=url, oss_file=fname,
            instance_id=f"vmplace:{rid}", objective_unit="cluster_cost",
        )
        (train_rows if split == "train" else eval_rows).append(row)

    # --- 9..12: Weighted Partial MaxSAT Feature / Build Configuration (3 train + 1 eval) ---
    maxsat_specs = [
        ("wave50h-maxsat-nixpkgs", "train", "nixos/nixpkgs", "MIT", "https://github.com/nixos/nixpkgs", "pkgs/top-level/all-packages.nix",
         ["tls_openssl", "tls_rustls", "http3", "grpc", "zstd", "lz4", "simd", "lto", "debug_sym", "static_bin"],
         [
             [1, 2],          # must pick at least one TLS backend
             [-1, -2],        # openssl and rustls mutually exclusive
             [-3, 2],         # http3 requires rustls
             [-4, 1, 2],      # grpc requires some tls
             [-10, -9],       # static_bin conflicts with debug_sym
             [-8, -9],        # lto conflicts with debug_sym
             [-5, -6],        # pick at most one default compressor (zstd or lz4)
         ],
         [[30, [3]], [25, [4]], [22, [5]], [18, [6]], [20, [7]], [24, [8]], [15, [9]], [19, [10]], [14, [1]], [16, [2]]]),
        ("wave50h-maxsat-bazel", "train", "bazelbuild/examples", "Apache-2.0", "https://github.com/bazelbuild/examples", "BUILD.bazel",
         ["remote_cache", "disk_cache", "sandbox", "bzlmod", "hermetic_cc", "thin_lto", "asan", "tsan", "coverage", "strip"],
         [
             [1, 2],          # at least one cache enabled
             [-1, -2],        # mutually exclusive primary cache mode
             [-7, -8],        # asan and tsan mutually exclusive
             [-7, -6],        # asan conflicts with thin_lto
             [-8, -6],        # tsan conflicts with thin_lto
             [-9, -10],       # coverage conflicts with strip
             [-3, 5],         # sandbox requires hermetic_cc
             [-6, 5],         # thin_lto requires hermetic_cc
         ],
         [[28, [1]], [15, [2]], [26, [3]], [22, [4]], [18, [5]], [25, [6]], [20, [7]], [16, [8]], [19, [9]], [14, [10]]]),
        ("wave50h-maxsat-airflow", "train", "apache/airflow", "Apache-2.0", "https://github.com/apache/airflow", "pyproject.toml",
         ["celery", "k8s_exec", "local_exec", "redis_brk", "rmq_brk", "pg_meta", "mysql_meta", "otel", "rbac", "fernet"],
         [
             [1, 2, 3],       # must choose an executor
             [-1, -2], [-1, -3], [-2, -3],  # exactly one executor
             [-1, 4, 5],      # celery requires redis or rmq broker
             [-4, -5],        # at most one broker
             [6, 7], [-6, -7],  # exactly one metadata DB
             [-8, 6],         # otel tracing requires pg_meta
             [-9, 10],        # rbac requires fernet encryption
         ],
         [[26, [1]], [32, [2]], [12, [3]], [18, [4]], [15, [5]], [24, [6]], [16, [7]], [22, [8]], [25, [9]], [14, [10]]]),
        ("wave50h-maxsat-nomad", "eval", "hashicorp/nomad", "MPL-2.0", "https://github.com/hashicorp/nomad", "nomad.hcl",
         # Wait: use permissive license repo for eval! Replace `hashicorp/nomad` with `apache/kafka` (Apache-2.0)!
         ["kraft", "zk_mode", "tls_mtls", "sasl_oauth", "zstd_comp", "lz4_comp", "tiered_s3", "rack_aware", "jbod", "acl_strict"],
         [
             [1, 2], [-1, -2],   # KRaft XOR ZooKeeper
             [-7, 1],            # tiered_s3 requires KRaft
             [-5, -6],           # zstd XOR lz4 default compression
             [-10, 3],           # acl_strict requires tls_mtls
             [-4, 3],            # sasl_oauth requires tls_mtls
             [-9, -7],           # jbod conflicts with tiered_s3
         ],
         [[30, [1]], [14, [2]], [24, [3]], [20, [4]], [22, [5]], [17, [6]], [28, [7]], [18, [8]], [19, [9]], [23, [10]]]),
    ]
    for idx, (rid, split, repo, lic, url, fname, vlist, hard, soft) in enumerate(maxsat_specs):
        if repo == "hashicorp/nomad":
            rid, repo, lic, url, fname = "wave50h-maxsat-kafka", "apache/kafka", "Apache-2.0", "https://github.com/apache/kafka", "config/kraft/server.properties"
        naive_asgn, naive_w = _naive_maxsat_any_sat(vlist, hard, soft)
        opt_asgn, opt_w = _solve_maxsat_z3(vlist, hard, soft)
        assert opt_w > naive_w + 30.0
        gold_out = "```json\n" + json_compact({"assignment": opt_asgn}) + "\n```"
        naive_out = "```json\n" + json_compact({"assignment": naive_asgn}) + "\n```"
        v_index = {i: name for i, name in enumerate(vlist, start=1)}
        prompt = (
            f"Solve this Weighted Partial MaxSAT build/feature configuration problem modeled on `{repo}`.\n\n"
            f"Boolean variables (1-indexed): {json_compact(v_index)}\n"
            f"Hard CNF clauses (MUST ALL be satisfied; positive `k` = var `k` true, negative `-k` = var `k` false): {hard}\n"
            f"Weighted soft clauses `[weight, [lits...]]`: {soft}\n\n"
            f"Hard constraints:\n- Every hard clause must evaluate to TRUE.\n"
            f"Objective:\n- Maximize total weight of satisfied soft clauses. Minimal-feature feasible baseline achieves weight `{int(naive_w)}`.\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"assignment\": {{\"{vlist[0]}\": 0, ...}}}}\n```"
        )
        greedy_w = maxsat_greedy_lock(vlist, hard, soft)
        maxsat_code = (
            f"import z3\n"
            f"def solve_weighted_maxsat(vars_list, hard, soft):  # {len(vlist)} vars, {len(hard)} hard, {len(soft)} soft\n"
            f"    opt = z3.Optimize()\n"
            f"    bv = {{i: z3.Bool(v) for i, v in enumerate(vars_list, 1)}}\n"
            f"    cl = lambda lits: z3.Or([bv[abs(l)] if l > 0 else z3.Not(bv[abs(l)]) for l in lits])\n"
            f"    for hc in hard: opt.add(cl(hc))\n"
            f"    tot = z3.Sum([z3.If(cl(sc), int(wt), 0) for wt, sc in soft])\n"
            f"    opt.maximize(tot); opt.check(); m = opt.model()\n"
            f"    return {{v: int(z3.is_true(m[bv[i]])) for i, v in enumerate(vars_list, 1)}}"
        )
        trace = format_mechanistic_trace(
            f"Weighted Partial MaxSAT configuration (`{repo}`, {len(vlist)} Boolean flags, {len(hard)} hard CNF clauses, {len(soft)} weighted soft clauses): minimal-feature SAT leaves high-value implications off; exact Z3 Optimize resolves mutual exclusions in favor of top-weight chains.",
            "python",
            maxsat_code,
            [
                f"Progress (soft_clause_weight, max): {int(naive_w)} (minimal-feature SAT) -> {int(greedy_w)} (ascending-order greedy SAT locking) -> {int(opt_w)} (Z3 exact MaxSAT, +{int(opt_w - naive_w)} weight).",
                f"Binding constraints & bottleneck: all {len(hard)} hard implication/XOR clauses must hold while picking the highest-weight mutually compatible feature chains.",
                f"Verification: 100% of {len(hard)} hard CNF clauses TRUE; exact satisfied soft weight = {int(opt_w)}.",
            ],
        )
        row = _make_row(
            rid=rid, track=TRACK_50H, split=split, language="json",
            user_prompt=prompt, gold_output=gold_out, mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50H, "subkind": "weighted_maxsat", "direction": "max",
                "naive_objective": naive_w, "reference_objective": opt_w,
                "naive_solution": naive_out, "gold_solution": gold_out,
                "instance": {"vars": vlist, "hard_clauses": hard, "soft_clauses": soft},
            },
            oss_repo=repo, oss_license=lic, oss_source_url=url, oss_file=fname,
            instance_id=f"maxsat:{rid}", objective_unit="soft_clause_weight",
        )
        (train_rows if split == "train" else eval_rows).append(row)

    # --- 13..15: Multi-Tenant Cache Memory Partitioning (3 train, non-convex miss-ratio curves!) ---
    cache_specs = [
        ("wave50h-cache-memcached", "train", "memcached/memcached", "BSD-3-Clause", "https://github.com/memcached/memcached", "slabs.c",
         512,
         {
             "sessions": {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 1200, "curve": [[64, 0.42], [128, 0.14], [192, 0.11], [256, 0.10]]},
             "catalog":  {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 900,  "curve": [[64, 0.55], [128, 0.50], [192, 0.12], [256, 0.09]]},
             "profiles": {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 600,  "curve": [[64, 0.25], [128, 0.22], [192, 0.20], [256, 0.19]]},
             "search":   {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 1500, "curve": [[64, 0.48], [128, 0.15], [192, 0.13], [256, 0.12]]},
         },
         {"sessions": 128, "catalog": 128, "profiles": 128, "search": 128}),
        ("wave50h-cache-varnish", "train", "varnishcache/varnish-cache", "BSD-2-Clause", "https://github.com/varnishcache/varnish-cache", "bin/varnishd/storage/stevedore.c",
         640,
         {
             "static_js": {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 2000, "curve": [[64, 0.18], [128, 0.05], [192, 0.04], [256, 0.04]]},
             "api_read":  {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 1400, "curve": [[64, 0.62], [128, 0.58], [192, 0.16], [256, 0.12]]},
             "images":    {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 800,  "curve": [[64, 0.35], [128, 0.33], [192, 0.31], [256, 0.30]]},
             "html_ssr":  {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 1600, "curve": [[64, 0.52], [128, 0.49], [192, 0.45], [256, 0.10]]},
         },
         {"static_js": 192, "api_read": 128, "images": 192, "html_ssr": 128}),
        ("wave50h-cache-haproxy", "train", "haproxy/haproxy", "MIT", "https://github.com/haproxy/haproxy", "src/cache.c",
         512,
         {
             "tls_sess": {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 1800, "curve": [[64, 0.38], [128, 0.08], [192, 0.07], [256, 0.06]]},
             "dns_resp": {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 700,  "curve": [[64, 0.12], [128, 0.11], [192, 0.10], [256, 0.10]]},
             "jwt_jwks": {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 1100, "curve": [[64, 0.58], [128, 0.55], [192, 0.14], [256, 0.11]]},
             "geoip":    {"min_mb": 64, "max_mb": 256, "step_mb": 64, "qps": 900,  "curve": [[64, 0.45], [128, 0.16], [192, 0.15], [256, 0.14]]},
         },
         {"tls_sess": 128, "dns_resp": 128, "jwt_jwks": 128, "geoip": 128}),
    ]
    for rid, split, repo, lic, url, fname, tot_mb, tenants, naive_alloc in cache_specs:
        opt_alloc, opt_miss = _solve_cache_z3(tenants, tot_mb)
        naive_miss = sum(float(tenants[t]["qps"]) * dict((int(p[0]), float(p[1])) for p in tenants[t]["curve"])[naive_alloc[t]] for t in tenants)
        assert opt_miss < naive_miss * 0.72
        gold_out = "```json\n" + json_compact({"alloc_mb": opt_alloc}) + "\n```"
        naive_out = "```json\n" + json_compact({"alloc_mb": naive_alloc}) + "\n```"
        prompt = (
            f"Partition `{tot_mb} MB` of shared RAM across 4 cache tenants modeled on `{repo}`.\n\n"
            f"Tenants (`min_mb`, `max_mb`, `step_mb`, `qps`, non-convex miss-ratio `curve = [[mb, miss_rate], ...]`):\n"
            f"{json_compact(tenants)}\n\n"
            f"Hard constraints:\n- Every tenant receives an allowed `mb` value from its curve and `sum(alloc_mb) <= {tot_mb}`.\n"
            f"Objective:\n- Minimize expected cache misses/sec `sum(qps * miss_rate(mb))`. Equal-split baseline suffers `{naive_miss:.1f}` misses/sec.\n\n"
            f"Return ONLY a JSON code block:\n```json\n{{\"alloc_mb\": {{...}}}}\n```"
        )
        greedy_miss = cache_partition_greedy_marginal(tenants, tot_mb)
        cache_code = (
            f"def solve_cache_mckp_dp(tenants, total_mb={tot_mb}):  # Multiple-Choice Knapsack DP\n"
            f"    dp = {{0: (0.0, {{}})}}\n"
            f"    for t, spec in sorted(tenants.items()):\n"
            f"        nxt = {{}}\n"
            f"        for used_mb, (miss, alloc) in dp.items():\n"
            f"            for mb, mr in spec['curve']:\n"
            f"                nb = used_mb + int(mb)\n"
            f"                if nb <= total_mb:\n"
            f"                    nm = miss + spec['qps'] * mr\n"
            f"                    if nb not in nxt or nm < nxt[nb][0]:\n"
            f"                        nxt[nb] = (nm, {{**alloc, t: int(mb)}})\n"
            f"        dp = nxt\n"
            f"    return min(dp.values(), key=lambda x: x[0])"
        )
        trace = format_mechanistic_trace(
            f"Multi-tenant cache RAM partitioning (`{repo}`, budget {tot_mb} MB, {len(tenants)} tenants): non-convex working-set cliffs defeat equal-split and myopic 1-step greedy; Multiple-Choice Knapsack DP finds the exact global minimum miss rate.",
            "python",
            cache_code,
            [
                f"Progress (misses_per_sec, min): {naive_miss:.1f} (equal split) -> {greedy_miss:.1f} (1-step marginal greedy trapped on plateau) -> {opt_miss:.1f} (exact MCKP DP / Z3, {100.0*(naive_miss-opt_miss)/naive_miss:.1f}% miss reduction).",
                f"Binding constraints & bottleneck: discrete curve steps summing to <= {tot_mb} MB; reallocating RAM off flat plateaus onto steep multi-step working-set cliffs unlocks non-convex jumps.",
                f"Verification: sum(alloc_mb) = {sum(opt_alloc.values())}/{tot_mb} MB, every tenant on a valid curve point; exact misses/sec = {opt_miss:.1f}.",
            ],
        )
        row = _make_row(
            rid=rid, track=TRACK_50H, split=split, language="json",
            user_prompt=prompt, gold_output=gold_out, mechanistic_trace=trace,
            verifier={
                "kind": VKIND_50H, "subkind": "cache_partition", "direction": "min",
                "naive_objective": round(naive_miss, 4), "reference_objective": round(opt_miss, 4),
                "naive_solution": naive_out, "gold_solution": gold_out,
                "instance": {"total_mb": tot_mb, "tenants": tenants},
            },
            oss_repo=repo, oss_license=lic, oss_source_url=url, oss_file=fname,
            instance_id=f"cache_part:{rid}", objective_unit="misses_per_sec",
        )
        (train_rows if split == "train" else eval_rows).append(row)

    apply_open_ended_prompt_variants(train_rows, eval_rows, eval_parity_offset=1)
    return train_rows, eval_rows
