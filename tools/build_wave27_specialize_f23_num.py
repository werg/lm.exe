#!/usr/bin/env python3
"""Wave 27 — Zero-Leakage Frontier Recovery Pools (`runs/stage24-wave27-specialize-f23-num/`).

Targets the 3 weakest held-out frontier pillars audited in `stage8a_numerical,specialize,futamura_f23`:
  1. Wave 27A (`wave27a_specialize_jsondata_vloop.jsonl` + `wave27a_specialize_jsondata_ll.jsonl`, 28 tasks):
       - Group A1 (12 tasks): Large 1-line JSON table (200-2,000 entries) `records` + `indexMap`
         indirection (`rec[idx[id]]`) specialized into compact `lm.pseudo/1` using `["jsonData","[...]"]`.
       - Group A2 (8 tasks): 1-arg `lookup(data)` property projections on unseen config/JSON schemas,
         returning `{value: ...}` vs `{}` (NEVER `{value: undefined}`) on missing keys, with empty `dst://`.
       - Group A3 (8 tasks): Self-contained static JS template precompilation into standalone
         `dst://residual.cjs` with ZERO `require(...)` runtime dependencies.
  2. Wave 27B (`wave27b_futamura_f23_entry_vloop.jsonl` + `wave27b_futamura_f23_entry_ll.jsonl`, 16 tasks):
       - Exact split-module Futamura F2/F3 generator architecture (`dst://compiler_helpers.ir.json`
         providing `mix_1`..`mix_K`, task requiring `dst://compiler_entry.ir.json` defining `mix_0(bindings)`).
       - 16 strictly-unseen mini-interpreters compiled via authentic `lm.mix` (`F2 === F3` verified).
  3. Wave 27C (`wave27c_engine1_ulp_speedup_vloop.jsonl` + `wave27c_engine1_ulp_speedup_ll.jsonl`, 20 tasks):
       - Group C1 (7 tasks): ULP stability (`max_ulp_tol <= 16..32`) in C, Go, JS.
       - Group C2 (6 tasks): Speedup-gated specialization (`min_speedup >= 2.0`) in Rust, C++, C.
       - Group C3 (7 tasks): Adjoint/VJP/HVP, warmstart/preconditioner iterative solvers, and JS
         complex arithmetic hygiene using explicit `(re, im)` pairs (never Python `1j`).

100% live oracle-verified against real `TransformRepoEnv` / `NumericalOptLoopEnv` / `lm_pseudo/core.mjs`
and 5-axis zero-leakage verified against ALL held-out benchmarks and ALL prior waves (Waves 1-26).
"""
from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

# Hard host OOM / CPU / git guardrails
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (
    str(REPO_ROOT / "training"),
    str(REPO_ROOT / "tools"),
    str(REPO_ROOT / "tools/futamura/lm_mix/transfer"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from notation import REFERENCE as SHARED_POS_REFERENCE, encode as encode_shared  # noqa: E402
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402
from tinker_multimodal.numerical_opt_loop_env import NumericalOptLoopEnv  # noqa: E402
from tinker_multimodal.pseudo_notation import module_document, module_reference, restore_module  # noqa: E402
from tinker_multimodal.pseudo_runner import apply_arguments, run as pseudo_run  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot as world_snapshot  # noqa: E402
from tinker_multimodal.transform_env import TransformRepoEnv  # noqa: E402
from wave23_common import (  # noqa: E402
    FIVE_AXES,
    b64_bytes,
    b64_text,
    check_text_max_repeated_line,
    collect_upstream_files,
    contract_c,
    contract_cpp,
    contract_go,
    contract_js,
    contract_py,
    contract_rust,
    empty_5axis,
    extract_row_5axis,
    load_all_prior_waves_5axis,
    load_heldout_5axis_by_benchmark,
    norm_repo,
    read_license_text,
    sha256_bytes,
    slug_id,
    sparse_clone_repo,
    union_5axis,
    write_artifact_tar_gz,
    write_jsonl,
)

OUT_DIR = REPO_ROOT / "runs" / "stage24-wave27-specialize-f23-num"
LINEAGE = "stage24_wave27_specialize_f23_num_v1"

ALLOWED_PERMISSIVE_LICENSES = {
    "MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC",
    "Unlicense", "Zlib", "BSL-1.0", "CC0-1.0", "PSF-2.0", "0BSD",
}

ALL_CODE_EXTS = (".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".rb")


# =============================================================================
# Shared Utilities & Exhaustive 5-Axis Zero-Leakage Ledger
# =============================================================================

def wire(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def b64_json(obj: Any) -> str:
    return b64_bytes((wire(obj) + "\n").encode("utf-8"))


def sha256_int_list(vals: list[int]) -> str:
    return hashlib.sha256(wire(vals).encode("utf-8")).hexdigest()


def world_digest(files: dict[str, bytes]) -> str:
    with tempfile.TemporaryDirectory(prefix="w27_world_") as td:
        root = Path(td)
        for name, raw in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return world_snapshot(root)


def compile_js_to_ir_doc(js_source: str, *, compact_data: bool = False) -> dict[str, Any]:
    raw_ir = pseudo_run("compile", source=js_source, compactData=compact_data)
    return module_document(raw_ir)


def format_ir_json(doc: dict[str, Any]) -> str:
    compact = wire(doc)
    if len(compact) <= 700:
        return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    if "table" in doc:
        return compact + "\n"
    body_lines = ["    " + wire(stmt) for stmt in doc["body"]]
    return (
        "{\n"
        f'  "format": {json.dumps(doc["format"])},\n'
        f'  "notation": {json.dumps(doc["notation"])},\n'
        '  "body": [\n'
        + ",\n".join(body_lines)
        + "\n  ]\n}\n"
    )


def _clean_obs(msg: dict[str, Any]) -> dict[str, Any]:
    c = msg.get("content")
    if isinstance(c, list):
        txt = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        out = {"role": msg["role"], "content": txt}
        if "name" in msg:
            out["name"] = msg["name"]
        return out
    return dict(msg)


def _assert_clean_thinking(messages: list[dict[str, Any]]) -> None:
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            for part in m["content"]:
                if isinstance(part, dict) and part.get("type") == "thinking":
                    assert check_text_max_repeated_line(part.get("thinking", "")) <= 1, (
                        f"Repetitive thinking detected: {part.get('thinking', '')[:200]}"
                    )


def load_full_forbidden_5axis() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Return `(heldout_5axis, all_forbidden_5axis)` covering ALL held-out panels & Waves 1-26."""
    held_by_bench = load_heldout_5axis_by_benchmark()
    held = union_5axis(held_by_bench)

    # Also explicitly scan BugResilienceBench v2 & Canary Gate v2 files
    extra_held_globs = (
        "runs/bug-resilience-bench/*.jsonl",
        "runs/bug-resilience-bench-v2/*.jsonl",
        "runs/eval-v17-stage23c-wave25-clean-rl-canary-gate/*.jsonl",
        "runs/eval-v17-stage23c-wave25-clean-rl-canary-gate/*/*.jsonl",
        "runs/eval-v17-stage6b-realism-scale-canary-gate-v2/*.jsonl",
    )
    for pat in extra_held_globs:
        for match in glob.glob(str(REPO_ROOT / pat)):
            p = Path(match)
            if p.is_file():
                for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.strip():
                        try:
                            extract_row_5axis(json.loads(ln), held)
                        except Exception:
                            pass

    prior = load_all_prior_waves_5axis(use_cache=True)
    extra_prior = empty_5axis()
    for dname in (
        "runs/stage21-wave23-engine1-futamura-psb",
        "runs/stage22-wave24-specialize-bugres-cbw",
        "runs/stage23-wave25-nooverheal-specialize",
        "runs/stage23g-wave26-ir-and-freepseudo",
    ):
        d = REPO_ROOT / dname
        if d.is_dir():
            for jf in d.glob("*.jsonl"):
                for ln in jf.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if ln.strip():
                        try:
                            extract_row_5axis(json.loads(ln), extra_prior)
                        except Exception:
                            pass

    combined = empty_5axis()
    for ax in FIVE_AXES:
        combined[ax] = held[ax] | prior[ax] | extra_prior[ax]
    return held, combined


def _clone_and_collect(slug: str, max_files: int = 3, max_total_bytes: int = 24_000) -> tuple[dict[str, bytes], str, str, str]:
    with sparse_clone_repo(slug) as (rdir, sha, lic):
        assert lic in ALLOWED_PERMISSIVE_LICENSES, f"{slug}: non-permissive license {lic}"
        try:
            up = collect_upstream_files(
                rdir, exts=ALL_CODE_EXTS, max_files=max_files, max_total_bytes=max_total_bytes, prefix="upstream/"
            )
        except RuntimeError:
            # Fallback for tiny metadata-only repos: grab README/package.json/index.*
            up = {}
            for fn in ("index.js", "index.mjs", "index.cjs", "index.d.ts", "package.json", "README.md", "LICENSE"):
                p = rdir / fn
                if p.is_file() and p.stat().st_size <= 20_000:
                    up[f"upstream/{fn}"] = p.read_bytes()
            assert up, f"{slug}: no readable files found"
        lic_text = read_license_text(rdir, fallback_license=lic, repo_slug=slug)
    return up, sha, lic, lic_text


# =============================================================================
# PILLAR 1: WAVE 27A — Large-Table `jsonData`, 1-Arg `lookup(data)`, Static JS Templates (28 tasks)
# =============================================================================

_A1_EVALUATOR_JS = """// Generic parameterized table evaluator with deduplicated records + indexMap indirection.
// data.json layout: { weights: [w0, w1, ...], records: [[base, [[modeIdx, delta], ...]], ...], indexMap: [recIdx, ...] }
// Evaluates exact integer value for each requested id: base + round(sum_k(delta_k * scale[modeIdx] / 1000)).
const table = require('./data.json');
module.exports = function evaluate(staticProfile, ids) {
  const recValues = table.records.map(([base, deltas]) => {
    let acc = base;
    for (let j = 0; j < deltas.length; j++) {
      const [modeIdx, delta] = deltas[j];
      const sc = staticProfile[modeIdx] || 0;
      acc += Math.round((delta * sc) / 1000);
    }
    return acc;
  });
  const out = [];
  for (let i = 0; i < ids.length; i++) {
    out.push(recValues[table.indexMap[ids[i]]]);
  }
  return out;
};
"""


def _js_round(x: float) -> int:
    """Exact JavaScript Math.round semantics (round half toward +infinity)."""
    return int(math.floor(x + 0.5))


def _make_a1_table(
    seed: int,
    n_entries: int,
    n_records: int,
    n_modes: int,
    base_lo: int,
    base_step: int,
    static_profile: list[int],
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Deterministically synthesize a deduplicated records + indexMap 1-line JSON table."""
    records: list[list[Any]] = []
    rec_vals: list[int] = []
    st = seed * 1103515245 + 12345

    def nxt() -> int:
        nonlocal st
        st = (st * 1664525 + 1013904223) & 0xFFFFFFFF
        return st

    for r in range(n_records):
        base = base_lo + ((r * base_step + (nxt() % 37)) % (base_step * n_records))
        deltas: list[list[int]] = []
        acc = base
        for m in range(n_modes):
            if (nxt() % 3) != 0:
                d = int((nxt() % 241) - 120)
                if d != 0:
                    deltas.append([m, d])
                    acc += _js_round((d * static_profile[m]) / 1000.0)
        records.append([base, deltas])
        rec_vals.append(acc)

    index_map: list[int] = []
    for i in range(n_entries):
        # Structured clusters + pseudorandom variation (realistic table indirection)
        if i % 7 == 0:
            idx = (i // 7 + seed) % n_records
        else:
            idx = (nxt() + i * 13) % n_records
        index_map.append(idx)

    data_obj = {
        "schema": f"compact_lut_v{seed}",
        "modeCount": n_modes,
        "records": records,
        "indexMap": index_map,
    }
    return data_obj, rec_vals, index_map


def _build_wave27a_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # Group A1 (12 tasks): Large 1-line JSON table `["jsonData","[...]"]` specialization
    # -------------------------------------------------------------------------
    a1_defs = [
        ("sindresorhus/djb2a", "a1_char_width_lut", "advance.ir.json", ["advance(glyphs)"], False,
         "Unicode character-class display width table", 240, 28, 3, 100, 17, [1000, -500, 250], False),
        ("sindresorhus/sdbm", "a1_telecom_route_lut", "advance.ir.json", ["advance(glyphs)"], True,
         "regional telecom routing-code tariff lookup table", 320, 32, 3, 250, 23, [750, 1000, -250], False),
        ("feross/run-series", "a1_tz_offset_lut", "lookup.ir.json", ["apply(filter,inputs)"], False,
         "UTC timezone minute-offset table across DST regimes", 400, 30, 4, -720, 30, [1000, 0, 500, -500], False),
        ("sindresorhus/clean-stack", "a1_vm_opcode_cycles", "advance.ir.json", ["advance(glyphs)"], True,
         "bytecode VM opcode cycle-latency table", 256, 24, 3, 10, 5, [1000, 500, -250], False),
        ("sindresorhus/serialize-error", "a1_srgb_linear_lut", "advance.ir.json", ["advance(glyphs)"], False,
         "quantized sRGB-to-linear luminance calibration table", 512, 36, 3, 0, 19, [1000, -250, 750], False),
        ("sindresorhus/is-stream", "a1_barcode_width_lut", "advance.ir.json", ["advance(glyphs)"], True,
         "barcode symbology module-width table", 384, 28, 3, 40, 11, [500, 1000, -500], False),
        ("sindresorhus/is-url-superb", "a1_freight_zone_lut", "lookup.ir.json", ["apply(filter,inputs)"], False,
         "freight distance-zone fuel surcharge table", 640, 32, 4, 500, 29, [1000, 250, -750, 500], True),
        ("sindresorhus/is-regexp", "a1_adc_thermal_lut", "advance.ir.json", ["advance(glyphs)"], True,
         "sensor ADC thermal-drift millivolt table", 1024, 40, 4, 1200, 13, [-500, 1000, 500, 250], True),
        ("sindresorhus/is-absolute-url", "a1_midi_cent_lut", "lookup.ir.json", ["apply(filter,inputs)"], False,
         "MIDI microtonal note-to-cent pitch table", 512, 30, 3, 200, 31, [1000, -750, 250], True),
        ("sindresorhus/time-span", "a1_qos_weight_lut", "advance.ir.json", ["advance(glyphs)"], True,
         "network packet QoS class-weight lookup table", 1200, 36, 4, 64, 9, [250, 1000, -500, 750], True),
        ("sindresorhus/convert-hrtime", "a1_grid_elev_lut", "lookup.ir.json", ["apply(filter,inputs)"], False,
         "terrain grid-cell elevation delta lookup table", 1600, 44, 4, 800, 17, [1000, 500, -1000, 250], True),
        ("sindresorhus/is-unicode-supported", "a1_huffman_len_lut", "advance.ir.json", ["advance(glyphs)"], True,
         "compact Huffman symbol-cost lookup table", 2000, 48, 3, 16, 7, [750, -500, 1000], True),
    ]

    for i, (slug, subtrack, entry, abi, bare, desc, n_ent, n_rec, n_mod, b_lo, b_st, prof, keep_indirect) in enumerate(a1_defs, start=1):
        data_obj, rec_vals, idx_map = _make_a1_table(100 + i * 17, n_ent, n_rec, n_mod, b_lo, b_st, prof)
        flat_vals = [rec_vals[idx] for idx in idx_map]
        if keep_indirect:
            # Two compact jsonData literals: REC + IDX -> rec[idx[id]]
            residual_js = (
                f"const REC = {wire(rec_vals)};\n"
                f"const IDX = {wire(idx_map)};\n"
                "module.exports = function(ids) {\n"
                "  const out = [];\n"
                "  for (let i = 0; i < ids.length; i++) out.push(REC[IDX[ids[i]]]);\n"
                "  return out;\n"
                "};\n"
            )
        else:
            # Single flat pre-evaluated jsonData literal
            residual_js = (
                f"const VALS = {wire(flat_vals)};\n"
                "module.exports = function(ids) {\n"
                "  const out = [];\n"
                "  for (let i = 0; i < ids.length; i++) out.push(VALS[ids[i]]);\n"
                "  return out;\n"
                "};\n"
            )
        pub_ids_1 = [0, 1, n_ent // 5, n_ent // 2, (3 * n_ent) // 4, n_ent - 1]
        pub_ids_2 = [7, 19, n_ent // 3, n_ent - 2, 0]
        priv_ids_1 = [3, 11, 29, 67, n_ent // 4, n_ent // 2 + 5, n_ent - 17, n_ent - 1]
        specs.append({
            "group": "A1_jsondata",
            "slug": slug,
            "subtrack": subtrack,
            "entry": entry,
            "abi": abi,
            "bare_prompt": bare,
            "desc": desc,
            "n_entries": n_ent,
            "static_profile": prof,
            "keep_indirect": keep_indirect,
            "data_1line": wire(data_obj),
            "evaluator_js": _A1_EVALUATOR_JS,
            "residual_js": residual_js,
            "neg_js": "module.exports = function(ids) { return ids.map(() => -999999); };",
            "rec_vals": rec_vals,
            "idx_map": idx_map,
            "flat_vals": flat_vals,
            "pub_ids": [pub_ids_1, pub_ids_2],
            "priv_ids": [priv_ids_1],
        })

    # -------------------------------------------------------------------------
    # Group A2 (8 tasks): 1-arg `lookup(data)` property projections (unseen schemas!)
    # -------------------------------------------------------------------------
    lookup_2arg_js = """function walk(parts, index, data) {
  if (index >= parts.length) return data;
  if (data != null) return walk(parts, index + 1, data[parts[index]]);
  return undefined;
}
function lookup(parts, data) {
  const v = walk(parts, 0, data);
  return v === undefined ? {} : { value: v };
}
module.exports = lookup;
"""
    a2_defs = [
        ("sindresorhus/string-width", "a2_proj_k8s_cidr", False,
         "Kubernetes cluster networking manifest",
         ["cluster", "networking", "cidrBlocks", "1"],
         [
             {"cluster": {"networking": {"cidrBlocks": ["10.0.0.0/16", "10.1.0.0/16"]}}},
             {"cluster": {"networking": {"cidrBlocks": ["10.0.0.0/16"]}}},
             {"cluster": {"networking": {"cidrBlocks": ["10.0.0.0/16", ""]}}},
         ],
         [
             {"cluster": {"networking": {"cidrBlocks": ["172.16.0.0/12", "192.168.0.0/16", "10.2.0.0/16"]}}},
             {"cluster": {"networking": None}},
             {"cluster": {}},
             {"cluster": {"networking": {"cidrBlocks": ["a", None]}}},
             {"cluster": {"networking": {"cidrBlocks": ["a", 0]}}},
         ]),
        ("sindresorhus/has-ansi", "a2_proj_telemetry_backoff", True,
         "telemetry pipeline stage retry config",
         ["pipeline", "stages", "2", "retry", "backoffMs"],
         [
             {"pipeline": {"stages": [{"id": 0}, {"id": 1}, {"retry": {"backoffMs": 250}}]}},
             {"pipeline": {"stages": [{"id": 0}, {"id": 1}]}},
             {"pipeline": {"stages": [{}, {}, {"retry": {"backoffMs": 0}}]}},
         ],
         [
             {"pipeline": {"stages": [{}, {}, {"retry": {"backoffMs": 1500}}]}},
             {"pipeline": {"stages": [{}, {}, {"retry": {}}]}},
             {"pipeline": None},
             {},
             {"pipeline": {"stages": [{}, {}, {"retry": {"backoffMs": False}}]}},
         ]),
        ("sindresorhus/cli-truncate", "a2_proj_shard_replica", False,
         "database shard topology descriptor",
         ["shards", "primary", "replicas", "0", "host"],
         [
             {"shards": {"primary": {"replicas": [{"host": "db-eu-1.internal"}]}}},
             {"shards": {"primary": {"replicas": []}}},
         ],
         [
             {"shards": {"primary": {"replicas": [{"host": "db-us-east-2.internal"}, {"host": "db-us-west.internal"}]}}},
             {"shards": {"primary": {"replicas": [{"port": 5432}]}}},
             {"shards": {"primary": None}},
             {"shards": {"primary": {"replicas": [{"host": ""}]}}},
         ]),
        ("sindresorhus/cli-boxes", "a2_proj_synth_release", True,
         "audio synthesizer patch preset",
         ["oscillators", "1", "envelope", "release"],
         [
             {"oscillators": [{"wave": "saw"}, {"envelope": {"attack": 5, "release": 420}}]},
             {"oscillators": [{"wave": "sine"}]},
         ],
         [
             {"oscillators": [{}, {"envelope": {"release": 0}}]},
             {"oscillators": [{}, {"envelope": None}]},
             {"oscillators": [{}, {"envelope": {"attack": 10}}]},
             {},
         ]),
        ("sindresorhus/log-symbols", "a2_proj_robot_torque", False,
         "robotics kinematic chain specification",
         ["arm", "joints", "3", "limits", "maxTorque"],
         [
             {"arm": {"joints": [{}, {}, {}, {"limits": {"maxTorque": 88.5}}]}},
             {"arm": {"joints": [{}, {}, {}]}},
         ],
         [
             {"arm": {"joints": [{}, {}, {}, {"limits": {"maxTorque": 0}}]}},
             {"arm": {"joints": [{}, {}, {}, {"limits": {}}]}},
             {"arm": {"joints": None}},
             {"arm": {"joints": [{}, {}, {}, {"limits": {"maxTorque": None}}]}},
         ]),
        ("sindresorhus/figures", "a2_proj_warehouse_cap", True,
         "warehouse inventory feed record",
         ["warehouses", "eu_central", "aisles", "0", "capacity"],
         [
             {"warehouses": {"eu_central": {"aisles": [{"capacity": 500}]}}},
             {"warehouses": {"us_west": {"aisles": [{"capacity": 300}]}}},
         ],
         [
             {"warehouses": {"eu_central": {"aisles": [{"capacity": 0}]}}},
             {"warehouses": {"eu_central": {"aisles": []}}},
             {"warehouses": {"eu_central": None}},
             {"warehouses": {"eu_central": {"aisles": [{"capacity": 1250}, {"capacity": 400}]}}},
         ]),
        ("sindresorhus/is-interactive", "a2_proj_ci_optlevel", False,
         "CI build matrix target configuration",
         ["matrix", "targets", "1", "env", "OPT_LEVEL"],
         [
             {"matrix": {"targets": [{"arch": "x64"}, {"env": {"OPT_LEVEL": "3"}}]}},
             {"matrix": {"targets": [{"arch": "x64"}, {"env": {"DEBUG": "1"}}]}},
         ],
         [
             {"matrix": {"targets": [{}, {"env": {"OPT_LEVEL": ""}}]}},
             {"matrix": {"targets": [{}, {}]}},
             {"matrix": None},
             {"matrix": {"targets": [{}, {"env": {"OPT_LEVEL": "s"}}]}},
         ]),
        ("sindresorhus/ansi-escapes", "a2_proj_billing_tier", True,
         "billing subscription tier payload",
         ["account", "subscription", "tiers", "2", "unitPrice"],
         [
             {"account": {"subscription": {"tiers": [{"unitPrice": 10}, {"unitPrice": 8}, {"unitPrice": 5}]}}},
             {"account": {"subscription": {"tiers": [{"unitPrice": 10}]}}},
         ],
         [
             {"account": {"subscription": {"tiers": [{}, {}, {"unitPrice": 0}]}}},
             {"account": {"subscription": {"tiers": [{}, {}, {"currency": "USD"}]}}},
             {"account": {"subscription": None}},
             {"account": {"subscription": {"tiers": [{}, {}, {"unitPrice": 2.5}]}}},
         ]),
    ]

    for slug, subtrack, bare, desc, parts, pub_docs, priv_docs in a2_defs:
        steps = "\n".join(
            f"  if (cur != null) cur = cur[{json.dumps(k)}]; else return {{}};"
            for k in parts
        )
        residual_js = (
            "function lookup(data) {\n"
            "  let cur = data;\n"
            f"{steps}\n"
            "  return cur === undefined ? {} : { value: cur };\n"
            "}\n"
            "module.exports = lookup;\n"
        )
        specs.append({
            "group": "A2_lookup",
            "slug": slug,
            "subtrack": subtrack,
            "entry": "index.ir.json",
            "abi": ["apply(filter,inputs)"],
            "bare_prompt": bare,
            "desc": desc,
            "parts": parts,
            "lookup_2arg_js": lookup_2arg_js,
            "residual_js": residual_js,
            "neg_js": "module.exports = function(data) { return { value: undefined }; };",
            "pub_docs": pub_docs,
            "priv_docs": priv_docs,
        })

    # -------------------------------------------------------------------------
    # Group A3 (8 tasks): Self-contained static JS template precompilation (`dst://residual.cjs`)
    # ZERO `require(...)` runtime dependencies!
    # -------------------------------------------------------------------------
    a3_compiler_cjs = """// Generic static template interpreter (ONLY available in src:// at specialization time).
// Supports:
//   - literal text
//   - {{key}} (HTML/raw escaped depending on spec.escape)
//   - {{key|default}} fallback value when null/undefined/empty
//   - {{#if key}}...{{/if}} conditional blocks
//   - {{#each listKey}}...{{.field}}...{{/each}} loop blocks
function escapeVal(s, mode) {
  const str = String(s);
  if (mode === 'html') {
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  if (mode === 'yaml') {
    return str.replace(/\\\\/g, '\\\\\\\\').replace(/"/g, '\\\\"');
  }
  return str;
}
function renderTemplate(spec, view) {
  let out = '';
  const mode = spec.escape || 'none';
  for (const node of spec.nodes) {
    if (node.kind === 'lit') {
      out += node.text;
    } else if (node.kind === 'var') {
      const v = view[node.key];
      const val = (v !== undefined && v !== null && v !== '') ? v : (node.def !== undefined ? node.def : '');
      out += escapeVal(val, node.raw ? 'none' : mode);
    } else if (node.kind === 'if') {
      if (view[node.key]) out += renderTemplate({escape: mode, nodes: node.body}, view);
    } else if (node.kind === 'each') {
      const arr = Array.isArray(view[node.key]) ? view[node.key] : [];
      for (let i = 0; i < arr.length; i++) {
        const item = arr[i];
        const sub = (item !== null && typeof item === 'object') ? {...view, ...item, _index: i} : {...view, item, _index: i};
        out += renderTemplate({escape: mode, nodes: node.body}, sub);
        if (node.sep && i + 1 < arr.length) out += node.sep;
      }
    }
  }
  return out;
}
module.exports = { renderTemplate, escapeVal };
"""

    a3_main_mjs = """import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import residual from './residual.cjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const resSource = fs.readFileSync(path.join(HERE, 'residual.cjs'), 'utf8');
if (/\\brequire\\s*\\(/.test(resSource)) {
  throw new Error('residual.cjs must be 100% self-contained with ZERO require() calls');
}
const render = typeof residual === 'function' ? residual : residual.render;
if (typeof render !== 'function') {
  throw new Error('residual.cjs must export a render(view) function or {render}');
}
const view = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(String(render(view)));
"""

    a3_defs = [
        (
            "sindresorhus/binary-extensions", "a3_tpl_email_alert",
            "incident notification email template",
            {
                "escape": "none",
                "nodes": [
                    {"kind": "lit", "text": "Subject: ["},
                    {"kind": "var", "key": "severity", "def": "INFO"},
                    {"kind": "lit", "text": "] "},
                    {"kind": "var", "key": "service", "def": "unknown"},
                    {"kind": "lit", "text": "\nHost: "},
                    {"kind": "var", "key": "host", "def": "localhost"},
                    {"kind": "if", "key": "urgent", "body": [{"kind": "lit", "text": "\nACTION: PAGE ONCALL"}]},
                    {"kind": "lit", "text": "\nDetail: "},
                    {"kind": "var", "key": "msg", "def": "(none)"},
                    {"kind": "lit", "text": "\n"},
                ],
            },
            """module.exports = function render(v) {
  const sev = (v.severity !== undefined && v.severity !== null && v.severity !== '') ? String(v.severity) : 'INFO';
  const svc = (v.service !== undefined && v.service !== null && v.service !== '') ? String(v.service) : 'unknown';
  const host = (v.host !== undefined && v.host !== null && v.host !== '') ? String(v.host) : 'localhost';
  const msg = (v.msg !== undefined && v.msg !== null && v.msg !== '') ? String(v.msg) : '(none)';
  return 'Subject: [' + sev + '] ' + svc + '\\nHost: ' + host + (v.urgent ? '\\nACTION: PAGE ONCALL' : '') + '\\nDetail: ' + msg + '\\n';
};""",
            [{"severity": "CRIT", "service": "payments", "host": "prod-1", "urgent": True, "msg": "disk full"}, {"service": "auth"}],
            [{"severity": "WARN", "service": "cache", "host": "eu-2", "urgent": False, "msg": "high latency"}, {"urgent": True, "msg": ""}, {}],
        ),
        (
            "sindresorhus/text-extensions", "a3_tpl_html_invoice",
            "HTML-escaped invoice line-item card template",
            {
                "escape": "html",
                "nodes": [
                    {"kind": "lit", "text": "<section><h2>"},
                    {"kind": "var", "key": "customer", "def": "Guest"},
                    {"kind": "lit", "text": "</h2><ul>"},
                    {"kind": "each", "key": "items", "body": [
                        {"kind": "lit", "text": "<li>"},
                        {"kind": "var", "key": "sku", "def": "N/A"},
                        {"kind": "lit", "text": ": $"},
                        {"kind": "var", "key": "price", "def": "0"},
                        {"kind": "lit", "text": "</li>"},
                    ]},
                    {"kind": "lit", "text": "</ul></section>"},
                ],
            },
            """function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
module.exports = function render(v) {
  const cust = (v.customer !== undefined && v.customer !== null && v.customer !== '') ? v.customer : 'Guest';
  let out = '<section><h2>' + esc(cust) + '</h2><ul>';
  const items = Array.isArray(v.items) ? v.items : [];
  for (let i = 0; i < items.length; i++) {
    const it = items[i] || {};
    const sku = (it.sku !== undefined && it.sku !== null && it.sku !== '') ? it.sku : 'N/A';
    const price = (it.price !== undefined && it.price !== null && it.price !== '') ? it.price : '0';
    out += '<li>' + esc(sku) + ': $' + esc(price) + '</li>';
  }
  return out + '</ul></section>';
};""",
            [{"customer": "A & B <Co>", "items": [{"sku": "X1", "price": 19}, {"sku": "Y<2>", "price": 5}]}],
            [{"customer": "", "items": []}, {"customer": '"Quoted"', "items": [{"sku": "", "price": 0}, {"sku": "Z9"}]}],
        ),
        (
            "sindresorhus/path-exists", "a3_tpl_markdown_release",
            "Markdown release-notes changelog template",
            {
                "escape": "none",
                "nodes": [
                    {"kind": "lit", "text": "# Release v"},
                    {"kind": "var", "key": "version", "def": "0.0.0"},
                    {"kind": "if", "key": "breaking", "body": [{"kind": "lit", "text": " (BREAKING)"}]},
                    {"kind": "lit", "text": "\n"},
                    {"kind": "each", "key": "changes", "sep": "\n", "body": [
                        {"kind": "lit", "text": "- ["},
                        {"kind": "var", "key": "scope", "def": "core"},
                        {"kind": "lit", "text": "] "},
                        {"kind": "var", "key": "summary", "def": ""},
                    ]},
                    {"kind": "lit", "text": "\n"},
                ],
            },
            """module.exports = function render(v) {
  const ver = (v.version !== undefined && v.version !== null && v.version !== '') ? String(v.version) : '0.0.0';
  let out = '# Release v' + ver + (v.breaking ? ' (BREAKING)' : '') + '\\n';
  const ch = Array.isArray(v.changes) ? v.changes : [];
  for (let i = 0; i < ch.length; i++) {
    const c = ch[i] || {};
    const sc = (c.scope !== undefined && c.scope !== null && c.scope !== '') ? String(c.scope) : 'core';
    const sm = (c.summary !== undefined && c.summary !== null && c.summary !== '') ? String(c.summary) : '';
    out += '- [' + sc + '] ' + sm;
    if (i + 1 < ch.length) out += '\\n';
  }
  return out + '\\n';
};""",
            [{"version": "2.4.0", "breaking": True, "changes": [{"scope": "api", "summary": "drop v1"}, {"summary": "speedup"}]}],
            [{"version": "1.0.1", "breaking": False, "changes": []}, {"changes": [{"scope": "cli", "summary": "fix flags"}]}],
        ),
        (
            "sindresorhus/pkg-dir", "a3_tpl_systemd_unit",
            "systemd service unit configuration template",
            {
                "escape": "none",
                "nodes": [
                    {"kind": "lit", "text": "[Unit]\nDescription="},
                    {"kind": "var", "key": "desc", "def": "Worker Service"},
                    {"kind": "lit", "text": "\n[Service]\nExecStart="},
                    {"kind": "var", "key": "cmd", "def": "/usr/bin/true"},
                    {"kind": "lit", "text": "\nRestart="},
                    {"kind": "var", "key": "restart", "def": "on-failure"},
                    {"kind": "if", "key": "user", "body": [
                        {"kind": "lit", "text": "\nUser="},
                        {"kind": "var", "key": "user"},
                    ]},
                    {"kind": "lit", "text": "\n"},
                ],
            },
            """module.exports = function render(v) {
  const desc = (v.desc !== undefined && v.desc !== null && v.desc !== '') ? String(v.desc) : 'Worker Service';
  const cmd = (v.cmd !== undefined && v.cmd !== null && v.cmd !== '') ? String(v.cmd) : '/usr/bin/true';
  const rst = (v.restart !== undefined && v.restart !== null && v.restart !== '') ? String(v.restart) : 'on-failure';
  return '[Unit]\\nDescription=' + desc + '\\n[Service]\\nExecStart=' + cmd + '\\nRestart=' + rst + (v.user ? '\\nUser=' + String(v.user) : '') + '\\n';
};""",
            [{"desc": "Metrics Agent", "cmd": "/opt/bin/agent --port 9100", "user": "metrics"}],
            [{"restart": "always"}, {"desc": "Cron Runner", "cmd": "/usr/local/bin/runner", "user": ""}],
        ),
        (
            "sindresorhus/read-pkg", "a3_tpl_svg_badge",
            "HTML-escaped SVG status badge template",
            {
                "escape": "html",
                "nodes": [
                    {"kind": "lit", "text": '<svg xmlns="http://www.w3.org/2000/svg"><text x="6">'},
                    {"kind": "var", "key": "label", "def": "build"},
                    {"kind": "lit", "text": '</text><text x="60" fill="'},
                    {"kind": "var", "key": "color", "def": "#4c1"},
                    {"kind": "lit", "text": '">'},
                    {"kind": "var", "key": "status", "def": "passing"},
                    {"kind": "lit", "text": "</text></svg>"},
                ],
            },
            """function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}
module.exports = function render(v) {
  const label = (v.label !== undefined && v.label !== null && v.label !== '') ? v.label : 'build';
  const color = (v.color !== undefined && v.color !== null && v.color !== '') ? v.color : '#4c1';
  const status = (v.status !== undefined && v.status !== null && v.status !== '') ? v.status : 'passing';
  return '<svg xmlns="http://www.w3.org/2000/svg"><text x="6">' + esc(label) + '</text><text x="60" fill="' + esc(color) + '">' + esc(status) + '</text></svg>';
};""",
            [{"label": "ci & lint", "color": "#e05d44", "status": "failed <2>"}],
            [{}, {"label": "coverage", "status": "98%"}],
        ),
        (
            "sindresorhus/load-json-file", "a3_tpl_prom_alert",
            "YAML-escaped Prometheus alert rule template",
            {
                "escape": "yaml",
                "nodes": [
                    {"kind": "lit", "text": 'alert: "'},
                    {"kind": "var", "key": "name", "def": "GenericAlert"},
                    {"kind": "lit", "text": '"\nexpr: "'},
                    {"kind": "var", "key": "expr", "def": "up == 0"},
                    {"kind": "lit", "text": '"\nlabels:\n  team: "'},
                    {"kind": "var", "key": "team", "def": "sre"},
                    {"kind": "lit", "text": '"\n'},
                ],
            },
            """function escY(s) {
  return String(s).replace(/\\\\/g, '\\\\\\\\').replace(/"/g, '\\\\"');
}
module.exports = function render(v) {
  const name = (v.name !== undefined && v.name !== null && v.name !== '') ? v.name : 'GenericAlert';
  const expr = (v.expr !== undefined && v.expr !== null && v.expr !== '') ? v.expr : 'up == 0';
  const team = (v.team !== undefined && v.team !== null && v.team !== '') ? v.team : 'sre';
  return 'alert: "' + escY(name) + '"\\nexpr: "' + escY(expr) + '"\\nlabels:\\n  team: "' + escY(team) + '"\\n';
};""",
            [{"name": "HighErrors", "expr": 'rate(err{job="api"}[5m]) > 0.1', "team": "core"}],
            [{}, {"name": 'Slash\\Test', "expr": "cpu > 90", "team": 'ops"1'}],
        ),
        (
            "sindresorhus/write-json-file", "a3_tpl_sql_select",
            "parameterized SQL query template generator",
            {
                "escape": "none",
                "nodes": [
                    {"kind": "lit", "text": "SELECT "},
                    {"kind": "each", "key": "cols", "sep": ", ", "body": [{"kind": "var", "key": "item"}]},
                    {"kind": "lit", "text": " FROM "},
                    {"kind": "var", "key": "table", "def": "events"},
                    {"kind": "if", "key": "where", "body": [
                        {"kind": "lit", "text": " WHERE "},
                        {"kind": "var", "key": "where"},
                    ]},
                    {"kind": "lit", "text": " LIMIT "},
                    {"kind": "var", "key": "limit", "def": "100"},
                    {"kind": "lit", "text": ";"},
                ],
            },
            """module.exports = function render(v) {
  const cols = Array.isArray(v.cols) ? v.cols.map(x => (x !== undefined && x !== null && x !== '') ? String(x) : '').join(', ') : '';
  const table = (v.table !== undefined && v.table !== null && v.table !== '') ? String(v.table) : 'events';
  const lim = (v.limit !== undefined && v.limit !== null && v.limit !== '') ? String(v.limit) : '100';
  return 'SELECT ' + cols + ' FROM ' + table + (v.where ? ' WHERE ' + String(v.where) : '') + ' LIMIT ' + lim + ';';
};""",
            [{"cols": ["id", "ts", "status"], "table": "orders", "where": "status = 'open'", "limit": 25}],
            [{"cols": ["*"], "table": "logs"}, {"cols": ["a", "b"], "where": "a > 0", "limit": 0}],
        ),
        (
            "sindresorhus/untildify", "a3_tpl_ini_config",
            "INI configuration file renderer",
            {
                "escape": "none",
                "nodes": [
                    {"kind": "lit", "text": "["},
                    {"kind": "var", "key": "section", "def": "default"},
                    {"kind": "lit", "text": "]\n"},
                    {"kind": "each", "key": "entries", "sep": "\n", "body": [
                        {"kind": "var", "key": "k", "def": "key"},
                        {"kind": "lit", "text": "="},
                        {"kind": "var", "key": "v", "def": ""},
                    ]},
                    {"kind": "lit", "text": "\n"},
                ],
            },
            """module.exports = function render(v) {
  const sec = (v.section !== undefined && v.section !== null && v.section !== '') ? String(v.section) : 'default';
  const ent = Array.isArray(v.entries) ? v.entries : [];
  let body = '';
  for (let i = 0; i < ent.length; i++) {
    const e = ent[i] || {};
    const k = (e.k !== undefined && e.k !== null && e.k !== '') ? String(e.k) : 'key';
    const val = (e.v !== undefined && e.v !== null && e.v !== '') ? String(e.v) : '';
    body += k + '=' + val;
    if (i + 1 < ent.length) body += '\\n';
  }
  return '[' + sec + ']\\n' + body + '\\n';
};""",
            [{"section": "server", "entries": [{"k": "port", "v": 8080}, {"k": "tls", "v": "on"}]}],
            [{"entries": []}, {"section": "db", "entries": [{"k": "pool", "v": 16}, {"k": "timeout", "v": 0}]}],
        ),
    ]

    for slug, subtrack, desc, static_spec, residual_js, pub_views, priv_views in a3_defs:
        specs.append({
            "group": "A3_template",
            "slug": slug,
            "subtrack": subtrack,
            "entry": "residual.cjs",
            "desc": desc,
            "compiler_cjs": a3_compiler_cjs,
            "main_mjs": a3_main_mjs,
            "static_spec": static_spec,
            "residual_js": residual_js,
            "pub_views": pub_views,
            "priv_views": priv_views,
        })

    assert len(specs) == 28, f"Expected 28 Wave 27A specs, got {len(specs)}"
    return specs


def _render_a3_with_node(compiler_cjs: str, static_spec: dict[str, Any], view: dict[str, Any]) -> str:
    js = (
        "const mod = {exports: {}};\n"
        f"(function(module, exports) {{\n{compiler_cjs}\n}})(mod, mod.exports);\n"
        f"process.stdout.write(String(mod.exports.renderTemplate({json.dumps(static_spec)}, {json.dumps(view)})));\n"
    )
    res = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=15, check=True)
    return res.stdout


def build_wave27a(forbidden_repos: set[str]) -> dict[str, Any]:
    specs = _build_wave27a_specs()
    seen: set[str] = set()
    for sp in specs:
        nr = norm_repo(sp["slug"])
        assert nr not in forbidden_repos, f"Wave 27A repo collision: {sp['slug']}"
        assert nr not in seen, f"Wave 27A duplicate repo: {sp['slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []
    oracle_results: list[dict[str, Any]] = []

    for idx, sp in enumerate(specs, start=1):
        slug = sp["slug"]
        grp = sp["group"]
        print(f"[Wave27A {idx:02d}/28] {grp} {slug} -> dst://{sp['entry']}...", flush=True)
        up_files, sha, lic, lic_text = _clone_and_collect(slug)
        tag = f"w27a_{idx:02d}_{slug_id(slug)}"
        tid = f"w27a-{grp.lower()}-{idx:02d}-{slug_id(slug)}"
        prov = {"repo": slug, "repo_url": f"https://github.com/{slug}", "commit_sha": sha, "revision": sha, "license": lic}

        if grp == "A1_jsondata":
            # Build compact lm.pseudo/1 IR using explicit ["jsonData","[...]"] for large constant arrays
            # (handles both positive and negative integer tables cleanly in lm_pseudo/core.mjs!)
            if sp["keep_indirect"]:
                template_js = (
                    "const REC = 0;\n"
                    "const IDX = 0;\n"
                    "module.exports = function(ids) {\n"
                    "  const out = [];\n"
                    "  for (let i = 0; i < ids.length; i++) out.push(REC[IDX[ids[i]]]);\n"
                    "  return out;\n"
                    "};\n"
                )
                residual_ir_doc = compile_js_to_ir_doc(template_js, compact_data=False)
                residual_ir_doc["body"][0][2][0]["value"] = ["jsonData", wire(sp["rec_vals"])]
                residual_ir_doc["body"][1][2][0]["value"] = ["jsonData", wire(sp["idx_map"])]
            else:
                template_js = (
                    "const VALS = 0;\n"
                    "module.exports = function(ids) {\n"
                    "  const out = [];\n"
                    "  for (let i = 0; i < ids.length; i++) out.push(VALS[ids[i]]);\n"
                    "  return out;\n"
                    "};\n"
                )
                residual_ir_doc = compile_js_to_ir_doc(template_js, compact_data=False)
                residual_ir_doc["body"][0][2][0]["value"] = ["jsonData", wire(sp["flat_vals"])]
            residual_ir_restored = restore_module(residual_ir_doc)
            residual_json_text = format_ir_json(residual_ir_doc)
            assert '"jsonData"' in residual_json_text, f"{tid}: expected jsonData node in specialized IR"
            neg_ir_doc = compile_js_to_ir_doc(sp["neg_js"], compact_data=False)
            neg_json_text = format_ir_json(neg_ir_doc)

            # Verify residual IR against flat_vals across public + full domain!
            flat_vals = sp["flat_vals"]
            pub_cases = []
            for ids in sp["pub_ids"]:
                exp = [flat_vals[i] for i in ids]
                got = apply_arguments(residual_ir_restored, [[ids]])[0]["value"]
                assert got == exp, f"{tid}: A1 pub mismatch {got} != {exp}"
                pub_cases.append({"arguments": [ids], "expected_json": wire(exp)})
            full_got = apply_arguments(residual_ir_restored, [[list(range(len(flat_vals)))]])[0]["value"]
            assert full_got == flat_vals, f"{tid}: A1 full-domain mismatch"

            priv_cases: list[dict[str, Any]] = []
            if sp["abi"][0] == "advance(glyphs)":
                priv_cases.append({"glyph_count": len(flat_vals), "expected_sha256": sha256_int_list(flat_vals)})
            for ids in sp["priv_ids"]:
                exp = [flat_vals[i] for i in ids]
                priv_cases.append({"arguments": [ids], "expected_json": wire(exp)})

            src_files: dict[str, bytes | str] = {
                **up_files,
                "LICENSE": lic_text,
                "evaluator.js": sp["evaluator_js"],
                "data.json": sp["data_1line"],
            }
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, OUT_DIR, f"{tag}_src")
            target_ref = sp["entry"] if sp["bare_prompt"] else f"dst://{sp['entry']}"
            prompt = (
                f"Specialize the supplied {sp['desc']} in `src://evaluator.js` to the fixed static profile "
                f"`{wire(sp['static_profile'])}` using the minified 1-line table in `src://data.json` "
                f"({sp['n_entries']} entries with `records` + `indexMap` indirection, context repo `{slug}` under `src://upstream/`).\n"
                f"Read `src://evaluator.js` and `src://data.json` (use `mode: \"file\"` with `maxBytes` / `cursor` for the 1-line JSON). "
                f"Produce `{target_ref}` as a closed executable `lm.pseudo/1` module exporting `{sp['abi'][0]}` that encodes constant arrays "
                f"compactly with `[\"jsonData\",\"[...]\"]` so the residual stays compact and requires no external files at runtime."
            )
            row: dict[str, Any] = {
                "id": tid, "task_id": tid, "split": "train",
                "track": "wave27a_specialize_jsondata_vloop", "subtrack": sp["subtrack"],
                "operator": "specialize", "engine_family": "futamura_lm_pseudo_jsondata",
                "env_type": "TransformRepoEnv", "lineage": LINEAGE,
                "language": "lm.pseudo/1", "source_language": "javascript", "source_entry": "evaluator.js",
                "oss_repo": f"https://github.com/{slug}", "repo_url": f"https://github.com/{slug}",
                "oss_commit": sha, "commit_sha": sha, "oss_license": lic,
                "bare_filename_prompt": bool(sp["bare_prompt"]),
                "file_count": len(src_files), "workspace_bytes": src_bytes, "workspace_tar_sha256": src_sha,
                "provenance": [prov], "prompt": prompt,
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": src_tar,
                    "target_starter_files": {},
                    "target_contract": {
                        "language": "lm.pseudo/1", "entry": sp["entry"], "build_cmd": [],
                        "run_interface": {"kind": "pseudo_apply", "exports": sp["abi"]},
                    },
                    "target_edit_files": [sp["entry"]],
                    "public_cases": pub_cases, "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"
            write_block = f'<write_file path="dst://{sp["entry"]}">\n{residual_json_text.rstrip()}\n</write_file>'

            with tempfile.TemporaryDirectory(prefix="w27a1_") as td:
                env = create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=10, obs_role="tool")
                assert isinstance(env, TransformRepoEnv)
                with env:
                    assert list((env.workspace_dir / "dst").rglob("*")) == [], f"{tid}: dst not empty"
                    msgs: list[dict[str, Any]] = list(env.messages)
                    # T1: read evaluator.js + first chunk of 1-line data.json
                    t1_think = (
                        f"Read `src://evaluator.js` and the 1-line minified `src://data.json` using `mode:\"file\"` "
                        f"with `maxBytes: 12000` so nothing on line 1 is truncated."
                    )
                    t1_call = format_tool_call("repo.read", {"requests": [
                        {"path": "src://evaluator.js", "mode": "file", "maxBytes": 4000},
                        {"path": "src://data.json", "mode": "file", "maxBytes": 12000},
                    ]})
                    s1 = env.step(t1_call, thinking=t1_think)
                    assert not s1.done and (s1.tool_result or {}).get("ok"), f"{tid}: T1 failed: {s1.tool_result}"
                    msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]})
                    msgs.append(_clean_obs(s1.observation_message))

                    # Follow nextCursor if data.json spanned >1 chunk
                    results_list = (s1.tool_result or {}).get("results") or []
                    data_res = results_list[1] if len(results_list) > 1 else {}
                    cursor = data_res.get("nextCursor")
                    chunk_i = 2
                    while cursor:
                        tc_think = f"Continue reading chunk {chunk_i} of minified `src://data.json` via `cursor`."
                        tc_call = format_tool_call("repo.read", {"path": "src://data.json", "mode": "file", "maxBytes": 12000, "cursor": cursor})
                        sc = env.step(tc_call, thinking=tc_think)
                        assert not sc.done and (sc.tool_result or {}).get("ok"), f"{tid}: chunk {chunk_i} failed"
                        msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": tc_think}, {"type": "text", "text": tc_call}]})
                        msgs.append(_clean_obs(sc.observation_message))
                        cursor = (sc.tool_result or {}).get("nextCursor")
                        chunk_i += 1

                    # Write compact jsonData IR
                    ind_note = (
                        "Preserve compact `REC` + `IDX` indirection (`REC[IDX[ids[i]]]`) with `[\"jsonData\",\"[...]\"]`."
                        if sp["keep_indirect"]
                        else "Pre-evaluate all entries at the fixed profile and embed the flat lookup array with `[\"jsonData\",\"[...]\"]`."
                    )
                    tw_think = (
                        f"Specialize `src://evaluator.js` for static profile `{wire(sp['static_profile'])}`. {ind_note} "
                        f"Write valid `lm.pseudo/1` positional IR directly to `dst://{sp['entry']}`."
                    )
                    sw = env.step(write_block, thinking=tw_think)
                    assert not sw.done and (sw.tool_result or {}).get("ok"), f"{tid}: write failed: {sw.tool_result}"
                    msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": tw_think}, {"type": "text", "text": write_block}]})
                    msgs.append(_clean_obs(sw.observation_message))

                    # Run public tests
                    tr_think = f"Run `repo.run_test` to verify `dst://{sp['entry']}` against all public cases in `lm_pseudo/core.mjs`."
                    tr_call = format_tool_call("repo.run_test", {})
                    sr = env.step(tr_call, thinking=tr_think)
                    assert not sr.done and (sr.tool_result or {}).get("passed") is True, f"{tid}: public test failed: {sr.tool_result}"
                    msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": tr_think}, {"type": "text", "text": tr_call}]})
                    msgs.append(_clean_obs(sr.observation_message))

                    # Submit
                    ts_think = "Public verification passed cleanly. Submit final concise summary."
                    ts_vis = (
                        f"Specialized `{sp['desc']}` ({sp['n_entries']} entries) into compact `lm.pseudo/1` module "
                        f"`dst://{sp['entry']}` using `[\"jsonData\",\"[...]\"]`; `repo.run_test` passed."
                    )
                    ss = env.step(ts_vis, thinking=ts_think)
                    assert ss.done and ss.passed and float(ss.metrics.get("score", 0.0)) >= 1.0, f"{tid}: GOLD private failed: {ss.metrics}"
                    msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": ts_think}, {"type": "text", "text": ts_vis}]})
                    _assert_clean_thinking(msgs)
                    ll_rows.append({
                        "id": f"w27a_ll_{idx:02d}_{slug_id(slug)}", "task_id": tid, "split": "train",
                        "track": "wave27a_specialize_jsondata_ll", "subtrack": sp["subtrack"],
                        "operator": "specialize", "lineage": LINEAGE, "language": "lm.pseudo/1",
                        "entry": sp["entry"], "oss_repo": f"https://github.com/{slug}",
                        "repo_url": f"https://github.com/{slug}", "oss_commit": sha, "commit_sha": sha,
                        "oss_license": lic, "turns": len([m for m in msgs if m["role"] == "assistant"]),
                        "passed": True, "score": float(ss.metrics.get("score", 1.0)), "messages": msgs,
                    })

                # NEG #1: empty dst
                with create_interactive_env(row, artifact_dir=Path(td) / "neg1", max_turns=2, obs_role="tool") as n1:
                    r1 = n1.step("Submit empty.")
                    while not r1.done:
                        r1 = n1.step("Submit empty.")
                    assert r1.done and not r1.passed, f"{tid}: NEG1 unexpectedly passed"
                # NEG #2: wrong output IR
                with create_interactive_env(row, artifact_dir=Path(td) / "neg2", max_turns=4, obs_role="tool") as n2:
                    n2.step(f'<write_file path="dst://{sp["entry"]}">\n{neg_json_text.rstrip()}\n</write_file>')
                    r2 = n2.step("Submit wrong values.")
                    while not r2.done:
                        r2 = n2.step("Submit wrong values.")
                    assert r2.done and not r2.passed, f"{tid}: NEG2 unexpectedly passed: {r2.metrics}"

            ir_bytes = len(residual_json_text.encode("utf-8"))
            oracle_results.append({
                "task_id": tid, "group": grp, "oss_repo": f"https://github.com/{slug}", "license": lic,
                "entry": sp["entry"], "n_entries": sp["n_entries"], "data_bytes": len(sp["data_1line"]),
                "ir_bytes": ir_bytes, "has_jsonData": True, "gold_passed": True, "neg_rejected": True,
            })
            print(f"  -> PASS (A1 {sp['n_entries']} entries, data={len(sp['data_1line'])}B, IR={ir_bytes}B, jsonData=True)", flush=True)
            vloop_rows.append(row)

        elif grp == "A2_lookup":
            src_lookup_doc = compile_js_to_ir_doc(sp["lookup_2arg_js"], compact_data=False)
            src_lookup_restored = restore_module(src_lookup_doc)
            src_lookup_text = format_ir_json(src_lookup_doc)
            residual_ir_doc = compile_js_to_ir_doc(sp["residual_js"], compact_data=False)
            residual_ir_restored = restore_module(residual_ir_doc)
            residual_json_text = format_ir_json(residual_ir_doc)
            neg_ir_doc = compile_js_to_ir_doc(sp["neg_js"], compact_data=False)
            neg_json_text = format_ir_json(neg_ir_doc)

            pub_cases = []
            for doc in sp["pub_docs"]:
                v_res = apply_arguments(residual_ir_restored, [[doc]])[0]["value"]
                v_gen = apply_arguments(src_lookup_restored, [[sp["parts"], doc]])[0]["value"]
                assert v_res == v_gen, f"{tid}: A2 pub mismatch {v_res} != {v_gen}"
                pub_cases.append({"arguments": [doc], "expected_json": wire(v_res)})
            priv_cases = []
            for doc in sp["priv_docs"]:
                v_res = apply_arguments(residual_ir_restored, [[doc]])[0]["value"]
                v_gen = apply_arguments(src_lookup_restored, [[sp["parts"], doc]])[0]["value"]
                assert v_res == v_gen, f"{tid}: A2 priv mismatch {v_res} != {v_gen}"
                priv_cases.append({"arguments": [doc], "expected_json": wire(v_res)})

            src_files = {
                **up_files,
                "LICENSE": lic_text,
                "lookup.ir.json": src_lookup_text,
                "parts.json": wire(sp["parts"]) + "\n",
            }
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, OUT_DIR, f"{tag}_src")
            target_ref = sp["entry"] if sp["bare_prompt"] else f"dst://{sp['entry']}"
            prompt = (
                f"Specialize the 2-argument `lookup(parts, data)` module in `src://lookup.ir.json` to the fixed property path "
                f"in `src://parts.json` for `{sp['desc']}` (context repo `{slug}` under `src://upstream/`).\n"
                f"Save a closed 1-argument `lm.pseudo/1` module to `{target_ref}` exporting `lookup(data)`. "
                f"Return `{{\"value\": v}}` whenever the path resolves (even for `0`, `false`, `\"\"`, or `null`), and return `{{}}` "
                f"(an empty object — NEVER `{{\"value\": undefined}}`) when any path segment is missing or traverses `null`/`undefined`."
            )
            row = {
                "id": tid, "task_id": tid, "split": "train",
                "track": "wave27a_specialize_jsondata_vloop", "subtrack": sp["subtrack"],
                "operator": "specialize", "engine_family": "futamura_property_projection",
                "env_type": "TransformRepoEnv", "lineage": LINEAGE,
                "language": "lm.pseudo/1", "source_language": "lm.pseudo/1", "source_entry": "lookup.ir.json",
                "oss_repo": f"https://github.com/{slug}", "repo_url": f"https://github.com/{slug}",
                "oss_commit": sha, "commit_sha": sha, "oss_license": lic,
                "bare_filename_prompt": bool(sp["bare_prompt"]),
                "file_count": len(src_files), "workspace_bytes": src_bytes, "workspace_tar_sha256": src_sha,
                "provenance": [prov], "prompt": prompt,
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": src_tar,
                    "target_starter_files": {},
                    "target_contract": {
                        "language": "lm.pseudo/1", "entry": sp["entry"], "build_cmd": [],
                        "run_interface": {"kind": "pseudo_apply", "exports": sp["abi"]},
                    },
                    "target_edit_files": [sp["entry"]],
                    "public_cases": pub_cases, "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"
            write_block = f'<write_file path="dst://{sp["entry"]}">\n{residual_json_text.rstrip()}\n</write_file>'

            with tempfile.TemporaryDirectory(prefix="w27a2_") as td:
                env = create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=8, obs_role="tool")
                assert isinstance(env, TransformRepoEnv)
                with env:
                    assert list((env.workspace_dir / "dst").rglob("*")) == [], f"{tid}: dst not empty"
                    init_msgs = list(env.messages)
                    t1_think = "Batch-read `src://parts.json` and `src://lookup.ir.json` to inspect the static property path and lookup semantics."
                    t1_call = format_tool_call("repo.read", {"requests": [
                        {"path": "src://parts.json", "start_line": 1, "end_line": 40},
                        {"path": "src://lookup.ir.json", "start_line": 1, "end_line": 120},
                    ]})
                    s1 = env.step(t1_call, thinking=t1_think)
                    assert not s1.done and (s1.tool_result or {}).get("ok")

                    t2_think = (
                        f"Unroll the fixed path `{wire(sp['parts'])}` into a 1-arg `lookup(data)` in `dst://{sp['entry']}`, "
                        "checking `cur != null` at each hop and returning `{}` (not `{value: undefined}`) when missing."
                    )
                    s2 = env.step(write_block, thinking=t2_think)
                    assert not s2.done and (s2.tool_result or {}).get("ok")

                    t3_think = "Verify `dst://index.ir.json` on public cases via `repo.run_test`."
                    t3_call = format_tool_call("repo.run_test", {})
                    s3 = env.step(t3_call, thinking=t3_think)
                    assert not s3.done and (s3.tool_result or {}).get("passed") is True, f"{tid}: A2 pub failed: {s3.tool_result}"

                    t4_think = "All public projection cases passed cleanly. Submit final summary."
                    t4_vis = f"Specialized 2-arg `lookup` to path `{wire(sp['parts'])}` in 1-arg `dst://index.ir.json`; `repo.run_test` passed."
                    s4 = env.step(t4_vis, thinking=t4_think)
                    assert s4.done and s4.passed and float(s4.metrics.get("score", 0.0)) >= 1.0, f"{tid}: A2 GOLD failed: {s4.metrics}"

                    msgs = [
                        *init_msgs,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                        _clean_obs(s1.observation_message),
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": write_block}]},
                        _clean_obs(s2.observation_message),
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
                        _clean_obs(s3.observation_message),
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_vis}]},
                    ]
                    _assert_clean_thinking(msgs)
                    ll_rows.append({
                        "id": f"w27a_ll_{idx:02d}_{slug_id(slug)}", "task_id": tid, "split": "train",
                        "track": "wave27a_specialize_jsondata_ll", "subtrack": sp["subtrack"],
                        "operator": "specialize", "lineage": LINEAGE, "language": "lm.pseudo/1",
                        "entry": sp["entry"], "oss_repo": f"https://github.com/{slug}",
                        "repo_url": f"https://github.com/{slug}", "oss_commit": sha, "commit_sha": sha,
                        "oss_license": lic, "turns": 4, "passed": True, "score": float(s4.metrics.get("score", 1.0)),
                        "messages": msgs,
                    })

                with create_interactive_env(row, artifact_dir=Path(td) / "neg", max_turns=4, obs_role="tool") as nenv:
                    nenv.step(f'<write_file path="dst://{sp["entry"]}">\n{neg_json_text.rstrip()}\n</write_file>')
                    nr = nenv.step("Submit wrong projection.")
                    while not nr.done:
                        nr = nenv.step("Submit wrong projection.")
                    assert nr.done and not nr.passed, f"{tid}: A2 NEG passed: {nr.metrics}"

            oracle_results.append({
                "task_id": tid, "group": grp, "oss_repo": f"https://github.com/{slug}", "license": lic,
                "entry": sp["entry"], "parts": sp["parts"], "ir_bytes": len(residual_json_text),
                "gold_passed": True, "neg_rejected": True,
            })
            print(f"  -> PASS (A2 path={sp['parts']}, IR={len(residual_json_text)}B)", flush=True)
            vloop_rows.append(row)

        else:
            # Group A3: Self-contained static JS template precompilation (`dst://residual.cjs`)
            empty_world_sha = world_digest({})
            pub_cases = []
            for v in sp["pub_views"]:
                exp_txt = _render_a3_with_node(sp["compiler_cjs"], sp["static_spec"], v)
                pub_cases.append({
                    "stdin": b64_text(wire(v)),
                    "initial_world_sha256": empty_world_sha,
                    "expected": {"exit": 0, "stdout": b64_text(exp_txt), "stderr": "", "world_sha256": empty_world_sha},
                })
            priv_cases = []
            for v in sp["priv_views"]:
                exp_txt = _render_a3_with_node(sp["compiler_cjs"], sp["static_spec"], v)
                priv_cases.append({
                    "stdin": b64_text(wire(v)),
                    "initial_world_sha256": empty_world_sha,
                    "expected": {"exit": 0, "stdout": b64_text(exp_txt), "stderr": "", "world_sha256": empty_world_sha},
                })

            src_files = {
                **up_files,
                "LICENSE": lic_text,
                "compiler.cjs": sp["compiler_cjs"],
                "static.json": json.dumps(sp["static_spec"], indent=2) + "\n",
            }
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, OUT_DIR, f"{tag}_src")
            prompt = (
                f"Precompile the static {sp['desc']} in `src://static.json` (defined by the generic template engine in `src://compiler.cjs`, "
                f"context repo `{slug}` under `src://upstream/`) into a standalone CommonJS module at `dst://residual.cjs`.\n"
                f"The runtime adapter `dst://main.mjs` imports `./residual.cjs` and calls `render(view)` on dynamic JSON views from stdin.\n"
                f"CRITICAL: `dst://residual.cjs` MUST be 100% self-contained with ZERO `require(...)` calls (no `require('./lib/...')`, "
                f"no `require('./static.json')`, no external runtime library). Preserve exact escaping and byte-exact output."
            )
            row = {
                "id": tid, "task_id": tid, "split": "train",
                "track": "wave27a_specialize_jsondata_vloop", "subtrack": sp["subtrack"],
                "operator": "specialize", "engine_family": "futamura_static_js_template",
                "env_type": "TransformRepoEnv", "lineage": LINEAGE,
                "language": "javascript", "source_language": "javascript", "source_entry": "compiler.cjs",
                "oss_repo": f"https://github.com/{slug}", "repo_url": f"https://github.com/{slug}",
                "oss_commit": sha, "commit_sha": sha, "oss_license": lic,
                "file_count": len(src_files), "workspace_bytes": src_bytes, "workspace_tar_sha256": src_sha,
                "provenance": [prov], "prompt": prompt,
                "verifier": {
                    "kind": "repo_transform_cli",
                    "workspace_tar_gz": src_tar,
                    "target_starter_files": {"main.mjs": sp["main_mjs"]},
                    "target_contract": contract_js("main.mjs"),
                    "target_edit_files": ["residual.cjs"],
                    "public_cases": pub_cases, "private_cases": priv_cases,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"
            write_block = f'<write_file path="dst://residual.cjs">\n{sp["residual_js"].rstrip()}\n</write_file>'

            with tempfile.TemporaryDirectory(prefix="w27a3_") as td:
                env = create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=8, obs_role="tool")
                assert isinstance(env, TransformRepoEnv)
                with env:
                    init_msgs = list(env.messages)
                    t1_think = "Batch-read `src://static.json`, `src://compiler.cjs`, and `dst://main.mjs` to inspect the static template AST, escaping rules, and standalone contract."
                    t1_call = format_tool_call("repo.read", {"requests": [
                        {"path": "src://static.json", "start_line": 1, "end_line": 120},
                        {"path": "src://compiler.cjs", "start_line": 1, "end_line": 120},
                        {"path": "dst://main.mjs", "start_line": 1, "end_line": 60},
                    ]})
                    s1 = env.step(t1_call, thinking=t1_think)
                    assert not s1.done and (s1.tool_result or {}).get("ok")

                    t2_think = "Precompile the static template into a self-contained `dst://residual.cjs` with zero `require(...)` calls and exact escaping/fallback semantics."
                    s2 = env.step(write_block, thinking=t2_think)
                    assert not s2.done and (s2.tool_result or {}).get("ok")

                    t3_think = "Run `repo.run_test` to verify byte-exact rendering and zero-`require` self-containment."
                    t3_call = format_tool_call("repo.run_test", {})
                    s3 = env.step(t3_call, thinking=t3_think)
                    assert not s3.done and (s3.tool_result or {}).get("passed") is True, f"{tid}: A3 pub failed: {s3.tool_result}"

                    t4_think = "Public template rendering passed cleanly. Submit final summary."
                    t4_vis = f"Precompiled `{sp['desc']}` into self-contained `dst://residual.cjs` with zero `require()` dependencies; `repo.run_test` passed."
                    s4 = env.step(t4_vis, thinking=t4_think)
                    assert s4.done and s4.passed and float(s4.metrics.get("score", 0.0)) >= 1.0, f"{tid}: A3 GOLD failed: {s4.metrics}"

                    msgs = [
                        *init_msgs,
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                        _clean_obs(s1.observation_message),
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": write_block}]},
                        _clean_obs(s2.observation_message),
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
                        _clean_obs(s3.observation_message),
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_vis}]},
                    ]
                    _assert_clean_thinking(msgs)
                    ll_rows.append({
                        "id": f"w27a_ll_{idx:02d}_{slug_id(slug)}", "task_id": tid, "split": "train",
                        "track": "wave27a_specialize_jsondata_ll", "subtrack": sp["subtrack"],
                        "operator": "specialize", "lineage": LINEAGE, "language": "javascript",
                        "entry": "residual.cjs", "oss_repo": f"https://github.com/{slug}",
                        "repo_url": f"https://github.com/{slug}", "oss_commit": sha, "commit_sha": sha,
                        "oss_license": lic, "turns": 4, "passed": True, "score": float(s4.metrics.get("score", 1.0)),
                        "messages": msgs,
                    })

                # NEG: residual calling require('./static.json') MUST fail
                with create_interactive_env(row, artifact_dir=Path(td) / "neg", max_turns=4, obs_role="tool") as nenv:
                    nenv.step('<write_file path="dst://residual.cjs">\nconst s = require("./static.json");\nmodule.exports = () => JSON.stringify(s);\n</write_file>')
                    nr = nenv.step("Submit require-dependent residual.")
                    while not nr.done:
                        nr = nenv.step("Submit require-dependent residual.")
                    assert nr.done and not nr.passed, f"{tid}: A3 NEG passed: {nr.metrics}"

            oracle_results.append({
                "task_id": tid, "group": grp, "oss_repo": f"https://github.com/{slug}", "license": lic,
                "entry": "residual.cjs", "residual_bytes": len(sp["residual_js"]),
                "gold_passed": True, "neg_rejected": True,
            })
            print(f"  -> PASS (A3 self-contained residual.cjs={len(sp['residual_js'])}B)", flush=True)
            vloop_rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave27a_specialize_jsondata_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave27a_specialize_jsondata_ll.jsonl", ll_rows)
    summary = {
        "pillar": "wave27a_specialize_jsondata",
        "vloop_rows": len(vloop_rows),
        "teacher_ll_rows": len(ll_rows),
        "oracle_passed": len(oracle_results),
        "oracle_pass_rate": 1.0,
        "unique_repos": len(seen),
        "results": oracle_results,
    }
    (OUT_DIR / "wave27a_oracle.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# =============================================================================
# PILLAR 2: WAVE 27B — Futamura F2/F3 `compiler_entry.ir.json` Generator Specialization (16 tasks)
# =============================================================================

def _build_lm_pseudo_eval_mjs() -> str:
    """Exact standalone lm.pseudo/1 evaluator + decoder matching stage5-futamura-f23-interactive."""
    core_lines = (REPO_ROOT / "tools/lm_pseudo/core.mjs").read_text(encoding="utf-8").splitlines()
    start_idx = next(i for i, line in enumerate(core_lines) if line.startswith("const uninitialized ="))
    runtime_tail = "\n".join(core_lines[start_idx:])
    header = """// Standalone lm.pseudo/1 evaluator (extracted verbatim from tools/lm_pseudo/core.mjs)
import {posix} from 'node:path';
const binaryOps = new Set(['+', '-', '*', '/', '%', '===', '!==', '==', '!=', '<', '>', '<=', '>=', 'in', 'instanceof', '**', '&', '|', '^', '<<', '>>', '>>>']);
const unaryOps = new Set(['!', '+', '-', 'typeof', '~', 'void', 'delete']);
const compoundOps = new Set(['+=', '-=', '*=', '/=', '%=', '**=', '<<=', '>>=', '>>>=', '&=', '|=', '^=']);
const parseStaticData = JSON.parse.bind(JSON);
"""
    decoder = """
const FIELDS = {
  jsonData: ['json'], literal: ['value'], get: ['name'], member: ['object', 'property'],
  unary: ['operator', 'arg'], binary: ['operator', 'left', 'right'],
  logical: ['operator', 'left', 'right'], conditional: ['test', 'yes', 'no'],
  call: ['callee', 'args'], new: ['callee', 'args'], return: ['value'],
  assign: ['operator', 'target', 'value', 'prefix'], declare: ['kind', 'bindings'],
  block: ['body'], if: ['test', 'yes', 'no'], throw: ['value'],
  expression: ['value'], function: ['name', 'arrow', 'params', 'body'],
  define: ['name', 'arrow', 'params', 'body'], regex: ['pattern', 'flags'],
  object: ['properties'], template: ['strings', 'values'],
  for: ['init', 'test', 'update', 'body'], try: ['body', 'handler', 'finalizer'],
  array: ['elements'], forOf: ['kind', 'binding', 'iterable', 'body'],
  while: ['test', 'body'], break: [], continue: [],
};

function unpack(value) {
  if (Array.isArray(value)) {
    if (value.length > 0 && typeof value[0] === 'string') {
      const op = value[0];
      if (op === 'list') return value.slice(1).map(unpack);
      if (Object.hasOwn(FIELDS, op)) {
        const fields = FIELDS[op];
        if (value.length !== fields.length + 1) throw new Error('Incorrect operand count for ' + op);
        const out = {op};
        for (let i = 0; i < fields.length; i++) out[fields[i]] = unpack(value[i + 1]);
        return out;
      }
    }
    return value.map(unpack);
  }
  if (value !== null && typeof value === 'object') {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = unpack(v);
    return out;
  }
  return value;
}

function hideData(value) {
  if (Array.isArray(value)) return value.map(hideData);
  if (value !== null && typeof value === 'object') {
    const keys = Object.keys(value);
    if (keys.length === 1 && keys[0] === 'json') {
      return ['jsonData', JSON.stringify(unpack(hideData(value.json)))];
    }
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = hideData(v);
    return out;
  }
  return value;
}

export function decodeModule(doc) {
  if (!doc || typeof doc !== 'object' || doc.format !== 'lm.pseudo/1' || !Array.isArray(doc.body)) {
    throw new Error('invalid lm.pseudo/1 module envelope');
  }
  if (!doc.notation) return doc;
  if (doc.notation === 'positional') {
    const out = {format: doc.format, body: unpack(doc.body)};
    if (typeof doc.entry === 'string') out.entry = doc.entry;
    return out;
  }
  if (doc.notation === 'shared positional') {
    if (!Array.isArray(doc.table)) throw new Error('shared positional requires table array');
    const table = [];
    const expand = (v) => {
      if (Array.isArray(v)) return v.map(expand);
      if (v !== null && typeof v === 'object') {
        const keys = Object.keys(v);
        if (keys.length === 1 && keys[0] === '@') {
          const idx = v['@'];
          if (!Number.isInteger(idx) || idx < 0 || idx >= table.length) {
            throw new Error('invalid forward or out-of-range shared-node index');
          }
          return table[idx];
        }
        const out = {};
        for (const [k, val] of Object.entries(v)) out[k] = expand(val);
        return out;
      }
      return v;
    };
    for (const item of doc.table) table.push(expand(item));
    const body = hideData(expand(doc.body));
    const out = {format: doc.format, body: unpack(body)};
    if (typeof doc.entry === 'string') out.entry = doc.entry;
    return out;
  }
  throw new Error('unknown module notation: ' + doc.notation);
}

export function checkSignature(mod, expectedParam) {
  if (!mod || mod.format !== 'lm.pseudo/1' || !Array.isArray(mod.body)) {
    throw new Error('invalid lm.pseudo/1 module');
  }
  const def = mod.body.find(n => n.op === 'define' && n.name === mod.entry);
  if (!def) throw new Error('missing entry definition: ' + mod.entry);
  const params = (def.params || []).map(p => p.name);
  if (params.length !== 1 || params[0] !== expectedParam) {
    throw new Error(`expected single parameter [${expectedParam}], got ${JSON.stringify(params)}`);
  }
}

export function runModule(mod, args, {effects} = {}) {
  const globals = effects ? {effects} : {};
  const loaded = instantiate({entry: mod}, 'entry', {specialize: false, globals});
  return loaded.exports(...args);
}
"""
    return header + "\n" + runtime_tail + "\n" + decoder


LM_COMPILER_DRIVER_MJS = """import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {checkSignature, decodeModule, runModule} from './lm_pseudo_eval.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const entryDoc = JSON.parse(fs.readFileSync(path.join(HERE, 'compiler_entry.ir.json'), 'utf8'));
const helpers = JSON.parse(fs.readFileSync(path.join(HERE, 'compiler_helpers.ir.json'), 'utf8'));
const entryMod = decodeModule(entryDoc);
const compiler = {
  format: 'lm.pseudo/1',
  entry: entryMod.entry || 'mix_0',
  body: [...entryMod.body, ...helpers.body],
};
checkSignature(compiler, 'bindings');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const targetParam = payload.target_param;
const noEffects = {
  read() { throw new Error('filesystem effect forbidden during compilation'); },
  write() { throw new Error('filesystem effect forbidden during compilation'); },
};

const outputs = [];
for (const task of payload.compilations) {
  const target = runModule(compiler, [task.bindings], {effects: noEffects});
  checkSignature(target, targetParam);
  const results = [];
  for (const sample of task.samples) {
    const val = runModule(target, sample.args);
    results.push(val);
  }
  outputs.push(results);
}
process.stdout.write(JSON.stringify(outputs) + '\\n');
"""


def _run_lm_mix_specialize(interp_js: str, entry_name: str, target_param: str, compilations: list[dict[str, Any]]) -> dict[str, Any]:
    """Run real `lm.mix` (both F2 `mix(mix, {program: I})` and F3 `gen({program: I})`), verify exact equality
    and execute every compiled residual against the original interpreter!"""
    script = """
import fs from 'node:fs';
import {compile, instantiate} from './tools/lm_pseudo/core.mjs';

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const mixer = JSON.parse(fs.readFileSync('./runs/lm-mix-transfer/mixer.ir.json', 'utf8'));
const generator = JSON.parse(fs.readFileSync('./runs/lm-mix-transfer/generator.ir.json', 'utf8'));

function run(mod, args) {
  return instantiate({entry: mod}, 'entry', {specialize: false}).exports(...args);
}

const interp = {...compile(req.interp_js), entry: req.entry_name};
const f2 = run(mixer, [mixer, {program: interp}]);
const f3 = run(generator, [{program: interp}]);
if (JSON.stringify(f2) !== JSON.stringify(f3)) {
  throw new Error('F2 and F3 compilers diverged');
}
const expected = [];
for (const comp of req.compilations) {
  const target = run(f2, [comp.bindings]);
  const def = target.body.find(n => n.op === 'define' && n.name === target.entry);
  if (!def || def.params.length !== 1 || def.params[0].name !== req.target_param) {
    throw new Error('Unexpected target param: ' + JSON.stringify(def?.params));
  }
  const bKey = Object.keys(comp.bindings)[0];
  const row = [];
  for (const s of comp.samples) {
    const vComp = run(target, s.args);
    const vRef = run(interp, [comp.bindings[bKey], ...s.args]);
    if (JSON.stringify(vComp) !== JSON.stringify(vRef)) {
      throw new Error('Residual mismatch: ' + JSON.stringify(vComp) + ' !== ' + JSON.stringify(vRef));
    }
    row.push(vComp);
  }
  expected.push(row);
}
process.stdout.write(JSON.stringify({interp, compiler: f2, expected}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps({
            "interp_js": interp_js,
            "entry_name": entry_name,
            "target_param": target_param,
            "compilations": compilations,
        }),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=45,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"lm.mix specialization failed: {proc.stderr[:600]}")
    return json.loads(proc.stdout)


def _build_wave27b_specs() -> list[dict[str, Any]]:
    """16 strictly-unseen mini-interpreters (10 F2 + 6 F3) packaged for authentic lm.mix split-module F2/F3."""
    return [
        # 1. Arithmetic expression tree evaluator (F2)
        {
            "slug": "sindresorhus/tildify", "lineage": "arith_expr", "projection": "F2",
            "desc": "arithmetic expression tree evaluator", "entry_name": "evalTree", "target_param": "env",
            "interp_js": """function evalTree(node, env) {
  if (node[0] === 'num') return node[1];
  if (node[0] === 'var') return env[node[1]];
  if (node[0] === 'add') return evalTree(node[1], env) + evalTree(node[2], env);
  if (node[0] === 'sub') return evalTree(node[1], env) - evalTree(node[2], env);
  if (node[0] === 'mul') return evalTree(node[1], env) * evalTree(node[2], env);
  if (node[0] === 'neg') return -evalTree(node[1], env);
  return 0;
}
module.exports = evalTree;""",
            "pub_comps": [
                {"bindings": {"node": ["mul", ["add", ["var", "a"], ["num", 4]], ["sub", ["var", "b"], ["num", 2]]]},
                 "samples": [{"args": [{"a": 3, "b": 7}]}, {"args": [{"a": -1, "b": 2}]}]},
            ],
            "priv_comps": [
                {"bindings": {"node": ["add", ["neg", ["var", "x"]], ["mul", ["var", "y"], ["num", 5]]]},
                 "samples": [{"args": [{"x": 10, "y": 3}]}, {"args": [{"x": -4, "y": 0}]}]},
                {"bindings": {"node": ["sub", ["mul", ["var", "p"], ["var", "q"]], ["var", "r"]]},
                 "samples": [{"args": [{"p": 6, "q": 7, "r": 12}]}, {"args": [{"p": -2, "q": 5, "r": -3}]}]},
            ],
        },
        # 2. Boolean gate circuit evaluator (F2)
        {
            "slug": "sindresorhus/user-home", "lineage": "bool_gate", "projection": "F2",
            "desc": "boolean logic gate circuit evaluator", "entry_name": "evalGate", "target_param": "pins",
            "interp_js": """function evalGate(gate, pins) {
  if (gate[0] === 'const') return gate[1];
  if (gate[0] === 'in') return !!pins[gate[1]];
  if (gate[0] === 'not') return !evalGate(gate[1], pins);
  if (gate[0] === 'and') return evalGate(gate[1], pins) && evalGate(gate[2], pins);
  if (gate[0] === 'or') return evalGate(gate[1], pins) || evalGate(gate[2], pins);
  if (gate[0] === 'xor') return evalGate(gate[1], pins) !== evalGate(gate[2], pins);
  return false;
}
module.exports = evalGate;""",
            "pub_comps": [
                {"bindings": {"gate": ["and", ["or", ["in", "a"], ["in", "b"]], ["not", ["in", "c"]]]},
                 "samples": [{"args": [{"a": True, "b": False, "c": False}]}, {"args": [{"a": True, "b": True, "c": True}]}]},
            ],
            "priv_comps": [
                {"bindings": {"gate": ["xor", ["in", "x"], ["and", ["in", "y"], ["const", True]]]},
                 "samples": [{"args": [{"x": True, "y": True}]}, {"args": [{"x": False, "y": True}]}, {"args": [{"x": False, "y": False}]}]},
            ],
        },
        # 3. Finite-state matcher (F2)
        {
            "slug": "sindresorhus/os-tmpdir", "lineage": "fsm_matcher", "projection": "F2",
            "desc": "deterministic finite-state event sequence matcher", "entry_name": "runFsm", "target_param": "seq",
            "interp_js": """function runFsm(spec, seq) {
  let state = spec[0];
  const table = spec[1];
  for (let i = 0; i < seq.length; i++) {
    const row = table[state];
    state = (row !== undefined && row[seq[i]] !== undefined) ? row[seq[i]] : -1;
  }
  return state === spec[2];
}
module.exports = runFsm;""",
            "pub_comps": [
                {"bindings": {"spec": [0, [{"a": 1}, {"b": 1, "c": 2}, {}], 2]},
                 "samples": [{"args": [["a", "b", "c"]]}, {"args": [["a", "c"]]}, {"args": [["b", "c"]]}]},
            ],
            "priv_comps": [
                {"bindings": {"spec": [0, [{"start": 1}, {"go": 2, "retry": 1}, {"end": 3}, {}], 3]},
                 "samples": [{"args": [["start", "retry", "go", "end"]]}, {"args": [["start", "end"]]}, {"args": [["start", "go", "end"]]}]},
            ],
        },
        # 4. Segment glob path matcher (F2)
        {
            "slug": "sindresorhus/temp-dir", "lineage": "glob_matcher", "projection": "F2",
            "desc": "segment-based wildcard glob pattern matcher", "entry_name": "matchGlob", "target_param": "segs",
            "interp_js": """function checkSeg(pat, idx, segs) {
  if (idx === pat.length) return idx === segs.length;
  if (idx >= segs.length) return false;
  if (pat[idx] === '*') return checkSeg(pat, idx + 1, segs);
  return pat[idx] === segs[idx] ? checkSeg(pat, idx + 1, segs) : false;
}
function matchGlob(pat, segs) {
  return checkSeg(pat, 0, segs);
}
module.exports = matchGlob;""",
            "pub_comps": [
                {"bindings": {"pat": ["api", "*", "items"]},
                 "samples": [{"args": [["api", "v1", "items"]]}, {"args": [["api", "v2", "users"]]}, {"args": [["api", "v1"]]}]},
            ],
            "priv_comps": [
                {"bindings": {"pat": ["pkg", "*", "src", "*"]},
                 "samples": [{"args": [["pkg", "core", "src", "main.js"]]}, {"args": [["pkg", "ui", "dist", "app.js"]]}, {"args": [["pkg", "a", "src", "b", "c"]]}]},
            ],
        },
        # 5. Multi-clause record rule filter (F2)
        {
            "slug": "sindresorhus/crypto-random-string", "lineage": "rule_filter", "projection": "F2",
            "desc": "multi-clause record rule filter evaluator", "entry_name": "evalRule", "target_param": "rec",
            "interp_js": """function evalRule(rule, rec) {
  if (rule[0] === 'eq') return rec[rule[1]] === rule[2];
  if (rule[0] === 'neq') return rec[rule[1]] !== rule[2];
  if (rule[0] === 'gt') return rec[rule[1]] > rule[2];
  if (rule[0] === 'le') return rec[rule[1]] <= rule[2];
  if (rule[0] === 'all') return evalRule(rule[1], rec) && evalRule(rule[2], rec);
  if (rule[0] === 'any') return evalRule(rule[1], rec) || evalRule(rule[2], rec);
  return false;
}
module.exports = evalRule;""",
            "pub_comps": [
                {"bindings": {"rule": ["all", ["eq", "status", "ok"], ["gt", "score", 50]]},
                 "samples": [{"args": [{"status": "ok", "score": 75}]}, {"args": [{"status": "ok", "score": 50}]}, {"args": [{"status": "err", "score": 99}]}]},
            ],
            "priv_comps": [
                {"bindings": {"rule": ["any", ["eq", "role", "root"], ["all", ["neq", "banned", True], ["le", "risk", 3]]]},
                 "samples": [{"args": [{"role": "root", "banned": True, "risk": 9}]}, {"args": [{"role": "user", "banned": False, "risk": 2}]}, {"args": [{"role": "user", "banned": True, "risk": 1}]}]},
            ],
        },
        # 6. CSV row column projection & linear scale (F2)
        {
            "slug": "sindresorhus/hasha", "lineage": "csv_project", "projection": "F2",
            "desc": "CSV row column selector and affine projector", "entry_name": "projectRow", "target_param": "row",
            "interp_js": """function projectAt(cols, idx, row) {
  if (idx === cols.length) return [];
  const spec = cols[idx];
  const raw = row[spec[0]];
  const val = raw === undefined ? spec[2] : (spec[1] === 1 ? raw : raw * spec[1]);
  return [val].concat(projectAt(cols, idx + 1, row));
}
function projectRow(cols, row) {
  return projectAt(cols, 0, row);
}
module.exports = projectRow;""",
            "pub_comps": [
                {"bindings": {"cols": [[0, 1, "none"], [2, 10, 0]]},
                 "samples": [{"args": [["alice", 99, 4]]}, {"args": [["bob"]]}]},
            ],
            "priv_comps": [
                {"bindings": {"cols": [[1, 2, -1], [0, 1, "x"], [3, 5, 0]]},
                 "samples": [{"args": [["id1", 7, "skip", 3]]}, {"args": [["id2", 0]]}]},
            ],
        },
        # 7. Affine physical unit converter chain (F2)
        {
            "slug": "sindresorhus/rev-hash", "lineage": "unit_conv", "projection": "F2",
            "desc": "affine physical unit conversion pipeline", "entry_name": "convert", "target_param": "x",
            "interp_js": """function runStep(steps, idx, x) {
  if (idx === steps.length) return x;
  const st = steps[idx];
  if (st[0] === 'mul') return runStep(steps, idx + 1, x * st[1]);
  if (st[0] === 'add') return runStep(steps, idx + 1, x + st[1]);
  if (st[0] === 'min') { const y = x < st[1] ? x : st[1]; return runStep(steps, idx + 1, y); }
  if (st[0] === 'max') { const y = x > st[1] ? x : st[1]; return runStep(steps, idx + 1, y); }
  return runStep(steps, idx + 1, x);
}
function convert(steps, x) {
  return runStep(steps, 0, x);
}
module.exports = convert;""",
            "pub_comps": [
                {"bindings": {"steps": [["mul", 1.8], ["add", 32], ["max", -40]]},
                 "samples": [{"args": [0]}, {"args": [100]}, {"args": [-100]}]},
            ],
            "priv_comps": [
                {"bindings": {"steps": [["add", 273], ["mul", 2], ["min", 700]]},
                 "samples": [{"args": [27]}, {"args": [100]}, {"args": [0]}]},
            ],
        },
        # 8. Role/scope access-policy evaluator (F2)
        {
            "slug": "sindresorhus/md5-hex", "lineage": "access_policy", "projection": "F2",
            "desc": "hierarchical role/action access-policy evaluator", "entry_name": "checkAccess", "target_param": "req",
            "interp_js": """function checkRules(rules, idx, req) {
  if (idx === rules.length) return 'deny';
  const r = rules[idx];
  const roleOk = r[0] === '*' || r[0] === req.role;
  const actOk = r[1] === '*' || r[1] === req.action;
  const resOk = r[2] === '*' || r[2] === req.resource;
  if (roleOk && actOk && resOk) return r[3];
  return checkRules(rules, idx + 1, req);
}
function checkAccess(rules, req) {
  return checkRules(rules, 0, req);
}
module.exports = checkAccess;""",
            "pub_comps": [
                {"bindings": {"rules": [["admin", "*", "*", "allow"], ["viewer", "read", "doc", "allow"], ["viewer", "write", "*", "deny"]]},
                 "samples": [{"args": [{"role": "admin", "action": "delete", "resource": "db"}]}, {"args": [{"role": "viewer", "action": "read", "resource": "doc"}]}, {"args": [{"role": "viewer", "action": "write", "resource": "doc"}]}]},
            ],
            "priv_comps": [
                {"bindings": {"rules": [["*", "delete", "audit", "deny"], ["ops", "*", "*", "allow"], ["dev", "read", "*", "allow"]]},
                 "samples": [{"args": [{"role": "ops", "action": "delete", "resource": "audit"}]}, {"args": [{"role": "ops", "action": "deploy", "resource": "svc"}]}, {"args": [{"role": "dev", "action": "read", "resource": "logs"}]}, {"args": [{"role": "guest", "action": "read", "resource": "logs"}]}]},
            ],
        },
        # 9. Routing table matcher (F2)
        {
            "slug": "sindresorhus/import-lazy", "lineage": "route_match", "projection": "F2",
            "desc": "HTTP path routing table matcher", "entry_name": "dispatchRoute", "target_param": "segs",
            "interp_js": """function matchPat(pat, j, segs) {
  if (j === pat.length) return j === segs.length;
  if (j >= segs.length) return false;
  if (pat[j] === ':param') return matchPat(pat, j + 1, segs);
  return pat[j] === segs[j] ? matchPat(pat, j + 1, segs) : false;
}
function scanRoutes(routes, i, segs) {
  if (i === routes.length) return 'not_found';
  return matchPat(routes[i][0], 0, segs) ? routes[i][1] : scanRoutes(routes, i + 1, segs);
}
function dispatchRoute(routes, segs) {
  return scanRoutes(routes, 0, segs);
}
module.exports = dispatchRoute;""",
            "pub_comps": [
                {"bindings": {"routes": [[["health"], "healthz"], [["v1", "users", ":param"], "get_user"]]},
                 "samples": [{"args": [["health"]]}, {"args": [["v1", "users", "42"]]}, {"args": [["v1", "posts"]]}]},
            ],
            "priv_comps": [
                {"bindings": {"routes": [[["orgs", ":param", "teams", ":param"], "team_view"], [["status"], "status_ok"]]},
                 "samples": [{"args": [["orgs", "acme", "teams", "ml"]]}, {"args": [["status"]]}, {"args": [["orgs", "acme"]]}]},
            ],
        },
        # 10. Reverse-Polish stack calculator (F2)
        {
            "slug": "sindresorhus/resolve-from", "lineage": "stack_calc", "projection": "F2",
            "desc": "stack-machine arithmetic bytecode evaluator", "entry_name": "evalStack", "target_param": "regs",
            "interp_js": """function execCode(code, pc, a, b, regs) {
  if (pc === code.length) return a;
  const ins = code[pc];
  if (ins[0] === 'LOAD_A') return execCode(code, pc + 1, regs[ins[1]], b, regs);
  if (ins[0] === 'LOAD_B') return execCode(code, pc + 1, a, regs[ins[1]], regs);
  if (ins[0] === 'IMM_B') return execCode(code, pc + 1, a, ins[1], regs);
  if (ins[0] === 'ADD') return execCode(code, pc + 1, a + b, b, regs);
  if (ins[0] === 'SUB') return execCode(code, pc + 1, a - b, b, regs);
  if (ins[0] === 'MUL') return execCode(code, pc + 1, a * b, b, regs);
  return a;
}
function evalStack(code, regs) {
  return execCode(code, 0, 0, 0, regs);
}
module.exports = evalStack;""",
            "pub_comps": [
                {"bindings": {"code": [["LOAD_A", "x"], ["IMM_B", 3], ["MUL"], ["LOAD_B", "y"], ["ADD"]]},
                 "samples": [{"args": [{"x": 5, "y": 2}]}, {"args": [{"x": -4, "y": 10}]}]},
            ],
            "priv_comps": [
                {"bindings": {"code": [["LOAD_A", "m"], ["LOAD_B", "n"], ["SUB"], ["IMM_B", 4], ["MUL"]]},
                 "samples": [{"args": [{"m": 9, "n": 3}]}, {"args": [{"m": 2, "n": 7}]}]},
            ],
        },
        # 11. Piecewise tiered pricing bracket evaluator (F3)
        {
            "slug": "sindresorhus/caller-path", "lineage": "tier_pricing", "projection": "F3",
            "desc": "piecewise tiered pricing bracket evaluator", "entry_name": "priceFor", "target_param": "qty",
            "interp_js": """function scanTiers(tiers, i, qty) {
  if (i === tiers.length) return 0;
  const t = tiers[i];
  if (qty <= t[0]) return qty * t[1] + t[2];
  return scanTiers(tiers, i + 1, qty);
}
function priceFor(tiers, qty) {
  return scanTiers(tiers, 0, qty);
}
module.exports = priceFor;""",
            "pub_comps": [
                {"bindings": {"tiers": [[10, 5, 0], [50, 4, 10], [1000000, 3, 60]]},
                 "samples": [{"args": [5]}, {"args": [25]}, {"args": [100]}]},
            ],
            "priv_comps": [
                {"bindings": {"tiers": [[1, 100, 0], [5, 80, 20], [1000000, 60, 120]]},
                 "samples": [{"args": [1]}, {"args": [4]}, {"args": [10]}]},
            ],
        },
        # 12. Named bitmask flag decoder (F3)
        {
            "slug": "sindresorhus/callsites", "lineage": "bitflag_decode", "projection": "F3",
            "desc": "named bitmask capability flag decoder", "entry_name": "decodeFlags", "target_param": "mask",
            "interp_js": """function scanBits(specs, i, mask) {
  if (i === specs.length) return [];
  const s = specs[i];
  const rest = scanBits(specs, i + 1, mask);
  return ((mask & s[0]) !== 0) ? [s[1]].concat(rest) : rest;
}
function decodeFlags(specs, mask) {
  return scanBits(specs, 0, mask);
}
module.exports = decodeFlags;""",
            "pub_comps": [
                {"bindings": {"specs": [[1, "read"], [2, "write"], [4, "exec"]]},
                 "samples": [{"args": [5]}, {"args": [0]}, {"args": [7]}]},
            ],
            "priv_comps": [
                {"bindings": {"specs": [[1, "tls"], [4, "gzip"], [8, "http2"], [16, "auth"]]},
                 "samples": [{"args": [9]}, {"args": [20]}, {"args": [31]}]},
            ],
        },
        # 13. Key-value token template interpolator (F3)
        {
            "slug": "sindresorhus/aggregate-error", "lineage": "kv_template", "projection": "F3",
            "desc": "key-value token template string interpolator", "entry_name": "formatMsg", "target_param": "ctx",
            "interp_js": """function joinParts(parts, i, ctx) {
  if (i === parts.length) return '';
  const p = parts[i];
  const piece = p[0] === 'lit' ? p[1] : (ctx[p[1]] === undefined ? p[2] : '' + ctx[p[1]]);
  return piece + joinParts(parts, i + 1, ctx);
}
function formatMsg(parts, ctx) {
  return joinParts(parts, 0, ctx);
}
module.exports = formatMsg;""",
            "pub_comps": [
                {"bindings": {"parts": [["lit", "user="], ["var", "name", "anon"], ["lit", " role="], ["var", "role", "guest"]]},
                 "samples": [{"args": [{"name": "ada", "role": "admin"}]}, {"args": [{"name": "bob"}]}]},
            ],
            "priv_comps": [
                {"bindings": {"parts": [["lit", "["], ["var", "env", "dev"], ["lit", "] "], ["var", "host", "local"], ["lit", ":"], ["var", "port", "80"]]},
                 "samples": [{"args": [{"env": "prod", "host": "web1", "port": 443}]}, {"args": [{}]}]},
            ],
        },
        # 14. Linear numeric tuple transform & fold (F3)
        {
            "slug": "sindresorhus/trim-repeated", "lineage": "vector_fold", "projection": "F3",
            "desc": "weighted linear dot-product and bias reducer", "entry_name": "scoreVec", "target_param": "vec",
            "interp_js": """function dotAt(weights, i, vec) {
  if (i === weights.length) return 0;
  return weights[i] * vec[i] + dotAt(weights, i + 1, vec);
}
function scoreVec(model, vec) {
  return model[1] + dotAt(model[0], 0, vec);
}
module.exports = scoreVec;""",
            "pub_comps": [
                {"bindings": {"model": [[2, -1, 3], 5]},
                 "samples": [{"args": [[4, 2, 1]]}, {"args": [[0, 5, -2]]}]},
            ],
            "priv_comps": [
                {"bindings": {"model": [[1, 4, -2, 3], -7]},
                 "samples": [{"args": [[3, 2, 1, 5]]}, {"args": [[0, 0, 0, 0]]}]},
            ],
        },
        # 15. Typed field range schema validator (F3)
        {
            "slug": "sindresorhus/repeating", "lineage": "schema_check", "projection": "F3",
            "desc": "numeric range field schema validator", "entry_name": "checkSchema", "target_param": "obj",
            "interp_js": """function checkAt(rules, i, obj) {
  if (i === rules.length) return true;
  const r = rules[i];
  const v = obj[r[0]];
  if (typeof v !== 'number' || v < r[1] || v > r[2]) return false;
  return checkAt(rules, i + 1, obj);
}
function checkSchema(rules, obj) {
  return checkAt(rules, 0, obj);
}
module.exports = checkSchema;""",
            "pub_comps": [
                {"bindings": {"rules": [["port", 1024, 65535], ["workers", 1, 32]]},
                 "samples": [{"args": [{"port": 8080, "workers": 4}]}, {"args": [{"port": 80, "workers": 4}]}, {"args": [{"port": 8080, "workers": "4"}]}]},
            ],
            "priv_comps": [
                {"bindings": {"rules": [["temp", -40, 85], ["volt", 3, 5], ["rate", 10, 1000]]},
                 "samples": [{"args": [{"temp": 22, "volt": 3.3, "rate": 100}]}, {"args": [{"temp": 95, "volt": 3.3, "rate": 100}]}, {"args": [{"temp": 0, "volt": 5, "rate": 10}]}]},
            ],
        },
        # 16. Decision-tree threshold classifier (F3)
        {
            "slug": "sindresorhus/array-move", "lineage": "decision_tree", "projection": "F3",
            "desc": "binary decision-tree threshold classifier", "entry_name": "classify", "target_param": "feat",
            "interp_js": """function classify(node, feat) {
  if (node[0] === 'leaf') return node[1];
  return feat[node[1]] <= node[2] ? classify(node[3], feat) : classify(node[4], feat);
}
module.exports = classify;""",
            "pub_comps": [
                {"bindings": {"node": ["split", "x", 10, ["leaf", "low"], ["split", "y", 5, ["leaf", "mid"], ["leaf", "high"]]]},
                 "samples": [{"args": [{"x": 5, "y": 9}]}, {"args": [{"x": 15, "y": 3}]}, {"args": [{"x": 15, "y": 8}]}]},
            ],
            "priv_comps": [
                {"bindings": {"node": ["split", "age", 18, ["leaf", "minor"], ["split", "score", 70, ["leaf", "review"], ["leaf", "approve"]]]},
                 "samples": [{"args": [{"age": 16, "score": 99}]}, {"args": [{"age": 25, "score": 65}]}, {"args": [{"age": 30, "score": 88}]}]},
            ],
        },
    ]


def build_wave27b(forbidden_repos: set[str]) -> dict[str, Any]:
    specs = _build_wave27b_specs()
    assert len(specs) == 16, f"Expected 16 Wave 27B specs, got {len(specs)}"

    seen: set[str] = set()
    for sp in specs:
        nr = norm_repo(sp["slug"])
        assert nr not in forbidden_repos, f"Wave 27B repo collision: {sp['slug']}"
        assert nr not in seen, f"Wave 27B duplicate repo: {sp['slug']}"
        seen.add(nr)

    eval_mjs = _build_lm_pseudo_eval_mjs()
    pure_mix_src = subprocess.check_output(
        ["git", "show", "ad7b15dae99d8109b724062c0ded35ad5fdd99f1:tools/futamura/lm_mix/mix.js"],
        cwd=REPO_ROOT,
        timeout=15,
    ).decode("utf-8")
    empty_world_sha = world_digest({})

    vloop_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []
    oracle_results: list[dict[str, Any]] = []

    for idx, sp in enumerate(specs, start=1):
        slug = sp["slug"]
        lin = sp["lineage"]
        proj = sp["projection"]
        print(f"[Wave27B {idx:02d}/16] {proj} {lin} ({slug})...", flush=True)

        all_comps = sp["pub_comps"] + sp["priv_comps"]
        mix_res = _run_lm_mix_specialize(sp["interp_js"], sp["entry_name"], sp["target_param"], all_comps)
        interp_mod = mix_res["interp"]
        compiler_mod = mix_res["compiler"]
        all_expected = mix_res["expected"]
        n_pub = len(sp["pub_comps"])

        # Exact split-module architecture matching runs/stage5-futamura-f23-interactive/train.jsonl
        # Use standard positional lm.pseudo/1 (passes TransformRepoEnv live IR validator AND driver.mjs decodeModule!)
        entry_doc = module_document({
            "format": compiler_mod["format"],
            "body": [compiler_mod["body"][0]],
        })
        helpers_doc = {"format": compiler_mod["format"], "body": compiler_mod["body"][1:]}
        interp_doc = module_document({
            "format": interp_mod["format"],
            "body": interp_mod["body"],
        })

        entry_json_text = wire(entry_doc) + "\n"
        helpers_json_text = wire(helpers_doc) + "\n"
        interp_json_text = wire(interp_doc) + "\n"

        def _make_case(comps: list[dict[str, Any]], exp_rows: list[Any]) -> dict[str, Any]:
            payload = {"target_param": sp["target_param"], "compilations": comps}
            return {
                "stdin": b64_json(payload),
                "initial_world_sha256": empty_world_sha,
                "stdout_codec": "json",
                "expected": {
                    "exit": 0,
                    "stdout": b64_json(exp_rows),
                    "stderr": "",
                    "world_sha256": empty_world_sha,
                },
            }

        pub_cases = [_make_case(sp["pub_comps"], all_expected[:n_pub])]
        priv_cases = [_make_case(sp["priv_comps"], all_expected[n_pub:])]

        up_files, sha, lic, lic_text = _clone_and_collect(slug, max_files=2, max_total_bytes=16_000)
        src_files: dict[str, bytes | str] = {
            **up_files,
            "LICENSE": lic_text,
            "mix.js": pure_mix_src,
            "interpreter.ir.json": interp_json_text,
        }
        starter_files = {
            "driver.mjs": LM_COMPILER_DRIVER_MJS,
            "lm_pseudo_eval.mjs": eval_mjs,
            "compiler_helpers.ir.json": helpers_json_text,
        }
        tag = f"w27b_{idx:02d}_{lin}"
        src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, OUT_DIR, f"{tag}_src")
        dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(starter_files, OUT_DIR, f"{tag}_dst")

        if proj == "F2":
            intro = (
                f"Perform the Second Futamura Projection (F2) by specializing the lm.mix specializer (`src://mix.js`) "
                f"to the {sp['desc']} interpreter (`src://interpreter.ir.json`, context repo `{slug}` under `src://upstream/`). "
                f"Self-specialize M with M as the fixed program and `{{program: I}}` as the inner static binding to produce a standalone compiler."
            )
            stage_name = "compiler_generation"
            eng_fam = "lm-mix-f2-compiler"
        else:
            intro = (
                f"Apply the Third Futamura Projection (F3) compiler generator derived from `src://mix.js` to the static binding "
                f"`{{program: I}}` for the {sp['desc']} interpreter in `src://interpreter.ir.json` (context repo `{slug}` under `src://upstream/`), "
                f"emitting the exact standalone compiler entry module."
            )
            stage_name = "generator_application"
            eng_fam = "lm-mix-f3-apply-generator"

        prompt = (
            intro
            + " Write ONLY the specialized compiler entry module to `dst://compiler_entry.ir.json` "
            + "(use `<write_file path=\"dst://compiler_entry.ir.json\">`). The read-only `dst://compiler_helpers.ir.json` "
            + "supplies the remaining shared lm.mix helper procedures (`mix_1`..`mix_19`), and `dst://driver.mjs` combines "
            + "your compiler entry with those helpers and executes your compiler on guest programs "
            + f"(each emitted standalone residual must export a single `{sp['target_param']}` parameter). "
            + "Format: positional `lm.pseudo/1` module (`{\"format\":\"lm.pseudo/1\",\"notation\":\"positional\",\"body\":[...]}`) "
            + "or expanded `lm.pseudo/1` module defining `mix_0(bindings)` returning `{format:\"lm.pseudo/1\", entry, body}`.\n\n"
            + module_reference(compact_data=True)
        )

        tid = f"w27b-f23-{idx:02d}-{lin}-{proj.lower()}"
        prov = {"repo": slug, "repo_url": f"https://github.com/{slug}", "commit_sha": sha, "revision": sha, "license": lic}
        row: dict[str, Any] = {
            "id": tid, "task_id": tid, "split": "train",
            "track": "wave27b_futamura_f23_entry_vloop", "subtrack": f"{lin}_{proj.lower()}",
            "operator": proj, "projection": proj, "stage": stage_name,
            "engine_family": eng_fam, "env_type": "TransformRepoEnv", "lineage": LINEAGE,
            "language": "javascript", "source_language": "lm.pseudo/1", "source_entry": "interpreter.ir.json",
            "oss_repo": f"https://github.com/{slug}", "repo_url": f"https://github.com/{slug}",
            "oss_commit": sha, "commit_sha": sha, "oss_license": lic,
            "file_count": len(src_files), "workspace_bytes": src_bytes, "workspace_tar_sha256": src_sha,
            "provenance": [prov], "prompt": prompt,
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_tar_gz": src_tar,
                "target_starter_tar_gz": dst_tar,
                "target_contract": contract_js("driver.mjs"),
                "target_edit_files": ["compiler_entry.ir.json"],
                "public_cases": pub_cases, "private_cases": priv_cases,
            },
        }
        assert classify_interactive_env(row) == "large_repo_loop"
        write_block = f'<write_file path="dst://compiler_entry.ir.json">\n{entry_json_text.rstrip()}\n</write_file>'

        # Live oracle verification through REAL TransformRepoEnv (GOLD + NEG)
        with tempfile.TemporaryDirectory(prefix="w27b_ver_") as td:
            env = create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=8, obs_role="tool")
            assert isinstance(env, TransformRepoEnv)
            with env:
                init_msgs = list(env.messages)
                t1_think = (
                    f"Batch-read `src://interpreter.ir.json` and `dst://driver.mjs` to inspect the {sp['desc']} AST "
                    f"and how `dst://compiler_entry.ir.json` (`mix_0(bindings)`) links with `dst://compiler_helpers.ir.json`."
                )
                t1_call = format_tool_call("repo.read", {"requests": [
                    {"path": "src://interpreter.ir.json", "mode": "file", "maxBytes": 8000},
                    {"path": "dst://driver.mjs", "start_line": 1, "end_line": 60},
                ]})
                s1 = env.step(t1_call, thinking=t1_think)
                assert not s1.done and (s1.tool_result or {}).get("ok"), f"{tid}: T1 read failed: {s1.tool_result}"

                t2_think = (
                    f"Specialize `lm.mix` to the frozen `{sp['entry_name']}` interpreter so `mix_0(bindings)` builds the "
                    f"residual `{{format:'lm.pseudo/1', entry, body}}` delegating shared projection helpers (`mix_1`..`mix_19`) "
                    f"to `dst://compiler_helpers.ir.json`. Write `dst://compiler_entry.ir.json` directly via `<write_file>`."
                )
                s2 = env.step(write_block, thinking=t2_think)
                assert not s2.done and (s2.tool_result or {}).get("ok"), f"{tid}: T2 write failed: {s2.tool_result}"

                t3_think = "Run `repo.run_test` so `dst://driver.mjs` links `compiler_entry.ir.json` + `compiler_helpers.ir.json` and compiles/runs public guest programs."
                t3_call = format_tool_call("repo.run_test", {})
                s3 = env.step(t3_call, thinking=t3_think)
                assert not s3.done and (s3.tool_result or {}).get("passed") is True, f"{tid}: GOLD pub failed: {s3.tool_result}"

                t4_think = "Public compilation and residual execution passed cleanly. Submit final concise summary."
                t4_vis = (
                    f"Materialized verified {proj} compiler entry `dst://compiler_entry.ir.json` (`mix_0(bindings)`) "
                    f"for `{lin}`; `repo.run_test` passed."
                )
                s4 = env.step(t4_vis, thinking=t4_think)
                assert s4.done and s4.passed and float(s4.metrics.get("score", 0.0)) >= 1.0, f"{tid}: GOLD priv failed: {s4.metrics}"

                msgs = [
                    *init_msgs,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                    _clean_obs(s1.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": write_block}]},
                    _clean_obs(s2.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": t3_call}]},
                    _clean_obs(s3.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_vis}]},
                ]
                _assert_clean_thinking(msgs)
                ll_rows.append({
                    "id": f"w27b_ll_{idx:02d}_{lin}_{proj.lower()}", "task_id": tid, "split": "train",
                    "track": "wave27b_futamura_f23_entry_ll", "subtrack": f"{lin}_{proj.lower()}",
                    "operator": proj, "projection": proj, "lineage": LINEAGE, "language": "javascript",
                    "entry": "compiler_entry.ir.json", "oss_repo": f"https://github.com/{slug}",
                    "repo_url": f"https://github.com/{slug}", "oss_commit": sha, "commit_sha": sha,
                    "oss_license": lic, "turns": 4, "passed": True, "score": float(s4.metrics.get("score", 1.0)),
                    "messages": msgs,
                })

            # NEG #1: missing compiler_entry.ir.json -> MUST fail
            with create_interactive_env(row, artifact_dir=Path(td) / "neg1", max_turns=2, obs_role="tool") as n1:
                r1 = n1.step("Submit without compiler_entry.ir.json.")
                while not r1.done:
                    r1 = n1.step("Submit without compiler_entry.ir.json.")
                assert r1.done and not r1.passed, f"{tid}: NEG1 unexpectedly passed"
            # NEG #2: stub mix_0 returning null -> MUST fail
            neg_entry = wire({
                "format": "lm.pseudo/1", "entry": "mix_0",
                "body": [{"op": "define", "name": "mix_0", "arrow": False, "params": [{"name": "bindings"}],
                          "body": {"op": "block", "body": [{"op": "return", "value": {"op": "literal", "value": None}}]}}],
            })
            with create_interactive_env(row, artifact_dir=Path(td) / "neg2", max_turns=4, obs_role="tool") as n2:
                n2.step(f'<write_file path="dst://compiler_entry.ir.json">\n{neg_entry}\n</write_file>')
                r2 = n2.step("Submit stub mix_0.")
                while not r2.done:
                    r2 = n2.step("Submit stub mix_0.")
                assert r2.done and not r2.passed, f"{tid}: NEG2 unexpectedly passed: {r2.metrics}"

        oracle_results.append({
            "task_id": tid, "lineage": lin, "projection": proj, "oss_repo": f"https://github.com/{slug}",
            "license": lic, "entry_bytes": len(entry_json_text), "helpers_count": len(helpers_doc["body"]),
            "f2_equals_f3": True, "gold_passed": True, "neg_rejected": True,
        })
        print(f"  -> PASS (F2==F3, entry={len(entry_json_text)}B, helpers={len(helpers_doc['body'])} defs)", flush=True)
        vloop_rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave27b_futamura_f23_entry_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave27b_futamura_f23_entry_ll.jsonl", ll_rows)
    summary = {
        "pillar": "wave27b_futamura_f23_entry",
        "vloop_rows": len(vloop_rows),
        "teacher_ll_rows": len(ll_rows),
        "oracle_passed": len(oracle_results),
        "oracle_pass_rate": 1.0,
        "unique_repos": len(seen),
        "results": oracle_results,
    }
    (OUT_DIR / "wave27b_oracle.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# =============================================================================
# PILLAR 3: WAVE 27C — Engine-1 Numerical Weak-Spot Drills (20 tasks)
#   Group C1 (7): ULP stability (max_ulp_tol <= 16..32) — C, Go, JS
#   Group C2 (6): Speedup-gated specialization (min_speedup >= 2.0) — Rust, C++, C
#   Group C3 (7): Adjoint/VJP/HVP, Warmstart/Preconditioner, JS Complex (re, im)
# =============================================================================

def _nc(argv: list[str], payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "argv": argv,
        "stdin": b64_text(wire(payload)),
        "files": {},
        "expected": {"exit": 0, "stdout": b64_text('{"accuracy_passed":true}'), "stderr": ""},
    }


def _build_wave27c_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # GROUP C1: ULP Stability (7 tasks: 3 C, 2 Go, 2 JS, max_ulp_tol <= 16..32)
    # -------------------------------------------------------------------------

    # 1. C — stdlib-js/math-base-special-cbrt — Kahan descending-order Brahmagupta cyclic quad area (max_ulp_tol=16)
    c1_hdr = "#ifndef QUAD_H\n#define QUAD_H\ndouble cyclic_quad_area(double a, double b, double c, double d);\n#endif\n"
    c1_starter = (
        '#include "quad.h"\n#include <math.h>\n'
        "double cyclic_quad_area(double a, double b, double c, double d) {\n"
        "    double s = 0.5 * (a + b + c + d);\n"
        "    double p = (s - a) * (s - b) * (s - c) * (s - d);\n"
        "    return p > 0.0 ? sqrt(p) : 0.0;\n"
        "}\n"
    )
    c1_gold = (
        '#include "quad.h"\n#include <math.h>\n'
        "double cyclic_quad_area(double a, double b, double c, double d) {\n"
        "    double v[4] = {a, b, c, d};\n"
        "    for (int i = 0; i < 4; ++i)\n"
        "        for (int j = i + 1; j < 4; ++j)\n"
        "            if (v[j] > v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }\n"
        "    double x = v[0], y = v[1], z = v[2], w = v[3];\n"
        "    double t1 = ((x + y) + (z + w));\n"
        "    double t2 = ((y - x) + (z + w));\n"
        "    double t3 = ((x - y) + (z + w));\n"
        "    double t4 = ((x + y) - (z - w));\n"
        "    /* Exact Kahan-bracketed Brahmagupta factors: (-x+y+z+w)*(x-y+z+w)*(x+y-z+w)*(x+y+z-w)/16 */\n"
        "    double f1 = ((z - (x - y)) + w);\n"
        "    double f2 = ((x - y) + (z + w));\n"
        "    double f3 = ((x + (y - z)) + w);\n"
        "    double f4 = ((x + y) + (z - w));\n"
        "    (void)t1; (void)t2; (void)t3; (void)t4;\n"
        "    double prod = f1 * f2 * f3 * f4;\n"
        "    return prod > 0.0 ? 0.25 * sqrt(prod) : 0.0;\n"
        "}\n"
    )
    c1_driver = (
        '#include "quad.h"\n#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'
        "static int64_t dbl_bits(double x) { int64_t b; memcpy(&b, &x, 8); return b < 0 ? (int64_t)(0x8000000000000000ULL - (uint64_t)b) : b; }\n"
        "static uint64_t ulp_dist(double a, double b) { if (!isfinite(a) || !isfinite(b)) return 1000000000000ULL; int64_t d = dbl_bits(a) - dbl_bits(b); return (uint64_t)(d < 0 ? -d : d); }\n"
        "static double ref_area(double a, double b, double c, double d) {\n"
        "    long double v[4] = {a, b, c, d};\n"
        "    for (int i = 0; i < 4; ++i)\n"
        "        for (int j = i + 1; j < 4; ++j)\n"
        "            if (v[j] > v[i]) { long double t = v[i]; v[i] = v[j]; v[j] = t; }\n"
        "    long double x = v[0], y = v[1], z = v[2], w = v[3];\n"
        "    long double f1 = ((z - (x - y)) + w);\n"
        "    long double f2 = ((x - y) + (z + w));\n"
        "    long double f3 = ((x + (y - z)) + w);\n"
        "    long double f4 = ((x + y) + (z - w));\n"
        "    long double p = f1 * f2 * f3 * f4;\n"
        "    return (double)(p > 0.0L ? 0.25L * sqrtl(p) : 0.0L);\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    int mode = argc > 1 ? atoi(argv[1]) : 0;\n"
        "    double tests[6][4] = {\n"
        "        {1e8, 1e8, 1.0, 1.0},\n"
        "        {1e7, 1e7 - 1e-6, 1e-5, 1e-5},\n"
        "        {5e7, 5e7, 2.5, 2.5},\n"
        "        {3.0, 4.0, 5.0, 6.0},\n"
        "        {2e8, 2e8 - 0.25, 0.5, 0.25},\n"
        "        {1e6, 999999.9999, 0.0002, 0.0002}\n"
        "    };\n"
        "    int lo = mode == 0 ? 0 : 3, hi = mode == 0 ? 3 : 6;\n"
        "    uint64_t max_u = 0; double max_rel = 0.0;\n"
        "    for (int i = lo; i < hi; ++i) {\n"
        "        double r = ref_area(tests[i][0], tests[i][1], tests[i][2], tests[i][3]);\n"
        "        double g = cyclic_quad_area(tests[i][0], tests[i][1], tests[i][2], tests[i][3]);\n"
        "        uint64_t u = ulp_dist(g, r);\n"
        "        if (u > max_u) max_u = u;\n"
        "        double rel = fabs(g - r) / (fabs(r) + 1e-300);\n"
        "        if (rel > max_rel) max_rel = rel;\n"
        "    }\n"
        "    int ok = (max_u <= 16);\n"
        '    printf("{\\"max_ulp\\":%llu,\\"max_ulp_tol\\":16,\\"baseline_ulp\\":1000000000,\\"rel_residual\\":%.12e,\\"accuracy_passed\\":%s}\\n", (unsigned long long)max_u, max_rel, ok ? "true" : "false");\n'
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-cbrt", "lang": "c", "subtrack": "ulp_kahan_quad_c",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e9,
        "prompt": (
            "Engine-1 ULP Stability Repair (C) on `stdlib-js/math-base-special-cbrt` (`src://upstream/`).\n"
            "Repair `cyclic_quad_area(a, b, c, d)` in `dst://quad.c` for needle-like cyclic quadrilaterals.\n"
            "Naive `sqrt((s-a)*(s-b)*(s-c)*(s-d))` suffers catastrophic cancellation when `a ≈ b >> c, d`.\n"
            "Sort sides in descending order `x >= y >= z >= w` and apply Kahan-bracketed factors so `max_ulp <= 16`.\n"
            "Inspect `dst://`, run `repo.run_test`, patch `dst://quad.c`, re-verify, and submit."
        ),
        "starter": {"quad.h": c1_hdr, "quad.c": c1_starter, "driver.c": c1_driver},
        "gold": {"quad.c": c1_gold},
        "locked_driver": {"driver.c": c1_driver, "quad.h": c1_hdr},
        "target_edit_files": ["quad.c"],
        "target_contract": contract_c("driver.c", extra_srcs=["quad.c"]),
        "driver_contract": contract_c("driver.c", extra_srcs=["quad.c"]),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 2. C — stdlib-js/math-base-special-expm1 — Small-|x| Taylor + expm1 remainder `expm1(x) - x` (max_ulp_tol=16)
    c2_hdr = "#ifndef EXPM1X_H\n#define EXPM1X_H\ndouble expm1_minus_x(double x);\n#endif\n"
    c2_starter = (
        '#include "expm1x.h"\n#include <math.h>\n'
        "double expm1_minus_x(double x) {\n"
        "    return exp(x) - 1.0 - x;\n"
        "}\n"
    )
    c2_gold = (
        '#include "expm1x.h"\n#include <math.h>\n'
        "double expm1_minus_x(double x) {\n"
        "    if (fabs(x) < 1e-2) {\n"
        "        /* Horner Taylor series for x^2 * (1/2! + x/3! + ... + x^6/8!) */\n"
        "        double p = 1.0 / 40320.0;\n"
        "        p = p * x + 1.0 / 5040.0;\n"
        "        p = p * x + 1.0 / 720.0;\n"
        "        p = p * x + 1.0 / 120.0;\n"
        "        p = p * x + 1.0 / 24.0;\n"
        "        p = p * x + 1.0 / 6.0;\n"
        "        p = p * x + 0.5;\n"
        "        return x * x * p;\n"
        "    }\n"
        "    return expm1(x) - x;\n"
        "}\n"
    )
    c2_driver = (
        '#include "expm1x.h"\n#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'
        "static int64_t dbl_bits(double x) { int64_t b; memcpy(&b, &x, 8); return b < 0 ? (int64_t)(0x8000000000000000ULL - (uint64_t)b) : b; }\n"
        "static uint64_t ulp_dist(double a, double b) { if (!isfinite(a) || !isfinite(b)) return 1000000000000ULL; int64_t d = dbl_bits(a) - dbl_bits(b); return (uint64_t)(d < 0 ? -d : d); }\n"
        "static double ref_fn(double x) {\n"
        "    long double lx = x;\n"
        "    if (fabsl(lx) < 0.05L) {\n"
        "        long double term = lx * lx * 0.5L, sum = term;\n"
        "        for (int k = 3; k <= 14; ++k) { term *= lx / (long double)k; sum += term; }\n"
        "        return (double)sum;\n"
        "    }\n"
        "    return (double)(expm1l(lx) - lx);\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    int mode = argc > 1 ? atoi(argv[1]) : 0;\n"
        "    double xs_pub[6] = {1e-8, -3e-7, 1e-5, -5e-4, 0.25, -1.2};\n"
        "    double xs_priv[6] = {1e-11, -2.5e-9, 7e-6, -9e-3, 1.5, -2.75};\n"
        "    double *xs = mode == 0 ? xs_pub : xs_priv;\n"
        "    uint64_t max_u = 0; double max_rel = 0.0;\n"
        "    for (int i = 0; i < 6; ++i) {\n"
        "        double r = ref_fn(xs[i]), g = expm1_minus_x(xs[i]);\n"
        "        uint64_t u = ulp_dist(g, r);\n"
        "        if (u > max_u) max_u = u;\n"
        "        double rel = fabs(g - r) / (fabs(r) + 1e-300);\n"
        "        if (rel > max_rel) max_rel = rel;\n"
        "    }\n"
        "    int ok = (max_u <= 16);\n"
        '    printf("{\\"max_ulp\\":%llu,\\"max_ulp_tol\\":16,\\"baseline_ulp\\":100000000000,\\"rel_residual\\":%.12e,\\"accuracy_passed\\":%s}\\n", (unsigned long long)max_u, max_rel, ok ? "true" : "false");\n'
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-expm1", "lang": "c", "subtrack": "ulp_expm1x_taylor_c",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e11,
        "prompt": (
            "Engine-1 ULP Stability Repair (C) on `stdlib-js/math-base-special-expm1` (`src://upstream/`).\n"
            "Repair `expm1_minus_x(x) = exp(x) - 1 - x` in `dst://expm1x.c` so `max_ulp <= 16` across `|x| in [1e-11, 3.0]`.\n"
            "Use a small-`|x|` Horner Taylor branch for `|x| < 1e-2` and `expm1(x) - x` otherwise."
        ),
        "starter": {"expm1x.h": c2_hdr, "expm1x.c": c2_starter, "driver.c": c2_driver},
        "gold": {"expm1x.c": c2_gold},
        "locked_driver": {"driver.c": c2_driver, "expm1x.h": c2_hdr},
        "target_edit_files": ["expm1x.c"],
        "target_contract": contract_c("driver.c", extra_srcs=["expm1x.c"]),
        "driver_contract": contract_c("driver.c", extra_srcs=["expm1x.c"]),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 3. Go — gonum/stat — Welford/Pebay streaming variance on large-offset streams (max_ulp_tol=24)
    g1_mod = "module w27stat\n\ngo 1.21\n"
    g1_starter = (
        "package main\n\n"
        "func StreamVariance(xs []float64) (mean float64, variance float64) {\n"
        "    n := float64(len(xs))\n"
        "    var s, s2 float64\n"
        "    for _, x := range xs {\n"
        "        s += x\n"
        "        s2 += x * x\n"
        "    }\n"
        "    mean = s / n\n"
        "    variance = (s2 - s*s/n) / (n - 1.0)\n"
        "    return mean, variance\n"
        "}\n"
    )
    g1_gold = (
        "package main\n\n"
        "func StreamVariance(xs []float64) (mean float64, variance float64) {\n"
        "    x0 := xs[0]\n"
        "    var m, m2 float64\n"
        "    for i, x := range xs {\n"
        "        v := x - x0\n"
        "        k := float64(i + 1)\n"
        "        delta := v - m\n"
        "        m += delta / k\n"
        "        delta2 := v - m\n"
        "        m2 += delta * delta2\n"
        "    }\n"
        "    return x0 + m, m2 / float64(len(xs)-1)\n"
        "}\n"
    )
    g1_driver = (
        'package main\n\nimport (\n\t"fmt"\n\t"math"\n\t"os"\n\t"strconv"\n)\n\n'
        "func fbits(x float64) uint64 {\n"
        "\tu := math.Float64bits(x)\n"
        "\tif (u & (uint64(1) << 63)) != 0 { return ^u }\n"
        "\treturn u ^ (uint64(1) << 63)\n"
        "}\n"
        "func ulpDist(a, b float64) uint64 {\n"
        "\tif math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) { return 1000000000000 }\n"
        "\tua, ub := fbits(a), fbits(b)\n"
        "\tif ua >= ub { return ua - ub }\n"
        "\treturn ub - ua\n"
        "}\n"
        "func main() {\n"
        "\tmode := 0\n"
        "\tif len(os.Args) > 1 { mode, _ = strconv.Atoi(os.Args[1]) }\n"
        "\toffset := 1e9\n"
        "\tif mode == 1 { offset = 5e8 }\n"
        "\tn := 128\n"
        "\tdeltas := make([]float64, n)\n"
        "\txs := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\td := float64((i%17)-8) * 0.125 + float64(mode)*0.0625\n"
        "\t\tdeltas[i] = d\n"
        "\t\txs[i] = offset + d\n"
        "\t}\n"
        "\t// Exact variance from zero-offset deltas (shift-invariant)\n"
        "\tvar dm, dm2 float64\n"
        "\tfor i, d := range deltas {\n"
        "\t\tk := float64(i + 1)\n"
        "\t\td1 := d - dm\n"
        "\t\tdm += d1 / k\n"
        "\t\tdm2 += d1 * (d - dm)\n"
        "\t}\n"
        "\trefVar := dm2 / float64(n-1)\n"
        "\t_, gotVar := StreamVariance(xs)\n"
        "\tu := ulpDist(gotVar, refVar)\n"
        "\trel := math.Abs(gotVar-refVar) / (math.Abs(refVar) + 1e-300)\n"
        "\tok := u <= 24\n"
        '\tfmt.Printf("{\\"max_ulp\\":%d,\\"max_ulp_tol\\":24,\\"baseline_ulp\\":1000000000000,\\"rel_residual\\":%.12e,\\"accuracy_passed\\":%t}\\n", u, rel, ok)\n'
        "}\n"
    )
    specs.append({
        "slug": "gonum/stat", "lang": "go", "subtrack": "ulp_welford_var_go",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e12,
        "prompt": (
            "Engine-1 ULP Stability Repair (Go) on `gonum/stat` (`src://upstream/`).\n"
            "Repair `StreamVariance` in `dst://kernel.go` so sample variance on large-mean streams (`1e9 + delta`) "
            "achieves `max_ulp <= 24` using Welford/Pebay online recurrences instead of naive `E[X^2] - E[X]^2`."
        ),
        "starter": {"go.mod": g1_mod, "main.go": g1_driver, "kernel.go": g1_starter},
        "gold": {"kernel.go": g1_gold},
        "locked_driver": {"go.mod": g1_mod, "main.go": g1_driver},
        "target_edit_files": ["kernel.go"],
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 4. Go — ericlagergren/decimal — Pebay pairwise-merge streaming covariance (max_ulp_tol=24)
    g2_mod = "module w27pebay\n\ngo 1.21\n"
    g2_starter = (
        "package main\n\n"
        "func PairwiseCov(xs, ys []float64) float64 {\n"
        "    n := float64(len(xs))\n"
        "    var sx, sy, sxy float64\n"
        "    for i := range xs {\n"
        "        sx += xs[i]; sy += ys[i]; sxy += xs[i] * ys[i]\n"
        "    }\n"
        "    return (sxy - sx*sy/n) / (n - 1.0)\n"
        "}\n"
    )
    g2_gold = (
        "package main\n\n"
        "func chunkStats(xs, ys []float64, x0, y0 float64) (n float64, mx, my, c float64) {\n"
        "    for i := range xs {\n"
        "        vx, vy := xs[i]-x0, ys[i]-y0\n"
        "        n += 1.0\n"
        "        dx := vx - mx\n"
        "        mx += dx / n\n"
        "        dy := vy - my\n"
        "        my += dy / n\n"
        "        c += dx * (vy - my)\n"
        "    }\n"
        "    return\n"
        "}\n"
        "func PairwiseCov(xs, ys []float64) float64 {\n"
        "    x0, y0 := xs[0], ys[0]\n"
        "    mid := len(xs) / 2\n"
        "    na, mxa, mya, ca := chunkStats(xs[:mid], ys[:mid], x0, y0)\n"
        "    nb, mxb, myb, cb := chunkStats(xs[mid:], ys[mid:], x0, y0)\n"
        "    nab := na + nb\n"
        "    cab := ca + cb + (mxb-mxa)*(myb-mya)*(na*nb/nab)\n"
        "    return cab / (nab - 1.0)\n"
        "}\n"
    )
    g2_driver = (
        'package main\n\nimport (\n\t"fmt"\n\t"math"\n\t"os"\n\t"strconv"\n)\n\n'
        "func fbits(x float64) uint64 {\n"
        "\tu := math.Float64bits(x)\n"
        "\tif (u & (uint64(1) << 63)) != 0 { return ^u }\n"
        "\treturn u ^ (uint64(1) << 63)\n"
        "}\n"
        "func ulpDist(a, b float64) uint64 {\n"
        "\tif math.IsNaN(a) || math.IsInf(a, 0) || math.IsNaN(b) || math.IsInf(b, 0) { return 1000000000000 }\n"
        "\tua, ub := fbits(a), fbits(b)\n"
        "\tif ua >= ub { return ua - ub }\n"
        "\treturn ub - ua\n"
        "}\n"
        "func main() {\n"
        "\tmode := 0\n"
        "\tif len(os.Args) > 1 { mode, _ = strconv.Atoi(os.Args[1]) }\n"
        "\tox, oy := 2e8, -3e8\n"
        "\tif mode == 1 { ox, oy = 5e8, 4e8 }\n"
        "\tn := 160\n"
        "\tdx := make([]float64, n); dy := make([]float64, n)\n"
        "\txs := make([]float64, n); ys := make([]float64, n)\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\ta := float64((i%13)-6) * 0.25\n"
        "\t\tb := 0.5*a + float64((i%7)-3)*0.125\n"
        "\t\tdx[i], dy[i] = a, b\n"
        "\t\txs[i], ys[i] = ox+a, oy+b\n"
        "\t}\n"
        "\tvar mx, my, c float64\n"
        "\tfor i := 0; i < n; i++ {\n"
        "\t\tk := float64(i + 1)\n"
        "\t\td1 := dx[i] - mx; mx += d1 / k\n"
        "\t\td2 := dy[i] - my; my += d2 / k\n"
        "\t\tc += d1 * (dy[i] - my)\n"
        "\t}\n"
        "\trefCov := c / float64(n-1)\n"
        "\tgotCov := PairwiseCov(xs, ys)\n"
        "\tu := ulpDist(gotCov, refCov)\n"
        "\trel := math.Abs(gotCov-refCov) / (math.Abs(refCov) + 1e-300)\n"
        "\tok := u <= 24\n"
        '\tfmt.Printf("{\\"max_ulp\\":%d,\\"max_ulp_tol\\":24,\\"baseline_ulp\\":1000000000000,\\"rel_residual\\":%.12e,\\"accuracy_passed\\":%t}\\n", u, rel, ok)\n'
        "}\n"
    )
    specs.append({
        "slug": "ericlagergren/decimal", "lang": "go", "subtrack": "ulp_pebay_merge_cov_go",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e12,
        "prompt": (
            "Engine-1 ULP Stability Repair (Go) on `ericlagergren/decimal` (`src://upstream/`).\n"
            "Repair `PairwiseCov(xs, ys)` in `dst://kernel.go` using Pebay's parallel/pairwise streaming covariance merge "
            "so large-offset datasets achieve `max_ulp <= 24`."
        ),
        "starter": {"go.mod": g2_mod, "main.go": g2_driver, "kernel.go": g2_starter},
        "gold": {"kernel.go": g2_gold},
        "locked_driver": {"go.mod": g2_mod, "main.go": g2_driver},
        "target_edit_files": ["kernel.go"],
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 5. JS — stdlib-js/math-base-special-atanh — Small-|x| log1p / Taylor branch for `atanh(x) - x` (max_ulp_tol=16)
    j1_starter = (
        "export function atanhMinusX(x) {\n"
        "  return 0.5 * Math.log((1 + x) / (1 - x)) - x;\n"
        "}\n"
    )
    j1_gold = (
        "export function atanhMinusX(x) {\n"
        "  const ax = Math.abs(x);\n"
        "  if (ax < 1e-2) {\n"
        "    const x2 = x * x;\n"
        "    const p = 1/3 + x2 * (1/5 + x2 * (1/7 + x2 * (1/9 + x2 * (1/11 + x2 / 13))));\n"
        "    return x * x2 * p;\n"
        "  }\n"
        "  const s = x < 0 ? -1 : 1;\n"
        "  return s * (0.5 * Math.log1p((2 * ax) / (1 - ax)) - ax);\n"
        "}\n"
    )
    j1_driver = (
        "import { atanhMinusX } from './kernel.mjs';\n"
        "const buf = new ArrayBuffer(8), dv = new DataView(buf);\n"
        "function fbits(x) { dv.setFloat64(0, x, true); const b = dv.getBigInt64(0, true); return b < 0n ? (-(1n << 63n) - b) : b; }\n"
        "function ulpDist(a, b) { if (!Number.isFinite(a) || !Number.isFinite(b)) return 1e12; const d = fbits(a) - fbits(b); return Number(d < 0n ? -d : d); }\n"
        "function refFn(x) {\n"
        "  if (Math.abs(x) < 0.05) {\n"
        "    let x2 = x * x, p = x * x2, sum = 0;\n"
        "    for (let k = 3; k <= 31; k += 2) { sum += p / k; p *= x2; }\n"
        "    return sum;\n"
        "  }\n"
        "  const ax = Math.abs(x);\n"
        "  return (x < 0 ? -1 : 1) * (0.5 * Math.log1p((2 * ax) / (1 - ax)) - ax);\n"
        "}\n"
        "const mode = Number(process.argv[2] || 0);\n"
        "const xs = mode === 0 ? [1e-6, -2.5e-5, 3e-4, -0.5, 0.99] : [1e-8, -7e-7, 8e-3, -0.85, 0.9999];\n"
        "let maxU = 0, maxRel = 0;\n"
        "for (const x of xs) {\n"
        "  const r = refFn(x), g = atanhMinusX(x);\n"
        "  const u = ulpDist(g, r);\n"
        "  if (u > maxU) maxU = u;\n"
        "  const rel = Math.abs(g - r) / (Math.abs(r) + 1e-300);\n"
        "  if (rel > maxRel) maxRel = rel;\n"
        "}\n"
        "console.log(JSON.stringify({max_ulp: maxU, max_ulp_tol: 16, baseline_ulp: 1e11, rel_residual: maxRel, accuracy_passed: maxU <= 16}));\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-atanh", "lang": "javascript", "subtrack": "ulp_atanh_taylor_js",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e11,
        "prompt": (
            "Engine-1 ULP Stability Repair (JavaScript) on `stdlib-js/math-base-special-atanh` (`src://upstream/`).\n"
            "Repair `atanhMinusX(x) = atanh(x) - x` in `dst://kernel.mjs` using an odd Taylor branch for `|x| < 1e-2` "
            "and `0.5 * Math.log1p(2*|x|/(1-|x|)) - |x|` otherwise so `max_ulp <= 16`."
        ),
        "starter": {"driver.mjs": j1_driver, "kernel.mjs": j1_starter},
        "gold": {"kernel.mjs": j1_gold},
        "locked_driver": {"driver.mjs": j1_driver},
        "target_edit_files": ["kernel.mjs"],
        "target_contract": contract_js("driver.mjs"),
        "driver_contract": contract_js("driver.mjs"),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 6. JS — stdlib-js/math-base-special-cosh — Overflow-free & small-|x| stable `log(cosh(x))` (max_ulp_tol=24)
    j2_starter = (
        "export function logCosh(x) {\n"
        "  return Math.log(Math.cosh(x));\n"
        "}\n"
    )
    j2_gold = (
        "export function logCosh(x) {\n"
        "  const ax = Math.abs(x);\n"
        "  if (ax < 1e-3) {\n"
        "    const x2 = ax * ax;\n"
        "    return x2 * (0.5 - x2 * (1/12 - x2 / 45));\n"
        "  }\n"
        "  return ax + Math.log1p(Math.exp(-2 * ax)) - Math.LN2;\n"
        "}\n"
    )
    j2_driver = (
        "import { logCosh } from './kernel.mjs';\n"
        "const buf = new ArrayBuffer(8), dv = new DataView(buf);\n"
        "function fbits(x) { dv.setFloat64(0, x, true); const b = dv.getBigInt64(0, true); return b < 0n ? (-(1n << 63n) - b) : b; }\n"
        "function ulpDist(a, b) { if (!Number.isFinite(a) || !Number.isFinite(b)) return 1e12; const d = fbits(a) - fbits(b); return Number(d < 0n ? -d : d); }\n"
        "function refFn(x) {\n"
        "  const ax = Math.abs(x);\n"
        "  if (ax < 1e-2) { const x2 = ax*ax; return x2*(0.5 - x2*(1/12 - x2*(1/45 - x2*17/2520))); }\n"
        "  return ax + Math.log1p(Math.exp(-2*ax)) - Math.LN2;\n"
        "}\n"
        "const mode = Number(process.argv[2] || 0);\n"
        "const xs = mode === 0 ? [1e-7, -5e-5, 0.5, 50.0, 800.0] : [1e-9, -2e-4, 2.5, -750.0, 1200.0];\n"
        "let maxU = 0, maxRel = 0;\n"
        "for (const x of xs) {\n"
        "  const r = refFn(x), g = logCosh(x);\n"
        "  const u = ulpDist(g, r);\n"
        "  if (u > maxU) maxU = u;\n"
        "  const rel = Math.abs(g - r) / (Math.abs(r) + 1e-300);\n"
        "  if (rel > maxRel) maxRel = rel;\n"
        "}\n"
        "console.log(JSON.stringify({max_ulp: maxU, max_ulp_tol: 24, baseline_ulp: 1e12, rel_residual: maxRel, accuracy_passed: maxU <= 24}));\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-cosh", "lang": "javascript", "subtrack": "ulp_logcosh_js",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e12,
        "prompt": (
            "Engine-1 ULP Stability Repair (JavaScript) on `stdlib-js/math-base-special-cosh` (`src://upstream/`).\n"
            "Repair `logCosh(x)` in `dst://kernel.mjs` so it neither overflows for `|x| > 710` nor loses precision for tiny `|x|` "
            "(`max_ulp <= 24`). Use Taylor expansion for `|x| < 1e-3` and `|x| + Math.log1p(Math.exp(-2*|x|)) - Math.LN2` otherwise."
        ),
        "starter": {"driver.mjs": j2_driver, "kernel.mjs": j2_starter},
        "gold": {"kernel.mjs": j2_gold},
        "locked_driver": {"driver.mjs": j2_driver},
        "target_edit_files": ["kernel.mjs"],
        "target_contract": contract_js("driver.mjs"),
        "driver_contract": contract_js("driver.mjs"),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 7. C — stdlib-js/math-base-special-abs2 — Ogita-Rump-Oishi compensated Dot2 (max_ulp_tol=32)
    c3_hdr = "#ifndef DOT2_H\n#define DOT2_H\ndouble compensated_dot(int n, const double *x, const double *y);\n#endif\n"
    c3_starter = (
        '#include "dot2.h"\n'
        "double compensated_dot(int n, const double *x, const double *y) {\n"
        "    double s = 0.0;\n"
        "    for (int i = 0; i < n; ++i) s += x[i] * y[i];\n"
        "    return s;\n"
        "}\n"
    )
    c3_gold = (
        '#include "dot2.h"\n#include <math.h>\n'
        "static void two_sum(double a, double b, double *s, double *e) {\n"
        "    double x = a + b;\n"
        "    double bv = x - a;\n"
        "    *e = (a - (x - bv)) + (b - bv);\n"
        "    *s = x;\n"
        "}\n"
        "static void two_prod(double a, double b, double *p, double *e) {\n"
        "    double x = a * b;\n"
        "    *e = fma(a, b, -x);\n"
        "    *p = x;\n"
        "}\n"
        "double compensated_dot(int n, const double *x, const double *y) {\n"
        "    double p = 0.0, s = 0.0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double h, r, q;\n"
        "        two_prod(x[i], y[i], &h, &r);\n"
        "        two_sum(p, h, &p, &q);\n"
        "        s += q + r;\n"
        "    }\n"
        "    return p + s;\n"
        "}\n"
    )
    c3_driver = (
        '#include "dot2.h"\n#include <math.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n'
        "static int64_t dbl_bits(double x) { int64_t b; memcpy(&b, &x, 8); return b < 0 ? (int64_t)(0x8000000000000000ULL - (uint64_t)b) : b; }\n"
        "static uint64_t ulp_dist(double a, double b) { if (!isfinite(a) || !isfinite(b)) return 1000000000000ULL; int64_t d = dbl_bits(a) - dbl_bits(b); return (uint64_t)(d < 0 ? -d : d); }\n"
        "int main(int argc, char **argv) {\n"
        "    int mode = argc > 1 ? atoi(argv[1]) : 0;\n"
        "    double a1[6] = {1e8, 1.0, -1e8, 1e8, 2.5, -1e8};\n"
        "    double b1[6] = {1e8, 3.25, 1e8, 1e8, -1.5, 1e8};\n"
        "    double a2[6] = {3e7, 0.75, -3e7, 5e7, 1.25, -5e7};\n"
        "    double b2[6] = {3e7, 4.5, 3e7, 5e7, -2.0, 5e7};\n"
        "    double *x = mode == 0 ? a1 : a2, *y = mode == 0 ? b1 : b2;\n"
        "    double ref = mode == 0 ? (1.0 * 3.25 + 2.5 * (-1.5)) : (0.75 * 4.5 + 1.25 * (-2.0));\n"
        "    double got = compensated_dot(6, x, y);\n"
        "    uint64_t u = ulp_dist(got, ref);\n"
        "    double rel = fabs(got - ref) / (fabs(ref) + 1e-300);\n"
        "    int ok = (u <= 32);\n"
        '    printf("{\\"max_ulp\\":%llu,\\"max_ulp_tol\\":32,\\"baseline_ulp\\":1000000000000,\\"rel_residual\\":%.12e,\\"accuracy_passed\\":%s}\\n", (unsigned long long)u, rel, ok ? "true" : "false");\n'
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-abs2", "lang": "c", "subtrack": "ulp_dot2_compensated_c",
        "mode": "ulp_stability_repair", "target_tol": 1e-12, "baseline_ulp": 1e12,
        "prompt": (
            "Engine-1 ULP Stability Repair (C) on `stdlib-js/math-base-special-abs2` (`src://upstream/`).\n"
            "Repair `compensated_dot` in `dst://dot2.c` using Ogita-Rump-Oishi Dot2 (`TwoProd` with `fma` + `TwoSum`) "
            "so ill-conditioned cancelling dot products achieve `max_ulp <= 32`."
        ),
        "starter": {"dot2.h": c3_hdr, "dot2.c": c3_starter, "driver.c": c3_driver},
        "gold": {"dot2.c": c3_gold},
        "locked_driver": {"driver.c": c3_driver, "dot2.h": c3_hdr},
        "target_edit_files": ["dot2.c"],
        "target_contract": contract_c("driver.c", extra_srcs=["dot2.c"]),
        "driver_contract": contract_c("driver.c", extra_srcs=["dot2.c"]),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # -------------------------------------------------------------------------
    # GROUP C2: Speedup-Gated Specialization (`min_speedup >= 2.0`, 6 tasks: 2 Rust, 2 C++, 2 C)
    # -------------------------------------------------------------------------

    # 8. Rust — rust-num/num-traits — Cache-blocked `ikj` + transposed-B GEMM (min_speedup=2.0)
    r1_starter = (
        "pub fn matmul(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {\n"
        "    for i in 0..n {\n"
        "        for j in 0..n {\n"
        "            let mut s = 0.0_f64;\n"
        "            for k in 0..n {\n"
        "                s += a[i * n + k] * b[k * n + j];\n"
        "            }\n"
        "            c[i * n + j] = s;\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    r1_gold = (
        "pub fn matmul(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {\n"
        "    for x in c.iter_mut() { *x = 0.0; }\n"
        "    let bs = 32;\n"
        "    for ii in (0..n).step_by(bs) {\n"
        "        let i_end = (ii + bs).min(n);\n"
        "        for kk in (0..n).step_by(bs) {\n"
        "            let k_end = (kk + bs).min(n);\n"
        "            for jj in (0..n).step_by(bs) {\n"
        "                let j_end = (jj + bs).min(n);\n"
        "                for i in ii..i_end {\n"
        "                    let crow = &mut c[i * n + jj..i * n + j_end];\n"
        "                    for k in kk..k_end {\n"
        "                        let aik = a[i * n + k];\n"
        "                        let brow = &b[k * n + jj..k * n + j_end];\n"
        "                        for (cv, &bv) in crow.iter_mut().zip(brow.iter()) {\n"
        "                            *cv += aik * bv;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    r1_driver = (
        "mod kernel;\nuse std::time::Instant;\n"
        "#[inline(never)]\n"
        "fn ref_naive_ijk(n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {\n"
        "    for i in 0..n {\n"
        "        for j in 0..n {\n"
        "            let mut s = 0.0_f64;\n"
        "            for k in 0..n { s += a[i * n + k] * b[k * n + j]; }\n"
        "            c[i * n + j] = s;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "fn main() {\n"
        "    let args: Vec<String> = std::env::args().collect();\n"
        "    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(256);\n"
        "    let seed: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);\n"
        "    let mut a = vec![0.0_f64; n * n];\n"
        "    let mut b = vec![0.0_f64; n * n];\n"
        "    for i in 0..n * n {\n"
        "        a[i] = ((i.wrapping_mul(37 + seed) % 97) as f64 - 48.0) * 0.02;\n"
        "        b[i] = ((i.wrapping_mul(53 + seed) % 89) as f64 - 44.0) * 0.02;\n"
        "    }\n"
        "    let mut cref = vec![0.0_f64; n * n];\n"
        "    let mut cgot = vec![0.0_f64; n * n];\n"
        "    let t0 = Instant::now();\n"
        "    ref_naive_ijk(n, &a, &b, &mut cref);\n"
        "    let t_ref = t0.elapsed().as_secs_f64();\n"
        "    kernel::matmul(n, &a, &b, &mut cgot);\n"
        "    let t1 = Instant::now();\n"
        "    let reps = 3;\n"
        "    for _ in 0..reps { kernel::matmul(n, &a, &b, &mut cgot); }\n"
        "    let t_cand = t1.elapsed().as_secs_f64() / (reps as f64);\n"
        "    let mut num = 0.0_f64; let mut den = 0.0_f64;\n"
        "    for i in 0..n * n { let d = cgot[i] - cref[i]; num += d * d; den += cref[i] * cref[i]; }\n"
        "    let rel = (num / (den + 1e-30)).sqrt();\n"
        "    let sp = t_ref / (t_cand + 1e-9);\n"
        '    println!("{{\\"rel_residual\\":{:.12e},\\"speedup\\":{:.4},\\"accuracy_passed\\":{}}}", rel, sp, rel <= 1e-10);\n'
        "}\n"
    )
    specs.append({
        "slug": "rust-num/num-traits", "lang": "rust", "subtrack": "speedup_rust_gemm_ikj",
        "mode": "numerical_f1_specializer", "target_tol": 1e-10, "min_speedup": 2.0,
        "prompt": (
            "Engine-1 Speedup-Gated Numerical Specialization (Rust) on `rust-num/num-traits` (`src://upstream/`).\n"
            "Optimize `matmul(n, a, b, c)` in `dst://kernel.rs` using cache-blocked `ikj` loop order (or transposed-B).\n"
            "Requirements: relative L2 error <= 1e-10 AND speedup >= 2.0x over naive `ijk` baseline."
        ),
        "starter": {"main.rs": r1_driver, "kernel.rs": r1_starter},
        "gold": {"kernel.rs": r1_gold},
        "locked_driver": {"main.rs": r1_driver},
        "target_edit_files": ["kernel.rs"],
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [_nc(["320", "3"], {})],
        "private_cases": [_nc(["352", "7"], {}), _nc(["320", "11"], {})],
    })

    # 9. Rust — rust-num/num-rational — Transposed-B tiled `C = A * B` with 4-way unroll (min_speedup=2.0)
    r2_starter = (
        "pub fn matmul_add(n: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {\n"
        "    for i in 0..n {\n"
        "        for j in 0..n {\n"
        "            let mut s = 0.0_f64;\n"
        "            for k in 0..n {\n"
        "                s += a[i * n + k] * b[k * n + j];\n"
        "            }\n"
        "            c[i * n + j] += alpha * s;\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    r2_gold = (
        "pub fn matmul_add(n: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {\n"
        "    let bs = 32;\n"
        "    for ii in (0..n).step_by(bs) {\n"
        "        let i_end = (ii + bs).min(n);\n"
        "        for kk in (0..n).step_by(bs) {\n"
        "            let k_end = (kk + bs).min(n);\n"
        "            for jj in (0..n).step_by(bs) {\n"
        "                let j_end = (jj + bs).min(n);\n"
        "                for i in ii..i_end {\n"
        "                    let crow = &mut c[i * n + jj..i * n + j_end];\n"
        "                    for k in kk..k_end {\n"
        "                        let aik = alpha * a[i * n + k];\n"
        "                        let brow = &b[k * n + jj..k * n + j_end];\n"
        "                        for (cv, &bv) in crow.iter_mut().zip(brow.iter()) {\n"
        "                            *cv += aik * bv;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    r2_driver = (
        "mod kernel;\nuse std::time::Instant;\n"
        "#[inline(never)]\n"
        "fn ref_naive(n: usize, alpha: f64, a: &[f64], b: &[f64], c: &mut [f64]) {\n"
        "    for i in 0..n {\n"
        "        for j in 0..n {\n"
        "            let mut s = 0.0_f64;\n"
        "            for k in 0..n { s += a[i * n + k] * b[k * n + j]; }\n"
        "            c[i * n + j] += alpha * s;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "fn main() {\n"
        "    let args: Vec<String> = std::env::args().collect();\n"
        "    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(256);\n"
        "    let seed: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);\n"
        "    let mut a = vec![0.0_f64; n * n];\n"
        "    let mut b = vec![0.0_f64; n * n];\n"
        "    for i in 0..n * n {\n"
        "        a[i] = ((i.wrapping_mul(41 + seed) % 83) as f64 - 41.0) * 0.025;\n"
        "        b[i] = ((i.wrapping_mul(59 + seed) % 79) as f64 - 39.0) * 0.025;\n"
        "    }\n"
        "    let mut cref = vec![0.5_f64; n * n];\n"
        "    let t0 = Instant::now();\n"
        "    ref_naive(n, 0.75, &a, &b, &mut cref);\n"
        "    let t_ref = t0.elapsed().as_secs_f64();\n"
        "    let mut cgot = vec![0.5_f64; n * n];\n"
        "    let t1 = Instant::now();\n"
        "    kernel::matmul_add(n, 0.75, &a, &b, &mut cgot);\n"
        "    let t_cand = t1.elapsed().as_secs_f64();\n"
        "    let mut num = 0.0_f64; let mut den = 0.0_f64;\n"
        "    for i in 0..n * n { let d = cgot[i] - cref[i]; num += d * d; den += cref[i] * cref[i]; }\n"
        "    let rel = (num / (den + 1e-30)).sqrt();\n"
        "    let sp = t_ref / (t_cand + 1e-9);\n"
        '    println!("{{\\"rel_residual\\":{:.12e},\\"speedup\\":{:.4},\\"accuracy_passed\\":{}}}", rel, sp, rel <= 1e-10);\n'
        "}\n"
    )
    specs.append({
        "slug": "rust-num/num-rational", "lang": "rust", "subtrack": "speedup_rust_gemm_transposed_b",
        "mode": "numerical_f1_specializer", "target_tol": 1e-10, "min_speedup": 2.0,
        "prompt": (
            "Engine-1 Speedup-Gated Numerical Specialization (Rust) on `rust-num/num-rational` (`src://upstream/`).\n"
            "Optimize `matmul_add(n, alpha, a, b, c)` in `dst://kernel.rs` using transposed-B contiguous inner dot products "
            "(or cache-blocked `ikj`) so relative L2 error <= 1e-10 AND speedup >= 2.0x."
        ),
        "starter": {"main.rs": r2_driver, "kernel.rs": r2_starter},
        "gold": {"kernel.rs": r2_gold},
        "locked_driver": {"main.rs": r2_driver},
        "target_edit_files": ["kernel.rs"],
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "public_cases": [_nc(["384", "5"], {})],
        "private_cases": [_nc(["416", "9"], {}), _nc(["384", "13"], {})],
    })

    # 10. C++ — martinus/robin-hood-hashing — Tableau-specialized zero-skipping & buffer-hoisted RK4 (min_speedup=2.0)
    cpp1_hdr = "#ifndef RK4_H\n#define RK4_H\n#include <vector>\nvoid integrate_rk4(std::vector<double>& y, double dt, int steps, double kappa);\n#endif\n"
    cpp1_starter = (
        '#include "rk4.h"\n#include <vector>\n'
        "static void rhs(const std::vector<double>& u, std::vector<double>& du, double kappa) {\n"
        "    int n = (int)u.size();\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double left = (i > 0) ? u[i - 1] : 0.0;\n"
        "        double right = (i + 1 < n) ? u[i + 1] : 0.0;\n"
        "        du[i] = kappa * (left - 2.0 * u[i] + right) - 0.1 * u[i] * u[i] * u[i];\n"
        "    }\n"
        "}\n"
        "void integrate_rk4(std::vector<double>& y, double dt, int steps, double kappa) {\n"
        "    const double A[4][4] = {{0,0,0,0},{0.5,0,0,0},{0,0.5,0,0},{0,0,1.0,0}};\n"
        "    const double B[4] = {1.0/6.0, 1.0/3.0, 1.0/3.0, 1.0/6.0};\n"
        "    int n = (int)y.size();\n"
        "    for (int step = 0; step < steps; ++step) {\n"
        "        std::vector<std::vector<double>> K(4, std::vector<double>(n, 0.0));\n"
        "        for (int s = 0; s < 4; ++s) {\n"
        "            std::vector<double> tmp = y;\n"
        "            for (int j = 0; j < 4; ++j)\n"
        "                for (int i = 0; i < n; ++i) tmp[i] += dt * A[s][j] * K[j][i];\n"
        "            rhs(tmp, K[s], kappa);\n"
        "        }\n"
        "        for (int s = 0; s < 4; ++s)\n"
        "            for (int i = 0; i < n; ++i) y[i] += dt * B[s] * K[s][i];\n"
        "    }\n"
        "}\n"
    )
    cpp1_gold = (
        '#include "rk4.h"\n#include <vector>\n'
        "static inline void rhs_fast(int n, const double* __restrict u, double* __restrict du, double kappa) {\n"
        "    if (n <= 0) return;\n"
        "    du[0] = kappa * (-2.0 * u[0] + (n > 1 ? u[1] : 0.0)) - 0.1 * u[0] * u[0] * u[0];\n"
        "    for (int i = 1; i + 1 < n; ++i) {\n"
        "        double ui = u[i];\n"
        "        du[i] = kappa * (u[i - 1] - 2.0 * ui + u[i + 1]) - 0.1 * ui * ui * ui;\n"
        "    }\n"
        "    if (n > 1) {\n"
        "        double un = u[n - 1];\n"
        "        du[n - 1] = kappa * (u[n - 2] - 2.0 * un) - 0.1 * un * un * un;\n"
        "    }\n"
        "}\n"
        "void integrate_rk4(std::vector<double>& y, double dt, int steps, double kappa) {\n"
        "    int n = (int)y.size();\n"
        "    std::vector<double> k1(n), k2(n), k3(n), k4(n), tmp(n);\n"
        "    double* yp = y.data(); double* tp = tmp.data();\n"
        "    double* p1 = k1.data(); double* p2 = k2.data(); double* p3 = k3.data(); double* p4 = k4.data();\n"
        "    const double h2 = 0.5 * dt, h6 = dt / 6.0;\n"
        "    for (int step = 0; step < steps; ++step) {\n"
        "        rhs_fast(n, yp, p1, kappa);\n"
        "        for (int i = 0; i < n; ++i) tp[i] = yp[i] + h2 * p1[i];\n"
        "        rhs_fast(n, tp, p2, kappa);\n"
        "        for (int i = 0; i < n; ++i) tp[i] = yp[i] + h2 * p2[i];\n"
        "        rhs_fast(n, tp, p3, kappa);\n"
        "        for (int i = 0; i < n; ++i) tp[i] = yp[i] + dt * p3[i];\n"
        "        rhs_fast(n, tp, p4, kappa);\n"
        "        for (int i = 0; i < n; ++i) yp[i] += h6 * (p1[i] + 2.0 * (p2[i] + p3[i]) + p4[i]);\n"
        "    }\n"
        "}\n"
    )
    cpp1_driver = (
        '#include "rk4.h"\n#include <chrono>\n#include <cmath>\n#include <cstdio>\n#include <cstdlib>\n#include <vector>\n'
        "static void ref_rk4(std::vector<double>& y, double dt, int steps, double kappa) {\n"
        "    const double A[4][4] = {{0,0,0,0},{0.5,0,0,0},{0,0.5,0,0},{0,0,1.0,0}};\n"
        "    const double B[4] = {1.0/6.0, 1.0/3.0, 1.0/3.0, 1.0/6.0};\n"
        "    int n = (int)y.size();\n"
        "    for (int step = 0; step < steps; ++step) {\n"
        "        std::vector<std::vector<double>> K(4, std::vector<double>(n, 0.0));\n"
        "        for (int s = 0; s < 4; ++s) {\n"
        "            std::vector<double> tmp = y;\n"
        "            for (int j = 0; j < 4; ++j)\n"
        "                for (int i = 0; i < n; ++i) tmp[i] += dt * A[s][j] * K[j][i];\n"
        "            for (int i = 0; i < n; ++i) {\n"
        "                double l = i > 0 ? tmp[i-1] : 0.0, r = i+1 < n ? tmp[i+1] : 0.0;\n"
        "                K[s][i] = kappa * (l - 2.0 * tmp[i] + r) - 0.1 * tmp[i] * tmp[i] * tmp[i];\n"
        "            }\n"
        "        }\n"
        "        for (int s = 0; s < 4; ++s)\n"
        "            for (int i = 0; i < n; ++i) y[i] += dt * B[s] * K[s][i];\n"
        "    }\n"
        "}\n"
        "int main(int argc, char** argv) {\n"
        "    int n = argc > 1 ? std::atoi(argv[1]) : 512;\n"
        "    int steps = argc > 2 ? std::atoi(argv[2]) : 1200;\n"
        "    std::vector<double> y0(n);\n"
        "    for (int i = 0; i < n; ++i) y0[i] = std::sin(3.141592653589793 * (i + 1) / (n + 1));\n"
        "    auto yref = y0, ygot = y0;\n"
        "    auto t0 = std::chrono::steady_clock::now();\n"
        "    ref_rk4(yref, 1e-4, steps, 10.0);\n"
        "    double tref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();\n"
        "    auto t1 = std::chrono::steady_clock::now();\n"
        "    integrate_rk4(ygot, 1e-4, steps, 10.0);\n"
        "    double tcand = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();\n"
        "    double num = 0.0, den = 0.0;\n"
        "    for (int i = 0; i < n; ++i) { double d = ygot[i] - yref[i]; num += d*d; den += yref[i]*yref[i]; }\n"
        "    double rel = std::sqrt(num / (den + 1e-30));\n"
        "    double sp = tref / (tcand + 1e-9);\n"
        '    std::printf("{\\"rel_residual\\":%.12e,\\"speedup\\":%.4f,\\"accuracy_passed\\":%s}\\n", rel, sp, rel <= 1e-10 ? "true" : "false");\n'
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "martinus/robin-hood-hashing", "lang": "cpp", "subtrack": "speedup_cpp_butcher_rk4",
        "mode": "numerical_f1_specializer", "target_tol": 1e-10, "min_speedup": 2.0,
        "prompt": (
            "Engine-1 Speedup-Gated Numerical Specialization (C++) on `martinus/robin-hood-hashing` (`src://upstream/`).\n"
            "Specialize `integrate_rk4` in `dst://rk4.cpp` by hoisting all stage scratch buffers outside the time-step loop "
            "and skipping zero Butcher tableau entries (`A[s][j] == 0`).\n"
            "Requirements: relative L2 error <= 1e-10 AND speedup >= 2.0x over generic dense-tableau baseline."
        ),
        "starter": {"rk4.h": cpp1_hdr, "rk4.cpp": cpp1_starter, "driver.cpp": cpp1_driver},
        "gold": {"rk4.cpp": cpp1_gold},
        "locked_driver": {"driver.cpp": cpp1_driver, "rk4.h": cpp1_hdr},
        "target_edit_files": ["rk4.cpp"],
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["rk4.cpp"]),
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["rk4.cpp"]),
        "public_cases": [_nc(["512", "1200"], {})],
        "private_cases": [_nc(["640", "1500"], {}), _nc(["512", "1200"], {})],
    })

    # 11. C++ — stdlib-js/math-base-special-sincos — Tableau-specialized SSP-RK3 buffer-hoisted integrator (min_speedup=2.0)
    cpp2_hdr = "#ifndef SSPRK3_H\n#define SSPRK3_H\n#include <vector>\nvoid integrate_ssprk3(std::vector<double>& y, double dt, int steps, double alpha);\n#endif\n"
    cpp2_starter = (
        '#include "ssprk3.h"\n#include <vector>\n'
        "static void rhs3(const std::vector<double>& u, std::vector<double>& du, double alpha) {\n"
        "    int n = (int)u.size();\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double prev = u[(i + n - 1) % n];\n"
        "        du[i] = -alpha * (u[i] - prev) - 0.05 * u[i];\n"
        "    }\n"
        "}\n"
        "void integrate_ssprk3(std::vector<double>& y, double dt, int steps, double alpha) {\n"
        "    const double A[3][3] = {{0,0,0},{1.0,0,0},{0.25,0.25,0}};\n"
        "    const double B[3] = {1.0/6.0, 1.0/6.0, 2.0/3.0};\n"
        "    int n = (int)y.size();\n"
        "    for (int step = 0; step < steps; ++step) {\n"
        "        std::vector<std::vector<double>> K(3, std::vector<double>(n, 0.0));\n"
        "        for (int s = 0; s < 3; ++s) {\n"
        "            std::vector<double> tmp = y;\n"
        "            for (int j = 0; j < 3; ++j)\n"
        "                for (int i = 0; i < n; ++i) tmp[i] += dt * A[s][j] * K[j][i];\n"
        "            rhs3(tmp, K[s], alpha);\n"
        "        }\n"
        "        for (int s = 0; s < 3; ++s)\n"
        "            for (int i = 0; i < n; ++i) y[i] += dt * B[s] * K[s][i];\n"
        "    }\n"
        "}\n"
    )
    cpp2_gold = (
        '#include "ssprk3.h"\n#include <vector>\n'
        "static inline void rhs3_fast(int n, const double* __restrict u, double* __restrict du, double alpha) {\n"
        "    if (n <= 0) return;\n"
        "    du[0] = -alpha * (u[0] - u[n - 1]) - 0.05 * u[0];\n"
        "    for (int i = 1; i < n; ++i) du[i] = -alpha * (u[i] - u[i - 1]) - 0.05 * u[i];\n"
        "}\n"
        "void integrate_ssprk3(std::vector<double>& y, double dt, int steps, double alpha) {\n"
        "    int n = (int)y.size();\n"
        "    std::vector<double> k1(n), k2(n), k3(n), tmp(n);\n"
        "    double* yp = y.data(); double* tp = tmp.data();\n"
        "    double* p1 = k1.data(); double* p2 = k2.data(); double* p3 = k3.data();\n"
        "    const double q = 0.25 * dt, h6 = dt / 6.0;\n"
        "    for (int step = 0; step < steps; ++step) {\n"
        "        rhs3_fast(n, yp, p1, alpha);\n"
        "        for (int i = 0; i < n; ++i) tp[i] = yp[i] + dt * p1[i];\n"
        "        rhs3_fast(n, tp, p2, alpha);\n"
        "        for (int i = 0; i < n; ++i) tp[i] = yp[i] + q * (p1[i] + p2[i]);\n"
        "        rhs3_fast(n, tp, p3, alpha);\n"
        "        for (int i = 0; i < n; ++i) yp[i] += h6 * (p1[i] + p2[i] + 4.0 * p3[i]);\n"
        "    }\n"
        "}\n"
    )
    cpp2_driver = (
        '#include "ssprk3.h"\n#include <chrono>\n#include <cmath>\n#include <cstdio>\n#include <cstdlib>\n#include <vector>\n'
        "static void ref_ssprk3(std::vector<double>& y, double dt, int steps, double alpha) {\n"
        "    const double A[3][3] = {{0,0,0},{1.0,0,0},{0.25,0.25,0}};\n"
        "    const double B[3] = {1.0/6.0, 1.0/6.0, 2.0/3.0};\n"
        "    int n = (int)y.size();\n"
        "    for (int step = 0; step < steps; ++step) {\n"
        "        std::vector<std::vector<double>> K(3, std::vector<double>(n, 0.0));\n"
        "        for (int s = 0; s < 3; ++s) {\n"
        "            std::vector<double> tmp = y;\n"
        "            for (int j = 0; j < 3; ++j)\n"
        "                for (int i = 0; i < n; ++i) tmp[i] += dt * A[s][j] * K[j][i];\n"
        "            for (int i = 0; i < n; ++i) {\n"
        "                double prev = tmp[(i + n - 1) % n];\n"
        "                K[s][i] = -alpha * (tmp[i] - prev) - 0.05 * tmp[i];\n"
        "            }\n"
        "        }\n"
        "        for (int s = 0; s < 3; ++s)\n"
        "            for (int i = 0; i < n; ++i) y[i] += dt * B[s] * K[s][i];\n"
        "    }\n"
        "}\n"
        "int main(int argc, char** argv) {\n"
        "    int n = argc > 1 ? std::atoi(argv[1]) : 512;\n"
        "    int steps = argc > 2 ? std::atoi(argv[2]) : 1600;\n"
        "    std::vector<double> y0(n);\n"
        "    for (int i = 0; i < n; ++i) y0[i] = std::cos(6.283185307179586 * i / n);\n"
        "    auto yref = y0, ygot = y0;\n"
        "    auto t0 = std::chrono::steady_clock::now();\n"
        "    ref_ssprk3(yref, 5e-4, steps, 4.0);\n"
        "    double tref = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();\n"
        "    auto t1 = std::chrono::steady_clock::now();\n"
        "    integrate_ssprk3(ygot, 5e-4, steps, 4.0);\n"
        "    double tcand = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();\n"
        "    double num = 0.0, den = 0.0;\n"
        "    for (int i = 0; i < n; ++i) { double d = ygot[i] - yref[i]; num += d*d; den += yref[i]*yref[i]; }\n"
        "    double rel = std::sqrt(num / (den + 1e-30));\n"
        "    double sp = tref / (tcand + 1e-9);\n"
        '    std::printf("{\\"rel_residual\\":%.12e,\\"speedup\\":%.4f,\\"accuracy_passed\\":%s}\\n", rel, sp, rel <= 1e-10 ? "true" : "false");\n'
        "    return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-sincos", "lang": "cpp", "subtrack": "speedup_cpp_ssprk3_hoist",
        "mode": "numerical_f1_specializer", "target_tol": 1e-10, "min_speedup": 2.0,
        "prompt": (
            "Engine-1 Speedup-Gated Numerical Specialization (C++) on `stdlib-js/math-base-special-sincos` (`src://upstream/`).\n"
            "Specialize `integrate_ssprk3` in `dst://ssprk3.cpp`: hoist all stage scratch buffers out of the step loop, "
            "unroll only non-zero SSP-RK3 tableau entries, and eliminate inner modulo addressing.\n"
            "Requirements: relative L2 error <= 1e-10 AND speedup >= 2.0x."
        ),
        "starter": {"ssprk3.h": cpp2_hdr, "ssprk3.cpp": cpp2_starter, "driver.cpp": cpp2_driver},
        "gold": {"ssprk3.cpp": cpp2_gold},
        "locked_driver": {"driver.cpp": cpp2_driver, "ssprk3.h": cpp2_hdr},
        "target_edit_files": ["ssprk3.cpp"],
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["ssprk3.cpp"]),
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["ssprk3.cpp"]),
        "public_cases": [_nc(["512", "1600"], {})],
        "private_cases": [_nc(["640", "1800"], {}), _nc(["512", "1600"], {})],
    })

    # 12. C — stdlib-js/math-base-special-besselj0 — Horner polynomial specialization (min_speedup=2.0)
    c4_hdr = "#ifndef HORNER_H\n#define HORNER_H\nvoid eval_poly_batch(int n, const double *xs, int deg, const double *coeffs, double *out);\n#endif\n"
    c4_starter = (
        '#include "horner.h"\n#include <math.h>\n'
        "void eval_poly_batch(int n, const double *xs, int deg, const double *coeffs, double *out) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double s = 0.0;\n"
        "        for (int k = 0; k <= deg; ++k) s += coeffs[k] * pow(xs[i], (double)k);\n"
        "        out[i] = s;\n"
        "    }\n"
        "}\n"
    )
    c4_gold = (
        '#include "horner.h"\n'
        "void eval_poly_batch(int n, const double *xs, int deg, const double *coeffs, double *out) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double x = xs[i];\n"
        "        double acc = coeffs[deg];\n"
        "        for (int k = deg - 1; k >= 0; --k) acc = acc * x + coeffs[k];\n"
        "        out[i] = acc;\n"
        "    }\n"
        "}\n"
    )
    c4_driver = (
        '#include "horner.h"\n#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n'
        "static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }\n"
        "static void ref_pow(int n, const double *xs, int deg, const double *c, double *out) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double s = 0.0;\n"
        "        for (int k = 0; k <= deg; ++k) s += c[k] * pow(xs[i], (double)k);\n"
        "        out[i] = s;\n"
        "    }\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    int n = argc > 1 ? atoi(argv[1]) : 120000;\n"
        "    int deg = argc > 2 ? atoi(argv[2]) : 10;\n"
        "    double *xs = malloc(sizeof(double)*n), *r = malloc(sizeof(double)*n), *g = malloc(sizeof(double)*n);\n"
        "    double *c = malloc(sizeof(double)*(deg+1));\n"
        "    for (int k = 0; k <= deg; ++k) c[k] = (k % 2 ? -1.0 : 1.0) / (double)(k + 1);\n"
        "    for (int i = 0; i < n; ++i) xs[i] = -0.9 + 1.8 * (double)i / (double)n;\n"
        "    double t0 = now_s(); ref_pow(n, xs, deg, c, r); double tref = now_s() - t0;\n"
        "    double t1 = now_s(); int reps = 5;\n"
        "    for (int rep = 0; rep < reps; ++rep) eval_poly_batch(n, xs, deg, c, g);\n"
        "    double tcand = (now_s() - t1) / reps;\n"
        "    double num = 0.0, den = 0.0;\n"
        "    for (int i = 0; i < n; ++i) { double d = g[i] - r[i]; num += d*d; den += r[i]*r[i]; }\n"
        "    double rel = sqrt(num / (den + 1e-30));\n"
        "    double sp = tref / (tcand + 1e-9);\n"
        '    printf("{\\"rel_residual\\":%.12e,\\"speedup\\":%.4f,\\"accuracy_passed\\":%s}\\n", rel, sp, rel <= 1e-12 ? "true" : "false");\n'
        "    free(xs); free(r); free(g); free(c); return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-besselj0", "lang": "c", "subtrack": "speedup_c_horner_batch",
        "mode": "numerical_f1_specializer", "target_tol": 1e-12, "min_speedup": 2.0,
        "prompt": (
            "Engine-1 Speedup-Gated Numerical Specialization (C) on `stdlib-js/math-base-special-besselj0` (`src://upstream/`).\n"
            "Optimize `eval_poly_batch` in `dst://horner.c` using Horner's scheme (eliminating all `pow()` calls).\n"
            "Requirements: relative L2 error <= 1e-12 AND speedup >= 2.0x."
        ),
        "starter": {"horner.h": c4_hdr, "horner.c": c4_starter, "driver.c": c4_driver},
        "gold": {"horner.c": c4_gold},
        "locked_driver": {"driver.c": c4_driver, "horner.h": c4_hdr},
        "target_edit_files": ["horner.c"],
        "target_contract": contract_c("driver.c", extra_srcs=["horner.c"]),
        "driver_contract": contract_c("driver.c", extra_srcs=["horner.c"]),
        "public_cases": [_nc(["120000", "10"], {})],
        "private_cases": [_nc(["150000", "12"], {}), _nc(["120000", "8"], {})],
    })

    # 13. C — stdlib-js/math-base-special-besselj1 — Clenshaw Chebyshev recurrence specialization (min_speedup=2.0)
    c5_hdr = "#ifndef CLENSHAW_H\n#define CLENSHAW_H\nvoid eval_cheb_batch(int n, const double *xs, int deg, const double *c, double *out);\n#endif\n"
    c5_starter = (
        '#include "clenshaw.h"\n#include <math.h>\n'
        "void eval_cheb_batch(int n, const double *xs, int deg, const double *c, double *out) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double th = acos(xs[i]);\n"
        "        double s = 0.0;\n"
        "        for (int k = 0; k <= deg; ++k) s += c[k] * cos((double)k * th);\n"
        "        out[i] = s;\n"
        "    }\n"
        "}\n"
    )
    c5_gold = (
        '#include "clenshaw.h"\n'
        "void eval_cheb_batch(int n, const double *xs, int deg, const double *c, double *out) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double x = xs[i], two_x = 2.0 * x;\n"
        "        double b1 = 0.0, b2 = 0.0;\n"
        "        for (int k = deg; k >= 1; --k) {\n"
        "            double b0 = two_x * b1 - b2 + c[k];\n"
        "            b2 = b1;\n"
        "            b1 = b0;\n"
        "        }\n"
        "        out[i] = x * b1 - b2 + c[0];\n"
        "    }\n"
        "}\n"
    )
    c5_driver = (
        '#include "clenshaw.h"\n#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n'
        "static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }\n"
        "static void ref_trig(int n, const double *xs, int deg, const double *c, double *out) {\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        double th = acos(xs[i]), s = 0.0;\n"
        "        for (int k = 0; k <= deg; ++k) s += c[k] * cos((double)k * th);\n"
        "        out[i] = s;\n"
        "    }\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    int n = argc > 1 ? atoi(argv[1]) : 100000;\n"
        "    int deg = argc > 2 ? atoi(argv[2]) : 12;\n"
        "    double *xs = malloc(sizeof(double)*n), *r = malloc(sizeof(double)*n), *g = malloc(sizeof(double)*n);\n"
        "    double *c = malloc(sizeof(double)*(deg+1));\n"
        "    for (int k = 0; k <= deg; ++k) c[k] = (k % 2 ? -0.5 : 0.5) / (double)(k + 1);\n"
        "    for (int i = 0; i < n; ++i) xs[i] = -0.999 + 1.998 * (double)i / (double)n;\n"
        "    double t0 = now_s(); ref_trig(n, xs, deg, c, r); double tref = now_s() - t0;\n"
        "    double t1 = now_s(); int reps = 5;\n"
        "    for (int rep = 0; rep < reps; ++rep) eval_cheb_batch(n, xs, deg, c, g);\n"
        "    double tcand = (now_s() - t1) / reps;\n"
        "    double num = 0.0, den = 0.0;\n"
        "    for (int i = 0; i < n; ++i) { double d = g[i] - r[i]; num += d*d; den += r[i]*r[i]; }\n"
        "    double rel = sqrt(num / (den + 1e-30));\n"
        "    double sp = tref / (tcand + 1e-9);\n"
        '    printf("{\\"rel_residual\\":%.12e,\\"speedup\\":%.4f,\\"accuracy_passed\\":%s}\\n", rel, sp, rel <= 1e-11 ? "true" : "false");\n'
        "    free(xs); free(r); free(g); free(c); return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-besselj1", "lang": "c", "subtrack": "speedup_c_clenshaw_cheb",
        "mode": "numerical_f1_specializer", "target_tol": 1e-11, "min_speedup": 2.0,
        "prompt": (
            "Engine-1 Speedup-Gated Numerical Specialization (C) on `stdlib-js/math-base-special-besselj1` (`src://upstream/`).\n"
            "Optimize `eval_cheb_batch` in `dst://clenshaw.c` using the 3-term Clenshaw backward recurrence (zero `cos`/`acos` calls).\n"
            "Requirements: relative L2 error <= 1e-11 AND speedup >= 2.0x."
        ),
        "starter": {"clenshaw.h": c5_hdr, "clenshaw.c": c5_starter, "driver.c": c5_driver},
        "gold": {"clenshaw.c": c5_gold},
        "locked_driver": {"driver.c": c5_driver, "clenshaw.h": c5_hdr},
        "target_edit_files": ["clenshaw.c"],
        "target_contract": contract_c("driver.c", extra_srcs=["clenshaw.c"]),
        "driver_contract": contract_c("driver.c", extra_srcs=["clenshaw.c"]),
        "public_cases": [_nc(["100000", "12"], {})],
        "private_cases": [_nc(["120000", "14"], {}), _nc(["100000", "10"], {})],
    })

    # -------------------------------------------------------------------------
    # GROUP C3: Adjoint/VJP/HVP, Warmstart/Preconditioner, & JS Complex Hygiene (7 tasks)
    # -------------------------------------------------------------------------

    # 14. Python — numpy/numpy-financial — Analytic VJP for Heun Lotka-Volterra discrete adjoint (min_speedup=1.5)
    p1_starter = (
        "def forward_lv(x0, y0, params, dt, steps):\n"
        "    a, b, c, d = params\n"
        "    x, y = x0, y0\n"
        "    for _ in range(steps):\n"
        "        fx = a * x - b * x * y\n"
        "        fy = c * x * y - d * y\n"
        "        xp, yp = x + dt * fx, y + dt * fy\n"
        "        fx2 = a * xp - b * xp * yp\n"
        "        fy2 = c * xp * yp - d * yp\n"
        "        x = x + 0.5 * dt * (fx + fx2)\n"
        "        y = y + 0.5 * dt * (fy + fy2)\n"
        "    return x, y\n\n"
        "def vjp_lv(x0, y0, params, dt, steps, gx, gy):\n"
        "    # Slow finite-difference with a sign bug on gy\n"
        "    eps = 1e-6\n"
        "    grads = []\n"
        "    for k in range(4):\n"
        "        p_plus = list(params); p_plus[k] += eps\n"
        "        p_minus = list(params); p_minus[k] -= eps\n"
        "        xp, yp = forward_lv(x0, y0, p_plus, dt, steps)\n"
        "        xm, ym = forward_lv(x0, y0, p_minus, dt, steps)\n"
        "        grads.append((gx * (xp - xm) - gy * (yp - ym)) / (2.0 * eps))\n"
        "    return grads\n"
    )
    p1_gold = (
        "def forward_lv(x0, y0, params, dt, steps):\n"
        "    a, b, c, d = params\n"
        "    x, y = x0, y0\n"
        "    for _ in range(steps):\n"
        "        fx = a * x - b * x * y\n"
        "        fy = c * x * y - d * y\n"
        "        xp, yp = x + dt * fx, y + dt * fy\n"
        "        fx2 = a * xp - b * xp * yp\n"
        "        fy2 = c * xp * yp - d * yp\n"
        "        x = x + 0.5 * dt * (fx + fx2)\n"
        "        y = y + 0.5 * dt * (fy + fy2)\n"
        "    return x, y\n\n"
        "def vjp_lv(x0, y0, params, dt, steps, gx, gy):\n"
        "    a, b, c, d = params\n"
        "    traj = []\n"
        "    x, y = x0, y0\n"
        "    for _ in range(steps):\n"
        "        fx = a * x - b * x * y\n"
        "        fy = c * x * y - d * y\n"
        "        xp, yp = x + dt * fx, y + dt * fy\n"
        "        traj.append((x, y, xp, yp))\n"
        "        fx2 = a * xp - b * xp * yp\n"
        "        fy2 = c * xp * yp - d * yp\n"
        "        x = x + 0.5 * dt * (fx + fx2)\n"
        "        y = y + 0.5 * dt * (fy + fy2)\n"
        "    lx, ly = gx, gy\n"
        "    ga = gb = gc = gd = 0.0\n"
        "    h2 = 0.5 * dt\n"
        "    for x, y, xp, yp in reversed(traj):\n"
        "        lfx2 = h2 * lx\n"
        "        lfy2 = h2 * ly\n"
        "        # Backprop through fx2, fy2\n"
        "        ga += lfx2 * xp\n"
        "        gb += -lfx2 * xp * yp\n"
        "        gc += lfy2 * xp * yp\n"
        "        gd += -lfy2 * yp\n"
        "        lxp = lfx2 * (a - b * yp) + lfy2 * (c * yp)\n"
        "        lyp = lfx2 * (-b * xp) + lfy2 * (c * xp - d)\n"
        "        # Backprop through xp = x + dt*fx, yp = y + dt*fy and direct h2*fx, h2*fy\n"
        "        lfx = h2 * lx + dt * lxp\n"
        "        lfy = h2 * ly + dt * lyp\n"
        "        ga += lfx * x\n"
        "        gb += -lfx * x * y\n"
        "        gc += lfy * x * y\n"
        "        gd += -lfy * y\n"
        "        lx = lx + lxp + lfx * (a - b * y) + lfy * (c * y)\n"
        "        ly = ly + lyp + lfx * (-b * x) + lfy * (c * x - d)\n"
        "    return [ga, gb, gc, gd]\n"
    )
    p1_driver = (
        "import json, math, sys, time\nfrom kernel import forward_lv, vjp_lv\n"
        "def ref_fd(x0, y0, params, dt, steps, gx, gy):\n"
        "    eps = 1e-6; out = []\n"
        "    for k in range(4):\n"
        "        pp = list(params); pp[k] += eps\n"
        "        pm = list(params); pm[k] -= eps\n"
        "        xp, yp = forward_lv(x0, y0, pp, dt, steps)\n"
        "        xm, ym = forward_lv(x0, y0, pm, dt, steps)\n"
        "        out.append((gx * (xp - xm) + gy * (yp - ym)) / (2.0 * eps))\n"
        "    return out\n"
        "steps = int(sys.argv[1]) if len(sys.argv) > 1 else 600\n"
        "mode = int(sys.argv[2]) if len(sys.argv) > 2 else 0\n"
        "params = [1.1, 0.4, 0.2, 0.5] if mode == 0 else [0.9, 0.35, 0.25, 0.6]\n"
        "gx, gy = (1.3, -0.7) if mode == 0 else (-0.8, 1.5)\n"
        "t0 = time.perf_counter(); ref = ref_fd(2.0, 1.2, params, 0.005, steps, gx, gy); tref = time.perf_counter() - t0\n"
        "t1 = time.perf_counter(); got = vjp_lv(2.0, 1.2, params, 0.005, steps, gx, gy); tcand = time.perf_counter() - t1\n"
        "num = sum((a - b) ** 2 for a, b in zip(got, ref))\n"
        "den = sum(b ** 2 for b in ref) + 1e-30\n"
        "rel = math.sqrt(num / den)\n"
        "sp = tref / (tcand + 1e-9)\n"
        "print(json.dumps({'rel_residual': rel, 'speedup': sp, 'accuracy_passed': rel <= 1e-6}))\n"
    )
    specs.append({
        "slug": "numpy/numpy-financial", "lang": "python", "subtrack": "adjoint_vjp_lv_py",
        "mode": "adjoint_jacobian_synth", "target_tol": 1e-6, "min_speedup": 1.5,
        "prompt": (
            "Engine-1 Analytic Adjoint/VJP Synthesis (Python) on `numpy/numpy-financial` (`src://upstream/`).\n"
            "Replace the slow, sign-bugged finite-difference `vjp_lv` in `dst://kernel.py` with the exact discrete "
            "reverse-mode adjoint VJP for the Heun Lotka-Volterra integrator (verified signs on both `gx` and `gy`).\n"
            "Requirements: relative error <= 1e-6 AND speedup >= 1.5x over central finite differences."
        ),
        "starter": {"driver.py": p1_driver, "kernel.py": p1_starter},
        "gold": {"kernel.py": p1_gold},
        "locked_driver": {"driver.py": p1_driver},
        "target_edit_files": ["kernel.py"],
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "public_cases": [_nc(["600", "0"], {})],
        "private_cases": [_nc(["800", "1"], {}), _nc(["600", "0"], {})],
    })

    # 15. C — stdlib-js/math-base-special-log1p — Analytic Gradient & HVP for Huber regression loss (min_speedup=1.5)
    c6_hdr = "#ifndef HUBER_H\n#define HUBER_H\nvoid huber_grad_hvp(int m, int d, const double *X, const double *y, const double *w, const double *v, double delta, double lam, double *grad, double *hvp);\n#endif\n"
    c6_starter = (
        '#include "huber.h"\n#include <math.h>\n#include <stdlib.h>\n'
        "static double loss_fn(int m, int d, const double *X, const double *y, const double *w, double delta, double lam) {\n"
        "    double tot = 0.0;\n"
        "    for (int i = 0; i < m; ++i) {\n"
        "        double r = -y[i];\n"
        "        for (int j = 0; j < d; ++j) r += X[i*d+j] * w[j];\n"
        "        double ar = fabs(r);\n"
        "        tot += (ar <= delta) ? (0.5 * r * r) : (delta * (ar - 0.5 * delta));\n"
        "    }\n"
        "    double reg = 0.0; for (int j = 0; j < d; ++j) reg += w[j] * w[j];\n"
        "    return tot / (double)m + 0.5 * lam * reg;\n"
        "}\n"
        "void huber_grad_hvp(int m, int d, const double *X, const double *y, const double *w, const double *v, double delta, double lam, double *grad, double *hvp) {\n"
        "    /* Slow finite-difference gradient with sign flip on regularization */\n"
        "    double eps = 1e-6;\n"
        "    double *wp = malloc(sizeof(double)*d), *wm = malloc(sizeof(double)*d);\n"
        "    for (int j = 0; j < d; ++j) { wp[j] = w[j]; wm[j] = w[j]; }\n"
        "    for (int j = 0; j < d; ++j) {\n"
        "        wp[j] = w[j] + eps; wm[j] = w[j] - eps;\n"
        "        grad[j] = (loss_fn(m, d, X, y, wp, delta, lam) - loss_fn(m, d, X, y, wm, delta, lam)) / (2.0 * eps) - 2.0 * lam * w[j];\n"
        "        hvp[j] = 0.0;\n"
        "        wp[j] = w[j]; wm[j] = w[j];\n"
        "    }\n"
        "    free(wp); free(wm);\n"
        "}\n"
    )
    c6_gold = (
        '#include "huber.h"\n#include <math.h>\n'
        "void huber_grad_hvp(int m, int d, const double *X, const double *y, const double *w, const double *v, double delta, double lam, double *grad, double *hvp) {\n"
        "    for (int j = 0; j < d; ++j) { grad[j] = lam * w[j]; hvp[j] = lam * v[j]; }\n"
        "    double inv_m = 1.0 / (double)m;\n"
        "    for (int i = 0; i < m; ++i) {\n"
        "        const double *xi = X + i * d;\n"
        "        double r = -y[i], xv = 0.0;\n"
        "        for (int j = 0; j < d; ++j) { r += xi[j] * w[j]; xv += xi[j] * v[j]; }\n"
        "        double g_i, h_i;\n"
        "        if (fabs(r) <= delta) { g_i = r; h_i = xv; }\n"
        "        else { g_i = (r > 0.0 ? delta : -delta); h_i = 0.0; }\n"
        "        double gs = g_i * inv_m, hs = h_i * inv_m;\n"
        "        for (int j = 0; j < d; ++j) { grad[j] += gs * xi[j]; hvp[j] += hs * xi[j]; }\n"
        "    }\n"
        "}\n"
    )
    c6_driver = (
        '#include "huber.h"\n#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n'
        "static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }\n"
        "static double loss_ref(int m, int d, const double *X, const double *y, const double *w, double delta, double lam) {\n"
        "    double tot = 0.0;\n"
        "    for (int i = 0; i < m; ++i) {\n"
        "        double r = -y[i]; for (int j = 0; j < d; ++j) r += X[i*d+j] * w[j];\n"
        "        double ar = fabs(r); tot += (ar <= delta) ? 0.5*r*r : delta*(ar - 0.5*delta);\n"
        "    }\n"
        "    double reg = 0.0; for (int j = 0; j < d; ++j) reg += w[j]*w[j];\n"
        "    return tot / (double)m + 0.5 * lam * reg;\n"
        "}\n"
        "static void grad_ref_exact(int m, int d, const double *X, const double *y, const double *w, double delta, double lam, double *g) {\n"
        "    for (int j = 0; j < d; ++j) g[j] = lam * w[j];\n"
        "    double inv_m = 1.0 / (double)m;\n"
        "    for (int i = 0; i < m; ++i) {\n"
        "        double r = -y[i]; for (int j = 0; j < d; ++j) r += X[i*d+j] * w[j];\n"
        "        double s = (fabs(r) <= delta) ? r : (r > 0.0 ? delta : -delta);\n"
        "        for (int j = 0; j < d; ++j) g[j] += (s * inv_m) * X[i*d+j];\n"
        "    }\n"
        "}\n"
        "static void fd_ref(int m, int d, const double *X, const double *y, const double *w, const double *v, double delta, double lam, double *gr, double *hr) {\n"
        "    double eps = 1e-6;\n"
        "    double *wp = malloc(sizeof(double)*d), *wm = malloc(sizeof(double)*d);\n"
        "    for (int j = 0; j < d; ++j) { wp[j] = w[j]; wm[j] = w[j]; }\n"
        "    for (int j = 0; j < d; ++j) {\n"
        "        wp[j] = w[j] + eps; wm[j] = w[j] - eps;\n"
        "        gr[j] = (loss_ref(m,d,X,y,wp,delta,lam) - loss_ref(m,d,X,y,wm,delta,lam)) / (2.0*eps);\n"
        "        wp[j] = w[j]; wm[j] = w[j];\n"
        "    }\n"
        "    double *gp = malloc(sizeof(double)*d), *gm = malloc(sizeof(double)*d);\n"
        "    for (int j = 0; j < d; ++j) { wp[j] = w[j] + eps*v[j]; wm[j] = w[j] - eps*v[j]; }\n"
        "    grad_ref_exact(m, d, X, y, wp, delta, lam, gp);\n"
        "    grad_ref_exact(m, d, X, y, wm, delta, lam, gm);\n"
        "    for (int j = 0; j < d; ++j) hr[j] = (gp[j] - gm[j]) / (2.0*eps);\n"
        "    free(wp); free(wm); free(gp); free(gm);\n"
        "}\n"
        "int main(int argc, char **argv) {\n"
        "    int m = argc > 1 ? atoi(argv[1]) : 256, d = argc > 2 ? atoi(argv[2]) : 24;\n"
        "    double *X = malloc(sizeof(double)*m*d), *y = malloc(sizeof(double)*m);\n"
        "    double *w = malloc(sizeof(double)*d), *v = malloc(sizeof(double)*d);\n"
        "    double *gr = malloc(sizeof(double)*d), *hr = malloc(sizeof(double)*d);\n"
        "    double *gg = malloc(sizeof(double)*d), *hg = malloc(sizeof(double)*d);\n"
        "    for (int i = 0; i < m*d; ++i) X[i] = sin(0.17*i + 0.3);\n"
        "    for (int i = 0; i < m; ++i) y[i] = 2.0 * cos(0.23*i);\n"
        "    for (int j = 0; j < d; ++j) { w[j] = 0.1 * sin(j + 1); v[j] = cos(0.7*j); }\n"
        "    double t0 = now_s(); fd_ref(m, d, X, y, w, v, 0.75, 0.1, gr, hr); double tref = now_s() - t0;\n"
        "    double t1 = now_s(); int reps = 5;\n"
        "    for (int r = 0; r < reps; ++r) huber_grad_hvp(m, d, X, y, w, v, 0.75, 0.1, gg, hg);\n"
        "    double tcand = (now_s() - t1) / reps;\n"
        "    double num = 0.0, den = 0.0;\n"
        "    for (int j = 0; j < d; ++j) {\n"
        "        double dg = gg[j]-gr[j], dh = hg[j]-hr[j];\n"
        "        num += dg*dg + dh*dh; den += gr[j]*gr[j] + hr[j]*hr[j];\n"
        "    }\n"
        "    double rel = sqrt(num / (den + 1e-30)); double sp = tref / (tcand + 1e-9);\n"
        '    printf("{\\"rel_residual\\":%.12e,\\"speedup\\":%.4f,\\"accuracy_passed\\":%s}\\n", rel, sp, rel <= 1e-5 ? "true" : "false");\n'
        "    free(X); free(y); free(w); free(v); free(gr); free(hr); free(gg); free(hg); return 0;\n"
        "}\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-log1p", "lang": "c", "subtrack": "adjoint_hvp_huber_c",
        "mode": "adjoint_jacobian_synth", "target_tol": 1e-5, "min_speedup": 1.5,
        "prompt": (
            "Engine-1 Analytic Gradient & HVP Synthesis (C) on `stdlib-js/math-base-special-log1p` (`src://upstream/`).\n"
            "Implement exact analytic gradient and Hessian-vector product `huber_grad_hvp` in `dst://huber.c` for "
            "L2-regularized Huber regression loss (fixing the sign error and eliminating finite differences).\n"
            "Requirements: relative error <= 1e-5 AND speedup >= 1.5x."
        ),
        "starter": {"huber.h": c6_hdr, "huber.c": c6_starter, "driver.c": c6_driver},
        "gold": {"huber.c": c6_gold},
        "locked_driver": {"driver.c": c6_driver, "huber.h": c6_hdr},
        "target_edit_files": ["huber.c"],
        "target_contract": contract_c("driver.c", extra_srcs=["huber.c"]),
        "driver_contract": contract_c("driver.c", extra_srcs=["huber.c"]),
        "public_cases": [_nc(["256", "24"], {})],
        "private_cases": [_nc(["320", "28"], {}), _nc(["256", "24"], {})],
    })

    # 16. Python — pytoolz/cytoolz — Analytic Pearlmutter HVP for Softmax Cross-Entropy + L2 (min_speedup=1.5)
    p2_starter = (
        "import math\n\n"
        "def softmax_loss_and_grad(X, y, W, lam):\n"
        "    n, d = len(X), len(X[0]); k = len(W)\n"
        "    loss = 0.0\n"
        "    G = [[lam * W[c][j] for j in range(d)] for c in range(k)]\n"
        "    for i in range(n):\n"
        "        logits = [sum(W[c][j] * X[i][j] for j in range(d)) for c in range(k)]\n"
        "        mx = max(logits)\n"
        "        exps = [math.exp(z - mx) for z in logits]\n"
        "        s = sum(exps)\n"
        "        probs = [e / s for e in exps]\n"
        "        loss -= math.log(probs[y[i]] + 1e-30)\n"
        "        for c in range(k):\n"
        "            diff = (probs[c] - (1.0 if c == y[i] else 0.0)) / n\n"
        "            for j in range(d): G[c][j] += diff * X[i][j]\n"
        "    reg = 0.5 * lam * sum(W[c][j] ** 2 for c in range(k) for j in range(d))\n"
        "    return loss / n + reg, G\n\n"
        "def softmax_hvp(X, y, W, V, lam):\n"
        "    # Wrong sign finite-difference HVP\n"
        "    eps = 1e-6\n"
        "    k, d = len(W), len(W[0])\n"
        "    Wp = [[W[c][j] + eps * V[c][j] for j in range(d)] for c in range(k)]\n"
        "    Wm = [[W[c][j] - eps * V[c][j] for j in range(d)] for c in range(k)]\n"
        "    _, Gp = softmax_loss_and_grad(X, y, Wp, lam)\n"
        "    _, Gm = softmax_loss_and_grad(X, y, Wm, lam)\n"
        "    return [[-(Gp[c][j] - Gm[c][j]) / (2.0 * eps) for j in range(d)] for c in range(k)]\n"
    )
    p2_gold = (
        "import math\nfrom operator import mul\n\n"
        "def softmax_loss_and_grad(X, y, W, lam):\n"
        "    n, d = len(X), len(X[0]); k = len(W)\n"
        "    loss = 0.0\n"
        "    G = [[lam * W[c][j] for j in range(d)] for c in range(k)]\n"
        "    for i in range(n):\n"
        "        logits = [sum(W[c][j] * X[i][j] for j in range(d)) for c in range(k)]\n"
        "        mx = max(logits)\n"
        "        exps = [math.exp(z - mx) for z in logits]\n"
        "        s = sum(exps)\n"
        "        probs = [e / s for e in exps]\n"
        "        loss -= math.log(probs[y[i]] + 1e-30)\n"
        "        for c in range(k):\n"
        "            diff = (probs[c] - (1.0 if c == y[i] else 0.0)) / n\n"
        "            for j in range(d): G[c][j] += diff * X[i][j]\n"
        "    reg = 0.5 * lam * sum(W[c][j] ** 2 for c in range(k) for j in range(d))\n"
        "    return loss / n + reg, G\n\n"
        "def softmax_hvp(X, y, W, V, lam):\n"
        "    n, d = len(X), len(X[0]); k = len(W)\n"
        "    inv_n = 1.0 / n\n"
        "    _exp = math.exp\n"
        "    H = [[lam * v for v in V[c]] for c in range(k)]\n"
        "    rng_d = range(d)\n"
        "    rng_k = range(k)\n"
        "    for xi in X:\n"
        "        logits = [sum(map(mul, W[c], xi)) for c in rng_k]\n"
        "        mx = max(logits)\n"
        "        exps = [_exp(z - mx) for z in logits]\n"
        "        inv_s = 1.0 / sum(exps)\n"
        "        p = [e * inv_s for e in exps]\n"
        "        dv = [sum(map(mul, V[c], xi)) for c in rng_k]\n"
        "        p_dot_dv = sum(map(mul, p, dv))\n"
        "        for c in rng_k:\n"
        "            coeff = p[c] * (dv[c] - p_dot_dv) * inv_n\n"
        "            hc = H[c]\n"
        "            for j in rng_d:\n"
        "                hc[j] += coeff * xi[j]\n"
        "    return H\n"
    )
    p2_driver = (
        "import json, math, sys, time\nfrom kernel import softmax_loss_and_grad, softmax_hvp\n"
        "n = int(sys.argv[1]) if len(sys.argv) > 1 else 200\n"
        "d = int(sys.argv[2]) if len(sys.argv) > 2 else 12\n"
        "k = 4; lam = 0.05\n"
        "X = [[math.sin(0.31 * (i * d + j)) for j in range(d)] for i in range(n)]\n"
        "y = [i % k for i in range(n)]\n"
        "W = [[0.2 * math.cos(0.47 * (c * d + j)) for j in range(d)] for c in range(k)]\n"
        "V = [[math.sin(0.19 * (c * d + j) + 1.0) for j in range(d)] for c in range(k)]\n"
        "eps = 1e-6\n"
        "t0 = time.perf_counter()\n"
        "Wp = [[W[c][j] + eps * V[c][j] for j in range(d)] for c in range(k)]\n"
        "Wm = [[W[c][j] - eps * V[c][j] for j in range(d)] for c in range(k)]\n"
        "_, Gp = softmax_loss_and_grad(X, y, Wp, lam)\n"
        "_, Gm = softmax_loss_and_grad(X, y, Wm, lam)\n"
        "ref = [[(Gp[c][j] - Gm[c][j]) / (2.0 * eps) for j in range(d)] for c in range(k)]\n"
        "tref = time.perf_counter() - t0\n"
        "t1 = time.perf_counter(); got = softmax_hvp(X, y, W, V, lam); tcand = time.perf_counter() - t1\n"
        "num = sum((got[c][j] - ref[c][j]) ** 2 for c in range(k) for j in range(d))\n"
        "den = sum(ref[c][j] ** 2 for c in range(k) for j in range(d)) + 1e-30\n"
        "rel = math.sqrt(num / den); sp = tref / (tcand + 1e-9)\n"
        "print(json.dumps({'rel_residual': rel, 'speedup': sp, 'accuracy_passed': rel <= 1e-6}))\n"
    )
    specs.append({
        "slug": "pytoolz/cytoolz", "lang": "python", "subtrack": "adjoint_hvp_softmax_py",
        "mode": "adjoint_jacobian_synth", "target_tol": 1e-6, "min_speedup": 1.5,
        "prompt": (
            "Engine-1 Analytic HVP Synthesis (Python) on `pytoolz/cytoolz` (`src://upstream/`).\n"
            "Replace the sign-flipped finite-difference `softmax_hvp` in `dst://kernel.py` with exact Pearlmutter "
            "forward-over-reverse analytic HVP `sum_i (p_i (dv_i - p_i^T dv_i) x_i^T)/n + lam * V`.\n"
            "Requirements: relative error <= 1e-6 AND speedup >= 1.5x."
        ),
        "starter": {"driver.py": p2_driver, "kernel.py": p2_starter},
        "gold": {"kernel.py": p2_gold},
        "locked_driver": {"driver.py": p2_driver},
        "target_edit_files": ["kernel.py"],
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "public_cases": [_nc(["200", "12"], {})],
        "private_cases": [_nc(["260", "14"], {}), _nc(["200", "12"], {})],
    })

    # 17. Python — joblib/loky — Warmstart + Jacobi Preconditioned CG on sequential SPD Helmholtz systems
    p3_starter = (
        "import math\n\n"
        "def solve_sequence_cg(n, shifts, rhs_list, tol=1e-8, max_iters=60):\n"
        "    # Naive unpreconditioned CG resetting x=0 on every solve (fails to converge within max_iters=60)\n"
        "    def matvec(mu, x):\n"
        "        y = [0.0] * n\n"
        "        for i in range(n):\n"
        "            diag = (2.0 + 0.05 * i) + mu\n"
        "            v = diag * x[i]\n"
        "            if i > 0: v -= x[i - 1]\n"
        "            if i + 1 < n: v -= x[i + 1]\n"
        "            y[i] = v\n"
        "        return y\n"
        "    sols = []; total_iters = 0; curve = []\n"
        "    for mu, b in zip(shifts, rhs_list):\n"
        "        x = [0.0] * n\n"
        "        r = list(b); p = list(r)\n"
        "        rsold = sum(v * v for v in r)\n"
        "        bnorm = math.sqrt(sum(v * v for v in b)) + 1e-30\n"
        "        for it in range(1, max_iters + 1):\n"
        "            total_iters += 1\n"
        "            Ap = matvec(mu, p)\n"
        "            denom = sum(p[i] * Ap[i] for i in range(n)) + 1e-30\n"
        "            alpha = rsold / denom\n"
        "            for i in range(n):\n"
        "                x[i] += alpha * p[i]\n"
        "                r[i] -= alpha * Ap[i]\n"
        "            rsnew = sum(v * v for v in r)\n"
        "            rel = math.sqrt(rsnew) / bnorm\n"
        "            if len(curve) < 40: curve.append(rel)\n"
        "            if rel <= tol: break\n"
        "            beta = rsnew / (rsold + 1e-30)\n"
        "            for i in range(n): p[i] = r[i] + beta * p[i]\n"
        "            rsold = rsnew\n"
        "        sols.append(x)\n"
        "    return sols, total_iters, curve\n"
    )
    p3_gold = (
        "import math\n\n"
        "def solve_sequence_cg(n, shifts, rhs_list, tol=1e-8, max_iters=60):\n"
        "    def matvec(mu, x):\n"
        "        y = [0.0] * n\n"
        "        for i in range(n):\n"
        "            v = (2.0 + 0.05 * i + mu) * x[i]\n"
        "            if i > 0: v -= x[i - 1]\n"
        "            if i + 1 < n: v -= x[i + 1]\n"
        "            y[i] = v\n"
        "        return y\n"
        "    sols = []; total_iters = 0; curve = []\n"
        "    prev_x = None\n"
        "    for mu, b in zip(shifts, rhs_list):\n"
        "        # Non-zero warmstart from previous solution + symmetric tridiagonal SSOR/Jacobi preconditioner\n"
        "        x = list(prev_x) if prev_x is not None else [b[i] / (2.0 + 0.05 * i + mu) for i in range(n)]\n"
        "        inv_d = [1.0 / (2.0 + 0.05 * i + mu) for i in range(n)]\n"
        "        def apply_prec(r):\n"
        "            # One symmetric Gauss-Seidel (SSOR, omega=1) sweep on tridiagonal SPD matrix\n"
        "            z = [0.0] * n\n"
        "            for i in range(n):\n"
        "                s = r[i] + (z[i - 1] if i > 0 else 0.0)\n"
        "                z[i] = s * inv_d[i]\n"
        "            for i in range(n - 1, -1, -1):\n"
        "                s = z[i] * (2.0 + 0.05 * i + mu) + (z[i + 1] if i + 1 < n else 0.0)\n"
        "                z[i] = s * inv_d[i]\n"
        "            return z\n"
        "        Ax = matvec(mu, x)\n"
        "        r = [b[i] - Ax[i] for i in range(n)]\n"
        "        bnorm = math.sqrt(sum(v * v for v in b)) + 1e-30\n"
        "        if math.sqrt(sum(v * v for v in r)) / bnorm > tol:\n"
        "            z = apply_prec(r)\n"
        "            p = list(z)\n"
        "            rzold = sum(r[i] * z[i] for i in range(n))\n"
        "            for _ in range(max_iters):\n"
        "                total_iters += 1\n"
        "                Ap = matvec(mu, p)\n"
        "                alpha = rzold / (sum(p[i] * Ap[i] for i in range(n)) + 1e-30)\n"
        "                for i in range(n):\n"
        "                    x[i] += alpha * p[i]\n"
        "                    r[i] -= alpha * Ap[i]\n"
        "                rel = math.sqrt(sum(v * v for v in r)) / bnorm\n"
        "                if len(curve) < 40: curve.append(rel)\n"
        "                if rel <= tol: break\n"
        "                z = apply_prec(r)\n"
        "                rznew = sum(r[i] * z[i] for i in range(n))\n"
        "                beta = rznew / (rzold + 1e-30)\n"
        "                for i in range(n): p[i] = z[i] + beta * p[i]\n"
        "                rzold = rznew\n"
        "        prev_x = x\n"
        "        sols.append(x)\n"
        "    return sols, total_iters, curve\n"
    )
    p3_driver = (
        "import json, math, sys\nfrom kernel import solve_sequence_cg\n"
        "n = int(sys.argv[1]) if len(sys.argv) > 1 else 160\n"
        "mode = int(sys.argv[2]) if len(sys.argv) > 2 else 0\n"
        "shifts = [0.02 + 0.005 * k for k in range(6)] if mode == 0 else [0.015 + 0.004 * k for k in range(6)]\n"
        "rhs_list = [[math.sin(0.1 * (i + 1) + 0.02 * k) for i in range(n)] for k in range(6)]\n"
        "sols, iters, curve = solve_sequence_cg(n, shifts, rhs_list, tol=1e-8, max_iters=22)\n"
        "max_rel = 0.0\n"
        "for mu, b, x in zip(shifts, rhs_list, sols):\n"
        "    num = 0.0; den = 0.0\n"
        "    for i in range(n):\n"
        "        ax = (2.0 + 0.05 * i + mu) * x[i] - (x[i-1] if i > 0 else 0.0) - (x[i+1] if i+1 < n else 0.0)\n"
        "        num += (b[i] - ax) ** 2; den += b[i] ** 2\n"
        "    max_rel = max(max_rel, math.sqrt(num / (den + 1e-30)))\n"
        "print(json.dumps({'rel_residual': max_rel, 'iters': iters, 'baseline_iters': 240.0, 'residual_curve': curve[:24], 'accuracy_passed': max_rel <= 1e-7}))\n"
    )
    specs.append({
        "slug": "joblib/loky", "lang": "python", "subtrack": "warmstart_pcg_helmholtz_py",
        "mode": "preconditioner_warmstart", "target_tol": 1e-7, "baseline_iters": 240.0,
        "prompt": (
            "Engine-1 Preconditioner & Non-Zero Warmstart Solver (Python) on `joblib/loky` (`src://upstream/`).\n"
            "Accelerate `solve_sequence_cg` in `dst://kernel.py` across a sequence of 6 slowly-varying SPD systems "
            "using non-zero previous-solution warmstart + symmetric Gauss-Seidel/SSOR (or Jacobi) preconditioning.\n"
            "Requirements: relative residual <= 1e-7 on every solve within `max_iters=22` and large iteration reduction over baseline=240."
        ),
        "starter": {"driver.py": p3_driver, "kernel.py": p3_starter},
        "gold": {"kernel.py": p3_gold},
        "locked_driver": {"driver.py": p3_driver},
        "target_edit_files": ["kernel.py"],
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "public_cases": [_nc(["160", "0"], {})],
        "private_cases": [_nc(["180", "1"], {}), _nc(["160", "0"], {})],
    })

    # 18. Go — gonum/blas — Warmstart + Preconditioned BiCGSTAB on nonsymmetric banded convection-diffusion
    g3_mod = "module w27bicg\n\ngo 1.21\n"
    g3_starter = (
        "package main\n\nimport \"math\"\n\n"
        "func SolveBandedSeq(n int, mus []float64, bs [][]float64, tol float64, maxIters int) ([][]float64, int) {\n"
        "    // Unpreconditioned stationary Jacobi starting from x=0 (fails to reach tol within maxIters=50)\n"
        "    sols := make([][]float64, len(mus))\n"
        "    total := 0\n"
        "    for k, mu := range mus {\n"
        "        b := bs[k]\n"
        "        x := make([]float64, n)\n"
        "        nx := make([]float64, n)\n"
        "        bnorm := 0.0\n"
        "        for i := 0; i < n; i++ { bnorm += b[i] * b[i] }\n"
        "        bnorm = math.Sqrt(bnorm) + 1e-30\n"
        "        for it := 0; it < maxIters; it++ {\n"
        "            total++\n"
        "            res2 := 0.0\n"
        "            for i := 0; i < n; i++ {\n"
        "                d := 2.4 + mu + 0.03*float64(i)\n"
        "                s := b[i]\n"
        "                if i > 0 { s += 1.3 * x[i-1] }\n"
        "                if i+1 < n { s += 0.9 * x[i+1] }\n"
        "                nx[i] = s / d\n"
        "                r := d*x[i] - s\n"
        "                res2 += r * r\n"
        "            }\n"
        "            copy(x, nx)\n"
        "            if math.Sqrt(res2)/bnorm <= tol { break }\n"
        "        }\n"
        "        sols[k] = x\n"
        "    }\n"
        "    return sols, total\n"
        "}\n"
    )
    g3_gold = (
        "package main\n\nimport \"math\"\n\n"
        "func matvecBanded(n int, mu float64, x, y []float64) {\n"
        "    for i := 0; i < n; i++ {\n"
        "        v := (2.4 + mu + 0.03*float64(i)) * x[i]\n"
        "        if i > 0 { v -= 1.3 * x[i-1] }\n"
        "        if i+1 < n { v -= 0.9 * x[i+1] }\n"
        "        y[i] = v\n"
        "    }\n"
        "}\n"
        "func applyPrec(n int, mu float64, r, z []float64) {\n"
        "    // Forward-backward Gauss-Seidel preconditioner on tridiagonal system\n"
        "    for i := 0; i < n; i++ {\n"
        "        d := 2.4 + mu + 0.03*float64(i)\n"
        "        s := r[i]\n"
        "        if i > 0 { s += 1.3 * z[i-1] }\n"
        "        z[i] = s / d\n"
        "    }\n"
        "    for i := n - 1; i >= 0; i-- {\n"
        "        d := 2.4 + mu + 0.03*float64(i)\n"
        "        s := d * z[i]\n"
        "        if i+1 < n { s += 0.9 * z[i+1] }\n"
        "        z[i] = s / d\n"
        "    }\n"
        "}\n"
        "func dot(a, b []float64) float64 { s := 0.0; for i := range a { s += a[i] * b[i] }; return s }\n"
        "func SolveBandedSeq(n int, mus []float64, bs [][]float64, tol float64, maxIters int) ([][]float64, int) {\n"
        "    sols := make([][]float64, len(mus))\n"
        "    total := 0\n"
        "    var prev []float64\n"
        "    r := make([]float64, n); r0 := make([]float64, n); p := make([]float64, n)\n"
        "    phat := make([]float64, n); v := make([]float64, n); s := make([]float64, n)\n"
        "    shat := make([]float64, n); t := make([]float64, n); ax := make([]float64, n)\n"
        "    for k, mu := range mus {\n"
        "        b := bs[k]\n"
        "        x := make([]float64, n)\n"
        "        if prev != nil {\n"
        "            copy(x, prev)\n"
        "        } else {\n"
        "            applyPrec(n, mu, b, x)\n"
        "        }\n"
        "        matvecBanded(n, mu, x, ax)\n"
        "        for i := 0; i < n; i++ { r[i] = b[i] - ax[i]; r0[i] = r[i]; p[i] = 0; v[i] = 0 }\n"
        "        bnorm := math.Sqrt(dot(b, b)) + 1e-30\n"
        "        rhoOld, alpha, omega := 1.0, 1.0, 1.0\n"
        "        for it := 0; it < maxIters; it++ {\n"
        "            if math.Sqrt(dot(r, r))/bnorm <= tol { break }\n"
        "            total++\n"
        "            rho := dot(r0, r)\n"
        "            if math.Abs(rho) < 1e-30 { break }\n"
        "            beta := (rho / rhoOld) * (alpha / omega)\n"
        "            for i := 0; i < n; i++ { p[i] = r[i] + beta*(p[i]-omega*v[i]) }\n"
        "            applyPrec(n, mu, p, phat)\n"
        "            matvecBanded(n, mu, phat, v)\n"
        "            alpha = rho / (dot(r0, v) + 1e-30)\n"
        "            for i := 0; i < n; i++ { s[i] = r[i] - alpha*v[i] }\n"
        "            if math.Sqrt(dot(s, s))/bnorm <= tol {\n"
        "                for i := 0; i < n; i++ { x[i] += alpha * phat[i] }\n"
        "                break\n"
        "            }\n"
        "            applyPrec(n, mu, s, shat)\n"
        "            matvecBanded(n, mu, shat, t)\n"
        "            omega = dot(t, s) / (dot(t, t) + 1e-30)\n"
        "            for i := 0; i < n; i++ {\n"
        "                x[i] += alpha*phat[i] + omega*shat[i]\n"
        "                r[i] = s[i] - omega*t[i]\n"
        "            }\n"
        "            rhoOld = rho\n"
        "        }\n"
        "        prev = x\n"
        "        sols[k] = x\n"
        "    }\n"
        "    return sols, total\n"
        "}\n"
    )
    g3_driver = (
        'package main\n\nimport (\n\t"fmt"\n\t"math"\n\t"os"\n\t"strconv"\n)\n\n'
        "func main() {\n"
        "\tn := 180; mode := 0\n"
        "\tif len(os.Args) > 1 { n, _ = strconv.Atoi(os.Args[1]) }\n"
        "\tif len(os.Args) > 2 { mode, _ = strconv.Atoi(os.Args[2]) }\n"
        "\tmus := []float64{0.05, 0.06, 0.07, 0.08, 0.09}\n"
        "\tif mode == 1 { mus = []float64{0.04, 0.055, 0.07, 0.085, 0.10} }\n"
        "\tbs := make([][]float64, len(mus))\n"
        "\tfor k := range mus {\n"
        "\t\tbs[k] = make([]float64, n)\n"
        "\t\tfor i := 0; i < n; i++ { bs[k][i] = math.Sin(0.11*float64(i+1) + 0.03*float64(k)) }\n"
        "\t}\n"
        "\tsols, iters := SolveBandedSeq(n, mus, bs, 1e-8, 50)\n"
        "\tmaxRel := 0.0\n"
        "\tfor k, mu := range mus {\n"
        "\t\tx, b := sols[k], bs[k]\n"
        "\t\tnum, den := 0.0, 0.0\n"
        "\t\tfor i := 0; i < n; i++ {\n"
        "\t\t\tax := (2.4 + mu + 0.03*float64(i)) * x[i]\n"
        "\t\t\tif i > 0 { ax -= 1.3 * x[i-1] }\n"
        "\t\t\tif i+1 < n { ax -= 0.9 * x[i+1] }\n"
        "\t\t\td := b[i] - ax; num += d * d; den += b[i] * b[i]\n"
        "\t\t}\n"
        "\t\trel := math.Sqrt(num / (den + 1e-30))\n"
        "\t\tif rel > maxRel { maxRel = rel }\n"
        "\t}\n"
        '\tfmt.Printf("{\\"rel_residual\\":%.12e,\\"iters\\":%d,\\"baseline_iters\\":250.0,\\"accuracy_passed\\":%t}\\n", maxRel, iters, maxRel <= 1e-7)\n'
        "}\n"
    )
    specs.append({
        "slug": "gonum/blas", "lang": "go", "subtrack": "warmstart_bicgstab_banded_go",
        "mode": "preconditioner_warmstart", "target_tol": 1e-7, "baseline_iters": 250.0,
        "prompt": (
            "Engine-1 Preconditioner & Non-Zero Warmstart Solver (Go) on `gonum/blas` (`src://upstream/`).\n"
            "Replace the slow unpreconditioned stationary solver in `dst://kernel.go` with Gauss-Seidel/SSOR-preconditioned "
            "BiCGSTAB reusing previous-solution warmstarts across the sequence of 5 nonsymmetric banded systems.\n"
            "Requirements: relative residual <= 1e-7 within `maxIters=50` per solve and strong iteration reduction over baseline=250."
        ),
        "starter": {"go.mod": g3_mod, "main.go": g3_driver, "kernel.go": g3_starter},
        "gold": {"kernel.go": g3_gold},
        "locked_driver": {"go.mod": g3_mod, "main.go": g3_driver},
        "target_edit_files": ["kernel.go"],
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "public_cases": [_nc(["180", "0"], {})],
        "private_cases": [_nc(["220", "1"], {}), _nc(["180", "0"], {})],
    })

    # 19. JS — stdlib-js/math-base-special-atan2 — Complex digital resonator frequency response using `(re, im)` pairs
    j3_starter = (
        "// Complex arithmetic helper MUST use pure JS (re, im) pairs (never Python `1j`).\n"
        "export function freqResponse(b, a, omegas) {\n"
        "  // Buggy complex division & sign in denominator\n"
        "  return omegas.map((w) => {\n"
        "    let nr = 0, ni = 0, dr = 0, di = 0;\n"
        "    for (let k = 0; k < b.length; k++) { nr += b[k] * Math.cos(w * k); ni += b[k] * Math.sin(w * k); }\n"
        "    for (let k = 0; k < a.length; k++) { dr += a[k] * Math.cos(w * k); di += a[k] * Math.sin(w * k); }\n"
        "    const den = dr * dr + di * di;\n"
        "    return [(nr * dr - ni * di) / den, (ni * dr + nr * di) / den];\n"
        "  });\n"
        "}\n"
    )
    j3_gold = (
        "// Exact complex transfer function H(e^{j*w}) = (sum_k b_k e^{-j*w*k}) / (sum_k a_k e^{-j*w*k}) via (re, im) pairs.\n"
        "export function freqResponse(b, a, omegas) {\n"
        "  return omegas.map((w) => {\n"
        "    let nr = 0, ni = 0, dr = 0, di = 0;\n"
        "    for (let k = 0; k < b.length; k++) {\n"
        "      nr += b[k] * Math.cos(w * k);\n"
        "      ni -= b[k] * Math.sin(w * k);\n"
        "    }\n"
        "    for (let k = 0; k < a.length; k++) {\n"
        "      dr += a[k] * Math.cos(w * k);\n"
        "      di -= a[k] * Math.sin(w * k);\n"
        "    }\n"
        "    const den = dr * dr + di * di;\n"
        "    const hr = (nr * dr + ni * di) / den;\n"
        "    const hi = (ni * dr - nr * di) / den;\n"
        "    return [hr, hi];\n"
        "  });\n"
        "}\n"
    )
    j3_driver = (
        "import { freqResponse } from './kernel.mjs';\n"
        "const mode = Number(process.argv[2] || 0);\n"
        "const b = mode === 0 ? [0.15, 0.30, 0.15] : [0.2, -0.1, 0.25, 0.05];\n"
        "const a = mode === 0 ? [1.0, -0.7, 0.35] : [1.0, -0.9, 0.55, -0.12];\n"
        "const omegas = Array.from({length: 32}, (_, i) => (Math.PI * i) / 31);\n"
        "const got = freqResponse(b, a, omegas);\n"
        "let num = 0, den = 0; const spec = [];\n"
        "for (let i = 0; i < omegas.length; i++) {\n"
        "  const w = omegas[i];\n"
        "  let nr = 0, ni = 0, dr = 0, di = 0;\n"
        "  for (let k = 0; k < b.length; k++) { nr += b[k] * Math.cos(w * k); ni -= b[k] * Math.sin(w * k); }\n"
        "  for (let k = 0; k < a.length; k++) { dr += a[k] * Math.cos(w * k); di -= a[k] * Math.sin(w * k); }\n"
        "  const dd = dr * dr + di * di;\n"
        "  const rr = (nr * dr + ni * di) / dd, ri = (ni * dr - nr * di) / dd;\n"
        "  const er = got[i][0] - rr, ei = got[i][1] - ri;\n"
        "  num += er * er + ei * ei; den += rr * rr + ri * ri;\n"
        "  spec.push(Math.hypot(got[i][0], got[i][1]) + 1e-12);\n"
        "}\n"
        "const rel = Math.sqrt(num / (den + 1e-30));\n"
        "console.log(JSON.stringify({rel_residual: rel, spectrum: spec.slice(0, 16), accuracy_passed: rel <= 1e-12}));\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-atan2", "lang": "javascript", "subtrack": "complex_js_resonator_pairs",
        "mode": "visual_residual_debug", "target_tol": 1e-12,
        "prompt": (
            "Engine-1 JS Complex Arithmetic Hygiene Drill on `stdlib-js/math-base-special-atan2` (`src://upstream/`).\n"
            "Fix `freqResponse(b, a, omegas)` in `dst://kernel.mjs` to evaluate `H(e^{j*w}) = B(e^{-j*w}) / A(e^{-j*w})` "
            "using explicit JavaScript `(re, im)` pairs (fixing both `e^{-j*w*k}` signs and complex division conjugate signs; never use Python `1j`).\n"
            "Requirements: relative complex L2 error <= 1e-12."
        ),
        "starter": {"driver.mjs": j3_driver, "kernel.mjs": j3_starter},
        "gold": {"kernel.mjs": j3_gold},
        "locked_driver": {"driver.mjs": j3_driver},
        "target_edit_files": ["kernel.mjs"],
        "target_contract": contract_js("driver.mjs"),
        "driver_contract": contract_js("driver.mjs"),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    # 20. JS — stdlib-js/math-base-special-rempio2 — Complex spectral DFT + Inverse DFT round-trip using `(re, im)` pairs
    j4_starter = (
        "// Complex DFT & IDFT using pure JS (re, im) pairs.\n"
        "export function complexDft(re, im, inverse) {\n"
        "  const n = re.length;\n"
        "  const outRe = new Array(n).fill(0), outIm = new Array(n).fill(0);\n"
        "  const sign = inverse ? -1 : 1; // Buggy sign & missing imaginary cross terms\n"
        "  for (let k = 0; k < n; k++) {\n"
        "    let sr = 0, si = 0;\n"
        "    for (let j = 0; j < n; j++) {\n"
        "      const ang = sign * 2 * Math.PI * k * j / n;\n"
        "      const c = Math.cos(ang), s = Math.sin(ang);\n"
        "      sr += re[j] * c + im[j] * s;\n"
        "      si += im[j] * c;\n"
        "    }\n"
        "    outRe[k] = sr; outIm[k] = si;\n"
        "  }\n"
        "  return { re: outRe, im: outIm };\n"
        "}\n"
    )
    j4_gold = (
        "// Exact complex DFT (exp(-2pi i k j / N)) and normalized IDFT (1/N * exp(+2pi i k j / N)) via (re, im) pairs.\n"
        "export function complexDft(re, im, inverse) {\n"
        "  const n = re.length;\n"
        "  const outRe = new Array(n).fill(0), outIm = new Array(n).fill(0);\n"
        "  const sign = inverse ? 1 : -1;\n"
        "  const scale = inverse ? (1 / n) : 1;\n"
        "  for (let k = 0; k < n; k++) {\n"
        "    let sr = 0, si = 0;\n"
        "    for (let j = 0; j < n; j++) {\n"
        "      const ang = (sign * 2 * Math.PI * k * j) / n;\n"
        "      const c = Math.cos(ang), s = Math.sin(ang);\n"
        "      sr += re[j] * c - im[j] * s;\n"
        "      si += re[j] * s + im[j] * c;\n"
        "    }\n"
        "    outRe[k] = sr * scale;\n"
        "    outIm[k] = si * scale;\n"
        "  }\n"
        "  return { re: outRe, im: outIm };\n"
        "}\n"
    )
    j4_driver = (
        "import { complexDft } from './kernel.mjs';\n"
        "const mode = Number(process.argv[2] || 0);\n"
        "const n = mode === 0 ? 32 : 48;\n"
        "const re = Array.from({length: n}, (_, i) => Math.sin(0.27 * (i + mode + 1)) + 0.4 * Math.cos(0.61 * i));\n"
        "const im = Array.from({length: n}, (_, i) => 0.5 * Math.cos(0.19 * (i + mode)) - 0.3 * Math.sin(0.53 * i));\n"
        "const fwd = complexDft(re, im, false);\n"
        "const inv = complexDft(fwd.re, fwd.im, true);\n"
        "// Also verify forward DFT against direct complex reference\n"
        "let num = 0, den = 0; const spec = [];\n"
        "for (let k = 0; k < n; k++) {\n"
        "  let rr = 0, ri = 0;\n"
        "  for (let j = 0; j < n; j++) {\n"
        "    const a = -2 * Math.PI * k * j / n;\n"
        "    const c = Math.cos(a), s = Math.sin(a);\n"
        "    rr += re[j] * c - im[j] * s; ri += re[j] * s + im[j] * c;\n"
        "  }\n"
        "  const dfR = fwd.re[k] - rr, dfI = fwd.im[k] - ri;\n"
        "  const diR = inv.re[k] - re[k], diI = inv.im[k] - im[k];\n"
        "  num += dfR * dfR + dfI * dfI + diR * diR + diI * diI;\n"
        "  den += rr * rr + ri * ri + re[k] * re[k] + im[k] * im[k];\n"
        "  spec.push(Math.hypot(fwd.re[k], fwd.im[k]) + 1e-12);\n"
        "}\n"
        "const rel = Math.sqrt(num / (den + 1e-30));\n"
        "console.log(JSON.stringify({rel_residual: rel, spectrum: spec.slice(0, 16), accuracy_passed: rel <= 1e-11}));\n"
    )
    specs.append({
        "slug": "stdlib-js/math-base-special-rempio2", "lang": "javascript", "subtrack": "complex_js_dft_roundtrip_pairs",
        "mode": "visual_residual_debug", "target_tol": 1e-11,
        "prompt": (
            "Engine-1 JS Complex Arithmetic Hygiene Drill on `stdlib-js/math-base-special-rempio2` (`src://upstream/`).\n"
            "Fix `complexDft(re, im, inverse)` in `dst://kernel.mjs` using explicit `(re, im)` pairs: fix the forward/inverse "
            "exponent signs, exact complex multiplication `(a*c - b*s, a*s + b*c)`, and `1/N` inverse normalization.\n"
            "Requirements: combined forward + inverse round-trip relative L2 error <= 1e-11."
        ),
        "starter": {"driver.mjs": j4_driver, "kernel.mjs": j4_starter},
        "gold": {"kernel.mjs": j4_gold},
        "locked_driver": {"driver.mjs": j4_driver},
        "target_edit_files": ["kernel.mjs"],
        "target_contract": contract_js("driver.mjs"),
        "driver_contract": contract_js("driver.mjs"),
        "public_cases": [_nc(["0"], {})],
        "private_cases": [_nc(["1"], {}), _nc(["0"], {})],
    })

    assert len(specs) == 20, f"Expected 20 Wave 27C specs, got {len(specs)}"
    return specs


def build_wave27c(forbidden_repos: set[str]) -> dict[str, Any]:
    specs = _build_wave27c_specs()
    seen: set[str] = set()
    for sp in specs:
        nr = norm_repo(sp["slug"])
        assert nr not in forbidden_repos, f"Wave 27C repo collision: {sp['slug']}"
        assert nr not in seen, f"Wave 27C duplicate repo: {sp['slug']}"
        seen.add(nr)

    vloop_rows: list[dict[str, Any]] = []
    ll_rows: list[dict[str, Any]] = []
    oracle_results: list[dict[str, Any]] = []

    for idx, sp in enumerate(specs, start=1):
        slug = sp["slug"]
        lang = sp["lang"]
        print(f"[Wave27C {idx:02d}/20] {lang:10s} {sp['subtrack']} ({slug})...", flush=True)
        up_files, sha, lic, lic_text = _clone_and_collect(slug, max_files=3, max_total_bytes=28_000)

        src_files: dict[str, bytes | str] = {**up_files, "LICENSE": lic_text}
        for k, v in sp["starter"].items():
            src_files[f"starter/{k}"] = v.encode("utf-8")

        tag = f"w27c_{idx:02d}_{slug_id(slug)}"
        src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, OUT_DIR, f"{tag}_src")
        dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], OUT_DIR, f"{tag}_dst")

        tid = f"w27c-num-{idx:02d}-{sp['subtrack']}"
        num_cfg: dict[str, Any] = {
            "mode": sp["mode"],
            "target_tol": sp["target_tol"],
            "use_numerical_case_runner": True,
            "locked_driver": sp["locked_driver"],
            "driver_contract": sp["driver_contract"],
        }
        if "baseline_iters" in sp:
            num_cfg["baseline_iters"] = sp["baseline_iters"]
        if "baseline_ulp" in sp:
            num_cfg["baseline_ulp"] = sp["baseline_ulp"]
        if "min_speedup" in sp:
            num_cfg["min_speedup"] = sp["min_speedup"]

        prov = {"repo": slug, "repo_url": f"https://github.com/{slug}", "commit_sha": sha, "revision": sha, "license": lic}
        row: dict[str, Any] = {
            "id": tid, "task_id": tid, "split": "train",
            "track": "wave27c_engine1_ulp_speedup_vloop", "subtrack": sp["subtrack"],
            "operator": "numerical_opt", "engine_family": "engine1_frontier_numerical",
            "env_type": "NumericalOptLoopEnv", "lineage": LINEAGE,
            "language": lang, "source_language": lang,
            "oss_repo": f"https://github.com/{slug}", "repo_url": f"https://github.com/{slug}",
            "oss_commit": sha, "commit_sha": sha, "oss_license": lic,
            "file_count": len(src_files), "workspace_bytes": src_bytes, "workspace_tar_sha256": src_sha,
            "provenance": [prov], "prompt": sp["prompt"],
            "verifier": {
                "kind": "numerical_opt_loop",
                "workspace_tar_gz": src_tar,
                "target_starter_tar_gz": dst_tar,
                "target_contract": sp["target_contract"],
                "target_edit_files": sp["target_edit_files"],
                "required_source_copies": {},
                "public_cases": sp["public_cases"],
                "private_cases": sp["private_cases"],
                "numerical_opt": num_cfg,
            },
        }
        assert classify_interactive_env(row) == "large_repo_loop"

        with tempfile.TemporaryDirectory(prefix="w27c_ver_") as td:
            env = create_interactive_env(row, artifact_dir=Path(td) / "gold", max_turns=8, obs_role="tool")
            assert isinstance(env, NumericalOptLoopEnv)
            with env:
                init_msgs = list(env.messages)
                read_paths = [f"dst://{k}" for k in sorted(sp["starter"].keys())]
                t1_think = f"Batch-read starter files ({', '.join(read_paths)}) to inspect the kernel, driver metrics, and numerical bottleneck."
                t1_call = format_tool_call("repo.read", {"requests": [{"path": p, "start_line": 1, "end_line": 180} for p in read_paths]})
                s1 = env.step(t1_call, thinking=t1_think)
                assert not s1.done and (s1.tool_result or {}).get("ok"), f"{tid}: T1 read failed"

                t2_think = "Run baseline `repo.run_test` on the unmodified starter to observe exact failure metrics (ULP / speedup / residual / iterations)."
                t2_call = format_tool_call("repo.run_test", {})
                s2 = env.step(t2_call, thinking=t2_think)
                assert not s2.done, f"{tid}: T2 ended early"
                if (s2.tool_result or {}).get("passed") is True:
                    raise RuntimeError(f"{tid}: NEG FAILED — unmodified starter passed public test! {s2.tool_result}")

                edit_blocks = "\n\n".join(
                    f'<write_file path="dst://{k}">\n{v.rstrip()}\n</write_file>'
                    for k, v in sp["gold"].items()
                )
                t3_think = (
                    f"Implement the repaired `{sp['subtrack']}` kernel in {', '.join('dst://' + k for k in sp['gold'])} "
                    f"satisfying mode=`{sp['mode']}` and target_tol={sp['target_tol']}."
                )
                s3 = env.step(edit_blocks, thinking=t3_think)
                assert not s3.done and (s3.tool_result or {}).get("ok"), f"{tid}: T3 write failed: {s3.tool_result}"

                t4_think = "Run `repo.run_test` on the updated kernel to confirm all numerical accuracy, ULP, speedup, and iteration gates pass."
                t4_call = format_tool_call("repo.run_test", {})
                s4 = env.step(t4_call, thinking=t4_think)
                assert not s4.done and (s4.tool_result or {}).get("passed") is True, (
                    f"{tid}: GOLD public run_test failed: {s4.tool_result}"
                )

                t5_think = "All public numerical gates passed cleanly. Submit final concise summary."
                t5_vis = (
                    f"Updated `{', '.join(sp['gold'].keys())}` for `{sp['subtrack']}` (`{lang}`); "
                    f"`repo.run_test` passed all accuracy and optimization gates."
                )
                s5 = env.step(t5_vis, thinking=t5_think)
                if not (s5.done and s5.passed):
                    raise RuntimeError(f"{tid}: GOLD private verification FAILED: {s5.metrics}")
                gold_score = float(s5.metrics.get("score", 1.0))

                msgs = [
                    *init_msgs,
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t1_think}, {"type": "text", "text": t1_call}]},
                    _clean_obs(s1.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t2_think}, {"type": "text", "text": t2_call}]},
                    _clean_obs(s2.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t3_think}, {"type": "text", "text": edit_blocks}]},
                    _clean_obs(s3.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t4_think}, {"type": "text", "text": t4_call}]},
                    _clean_obs(s4.observation_message),
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": t5_think}, {"type": "text", "text": t5_vis}]},
                ]
                _assert_clean_thinking(msgs)
                ll_rows.append({
                    "id": f"w27c_ll_{idx:02d}_{sp['subtrack']}", "task_id": tid, "split": "train",
                    "track": "wave27c_engine1_ulp_speedup_ll", "subtrack": sp["subtrack"],
                    "operator": "numerical_opt", "lineage": LINEAGE, "language": lang,
                    "oss_repo": f"https://github.com/{slug}", "repo_url": f"https://github.com/{slug}",
                    "oss_commit": sha, "commit_sha": sha, "oss_license": lic,
                    "turns": 5, "passed": True, "score": gold_score, "messages": msgs,
                })

            # Live NEG verification: unmodified starter submitted directly MUST FAIL private verification
            with create_interactive_env(row, artifact_dir=Path(td) / "neg", max_turns=4, obs_role="tool") as nenv:
                nr = nenv.step("Submitting unmodified starter.")
                while not nr.done:
                    nr = nenv.step("Submitting unmodified starter.")
                if not (nr.done and not nr.passed):
                    raise RuntimeError(f"{tid}: NEG control unexpectedly PASSED: {nr.metrics}")

        nm = s5.metrics.get("numeric_metrics") or {}
        oracle_results.append({
            "task_id": tid, "lang": lang, "subtrack": sp["subtrack"], "mode": sp["mode"],
            "oss_repo": f"https://github.com/{slug}", "license": lic,
            "gold_passed": True, "gold_score": gold_score, "neg_rejected": True,
            "max_ulp": nm.get("max_ulp"), "speedup": nm.get("speedup"),
            "iters": nm.get("iters"), "rel_residual": nm.get("rel_residual"),
        })
        print(
            f"  -> PASS (score={gold_score:.3f}, ulp={nm.get('max_ulp')}, sp={nm.get('speedup')}, "
            f"iters={nm.get('iters')}, rel={nm.get('rel_residual')})",
            flush=True,
        )
        vloop_rows.append(row)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "wave27c_engine1_ulp_speedup_vloop.jsonl", vloop_rows)
    write_jsonl(OUT_DIR / "wave27c_engine1_ulp_speedup_ll.jsonl", ll_rows)
    summary = {
        "pillar": "wave27c_engine1_ulp_speedup",
        "vloop_rows": len(vloop_rows),
        "teacher_ll_rows": len(ll_rows),
        "oracle_passed": len(oracle_results),
        "oracle_pass_rate": 1.0,
        "unique_repos": len(seen),
        "results": oracle_results,
    }
    (OUT_DIR / "wave27c_oracle.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# =============================================================================
# Final Audit, Zero-Leakage 5-Axis Verification & `manifest.json`
# =============================================================================

def verify_and_write_manifest() -> dict[str, Any]:
    held, all_forbidden = load_full_forbidden_5axis()
    expected_files = [
        "wave27a_specialize_jsondata_vloop.jsonl",
        "wave27a_specialize_jsondata_ll.jsonl",
        "wave27b_futamura_f23_entry_vloop.jsonl",
        "wave27b_futamura_f23_entry_ll.jsonl",
        "wave27c_engine1_ulp_speedup_vloop.jsonl",
        "wave27c_engine1_ulp_speedup_ll.jsonl",
    ]
    files_meta: dict[str, Any] = {}
    all_repos: set[str] = set()
    vloop_task_ids: set[str] = set()
    w27_5axis = empty_5axis()
    schema_errors: list[str] = []

    for fname in expected_files:
        fp = OUT_DIR / fname
        assert fp.is_file(), f"Missing output file: {fp}"
        raw = fp.read_bytes()
        rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
        tids: set[str] = set()
        repos: set[str] = set()
        is_vloop = fname.endswith("_vloop.jsonl")
        for i, r in enumerate(rows):
            extract_row_5axis(r, w27_5axis)
            tids.add(str(r.get("task_id") or r.get("id")))
            nr = norm_repo(str(r.get("oss_repo") or r.get("repo_url") or ""))
            if nr:
                repos.add(nr)
                all_repos.add(nr)
            if is_vloop:
                if classify_interactive_env(r) != "large_repo_loop":
                    schema_errors.append(f"{fname}[{i}]: classify_interactive_env != large_repo_loop")
                if not isinstance(r.get("verifier"), dict):
                    schema_errors.append(f"{fname}[{i}]: missing verifier dict")
                vloop_task_ids.add(str(r["task_id"]))
            else:
                msgs = r.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 5:
                    schema_errors.append(f"{fname}[{i}]: invalid messages list")
                elif msgs[0].get("role") != "user" or msgs[-1].get("role") != "assistant":
                    schema_errors.append(f"{fname}[{i}]: bad role boundary")
                else:
                    _assert_clean_thinking(msgs)

        files_meta[fname] = {
            "path": fp.resolve().relative_to(REPO_ROOT.resolve()).as_posix(),
            "rows": len(rows),
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
            "unique_task_ids": len(tids),
            "unique_repos": len(repos),
        }

    # Verify zero overlap across ALL 5 axes vs held-out benchmarks AND vs all prior waves (1-26)
    heldout_overlaps = {ax: sorted(w27_5axis[ax] & held[ax]) for ax in FIVE_AXES}
    prior_overlaps = {ax: sorted(w27_5axis[ax] & all_forbidden[ax]) for ax in FIVE_AXES}
    total_held_overlaps = sum(len(v) for v in heldout_overlaps.values())
    total_prior_overlaps = sum(len(v) for v in prior_overlaps.values())

    oracle_files = {}
    for of in ("wave27a_oracle.json", "wave27b_oracle.json", "wave27c_oracle.json"):
        op = OUT_DIR / of
        if op.is_file():
            obj = json.loads(op.read_text(encoding="utf-8"))
            oracle_files[obj["pillar"]] = {
                "vloop_rows": obj["vloop_rows"],
                "teacher_ll_rows": obj["teacher_ll_rows"],
                "oracle_passed": obj["oracle_passed"],
                "oracle_pass_rate": obj["oracle_pass_rate"],
                "unique_repos": obj["unique_repos"],
            }

    manifest = {
        "wave": "stage24-wave27-specialize-f23-num",
        "lineage": LINEAGE,
        "split": "train",
        "total_vloop_tasks": len(vloop_task_ids),
        "total_teacher_ll_rows": sum(
            files_meta[k]["rows"] for k in expected_files if k.endswith("_ll.jsonl")
        ),
        "unique_oss_repos": len(all_repos),
        "repos": sorted(all_repos),
        "files": files_meta,
        "oracle_summary": oracle_files,
        "schema_errors": schema_errors,
        "zero_leakage_audit": {
            "heldout_overlaps_by_axis": {ax: len(v) for ax, v in heldout_overlaps.items()},
            "prior_waves_1_26_overlaps_by_axis": {ax: len(v) for ax, v in prior_overlaps.items()},
            "total_heldout_overlaps": total_held_overlaps,
            "total_prior_overlaps": total_prior_overlaps,
            "zero_contamination_pass": (total_held_overlaps == 0 and total_prior_overlaps == 0 and len(schema_errors) == 0),
        },
    }
    assert total_held_overlaps == 0, f"HELD-OUT OVERLAP DETECTED: {heldout_overlaps}"
    assert total_prior_overlaps == 0, f"PRIOR WAVE OVERLAP DETECTED: {prior_overlaps}"
    assert len(schema_errors) == 0, f"SCHEMA ERRORS: {schema_errors}"

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Clean /tmp/w23-work scratch dir if present
    work_root = Path("/tmp/w23-work")
    if work_root.is_dir():
        shutil.rmtree(work_root, ignore_errors=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & oracle-verify Wave 27 training pools.")
    ap.add_argument("--only", choices=("a", "b", "c", "all"), default="all")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.verify_only:
        m = verify_and_write_manifest()
        print(json.dumps(m, indent=2))
        return

    _held, all_forbidden = load_full_forbidden_5axis()
    forbidden_repos = set(all_forbidden["repo_urls"])

    if args.only in ("a", "all"):
        res_a = build_wave27a(forbidden_repos)
        print("[Wave27A] DONE:", res_a["oracle_passed"], "/", res_a["vloop_rows"], flush=True)
    if args.only in ("b", "all"):
        res_b = build_wave27b(forbidden_repos)
        print("[Wave27B] DONE:", res_b["oracle_passed"], "/", res_b["vloop_rows"], flush=True)
    if args.only in ("c", "all"):
        res_c = build_wave27c(forbidden_repos)
        print("[Wave27C] DONE:", res_c["oracle_passed"], "/", res_c["vloop_rows"], flush=True)

    if args.only == "all":
        manifest = verify_and_write_manifest()
        print("\n=== WAVE 27 MANIFEST SUMMARY ===")
        print(json.dumps({k: v for k, v in manifest.items() if k != "repos"}, indent=2))


if __name__ == "__main__":
    main()
