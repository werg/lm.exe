"""Track 7 — `large-repo-code-search` (20 tasks: 10 JS/TS + 10 Python, 5 causal pairs).

Brand-new >120-file JS/TS and Python repositories (135-168 files each, strictly above
`ADAPTIVE_MANIFEST_FILE_THRESHOLD = 120`), triggering the Adaptive Directory-Summary Manifest
and requiring `code.list` + `code.search` + `code.load(outline/imports/range)`.
Strictly disjoint from Wave 4/6/Stage 12/RealExecBench v1.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from tinker_js.runner import Bridge
from tinker_py.codebase import ADAPTIVE_MANIFEST_FILE_THRESHOLD, normalized_multifile_source_hash
from tinker_py.codec import encode_readable

TRACK_NAME = "large-repo-code-search"


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _js_codebase_source_hash(files: dict[str, str], entry_file: str, entry: str) -> str:
    ordered = [[p, files[p]] for p in sorted(files.keys())]
    return _sha256(_json_compact({"entryFile": entry_file, "entry": entry, "files": ordered}))


def _find_lines(source: str, start_marker: str, end_marker: str) -> tuple[int, int]:
    lines = source.splitlines()
    s = next(i for i, ln in enumerate(lines, 1) if start_marker in ln)
    e = next(i for i, ln in enumerate(lines, 1) if i >= s and end_marker in ln)
    return s, e


def _tool_msg(calls: list[tuple[str, str, list[Any]]], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": [
            {
                "type": "function",
                "id": cid,
                "function": {"name": op, "arguments": _json_compact({"arguments": args})},
            }
            for cid, op, args in calls
        ],
    }


def _complete_msg(action: dict[str, Any], thinking: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": thinking},
            {"type": "text", "text": "```json\n" + _json_compact(action) + "\n```"},
        ],
    }


# ---------------------------------------------------------------------------
# Brand-new >120-file JS/TS Repository Generator (136-164 files)
# ---------------------------------------------------------------------------

_JS_DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "telemetry-mesh",
        "lang": "ts",
        "prefix": "mesh",
        "target_file": "src/policies/mesh_scorer.ts",
        "helper_file": "src/pricing/mesh_weights.ts",
        "entry_file": "src/core/dispatcher.ts",
        "entry": "evaluateTelemetry",
        "search_sym": "computeMeshPenalty",
        "base_mult": 7,
        "mod_cap": 113,
        "extra_files": 134,
        "env_key": "MESH_TIER",
    },
    {
        "slug": "freight-routing",
        "lang": "js",
        "prefix": "frt",
        "target_file": "src/routing/corridor_calc.js",
        "helper_file": "src/validators/axle_limits.js",
        "entry_file": "src/core/planner.js",
        "entry": "planCorridor",
        "search_sym": "scoreCorridorRisk",
        "base_mult": 9,
        "mod_cap": 127,
        "extra_files": 140,
        "env_key": "CORRIDOR_MODE",
    },
    {
        "slug": "grid-balancer",
        "lang": "ts",
        "prefix": "grd",
        "target_file": "src/adapters/substation_balance.ts",
        "helper_file": "src/metrics/phase_drift.ts",
        "entry_file": "src/core/balancer.ts",
        "entry": "rebalanceFeeder",
        "search_sym": "computeFeederMargin",
        "base_mult": 11,
        "mod_cap": 131,
        "extra_files": 146,
        "env_key": "GRID_PROFILE",
    },
    {
        "slug": "clinic-scheduler",
        "lang": "js",
        "prefix": "cln",
        "target_file": "src/policies/triage_rank.js",
        "helper_file": "src/validators/slot_guard.js",
        "entry_file": "src/core/scheduler.js",
        "entry": "assignClinicSlot",
        "search_sym": "computeTriageIndex",
        "base_mult": 6,
        "mod_cap": 97,
        "extra_files": 152,
        "env_key": "CLINIC_WING",
    },
    {
        "slug": "media-transcoder",
        "lang": "ts",
        "prefix": "med",
        "target_file": "src/parsers/bitrate_ladder.ts",
        "helper_file": "src/metrics/codec_cost.ts",
        "entry_file": "src/core/transcoder.ts",
        "entry": "selectLadder",
        "search_sym": "computeBitrateScore",
        "base_mult": 13,
        "mod_cap": 139,
        "extra_files": 158,
        "env_key": "CODEC_PROFILE",
    },
]

_JS_SUBDIRS = [
    "src/adapters", "src/cli", "src/core", "src/metrics", "src/models",
    "src/parsers", "src/plugins", "src/policies", "src/pricing",
    "src/routing", "src/schemas", "src/storage", "src/utils", "src/validators",
]


def _make_large_js_repo(dom: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    ext = dom["lang"]
    is_ts = ext == "ts"
    t_num = ": number" if is_ts else ""
    t_str = ": string" if is_ts else ""
    t_arr = ": number[]" if is_ts else ""
    t_rec = ": Record<string, any>" if is_ts else ""

    files: dict[str, str] = {}
    # Create >= 134 realistic satellite/domain modules across 14 directories
    for idx in range(dom["extra_files"]):
        sub = _JS_SUBDIRS[idx % len(_JS_SUBDIRS)]
        mod_path = f"{sub}/{dom['prefix']}_mod_{idx:03d}.{ext}"
        files[mod_path] = (
            f"// {dom['slug']} subsystem module #{idx}\n"
            f"export const MODULE_CODE_{idx} = '{dom['prefix']}-{idx:03d}';\n"
            f"export function transform_{dom['prefix']}_{idx}(v{t_num}){t_num} {{\n"
            f"  return (v * {(idx % 7) + 2} + {(idx % 13) + 1}) % {dom['mod_cap']};\n"
            f"}}\n"
        )

    helper_src = (
        f"// Helper weights for {dom['slug']}\n"
        f"export const BASE_MULTIPLIER = {dom['base_mult']};\n"
        f"export const MOD_CAP = {dom['mod_cap']};\n"
        f"export function adjustWeight(raw{t_num}, boost{t_num}){t_num} {{\n"
        f"  return ((raw * BASE_MULTIPLIER) + boost) % MOD_CAP;\n"
        f"}}\n"
    )

    helper_rel = "../" + dom["helper_file"].split("/", 1)[1].rsplit(".", 1)[0] + ".js"
    sym = dom["search_sym"]
    target_src = (
        f"// Policy module for {dom['slug']}\n"
        f"import {{adjustWeight, MOD_CAP}} from '{helper_rel}';\n\n"
        f"export function unusedLegacyCheck(x{t_num}){t_num} {{\n"
        f"  let s = x;\n"
        f"  for (let i = 0; i < 4; i++) s = (s * 3 + i) % 89;\n"
        f"  return s;\n"
        f"}}\n\n"
        f"// TARGET_START\n"
        f"export function {sym}(values{t_arr}, tier{t_str}){t_num} {{\n"
        f"  const boost = tier === 'priority' ? 23 : 7;\n"
        f"  let acc = 0;\n"
        f"  for (let i = 0; i < values.length; i++) {{\n"
        f"    acc += adjustWeight(values[i] + i, boost);\n"
        f"  }}\n"
        f"  return acc % (MOD_CAP * 2);\n"
        f"}}\n"
        f"// TARGET_END\n"
    )

    target_rel = "../" + dom["target_file"].split("/", 1)[1].rsplit(".", 1)[0] + ".js"
    entry_src = (
        f"// Entrypoint for {dom['slug']}\n"
        f"import {{{sym}}} from '{target_rel}';\n\n"
        f"export async function {dom['entry']}(values{t_arr}){t_rec} {{\n"
        f"  const tier = (await env.get('{dom['env_key']}')) || 'standard';\n"
        f"  const score = {sym}(values, tier);\n"
        f"  const tag = tier + ':' + score;\n"
        f"  await kv.set('{dom['prefix']}:last', tag);\n"
        f"  return {{domain: '{dom['slug']}', tier, score, tag}};\n"
        f"}}\n"
    )

    files[dom["helper_file"]] = helper_src
    files[dom["target_file"]] = target_src
    files[dom["entry_file"]] = entry_src
    assert len(files) > ADAPTIVE_MANIFEST_FILE_THRESHOLD, f"Expected >120 files, got {len(files)}"

    t_start, t_end = _find_lines(target_src, "// TARGET_START", "// TARGET_END")
    return files, {"target_range": (t_start, t_end), "file_count": len(files)}


def _eval_js_domain_math(dom: dict[str, Any], values: list[int], tier: str) -> dict[str, Any]:
    boost = 23 if tier == "priority" else 7
    acc = 0
    for i, v in enumerate(values):
        acc += (((v + i) * dom["base_mult"]) + boost) % dom["mod_cap"]
    score = acc % (dom["mod_cap"] * 2)
    tag = f"{tier}:{score}"
    return {"domain": dom["slug"], "tier": tier, "score": score, "tag": tag}


# ---------------------------------------------------------------------------
# Brand-new >120-file Python Repository Generator (136-168 files)
# ---------------------------------------------------------------------------

_PY_DOMAINS: list[dict[str, Any]] = [
    {
        "slug": "hydro-forecast",
        "pkg": "hydro_sys",
        "prefix": "hyd",
        "target_file": "hydro_sys/policies/runoff_model.py",
        "helper_file": "hydro_sys/metrics/basin_coeffs.py",
        "entry_file": "hydro_sys/core/engine.py",
        "entry": "forecast_runoff",
        "search_sym": "compute_basin_index",
        "base_mult": 8,
        "mod_cap": 109,
        "extra_files": 135,
        "env_key": "HYDRO_MODE",
    },
    {
        "slug": "observatory-slew",
        "pkg": "obs_ctrl",
        "prefix": "obs",
        "target_file": "obs_ctrl/routing/slew_planner.py",
        "helper_file": "obs_ctrl/validators/dome_limits.py",
        "entry_file": "obs_ctrl/core/scheduler.py",
        "entry": "schedule_slew",
        "search_sym": "compute_slew_cost",
        "base_mult": 12,
        "mod_cap": 137,
        "extra_files": 143,
        "env_key": "DOME_MODE",
    },
    {
        "slug": "customs-tariff",
        "pkg": "tariff_hub",
        "prefix": "trf",
        "target_file": "tariff_hub/pricing/duty_calc.py",
        "helper_file": "tariff_hub/schemas/hs_weights.py",
        "entry_file": "tariff_hub/core/assessor.py",
        "entry": "assess_duty",
        "search_sym": "compute_duty_points",
        "base_mult": 5,
        "mod_cap": 103,
        "extra_files": 151,
        "env_key": "TARIFF_REGIME",
    },
    {
        "slug": "library-circ",
        "pkg": "circ_app",
        "prefix": "lib",
        "target_file": "circ_app/policies/hold_queue.py",
        "helper_file": "circ_app/utils/loan_weights.py",
        "entry_file": "circ_app/core/desk.py",
        "entry": "rank_holds",
        "search_sym": "compute_hold_rank",
        "base_mult": 10,
        "mod_cap": 121,
        "extra_files": 157,
        "env_key": "CIRC_POLICY",
    },
    {
        "slug": "microgrid-dispatch",
        "pkg": "ugrid_ops",
        "prefix": "ugr",
        "target_file": "ugrid_ops/adapters/battery_sched.py",
        "helper_file": "ugrid_ops/metrics/inverter_loss.py",
        "entry_file": "ugrid_ops/core/controller.py",
        "entry": "dispatch_battery",
        "search_sym": "compute_dispatch_score",
        "base_mult": 14,
        "mod_cap": 149,
        "extra_files": 163,
        "env_key": "MICROGRID_MODE",
    },
]

_PY_SUBDIRS = [
    "adapters", "cli", "core", "metrics", "models", "parsers", "plugins",
    "policies", "pricing", "routing", "schemas", "storage", "utils", "validators",
]


def _make_large_py_repo(dom: dict[str, Any]) -> tuple[dict[str, str], dict[str, Any]]:
    pkg = dom["pkg"]
    files: dict[str, str] = {f"{pkg}/__init__.py": f'"""Root package for {dom["slug"]}."""\n'}
    for sub in _PY_SUBDIRS:
        files[f"{pkg}/{sub}/__init__.py"] = f'"""Subpackage {sub}."""\n'

    for idx in range(dom["extra_files"] - len(_PY_SUBDIRS) - 1):
        sub = _PY_SUBDIRS[idx % len(_PY_SUBDIRS)]
        mod_path = f"{pkg}/{sub}/{dom['prefix']}_mod_{idx:03d}.py"
        files[mod_path] = (
            f'"""Module {idx} for {dom["slug"]}."""\n\n'
            f'MODULE_TAG_{idx} = "{dom["prefix"]}-{idx:03d}"\n\n\n'
            f"def helper_{dom['prefix']}_{idx}(val: int) -> int:\n"
            f"    return (val * {(idx % 7) + 2} + {(idx % 11) + 1}) % {dom['mod_cap']}\n"
        )

    helper_mod = dom["helper_file"][:-3].replace("/", ".")
    target_mod = dom["target_file"][:-3].replace("/", ".")
    sym = dom["search_sym"]

    helper_src = (
        f'"""Domain coefficients for {dom["slug"]}."""\n\n'
        f"BASE_MULT = {dom['base_mult']}\n"
        f"MOD_CAP = {dom['mod_cap']}\n\n\n"
        f"def scale_sample(raw: int, bonus: int) -> int:\n"
        f"    return ((raw * BASE_MULT) + bonus) % MOD_CAP\n"
    )
    target_src = (
        f'"""Target computation for {dom["slug"]}."""\n\n'
        f"from {helper_mod} import MOD_CAP, scale_sample\n\n\n"
        f"def legacy_stub(x: int) -> int:\n"
        f"    s = x\n"
        f"    for i in range(4):\n"
        f"        s = (s * 3 + i) % 83\n"
        f"    return s\n\n\n"
        f"# TARGET_START\n"
        f"def {sym}(samples: list[int], mode: str) -> int:\n"
        f'    bonus = 29 if mode == "priority" else 9\n'
        f"    acc = 0\n"
        f"    for idx, val in enumerate(samples):\n"
        f"        acc += scale_sample(val + idx, bonus)\n"
        f"    return acc % (MOD_CAP * 2)\n"
        f"# TARGET_END\n"
    )
    entry_src = (
        f'"""Entrypoint for {dom["slug"]}."""\n\n'
        f"import os\n"
        f"from {target_mod} import {sym}\n\n\n"
        f"def {dom['entry']}(samples: list[int]) -> dict:\n"
        f'    mode = os.getenv("{dom["env_key"]}") or "standard"\n'
        f"    score = {sym}(samples, mode)\n"
        f'    tag = f"{{mode}}:{{score}}"\n'
        f'    kv.set("{dom["prefix"]}:last", tag)\n'
        f'    return {{"domain": "{dom["slug"]}", "mode": mode, "score": score, "tag": tag}}\n'
    )

    files[dom["helper_file"]] = helper_src
    files[dom["target_file"]] = target_src
    files[dom["entry_file"]] = entry_src
    assert len(files) > ADAPTIVE_MANIFEST_FILE_THRESHOLD, f"Expected >120 files, got {len(files)}"

    t_start, t_end = _find_lines(target_src, "# TARGET_START", "# TARGET_END")
    return files, {"target_range": (t_start, t_end), "file_count": len(files)}


def _eval_py_domain_math(dom: dict[str, Any], samples: list[int], mode: str) -> dict[str, Any]:
    bonus = 29 if mode == "priority" else 9
    acc = 0
    for idx, val in enumerate(samples):
        acc += (((val + idx) * dom["base_mult"]) + bonus) % dom["mod_cap"]
    score = acc % (dom["mod_cap"] * 2)
    tag = f"{mode}:{score}"
    return {"domain": dom["slug"], "mode": mode, "score": score, "tag": tag}


def _export_one_large_repo_task(
    bridge: Bridge,
    *,
    task_id: str,
    family: str,
    lang: str,
    files: dict[str, str],
    entry_file: str,
    entry: str,
    args_val: list[Any],
    env_key: str,
    env_val: str,
    kv_key: str,
    outcome_val: dict[str, Any],
    search_sym: str,
    target_file: str,
    helper_file: str,
    target_range: tuple[int, int],
    list_prefix: str,
    pair_id: str | None,
) -> dict[str, Any]:
    is_py = lang == "py"
    encoded_args = encode_readable(args_val) if is_py else args_val
    encoded_val = encode_readable(outcome_val) if is_py else outcome_val
    task: dict[str, Any] = {
        "id": task_id,
        "family": family,
        "language": lang,
        "files": files,
        "entryFile": entry_file,
        "entry": entry,
        "args": encoded_args,
        "enableCodeSearch": True,
        "worldMode": "stateful",
        "initialWorld": {"fs": {}, "kv": {}, "env": {env_key: env_val}},
        "expectedFinalWorld": {"fs": {}, "kv": {kv_key: outcome_val["tag"]}},
        "expectedOutcome": {"kind": "return", "arguments": encoded_args, "value": encoded_val},
        "fixture": {"calls": []},
    }
    if not is_py:
        task["executionMode"] = "native"

    t_s, t_e = target_range
    actions = [
        _tool_msg(
            [
                ("c1", "code.list", [{"prefix": list_prefix, "maxEntries": 15}]),
                ("c2", "code.search", [{"query": search_sym}]),
            ],
            f"Use code.list and code.search in parallel on the >120-file repo to locate {search_sym}.",
        ),
        _tool_msg(
            [
                ("c3", "code.load", [{"path": target_file, "mode": "imports"}, {"path": target_file, "mode": "outline"}]),
            ],
            f"Load imports and outline of {target_file} to get exact line bounds and helper dependencies.",
        ),
        _tool_msg(
            [
                ("c4", "code.load", [
                    {"path": target_file, "mode": "range", "startLine": t_s, "endLine": t_e},
                    {"path": helper_file, "mode": "file"},
                ]),
                ("c5", "env.get", [env_key]),
            ],
            f"Load target range {target_file} L{t_s}-L{t_e}, helper {helper_file}, and read {env_key} in parallel.",
        ),
        _tool_msg(
            [("c6", "kv.set", [kv_key, outcome_val["tag"]])],
            f"Computed tag={outcome_val['tag']}; persist in KV.",
        ),
        _complete_msg(
            {"type": "complete", "kind": "return", "arguments": encoded_args, "value": encoded_val},
            "Return final computed result.",
        ),
    ]

    started = bridge.request("start", task=task)
    session_id = started["sessionId"]
    messages = copy.deepcopy(started["messages"])
    try:
        # Verify adaptive directory-summary manifest was triggered!
        user_prompt = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        if "Directory summary" not in user_prompt and "directory" not in user_prompt.lower():
            raise AssertionError(f"{task_id}: expected adaptive directory-summary manifest for {len(files)} files")
        grade: dict[str, Any] = {}
        for idx, act in enumerate(actions):
            is_final = idx == len(actions) - 1
            messages.append(copy.deepcopy(act))
            step_act = act if act.get("tool_calls") else act["content"][-1]["text"]
            res = bridge.request("step", sessionId=session_id, action=step_act, generatedTokens=0)
            messages.extend(copy.deepcopy(res.get("messages") or []))
            if is_final:
                if not res.get("done"):
                    raise AssertionError(f"{task_id}: final action did not finish")
                grade = res.get("grade") or bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
                if not grade.get("success"):
                    raise AssertionError(f"{task_id}: live bridge grade failed: {grade}")
            elif res.get("done"):
                raise AssertionError(f"{task_id}: early done at step {idx}: {res.get('grade')}")
    finally:
        bridge.request("close", sessionId=session_id)

    source_hash = (
        normalized_multifile_source_hash(files, entry_file)
        if is_py
        else _js_codebase_source_hash(files, entry_file, entry)
    )
    schema = "readable-py-execution/1" if is_py else "readable-js-execution/1"
    feats = sorted(set([
        "polyglot-bench-v1", TRACK_NAME, lang, "multifile", "large-repo",
        "code-search", "code-list", "code-load", "outline", "imports", "batched-reads",
        *(["typescript"] if lang == "ts" else []),
        *(["causal-pair"] if pair_id else []),
    ]))
    return {
        "schema": schema,
        "id": task_id,
        "family": family,
        "language": lang,
        "track": TRACK_NAME,
        "split": "test",
        "pair_id": pair_id,
        "sourceHash": source_hash,
        "split_component": _sha256(f"{TRACK_NAME}:{family}:{source_hash}"),
        "task": task,
        "messages": messages,
        "metadata": {
            "track": TRACK_NAME,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
            "language": lang,
            "multifile": True,
            "fileCount": len(files),
            "entryFile": entry_file,
            "tier": 5,
            "features": feats,
            "codeLoadCalls": int(grade.get("codeLoadCalls") or 0),
            "codeLoadBytes": int(grade.get("codeLoadBytes") or 0),
        },
    }


def export_large_repo_track(bridge: Bridge) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 10 JS/TS tasks across 5 >120-file repos: 3 causal pairs (6 tasks) + 4 singletons
    js_case_plan = [
        # (dom_idx, slug, values, tier_env, pair_id)
        (0, "p1-priority", [12, 25, 41, 18], "priority", "peb-lrcs-pair-ts-mesh"),
        (0, "p1-standard", [12, 25, 41, 18], "standard", "peb-lrcs-pair-ts-mesh"),
        (1, "p2-priority", [9, 31, 14, 52], "priority", "peb-lrcs-pair-js-freight"),
        (1, "p2-standard", [9, 31, 14, 52], "standard", "peb-lrcs-pair-js-freight"),
        (2, "p3-priority", [21, 17, 33, 8], "priority", "peb-lrcs-pair-ts-grid"),
        (2, "p3-standard", [21, 17, 33, 8], "standard", "peb-lrcs-pair-ts-grid"),
        (3, "s1-priority", [15, 28, 6, 19], "priority", None),
        (3, "s2-standard", [44, 11, 27], "standard", None),
        (4, "s3-priority", [18, 36, 9, 24], "priority", None),
        (4, "s4-standard", [7, 50, 13], "standard", None),
    ]
    js_repo_cache: dict[int, tuple[dict[str, str], dict[str, Any]]] = {}
    for dom_idx, slug, vals, tier_env, pair_id in js_case_plan:
        dom = _JS_DOMAINS[dom_idx]
        if dom_idx not in js_repo_cache:
            js_repo_cache[dom_idx] = _make_large_js_repo(dom)
        files, info = js_repo_cache[dom_idx]
        outcome = _eval_js_domain_math(dom, vals, tier_env)
        rows.append(_export_one_large_repo_task(
            bridge,
            task_id=f"peb-lrcs-{dom['lang']}-{dom['slug']}-{slug}",
            family=f"peb-lrcs-{dom['lang']}-{dom['slug']}",
            lang=dom["lang"],
            files=files,
            entry_file=dom["entry_file"],
            entry=dom["entry"],
            args_val=[vals],
            env_key=dom["env_key"],
            env_val=tier_env,
            kv_key=f"{dom['prefix']}:last",
            outcome_val=outcome,
            search_sym=dom["search_sym"],
            target_file=dom["target_file"],
            helper_file=dom["helper_file"],
            target_range=info["target_range"],
            list_prefix="src/policies" if "policies" in dom["target_file"] else dom["target_file"].rsplit("/", 1)[0],
            pair_id=pair_id,
        ))

    # 10 Python tasks across 5 >120-file repos: 2 causal pairs (4 tasks) + 6 singletons
    py_case_plan = [
        (0, "p4-priority", [14, 29, 38, 11], "priority", "peb-lrcs-pair-py-hydro"),
        (0, "p4-standard", [14, 29, 38, 11], "standard", "peb-lrcs-pair-py-hydro"),
        (1, "p5-priority", [22, 16, 45, 7], "priority", "peb-lrcs-pair-py-slew"),
        (1, "p5-standard", [22, 16, 45, 7], "standard", "peb-lrcs-pair-py-slew"),
        (2, "s1-priority", [19, 33, 8, 27], "priority", None),
        (2, "s2-standard", [5, 42, 17], "standard", None),
        (3, "s3-priority", [31, 12, 24, 9], "priority", None),
        (3, "s4-standard", [16, 48, 6], "standard", None),
        (4, "s5-priority", [25, 13, 37, 20], "priority", None),
        (4, "s6-standard", [11, 29, 43], "standard", None),
    ]
    py_repo_cache: dict[int, tuple[dict[str, str], dict[str, Any]]] = {}
    for dom_idx, slug, vals, mode_env, pair_id in py_case_plan:
        dom = _PY_DOMAINS[dom_idx]
        if dom_idx not in py_repo_cache:
            py_repo_cache[dom_idx] = _make_large_py_repo(dom)
        files, info = py_repo_cache[dom_idx]
        outcome = _eval_py_domain_math(dom, vals, mode_env)
        rows.append(_export_one_large_repo_task(
            bridge,
            task_id=f"peb-lrcs-py-{dom['slug']}-{slug}",
            family=f"peb-lrcs-py-{dom['slug']}",
            lang="py",
            files=files,
            entry_file=dom["entry_file"],
            entry=dom["entry"],
            args_val=[vals],
            env_key=dom["env_key"],
            env_val=mode_env,
            kv_key=f"{dom['prefix']}:last",
            outcome_val=outcome,
            search_sym=dom["search_sym"],
            target_file=dom["target_file"],
            helper_file=dom["helper_file"],
            target_range=info["target_range"],
            list_prefix=dom["target_file"].rsplit("/", 1)[0],
            pair_id=pair_id,
        ))

    assert len(rows) == 20, f"Expected 20 large-repo-code-search tasks, got {len(rows)}"
    return rows
