"""Track 8 — `context-handover` (20 tasks: 10 JS/TS + 10 Python, 5 causal pairs).

Brand-new JS/TS and Python multi-file stateful workflows with `enableHandover: true`
and `handoverPressureTokens` in [4096, 8192], exercising:
  - `code.load(mode="outline"|"imports"|"range")`
  - Mid-episode `context.handover(state=..., load=[...], drop_previous_code=true)`
  - Fresh-window continuation from `compactedMessages` (including chained double-handovers)
  - Live stateful virtual world (`fs`/`kv`/`env`) + `http.request` + input mutation/aliasing
Strictly disjoint from Wave 10 / Stage 12 / RealExecBench v1.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from tinker_js.runner import Bridge
from tinker_py.codebase import normalized_multifile_source_hash
from tinker_py.codec import encode_readable

TRACK_NAME = "context-handover"


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _js_codebase_source_hash(files: dict[str, str], entry_file: str, entry: str) -> str:
    ordered = [[p, files[p]] for p in sorted(files.keys())]
    return _sha256(_json_compact({"entryFile": entry_file, "entry": entry, "files": ordered}))


def _find_range(src: str, start_m: str, end_m: str) -> tuple[int, int]:
    lines = src.splitlines()
    s = next(i for i, ln in enumerate(lines, 1) if start_m in ln)
    e = next(i for i, ln in enumerate(lines, 1) if i >= s and end_m in ln)
    return s, e


def _tool_msg(calls: list[tuple[str, str, Any]], thinking: str) -> dict[str, Any]:
    tool_calls = []
    for cid, op, raw_args in calls:
        payload = raw_args if isinstance(raw_args, dict) else {"arguments": raw_args}
        tool_calls.append({
            "type": "function",
            "id": cid,
            "function": {"name": op, "arguments": _json_compact(payload)},
        })
    return {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": thinking}],
        "tool_calls": tool_calls,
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
# Brand-New Multi-File Domains (5 JS/TS + 5 Python, disjoint from Wave 10)
# ---------------------------------------------------------------------------

_JS_HO_DOMAINS: list[dict[str, Any]] = [
    {
        "family": "peb-ho-ts-freight-customs",
        "lang": "ts",
        "dir": "src/customs",
        "prefix": "cst",
        "env_key": "CUSTOMS_LANE",
        "fs_dir": "/customs",
        "http_host": "https://customs.peb/v1",
        "entry": "clearConsignment",
        "mult": 113,
        "thresh": 480,
        "bonus_fast": 55,
    },
    {
        "family": "peb-ho-js-grid-substation",
        "lang": "js",
        "dir": "src/substation",
        "prefix": "sub",
        "env_key": "SUB_REGION",
        "fs_dir": "/substation",
        "http_host": "https://grid.peb/v1",
        "entry": "stabilizeBus",
        "mult": 109,
        "thresh": 440,
        "bonus_fast": 42,
    },
    {
        "family": "peb-ho-ts-clinical-trial",
        "lang": "ts",
        "dir": "src/clinical",
        "prefix": "cln",
        "env_key": "TRIAL_SITE",
        "fs_dir": "/clinical",
        "http_host": "https://trial.peb/v2",
        "entry": "adjudicateCohort",
        "mult": 117,
        "thresh": 510,
        "bonus_fast": 64,
    },
    {
        "family": "peb-ho-js-maritime-berth",
        "lang": "js",
        "dir": "src/berth",
        "prefix": "brt",
        "env_key": "HARBOR_BASIN",
        "fs_dir": "/berth",
        "http_host": "https://port.peb/v1",
        "entry": "assignBerth",
        "mult": 106,
        "thresh": 415,
        "bonus_fast": 38,
    },
    {
        "family": "peb-ho-ts-satellite-pass",
        "lang": "ts",
        "dir": "src/satpass",
        "prefix": "sat",
        "env_key": "GROUND_STATION",
        "fs_dir": "/satpass",
        "http_host": "https://orbit.peb/v2",
        "entry": "commitPassWindow",
        "mult": 121,
        "thresh": 530,
        "bonus_fast": 72,
    },
]

_PY_HO_DOMAINS: list[dict[str, Any]] = [
    {
        "family": "peb-ho-py-hydro-reservoir",
        "pkg": "hydro_gate",
        "prefix": "hdr",
        "env_key": "BASIN_SECTOR",
        "fs_dir": "/hydro",
        "http_host": "https://hydro.peb/v1",
        "entry": "balance_spillway",
        "mult": 111,
        "thresh": 465,
        "bonus_fast": 48,
    },
    {
        "family": "peb-ho-py-observatory-slew",
        "pkg": "dome_ops",
        "prefix": "dom",
        "env_key": "DOME_ARRAY",
        "fs_dir": "/dome",
        "http_host": "https://dome.peb/v2",
        "entry": "commit_observation",
        "mult": 116,
        "thresh": 495,
        "bonus_fast": 60,
    },
    {
        "family": "peb-ho-py-museum-loan",
        "pkg": "curate_hub",
        "prefix": "cur",
        "env_key": "GALLERY_WING",
        "fs_dir": "/museum",
        "http_host": "https://curate.peb/v1",
        "entry": "approve_loan",
        "mult": 107,
        "thresh": 430,
        "bonus_fast": 36,
    },
    {
        "family": "peb-ho-py-rail-consist",
        "pkg": "rail_yard",
        "prefix": "rly",
        "env_key": "YARD_CORRIDOR",
        "fs_dir": "/railyard",
        "http_host": "https://rail.peb/v1",
        "entry": "dispatch_consist",
        "mult": 119,
        "thresh": 520,
        "bonus_fast": 66,
    },
    {
        "family": "peb-ho-py-coldchain-lot",
        "pkg": "cold_lot",
        "prefix": "cld",
        "env_key": "DEPOT_VAULT",
        "fs_dir": "/coldchain",
        "http_host": "https://cold.peb/v2",
        "entry": "release_lot",
        "mult": 108,
        "thresh": 450,
        "bonus_fast": 44,
    },
]


def _build_js_ho_repo(dom: dict[str, Any]) -> tuple[dict[str, str], str, dict[str, Any]]:
    ext = dom["lang"]
    is_ts = ext == "ts"
    d = dom["dir"]
    p = dom["prefix"]
    t_any = ": any" if is_ts else ""
    t_num = ": number" if is_ts else ""
    t_str = ": string" if is_ts else ""

    entry_file = f"{d}/main.{ext}"
    intake_file = f"{d}/intake.{ext}"
    commit_file = f"{d}/commit.{ext}"
    calc_file = f"{d}/calc.{ext}"
    filler_a = f"{d}/diagnostics.{ext}"
    filler_b = f"{d}/archive_schema.{ext}"

    calc_src = (
        f"export const SCALE_NUM = {dom['mult']};\n"
        f"export const THRESHOLD = {dom['thresh']};\n"
        f"export const FAST_BONUS = {dom['bonus_fast']};\n\n"
        f"export function baseWeightedSum(items{': number[]' if is_ts else ''}){t_num} {{\n"
        f"  let s = 0;\n"
        f"  for (let i = 0; i < items.length; i++) s += items[i] * (i + 1);\n"
        f"  return Math.floor((s * SCALE_NUM) / 100);\n"
        f"}}\n\n"
        f"export function finalizeScore(adjusted{t_num}, mode{t_str}, cap{t_num}){t_num} {{\n"
        f"  const bonus = mode === 'fast' ? FAST_BONUS : 12;\n"
        f"  return Math.min(cap, adjusted + bonus);\n"
        f"}}\n"
    )

    intake_src = (
        f"import {{baseWeightedSum}} from './calc.js';\n\n"
        f"export function legacyInspect(seed{t_num}){t_num} {{\n"
        f"  let x = seed;\n"
        f"  for (let i = 0; i < 6; i++) x = (x * 13 + 5) % 97;\n"
        f"  return x;\n"
        f"}}\n\n"
        f"// PHASE1_START\n"
        f"export async function runIntakePhase(record{t_any}) {{\n"
        f"  const lane = (await env.get('{dom['env_key']}')) || 'default';\n"
        f"  const policyRaw = await fs.readText('{dom['fs_dir']}/policy.json');\n"
        f"  const prevSeq = (await kv.get('{p}:seq:' + record.id)) || 0;\n"
        f"  const policy = JSON.parse(policyRaw);\n"
        f"  const base = baseWeightedSum(record.weights);\n"
        f"  const resp = await fetch('{dom['http_host']}/quote', {{method: 'POST', headers: {{'x-lane': lane}}, body: JSON.stringify({{id: record.id, base}})}});\n"
        f"  const remote = JSON.parse(resp.body);\n"
        f"  const adjusted = base + remote.delta;\n"
        f"  const nextSeq = prevSeq + 1;\n"
        f"  record.trail.push('p1:' + lane + ':' + adjusted);\n"
        f"  record.stageScore = adjusted;\n"
        f"  await kv.set('{p}:seq:' + record.id, nextSeq);\n"
        f"  await kv.set('{p}:ckpt:' + record.id, {{adjusted, mode: remote.mode, cap: policy.cap, lane}});\n"
        f"  return {{nextSeq, adjusted, mode: remote.mode, cap: policy.cap, lane}};\n"
        f"}}\n"
        f"// PHASE1_END\n"
    )

    commit_src = (
        f"import {{THRESHOLD, finalizeScore}} from './calc.js';\n\n"
        f"export function formatUnusedBanner(tag{t_str}){t_str} {{\n"
        f"  return '[' + tag.toUpperCase() + ']';\n"
        f"}}\n\n"
        f"// PHASE3_START\n"
        f"export async function runCommitPhase(record{t_any}) {{\n"
        f"  const ckpt = await kv.get('{p}:ckpt:' + record.id);\n"
        f"  const finalScore = finalizeScore(ckpt.adjusted, ckpt.mode, ckpt.cap);\n"
        f"  const verdict = finalScore >= THRESHOLD ? 'CLEARED' : 'HELD';\n"
        f"  const receipt = record.id + '|' + ckpt.lane + '|' + verdict + '|' + finalScore;\n"
        f"  await fs.writeText('{dom['fs_dir']}/receipt-' + record.id + '.txt', receipt);\n"
        f"  await kv.set('{p}:verdict:' + record.id, verdict);\n"
        f"  record.trail.push('p3:' + verdict + ':' + finalScore);\n"
        f"  record.status = verdict;\n"
        f"  return {{id: record.id, verdict, finalScore, trailRef: record.trail}};\n"
        f"}}\n"
        f"// PHASE3_END\n"
    )

    entry_src = (
        f"import {{runIntakePhase}} from './intake.js';\n"
        f"import {{runCommitPhase}} from './commit.js';\n\n"
        f"export async function {dom['entry']}(record{t_any}) {{\n"
        f"  await runIntakePhase(record);\n"
        f"  return await runCommitPhase(record);\n"
        f"}}\n"
    )

    filler_a_src = "\n".join(
        f"export function diag_{p}_{i}(v{t_num}){t_num} {{ return (v + {i * 7}) % 101; }}"
        for i in range(18)
    ) + "\n"
    filler_b_src = "\n".join(
        f"export const ARCHIVE_FIELD_{p.upper()}_{i} = '{p}-field-{i:02d}';"
        for i in range(18)
    ) + "\n"

    files = {
        entry_file: entry_src,
        intake_file: intake_src,
        commit_file: commit_src,
        calc_file: calc_src,
        filler_a: filler_a_src,
        filler_b: filler_b_src,
    }
    info = {
        "intake_file": intake_file,
        "commit_file": commit_file,
        "calc_file": calc_file,
        "p1_range": _find_range(intake_src, "// PHASE1_START", "// PHASE1_END"),
        "p3_range": _find_range(commit_src, "// PHASE3_START", "// PHASE3_END"),
    }
    return files, entry_file, info


def _build_py_ho_repo(dom: dict[str, Any]) -> tuple[dict[str, str], str, dict[str, Any]]:
    pkg = dom["pkg"]
    p = dom["prefix"]

    entry_file = f"{pkg}/main.py"
    intake_file = f"{pkg}/intake.py"
    commit_file = f"{pkg}/commit.py"
    calc_file = f"{pkg}/calc.py"
    filler_a = f"{pkg}/diagnostics.py"
    filler_b = f"{pkg}/archive_schema.py"

    calc_src = (
        f"SCALE_NUM = {dom['mult']}\n"
        f"THRESHOLD = {dom['thresh']}\n"
        f"FAST_BONUS = {dom['bonus_fast']}\n\n\n"
        f"def base_weighted_sum(items: list[int]) -> int:\n"
        f"    s = sum(v * (i + 1) for i, v in enumerate(items))\n"
        f"    return (s * SCALE_NUM) // 100\n\n\n"
        f"def finalize_score(adjusted: int, mode: str, cap: int) -> int:\n"
        f'    bonus = FAST_BONUS if mode == "fast" else 12\n'
        f"    return min(cap, adjusted + bonus)\n"
    )

    intake_src = (
        f"import json\nimport os\nimport urllib.request\n"
        f"from {pkg}.calc import base_weighted_sum\n\n\n"
        f"def legacy_inspect(seed: int) -> int:\n"
        f"    x = seed\n"
        f"    for i in range(6):\n"
        f"        x = (x * 13 + 5) % 97\n"
        f"    return x\n\n\n"
        f"# PHASE1_START\n"
        f"def run_intake_phase(record: dict) -> dict:\n"
        f'    lane = os.getenv("{dom["env_key"]}") or "default"\n'
        f'    with open("{dom["fs_dir"]}/policy.json", "r") as fh:\n'
        f"        policy = json.loads(fh.read())\n"
        f'    prev_seq = kv.get(f"{p}:seq:{{record[\'id\']}}") or 0\n'
        f'    base = base_weighted_sum(record["weights"])\n'
        f'    body = json.dumps({{"id": record["id"], "base": base}}, sort_keys=True).encode("utf-8")\n'
        f'    req = urllib.request.Request("{dom["http_host"]}/quote", data=body, method="POST", headers={{"x-lane": lane}})\n'
        f'    remote = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))\n'
        f'    adjusted = base + remote["delta"]\n'
        f"    next_seq = prev_seq + 1\n"
        f'    record["trail"].append(f"p1:{{lane}}:{{adjusted}}")\n'
        f'    record["stageScore"] = adjusted\n'
        f'    kv.set(f"{p}:seq:{{record[\'id\']}}", next_seq)\n'
        f'    kv.set(f"{p}:ckpt:{{record[\'id\']}}", {{"adjusted": adjusted, "mode": remote["mode"], "cap": policy["cap"], "lane": lane}})\n'
        f'    return {{"nextSeq": next_seq, "adjusted": adjusted, "mode": remote["mode"], "cap": policy["cap"], "lane": lane}}\n'
        f"# PHASE1_END\n"
    )

    commit_src = (
        f"from {pkg}.calc import THRESHOLD, finalize_score\n\n\n"
        f"def format_unused_banner(tag: str) -> str:\n"
        f'    return f"[{{tag.upper()}}]"\n\n\n'
        f"# PHASE3_START\n"
        f"def run_commit_phase(record: dict) -> dict:\n"
        f'    ckpt = kv.get(f"{p}:ckpt:{{record[\'id\']}}")\n'
        f'    final_score = finalize_score(ckpt["adjusted"], ckpt["mode"], ckpt["cap"])\n'
        f'    verdict = "CLEARED" if final_score >= THRESHOLD else "HELD"\n'
        f'    receipt = f"{{record[\'id\']}}|{{ckpt[\'lane\']}}|{{verdict}}|{{final_score}}"\n'
        f'    with open(f"{dom["fs_dir"]}/receipt-{{record[\'id\']}}.txt", "w") as fh:\n'
        f"        fh.write(receipt)\n"
        f'    kv.set(f"{p}:verdict:{{record[\'id\']}}", verdict)\n'
        f'    record["trail"].append(f"p3:{{verdict}}:{{final_score}}")\n'
        f'    record["status"] = verdict\n'
        f'    return {{"id": record["id"], "verdict": verdict, "finalScore": final_score, "trailRef": record["trail"]}}\n'
        f"# PHASE3_END\n"
    )

    entry_src = (
        f"from {pkg}.intake import run_intake_phase\n"
        f"from {pkg}.commit import run_commit_phase\n\n\n"
        f"def {dom['entry']}(record: dict) -> dict:\n"
        f"    run_intake_phase(record)\n"
        f"    return run_commit_phase(record)\n"
    )

    filler_a_src = "\n\n".join(
        f"def diag_{p}_{i}(v: int) -> int:\n    return (v + {i * 7}) % 101"
        for i in range(18)
    ) + "\n"
    filler_b_src = "\n".join(
        f'ARCHIVE_FIELD_{p.upper()}_{i} = "{p}-field-{i:02d}"'
        for i in range(18)
    ) + "\n"

    files = {
        f"{pkg}/__init__.py": f'"""Package {pkg}."""\n',
        entry_file: entry_src,
        intake_file: intake_src,
        commit_file: commit_src,
        calc_file: calc_src,
        filler_a: filler_a_src,
        filler_b: filler_b_src,
    }
    info = {
        "intake_file": intake_file,
        "commit_file": commit_file,
        "calc_file": calc_file,
        "p1_range": _find_range(intake_src, "# PHASE1_START", "# PHASE1_END"),
        "p3_range": _find_range(commit_src, "# PHASE3_START", "# PHASE3_END"),
    }
    return files, entry_file, info


def _export_one_handover_task(
    bridge: Bridge,
    *,
    dom: dict[str, Any],
    is_py: bool,
    task_id: str,
    rec_id: str,
    weights: list[int],
    lane: str,
    policy_cap: int,
    prev_seq: int,
    remote_delta: int,
    remote_mode: str,
    pressure_tokens: int,
    chained: bool,
    pair_id: str | None,
) -> dict[str, Any]:
    lang = "py" if is_py else dom["lang"]
    files, entry_file, info = _build_py_ho_repo(dom) if is_py else _build_js_ho_repo(dom)
    p = dom["prefix"]
    fs_dir = dom["fs_dir"]

    # Exact deterministic computation matching the source code
    weighted_sum = sum(v * (i + 1) for i, v in enumerate(weights))
    base = (weighted_sum * dom["mult"]) // 100
    adjusted = base + remote_delta
    next_seq = prev_seq + 1
    bonus = dom["bonus_fast"] if remote_mode == "fast" else 12
    final_score = min(policy_cap, adjusted + bonus)
    verdict = "CLEARED" if final_score >= dom["thresh"] else "HELD"
    receipt = f"{rec_id}|{lane}|{verdict}|{final_score}"

    init_rec = {"id": rec_id, "weights": list(weights), "trail": [], "stageScore": 0, "status": "open"}
    final_rec = {
        "id": rec_id,
        "weights": list(weights),
        "trail": [f"p1:{lane}:{adjusted}", f"p3:{verdict}:{final_score}"],
        "stageScore": adjusted,
        "status": verdict,
    }
    final_val = {
        "id": rec_id,
        "verdict": verdict,
        "finalScore": final_score,
        "trailRef": {"$ref": "/arguments/0/trail"},
    }

    policy_path = f"{fs_dir}/policy.json"
    policy_json = _json_compact({"cap": policy_cap})
    receipt_path = f"{fs_dir}/receipt-{rec_id}.txt"
    ckpt_obj = {"adjusted": adjusted, "mode": remote_mode, "cap": policy_cap, "lane": lane}

    if is_py:
        http_body = json.dumps({"id": rec_id, "base": base}, sort_keys=True)
        http_args = [{"method": "POST", "url": f"{dom['http_host']}/quote", "headers": {"x-lane": lane}, "body": http_body}]
    else:
        http_body = _json_compact({"id": rec_id, "base": base})
        http_args = [f"{dom['http_host']}/quote", "POST", {"x-lane": lane}, http_body]
    http_res = {
        "status": 200,
        "url": f"{dom['http_host']}/quote",
        "headers": {"content-type": "application/json"},
        "body": _json_compact({"delta": remote_delta, "mode": remote_mode}),
    }

    encoded_init_args = encode_readable([init_rec]) if is_py else [init_rec]
    encoded_final_args = [final_rec]
    task: dict[str, Any] = {
        "id": task_id,
        "family": dom["family"],
        "language": lang,
        "files": files,
        "entryFile": entry_file,
        "entry": dom["entry"],
        "args": encoded_init_args,
        "enableHandover": True,
        "handoverPressureTokens": pressure_tokens,
        "enableCodeSearch": True,
        "worldMode": "stateful",
        "initialWorld": {
            "fs": {policy_path: policy_json},
            "kv": {f"{p}:seq:{rec_id}": prev_seq},
            "env": {dom["env_key"]: lane},
        },
        "expectedFinalWorld": {
            "fs": {policy_path: policy_json, receipt_path: receipt},
            "kv": {
                f"{p}:seq:{rec_id}": next_seq,
                f"{p}:ckpt:{rec_id}": ckpt_obj,
                f"{p}:verdict:{rec_id}": verdict,
            },
        },
        "declaredTools": ["http.request"],
        "expectedOutcome": {
            "kind": "return",
            "arguments": encoded_final_args,
            "value": final_val,
        },
        "fixture": {
            "calls": [
                {"operation": "http.request", "arguments": http_args, "status": "fulfilled", "result": http_res}
            ]
        },
    }
    if not is_py:
        task["executionMode"] = "native"

    intake_f = info["intake_file"]
    commit_f = info["commit_file"]
    calc_f = info["calc_file"]
    p1_s, p1_e = info["p1_range"]
    p3_s, p3_e = info["p3_range"]

    ho_state_1 = "\n".join([
        f"- Call stack: {dom['entry']}({rec_id}) completed Phase 1 intake, entering Phase 3 commit.",
        f"- Mutated args[0] record: id={rec_id!r}, weights={weights}, trail=['p1:{lane}:{adjusted}'], stageScore={adjusted}, status='open'.",
        f"- Persisted checkpoint {p}:ckpt:{rec_id}: adjusted={adjusted}, mode={remote_mode!r}, cap={policy_cap}, lane={lane!r}, nextSeq={next_seq}.",
        f"- Completed external effects (DO NOT REPEAT): env.get, fs.readText({policy_path!r}), kv.get({p}:seq:{rec_id}), http.request POST {dom['http_host']}/quote, kv.set seq & ckpt.",
        f"- Next step: read {p}:ckpt:{rec_id}, compute finalScore & verdict vs threshold={dom['thresh']}, write {receipt_path}, set {p}:verdict:{rec_id}, append trail entry, return with trailRef=/arguments/0/trail.",
    ])

    actions: list[dict[str, Any]] = [
        _tool_msg(
            [("c1", "code.load", [{"path": intake_f, "mode": "imports"}, {"path": intake_f, "mode": "outline"}])],
            f"Inspect imports and outline of {intake_f} before loading Phase 1 lines.",
        ),
        _tool_msg(
            [("c2", "code.load", [{"path": intake_f, "mode": "range", "startLine": p1_s, "endLine": p1_e}, {"path": calc_f, "mode": "file"}])],
            f"Load Phase 1 intake range ({intake_f} L{p1_s}-L{p1_e}) and {calc_f}.",
        ),
        _tool_msg(
            [
                ("c3", "env.get", [dom["env_key"]]),
                ("c4", "fs.readText", [policy_path]),
                ("c5", "kv.get", [f"{p}:seq:{rec_id}"]),
            ],
            "Batch commutative Phase 1 reads (env, policy JSON, KV sequence).",
        ),
        _tool_msg(
            [("c6", "http.request", http_args)],
            f"Computed base={base}; POST quote request to {dom['http_host']}/quote.",
        ),
        _tool_msg(
            [("c7", "kv.set", [f"{p}:seq:{rec_id}", next_seq])],
            f"Remote quote delta={remote_delta}, mode={remote_mode!r} -> adjusted={adjusted}; update seq={next_seq}.",
        ),
        _tool_msg(
            [("c8", "kv.set", [f"{p}:ckpt:{rec_id}", ckpt_obj])],
            f"Save Phase 1 checkpoint under {p}:ckpt:{rec_id}.",
        ),
        _tool_msg(
            [(
                "c9",
                "context.handover",
                {
                    "state": ho_state_1,
                    "load": [
                        {"path": commit_f, "mode": "outline"},
                        {"path": commit_f, "mode": "range", "startLine": p3_s, "endLine": p3_e},
                        {"path": calc_f, "mode": "file"},
                    ],
                    "drop_previous_code": True,
                },
            )],
            f"Compact context via context.handover and preload {commit_f} L{p3_s}-L{p3_e} + {calc_f}.",
        ),
        _tool_msg(
            [("c10", "kv.get", [f"{p}:ckpt:{rec_id}"])],
            f"Resume fresh window: read {p}:ckpt:{rec_id} to verify checkpoint.",
        ),
    ]

    if chained:
        ho_state_2 = (
            f"- Chained Handover #2: verified ckpt adjusted={adjusted}, mode={remote_mode!r}, cap={policy_cap}, finalScore={final_score}, verdict={verdict!r}.\n"
            f"- Next step: write receipt to {receipt_path}, kv.set {p}:verdict:{rec_id}={verdict!r}, and complete."
        )
        actions.append(_tool_msg(
            [("c10b", "context.handover", {"state": ho_state_2, "load": [{"path": calc_f, "mode": "file"}], "drop_previous_code": True})],
            "Perform second chained handover before committing Phase 3 outputs.",
        ))

    actions.extend([
        _tool_msg(
            [("c11", "fs.writeText", [receipt_path, receipt])],
            f"Write final receipt ({verdict}, score={final_score}) to {receipt_path}.",
        ),
        _tool_msg(
            [("c12", "kv.set", [f"{p}:verdict:{rec_id}", verdict])],
            f"Persist final verdict {verdict!r} in KV.",
        ),
        _complete_msg(
            {"type": "complete", "kind": "return", "arguments": encoded_final_args, "value": final_val},
            f"Return final handover outcome with trailRef aliased to /arguments/0/trail.",
        ),
    ])

    started = bridge.request("start", task=task)
    session_id = started["sessionId"]
    linear_messages = copy.deepcopy(started["messages"])
    segments: list[list[dict[str, Any]]] = [copy.deepcopy(started["messages"])]
    handover_count = 0
    try:
        grade: dict[str, Any] = {}
        for idx, act in enumerate(actions):
            is_final = idx == len(actions) - 1
            linear_messages.append(copy.deepcopy(act))
            segments[-1].append(copy.deepcopy(act))
            step_act = act if act.get("tool_calls") else act["content"][-1]["text"]
            res = bridge.request("step", sessionId=session_id, action=step_act, generatedTokens=0)
            obs = copy.deepcopy(res.get("messages") or [])
            linear_messages.extend(obs)
            if res.get("compacted"):
                handover_count += 1
                segments.append(copy.deepcopy(res["compactedMessages"]))
            else:
                segments[-1].extend(obs)
            if is_final:
                if not res.get("done"):
                    raise AssertionError(f"{task_id}: final action did not finish")
                grade = res.get("grade") or bridge.request("grade", sessionId=session_id, totalGeneratedTokens=0)
                if not grade.get("success"):
                    raise AssertionError(f"{task_id}: live handover grade failed: {grade}")
            elif res.get("done"):
                raise AssertionError(f"{task_id}: premature done at step {idx}: {res.get('grade')}")
    finally:
        bridge.request("close", sessionId=session_id)

    expected_ho = 2 if chained else 1
    if handover_count != expected_ho or int(grade.get("handoverCount") or 0) != expected_ho:
        raise AssertionError(f"{task_id}: expected {expected_ho} handovers, got {handover_count} / grade={grade}")

    source_hash = (
        normalized_multifile_source_hash(files, entry_file)
        if is_py
        else _js_codebase_source_hash(files, entry_file, dom["entry"])
    )
    schema = "readable-py-execution/1" if is_py else "readable-js-execution/1"
    feats = sorted(set([
        "polyglot-bench-v1", TRACK_NAME, lang, "multifile", "stateful-world",
        "context-handover", "code-load", "outline", "imports", "aliasing", "batched-reads",
        *(["typescript"] if lang == "ts" else []),
        *(["chained-handover"] if chained else []),
        *(["causal-pair"] if pair_id else []),
    ]))
    return {
        "schema": schema,
        "id": task_id,
        "family": dom["family"],
        "language": lang,
        "track": TRACK_NAME,
        "split": "test",
        "pair_id": pair_id,
        "sourceHash": source_hash,
        "split_component": _sha256(f"{TRACK_NAME}:{dom['family']}:{source_hash}"),
        "task": task,
        "messages": linear_messages,
        "metadata": {
            "track": TRACK_NAME,
            "pair_id": pair_id,
            "benchmark": "polyglot-bench-v1",
            "language": lang,
            "multifile": True,
            "fileCount": len(files),
            "entryFile": entry_file,
            "enableHandover": True,
            "handoverPressureTokens": pressure_tokens,
            "handoverCount": expected_ho,
            "tier": 5,
            "features": feats,
            "handoverSegments": [{"segmentIndex": i, "messageCount": len(seg)} for i, seg in enumerate(segments)],
        },
    }


def export_handover_track(bridge: Bridge) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 10 JS/TS handover tasks: 3 counterfactual causal pairs (6 tasks) + 4 singletons (incl. 2 chained)
    js_plan = [
        # (dom_idx, slug, rec_id, weights, lane, cap, prev_seq, delta, mode, pressure, chained, pair_id)
        (0, "p1-cleared", "c-101", [50, 75, 90], "eu-west", 650, 3, 45, "fast", 4096, False, "peb-ho-pair-ts-customs"),
        (0, "p1-held",    "c-101", [50, 75, 90], "eu-west", 650, 3, -95, "std",  4096, False, "peb-ho-pair-ts-customs"),
        (1, "p2-cleared", "s-202", [40, 65, 85], "north-1", 600, 5, 50, "fast", 5120, False, "peb-ho-pair-js-substation"),
        (1, "p2-held",    "s-202", [40, 65, 85], "north-1", 600, 5, -80, "std",  5120, False, "peb-ho-pair-js-substation"),
        (2, "p3-cleared", "t-303", [55, 70, 95], "basel-a", 700, 2, 35, "fast", 6144, False, "peb-ho-pair-ts-clinical"),
        (2, "p3-held",    "t-303", [55, 70, 95], "basel-a", 700, 2, -120, "std", 6144, False, "peb-ho-pair-ts-clinical"),
        (3, "s1-chained", "b-404", [45, 60, 80], "pier-7",  580, 4, 25, "fast", 7168, True,  None),
        (3, "s2-single",  "b-405", [30, 50, 70], "pier-2",  520, 1, -20, "std", 8192, False, None),
        (4, "s3-chained", "o-506", [60, 80, 90], "svalbard", 720, 6, 40, "fast", 4608, True, None),
        (4, "s4-single",  "o-507", [35, 55, 75], "kiruna",  640, 2, 15, "std",  6656, False, None),
    ]
    for dom_idx, slug, rec_id, w, lane, cap, pseq, delta, mode, pressure, chained, pid in js_plan:
        dom = _JS_HO_DOMAINS[dom_idx]
        rows.append(_export_one_handover_task(
            bridge, dom=dom, is_py=False,
            task_id=f"{dom['family']}-{slug}",
            rec_id=rec_id, weights=w, lane=lane, policy_cap=cap, prev_seq=pseq,
            remote_delta=delta, remote_mode=mode, pressure_tokens=pressure,
            chained=chained, pair_id=pid,
        ))

    # 10 Python handover tasks: 2 counterfactual causal pairs (4 tasks) + 6 singletons (incl. 2 chained)
    py_plan = [
        (0, "p4-cleared", "h-601", [48, 72, 88], "upper-dam", 640, 4, 40, "fast", 4096, False, "peb-ho-pair-py-hydro"),
        (0, "p4-held",    "h-601", [48, 72, 88], "upper-dam", 640, 4, -90, "std",  4096, False, "peb-ho-pair-py-hydro"),
        (1, "p5-cleared", "d-702", [52, 74, 92], "paranal",   680, 3, 55, "fast", 5120, False, "peb-ho-pair-py-dome"),
        (1, "p5-held",    "d-702", [52, 74, 92], "paranal",   680, 3, -110, "std", 5120, False, "peb-ho-pair-py-dome"),
        (2, "s1-chained", "m-803", [42, 66, 82], "wing-west", 590, 2, 30, "fast", 6144, True,  None),
        (2, "s2-single",  "m-804", [28, 48, 68], "wing-east", 510, 1, -15, "std", 7168, False, None),
        (3, "s3-chained", "r-905", [58, 78, 94], "gotthard",  710, 7, 45, "fast", 8192, True,  None),
        (3, "s4-single",  "r-906", [36, 56, 76], "simplon",   620, 3, 10, "std",  4608, False, None),
        (4, "s5-single",  "l-957", [46, 68, 84], "vault-04",  600, 5, 35, "fast", 5632, False, None),
        (4, "s6-single",  "l-958", [32, 52, 64], "vault-09",  540, 2, -25, "std", 7680, False, None),
    ]
    for dom_idx, slug, rec_id, w, lane, cap, pseq, delta, mode, pressure, chained, pid in py_plan:
        dom = _PY_HO_DOMAINS[dom_idx]
        rows.append(_export_one_handover_task(
            bridge, dom=dom, is_py=True,
            task_id=f"{dom['family']}-{slug}",
            rec_id=rec_id, weights=w, lane=lane, policy_cap=cap, prev_seq=pseq,
            remote_delta=delta, remote_mode=mode, pressure_tokens=pressure,
            chained=chained, pair_id=pid,
        ))

    assert len(rows) == 20, f"Expected 20 context-handover tasks, got {len(rows)}"
    return rows
