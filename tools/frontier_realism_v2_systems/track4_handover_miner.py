"""Track 4: Batch Automated Long-Horizon Multi-Handover Miner (`long_horizon_multi_handover`).

Target: 38-45 verified tasks (~30-36 train + ~8-9 dev) across Python, JavaScript, Go, Ruby, and C
multi-file permissive OSS repos (10-80 files each) in `StreamingScratchEnv`:
  - 24-36 real interactive turns per episode;
  - 3-5 real `context.handover` compaction resets (4-6 handover segments per task);
  - Persistent working state across EVERY handover boundary in BOTH `scratch://` files AND `scratch.mem`;
  - Zero-escape `<write_file>` + parallel-batched `repo.read({"requests": [...]})`;
  - Modular multi-file target pipeline actually importing/linking and invoking the REAL upstream
    OSS library functions, verified LIVE inside Bubblewrap (100% gold PASS + 100% neg REJECT)!
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from typing import Any

from .common import (
    LINEAGE,
    OUT_DIR,
    ensure_oss_repo,
    find_license_text,
    has_bug_comment,
    normalize_repo_url,
    observe_cli_cases,
    parallel_map_fault_tolerant,
    write_workspace_tar_gz,
)
from .track3_stripped_miner import (
    _C_FUNC_PATTERNS,
    _GO_FORBIDDEN_IMPORTS,
    _GO_SKIP_SUFFIXES,
    _INT_SAMPLES,
    _PAIR_SAMPLES,
    _STRING_SAMPLES,
    _extract_go_imports,
    _parse_go_pure_funcs,
    _slug_id,
    load_go_package_sources,
)
from .track5_no_crutch_miner import _JS_INTROSPECT_SCRIPT, _PY_INTROSPECT_SCRIPT, parse_introspect_json

TRACK = "long_horizon_multi_handover"

_RUBY_INTROSPECT_SCRIPT = r"""
require 'json'
repo_root = File.expand_path(ARGV[0])
lib_dir = File.join(repo_root, 'lib')
unless Dir.exist?(lib_dir)
  puts JSON.generate({error: 'no_lib'})
  exit 0
end
$LOAD_PATH.unshift(lib_dir)
rb_files = Dir.glob(File.join(lib_dir, '**', '*.rb')).sort
if rb_files.empty?
  puts JSON.generate({error: 'no_rb'})
  exit 0
end

# Load top-level lib/*.rb entry files
top_entries = Dir.glob(File.join(lib_dir, '*.rb')).sort
loaded = []
before_consts = Object.constants
top_entries.each do |f|
  begin
    require f
    loaded << f.sub(lib_dir + '/', '')
  rescue Exception
  end
end
new_consts = (Object.constants - before_consts).select do |c|
  v = Object.const_get(c) rescue nil
  v.is_a?(Module) || v.is_a?(Class)
end

STR_SAMPLES = [
  "Hello, World!",
  "frontier_realism_v2",
  "HTTPServerURL2026",
  "  extra   spaces  ",
  "alpha-beta_gamma",
  "12345",
  "",
]
INT_SAMPLES = [0, 1, 7, 42, 128, 1024]

def json_safe?(v)
  return false if v.nil?
  return false unless [String, Integer, Float, TrueClass, FalseClass, Array, Hash].any? { |k| v.is_a?(k) }
  s = JSON.generate(v) rescue nil
  !s.nil? && s.bytesize < 3000
end

found = []
new_consts.each do |cname|
  mod = Object.const_get(cname) rescue next
  (mod.methods(false) || []).sort.each do |mname|
    next if mname.to_s.start_with?('_') || %w[new allocate superclass inherited included extended].include?(mname.to_s)
    m = mod.method(mname) rescue next
    next unless m.arity == 1 || m.arity == -2
    [['str1', STR_SAMPLES], ['int1', INT_SAMPLES]].each do |mode, samples|
      outs = []
      ok = true
      samples.each do |s|
        begin
          r1 = mod.public_send(mname, s)
          r2 = mod.public_send(mname, s)
          if r1 != r2 || !json_safe?(r1)
            ok = false
            break
          end
          outs << JSON.generate(r1)
        rescue Exception
          ok = false
          break
        end
      end
      if ok && outs.uniq.size >= 3
        found << {const: cname.to_s, method: mname.to_s, mode: mode, require_rel: loaded.first}
        break
      end
    end
    break if found.size >= 4
  end
  break if found.size >= 4
end

puts JSON.generate({loaded: loaded, funcs: found})
"""


def _collect_multifile_workspace(
    repo_dir: Path,
    *,
    exts: tuple[str, ...],
    min_files: int = 10,
    max_files: int = 75,
    max_file_bytes: int = 250_000,
) -> dict[str, bytes] | None:
    """Collect 10-75 clean real files from a multi-file repo (skipping tests/git/node_modules/BUG comments)."""
    out: dict[str, bytes] = {}
    all_exts = set(exts) | {
        ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".cfg", ".ini", ".gemspec",
        ".rst", ".sh", ".mk", ".in", ".lock", ".mod", ".sum", ".py", ".js", ".ts", ".mjs", ".cjs", ".go", ".rb", ".c", ".h",
    }
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in (".git", ".github", "__pycache__", "node_modules", ".pytest_cache", "target", "dist", "build", "vendor") for part in p.parts):
            continue
        if p.suffix.lower() not in all_exts:
            continue
        sz = p.stat().st_size
        if sz == 0 or sz > max_file_bytes:
            continue
        raw = p.read_bytes()
        if has_bug_comment(raw):
            return None
        rel = p.relative_to(repo_dir).as_posix()
        out[rel] = raw
        if len(out) >= max_files:
            break
    if len(out) < min_files:
        return None
    return out


def _pick_read_groups(ws_keys: list[str], preferred_exts: tuple[str, ...]) -> list[list[str]]:
    src_keys = [k for k in sorted(ws_keys) if any(k.endswith(e) for e in preferred_exts)]
    other_keys = [k for k in sorted(ws_keys) if k not in src_keys]
    ordered = src_keys + other_keys
    if len(ordered) < 6:
        ordered = (ordered * 3)[:12]
    g1 = ordered[:4]
    g2 = ordered[4:8] or ordered[:4]
    g3 = ordered[8:12] or ordered[-4:]
    return [g1, g2, g3]


def _build_multi_handover_plan(
    *,
    task_id: str,
    slug: str,
    read_groups: list[list[str]],
    phase2_files: dict[str, str],
    phase3_files: dict[str, str],
    phase4_files: dict[str, str],
    handovers: int,  # 3, 4, or 5
    entry_rel: str,
    summary: str,
) -> list[dict[str, Any]]:
    """Construct a genuine 24-34 turn, 3-5 `context.handover` trajectory with `scratch://` + `scratch.mem`."""
    all_target_mods = sorted([*phase2_files.keys(), *phase3_files.keys(), *phase4_files.keys()])
    g1 = [{"path": f"src://{p}", "start_line": 1, "end_line": 70} for p in read_groups[0][:4]]
    g2 = [{"path": f"src://{p}", "start_line": 1, "end_line": 70} for p in read_groups[1][:4]]
    g3 = [{"path": f"src://{p}", "start_line": 1, "end_line": 75} for p in read_groups[2][:4]]
    p2_first = sorted(phase2_files.keys())[0]
    p3_first = sorted(phase3_files.keys())[0]
    p4_first = sorted(phase4_files.keys())[0]

    plan: list[dict[str, Any]] = [
        # ---- PHASE 1: Discovery & Architecture Planning -> Handover #1 ----
        {
            "thinking": f"Phase 1: Map the multi-file `{slug}` architecture under `src://` with `repo.atlas`.",
            "tool": "repo.atlas",
            "args": {"tree": "src"},
        },
        {
            "thinking": "Enumerate source modules under `src://` to inspect package layout.",
            "tool": "repo.list",
            "args": {"glob": "src/**", "max_results": 80},
        },
        {
            "thinking": "Parallel-read primary upstream modules (group 1) to inspect exported symbols and types.",
            "tool": "repo.read",
            "args": {"requests": g1},
        },
        {
            "thinking": "Parallel-read secondary upstream modules (group 2) to map edge cases and helper contracts.",
            "tool": "repo.read",
            "args": {"requests": g2},
        },
        {
            "thinking": "Persist phased architecture plan and target module list to `scratch://arch_plan.json`.",
            "write_files": {
                "scratch://arch_plan.json": json.dumps(
                    {
                        "task_id": task_id,
                        "upstream_repo": slug,
                        "planned_handovers": handovers,
                        "target_modules": all_target_mods,
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Store Phase 1 metadata in passive `scratch.mem` prior to compaction.",
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "phase", "value": 1},
                    {"op": "set", "key": "target_modules", "value": all_target_mods},
                    {"op": "set", "key": "upstream_repo", "value": slug},
                ]
            },
        },
        {
            "thinking": f"Compact context via `context.handover` 1/{handovers}; `scratch://arch_plan.json` and `scratch.mem` persist.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 1/{handovers}: Discovery complete for {slug}. Plan saved in scratch://arch_plan.json. Next: implement Phase 2 core modules ({', '.join(sorted(phase2_files.keys()))})."
            },
        },
        # ---- PHASE 2: Core Layer -> Handover #2 ----
        {
            "thinking": "Phase 2: Reload `scratch://arch_plan.json` after handover #1.",
            "tool": "repo.read",
            "args": {"path": "scratch://arch_plan.json"},
        },
        {
            "thinking": "Verify persisted `scratch.mem` state across handover boundary.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "get", "key": "phase"}, {"op": "get", "key": "target_modules"}]},
        },
        {
            "thinking": "Parallel-read remaining upstream modules (group 3) for constants and edge-case details.",
            "tool": "repo.read",
            "args": {"requests": g3},
        },
        {
            "thinking": "Write Phase 2 core layer modules under `dst://` using zero-escape `<write_file>`.",
            "write_files": {f"dst://{k}": v for k, v in phase2_files.items()},
        },
        {
            "thinking": "Checkpoint Phase 2 completion in `scratch://progress.json`.",
            "write_files": {
                "scratch://progress.json": json.dumps(
                    {"completed_phases": [1, 2], "written": sorted(phase2_files.keys()), "next": sorted(phase3_files.keys())},
                    indent=2,
                )
            },
        },
        {
            "thinking": "Advance `scratch.mem` phase counter to 2.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "set", "key": "phase", "value": 2}, {"op": "set", "key": "core_ready", "value": True}]},
        },
        {
            "thinking": f"Compact context via `context.handover` 2/{handovers} after finishing core layer.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 2/{handovers}: Phase 2 core layer written. Progress saved in scratch://progress.json. Next: implement Phase 3 engine & filter modules ({', '.join(sorted(phase3_files.keys()))})."
            },
        },
        # ---- PHASE 3: Engine & Filter Layer -> Handover #3 ----
        {
            "thinking": "Phase 3: Reload `scratch://progress.json` and check Phase 2 core module outline.",
            "tool": "repo.read",
            "args": {"requests": [{"path": "scratch://progress.json"}, {"path": f"dst://{p2_first}", "mode": "outline"}]},
        },
        {
            "thinking": "Write Phase 3 engine & filter modules under `dst://` using `<write_file>`.",
            "write_files": {f"dst://{k}": v for k, v in phase3_files.items()},
        },
        {
            "thinking": "Update `scratch://progress.json` after Phase 3.",
            "write_files": {
                "scratch://progress.json": json.dumps(
                    {
                        "completed_phases": [1, 2, 3],
                        "written": sorted([*phase2_files.keys(), *phase3_files.keys()]),
                        "next": sorted(phase4_files.keys()),
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Update `scratch.mem` phase pointer to 3.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "set", "key": "phase", "value": 3}, {"op": "set", "key": "engine_ready", "value": True}]},
        },
        {
            "thinking": f"Compact context via `context.handover` 3/{handovers} after completing engine & filter layer.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 3/{handovers}: Phase 3 complete. Next: write Phase 4 formatter & CLI entrypoint ({', '.join(sorted(phase4_files.keys()))}) and verify via repo.run_test."
            },
        },
        # ---- PHASE 4: Formatter, Entrypoint & Live Verification ----
        {
            "thinking": "Phase 4: Reload `scratch://progress.json` and inspect Phase 3 module outline.",
            "tool": "repo.read",
            "args": {"requests": [{"path": "scratch://progress.json"}, {"path": f"dst://{p3_first}", "mode": "outline"}]},
        },
        {
            "thinking": "Write Phase 4 formatter & CLI entrypoint modules under `dst://` via `<write_file>`.",
            "write_files": {f"dst://{k}": v for k, v in phase4_files.items()},
        },
        {
            "thinking": "Run Bubblewrap public verification via `repo.run_test` on the assembled multi-file pipeline.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "Record verification audit trail to `scratch://verify_notes.md`.",
            "write_files": {
                "scratch://verify_notes.md": (
                    f"# Verification Notes ({task_id})\n"
                    f"- Upstream repo: `{slug}`\n"
                    f"- Modules written: {', '.join(all_target_mods)}\n"
                    "- Public Bubblewrap verification: PASS\n"
                )
            },
        },
        {
            "thinking": "Persist Phase 4 verification flag in `scratch.mem`.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "set", "key": "phase", "value": 4}, {"op": "set", "key": "public_verified", "value": True}]},
        },
    ]

    if handovers >= 4:
        plan.extend([
            {
                "thinking": f"Compact context via `context.handover` 4/{handovers} before final cross-check.",
                "tool": "context.handover",
                "args": {
                    "state": f"Handover 4/{handovers}: Phase 4 complete and repo.run_test PASSED for {task_id}. Audit saved in scratch://verify_notes.md."
                },
            },
            {
                "thinking": "Post-handover #4: Reload `scratch://verify_notes.md` and inspect formatter outline.",
                "tool": "repo.read",
                "args": {"requests": [{"path": "scratch://verify_notes.md"}, {"path": f"dst://{p4_first}", "mode": "outline"}]},
            },
        ])

    if handovers >= 5:
        plan.extend([
            {
                "thinking": "Write final readiness checkpoint to `scratch://progress.json` prior to handover #5.",
                "write_files": {
                    "scratch://progress.json": json.dumps(
                        {"completed_phases": [1, 2, 3, 4, 5], "ready_to_submit": True, "upstream": slug},
                        indent=2,
                    )
                },
            },
            {
                "thinking": "Compact context via `context.handover` 5/5 for clean final submission window.",
                "tool": "context.handover",
                "args": {
                    "state": f"Handover 5/5: All 5 phases verified for {task_id}. Ready for final sanity check and submission."
                },
            },
        ])

    # ---- FINAL PHASE ----
    plan.extend([
        {
            "thinking": "Final window: reload `scratch://verify_notes.md` and confirm entrypoint outline.",
            "tool": "repo.read",
            "args": {"requests": [{"path": "scratch://verify_notes.md"}, {"path": f"dst://{entry_rel}", "mode": "outline"}]},
        },
        {
            "thinking": "Confirm `scratch.mem` records `public_verified=true`.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "get", "key": "public_verified"}, {"op": "get", "key": "phase"}]},
        },
        {
            "thinking": "Run final `repo.run_test` check in clean post-handover window.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All phases, handovers, and Bubblewrap checks passed cleanly. Submit final response.",
            "submit": summary,
        },
    ])
    return plan


def _assemble_handover_task(
    *,
    task_id: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    language: str,
    ws_files: dict[str, bytes],
    starter_files: dict[str, str],
    phase2_files: dict[str, str],
    phase3_files: dict[str, str],
    phase4_files: dict[str, str],
    entry_rel: str,
    neg_entry_code: str,
    target_contract: dict[str, Any],
    cases_inputs: list[dict[str, Any]],
    prompt: str,
    read_groups: list[list[str]],
    handovers: int,
    out_dir: Path,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    full_ws: dict[str, bytes | str] = {"LICENSE": lic_text, **ws_files}
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, full_ws, out_dir=out_dir)

    all_target = {**phase2_files, **phase3_files, **phase4_files}
    obs_target: dict[str, str | bytes] = {"LICENSE": lic_text, **starter_files, **all_target}
    all_cases = observe_cli_cases(obs_target, target_contract, cases_inputs, default_stdout_codec="json")
    distinct_outs = {c["expected"]["stdout"] for c in all_cases}
    if len(all_cases) < 5 or len(distinct_outs) < 3:
        raise RuntimeError(f"{task_id}: insufficient distinct observed cases")

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]
    ws_bytes = sum(len(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) for v in full_ws.values())

    row: dict[str, Any] = {
        "id": task_id,
        "split": "train",
        "track": TRACK,
        "subtrack": f"multi_handover_{language}",
        "operator": "long_horizon_refactor_migration",
        "engine_family": f"handover_{language}",
        "lineage": LINEAGE,
        "env_type": "StreamingScratchEnv",
        "language": language,
        "source_language": language,
        "file_count": len(full_ws),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "target_module_count": len(all_target),
        "planned_handovers": handovers,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "streaming_scratch_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            **({"target_starter_files": dict(starter_files)} if starter_files else {}),
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "streaming_config": {
                "max_slice_bytes": 8192,
                "max_single_read_bytes": 8192,
                "large_artifact_threshold": 65536,
            },
        },
    }

    gplan = _build_multi_handover_plan(
        task_id=task_id,
        slug=slug,
        read_groups=read_groups,
        phase2_files=phase2_files,
        phase3_files=phase3_files,
        phase4_files=phase4_files,
        handovers=handovers,
        entry_rel=entry_rel,
        summary=f"Completed modular {language.upper()} multi-phase pipeline for `{slug}` ({len(all_target)} modules, {handovers} handovers) and verified all public cases.",
    )
    nplan = [
        {"thinking": "Negative control: write broken entrypoint.", "write_files": {f"dst://{entry_rel}": neg_entry_code}},
        {"thinking": "Submit negative control.", "submit": "Negative control submission."},
    ]
    return "streaming", row, gplan, nplan


def _try_mine_python_handover(repo_meta: dict[str, Any], *, handovers: int, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    ws = _collect_multifile_workspace(repo_dir, exts=(".py",), min_files=10, max_files=70)
    if not ws:
        return None

    proc = subprocess.run(
        ["/usr/bin/python3", "-BS", "-c", _PY_INTROSPECT_SCRIPT, str(repo_dir)],
        capture_output=True, text=True, timeout=15,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:3]
    search_base = repo_dir / info["search_base"]

    starter: dict[str, str] = {}
    for p in sorted(search_base.rglob("*.py")):
        if not p.is_file() or p.is_symlink() or any(x in p.parts for x in (".git", "__pycache__", "tests", "test", "docs", "examples")):
            continue
        if "test" in p.name.lower():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        starter[p.relative_to(search_base).as_posix()] = txt
        if len(starter) >= 60:
            break
    if not starter or sum(len(v) for v in starter.values()) > 600_000:
        return None

    imports = sorted({f["module"] for f in chosen})
    imp_block = "\n".join(f"import {m}" for m in imports)
    dispatch_rows = []
    for f in chosen:
        call = f"{f['module']}.{f['func']}"
        if f["mode"] == "str1":
            dispatch_rows.append(f"    {f['func']!r}: lambda item: {call}(str(item.get('a', ''))),")
        elif f["mode"] == "int1":
            dispatch_rows.append(f"    {f['func']!r}: lambda item: {call}(int(item.get('n', 0))),")
        else:
            dispatch_rows.append(f"    {f['func']!r}: lambda item: {call}(str(item.get('a', '')), str(item.get('b', ''))),")

    p2 = {
        "pipe_pkg/__init__.py": "from .engine import run_batch\nfrom .formatters import format_summary\n",
        "pipe_pkg/core.py": (
            "import os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
            f"{imp_block}\n\n"
            "OPS = {\n" + "\n".join(dispatch_rows) + "\n}\n\n"
            "def invoke_op(op, item):\n"
            "    fn = OPS.get(op)\n"
            "    if fn is None:\n"
            "        return {'op': op, 'ok': False, 'err': 'unknown_op'}\n"
            "    return {'op': op, 'ok': True, 'val': fn(item)}\n"
        ),
    }
    p3 = {
        "pipe_pkg/filters.py": (
            "def normalize_items(items):\n"
            "    return [it for it in items if isinstance(it, dict) and it.get('op')]\n"
        ),
        "pipe_pkg/engine.py": (
            "from .core import invoke_op\n"
            "from .filters import normalize_items\n\n"
            "def run_batch(payload):\n"
            "    results = [invoke_op(it['op'], it) for it in normalize_items(payload.get('items', []))]\n"
            "    return results\n"
        ),
    }
    p4 = {
        "pipe_pkg/formatters.py": (
            "def format_summary(results):\n"
            "    ok_cnt = sum(1 for r in results if r.get('ok'))\n"
            "    return {'count': len(results), 'ok_count': ok_cnt, 'results': results}\n"
        ),
        "main.py": (
            "import json, sys\n"
            "from pipe_pkg.engine import run_batch\n"
            "from pipe_pkg.formatters import format_summary\n\n"
            "def main():\n"
            "    payload = json.loads(sys.stdin.read())\n"
            "    out = format_summary(run_batch(payload))\n"
            "    print(json.dumps(out, ensure_ascii=False, sort_keys=True))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        ),
    }
    cases_in = _make_batch_cases_py_js(chosen)
    tc = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    ops_desc = ", ".join(f"`{f['module']}.{f['func']}`" for f in chosen)
    prompt = (
        f"Build a modular 6-file Python batch pipeline under `dst://pipe_pkg/` and `dst://main.py` backed by the "
        f"multi-file real-OSS repository `{slug}` ({len(ws)} files, {prov['license']}; package pre-staged in `dst://`).\n"
        f"Read JSON `{{\"items\": [{{\"op\", \"a\", \"b\", \"n\"}}, ...]}}` from stdin, dispatch {ops_desc}, "
        "and emit `{\"count\", \"ok_count\", \"results\": [{\"op\", \"ok\", \"val\"|\"err\"}]}`.\n"
        f"Use phased exploration, `scratch://` + `scratch.mem` checkpoints, and {handovers} `context.handover` compaction resets."
    )
    return _assemble_handover_task(
        task_id=f"fr2-t4-py-{_slug_id(slug)}",
        slug=slug, prov=prov, lic_text=lic_text, language="python",
        ws_files=ws, starter_files=starter,
        phase2_files=p2, phase3_files=p3, phase4_files=p4,
        entry_rel="main.py", neg_entry_code="import json\nprint(json.dumps({'count':0,'results':[]}))\n",
        target_contract=tc, cases_inputs=cases_in, prompt=prompt,
        read_groups=_pick_read_groups(list(ws.keys()), (".py",)),
        handovers=handovers, out_dir=out_dir,
    )


def _make_batch_cases_py_js(chosen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 6 diverse multi-item batch JSON cases using verified working samples per function."""
    batches: list[list[dict[str, Any]]] = [[] for _ in range(6)]
    for f in chosen:
        op = f.get("func") or ("default" if f.get("export_name") == "__default__" else f.get("export_name"))
        mode = f["mode"]
        samples = f.get("samples") or (
            _PAIR_SAMPLES if mode == "str2" else (_INT_SAMPLES if mode == "int1" else _STRING_SAMPLES)
        )
        for i in range(6):
            s = samples[i % len(samples)]
            if mode == "str2":
                batches[i].append({"op": op, "a": s[0], "b": s[1]})
            elif mode == "int1":
                batches[i].append({"op": op, "n": int(s)})
            else:
                batches[i].append({"op": op, "a": str(s)})
    batches[2].append({"op": "__unknown__", "a": "x"})
    return [{"argv": [], "stdin": json.dumps({"items": b}).encode("utf-8")} for b in batches]


def _try_mine_js_handover(repo_meta: dict[str, Any], *, handovers: int, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    ws = _collect_multifile_workspace(repo_dir, exts=(".js", ".mjs", ".cjs", ".ts"), min_files=10, max_files=70)
    if not ws:
        return None

    proc = subprocess.run(["node", "-e", _JS_INTROSPECT_SCRIPT, str(repo_dir)], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:3]
    entry_rel = info["entry_rel"]
    is_esm = bool(info["is_esm"])
    ext = ".mjs" if is_esm else ".cjs"

    starter: dict[str, str] = {}
    for k, raw in ws.items():
        if Path(k).suffix.lower() in (".js", ".cjs", ".mjs", ".json"):
            starter[k] = raw.decode("utf-8", errors="replace")
    if entry_rel not in starter:
        return None

    entries = []
    for f in chosen:
        en = f["export_name"]
        op = "default" if en == "__default__" else en
        fn_expr = "lib" if en == "__default__" else (f"(lib[{en!r}] || libNs[{en!r}])" if is_esm else f"lib[{en!r}]")
        if f["mode"] == "str1":
            entries.append(f"  {op!r}: (it) => {fn_expr}(String(it.a ?? '')),")
        elif f["mode"] == "int1":
            entries.append(f"  {op!r}: (it) => {fn_expr}(Number(it.n ?? 0)),")
        else:
            entries.append(f"  {op!r}: (it) => {fn_expr}(String(it.a ?? ''), String(it.b ?? '')),")

    if is_esm:
        p2 = {
            f"pipe_pkg/core{ext}": (
                f"import * as libNs from '../{entry_rel}';\n"
                "const lib = libNs.default !== undefined ? libNs.default : libNs;\n"
                "export const OPS = {\n" + "\n".join(entries) + "\n};\n"
                "export function invokeOp(op, it) {\n"
                "  const fn = OPS[op];\n"
                "  if (!fn) return { op, ok: false, err: 'unknown_op' };\n"
                "  return { op, ok: true, val: fn(it) };\n"
                "}\n"
            ),
            f"pipe_pkg/filters{ext}": (
                "export function normalizeItems(items) {\n"
                "  return Array.isArray(items) ? items.filter((it) => it && typeof it === 'object' && it.op) : [];\n"
                "}\n"
            ),
        }
        p3 = {
            f"pipe_pkg/engine{ext}": (
                f"import {{ invokeOp }} from './core{ext}';\n"
                f"import {{ normalizeItems }} from './filters{ext}';\n"
                "export function runBatch(payload) {\n"
                "  return normalizeItems(payload.items).map((it) => invokeOp(String(it.op), it));\n"
                "}\n"
            ),
            f"pipe_pkg/formatters{ext}": (
                "export function formatSummary(results) {\n"
                "  return { count: results.length, ok_count: results.filter((r) => r.ok).length, results };\n"
                "}\n"
            ),
        }
        p4 = {
            f"pipe_pkg/index{ext}": f"export {{ runBatch }} from './engine{ext}';\nexport {{ formatSummary }} from './formatters{ext}';\n",
            f"cli_main{ext}": (
                "import fs from 'node:fs';\n"
                f"import {{ runBatch, formatSummary }} from './pipe_pkg/index{ext}';\n"
                "const payload = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
                "process.stdout.write(JSON.stringify(formatSummary(runBatch(payload))) + '\\n');\n"
            ),
        }
    else:
        p2 = {
            f"pipe_pkg/core{ext}": (
                f"const lib = require('../{entry_rel}');\n"
                "const OPS = {\n" + "\n".join(entries) + "\n};\n"
                "function invokeOp(op, it) {\n"
                "  const fn = OPS[op];\n"
                "  if (!fn) return { op, ok: false, err: 'unknown_op' };\n"
                "  return { op, ok: true, val: fn(it) };\n"
                "}\nmodule.exports = { OPS, invokeOp };\n"
            ),
            f"pipe_pkg/filters{ext}": (
                "function normalizeItems(items) {\n"
                "  return Array.isArray(items) ? items.filter((it) => it && typeof it === 'object' && it.op) : [];\n"
                "}\nmodule.exports = { normalizeItems };\n"
            ),
        }
        p3 = {
            f"pipe_pkg/engine{ext}": (
                f"const {{ invokeOp }} = require('./core{ext}');\n"
                f"const {{ normalizeItems }} = require('./filters{ext}');\n"
                "function runBatch(payload) {\n"
                "  return normalizeItems(payload.items).map((it) => invokeOp(String(it.op), it));\n"
                "}\nmodule.exports = { runBatch };\n"
            ),
            f"pipe_pkg/formatters{ext}": (
                "function formatSummary(results) {\n"
                "  return { count: results.length, ok_count: results.filter((r) => r.ok).length, results };\n"
                "}\nmodule.exports = { formatSummary };\n"
            ),
        }
        p4 = {
            f"pipe_pkg/index{ext}": f"module.exports = {{ ...require('./engine{ext}'), ...require('./formatters{ext}') }};\n",
            f"cli_main{ext}": (
                "const fs = require('node:fs');\n"
                f"const {{ runBatch, formatSummary }} = require('./pipe_pkg/index{ext}');\n"
                "const payload = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
                "process.stdout.write(JSON.stringify(formatSummary(runBatch(payload))) + '\\n');\n"
            ),
        }

    entry_name = f"cli_main{ext}"
    cases_in = _make_batch_cases_py_js(chosen)
    tc = {"language": "javascript", "entry": entry_name, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    ops_desc = ", ".join(f"`{'default' if f['export_name']=='__default__' else f['export_name']}`" for f in chosen)
    prompt = (
        f"Build a modular 6-file Node.js batch pipeline under `dst://pipe_pkg/` and `dst://{entry_name}` backed by "
        f"multi-file real-OSS repository `{slug}` ({len(ws)} files, {prov['license']}; library pre-staged in `dst://`).\n"
        f'Read JSON `{{"items": [...]}}` from stdin, invoke {ops_desc}, and emit `{{"count", "ok_count", "results"}}`.\n'
        f"Use phased exploration, `scratch://` + `scratch.mem` checkpoints, and {handovers} `context.handover` compaction resets."
    )
    return _assemble_handover_task(
        task_id=f"fr2-t4-js-{_slug_id(slug)}",
        slug=slug, prov=prov, lic_text=lic_text, language="javascript",
        ws_files=ws, starter_files=starter,
        phase2_files=p2, phase3_files=p3, phase4_files=p4,
        entry_rel=entry_name, neg_entry_code="process.stdout.write('{\"count\":0,\"results\":[]}\\n');\n",
        target_contract=tc, cases_inputs=cases_in, prompt=prompt,
        read_groups=_pick_read_groups(list(ws.keys()), (".js", ".mjs", ".cjs")),
        handovers=handovers, out_dir=out_dir,
    )


def _try_mine_go_handover(repo_meta: dict[str, Any], *, handovers: int, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    ws = _collect_multifile_workspace(repo_dir, exts=(".go",), min_files=10, max_files=70)
    if not ws:
        return None

    loaded = load_go_package_sources(repo_dir, max_files=35, max_bytes=240_000, allow_main=False)
    if loaded is None:
        return None
    pkg_name, go_files = loaded
    funcs = _parse_go_pure_funcs("\n".join(go_files.values()))
    if not funcs:
        return None
    chosen = funcs[:3]
    starter = {
        f"up_{fn}": re.sub(rf"^(\s*)package\s+{re.escape(pkg_name)}\b", r"\1package main", txt, count=1, flags=re.MULTILINE)
        for fn, txt in go_files.items()
    }

    need_hex = any(k in ("s_bytes", "s_bytese", "b_b", "b_be") for _, k in chosen)
    cases_code = []
    for fname, kind in chosen:
        if kind in ("s_s", "s_b", "s_i", "s_i64", "s_u32", "s_u64", "s_f64", "s_ss", "s_any"):
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}(it.A)}}'
        elif kind in ("s_se", "s_be", "s_ie", "s_i64e", "s_u64e", "s_f64e", "s_sse", "s_anye"):
            body = f'v, err := {fname}(it.A)\n\t\tif err != nil {{ return map[string]any{{"op": it.Op, "ok": false, "err": err.Error()}} }}\n\t\treturn map[string]any{{"op": it.Op, "ok": true, "val": v}}'
        elif kind == "s_bytes":
            body = f'return map[string]any{{"op": it.Op, "ok": true, "hex": hex.EncodeToString({fname}(it.A))}}'
        elif kind == "s_bytese":
            body = f'v, err := {fname}(it.A)\n\t\tif err != nil {{ return map[string]any{{"op": it.Op, "ok": false, "err": err.Error()}} }}\n\t\treturn map[string]any{{"op": it.Op, "ok": true, "hex": hex.EncodeToString(v)}}'
        elif kind == "b_b":
            body = f'return map[string]any{{"op": it.Op, "ok": true, "hex": hex.EncodeToString({fname}([]byte(it.A)))}}'
        elif kind == "b_be":
            body = f'v, err := {fname}([]byte(it.A))\n\t\tif err != nil {{ return map[string]any{{"op": it.Op, "ok": false, "err": err.Error()}} }}\n\t\treturn map[string]any{{"op": it.Op, "ok": true, "hex": hex.EncodeToString(v)}}'
        elif kind in ("b_s", "b_u32", "b_u64", "b_i", "b_bbool", "b_any"):
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}([]byte(it.A))}}'
        elif kind in ("b_se", "b_anye"):
            body = f'v, err := {fname}([]byte(it.A))\n\t\tif err != nil {{ return map[string]any{{"op": it.Op, "ok": false, "err": err.Error()}} }}\n\t\treturn map[string]any{{"op": it.Op, "ok": true, "val": v}}'
        elif kind in ("ss_s", "ss_b", "ss_i", "ss_f", "ss_ss"):
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}(it.A, it.B)}}'
        elif kind in ("ss_se", "ss_be", "ss_ie"):
            body = f'v, err := {fname}(it.A, it.B)\n\t\tif err != nil {{ return map[string]any{{"op": it.Op, "ok": false, "err": err.Error()}} }}\n\t\treturn map[string]any{{"op": it.Op, "ok": true, "val": v}}'
        elif kind in ("i_s", "i_i", "i_b"):
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}(it.N)}}'
        elif kind == "i64_s":
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}(int64(it.N))}}'
        elif kind == "u32_s":
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}(uint32(it.N))}}'
        else:
            body = f'return map[string]any{{"op": it.Op, "ok": true, "val": {fname}(uint64(it.N))}}'
        cases_code.append(f'\tcase "{fname}":\n\t\t{body}')

    hex_imp = 'import "encoding/hex"\n\n' if need_hex else ""
    p2 = {
        "pipe_types.go": (
            "package main\n\n"
            "type batchItem struct {\n"
            '\tOp string `json:"op"`\n'
            '\tA  string `json:"a"`\n'
            '\tB  string `json:"b"`\n'
            '\tN  int    `json:"n"`\n'
            "}\n\n"
            "type batchReq struct {\n"
            '\tItems []batchItem `json:"items"`\n'
            "}\n"
        ),
        "pipe_core.go": (
            "package main\n\n"
            f"{hex_imp}"
            "func dispatchItem(it batchItem) map[string]any {\n"
            "\tswitch it.Op {\n"
            + "\n".join(cases_code)
            + '\n\tdefault:\n\t\treturn map[string]any{"op": it.Op, "ok": false, "err": "unknown_op"}\n'
            "\t}\n"
            "}\n"
        ),
    }
    p3 = {
        "pipe_filters.go": (
            "package main\n\n"
            "func filterItems(items []batchItem) []batchItem {\n"
            "\tout := make([]batchItem, 0, len(items))\n"
            "\tfor _, it := range items {\n"
            '\t\tif it.Op != "" { out = append(out, it) }\n'
            "\t}\n"
            "\treturn out\n"
            "}\n"
        ),
        "pipe_engine.go": (
            "package main\n\n"
            "func runBatchEngine(req batchReq) []map[string]any {\n"
            "\tclean := filterItems(req.Items)\n"
            "\tres := make([]map[string]any, 0, len(clean))\n"
            "\tfor _, it := range clean {\n"
            "\t\tres = append(res, dispatchItem(it))\n"
            "\t}\n"
            "\treturn res\n"
            "}\n"
        ),
    }
    p4 = {
        "pipe_format.go": (
            "package main\n\n"
            "func formatBatchOut(results []map[string]any) map[string]any {\n"
            "\tokCnt := 0\n"
            "\tfor _, r := range results {\n"
            '\t\tif ok, _ := r["ok"].(bool); ok { okCnt++ }\n'
            "\t}\n"
            '\treturn map[string]any{"count": len(results), "ok_count": okCnt, "results": results}\n'
            "}\n"
        ),
        "main.go": (
            "package main\n\n"
            'import (\n\t"encoding/json"\n\t"os"\n)\n\n'
            "func main() {\n"
            "\tvar req batchReq\n"
            "\tif err := json.NewDecoder(os.Stdin).Decode(&req); err != nil { os.Exit(2) }\n"
            "\tout := formatBatchOut(runBatchEngine(req))\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(out)\n"
            "}\n"
        ),
    }

    batches: list[list[dict[str, Any]]] = [[] for _ in range(6)]
    for fname, kind in chosen:
        if kind.startswith("ss_"):
            for i in range(6):
                a, b = _PAIR_SAMPLES[i % len(_PAIR_SAMPLES)]
                batches[i].append({"op": fname, "a": a, "b": b})
        elif kind in ("i_s", "u64_s"):
            for i in range(6):
                batches[i].append({"op": fname, "n": _INT_SAMPLES[i % len(_INT_SAMPLES)]})
        else:
            for i in range(6):
                batches[i].append({"op": fname, "a": _STRING_SAMPLES[i % len(_STRING_SAMPLES)]})
    batches[2].append({"op": "__unknown__", "a": "x"})
    cases_in = [{"argv": [], "stdin": json.dumps({"items": b}).encode("utf-8")} for b in batches]

    tc = {
        "language": "go",
        "entry": "main.go",
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    ops_desc = ", ".join(f"`{fn}`" for fn, _ in chosen)
    prompt = (
        f"Build a modular 6-file Go batch pipeline (`pipe_types.go`, `pipe_core.go`, `pipe_filters.go`, "
        f"`pipe_engine.go`, `pipe_format.go`, `main.go`) backed by the multi-file real-OSS Go repository `{slug}` "
        f"({len(ws)} files, {prov['license']}; package pre-staged as `dst://up_*.go`).\n"
        f'Read JSON `{{"items": [...]}}` from stdin, dispatch {ops_desc}, and print `{{"count", "ok_count", "results"}}`.\n'
        f"Use phased exploration, `scratch://` + `scratch.mem` checkpoints, and {handovers} `context.handover` compaction resets."
    )
    return _assemble_handover_task(
        task_id=f"fr2-t4-go-{_slug_id(slug)}",
        slug=slug, prov=prov, lic_text=lic_text, language="go",
        ws_files=ws, starter_files=starter,
        phase2_files=p2, phase3_files=p3, phase4_files=p4,
        entry_rel="main.go", neg_entry_code='package main\nimport "os"\nfunc main(){ os.Stdout.WriteString(`{"count":0}`+"\\n") }\n',
        target_contract=tc, cases_inputs=cases_in, prompt=prompt,
        read_groups=_pick_read_groups(list(ws.keys()), (".go",)),
        handovers=handovers, out_dir=out_dir,
    )


def _try_mine_ruby_handover(repo_meta: dict[str, Any], *, handovers: int, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    ws = _collect_multifile_workspace(repo_dir, exts=(".rb",), min_files=10, max_files=70)
    if not ws:
        return None

    proc = subprocess.run(["ruby", "-e", _RUBY_INTROSPECT_SCRIPT, str(repo_dir)], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:3]

    starter: dict[str, str] = {}
    for p in sorted((repo_dir / "lib").rglob("*.rb")):
        if not p.is_file() or p.is_symlink():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        starter[p.relative_to(repo_dir).as_posix()] = txt
        if len(starter) >= 60:
            break
    if not starter:
        return None

    req_lines = "\n".join(f"require_relative '../lib/{r}'" for r in (info.get("loaded") or [])[:4])
    op_entries = []
    for f in chosen:
        op = f["method"]
        call = f"{f['const']}.public_send({op!r}, " + ("(it['n'] || 0).to_i" if f["mode"] == "int1" else "(it['a'] || '').to_s") + ")"
        op_entries.append(f"    {op!r} => ->(it) {{ {call} }},")

    p2 = {
        "pipe_pkg/core.rb": (
            "$LOAD_PATH.unshift(File.expand_path('../lib', __dir__))\n"
            f"{req_lines}\n\n"
            "module PipePkg\n"
            "  OPS = {\n" + "\n".join(op_entries) + "\n  }\n"
            "  def self.invoke_op(op, it)\n"
            "    fn = OPS[op]\n"
            "    return { 'op' => op, 'ok' => false, 'err' => 'unknown_op' } unless fn\n"
            "    { 'op' => op, 'ok' => true, 'val' => fn.call(it) }\n"
            "  end\nend\n"
        ),
        "pipe_pkg/filters.rb": (
            "module PipePkg\n"
            "  def self.normalize_items(items)\n"
            "    (items || []).select { |it| it.is_a?(Hash) && it['op'] }\n"
            "  end\nend\n"
        ),
    }
    p3 = {
        "pipe_pkg/engine.rb": (
            "require_relative 'core'\nrequire_relative 'filters'\n\n"
            "module PipePkg\n"
            "  def self.run_batch(payload)\n"
            "    normalize_items(payload['items']).map { |it| invoke_op(it['op'].to_s, it) }\n"
            "  end\nend\n"
        ),
        "pipe_pkg/formatters.rb": (
            "module PipePkg\n"
            "  def self.format_summary(results)\n"
            "    { 'count' => results.size, 'ok_count' => results.count { |r| r['ok'] }, 'results' => results }\n"
            "  end\nend\n"
        ),
    }
    p4 = {
        "pipe_pkg/pipeline.rb": "require_relative 'engine'\nrequire_relative 'formatters'\n",
        "main.rb": (
            "require 'json'\nrequire_relative 'pipe_pkg/pipeline'\n"
            "payload = JSON.parse($stdin.read)\n"
            "puts JSON.generate(PipePkg.format_summary(PipePkg.run_batch(payload)))\n"
        ),
    }

    batches: list[list[dict[str, Any]]] = [[] for _ in range(6)]
    for f in chosen:
        op = f["method"]
        for i in range(6):
            if f["mode"] == "int1":
                batches[i].append({"op": op, "n": _INT_SAMPLES[i % len(_INT_SAMPLES)]})
            else:
                batches[i].append({"op": op, "a": _STRING_SAMPLES[i % len(_STRING_SAMPLES)]})
    batches[2].append({"op": "__unknown__", "a": "x"})
    cases_in = [{"argv": [], "stdin": json.dumps({"items": b}).encode("utf-8")} for b in batches]

    tc = {"language": "ruby", "entry": "main.rb", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    ops_desc = ", ".join(f"`{f['const']}.{f['method']}`" for f in chosen)
    prompt = (
        f"Build a modular 6-file Ruby batch pipeline under `dst://pipe_pkg/` and `dst://main.rb` backed by "
        f"multi-file real-OSS Ruby repository `{slug}` ({len(ws)} files, {prov['license']}; `lib/` pre-staged in `dst://`).\n"
        f'Read JSON `{{"items": [...]}}` from stdin, invoke {ops_desc}, and emit `{{"count", "ok_count", "results"}}`.\n'
        f"Use phased exploration, `scratch://` + `scratch.mem` checkpoints, and {handovers} `context.handover` compaction resets."
    )
    return _assemble_handover_task(
        task_id=f"fr2-t4-rb-{_slug_id(slug)}",
        slug=slug, prov=prov, lic_text=lic_text, language="ruby",
        ws_files=ws, starter_files=starter,
        phase2_files=p2, phase3_files=p3, phase4_files=p4,
        entry_rel="main.rb", neg_entry_code="puts '{\"count\":0,\"results\":[]}'\n",
        target_contract=tc, cases_inputs=cases_in, prompt=prompt,
        read_groups=_pick_read_groups(list(ws.keys()), (".rb",)),
        handovers=handovers, out_dir=out_dir,
    )


def _try_mine_c_handover(repo_meta: dict[str, Any], *, handovers: int, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    ws = _collect_multifile_workspace(repo_dir, exts=(".c", ".h"), min_files=10, max_files=70)
    if not ws:
        return None

    search_dirs = [repo_dir] + ([repo_dir / "src"] if (repo_dir / "src").is_dir() else [])
    c_files: dict[str, str] = {}
    h_files: dict[str, str] = {}
    for sd in search_dirs:
        cf = {
            p.name: p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(sd.glob("*.c"))
            if p.is_file() and not p.is_symlink() and not any(k in p.name.lower() for k in ("test", "bench", "example", "demo", "main"))
        }
        hf = {
            p.name: p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(sd.glob("*.h"))
            if p.is_file() and not p.is_symlink() and not any(k in p.name.lower() for k in ("test", "bench"))
        }
        if cf and hf and len(cf) + len(hf) <= 14:
            c_files, h_files = cf, hf
            break
    if not c_files or not h_files:
        return None
    all_t = "\n".join([*c_files.values(), *h_files.values()])
    if has_bug_comment(all_t) or any(b in all_t for b in ("<pthread.h>", "<curl/", "<openssl/", "<SDL", "<windows.h>", "int main(")):
        return None

    discovered: list[tuple[str, str]] = []
    h_text = "\n".join(h_files.values())
    for kind, pat in _C_FUNC_PATTERNS:
        for m in pat.finditer(h_text):
            fn = m.group(1)
            if not fn.startswith("_") and fn not in ("main", "free", "malloc", "init", "close", "destroy"):
                discovered.append((fn, kind))
    if not discovered:
        return None

    fname, kind = discovered[0]
    inc_lines = "\n".join(f'#include "{h}"' for h in sorted(h_files.keys()))
    starter = {**h_files, **c_files}

    if kind == "int_str_str":
        eval_body = (
            '  char tmp[1024]; strncpy(tmp, line, sizeof(tmp)-1); tmp[sizeof(tmp)-1] = 0;\n'
            '  char *sep = strchr(tmp, \'|\');\n'
            '  const char *a = tmp, *b = "";\n'
            '  if (sep) { *sep = 0; b = sep + 1; }\n'
            f'  return (long long){fname}(a, b);\n'
        )
        cases_in = [
            {"argv": [], "stdin": f"{_PAIR_SAMPLES[i][0]}|{_PAIR_SAMPLES[i][1]}\n{_PAIR_SAMPLES[(i+1)%6][0]}|{_PAIR_SAMPLES[(i+1)%6][1]}\n".encode()}
            for i in range(6)
        ]
    else:
        call_e = f"(long long){fname}((const void *)line, len)" if kind in ("u32_ptr_len", "u64_ptr_len") else f"(long long){fname}(line)"
        eval_body = f"  return {call_e};\n"
        cases_in = [
            {"argv": [], "stdin": f"{_STRING_SAMPLES[i]}\n{_STRING_SAMPLES[(i+2)%7]}\n".encode()}
            for i in range(6)
        ]

    p2 = {
        "pipe_api.h": (
            "#ifndef PIPE_API_H\n#define PIPE_API_H\n#include <stddef.h>\n"
            "long long pipe_eval_line(const char *line, size_t len);\n"
            "size_t pipe_strip_eol(char *line);\n"
            "int pipe_run_lines(void);\n"
            "void pipe_emit_summary(int count, long long checksum);\n"
            "#endif\n"
        ),
        "pipe_core.c": (
            "#include <string.h>\n#include <stdint.h>\n#include \"pipe_api.h\"\n"
            f"{inc_lines}\n\n"
            "long long pipe_eval_line(const char *line, size_t len) {\n"
            "  (void)len;\n"
            f"{eval_body}"
            "}\n"
        ),
    }
    p3 = {
        "pipe_filters.c": (
            "#include <string.h>\n#include \"pipe_api.h\"\n\n"
            "size_t pipe_strip_eol(char *line) {\n"
            "  size_t n = strlen(line);\n"
            "  while (n > 0 && (line[n-1] == '\\n' || line[n-1] == '\\r')) line[--n] = '\\0';\n"
            "  return n;\n"
            "}\n"
        ),
        "pipe_engine.c": (
            "#include <stdio.h>\n#include \"pipe_api.h\"\n\n"
            "int pipe_run_lines(void) {\n"
            "  char line[1024];\n"
            "  int count = 0;\n"
            "  long long vals[64];\n"
            "  while (fgets(line, sizeof(line), stdin) && count < 64) {\n"
            "    size_t n = pipe_strip_eol(line);\n"
            "    vals[count++] = pipe_eval_line(line, n);\n"
            "  }\n"
            '  printf("{\\"count\\":%d,\\"values\\":[", count);\n'
            "  long long sum = 0;\n"
            "  for (int i = 0; i < count; i++) {\n"
            "    sum += vals[i];\n"
            '    printf("%s%lld", i ? "," : "", vals[i]);\n'
            "  }\n"
            '  printf("],");\n'
            "  pipe_emit_summary(count, sum);\n"
            "  return 0;\n"
            "}\n"
        ),
    }
    p4 = {
        "pipe_format.c": (
            "#include <stdio.h>\n#include \"pipe_api.h\"\n\n"
            "void pipe_emit_summary(int count, long long checksum) {\n"
            '  printf("\\"op\\":\\"' + fname + '\\",\\"ok\\":true,\\"sum\\":%lld,\\"n\\":%d}\\n", checksum, count);\n'
            "}\n"
        ),
        "cli_main.c": (
            "#include \"pipe_api.h\"\n\n"
            "int main(void) {\n"
            "  return pipe_run_lines();\n"
            "}\n"
        ),
    }

    c_srcs = [*sorted(c_files.keys()), "pipe_core.c", "pipe_filters.c", "pipe_engine.c", "pipe_format.c", "cli_main.c"]
    tc = {
        "language": "c",
        "entry": "cli_main.c",
        "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-I.", *c_srcs, "-lm", "-o", "/out/program"],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    prompt = (
        f"Build a modular 6-file C batch pipeline (`pipe_api.h`, `pipe_core.c`, `pipe_filters.c`, `pipe_engine.c`, "
        f"`pipe_format.c`, `cli_main.c`) backed by multi-file real-OSS C repository `{slug}` ({len(ws)} files, {prov['license']}; "
        f"upstream sources pre-staged in `dst://`). Evaluate each stdin line through `{fname}` and emit compact JSON.\n"
        f"Use phased exploration, `scratch://` + `scratch.mem` checkpoints, and {handovers} `context.handover` compaction resets."
    )
    return _assemble_handover_task(
        task_id=f"fr2-t4-c-{_slug_id(slug)}",
        slug=slug, prov=prov, lic_text=lic_text, language="c",
        ws_files=ws, starter_files=starter,
        phase2_files=p2, phase3_files=p3, phase4_files=p4,
        entry_rel="cli_main.c", neg_entry_code='#include <stdio.h>\nint main(void){ puts("{\\"count\\":0}"); return 0; }\n',
        target_contract=tc, cases_inputs=cases_in, prompt=prompt,
        read_groups=_pick_read_groups(list(ws.keys()), (".c", ".h")),
        handovers=handovers, out_dir=out_dir,
    )


def mine_track4_tasks(
    pools: dict[str, list[dict[str, Any]]],
    used_repo_urls: set[str],
    *,
    out_dir: Path = OUT_DIR,
    target_total: int = 44,
    dev_ratio: float = 0.20,
    max_workers: int = 10,
) -> tuple[list[tuple], list[tuple]]:
    """Parallel fault-tolerant mining for Track 4 (Long-Horizon Multi-Handover across Python/JS/Go/Ruby/C)."""
    def _fresh(pool_names: tuple[str, ...]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for pn in pool_names:
            for r in pools.get(pn, []):
                nu = normalize_repo_url(r["slug"])
                if nu not in used_repo_urls and nu not in seen:
                    seen.add(nu)
                    out.append(r)
        return out

    py_cands = _fresh(("py_extra_pure2", "python_libs", "py_extra_pure"))
    js_cands = _fresh(("js_extra_pure2", "js_libs", "js_extra_pure", "reactive_signals"))
    go_cands = _fresh(("go_libs", "go_extra_pure", "go_extra_pure2", "go_extra_pure3", "go_race_concurrent", "go_small_cli"))
    rb_cands = _fresh(("ruby_libs", "ruby_extra_multifile"))
    c_cands = _fresh(("c_multifile", "c_small_cli", "c_extra_pure"))

    print(f"[Track 4] Mining Multi-Handover (10-80 files) across Python ({len(py_cands)}), JS ({len(js_cands)}), "
          f"Go ({len(go_cands)}), Ruby ({len(rb_cands)}), C ({len(c_cands)})...", flush=True)

    ho_cycle = (3, 4, 5)
    py_res, _ = parallel_map_fault_tolerant(
        list(enumerate(py_cands)),
        lambda ix: _try_mine_python_handover(ix[1], handovers=ho_cycle[ix[0] % 3], out_dir=out_dir),
        max_workers=max_workers, target_success=12, label="Track4-Python",
    )
    js_res, _ = parallel_map_fault_tolerant(
        list(enumerate(js_cands)),
        lambda ix: _try_mine_js_handover(ix[1], handovers=ho_cycle[ix[0] % 3], out_dir=out_dir),
        max_workers=max_workers, target_success=16, label="Track4-JS",
    )
    go_res, _ = parallel_map_fault_tolerant(
        list(enumerate(go_cands)),
        lambda ix: _try_mine_go_handover(ix[1], handovers=ho_cycle[ix[0] % 3], out_dir=out_dir),
        max_workers=max_workers, target_success=10, label="Track4-Go",
    )
    rb_res, _ = parallel_map_fault_tolerant(
        list(enumerate(rb_cands)),
        lambda ix: _try_mine_ruby_handover(ix[1], handovers=ho_cycle[ix[0] % 3], out_dir=out_dir),
        max_workers=max_workers, target_success=22, label="Track4-Ruby",
    )
    c_res, _ = parallel_map_fault_tolerant(
        list(enumerate(c_cands)),
        lambda ix: _try_mine_c_handover(ix[1], handovers=ho_cycle[ix[0] % 3], out_dir=out_dir),
        max_workers=max_workers, target_success=6, label="Track4-C",
    )

    all_items = [*py_res, *js_res, *go_res, *rb_res, *c_res]
    dedup: list[tuple] = []
    seen_out: set[str] = set()
    for it in all_items:
        nu = normalize_repo_url(it[1]["oss_repo"])
        if nu in seen_out or nu in used_repo_urls:
            continue
        seen_out.add(nu)
        used_repo_urls.add(nu)
        dedup.append(it)
        if len(dedup) >= target_total:
            break

    by_lang: dict[str, list[tuple]] = {}
    for it in dedup:
        by_lang.setdefault(it[1]["language"], []).append(it)
    train: list[tuple] = []
    dev: list[tuple] = []
    for lang, grp in sorted(by_lang.items()):
        n_dev = max(1, round(len(grp) * dev_ratio)) if grp else 0
        for idx, it in enumerate(grp):
            sp = "dev" if idx < n_dev else "train"
            it[1]["split"] = sp
            (dev if sp == "dev" else train).append(it)

    print(f"[Track 4] Ready: {len(train)} train + {len(dev)} dev = {len(train)+len(dev)} tasks "
          f"({ {k: len(v) for k, v in by_lang.items()} })", flush=True)
    return train, dev
