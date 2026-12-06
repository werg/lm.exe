"""Track C: Large Multi-Stage Architectural Migrations & Cross-Language Codebase Synthesis (11 Train + 3 Dev).

Directly addresses the Stage 6+ scaling roadmap with genuinely large multi-file stateful real-OSS repos
(10–42 real source files per repo!) across BOTH ``transpile`` AND ``pseudo`` (``lm.pseudo/1``):

  - Track C1 (6 train + 2 dev): Large Multi-File Stateful ``transpile`` (10–42 source files/repo)
      Real permissive OSS repositories (Python->JS, Go->Python, Python->stdlib SQLite Python) with
      real stateful filesystem / SQLite / CLI pipelines verified via Bubblewrap ``world_sha256`` and
      ``sqlite_databases`` semantic digests!
  - Track C2 (5 train + 1 dev): Large Multi-File Stateful ``pseudo`` (12–25 real CommonJS modules/repo!)
      Real permissive OSS multi-module CommonJS libraries compiled into positional ``lm.pseudo/1``
      ``.ir.json`` packages with real stateful filesystem I/O (``fs.readFileSync`` / ``fs.writeFileSync``),
      verified 100% natively in Bubblewrap ``pseudo_apply`` against untouched Node!

Every teacher trajectory stages ``scratch://plan.json`` + ``scratch.mem``, compacts across multi-stage
phases via ``context.handover``, uses batched ``repo.read`` and ``repo.edit`` (including ``copy_from``
and ``json_content``), and stays well within ``max_ctx = 65536`` per window!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import (
    CACHE_DIR,
    chunk_edit_ops,
    compile_js_to_pseudo,
    ensure_oss_repo,
    find_license_text,
    observe_cli_case,
    pseudo_execute,
    restore_module,
    write_workspace_tar_gz,
)

TRACK_NAME = "multistage_arch_migration_large_stateful"


def _collect_repo_files(repo_dir: Path, subdir: str, ext: str, *, max_files: int = 45) -> dict[str, str]:
    root = repo_dir / subdir if subdir != "." else repo_dir
    out: dict[str, str] = {}
    for p in sorted(root.rglob(f"*{ext}")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_dir).as_posix()
        parts = rel.split("/")
        if any(x in parts for x in ("test", "tests", "docs", "doc", "cmd", "internal", "_example", "examples", "bench", "benchmarks")):
            continue
        if p.name.endswith("_test.go") or p.name in ("setup.py", "conftest.py"):
            continue
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
        if len(out) >= max_files:
            break
    return out


# ---------------------------------------------------------------------------
# Track C1 Builder: Large Multi-File Stateful Cross-Language Transpile
# ---------------------------------------------------------------------------


def _build_c1_transpile_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    engine_family: str,
    source_language: str,
    provenance: list[dict[str, str]],
    license_text: str,
    src_files: dict[str, str],
    spec_md: str,
    target_contract: dict[str, Any],
    gold_files: dict[str, str],
    neg_files: dict[str, str],
    public_inputs: list[dict[str, Any]],
    private_inputs: list[dict[str, Any]],
    plan_doc: dict[str, Any],
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    assert len(src_files) >= 10, f"{task_id}: Track C1 requires >=10 real OSS source files, got {len(src_files)}"

    full_gold = {**gold_files, "LICENSE": license_text}
    public_cases = [
        observe_cli_case(
            full_gold,
            target_contract,
            argv=inp.get("argv"),
            stdin_bytes=inp.get("stdin_bytes", b""),
            files=inp.get("files"),
            sqlite_databases=inp.get("sqlite_databases"),
        )
        for inp in public_inputs
    ]
    private_cases = [
        observe_cli_case(
            full_gold,
            target_contract,
            argv=inp.get("argv"),
            stdin_bytes=inp.get("stdin_bytes", b""),
            files=inp.get("files"),
            sqlite_databases=inp.get("sqlite_databases"),
        )
        for inp in private_inputs
    ]

    ws_src: dict[str, bytes | str] = {**src_files, "SPEC.md": spec_md, "LICENSE": license_text}
    tar_rel = write_workspace_tar_gz(task_id, ws_src, out_dir=out_dir)

    lang = target_contract["language"]
    entry = target_contract["entry"]
    target_edit_files = sorted([*gold_files.keys(), "LICENSE"])

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "subtrack": f"C1_large_stateful_transpile_{source_language}_to_{lang}",
        "operator": "transpile",
        "engine_family": engine_family,
        "lineage": lineage,
        "source_language": source_language,
        "language": lang,
        "source_module_count": len(src_files),
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "prompt": (
            f"Multi-Stage Stateful Architectural Migration ({source_language} -> {lang}) for `{lineage}` "
            f"({len(src_files)} real-OSS source files in `src://`).\n"
            f"Inspect the architecture via `repo.atlas` and batched `repo.read` (including `src://SPEC.md`), "
            f"stage your dependency-ordered migration blueprint in `scratch://plan.json` + `scratch.mem`, "
            f"compact via `context.handover`, and synthesize the modular stateful {lang} CLI package in `dst://` "
            f"(entry `dst://{entry}`, plus `copy_from` `src://LICENSE` -> `dst://LICENSE`). All filesystem / "
            f"SQLite side effects and JSON outputs are verified in Bubblewrap."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    # Select 4 representative real OSS source files to batch-read alongside SPEC.md
    sample_srcs = sorted(src_files.keys())[:4]
    read_reqs = [{"path": "src://SPEC.md", "mode": "file", "maxBytes": 3500}] + [
        {"path": f"src://{s}", "mode": "range", "start_line": 1, "end_line": 55, "maxBytes": 1600}
        for s in sample_srcs
    ]

    all_edits = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]
    for k, v in sorted(gold_files.items()):
        if k.endswith(".json"):
            all_edits.append({"file": f"dst://{k}", "json_content": json.loads(v)})
        else:
            all_edits.append({"file": f"dst://{k}", "content": v})
    edit_batches = chunk_edit_ops(all_edits, max_batch_bytes=16000, max_items=4)

    # Split edit batches across Phase 1 (core) and Phase 2 (pipeline + entry) with handover!
    split_at = max(1, len(edit_batches) // 2)
    phase1_batches = edit_batches[:split_at]
    phase2_batches = edit_batches[split_at:]

    plan: list[dict[str, Any]] = [
        {
            "tool": "repo.atlas",
            "args": {"tree": "src"},
            "thinking": f"Map the {len(src_files)}-file `{lineage}` source dependency graph via `repo.atlas` before reading modules.",
        },
        {
            "tool": "repo.read",
            "args": {"requests": read_reqs},
            "thinking": "Batch-read `src://SPEC.md` and representative core source modules in parallel.",
        },
        {
            "tool": "repo.edit",
            "args": {"edits": [{"file": "scratch://plan.json", "json_content": plan_doc}]},
            "thinking": "Stage the multi-phase architectural migration blueprint and stateful I/O contract in `scratch://plan.json`.",
        },
        {
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "arch_plan", "value": {"file": "scratch://plan.json", "src_modules": len(src_files), "dst_files": sorted(gold_files.keys())}},
                    {"op": "set", "key": "phase", "value": 1},
                ]
            },
            "thinking": "Record migration progress pointers in `scratch.mem` so they persist across handover.",
        },
    ]

    for bi, batch in enumerate(phase1_batches, 1):
        plan.append({
            "tool": "repo.edit",
            "args": {"edits": batch},
            "thinking": f"Phase 1 migration batch {bi}/{len(phase1_batches)}: write {', '.join(e['file'] for e in batch)}.",
        })

    plan.extend([
        {
            "tool": "context.handover",
            "args": {
                "state": (
                    f"Phase 1 complete for {lineage} ({len(src_files)} src files -> {lang}): staged scratch://plan.json "
                    f"and wrote {sum(len(b) for b in phase1_batches)} dst:// files. Next: reload scratch://plan.json, "
                    f"finish remaining {sum(len(b) for b in phase2_batches)} dst:// modules, run repo.run_test, and submit."
                )
            },
            "thinking": "Compact Phase 1 via `context.handover`; `scratch://plan.json` and written `dst://` modules persist.",
        },
        {
            "tool": "repo.read",
            "args": {"path": "scratch://plan.json", "mode": "range", "start_line": 1, "end_line": 60},
            "thinking": "Post-handover: read `scratch://plan.json` to resume Phase 2 with exact module contracts.",
        },
        {
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "keys"}, {"op": "patch", "key": "arch_plan", "updates": {"phase": 2}}]},
            "thinking": "Update persisted `scratch.mem` state to Phase 2.",
        },
    ])

    for bi, batch in enumerate(phase2_batches, 1):
        plan.append({
            "tool": "repo.edit",
            "args": {"edits": batch},
            "thinking": f"Phase 2 migration batch {bi}/{len(phase2_batches)}: write {', '.join(e['file'] for e in batch)}.",
        })

    plan.extend([
        {
            "tool": "repo.run_test",
            "args": {},
            "thinking": "Run Bubblewrap public verification (checking stdout JSON and final filesystem/SQLite world state).",
        },
        {
            "submit": f"Completed multi-stage stateful {source_language}->{lang} migration for `{lineage}` ({len(src_files)} source files) at `dst://{entry}`.",
            "thinking": "All public tests and stateful world checks passed; submit cleanly.",
        },
    ])

    neg_edits = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]
    for k, v in sorted(neg_files.items()):
        neg_edits.append({"file": f"dst://{k}", "content": v})
    neg_plan = [
        {"tool": "repo.edit", "args": {"edits": neg_edits}},
        {"submit": "Submit broken migration negative control."},
    ]
    return row, plan, neg_plan


# ---------------------------------------------------------------------------
# Track C2 Builder: Large Multi-File Stateful `pseudo` (`lm.pseudo/1`, 12–25 modules!)
# ---------------------------------------------------------------------------


def _build_c2_pseudo_task(
    *,
    task_id: str,
    split: str,
    lineage: str,
    provenance: list[dict[str, str]],
    license_text: str,
    entry: str,
    js_files: dict[str, str],
    public_fixtures: list[dict[str, Any]],
    private_fixtures: list[dict[str, Any]],
    prompt_desc: str,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    assert len(js_files) >= 12, f"{task_id}: Track C2 requires >=12 real CommonJS modules, got {len(js_files)}"
    ir_docs = compile_js_to_pseudo(js_files)
    restored = {k: restore_module(v) for k, v in ir_docs.items()}

    def _observe(fixtures: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cases = []
        for fix in fixtures:
            nat, _ = pseudo_execute("native", js_files, entry, fix)
            pse, _ = pseudo_execute("pseudo", restored, entry, fix)
            if nat != pse:
                raise RuntimeError(f"{task_id}: native vs lm.pseudo/1 mismatch!\n  nat={nat}\n  pse={pse}")
            if any("error" in c for c in nat.get("calls", [])):
                raise RuntimeError(f"{task_id}: fixture call raised error: {nat}")
            cases.append({"fixture": fix, "observable": nat})
        return cases

    public_cases = _observe(public_fixtures)
    private_cases = _observe(private_fixtures)

    ws_src: dict[str, bytes | str] = {**js_files, "LICENSE": license_text}
    tar_rel = write_workspace_tar_gz(task_id, ws_src, out_dir=out_dir)
    ir_entry = f"{entry}.ir.json"
    target_edit_files = sorted([f"{k}.ir.json" for k in js_files] + ["LICENSE"])

    row = {
        "id": task_id,
        "task_id": task_id,
        "split": split,
        "track": TRACK_NAME,
        "subtrack": "C2_large_stateful_pseudo_ir",
        "operator": "pseudo",
        "engine_family": "pseudo-large-stateful-multimodule",
        "lineage": lineage,
        "source_language": "javascript",
        "language": "lm.pseudo/1",
        "source_entry": entry,
        "source_module_count": len(js_files),
        "oss_repo": provenance[0]["repo"],
        "oss_commit": provenance[0]["revision"],
        "oss_license": provenance[0]["license"],
        "provenance": provenance,
        "prompt": (
            f"{prompt_desc}\n"
            f"This real-OSS CommonJS package contains {len(js_files)} modules with stateful filesystem I/O. "
            f"Use `repo.atlas` + batched `repo.read`, stage a dependency-ordered compilation plan in "
            f"`scratch://plan.json` + `scratch.mem`, compact across compilation waves with `context.handover`, "
            f"and compile every `.js` module into positional `lm.pseudo/1` IR (`dst://<module>.ir.json`) via "
            f"`json_content` plus `copy_from` `src://LICENSE` -> `dst://LICENSE`."
        ),
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "target_edit_files": target_edit_files,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": {
                "language": "lm.pseudo/1",
                "entry": ir_entry,
                "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]},
            },
            "public_cases": public_cases,
            "private_cases": private_cases,
        },
    }

    # Group IR edits into bounded waves (<= 48 KB IR per handover window so every window stays way under max_ctx=65536!)
    mod_names = sorted(js_files.keys())
    waves: list[list[dict[str, Any]]] = []
    cur_wave: list[dict[str, Any]] = []
    cur_wave_bytes = 0
    for m in mod_names:
        op = {"file": f"dst://{m}.ir.json", "json_content": ir_docs[m]}
        sz = len(json.dumps(op, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        if cur_wave and cur_wave_bytes + sz > 46000:
            waves.append(cur_wave)
            cur_wave = []
            cur_wave_bytes = 0
        cur_wave.append(op)
        cur_wave_bytes += sz
    if cur_wave:
        waves.append(cur_wave)
    # Include copy_from LICENSE in the first wave
    waves[0] = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}, *waves[0]]

    plan_doc = {
        "lineage": lineage,
        "entry": ir_entry,
        "module_count": len(js_files),
        "waves": [[e["file"] for e in w] for w in waves],
        "modules": mod_names,
    }

    sample_reads = [
        {"path": f"src://{m}", "mode": "range", "start_line": 1, "end_line": 45, "maxBytes": 1400}
        for m in [entry, *[x for x in mod_names if x != entry][:4]]
    ]

    teacher_plan: list[dict[str, Any]] = [
        {
            "tool": "repo.atlas",
            "args": {"tree": "src"},
            "thinking": f"Map the {len(js_files)}-module CommonJS package dependency graph via `repo.atlas`.",
        },
        {
            "tool": "repo.read",
            "args": {"requests": sample_reads},
            "thinking": "Batch-read entry and core modules to verify CommonJS exports and stateful `fs` I/O.",
        },
        {
            "tool": "repo.edit",
            "args": {"edits": [{"file": "scratch://plan.json", "json_content": plan_doc}]},
            "thinking": f"Stage the {len(waves)}-wave `lm.pseudo/1` compilation schedule in `scratch://plan.json`.",
        },
        {
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "compile_plan", "value": {"entry": ir_entry, "modules": len(js_files), "waves": len(waves)}},
                    {"op": "set", "key": "completed_waves", "value": 0},
                ]
            },
            "thinking": "Track compilation wave progress in `scratch.mem` across `context.handover` resets.",
        },
    ]

    for wi, wave_ops in enumerate(waves, 1):
        # Handover BEFORE each wave so every single window stays lean (<25k tokens!)
        teacher_plan.append({
            "tool": "context.handover",
            "args": {
                "state": (
                    f"{lineage}: ready for lm.pseudo/1 compilation wave {wi}/{len(waves)} "
                    f"({len(wave_ops)} files; full DAG in scratch://plan.json). "
                    f"Next: read scratch://plan.json, emit wave {wi} via json_content."
                )
            },
            "thinking": f"Compact context via `context.handover` before compilation wave {wi}/{len(waves)}.",
        })
        teacher_plan.append({
            "tool": "repo.read",
            "args": {"path": "scratch://plan.json", "mode": "range", "start_line": 1, "end_line": 60},
            "thinking": f"Post-handover wave {wi}/{len(waves)}: reload `scratch://plan.json` module schedule.",
        })
        if wi == 1:
            teacher_plan.append({
                "tool": "scratch.mem",
                "args": {"ops": [{"op": "keys"}, {"op": "get", "key": "compile_plan"}]},
                "thinking": "Verify persisted `scratch.mem` metadata after handover.",
            })
        batches = chunk_edit_ops(wave_ops, max_batch_bytes=16000, max_items=5)
        for bi, batch in enumerate(batches, 1):
            teacher_plan.append({
                "tool": "repo.edit",
                "args": {"edits": batch},
                "thinking": f"Wave {wi}/{len(waves)} batch {bi}/{len(batches)}: write {', '.join(e['file'] for e in batch)} via `json_content`.",
            })

    teacher_plan.extend([
        {
            "tool": "repo.run_test",
            "args": {},
            "thinking": f"Verify all {len(js_files)} compiled `lm.pseudo/1` modules and stateful filesystem world outputs via `repo.run_test`.",
        },
        {
            "submit": f"Compiled all {len(js_files)} real-OSS CommonJS modules of `{lineage}` into verified positional `lm.pseudo/1` IR.",
            "thinking": "Public `pseudo_apply` verification passed across all modules; submit cleanly.",
        },
    ])

    # Negative control: corrupt the entry .ir.json module body
    corrupted_entry = {"format": "lm.pseudo/1", "notation": "positional", "body": []}
    neg_edits = [{"file": "dst://LICENSE", "copy_from": "src://LICENSE"}]
    for m in mod_names:
        neg_edits.append({"file": f"dst://{m}.ir.json", "json_content": corrupted_entry if m == entry else ir_docs[m]})
    neg_batches = chunk_edit_ops(neg_edits, max_batch_bytes=32000, max_items=10)
    neg_plan = [{"tool": "repo.edit", "args": {"edits": b}} for b in neg_batches]
    neg_plan.append({"submit": "Submit corrupted entry IR negative control."})

    return row, teacher_plan, neg_plan


# ---------------------------------------------------------------------------
# Build All 14 Track C Tasks (11 Train + 3 Strictly Disjoint Dev)
# ---------------------------------------------------------------------------


def build_track_c_tasks(*, out_dir: Path | None = None) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # =========================================================================
    # TRACK C1 (6 Train + 2 Dev): Large 10–42 File Stateful Transpile
    # =========================================================================

    # C1-1 (TRAIN): msiemens/tinydb (MIT, 10 Python modules) -> Node.js stateful JSON DB CLI
    d, prov = ensure_oss_repo("tinydb", "https://github.com/msiemens/tinydb.git")
    src_files = _collect_repo_files(d, "tinydb", ".py")
    tdb_storage_js = (
        "'use strict';\nconst fs = require('fs');\n"
        "class JSONStorage {\n"
        "  constructor(path) { this.path = path; }\n"
        "  read() { if (!fs.existsSync(this.path)) return {}; const s = fs.readFileSync(this.path, 'utf8').trim(); return s ? JSON.parse(s) : {}; }\n"
        "  write(data) { fs.writeFileSync(this.path, JSON.stringify(data, null, 2) + '\\n', 'utf8'); }\n"
        "}\nmodule.exports = { JSONStorage };\n"
    )
    tdb_table_js = (
        "'use strict';\n"
        "function matchQuery(doc, q) {\n"
        "  if (!q) return true;\n"
        "  for (const [k, cond] of Object.entries(q)) {\n"
        "    const v = doc[k];\n"
        "    if (cond && typeof cond === 'object' && !Array.isArray(cond)) {\n"
        "      if ('$gt' in cond && !(v > cond.$gt)) return false;\n"
        "      if ('$gte' in cond && !(v >= cond.$gte)) return false;\n"
        "      if ('$lt' in cond && !(v < cond.$lt)) return false;\n"
        "      if ('$in' in cond && !cond.$in.includes(v)) return false;\n"
        "    } else if (v !== cond) return false;\n"
        "  }\n"
        "  return true;\n"
        "}\n"
        "class Table {\n"
        "  constructor(storage, name) { this.storage = storage; this.name = name; }\n"
        "  _readTable() { const all = this.storage.read(); return all[this.name] || {}; }\n"
        "  _writeTable(tbl) { const all = this.storage.read(); all[this.name] = tbl; this.storage.write(all); }\n"
        "  insert(doc) {\n"
        "    const tbl = this._readTable();\n"
        "    const nextId = Object.keys(tbl).reduce((m, k) => Math.max(m, Number(k)), 0) + 1;\n"
        "    tbl[String(nextId)] = { ...doc }; this._writeTable(tbl); return nextId;\n"
        "  }\n"
        "  search(q) {\n"
        "    const tbl = this._readTable();\n"
        "    return Object.keys(tbl).sort((a, b) => Number(a) - Number(b)).filter(id => matchQuery(tbl[id], q)).map(id => ({ doc_id: Number(id), ...tbl[id] }));\n"
        "  }\n"
        "  update(fields, q) {\n"
        "    const tbl = this._readTable(); const ids = [];\n"
        "    for (const id of Object.keys(tbl).sort((a, b) => Number(a) - Number(b))) {\n"
        "      if (matchQuery(tbl[id], q)) { tbl[id] = { ...tbl[id], ...fields }; ids.push(Number(id)); }\n"
        "    }\n"
        "    this._writeTable(tbl); return ids;\n"
        "  }\n"
        "  remove(q) {\n"
        "    const tbl = this._readTable(); const ids = [];\n"
        "    for (const id of Object.keys(tbl).sort((a, b) => Number(a) - Number(b))) {\n"
        "      if (matchQuery(tbl[id], q)) { delete tbl[id]; ids.push(Number(id)); }\n"
        "    }\n"
        "    this._writeTable(tbl); return ids;\n"
        "  }\n"
        "}\nmodule.exports = { Table, matchQuery };\n"
    )
    tdb_cli_js = (
        "'use strict';\nconst fs = require('fs');\n"
        "const { JSONStorage } = require('./storage.js');\n"
        "const { Table } = require('./table.js');\n"
        "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const storage = new JSONStorage(req.db_path);\n"
        "const results = [];\n"
        "for (const op of req.ops) {\n"
        "  const tbl = new Table(storage, op.table || '_default');\n"
        "  if (op.op === 'insert') results.push(tbl.insert(op.doc));\n"
        "  else if (op.op === 'search') results.push(tbl.search(op.where));\n"
        "  else if (op.op === 'update') results.push(tbl.update(op.fields, op.where));\n"
        "  else if (op.op === 'remove') results.push(tbl.remove(op.where));\n"
        "}\n"
        "process.stdout.write(JSON.stringify({ results }) + '\\n');\n"
    )
    train.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_tinydb_py2js",
        split="train",
        lineage="msiemens/tinydb-stateful-py2js",
        engine_family="arch-transpile-py2js-fs",
        source_language="python",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# TinyDB Stateful JSON Storage CLI Contract (Node.js)\n"
            "Read JSON request `{db_path, ops}` from stdin, execute TinyDB-style table ops (`insert`, `search`, `update`, `remove`) "
            "with integer auto-increment `doc_id`s persisted to `db_path` (formatted `JSON.stringify(data, null, 2) + '\\n'`), "
            "supporting `$gt`, `$gte`, `$lt`, `$in` predicates, and output `{\"results\": [...]}`.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"storage.js": tdb_storage_js, "table.js": tdb_table_js, "cli.js": tdb_cli_js},
        neg_files={"storage.js": tdb_storage_js, "table.js": tdb_table_js.replace("delete tbl[id];", ""), "cli.js": tdb_cli_js},
        public_inputs=[{
            "stdin_bytes": json.dumps({
                "db_path": "store.json",
                "ops": [
                    {"op": "insert", "table": "users", "doc": {"name": "ada", "age": 36}},
                    {"op": "insert", "table": "users", "doc": {"name": "lin", "age": 24}},
                    {"op": "search", "table": "users", "where": {"age": {"$gt": 30}}},
                ],
            }).encode(),
        }],
        private_inputs=[{
            "files": {"store.json": json.dumps({"users": {"1": {"name": "ada", "age": 36, "role": "eng"}, "2": {"name": "bob", "age": 22, "role": "ops"}}}).encode()},
            "stdin_bytes": json.dumps({
                "db_path": "store.json",
                "ops": [
                    {"op": "insert", "table": "users", "doc": {"name": "cy", "age": 29, "role": "eng"}},
                    {"op": "update", "table": "users", "fields": {"active": True}, "where": {"role": {"$in": ["eng"]}}},
                    {"op": "remove", "table": "users", "where": {"age": {"$lt": 25}}},
                    {"op": "search", "table": "users", "where": {"active": True}},
                ],
            }).encode(),
        }],
        plan_doc={"source": "tinydb (10 py files)", "target": "Node.js", "modules": ["storage.js", "table.js", "cli.js"], "stateful": "world_sha256:store.json"},
        out_dir=out_dir,
    ))

    # C1-2 (TRAIN): marshmallow-code/marshmallow (MIT, 14 Python modules) -> Node.js stateful schema-validation & JSONL ETL pipeline
    d, prov = ensure_oss_repo("marshmallow", "https://github.com/marshmallow-code/marshmallow.git")
    src_files = _collect_repo_files(d, "src/marshmallow", ".py")
    mm_fields_js = (
        "'use strict';\n"
        "function validateField(name, spec, raw, hasKey) {\n"
        "  if (!hasKey || raw === undefined) {\n"
        "    if (spec.required) return { err: 'Missing data for required field.' };\n"
        "    if ('load_default' in spec) return { ok: true, val: spec.load_default };\n"
        "    return { ok: true, omit: true };\n"
        "  }\n"
        "  if (raw === null) return spec.allow_none ? { ok: true, val: null } : { err: 'Field may not be null.' };\n"
        "  const t = spec.type;\n"
        "  let val = raw;\n"
        "  if (t === 'int') {\n"
        "    if (typeof raw === 'boolean' || !Number.isInteger(Number(raw)) || String(raw).trim() === '') return { err: 'Not a valid integer.' };\n"
        "    val = Number(raw);\n"
        "  } else if (t === 'float') {\n"
        "    if (typeof raw === 'boolean' || Number.isNaN(Number(raw))) return { err: 'Not a valid number.' };\n"
        "    val = Number(raw);\n"
        "  } else if (t === 'str') {\n"
        "    if (typeof raw !== 'string') return { err: 'Not a valid string.' };\n"
        "  } else if (t === 'bool') {\n"
        "    if (typeof raw !== 'boolean') return { err: 'Not a valid boolean.' };\n"
        "  }\n"
        "  if (spec.min !== undefined && val < spec.min) return { err: `Must be >= ${spec.min}.` };\n"
        "  if (spec.max !== undefined && val > spec.max) return { err: `Must be <= ${spec.max}.` };\n"
        "  if (spec.one_of && !spec.one_of.includes(val)) return { err: `Must be one of: ${spec.one_of.join(', ')}.` };\n"
        "  return { ok: true, val };\n"
        "}\nmodule.exports = { validateField };\n"
    )
    mm_schema_js = (
        "'use strict';\nconst { validateField } = require('./fields.js');\n"
        "class Schema {\n"
        "  constructor(fields, unknown = 'RAISE') { this.fields = fields; this.unknown = unknown; }\n"
        "  load(obj) {\n"
        "    const out = {}, errors = {};\n"
        "    for (const [k, spec] of Object.entries(this.fields)) {\n"
        "      const srcKey = spec.data_key || k;\n"
        "      const r = validateField(k, spec, obj[srcKey], Object.prototype.hasOwnProperty.call(obj, srcKey));\n"
        "      if (r.err) errors[k] = [r.err];\n"
        "      else if (!r.omit) out[k] = r.val;\n"
        "    }\n"
        "    const known = new Set(Object.entries(this.fields).map(([k, s]) => s.data_key || k));\n"
        "    for (const k of Object.keys(obj)) {\n"
        "      if (!known.has(k)) {\n"
        "        if (this.unknown === 'RAISE') errors[k] = ['Unknown field.'];\n"
        "        else if (this.unknown === 'INCLUDE') out[k] = obj[k];\n"
        "      }\n"
        "    }\n"
        "    return Object.keys(errors).length ? { ok: false, errors } : { ok: true, data: out };\n"
        "  }\n"
        "}\nmodule.exports = { Schema };\n"
    )
    mm_cli_js = (
        "'use strict';\nconst fs = require('fs');\nconst { Schema } = require('./schema.js');\n"
        "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const schemaDef = JSON.parse(fs.readFileSync(req.schema_path, 'utf8'));\n"
        "const schema = new Schema(schemaDef.fields, schemaDef.unknown || 'RAISE');\n"
        "const lines = fs.readFileSync(req.input_jsonl, 'utf8').split(/\\r?\\n/).filter(Boolean);\n"
        "const valid = [], rejected = [];\n"
        "lines.forEach((ln, idx) => {\n"
        "  const res = schema.load(JSON.parse(ln));\n"
        "  if (res.ok) valid.push(res.data);\n"
        "  else rejected.push({ row: idx, errors: res.errors });\n"
        "});\n"
        "fs.writeFileSync(req.valid_out, valid.map(r => JSON.stringify(r)).join('\\n') + (valid.length ? '\\n' : ''), 'utf8');\n"
        "fs.writeFileSync(req.errors_out, JSON.stringify(rejected, null, 2) + '\\n', 'utf8');\n"
        "process.stdout.write(JSON.stringify({ valid_count: valid.length, error_count: rejected.length }) + '\\n');\n"
    )
    mm_schema_json = json.dumps({
        "unknown": "EXCLUDE",
        "fields": {
            "id": {"type": "int", "required": True, "min": 1},
            "email": {"type": "str", "required": True, "data_key": "user_email"},
            "role": {"type": "str", "one_of": ["admin", "user", "guest"], "load_default": "user"},
            "score": {"type": "float", "allow_none": True, "max": 100.0},
        },
    })
    train.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_marshmallow_py2js",
        split="train",
        lineage="marshmallow-code/marshmallow-etl-py2js",
        engine_family="arch-transpile-py2js-fs",
        source_language="python",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# Marshmallow Schema ETL Pipeline Contract (Node.js)\n"
            "Load schema JSON (`fields`, `unknown`: RAISE|EXCLUDE|INCLUDE, field keys `type`, `required`, `load_default`, `allow_none`, "
            "`data_key`, `min`, `max`, `one_of`), stream JSONL records from `input_jsonl`, write validated records to `valid_out` "
            "and structured error report to `errors_out`, printing `{valid_count, error_count}`.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"fields.js": mm_fields_js, "schema.js": mm_schema_js, "cli.js": mm_cli_js},
        neg_files={"fields.js": mm_fields_js.replace("if (spec.one_of && !spec.one_of.includes(val))", "if (false)"), "schema.js": mm_schema_js, "cli.js": mm_cli_js},
        public_inputs=[{
            "files": {
                "schema.json": mm_schema_json.encode(),
                "in.jsonl": b'{"id":"10","user_email":"a@x.io","score":91.5,"extra":"drop"}\n{"id":0,"user_email":"b@x.io"}\n',
            },
            "stdin_bytes": json.dumps({"schema_path": "schema.json", "input_jsonl": "in.jsonl", "valid_out": "valid.jsonl", "errors_out": "errors.json"}).encode(),
        }],
        private_inputs=[{
            "files": {
                "schema.json": mm_schema_json.encode(),
                "in.jsonl": b'{"id":5,"user_email":"ok@x.io","role":"admin","score":null}\n{"id":6,"user_email":"bad@x.io","role":"root","score":50}\n{"id":7,"score":105}\n',
            },
            "stdin_bytes": json.dumps({"schema_path": "schema.json", "input_jsonl": "in.jsonl", "valid_out": "valid.jsonl", "errors_out": "errors.json"}).encode(),
        }],
        plan_doc={"source": "marshmallow (14 py files)", "target": "Node.js", "modules": ["fields.js", "schema.js", "cli.js"], "stateful": "valid.jsonl+errors.json"},
        out_dir=out_dir,
    ))

    # C1-3 (TRAIN): andialbrecht/sqlparse (BSD-3, 21 Python modules) -> Node.js SQL migration splitter/formatter + FS manifest
    d, prov = ensure_oss_repo("sqlparse", "https://github.com/andialbrecht/sqlparse.git")
    src_files = _collect_repo_files(d, "sqlparse", ".py")
    sp_lexer_js = (
        "'use strict';\n"
        "const KEYWORDS = new Set(['select','from','where','insert','into','values','update','set','delete','create','table','index','on','join','left','inner','order','by','group','having','limit','and','or','not','null','primary','key','integer','text','begin','commit','drop','alter','add','column','as','values']);\n"
        "function splitStatements(sql) {\n"
        "  const stmts = []; let cur = ''; let inS = false, inD = false, inLineC = false, inBlkC = false;\n"
        "  for (let i = 0; i < sql.length; i++) {\n"
        "    const ch = sql[i], nx = sql[i + 1] || '';\n"
        "    if (inLineC) { if (ch === '\\n') { inLineC = false; cur += ' '; } continue; }\n"
        "    if (inBlkC) { if (ch === '*' && nx === '/') { inBlkC = false; i++; cur += ' '; } continue; }\n"
        "    if (inS) { cur += ch; if (ch === \"'\" && nx === \"'\") { cur += nx; i++; } else if (ch === \"'\") inS = false; continue; }\n"
        "    if (inD) { cur += ch; if (ch === '\"') inD = false; continue; }\n"
        "    if (ch === '-' && nx === '-') { inLineC = true; i++; continue; }\n"
        "    if (ch === '/' && nx === '*') { inBlkC = true; i++; continue; }\n"
        "    if (ch === \"'\") { inS = true; cur += ch; continue; }\n"
        "    if (ch === '\"') { inD = true; cur += ch; continue; }\n"
        "    if (ch === ';') { const t = cur.trim(); if (t) stmts.push(t); cur = ''; continue; }\n"
        "    cur += ch;\n"
        "  }\n"
        "  const tail = cur.trim(); if (tail) stmts.push(tail);\n"
        "  return stmts;\n"
        "}\n"
        "function formatStatement(stmt) {\n"
        "  let out = '', i = 0;\n"
        "  while (i < stmt.length) {\n"
        "    const ch = stmt[i];\n"
        "    if (ch === \"'\" || ch === '\"') {\n"
        "      const q = ch; let j = i + 1;\n"
        "      while (j < stmt.length) { if (stmt[j] === q && stmt[j + 1] === q) { j += 2; continue; } if (stmt[j] === q) { j++; break; } j++; }\n"
        "      out += stmt.slice(i, j); i = j; continue;\n"
        "    }\n"
        "    if (/[A-Za-z_]/.test(ch)) {\n"
        "      let j = i + 1; while (j < stmt.length && /[A-Za-z0-9_]/.test(stmt[j])) j++;\n"
        "      const word = stmt.slice(i, j);\n"
        "      out += KEYWORDS.has(word.toLowerCase()) ? word.toUpperCase() : word;\n"
        "      i = j; continue;\n"
        "    }\n"
        "    if (/\\s/.test(ch)) { out += ' '; while (i < stmt.length && /\\s/.test(stmt[i])) i++; continue; }\n"
        "    out += ch; i++;\n"
        "  }\n"
        "  return out.trim();\n"
        "}\nmodule.exports = { splitStatements, formatStatement };\n"
    )
    sp_cli_js = (
        "'use strict';\nconst fs = require('fs');\n"
        "const { splitStatements, formatStatement } = require('./lexer.js');\n"
        "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const raw = fs.readFileSync(req.in_sql, 'utf8');\n"
        "const formatted = splitStatements(raw).map(formatStatement);\n"
        "const kinds = formatted.map(s => s.split(/\\s+/, 1)[0]);\n"
        "fs.writeFileSync(req.out_sql, formatted.map(s => s + ';').join('\\n') + '\\n', 'utf8');\n"
        "fs.writeFileSync(req.manifest_out, JSON.stringify({ count: formatted.length, kinds, statements: formatted }, null, 2) + '\\n', 'utf8');\n"
        "process.stdout.write(JSON.stringify({ count: formatted.length, kinds }) + '\\n');\n"
    )
    train.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_sqlparse_py2js",
        split="train",
        lineage="andialbrecht/sqlparse-migration-py2js",
        engine_family="arch-transpile-py2js-fs",
        source_language="python",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# sqlparse Migration Splitter & Formatter CLI (Node.js)\n"
            "Read SQL migration script `in_sql`, split statements on `;` outside quotes/comments (`--`, `/* ... */`), "
            "strip comments, uppercase SQL keywords while preserving string literals verbatim (including `''` escapes and `;` inside strings), "
            "write normalized SQL to `out_sql` and JSON manifest to `manifest_out`, printing `{count, kinds}`.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"lexer.js": sp_lexer_js, "cli.js": sp_cli_js},
        neg_files={"lexer.js": sp_lexer_js.replace("if (inS) {", "if (false) {"), "cli.js": sp_cli_js},
        public_inputs=[{
            "files": {"m1.sql": b"-- init\ncreate table users (id integer primary key, name text);\ninsert into users values (1, 'ada');\n"},
            "stdin_bytes": json.dumps({"in_sql": "m1.sql", "out_sql": "norm.sql", "manifest_out": "plan.json"}).encode(),
        }],
        private_inputs=[{
            "files": {"m2.sql": b"/* multi; comment */\ninsert into logs values (1, 'a;b;select ''from''');\n-- trailing; comment\nselect id, name from logs where name = 'select;where';\n"},
            "stdin_bytes": json.dumps({"in_sql": "m2.sql", "out_sql": "norm.sql", "manifest_out": "plan.json"}).encode(),
        }],
        plan_doc={"source": "sqlparse (21 py files)", "target": "Node.js", "modules": ["lexer.js", "cli.js"], "stateful": "norm.sql+plan.json"},
        out_dir=out_dir,
    ))

    # C1-4 (TRAIN): pytest-dev/pluggy (MIT, 13 Python modules) -> Node.js plugin hookspec/hookimpl lifecycle & audit-log CLI
    d, prov = ensure_oss_repo("pytest-pluggy", "https://github.com/pytest-dev/pluggy.git")
    src_files = _collect_repo_files(d, "src/pluggy", ".py")
    pg_mgr_js = (
        "'use strict';\n"
        "class PluginManager {\n"
        "  constructor(project) { this.project = project; this.hooks = Object.create(null); this.trace = []; }\n"
        "  addSpec(name, opts = {}) { this.hooks[name] = { firstresult: !!opts.firstresult, impls: [] }; }\n"
        "  register(plugin) {\n"
        "    for (const h of plugin.impls || []) {\n"
        "      if (!this.hooks[h.hook]) this.addSpec(h.hook, {});\n"
        "      this.hooks[h.hook].impls.push({ plugin: plugin.name, ...h });\n"
        "    }\n"
        "  }\n"
        "  _ordered(impls) {\n"
        "    const last = [], mid = [], first = [];\n"
        "    for (const im of impls) {\n"
        "      if (im.trylast) last.push(im); else if (im.tryfirst) first.push(im); else mid.push(im);\n"
        "    }\n"
        "    // LIFO within priority tiers matching pluggy execution order\n"
        "    return [...first.reverse(), ...mid.reverse(), ...last.reverse()];\n"
        "  }\n"
        "  callHook(name, arg) {\n"
        "    const spec = this.hooks[name];\n"
        "    const ordered = this._ordered(spec.impls);\n"
        "    const wrappers = ordered.filter(x => x.wrapper);\n"
        "    const normals = ordered.filter(x => !x.wrapper);\n"
        "    for (const w of wrappers) this.trace.push({ phase: 'before', hook: name, plugin: w.plugin });\n"
        "    const results = [];\n"
        "    let chosen = null;\n"
        "    for (const im of normals) {\n"
        "      const val = im.op === 'prefix' ? `${im.val}${arg}` : im.op === 'suffix' ? `${arg}${im.val}` : im.op === 'const' ? im.val : null;\n"
        "      this.trace.push({ phase: 'call', hook: name, plugin: im.plugin, result: val });\n"
        "      if (val !== null && val !== undefined) {\n"
        "        results.push(val);\n"
        "        if (spec.firstresult) { chosen = val; break; }\n"
        "      }\n"
        "    }\n"
        "    for (const w of [...wrappers].reverse()) this.trace.push({ phase: 'after', hook: name, plugin: w.plugin });\n"
        "    return spec.firstresult ? chosen : results;\n"
        "  }\n"
        "}\nmodule.exports = { PluginManager };\n"
    )
    pg_cli_js = (
        "'use strict';\nconst fs = require('fs');\nconst { PluginManager } = require('./manager.js');\n"
        "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const cfg = JSON.parse(fs.readFileSync(req.plugins_path, 'utf8'));\n"
        "const pm = new PluginManager(cfg.project);\n"
        "for (const [name, opts] of Object.entries(cfg.specs || {})) pm.addSpec(name, opts);\n"
        "for (const pl of cfg.plugins || []) pm.register(pl);\n"
        "const outputs = {};\n"
        "for (const inv of req.calls) outputs[inv.hook] = pm.callHook(inv.hook, inv.arg);\n"
        "fs.writeFileSync(req.audit_out, pm.trace.map(t => JSON.stringify(t)).join('\\n') + '\\n', 'utf8');\n"
        "process.stdout.write(JSON.stringify({ outputs, trace_len: pm.trace.length }) + '\\n');\n"
    )
    pg_cfg = {
        "project": "demo",
        "specs": {"format": {"firstresult": False}, "resolve": {"firstresult": True}},
        "plugins": [
            {"name": "base", "impls": [{"hook": "format", "op": "prefix", "val": "base:", "trylast": True}, {"hook": "resolve", "op": "const", "val": "fallback", "trylast": True}]},
            {"name": "mid", "impls": [{"hook": "format", "op": "suffix", "val": "!mid"}, {"hook": "resolve", "op": "const", "val": None}]},
            {"name": "top", "impls": [{"hook": "format", "op": "prefix", "val": "top:", "tryfirst": True}, {"hook": "resolve", "op": "const", "val": "primary", "tryfirst": True}]},
            {"name": "audit_wrap", "impls": [{"hook": "format", "wrapper": True}]},
        ],
    }
    train.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_pluggy_py2js",
        split="train",
        lineage="pytest-dev/pluggy-hooks-py2js",
        engine_family="arch-transpile-py2js-fs",
        source_language="python",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# pluggy Plugin Hook Lifecycle CLI (Node.js)\n"
            "Implement pluggy hook execution order: LIFO within priority tiers (`tryfirst` -> normal -> `trylast`), "
            "`wrapper` before/after bracketing, and `firstresult` short-circuiting on first non-null result. "
            "Read `plugins_path`, execute `calls`, write JSONL audit trace to `audit_out`, print `{outputs, trace_len}`.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"manager.js": pg_mgr_js, "cli.js": pg_cli_js},
        neg_files={"manager.js": pg_mgr_js.replace("if (spec.firstresult) { chosen = val; break; }", "if (false) { chosen = val; }"), "cli.js": pg_cli_js},
        public_inputs=[{
            "files": {"plugins.json": json.dumps(pg_cfg).encode()},
            "stdin_bytes": json.dumps({"plugins_path": "plugins.json", "audit_out": "audit.jsonl", "calls": [{"hook": "format", "arg": "x"}]}).encode(),
        }],
        private_inputs=[{
            "files": {"plugins.json": json.dumps(pg_cfg).encode()},
            "stdin_bytes": json.dumps({"plugins_path": "plugins.json", "audit_out": "audit.jsonl", "calls": [{"hook": "format", "arg": "v2"}, {"hook": "resolve", "arg": "k"}]}).encode(),
        }],
        plan_doc={"source": "pluggy (13 py files)", "target": "Node.js", "modules": ["manager.js", "cli.js"], "stateful": "audit.jsonl"},
        out_dir=out_dir,
    ))

    # C1-5 (TRAIN): spf13/pflag (BSD-3, 42 Go source files!) -> Python GNU/POSIX typed flag parser + config/env exporter
    d, prov = ensure_oss_repo("spf13-pflag", "https://github.com/spf13/pflag.git")
    src_files = _collect_repo_files(d, ".", ".go", max_files=42)
    pf_parser_py = (
        "def parse_flags(schema, argv):\n"
        "    by_name = {f['name']: f for f in schema}\n"
        "    by_short = {f['short']: f for f in schema if f.get('short')}\n"
        "    values = {}\n"
        "    for f in schema:\n"
        "        t = f['type']\n"
        "        if t == 'stringSlice': values[f['name']] = list(f.get('default', []))\n"
        "        elif t == 'count': values[f['name']] = int(f.get('default', 0))\n"
        "        else: values[f['name']] = f.get('default')\n"
        "    changed = set()\n"
        "    args = []\n"
        "    def coerce(spec, raw):\n"
        "        t = spec['type']\n"
        "        if t == 'int': return int(raw)\n"
        "        if t == 'bool': return raw.lower() in ('1', 't', 'true', 'yes')\n"
        "        return raw\n"
        "    def apply_flag(spec, val):\n"
        "        name, t = spec['name'], spec['type']\n"
        "        changed.add(name)\n"
        "        if t == 'stringSlice':\n"
        "            if name not in changed or values[name] == spec.get('default', []):\n"
        "                pass\n"
        "            values[name].extend([p for p in str(val).split(',') if p != ''])\n"
        "        elif t == 'count':\n"
        "            values[name] += 1 if val is None else int(val)\n"
        "        else:\n"
        "            values[name] = coerce(spec, val) if isinstance(val, str) else val\n"
        "    i = 0\n"
        "    while i < len(argv):\n"
        "        tok = argv[i]\n"
        "        if tok == '--':\n"
        "            args.extend(argv[i + 1:]); break\n"
        "        if tok.startswith('--') and len(tok) > 2:\n"
        "            body = tok[2:]\n"
        "            if '=' in body:\n"
        "                nm, val = body.split('=', 1)\n"
        "                apply_flag(by_name[nm], val)\n"
        "            else:\n"
        "                spec = by_name[body]\n"
        "                if spec['type'] == 'bool': apply_flag(spec, True)\n"
        "                elif spec['type'] == 'count': apply_flag(spec, None)\n"
        "                else: i += 1; apply_flag(spec, argv[i])\n"
        "        elif tok.startswith('-') and len(tok) > 1:\n"
        "            sh = tok[1:]\n"
        "            j = 0\n"
        "            while j < len(sh):\n"
        "                spec = by_short[sh[j]]\n"
        "                if spec['type'] == 'bool': apply_flag(spec, True); j += 1\n"
        "                elif spec['type'] == 'count': apply_flag(spec, None); j += 1\n"
        "                else:\n"
        "                    rest = sh[j + 1:]\n"
        "                    if rest.startswith('='): apply_flag(spec, rest[1:])\n"
        "                    elif rest: apply_flag(spec, rest)\n"
        "                    else: i += 1; apply_flag(spec, argv[i])\n"
        "                    break\n"
        "        else:\n"
        "            args.append(tok)\n"
        "        i += 1\n"
        "    return {'values': values, 'changed': sorted(changed), 'args': args}\n"
    )
    pf_cli_py = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from parser import parse_flags\n"
        "req = json.loads(sys.stdin.read())\n"
        "schema = json.loads(Path(req['schema_path']).read_text(encoding='utf-8'))\n"
        "res = parse_flags(schema, req['argv'])\n"
        "Path(req['out_json']).write_text(json.dumps(res, sort_keys=True, indent=2) + '\\n', encoding='utf-8')\n"
        "env_lines = [f\"{k.upper()}={','.join(v) if isinstance(v, list) else v}\\n\" for k, v in sorted(res['values'].items())]\n"
        "Path(req['out_env']).write_text(''.join(env_lines), encoding='utf-8')\n"
        "print(json.dumps(res, separators=(',', ':')))\n"
    )
    pf_schema = [
        {"name": "verbose", "short": "v", "type": "count", "default": 0},
        {"name": "dry", "short": "n", "type": "bool", "default": False},
        {"name": "port", "short": "p", "type": "int", "default": 8080},
        {"name": "tag", "short": "t", "type": "stringSlice", "default": []},
        {"name": "host", "short": "h", "type": "string", "default": "localhost"},
    ]
    train.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_pflag_go2py",
        split="train",
        lineage="spf13/pflag-posix-go2py",
        engine_family="arch-transpile-go2py-fs",
        source_language="go",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# spf13/pflag POSIX/GNU Flag Parser & Exporter CLI (Python)\n"
            "Parse typed flags (`bool`, `int`, `string`, `count`, `stringSlice` comma-splitting), supporting `--name=val`, "
            "`--name val`, combined shorthands `-vvnp9090`, and `--` end-of-flags terminator. Write resolved JSON to `out_json` "
            "and `KEY=VAL` lines to `out_env`, printing `{values, changed, args}`.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"parser.py": pf_parser_py, "cli.py": pf_cli_py},
        neg_files={"parser.py": pf_parser_py.replace("if tok == '--':", "if tok == '---':"), "cli.py": pf_cli_py},
        public_inputs=[{
            "files": {"flags.json": json.dumps(pf_schema).encode()},
            "stdin_bytes": json.dumps({"schema_path": "flags.json", "argv": ["-vv", "--port=9000", "run"], "out_json": "cfg.json", "out_env": "cfg.env"}).encode(),
        }],
        private_inputs=[{
            "files": {"flags.json": json.dumps(pf_schema).encode()},
            "stdin_bytes": json.dumps({"schema_path": "flags.json", "argv": ["-vnp9090", "-t", "a,b", "--tag=c", "--", "--not-a-flag", "-x"], "out_json": "cfg.json", "out_env": "cfg.env"}).encode(),
        }],
        plan_doc={"source": f"spf13/pflag ({len(src_files)} go files)", "target": "Python", "modules": ["parser.py", "cli.py"], "stateful": "cfg.json+cfg.env"},
        out_dir=out_dir,
    ))

    # C1-6 (TRAIN): simonw/sqlite-utils (Apache-2.0, 10 Python modules) -> Zero-Dep Modular SQLite Pipeline (sqlite_databases verified!)
    d, prov = ensure_oss_repo("dataset-sqlite", "https://github.com/simonw/sqlite-utils.git")
    src_files = _collect_repo_files(d, "sqlite_utils", ".py")
    su_db_py = (
        "import sqlite3\n"
        "TYPE_MAP = {'int': 'INTEGER', 'float': 'REAL', 'str': 'TEXT', 'bool': 'INTEGER'}\n"
        "def infer_type(val):\n"
        "    if isinstance(val, bool): return 'INTEGER'\n"
        "    if isinstance(val, int): return 'INTEGER'\n"
        "    if isinstance(val, float): return 'REAL'\n"
        "    return 'TEXT'\n"
        "class Database:\n"
        "    def __init__(self, path):\n"
        "        self.conn = sqlite3.connect(path)\n"
        "    def ensure_table(self, table, cols, pk=None):\n"
        "        defs = [f'\"{c}\" {t}' + (' PRIMARY KEY' if c == pk else '') for c, t in cols.items()]\n"
        "        self.conn.execute(f'CREATE TABLE IF NOT EXISTS \"{table}\" ({\", \".join(defs)})')\n"
        "        existing = {r[1] for r in self.conn.execute(f'PRAGMA table_info(\"{table}\")').fetchall()}\n"
        "        for c, t in cols.items():\n"
        "            if c not in existing:\n"
        "                self.conn.execute(f'ALTER TABLE \"{table}\" ADD COLUMN \"{c}\" {t}')\n"
        "    def upsert_all(self, table, rows, pk='id'):\n"
        "        if not rows: return 0\n"
        "        cols = {}\n"
        "        for r in rows:\n"
        "            for k, v in r.items():\n"
        "                if k not in cols and v is not None: cols[k] = infer_type(v)\n"
        "        for r in rows:\n"
        "            for k in r:\n"
        "                cols.setdefault(k, 'TEXT')\n"
        "        self.ensure_table(table, cols, pk=pk)\n"
        "        col_list = sorted(cols.keys())\n"
        "        q_cols = ', '.join(f'\"{c}\"' for c in col_list)\n"
        "        ph = ', '.join('?' for _ in col_list)\n"
        "        with self.conn:\n"
        "            for r in rows:\n"
        "                vals = [int(r[c]) if isinstance(r.get(c), bool) else r.get(c) for c in col_list]\n"
        "                self.conn.execute(f'INSERT OR REPLACE INTO \"{table}\" ({q_cols}) VALUES ({ph})', vals)\n"
        "        return len(rows)\n"
        "    def create_index(self, table, columns, unique=False):\n"
        "        idx_name = f'idx_{table}_{\"_\".join(columns)}'\n"
        "        u = 'UNIQUE ' if unique else ''\n"
        "        q_cols = ', '.join(f'\"{c}\"' for c in columns)\n"
        "        with self.conn:\n"
        "            self.conn.execute(f'CREATE {u}INDEX IF NOT EXISTS \"{idx_name}\" ON \"{table}\" ({q_cols})')\n"
        "    def close(self): self.conn.close()\n"
    )
    su_cli_py = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from db import Database\n"
        "req = json.loads(sys.stdin.read())\n"
        "db = Database(req['db_path'])\n"
        "loaded = {}\n"
        "for job in req['imports']:\n"
        "    rows = [json.loads(ln) for ln in Path(job['jsonl']).read_text(encoding='utf-8').splitlines() if ln.strip()]\n"
        "    loaded[job['table']] = db.upsert_all(job['table'], rows, pk=job.get('pk', 'id'))\n"
        "for idx in req.get('indexes', []):\n"
        "    db.create_index(idx['table'], idx['columns'], unique=bool(idx.get('unique', False)))\n"
        "counts = {t: db.conn.execute(f'SELECT COUNT(*) FROM \"{t}\"').fetchone()[0] for t in sorted(loaded)}\n"
        "db.close()\n"
        "print(json.dumps({'loaded': loaded, 'counts': counts}, separators=(',', ':')))\n"
    )
    train.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_sqlite_utils_py2py",
        split="train",
        lineage="simonw/sqlite-utils-zerodep-sqlite",
        engine_family="arch-transpile-sqlite-world",
        source_language="python",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# sqlite-utils Zero-Dependency SQLite Pipeline (stdlib Python)\n"
            "Migrate the multi-module `sqlite-utils` schema-inference, auto-alter, upsert, and indexing workflow into a "
            "clean zero-dependency stdlib Python (`sqlite3`) package (`db.py`, `cli.py`). Import JSONL batches into `db_path`, "
            "automatically inferring column types & adding evolving columns via `ALTER TABLE`, upserting by `pk`, creating "
            "requested indexes, and printing `{loaded, counts}`. Graded via independent Bubblewrap `sqlite_databases` observer!\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"db.py": su_db_py, "cli.py": su_cli_py},
        neg_files={"db.py": su_db_py.replace("INSERT OR REPLACE INTO", "INSERT OR IGNORE INTO"), "cli.py": su_cli_py},
        public_inputs=[{
            "files": {"items.jsonl": b'{"id":1,"name":"alpha","qty":3}\n{"id":2,"name":"beta","qty":5}\n'},
            "stdin_bytes": json.dumps({"db_path": "app.db", "imports": [{"table": "items", "jsonl": "items.jsonl", "pk": "id"}], "indexes": [{"table": "items", "columns": ["name"]}]}).encode(),
            "sqlite_databases": ["app.db"],
        }],
        private_inputs=[{
            "files": {
                "batch1.jsonl": b'{"id":1,"name":"alpha","qty":3}\n{"id":2,"name":"beta","qty":5}\n',
                "batch2.jsonl": b'{"id":2,"name":"beta_v2","qty":9,"tag":"hot"}\n{"id":3,"name":"gamma","qty":1,"tag":"new"}\n',
            },
            "stdin_bytes": json.dumps({
                "db_path": "app.db",
                "imports": [
                    {"table": "items", "jsonl": "batch1.jsonl", "pk": "id"},
                    {"table": "items", "jsonl": "batch2.jsonl", "pk": "id"},
                ],
                "indexes": [{"table": "items", "columns": ["tag"]}],
            }).encode(),
            "sqlite_databases": ["app.db"],
        }],
        plan_doc={"source": "sqlite-utils (10 py files)", "target": "stdlib Python sqlite3", "modules": ["db.py", "cli.py"], "stateful": "sqlite_databases:app.db"},
        out_dir=out_dir,
    ))

    # C1-7 (DEV — WHOLLY HELD-OUT REPO!): BurntSushi/toml (MIT, 12 Go files) -> Python stateful TOML workspace compiler
    d, prov = ensure_oss_repo("BurntSushi-toml", "https://github.com/BurntSushi/toml.git")
    src_files = _collect_repo_files(d, ".", ".go", max_files=25)
    bt_merge_py = (
        "import tomllib\n"
        "def deep_merge(base, overlay):\n"
        "    out = dict(base)\n"
        "    for k, v in overlay.items():\n"
        "        if k in out and isinstance(out[k], dict) and isinstance(v, dict):\n"
        "            out[k] = deep_merge(out[k], v)\n"
        "        else:\n"
        "            out[k] = v\n"
        "    return out\n"
        "def compile_files(paths):\n"
        "    merged = {}\n"
        "    file_keys = {}\n"
        "    for p in paths:\n"
        "        data = tomllib.loads(p.read_text(encoding='utf-8'))\n"
        "        file_keys[p.name] = sorted(data.keys())\n"
        "        merged = deep_merge(merged, data)\n"
        "    return merged, file_keys\n"
    )
    bt_cli_py = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from compiler import compile_files\n"
        "req = json.loads(sys.stdin.read())\n"
        "merged, file_keys = compile_files([Path(p) for p in req['inputs']])\n"
        "Path(req['out_json']).write_text(json.dumps(merged, sort_keys=True, indent=2) + '\\n', encoding='utf-8')\n"
        "report = {'files': len(req['inputs']), 'top_keys': sorted(merged.keys()), 'file_keys': file_keys}\n"
        "Path(req['report_out']).write_text(json.dumps(report, sort_keys=True, indent=2) + '\\n', encoding='utf-8')\n"
        "print(json.dumps(report, separators=(',', ':')))\n"
    )
    dev.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_burntsushi_toml_go2py",
        split="dev",
        lineage="BurntSushi/toml-workspace-go2py",
        engine_family="arch-transpile-go2py-fs",
        source_language="go",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# BurntSushi/toml Multi-File Workspace Compiler (Python)\n"
            "Parse ordered `.toml` config files in `inputs`, deep-merge nested tables (overriding leaf/array values), "
            "write compiled JSON to `out_json` and key-provenance report to `report_out`, printing the report JSON.\n"
        ),
        target_contract={"language": "python", "entry": "cli.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"compiler.py": bt_merge_py, "cli.py": bt_cli_py},
        neg_files={"compiler.py": bt_merge_py.replace("out[k] = deep_merge(out[k], v)", "out[k] = v"), "cli.py": bt_cli_py},
        public_inputs=[{
            "files": {"base.toml": b'[app]\nname = "svc"\nport = 8080\n'},
            "stdin_bytes": json.dumps({"inputs": ["base.toml"], "out_json": "compiled.json", "report_out": "report.json"}).encode(),
        }],
        private_inputs=[{
            "files": {
                "base.toml": b'[app]\nname = "svc"\nport = 8080\n[app.tls]\nenabled = true\nmin_ver = "1.2"\n',
                "prod.toml": b'[app]\nport = 443\n[app.tls]\nmin_ver = "1.3"\n[[workers]]\nid = 1\n[[workers]]\nid = 2\n',
            },
            "stdin_bytes": json.dumps({"inputs": ["base.toml", "prod.toml"], "out_json": "compiled.json", "report_out": "report.json"}).encode(),
        }],
        plan_doc={"source": f"BurntSushi/toml ({len(src_files)} go files)", "target": "Python", "modules": ["compiler.py", "cli.py"], "stateful": "compiled.json+report.json"},
        out_dir=out_dir,
    ))

    # C1-8 (DEV — WHOLLY HELD-OUT REPO!): python-poetry/tomlkit (MIT, 12 Python modules) -> Node.js style-preserving TOML patcher
    d, prov = ensure_oss_repo("tomlkit", "https://github.com/python-poetry/tomlkit.git")
    src_files = _collect_repo_files(d, "tomlkit", ".py")
    tk_patch_js = (
        "'use strict';\n"
        "function fmtVal(v) {\n"
        "  if (typeof v === 'string') return JSON.stringify(v);\n"
        "  if (typeof v === 'boolean' || typeof v === 'number') return String(v);\n"
        "  if (Array.isArray(v)) return '[' + v.map(fmtVal).join(', ') + ']';\n"
        "  return JSON.stringify(v);\n"
        "}\n"
        "function patchToml(text, patches) {\n"
        "  const lines = text.split(/\\r?\\n/);\n"
        "  const applied = [];\n"
        "  for (const p of patches) {\n"
        "    const sec = p.section || '';\n"
        "    let curSec = '', secEnd = -1, replaced = false;\n"
        "    for (let i = 0; i < lines.length; i++) {\n"
        "      const trimmed = lines[i].trim();\n"
        "      const sm = /^\\[([^\\[\\]]+)\\]$/.exec(trimmed);\n"
        "      if (sm) { curSec = sm[1].trim(); if (curSec === sec) secEnd = i + 1; continue; }\n"
        "      if (curSec === sec) {\n"
        "        secEnd = i + 1;\n"
        "        const km = /^([A-Za-z0-9_-]+)\\s*=\\s*([^#]*?)(\\s*#.*)?$/.exec(lines[i]);\n"
        "        if (km && km[1] === p.key) {\n"
        "          const comment = km[3] || '';\n"
        "          lines[i] = `${km[1]} = ${fmtVal(p.value)}${comment}`;\n"
        "          replaced = true; applied.push({ section: sec, key: p.key, action: 'updated' }); break;\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "    if (!replaced) {\n"
        "      const newLine = `${p.key} = ${fmtVal(p.value)}`;\n"
        "      if (sec && secEnd === -1) {\n"
        "        if (lines.length && lines[lines.length - 1] !== '') lines.push('');\n"
        "        lines.push(`[${sec}]`, newLine);\n"
        "      } else {\n"
        "        const idx = sec ? secEnd : 0;\n"
        "        lines.splice(idx, 0, newLine);\n"
        "      }\n"
        "      applied.push({ section: sec, key: p.key, action: 'inserted' });\n"
        "    }\n"
        "  }\n"
        "  let out = lines.join('\\n'); if (!out.endsWith('\\n')) out += '\\n';\n"
        "  return { text: out, applied };\n"
        "}\nmodule.exports = { patchToml, fmtVal };\n"
    )
    tk_cli_js = (
        "'use strict';\nconst fs = require('fs');\nconst { patchToml } = require('./patcher.js');\n"
        "const req = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        "const src = fs.readFileSync(req.in_toml, 'utf8');\n"
        "const res = patchToml(src, req.patches);\n"
        "fs.writeFileSync(req.out_toml, res.text, 'utf8');\n"
        "fs.writeFileSync(req.diff_out, JSON.stringify({ applied: res.applied }, null, 2) + '\\n', 'utf8');\n"
        "process.stdout.write(JSON.stringify({ applied: res.applied }) + '\\n');\n"
    )
    dev.append(_build_c1_transpile_task(
        task_id="s5_arch_c1_tomlkit_py2js",
        split="dev",
        lineage="python-poetry/tomlkit-patcher-py2js",
        engine_family="arch-transpile-py2js-fs",
        source_language="python",
        provenance=[prov],
        license_text=find_license_text(d),
        src_files=src_files,
        spec_md=(
            "# tomlkit Style-Preserving TOML Document Patcher (Node.js)\n"
            "Read `in_toml`, apply ordered `{section, key, value}` updates preserving existing comments (inline `# ...` and "
            "standalone comments) and section order, inserting new keys or `[section]` blocks when absent, write patched "
            "TOML to `out_toml` and `{applied}` JSON to `diff_out`, printing `{applied}`.\n"
        ),
        target_contract={"language": "javascript", "entry": "cli.js", "build_cmd": [], "run_interface": {"kind": "cli", "exports": []}},
        gold_files={"patcher.js": tk_patch_js, "cli.js": tk_cli_js},
        neg_files={"patcher.js": tk_patch_js.replace("const comment = km[3] || '';", "const comment = '';"), "cli.js": tk_cli_js},
        public_inputs=[{
            "files": {"pyproject.toml": b'[tool.demo]\nversion = "1.0.0" # keep comment\n'},
            "stdin_bytes": json.dumps({"in_toml": "pyproject.toml", "out_toml": "pyproject.toml", "diff_out": "diff.json", "patches": [{"section": "tool.demo", "key": "version", "value": "1.1.0"}]}).encode(),
        }],
        private_inputs=[{
            "files": {"pyproject.toml": b'# top header\n[project]\nname = "app" # app name\nport = 8080\n'},
            "stdin_bytes": json.dumps({
                "in_toml": "pyproject.toml",
                "out_toml": "pyproject.toml",
                "diff_out": "diff.json",
                "patches": [
                    {"section": "project", "key": "name", "value": "app-v2"},
                    {"section": "project", "key": "debug", "value": False},
                    {"section": "metrics", "key": "enabled", "value": True},
                ],
            }).encode(),
        }],
        plan_doc={"source": f"tomlkit ({len(src_files)} py files)", "target": "Node.js", "modules": ["patcher.js", "cli.js"], "stateful": "pyproject.toml+diff.json"},
        out_dir=out_dir,
    ))

    # =========================================================================
    # TRACK C2 (5 Train + 1 Dev): Large 12–25 Module Stateful `pseudo` (`lm.pseudo/1`)
    # =========================================================================

    # C2-1 (TRAIN): indutny/hash.js (MIT, 14 real CommonJS modules, uses util.inherits -> zero helper overlap!)
    hj_dir, hj_prov = ensure_oss_repo("hash-js", "https://github.com/indutny/hash.js.git")
    hj_files: dict[str, str] = {}
    for p in sorted((hj_dir / "lib").rglob("*.js")):
        rel = p.relative_to(hj_dir).as_posix()
        depth = rel.count("/") - 1
        prefix = "./" if depth == 0 else "../" * depth
        txt = p.read_text(encoding="utf-8")
        txt = txt.replace("require('inherits')", "require('util').inherits")
        txt = txt.replace("require('minimalistic-assert')", f"require('{prefix}vendor/assert.js')")
        hj_files[rel] = txt
    hj_files["lib/vendor/assert.js"] = (
        "function assert(val, msg) { if (!val) throw new Error(msg || 'Assertion failed'); }\n"
        "assert.equal = function(l, r, msg) { if (l != r) throw new Error(msg || 'Assertion failed'); };\n"
        "module.exports = assert;\n"
    )
    hj_files["index.js"] = (
        "var fs = require('fs');\n"
        "var hash = require('./lib/hash.js');\n"
        "exports.digestManifest = function(inPath, outPath, key) {\n"
        "  var raw = fs.readFileSync(inPath, 'utf8');\n"
        "  var lines = raw.split('\\n').filter(Boolean);\n"
        "  var res = {\n"
        "    sha1: hash.sha1().update(raw).digest('hex'),\n"
        "    sha256: hash.sha256().update(raw).digest('hex'),\n"
        "    sha512: hash.sha512().update(raw).digest('hex'),\n"
        "    ripemd160: hash.ripemd160().update(raw).digest('hex'),\n"
        "    hmac: hash.hmac(hash.sha256, key).update(raw).digest('hex'),\n"
        "    lines: lines.length\n"
        "  };\n"
        "  fs.writeFileSync(outPath, JSON.stringify(res));\n"
        "  return res;\n"
        "};\n"
    )
    train.append(_build_c2_pseudo_task(
        task_id="s5_arch_c2_hashjs_pseudo",
        split="train",
        lineage="indutny/hash.js-14mod-pseudo",
        provenance=[hj_prov],
        license_text=find_license_text(hj_dir),
        entry="index.js",
        js_files=hj_files,
        public_fixtures=[{"files": [{"path": "in.txt", "text": "alpha\nbeta\n"}], "calls": [{"method": "digestManifest", "args": ["in.txt", "out.json", "k1"]}]}],
        private_fixtures=[
            {"files": [{"path": "doc.txt", "text": "line1\nline2\nline3\nfrontier-s5\n"}], "calls": [{"method": "digestManifest", "args": ["doc.txt", "manifest.json", "secret-key-99"]}]},
        ],
        prompt_desc="Compile the 14-module `hash.js` cryptographic digest & HMAC stateful filesystem package into positional `lm.pseudo/1` IR.",
        out_dir=out_dir,
    ))

    # C2-2 (TRAIN): brix/crypto-js (MIT, 16 real CommonJS modules!)
    cj_dir, cj_prov = ensure_oss_repo("crypto-js", "https://github.com/brix/crypto-js.git")
    cj_src = cj_dir / "src"
    cj_mods = ["core", "enc-base64", "enc-base64url", "enc-utf16", "md5", "sha1", "sha256", "sha224",
               "hmac", "evpkdf", "pbkdf2", "cipher-core", "pad-nopadding", "mode-ctr", "aes"]
    cj_files: dict[str, str] = {"src/core.js": (cj_src / "core.js").read_text(encoding="utf-8") + "\nmodule.exports = CryptoJS;\n"}
    for m in cj_mods[1:]:
        cj_files[f"src/{m}.js"] = "var CryptoJS = require('./core.js');\n" + (cj_src / f"{m}.js").read_text(encoding="utf-8") + "\nmodule.exports = CryptoJS;\n"
    cj_files["index.js"] = (
        "var fs = require('fs');\n"
        "var CryptoJS = require('./src/core.js');\n"
        + "".join(f"require('./src/{m}.js');\n" for m in cj_mods[1:])
        + "exports.sealFile = function(inPath, outPath, key, salt, iv) {\n"
        + "  var msg = CryptoJS.enc.Latin1.parse(fs.readFileSync(inPath, 'utf8'));\n"
        + "  var keyWA = CryptoJS.enc.Latin1.parse(key);\n"
        + "  var saltWA = CryptoJS.enc.Latin1.parse(salt);\n"
        + "  var k = CryptoJS.PBKDF2(keyWA, saltWA, { keySize: 4, iterations: 2 }).toString();\n"
        + "  var enc = CryptoJS.AES.encrypt(msg, CryptoJS.enc.Hex.parse(k), { iv: CryptoJS.enc.Hex.parse(iv), mode: CryptoJS.mode.CTR, padding: CryptoJS.pad.NoPadding });\n"
        + "  var dec = CryptoJS.AES.decrypt(enc, CryptoJS.enc.Hex.parse(k), { iv: CryptoJS.enc.Hex.parse(iv), mode: CryptoJS.mode.CTR, padding: CryptoJS.pad.NoPadding }).toString(CryptoJS.enc.Latin1);\n"
        + "  var out = { md5: CryptoJS.MD5(msg).toString(), sha256: CryptoJS.SHA256(msg).toString(), hmac: CryptoJS.HmacSHA256(msg, keyWA).toString(CryptoJS.enc.Base64), ct: enc.ciphertext.toString(), roundtrip: dec };\n"
        + "  fs.writeFileSync(outPath, JSON.stringify(out));\n"
        + "  return out;\n"
        + "};\n"
    )
    train.append(_build_c2_pseudo_task(
        task_id="s5_arch_c2_cryptojs_pseudo",
        split="train",
        lineage="brix/crypto-js-16mod-pseudo",
        provenance=[cj_prov],
        license_text=find_license_text(cj_dir),
        entry="index.js",
        js_files=cj_files,
        public_fixtures=[{"files": [{"path": "msg.txt", "text": "stateful-crypto-payload"}], "calls": [{"method": "sealFile", "args": ["msg.txt", "sealed.json", "sec", "s1", "000102030405060708090a0b0c0d0e0f"]}]}],
        private_fixtures=[{"files": [{"path": "msg.txt", "text": "multi-module-pbkdf2-aes-ctr-verify"}], "calls": [{"method": "sealFile", "args": ["msg.txt", "sealed.json", "k9", "salt9", "0f0e0d0c0b0a09080706050403020100"]}]}],
        prompt_desc="Compile the 16-module `crypto-js` PBKDF2 + AES-CTR + HMAC stateful filesystem sealing pipeline into positional `lm.pseudo/1` IR.",
        out_dir=out_dir,
    ))

    # C2-3 (TRAIN): nodeca/pako v1.0.11 (MIT, 12 real CommonJS modules!)
    pk_dir, pk_prov = ensure_oss_repo("pako-v1", "https://github.com/nodeca/pako.git", branch="1.0.11")
    pk_mods = [
        "lib/utils/common.js", "lib/utils/strings.js",
        "lib/zlib/adler32.js", "lib/zlib/crc32.js", "lib/zlib/constants.js",
        "lib/zlib/messages.js", "lib/zlib/zstream.js", "lib/zlib/trees.js",
        "lib/zlib/deflate.js", "lib/zlib/gzheader.js", "lib/deflate.js",
    ]
    pk_files = {m: (pk_dir / m).read_text(encoding="utf-8") for m in pk_mods}
    pk_files["index.js"] = (
        "var fs = require('fs');\n"
        "var def = require('./lib/deflate.js');\n"
        "var crc32 = require('./lib/zlib/crc32.js');\n"
        "var adler32 = require('./lib/zlib/adler32.js');\n"
        "var strings = require('./lib/utils/strings.js');\n"
        "exports.compressFile = function(inPath, outPath, level, gzip) {\n"
        "  var raw = fs.readFileSync(inPath, 'utf8');\n"
        "  var d = new def.Deflate({ level: level, gzip: !!gzip });\n"
        "  var mid = Math.floor(raw.length / 2);\n"
        "  d.push(raw.slice(0, mid), false);\n"
        "  d.push(raw.slice(mid), true);\n"
        "  var full = strings.string2buf(raw);\n"
        "  var out = Array.prototype.slice.call(d.result);\n"
        "  var meta = { err: d.err, in_len: full.length, out_len: out.length, crc: crc32(0, full, full.length, 0) >>> 0, adler: adler32(1, full, full.length, 0) >>> 0 };\n"
        "  fs.writeFileSync(outPath, JSON.stringify(meta));\n"
        "  return meta;\n"
        "};\n"
    )
    train.append(_build_c2_pseudo_task(
        task_id="s5_arch_c2_pako_deflate_pseudo",
        split="train",
        lineage="nodeca/pako-12mod-deflate-pseudo",
        provenance=[pk_prov],
        license_text=find_license_text(pk_dir),
        entry="index.js",
        js_files=pk_files,
        public_fixtures=[{"files": [{"path": "doc.txt", "text": "alpha-beta-gamma-alpha-beta-gamma"}], "calls": [{"method": "compressFile", "args": ["doc.txt", "meta.json", 6, False]}]}],
        private_fixtures=[{"files": [{"path": "doc.txt", "text": "streaming-zlib-deflate-test-repeated-blocks-repeated-blocks-12345"}], "calls": [{"method": "compressFile", "args": ["doc.txt", "gz.json", 9, True]}]}],
        prompt_desc="Compile the 12-module `pako` zlib/gzip chunked deflate + CRC32/Adler32 stateful filesystem package into positional `lm.pseudo/1` IR.",
        out_dir=out_dir,
    ))

    # C2-4 (TRAIN): browserify/browserify-aes (MIT, 14 real CommonJS modules!)
    ba_dir, ba_prov = ensure_oss_repo("browserify-aes", "https://github.com/browserify/browserify-aes.git")
    bx_dir, bx_prov = ensure_oss_repo("buffer-xor", "https://github.com/crypto-browserify/buffer-xor.git")
    ba_files: dict[str, str] = {}
    for m in ["aes.js", "incr32.js", "ghash.js", "modes/ecb.js", "modes/cbc.js", "modes/cfb.js", "modes/cfb1.js", "modes/cfb8.js", "modes/ofb.js", "modes/ctr.js"]:
        txt = (ba_dir / m).read_text(encoding="utf-8")
        prefix = "../" if "/" in m else "./"
        txt = txt.replace("require('buffer-xor')", f"require('{prefix}vendor/buffer-xor.js')")
        txt = txt.replace("require('safe-buffer')", f"require('{prefix}vendor/safe-buffer.js')")
        txt = txt.replace("require('../incr32')", "require('../incr32.js')")
        ba_files[m] = txt
    ba_files["modes/registry.js"] = (
        "module.exports = { ECB: require('./ecb.js'), CBC: require('./cbc.js'), CFB: require('./cfb.js'), "
        "CFB1: require('./cfb1.js'), CFB8: require('./cfb8.js'), OFB: require('./ofb.js'), CTR: require('./ctr.js') };\n"
    )
    ba_files["vendor/buffer-xor.js"] = (bx_dir / "index.js").read_text(encoding="utf-8").replace("require('safe-buffer')", "require('./safe-buffer.js')")
    ba_files["vendor/safe-buffer.js"] = "exports.Buffer = Buffer;\n"
    ba_files["index.js"] = (
        "var fs = require('fs');\n"
        "var aes = require('./aes.js');\n"
        "var modes = require('./modes/registry.js');\n"
        "var ghash = require('./ghash.js');\n"
        "var incr32 = require('./incr32.js');\n"
        "exports.encryptFile = function(inPath, outPath, mode, keyHex, ivHex) {\n"
        "  var pt = Buffer.from(fs.readFileSync(inPath, 'utf8').trim(), 'hex');\n"
        "  var key = Buffer.from(keyHex, 'hex');\n"
        "  var iv = Buffer.from(ivHex, 'hex');\n"
        "  var c = new aes.AES(key);\n"
        "  var st = { _cipher: c, _prev: Buffer.from(iv), _cache: Buffer.alloc(0), _secCache: Buffer.alloc(0) };\n"
        "  var ct = modes[mode].encrypt(st, pt, false);\n"
        "  var st2 = { _cipher: c, _prev: Buffer.from(iv), _cache: Buffer.alloc(0), _secCache: Buffer.alloc(0) };\n"
        "  var decFn = modes[mode].decrypt || modes[mode].encrypt;\n"
        "  var dec = decFn(st2, ct, true);\n"
        "  var gh = new ghash(Buffer.alloc(16, 1));\n"
        "  gh.update(ct);\n"
        "  incr32(iv);\n"
        "  var res = { ct: ct.toString('hex'), dec: dec.toString('hex'), tag: gh.final(0, ct.length * 8).toString('hex'), next_iv: iv.toString('hex') };\n"
        "  fs.writeFileSync(outPath, JSON.stringify(res));\n"
        "  return res;\n"
        "};\n"
    )
    train.append(_build_c2_pseudo_task(
        task_id="s5_arch_c2_browserify_aes_pseudo",
        split="train",
        lineage="browserify/browserify-aes-14mod-pseudo",
        provenance=[ba_prov, bx_prov],
        license_text=find_license_text(ba_dir),
        entry="index.js",
        js_files=ba_files,
        public_fixtures=[{"files": [{"path": "pt.hex", "text": "00112233445566778899aabbccddeeff"}], "calls": [{"method": "encryptFile", "args": ["pt.hex", "enc.json", "CBC", "000102030405060708090a0b0c0d0e0f", "101112131415161718191a1b1c1d1e1f"]}]}],
        private_fixtures=[{"files": [{"path": "pt.hex", "text": "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff"}], "calls": [{"method": "encryptFile", "args": ["pt.hex", "ctr.json", "CTR", "000102030405060708090a0b0c0d0e0f", "00000000000000000000000000000001"]}]}],
        prompt_desc="Compile the 14-module `browserify-aes` multi-mode AES + GHASH stateful filesystem cipher package into positional `lm.pseudo/1` IR.",
        out_dir=out_dir,
    ))

    # C2-5 (TRAIN): kawanet/msgpack-lite (MIT, 25 real CommonJS modules!)
    mp_dir, mp_prov = ensure_oss_repo("msgpack-lite", "https://github.com/kawanet/msgpack-lite.git")
    ie_dir, ie_prov = ensure_oss_repo("ieee754", "https://github.com/feross/ieee754.git")
    mp_files: dict[str, str] = {}
    for p in sorted((mp_dir / "lib").glob("*.js")):
        if p.name in ("cli.js", "browser.js", "decode-stream.js", "encode-stream.js", "decoder.js", "encoder.js", "ext.js", "ext-packer.js", "ext-unpacker.js"):
            continue
        rel = p.relative_to(mp_dir).as_posix()
        txt = p.read_text(encoding="utf-8")
        txt = txt.replace('require("ieee754")', 'require("./vendor/ieee754.js")').replace("require('ieee754')", "require('./vendor/ieee754.js')")
        txt = txt.replace('require("int64-buffer")', 'require("./vendor/int64-stub.js")')
        txt = txt.replace('require("./ext-packer")', '({ setExtPackers: function(){} })')
        txt = txt.replace('require("./ext-unpacker")', '({ setExtUnpackers: function(){} })')
        mp_files[rel] = txt
    mp_files["lib/vendor/ieee754.js"] = (ie_dir / "index.js").read_text(encoding="utf-8")
    mp_files["lib/vendor/int64-stub.js"] = (
        "function Int64BE(){} Int64BE.isInt64BE = function(){return false;};\n"
        "function Uint64BE(){} Uint64BE.isUint64BE = function(){return false;};\n"
        "exports.Int64BE = Int64BE; exports.Uint64BE = Uint64BE;\n"
    )
    mp_files["index.js"] = (
        "var fs = require('fs');\n"
        "var encode = require('./lib/encode.js').encode;\n"
        "var decode = require('./lib/decode.js').decode;\n"
        "exports.packFile = function(inPath, outPath) {\n"
        "  var obj = JSON.parse(fs.readFileSync(inPath, 'utf8'));\n"
        "  var buf = encode(obj);\n"
        "  var dec = decode(buf);\n"
        "  var res = { hex: Buffer.from(buf).toString('hex'), len: buf.length, decoded: dec };\n"
        "  fs.writeFileSync(outPath, JSON.stringify(res));\n"
        "  return res;\n"
        "};\n"
    )
    train.append(_build_c2_pseudo_task(
        task_id="s5_arch_c2_msgpack_lite_pseudo",
        split="train",
        lineage="kawanet/msgpack-lite-25mod-pseudo",
        provenance=[mp_prov, ie_prov],
        license_text=find_license_text(mp_dir),
        entry="index.js",
        js_files=mp_files,
        public_fixtures=[{"files": [{"path": "rec.json", "text": '{"a":1,"b":[true,false,null,-42,"oss"],"c":{"k":3.5}}'}], "calls": [{"method": "packFile", "args": ["rec.json", "out.json"]}]}],
        private_fixtures=[{"files": [{"path": "rec.json", "text": '{"nested":{"arr":[0,255,65535,-32768],"f":1.25,"s":"frontier-msgpack-25mod"}}'}], "calls": [{"method": "packFile", "args": ["rec.json", "packed.json"]}]}],
        prompt_desc="Compile the 25-module `msgpack-lite` binary MsgPack codec stateful filesystem package into positional `lm.pseudo/1` IR.",
        out_dir=out_dir,
    ))

    # C2-6 (DEV — WHOLLY HELD-OUT REPO!): indutny/asn1.js (MIT, 17 real CommonJS modules, ZERO shared helper repos with train!)
    as1_dir, as1_prov = ensure_oss_repo("asn1-js", "https://github.com/indutny/asn1.js.git")
    as1_files: dict[str, str] = {}
    for p in sorted((as1_dir / "lib").rglob("*.js")):
        rel = p.relative_to(as1_dir).as_posix()
        depth = rel.count("/") - 1
        prefix = "./" if depth == 0 else "../" * depth
        txt = p.read_text(encoding="utf-8")
        txt = txt.replace("require('inherits')", "require('util').inherits")
        txt = txt.replace("require('minimalistic-assert')", f"require('{prefix}vendor/assert.js')")
        txt = txt.replace("require('bn.js')", "function BN(v){ this.v = Number(v||0); }")
        txt = txt.replace("require('safer-buffer')", f"require('{prefix}vendor/safer-buffer.js')")
        as1_files[rel] = txt
    as1_files["lib/vendor/assert.js"] = (
        "function assert(val, msg) { if (!val) throw new Error(msg || 'Assertion failed'); }\n"
        "assert.equal = function(l, r, msg) { if (l != r) throw new Error(msg || 'Assertion failed'); };\n"
        "module.exports = assert;\n"
    )
    as1_files["lib/vendor/safer-buffer.js"] = "exports.Buffer = Buffer;\n"
    as1_files["index.js"] = (
        "var fs = require('fs');\n"
        "var asn1 = require('./lib/asn1.js');\n"
        "var CertMeta = asn1.define('CertMeta', function() {\n"
        "  this.seq().obj(\n"
        "    this.key('subject').utf8str(),\n"
        "    this.key('oid').objid(),\n"
        "    this.key('active').bool(),\n"
        "    this.key('payload').octstr()\n"
        "  );\n"
        "});\n"
        "exports.encodeMeta = function(inPath, outPath) {\n"
        "  var obj = JSON.parse(fs.readFileSync(inPath, 'utf8'));\n"
        "  obj.payload = Buffer.from(obj.payload_hex, 'hex');\n"
        "  var der = CertMeta.encode(obj, 'der');\n"
        "  var dec = CertMeta.decode(der, 'der');\n"
        "  var res = { hex: der.toString('hex'), subject: dec.subject, oid: dec.oid, active: dec.active, payload_hex: dec.payload.toString('hex') };\n"
        "  fs.writeFileSync(outPath, JSON.stringify(res));\n"
        "  return res;\n"
        "};\n"
    )
    dev.append(_build_c2_pseudo_task(
        task_id="s5_arch_c2_asn1js_pseudo",
        split="dev",
        lineage="indutny/asn1.js-17mod-pseudo",
        provenance=[as1_prov],
        license_text=find_license_text(as1_dir),
        entry="index.js",
        js_files=as1_files,
        public_fixtures=[{"files": [{"path": "rec.json", "text": '{"subject":"frontier-s5","oid":[1,2,840,113549],"active":true,"payload_hex":"deadbeef"}'}], "calls": [{"method": "encodeMeta", "args": ["rec.json", "out.json"]}]}],
        private_fixtures=[{"files": [{"path": "rec.json", "text": '{"subject":"dev-heldout-cert","oid":[2,5,4,3],"active":false,"payload_hex":"0102030405060708"}'}], "calls": [{"method": "encodeMeta", "args": ["rec.json", "der.json"]}]}],
        prompt_desc="Compile the 17-module `asn1.js` DER schema encoder/decoder stateful filesystem package into positional `lm.pseudo/1` IR.",
        out_dir=out_dir,
    ))

    return train, dev
