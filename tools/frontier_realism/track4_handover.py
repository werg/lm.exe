"""Track 4: Long-Horizon Multi-Handover (`long_horizon_multi_handover`, 9 train + 3 dev = 12 tasks).

Genuine multi-phase, 28-35 turn real-OSS multi-file migrations, refactors, and modular
data-pipelines in `StreamingScratchEnv`, executing **4-5 real `context.handover` compaction
resets** per task with persistent working memory across every boundary in BOTH `scratch://`
files and `scratch.mem`.

Every task:
  - Uses a strictly fresh, permissive real-OSS multi-file repository (18-200+ files),
  - Builds a modular multi-file target package (`dst://pkg/__init__.py`, `core.py`,
    `engine.py`, `filters.py`, `formatters.py`, `main.py`) via zero-escape `<write_file>`,
  - Uses parallel-batched `repo.read({"requests":[...]})`,
  - Keeps EVERY handover segment well under 65,536 tokens on Inkling-2-Mini,
  - Verifies 100% gold PASS + 100% negative control REJECT inside Bubblewrap.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from typing import Any

from .common import (
    OUT_DIR,
    ensure_oss_repo,
    find_license_text,
    observe_cli_cases,
    write_workspace_tar_gz,
)

TRACK = "long_horizon_multi_handover"


def _collect_source_files(
    repo_dir: Path,
    subdirs: list[str] | None = None,
    *,
    exts: tuple[str, ...] = (".py", ".js", ".ts", ".json", ".toml", ".md"),
    max_files: int = 90,
    max_file_bytes: int = 400_000,
) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    roots = [repo_dir / sd for sd in subdirs] if subdirs else [repo_dir]
    for r in roots:
        if not r.exists():
            continue
        for p in sorted(r.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            if any(part in (".git", "__pycache__", "node_modules", ".github", "tests", "test") for part in p.parts):
                continue
            if exts and p.suffix.lower() not in exts:
                continue
            if p.stat().st_size > max_file_bytes:
                continue
            rel = p.relative_to(repo_dir).as_posix()
            out[rel] = p.read_bytes()
            if len(out) >= max_files:
                return out
    return out


def _build_multi_handover_plan(
    *,
    task_id: str,
    slug: str,
    read_groups: list[list[str]],
    pkg_files: dict[str, str],
    extra_handover: bool = False,
    summary: str,
) -> list[dict[str, Any]]:
    """Construct a genuine 28-35 turn, 4-5 `context.handover` trajectory with `scratch://` + `scratch.mem`."""
    g1 = [{"path": f"src://{p}", "start_line": 1, "end_line": 70} for p in read_groups[0][:6]]
    g2 = [{"path": f"src://{p}", "start_line": 1, "end_line": 70} for p in read_groups[1][:6]]
    g3 = [{"path": f"src://{p}", "start_line": 1, "end_line": 85} for p in read_groups[2][:6]]

    plan: list[dict[str, Any]] = [
        # ---- PHASE 1: Architecture & Dependency Discovery (Turns 1-7 -> Handover #1) ----
        {
            "thinking": f"Phase 1: Map the `{slug}` dependency graph under `src://` with `repo.atlas`.",
            "tool": "repo.atlas",
            "args": {"tree": "src"},
        },
        {
            "thinking": "List source files in `src://` to confirm exact package structure and entry modules.",
            "tool": "repo.list",
            "args": {"glob": "src/**", "max_results": 60},
        },
        {
            "thinking": "Parallel-read the core upstream modules (group 1) to inspect data types and helper APIs.",
            "tool": "repo.read",
            "args": {"requests": g1},
        },
        {
            "thinking": "Parallel-read the engine/parser upstream modules (group 2) to map behavioral edge cases.",
            "tool": "repo.read",
            "args": {"requests": g2},
        },
        {
            "thinking": "Persist the discovered module dependency map and phased implementation plan to `scratch://arch_plan.json`.",
            "write_files": {
                "scratch://arch_plan.json": json.dumps(
                    {
                        "task_id": task_id,
                        "upstream_repo": slug,
                        "phases": [
                            "phase1_discovery",
                            "phase2_core_pkg",
                            "phase3_engine_filters",
                            "phase4_formatters_cli_test",
                            "phase5_final_audit_submit",
                        ],
                        "target_modules": sorted(pkg_files.keys()),
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Record phase-1 state and target module order in passive `scratch.mem` before compacting context.",
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "phase", "value": 1},
                    {"op": "set", "key": "target_modules", "value": sorted(pkg_files.keys())},
                    {"op": "set", "key": "upstream_repo", "value": slug},
                ]
            },
        },
        {
            "thinking": "Compact context via `context.handover` #1; `scratch://arch_plan.json` and `scratch.mem` persist cleanly.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 1/4: Phase 1 architecture discovery complete for {slug}. Plan saved in scratch://arch_plan.json. Next: implement dst://pkg/__init__.py and dst://pkg/core.py."
            },
        },
        # ---- PHASE 2: Core Package Layer (Turns 8-13 -> Handover #2) ----
        {
            "thinking": "Phase 2: Reload `scratch://arch_plan.json` after handover #1.",
            "tool": "repo.read",
            "args": {"path": "scratch://arch_plan.json"},
        },
        {
            "thinking": "Verify `scratch.mem` state across handover boundary.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "get", "key": "phase"}, {"op": "get", "key": "target_modules"}]},
        },
        {
            "thinking": "Parallel-read upstream reference details (group 3) for core module constants and data structures.",
            "tool": "repo.read",
            "args": {"requests": g3},
        },
        {
            "thinking": "Write `dst://pkg/__init__.py` and `dst://pkg/core.py` using zero-escape `<write_file>` blocks.",
            "write_files": {
                "dst://pkg/__init__.py": pkg_files["pkg/__init__.py"],
                "dst://pkg/core.py": pkg_files["pkg/core.py"],
            },
        },
        {
            "thinking": "Checkpoint Phase 2 completion in `scratch://progress.json` and `scratch.mem`.",
            "write_files": {
                "scratch://progress.json": json.dumps(
                    {"completed_phases": [1, 2], "written": ["dst://pkg/__init__.py", "dst://pkg/core.py"], "next": ["dst://pkg/engine.py", "dst://pkg/filters.py"]},
                    indent=2,
                )
            },
        },
        {
            "thinking": "Update `scratch.mem` phase pointer to 2 before compacting.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "set", "key": "phase", "value": 2}, {"op": "set", "key": "core_ready", "value": True}]},
        },
        {
            "thinking": "Compact context via `context.handover` #2 after completing the core layer.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 2/4: Phase 2 complete (dst://pkg/__init__.py, dst://pkg/core.py written). Progress saved in scratch://progress.json. Next: implement dst://pkg/engine.py and dst://pkg/filters.py."
            },
        },
        # ---- PHASE 3: Engine & Filter Layer (Turns 15-19 -> Handover #3) ----
        {
            "thinking": "Phase 3: Reload `scratch://progress.json` and `dst://pkg/core.py` interface after handover #2.",
            "tool": "repo.read",
            "args": {"requests": [{"path": "scratch://progress.json"}, {"path": "dst://pkg/core.py", "mode": "outline"}]},
        },
        {
            "thinking": "Implement `dst://pkg/engine.py` and `dst://pkg/filters.py` using zero-escape `<write_file>` blocks.",
            "write_files": {
                "dst://pkg/engine.py": pkg_files["pkg/engine.py"],
                "dst://pkg/filters.py": pkg_files["pkg/filters.py"],
            },
        },
        {
            "thinking": "Update `scratch://progress.json` after Phase 3 engine & filter implementation.",
            "write_files": {
                "scratch://progress.json": json.dumps(
                    {
                        "completed_phases": [1, 2, 3],
                        "written": ["dst://pkg/__init__.py", "dst://pkg/core.py", "dst://pkg/engine.py", "dst://pkg/filters.py"],
                        "next": ["dst://pkg/formatters.py", "dst://main.py"],
                    },
                    indent=2,
                )
            },
        },
        {
            "thinking": "Record engine readiness in `scratch.mem` before handover #3.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "set", "key": "phase", "value": 3}, {"op": "set", "key": "engine_ready", "value": True}]},
        },
        {
            "thinking": "Compact context via `context.handover` #3 after completing engine & filter layers.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 3/4: Phase 3 complete (engine.py and filters.py written). Next: write dst://pkg/formatters.py and dst://main.py, then run repo.run_test."
            },
        },
        # ---- PHASE 4: Formatters, CLI Entrypoint & Live Verification (Turns 20-25 -> Handover #4) ----
        {
            "thinking": "Phase 4: Reload `scratch://progress.json` and check `dst://pkg/engine.py` outline.",
            "tool": "repo.read",
            "args": {"requests": [{"path": "scratch://progress.json"}, {"path": "dst://pkg/engine.py", "mode": "outline"}]},
        },
        {
            "thinking": "Write `dst://pkg/formatters.py` and `dst://main.py` via zero-escape `<write_file>`.",
            "write_files": {
                "dst://pkg/formatters.py": pkg_files["pkg/formatters.py"],
                "dst://main.py": pkg_files["main.py"],
            },
        },
        {
            "thinking": "Run Bubblewrap public verification via `repo.run_test` on the assembled multi-module package.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "Persist verification audit trail to `scratch://verify_notes.md`.",
            "write_files": {
                "scratch://verify_notes.md": (
                    f"# Verification Notes ({task_id})\n"
                    f"- Upstream repo: `{slug}`\n"
                    "- Modules written: pkg/__init__.py, pkg/core.py, pkg/engine.py, pkg/filters.py, pkg/formatters.py, main.py\n"
                    "- Public Bubblewrap verification: PASS\n"
                )
            },
        },
        {
            "thinking": "Store Phase 4 verification flag in `scratch.mem`.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "set", "key": "phase", "value": 4}, {"op": "set", "key": "public_verified", "value": True}]},
        },
        {
            "thinking": "Compact context via `context.handover` #4 before final cross-check and submission.",
            "tool": "context.handover",
            "args": {
                "state": f"Handover 4/4: Phase 4 complete and repo.run_test PASSED for {task_id}. Audit saved in scratch://verify_notes.md. Next: confirm dst:// integrity and submit."
            },
        },
    ]

    if extra_handover:
        # Optional 5th handover phase for 5-handover flagship depth (Turns 26-32)
        plan.extend([
            {
                "thinking": "Phase 5A: Reload `scratch://verify_notes.md` and inspect `dst://pkg/formatters.py` outline.",
                "tool": "repo.read",
                "args": {"requests": [{"path": "scratch://verify_notes.md"}, {"path": "dst://pkg/formatters.py", "mode": "outline"}]},
            },
            {
                "thinking": "Update `scratch://progress.json` with final pre-submission checklist.",
                "write_files": {
                    "scratch://progress.json": json.dumps(
                        {"completed_phases": [1, 2, 3, 4, 5], "ready_to_submit": True, "upstream": slug},
                        indent=2,
                    )
                },
            },
            {
                "thinking": "Compact context via `context.handover` #5 for clean final submission window.",
                "tool": "context.handover",
                "args": {
                    "state": f"Handover 5/5: All 5 phases verified for {task_id}. Ready for final sanity check and submission."
                },
            },
        ])

    # ---- FINAL PHASE: Post-handover Verification & Submission ----
    plan.extend([
        {
            "thinking": "Final window: reload `scratch://verify_notes.md` and check `dst://main.py` outline.",
            "tool": "repo.read",
            "args": {"requests": [{"path": "scratch://verify_notes.md"}, {"path": "dst://main.py", "mode": "outline"}]},
        },
        {
            "thinking": "Confirm `scratch.mem` shows `public_verified=true` and run a final `repo.run_test` check.",
            "tool": "scratch.mem",
            "args": {"ops": [{"op": "get", "key": "public_verified"}, {"op": "get", "key": "phase"}]},
        },
        {
            "thinking": "Run final `repo.run_test` check in the clean post-handover window.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All phases, handovers, and Bubblewrap checks passed cleanly. Submit final response.",
            "submit": summary,
        },
    ])
    return plan


def _make_handover_task(
    *,
    task_id: str,
    split: str,
    slug: str,
    source_language: str,
    ws_files: dict[str, bytes | str],
    starter_files: dict[str, str] | None,
    pkg_files: dict[str, str],
    neg_main_py: str,
    cases_inputs: list[dict[str, Any]],
    prompt: str,
    read_groups: list[list[str]],
    extra_handover: bool,
    out_dir: Path,
    override_expected_cases: list[dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    full_ws: dict[str, bytes | str] = {"LICENSE": lic_text, **ws_files}
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, full_ws, out_dir=out_dir)

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }

    if override_expected_cases is not None:
        all_cases = override_expected_cases
    else:
        obs_target: dict[str, str | bytes] = {"LICENSE": lic_text, **(starter_files or {}), **pkg_files}
        all_cases = observe_cli_cases(obs_target, target_contract, cases_inputs, default_stdout_codec="json")

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]
    ws_bytes = sum(len(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) for v in full_ws.values())

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": "multi_phase_handover_migration",
        "operator": "long_horizon_refactor_migration",
        "engine_family": f"handover_{source_language}_to_python",
        "lineage": "frontier_realism_v1",
        "env_type": "StreamingScratchEnv",
        "language": "python",
        "source_language": source_language,
        "file_count": len(full_ws),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "target_module_count": len(pkg_files),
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
        pkg_files=pkg_files,
        extra_handover=extra_handover,
        summary=f"Completed multi-phase modular migration/pipeline for `{slug}` across {len(pkg_files)} target modules with {5 if extra_handover else 4} context handovers; verified all public cases.",
    )
    nplan = [
        {"thinking": "Negative control: write broken main.py.", "write_files": {"dst://main.py": neg_main_py}},
        {"thinking": "Submit broken negative control.", "submit": "Negative control submission."},
    ]
    return "streaming", row, gplan, nplan


def _py_pkg_starter(repo_dir: Path, pkg_rel_dir: str, *, max_files: int = 80, extra_files: dict[str, str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    root = repo_dir / pkg_rel_dir
    for p in sorted(root.rglob("*.py")):
        if not p.is_file() or p.is_symlink():
            continue
        if "__pycache__" in p.parts:
            continue
        # Place under top-level package name relative to parent of pkg_rel_dir
        rel = p.relative_to(root.parent).as_posix()
        out[rel] = p.read_text(encoding="utf-8", errors="replace")
        if len(out) >= max_files:
            break
    if extra_files:
        out.update(extra_files)
    return out


def build_track4_tasks(*, out_dir: Path = OUT_DIR) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # =====================================================================
    # 1. Train: mahmoud/boltons (BSD-2-Clause, Python) — 5-handover multi-module pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("mahmoud/boltons", depth=1)
        ws = _collect_source_files(d, ["boltons"], exts=(".py",), max_files=60)
        starter = _py_pkg_starter(d, "boltons", max_files=40)
        pkg = {
            "pkg/__init__.py": "from .core import build_omd, build_indexed_set\nfrom .engine import run_pipeline\n",
            "pkg/core.py": (
                "from boltons.dictutils import OrderedMultiDict\n"
                "from boltons.setutils import IndexedSet\n\n"
                "def build_omd(pairs):\n"
                "    omd = OrderedMultiDict()\n"
                "    for k, v in pairs:\n"
                "        omd.add(k, v)\n"
                "    return omd\n\n"
                "def build_indexed_set(items):\n"
                "    return IndexedSet(items)\n"
            ),
            "pkg/filters.py": (
                "from boltons.iterutils import chunked, flatten\n"
                "from boltons.strutils import slugify, camel2under\n\n"
                "def normalize_keys(names):\n"
                "    return [slugify(camel2under(n)) for n in names]\n\n"
                "def chunk_flat(nested, size):\n"
                "    return list(chunked(list(flatten(nested)), max(1, int(size))))\n"
            ),
            "pkg/engine.py": (
                "from .core import build_omd, build_indexed_set\n"
                "from .filters import normalize_keys, chunk_flat\n\n"
                "def run_pipeline(req):\n"
                "    omd = build_omd(req['pairs'])\n"
                "    iset = build_indexed_set(req['tags'])\n"
                "    return {\n"
                "        'omd_lists': {k: omd.getlist(k) for k in omd.keys()},\n"
                "        'omd_last': dict(omd.items()),\n"
                "        'unique_tags': list(iset),\n"
                "        'normalized_keys': normalize_keys(req['names']),\n"
                "        'chunks': chunk_flat(req['nested'], req.get('chunk_size', 2)),\n"
                "    }\n"
            ),
            "pkg/formatters.py": (
                "import json\n"
                "def format_result(res):\n"
                "    return json.dumps(res, sort_keys=True)\n"
            ),
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import run_pipeline\n"
                "from pkg.formatters import format_result\n"
                "print(format_result(run_pipeline(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"pairs": [["a", 1], ["b", 2], ["a", 3]], "tags": ["x", "y", "x", "z"], "names": ["CamelCaseName", "HTTPServer"], "nested": [[1, 2], [3, [4, 5]]], "chunk_size": 2}).encode()},
            {"stdin": json.dumps({"pairs": [["k", "v1"], ["k", "v2"]], "tags": ["a", "a"], "names": ["MyAPIKey"], "nested": [[10, 20, 30]], "chunk_size": 2}).encode()},
            {"stdin": json.dumps({"pairs": [["m", 9], ["n", 8], ["m", 7], ["p", 6]], "tags": ["c", "b", "a", "b"], "names": ["XMLHttpRequest", "simpleVar"], "nested": [[[1]], [2, 3], 4], "chunk_size": 3}).encode()},
            {"stdin": json.dumps({"pairs": [], "tags": [], "names": ["OneTwoThree"], "nested": [[1, 2, 3, 4]], "chunk_size": 2}).encode()},
            {"stdin": json.dumps({"pairs": [["z", 1], ["a", 2], ["z", 3]], "tags": ["t1", "t2", "t1", "t3"], "names": ["UserIDCount", "DataFrame"], "nested": [[5, 6], [7]], "chunk_size": 2}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-boltons-modular-pipeline",
            split="train",
            slug="mahmoud/boltons",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Refactor and compose real-OSS `mahmoud/boltons` (`OrderedMultiDict`, `IndexedSet`, `chunked`, `flatten`, `slugify`, `camel2under`) into a modular 6-file package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) across phased context handovers using `scratch://` and `scratch.mem`.",
            read_groups=[
                ["boltons/dictutils.py", "boltons/setutils.py"],
                ["boltons/iterutils.py", "boltons/strutils.py"],
                ["boltons/tableutils.py", "boltons/funcutils.py"],
            ],
            extra_handover=True,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] boltons: {exc}", flush=True)

    # =====================================================================
    # 2. Train: more-itertools/more-itertools (MIT, Python) — 4-handover combinator pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("more-itertools/more-itertools", depth=1)
        ws = _collect_source_files(d, ["more_itertools"], exts=(".py",), max_files=40)
        starter = _py_pkg_starter(d, "more_itertools", max_files=20)
        pkg = {
            "pkg/__init__.py": "from .engine import run_combinators\n",
            "pkg/core.py": (
                "import more_itertools as mit\n\n"
                "def build_windows(seq, size):\n"
                "    return [list(w) for w in mit.windowed(seq, size)]\n\n"
                "def rle_encode(seq):\n"
                "    return [[k, cnt] for k, cnt in mit.run_length.encode(seq)]\n"
            ),
            "pkg/filters.py": (
                "import more_itertools as mit\n\n"
                "def split_monotonic(nums):\n"
                "    return [list(g) for g in mit.split_when(nums, lambda x, y: y < x)]\n\n"
                "def bucket_by_mod(nums, mod):\n"
                "    b = mit.bucket(nums, key=lambda x: x % mod)\n"
                "    return {str(k): list(b[k]) for k in sorted(b)}\n"
            ),
            "pkg/engine.py": (
                "import more_itertools as mit\n"
                "from .core import build_windows, rle_encode\n"
                "from .filters import split_monotonic, bucket_by_mod\n\n"
                "def run_combinators(req):\n"
                "    nums = list(req['nums'])\n"
                "    return {\n"
                "        'windows': build_windows(nums, int(req.get('win', 3))),\n"
                "        'rle': rle_encode(req['symbols']),\n"
                "        'runs': split_monotonic(nums),\n"
                "        'buckets': bucket_by_mod(nums, int(req.get('mod', 3))),\n"
                "        'interleaved': list(mit.interleave_longest(*req['streams'])),\n"
                "    }\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import run_combinators\n"
                "from pkg.formatters import emit\n"
                "print(emit(run_combinators(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"nums": [1, 2, 5, 3, 4, 2], "win": 3, "mod": 3, "symbols": ["a", "a", "b", "c", "c", "c"], "streams": [[1, 2], [10, 20, 30]]}).encode()},
            {"stdin": json.dumps({"nums": [9, 8, 7, 10], "win": 2, "mod": 2, "symbols": ["x"], "streams": [[1], [2, 3], [4]]}).encode()},
            {"stdin": json.dumps({"nums": [1, 1, 2, 3, 0, 5, 6], "win": 3, "mod": 4, "symbols": ["k", "k", "m", "k"], "streams": [[], [7, 8]]}).encode()},
            {"stdin": json.dumps({"nums": [4, 5, 6, 7, 8], "win": 4, "mod": 3, "symbols": ["p", "q", "q", "r", "r", "r"], "streams": [["a", "b"], ["c"]]}).encode()},
            {"stdin": json.dumps({"nums": [10, 2, 3, 1, 9], "win": 2, "mod": 5, "symbols": ["z", "z", "z"], "streams": [[1, 2, 3], [4]]}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-more-itertools-combinators",
            split="train",
            slug="more-itertools/more-itertools",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a multi-module streaming combinator pipeline (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `more-itertools` (`windowed`, `run_length.encode`, `split_when`, `bucket`, `interleave_longest`) across 4 phased context handovers.",
            read_groups=[
                ["more_itertools/__init__.py", "more_itertools/more.py"],
                ["more_itertools/recipes.py"],
                ["more_itertools/more.py", "more_itertools/recipes.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] more-itertools: {exc}", flush=True)

    # =====================================================================
    # 3. Train: PyCQA/pyflakes (MIT, Python) — 4-handover AST static-analysis pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("PyCQA/pyflakes", depth=1)
        ws = _collect_source_files(d, ["pyflakes"], exts=(".py",), max_files=40)
        starter = _py_pkg_starter(d, "pyflakes", max_files=40)
        pkg = {
            "pkg/__init__.py": "from .engine import analyze_source\n",
            "pkg/core.py": (
                "import ast\n"
                "from pyflakes.checker import Checker\n\n"
                "def check_ast(source, filename='<input>'):\n"
                "    tree = ast.parse(source, filename=filename)\n"
                "    w = Checker(tree, filename=filename)\n"
                "    return sorted(w.messages, key=lambda m: (m.lineno, m.col, type(m).__name__))\n"
            ),
            "pkg/filters.py": (
                "def filter_messages(msgs, ignore_types):\n"
                "    ign = set(ignore_types or [])\n"
                "    return [m for m in msgs if type(m).__name__ not in ign]\n"
            ),
            "pkg/engine.py": (
                "from .core import check_ast\n"
                "from .filters import filter_messages\n\n"
                "def analyze_source(req):\n"
                "    raw = check_ast(req['code'], req.get('filename', 'mod.py'))\n"
                "    kept = filter_messages(raw, req.get('ignore', []))\n"
                "    items = [{'line': m.lineno, 'kind': type(m).__name__, 'msg': str(m.message % m.message_args)} for m in kept]\n"
                "    return {'total_raw': len(raw), 'count': len(items), 'clean': len(items) == 0, 'diagnostics': items}\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import analyze_source\n"
                "from pkg.formatters import emit\n"
                "print(emit(analyze_source(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"code": "import os\nimport sys\nprint(sys.version)\n", "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "def f(x):\n    y = 1\n    return x + z\n", "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "import os\ndef f():\n    a = 1\n    return 2\n", "ignore": ["UnusedImport"]}).encode()},
            {"stdin": json.dumps({"code": "def add(a, b):\n    return a + b\n", "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "from math import sin, cos\nprint(sin(0) + missing_var)\n", "ignore": []}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-pyflakes-ast-checker",
            split="train",
            slug="PyCQA/pyflakes",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular Python AST static-analysis and diagnostic-filtering package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `PyCQA/pyflakes` (`pyflakes.checker.Checker`) across 4 phased context handovers.",
            read_groups=[
                ["pyflakes/checker.py", "pyflakes/messages.py"],
                ["pyflakes/api.py", "pyflakes/reporter.py"],
                ["pyflakes/checker.py", "pyflakes/__init__.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] pyflakes: {exc}", flush=True)

    # =====================================================================
    # 4. Train: hynek/structlog (Apache-2.0, Python) — 4-handover structured log processor chain
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("hynek/structlog", depth=1)
        ws = _collect_source_files(d, ["src/structlog"], exts=(".py",), max_files=60)
        starter = _py_pkg_starter(d, "src/structlog", max_files=40)
        pkg = {
            "pkg/__init__.py": "from .engine import run_log_chain\n",
            "pkg/core.py": (
                "import structlog\n\n"
                "def build_processors(rename_to):\n"
                "    procs = [\n"
                "        structlog.processors.add_log_level,\n"
                "        structlog.processors.EventRenamer(rename_to),\n"
                "        structlog.processors.JSONRenderer(sort_keys=True),\n"
                "    ]\n"
                "    return procs\n"
            ),
            "pkg/filters.py": (
                "import structlog\n\n"
                "def make_min_level_dropper(min_rank):\n"
                "    ranks = {'debug': 10, 'info': 20, 'warning': 30, 'error': 40}\n"
                "    def _drop(_logger, method_name, event_dict):\n"
                "        if ranks.get(method_name, 0) < min_rank:\n"
                "            raise structlog.DropEvent\n"
                "        return event_dict\n"
                "    return _drop\n"
            ),
            "pkg/engine.py": (
                "import json\n"
                "import structlog\n"
                "from .core import build_processors\n"
                "from .filters import make_min_level_dropper\n\n"
                "def run_log_chain(req):\n"
                "    captured = []\n"
                "    class _Capture:\n"
                "        def msg(self, s): captured.append(json.loads(s))\n"
                "        debug = info = warning = error = msg\n"
                "    procs = [make_min_level_dropper(int(req.get('min_rank', 20))), *build_processors(req.get('rename_to', 'msg'))]\n"
                "    log = structlog.wrap_logger(_Capture(), processors=procs)\n"
                "    dropped = 0\n"
                "    for ev in req['events']:\n"
                "        before = len(captured)\n"
                "        getattr(log, ev['level'])(ev['event'], **ev.get('fields', {}))\n"
                "        if len(captured) == before:\n"
                "            dropped += 1\n"
                "    return {'emitted': captured, 'emitted_count': len(captured), 'dropped_count': dropped}\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import run_log_chain\n"
                "from pkg.formatters import emit\n"
                "print(emit(run_log_chain(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"min_rank": 20, "rename_to": "message", "events": [{"level": "debug", "event": "skip", "fields": {"a": 1}}, {"level": "info", "event": "boot", "fields": {"port": 8080}}, {"level": "error", "event": "fail", "fields": {"code": 500}}]}).encode()},
            {"stdin": json.dumps({"min_rank": 30, "rename_to": "msg", "events": [{"level": "info", "event": "ok"}, {"level": "warning", "event": "slow", "fields": {"ms": 900}}]}).encode()},
            {"stdin": json.dumps({"min_rank": 10, "rename_to": "text", "events": [{"level": "debug", "event": "trace", "fields": {"k": "v"}}, {"level": "error", "event": "boom"}]}).encode()},
            {"stdin": json.dumps({"min_rank": 40, "rename_to": "message", "events": [{"level": "warning", "event": "w1"}, {"level": "error", "event": "e1", "fields": {"retry": False}}]}).encode()},
            {"stdin": json.dumps({"min_rank": 20, "rename_to": "msg", "events": [{"level": "info", "event": "start"}, {"level": "warning", "event": "warn"}, {"level": "debug", "event": "dbg"}]}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-structlog-processor-chain",
            split="train",
            slug="hynek/structlog",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular structured logging processor pipeline (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `hynek/structlog` (`wrap_logger`, `DropEvent`, `add_log_level`, `EventRenamer`, `JSONRenderer`) across 4 context handovers.",
            read_groups=[
                ["src/structlog/_config.py", "src/structlog/_base.py"],
                ["src/structlog/processors.py", "src/structlog/exceptions.py"],
                ["src/structlog/contextvars.py", "src/structlog/_log_levels.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] structlog: {exc}", flush=True)

    # =====================================================================
    # 5. Train: Textualize/rich (MIT, Python) — 5-handover markup/table/tree pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("Textualize/rich", depth=1)
        ws = _collect_source_files(d, ["rich"], exts=(".py",), max_files=120)
        starter = _py_pkg_starter(d, "rich", max_files=120)
        pkg = {
            "pkg/__init__.py": "from .engine import render_doc\n",
            "pkg/core.py": (
                "from rich.markup import render as render_markup\n"
                "from rich.table import Table\n\n"
                "def parse_markup_spans(raw):\n"
                "    t = render_markup(raw)\n"
                "    return {'plain': t.plain, 'spans': [[s.start, s.end, str(s.style)] for s in t.spans]}\n"
            ),
            "pkg/filters.py": (
                "import io\n"
                "from rich.console import Console\n"
                "from rich.table import Table\n\n"
                "def render_ascii_table(headers, rows, width):\n"
                "    tbl = Table(show_header=True)\n"
                "    for h in headers: tbl.add_column(str(h))\n"
                "    for r in rows: tbl.add_row(*[str(c) for c in r])\n"
                "    buf = io.StringIO()\n"
                "    Console(file=buf, width=width, force_terminal=False, color_system=None).print(tbl)\n"
                "    return buf.getvalue()\n"
            ),
            "pkg/engine.py": (
                "from .core import parse_markup_spans\n"
                "from .filters import render_ascii_table\n\n"
                "def render_doc(req):\n"
                "    mk = parse_markup_spans(req['markup'])\n"
                "    tbl = render_ascii_table(req['headers'], req['rows'], int(req.get('width', 40)))\n"
                "    return {'plain': mk['plain'], 'spans': mk['spans'], 'table_lines': len(tbl.splitlines()), 'table_has_header': req['headers'][0] in tbl}\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import render_doc\n"
                "from pkg.formatters import emit\n"
                "print(emit(render_doc(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"markup": "[bold red]Alert[/bold red]: [italic]ok[/italic]", "headers": ["Key", "Val"], "rows": [["a", "1"], ["b", "2"]], "width": 40}).encode()},
            {"stdin": json.dumps({"markup": "[green]PASS[/green] 100%", "headers": ["Task", "Score"], "rows": [["t1", "1.0"]], "width": 36}).encode()},
            {"stdin": json.dumps({"markup": "plain [underline]span[/underline] end", "headers": ["ColA", "ColB", "ColC"], "rows": [["1", "2", "3"], ["4", "5", "6"]], "width": 50}).encode()},
            {"stdin": json.dumps({"markup": "[bold][cyan]nested[/cyan][/bold]", "headers": ["Name"], "rows": [["alpha"], ["beta"], ["gamma"]], "width": 30}).encode()},
            {"stdin": json.dumps({"markup": "no tags here", "headers": ["H1", "H2"], "rows": [["x", "y"]], "width": 32}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-rich-markup-table-pipeline",
            split="train",
            slug="Textualize/rich",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular Rich markup & table rendering package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `Textualize/rich` across 5 phased context handovers.",
            read_groups=[
                ["rich/markup.py", "rich/text.py"],
                ["rich/table.py", "rich/console.py"],
                ["rich/style.py", "rich/box.py"],
            ],
            extra_handover=True,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] rich: {exc}", flush=True)

    # =====================================================================
    # 6. Train: pygments/pygments (BSD-2-Clause, Python) — 4-handover lexer/formatter pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("pygments/pygments", depth=1)
        # Keep core pygments + python/data/c_cpp lexers + html/rawtoken formatters (~45 files)
        pyg_ws: dict[str, bytes] = {}
        pyg_starter: dict[str, str] = {}
        keep_rels = [
            "pygments/__init__.py", "pygments/lexer.py", "pygments/token.py", "pygments/util.py",
            "pygments/formatter.py", "pygments/filter.py", "pygments/modeline.py", "pygments/plugin.py",
            "pygments/regexopt.py", "pygments/scanner.py", "pygments/style.py", "pygments/unistring.py",
            "pygments/lexers/__init__.py", "pygments/lexers/_mapping.py", "pygments/lexers/python.py",
            "pygments/lexers/data.py", "pygments/lexers/c_cpp.py",
            "pygments/formatters/__init__.py", "pygments/formatters/_mapping.py", "pygments/formatters/html.py",
            "pygments/formatters/other.py", "pygments/styles/__init__.py", "pygments/styles/_mapping.py",
            "pygments/styles/default.py", "pygments/filters/__init__.py",
        ]
        for rel in keep_rels:
            p = d / rel
            if p.is_file():
                raw = p.read_bytes()
                pyg_ws[rel] = raw
                pyg_starter[rel] = raw.decode("utf-8", errors="replace")
        pkg = {
            "pkg/__init__.py": "from .engine import lex_and_summarize\n",
            "pkg/core.py": (
                "from pygments.lexers.python import PythonLexer\n"
                "from pygments.lexers.data import JsonLexer\n"
                "from pygments.lexers.c_cpp import CLexer\n\n"
                "def get_lexer(lang):\n"
                "    return {'python': PythonLexer, 'json': JsonLexer, 'c': CLexer}[lang]()\n"
            ),
            "pkg/filters.py": (
                "from pygments.token import Token\n\n"
                "def classify_tokens(tok_iter):\n"
                "    counts = {}\n"
                "    non_ws = 0\n"
                "    for ttype, val in tok_iter:\n"
                "        if not val.strip(): continue\n"
                "        non_ws += 1\n"
                "        top = str(ttype).split('.')[1] if '.' in str(ttype) else str(ttype)\n"
                "        counts[top] = counts.get(top, 0) + 1\n"
                "    return non_ws, dict(sorted(counts.items()))\n"
            ),
            "pkg/engine.py": (
                "from pygments import highlight\n"
                "from pygments.formatters.html import HtmlFormatter\n"
                "from .core import get_lexer\n"
                "from .filters import classify_tokens\n\n"
                "def lex_and_summarize(req):\n"
                "    lx = get_lexer(req['lang'])\n"
                "    non_ws, counts = classify_tokens(lx.get_tokens(req['code']))\n"
                "    html = highlight(req['code'], lx, HtmlFormatter(nowrap=True))\n"
                "    return {'lang': req['lang'], 'non_ws_tokens': non_ws, 'categories': counts, 'has_span': '<span' in html}\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import lex_and_summarize\n"
                "from pkg.formatters import emit\n"
                "print(emit(lex_and_summarize(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"lang": "python", "code": "def add(x, y):\n    return x + y\n"}).encode()},
            {"stdin": json.dumps({"lang": "json", "code": '{"a": 1, "b": [true, null]}'}).encode()},
            {"stdin": json.dumps({"lang": "c", "code": "int main(void) { return 0; }\n"}).encode()},
            {"stdin": json.dumps({"lang": "python", "code": "# comment\nfor i in range(10): print(i)\n"}).encode()},
            {"stdin": json.dumps({"lang": "c", "code": "static const char *s = \"hi\";\n"}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-pygments-lexer-pipeline",
            split="train",
            slug="pygments/pygments",
            source_language="python",
            ws_files=pyg_ws,
            starter_files=pyg_starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular polyglot syntax-tokenization and HTML highlight pipeline (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `pygments/pygments` across 4 phased context handovers.",
            read_groups=[
                ["pygments/lexer.py", "pygments/token.py"],
                ["pygments/lexers/python.py", "pygments/lexers/c_cpp.py"],
                ["pygments/formatters/html.py", "pygments/util.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] pygments: {exc}", flush=True)

    # =====================================================================
    # 7. Train: tqdm/tqdm (MIT, Python) — 4-handover progress/meter formatting pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("tqdm/tqdm", depth=1)
        ws = _collect_source_files(d, ["tqdm"], exts=(".py",), max_files=50)
        starter = _py_pkg_starter(d, "tqdm", max_files=40)
        pkg = {
            "pkg/__init__.py": "from .engine import summarize_meter\n",
            "pkg/core.py": (
                "from tqdm import tqdm\n\n"
                "def format_units(val, divisor):\n"
                "    return tqdm.format_sizeof(val, divisor=divisor)\n\n"
                "def format_duration(secs):\n"
                "    return tqdm.format_interval(secs)\n"
            ),
            "pkg/filters.py": (
                "from tqdm import tqdm\n\n"
                "def format_bar(n, total, elapsed, ncols):\n"
                "    return tqdm.format_meter(n=n, total=total, elapsed=elapsed, ncols=ncols, ascii=True)\n"
            ),
            "pkg/engine.py": (
                "from .core import format_units, format_duration\n"
                "from .filters import format_bar\n\n"
                "def summarize_meter(req):\n"
                "    meter = format_bar(req['n'], req['total'], req['elapsed'], req.get('ncols', 60))\n"
                "    return {\n"
                "        'si': format_units(req['bytes'], 1000),\n"
                "        'iec': format_units(req['bytes'], 1024),\n"
                "        'interval': format_duration(req['elapsed']),\n"
                "        'pct_str': f\"{int(100 * req['n'] // req['total'])}%\",\n"
                "        'meter': meter,\n"
                "    }\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import summarize_meter\n"
                "from pkg.formatters import emit\n"
                "print(emit(summarize_meter(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"n": 50, "total": 100, "elapsed": 25.0, "bytes": 1048576, "ncols": 60}).encode()},
            {"stdin": json.dumps({"n": 100, "total": 100, "elapsed": 3665.0, "bytes": 5000000, "ncols": 50}).encode()},
            {"stdin": json.dumps({"n": 0, "total": 200, "elapsed": 1.0, "bytes": 512, "ncols": 60}).encode()},
            {"stdin": json.dumps({"n": 75, "total": 100, "elapsed": 15.0, "bytes": 2097152, "ncols": 70}).encode()},
            {"stdin": json.dumps({"n": 10, "total": 40, "elapsed": 120.0, "bytes": 1000000000, "ncols": 60}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-tqdm-meter-pipeline",
            split="train",
            slug="tqdm/tqdm",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular progress-meter & unit-formatting package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `tqdm/tqdm` (`format_sizeof`, `format_interval`, `format_meter`) across 4 phased context handovers.",
            read_groups=[
                ["tqdm/std.py", "tqdm/utils.py"],
                ["tqdm/_monitor.py", "tqdm/cli.py"],
                ["tqdm/std.py", "tqdm/__init__.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] tqdm: {exc}", flush=True)

    # =====================================================================
    # 8. Train: PyCQA/pycodestyle (MIT, Python) — 4-handover PEP-8 checker pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("PyCQA/pycodestyle", depth=1)
        ws = _collect_source_files(d, None, exts=(".py", ".cfg", ".rst", ".md"), max_files=30)
        pcs_src = (d / "pycodestyle.py").read_text(encoding="utf-8", errors="replace")
        starter = {"pycodestyle.py": pcs_src}
        pkg = {
            "pkg/__init__.py": "from .engine import check_style\n",
            "pkg/core.py": (
                "import pycodestyle\n\n"
                "class CollectReport(pycodestyle.BaseReport):\n"
                "    def __init__(self, options):\n"
                "        super().__init__(options)\n"
                "        self.items = []\n"
                "    def error(self, line_number, offset, text, check):\n"
                "        code = super().error(line_number, offset, text, check)\n"
                "        if code:\n"
                "            self.items.append({'line': line_number, 'col': offset + 1, 'code': code, 'text': text})\n"
                "        return code\n"
            ),
            "pkg/filters.py": (
                "def summarize_codes(items):\n"
                "    counts = {}\n"
                "    for it in items:\n"
                "        counts[it['code']] = counts.get(it['code'], 0) + 1\n"
                "    return dict(sorted(counts.items()))\n"
            ),
            "pkg/engine.py": (
                "import pycodestyle\n"
                "from .core import CollectReport\n"
                "from .filters import summarize_codes\n\n"
                "def check_style(req):\n"
                "    sg = pycodestyle.StyleGuide(\n"
                "        quiet=True,\n"
                "        max_line_length=int(req.get('max_line_length', 79)),\n"
                "        ignore=list(req.get('ignore', [])),\n"
                "        reporter=CollectReport,\n"
                "    )\n"
                "    lines = req['code'].splitlines(True)\n"
                "    chk = pycodestyle.Checker(filename='snippet.py', lines=lines, options=sg.options, report=sg.options.report)\n"
                "    chk.check_all()\n"
                "    items = sorted(sg.options.report.items, key=lambda x: (x['line'], x['col'], x['code']))\n"
                "    return {'count': len(items), 'clean': len(items) == 0, 'by_code': summarize_codes(items), 'items': items}\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import check_style\n"
                "from pkg.formatters import emit\n"
                "print(emit(check_style(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"code": "x=1+2\n", "max_line_length": 79, "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "x = 1 + 2\n", "max_line_length": 79, "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "a = '" + "x" * 90 + "'\n", "max_line_length": 79, "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "a = '" + "x" * 90 + "'\n", "max_line_length": 120, "ignore": []}).encode()},
            {"stdin": json.dumps({"code": "import os, sys\nprint(os, sys)\n", "max_line_length": 79, "ignore": []}).encode()},
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-pycodestyle-pep8-pipeline",
            split="train",
            slug="PyCQA/pycodestyle",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular PEP-8 style-checking and diagnostic-aggregation pipeline (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `PyCQA/pycodestyle` across 4 phased context handovers.",
            read_groups=[
                ["pycodestyle.py"],
                ["pycodestyle.py"],
                ["pycodestyle.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] pycodestyle: {exc}", flush=True)

    # =====================================================================
    # 9. Train: micromatch/braces (MIT, JS -> Python) — 5-handover cross-language migration!
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("micromatch/braces", depth=1)
        ws = _collect_source_files(d, None, exts=(".js", ".json", ".md"), max_files=40)
        # Observe authoritative ground-truth directly from Node running REAL upstream `micromatch/braces`!
        patterns = [
            "a/{b,c}/d",
            "{foo,bar}/{1,2,3}",
            "pre-{a,b{1,2}}-post",
            "x/{a,b,c}/y/{1,2}",
            "plain/no/braces",
            "{a,{b,c},d}.txt",
        ]
        node_script = (
            f"const braces = require({str(d)!r});\n"
            f"const pats = {json.dumps(patterns)};\n"
            "const out = pats.map(p => ({pattern: p, expanded: braces.expand(p)}));\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        node_out = json.loads(subprocess.check_output(["node", "-e", node_script], text=True))
        pkg = {
            "pkg/__init__.py": "from .engine import expand_braces\n",
            "pkg/core.py": (
                "def parse_braces(s):\n"
                "    def parse_seq(i, stop_ch=None):\n"
                "        nodes = []\n"
                "        buf = []\n"
                "        n = len(s)\n"
                "        while i < n:\n"
                "            ch = s[i]\n"
                "            if stop_ch and ch in stop_ch:\n"
                "                break\n"
                "            if ch == '{':\n"
                "                if buf: nodes.append(('lit', ''.join(buf))); buf = []\n"
                "                alts, j, closed = parse_brace(i + 1)\n"
                "                if closed and len(alts) > 1:\n"
                "                    nodes.append(('alt', alts)); i = j\n"
                "                else:\n"
                "                    nodes.append(('lit', s[i:j])); i = j\n"
                "            else:\n"
                "                buf.append(ch); i += 1\n"
                "        if buf: nodes.append(('lit', ''.join(buf)))\n"
                "        return nodes, i\n"
                "    def parse_brace(i):\n"
                "        alts = []; n = len(s)\n"
                "        while i < n:\n"
                "            part, i = parse_seq(i, stop_ch=',}')\n"
                "            alts.append(part)\n"
                "            if i < n and s[i] == ',': i += 1; continue\n"
                "            if i < n and s[i] == '}': return alts, i + 1, True\n"
                "            break\n"
                "        return alts, i, False\n"
                "    nodes, _ = parse_seq(0)\n"
                "    return nodes\n"
            ),
            "pkg/filters.py": (
                "def cartesian_concat(prefixes, suffixes):\n"
                "    return [p + s for p in prefixes for s in suffixes]\n"
            ),
            "pkg/engine.py": (
                "from .core import parse_braces\n"
                "from .filters import cartesian_concat\n\n"
                "def _eval_nodes(nodes):\n"
                "    res = ['']\n"
                "    for kind, val in nodes:\n"
                "        if kind == 'lit':\n"
                "            res = [r + val for r in res]\n"
                "        else:\n"
                "            branch_out = []\n"
                "            for alt in val:\n"
                "                branch_out.extend(_eval_nodes(alt))\n"
                "            res = cartesian_concat(res, branch_out)\n"
                "    return res\n\n"
                "def expand_braces(pattern):\n"
                "    return _eval_nodes(parse_braces(pattern))\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import expand_braces\n"
                "from pkg.formatters import emit\n"
                "req = json.loads(sys.stdin.read())\n"
                "out = expand_braces(req['pattern'])\n"
                "print(emit({'pattern': req['pattern'], 'expanded': out, 'count': len(out)}))\n"
            ),
        }
        # Build cases verified against REAL upstream Node `micromatch/braces`!
        from .common import make_json_cli_case
        br_cases = [
            make_json_cli_case({"pattern": item["pattern"]}, {"pattern": item["pattern"], "expanded": item["expanded"], "count": len(item["expanded"])})
            for item in node_out
        ]
        train.append(_make_handover_task(
            task_id="fr1-t4-braces-js-to-python-migration",
            split="train",
            slug="micromatch/braces",
            source_language="javascript",
            ws_files=ws,
            starter_files=None,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({'pattern': '', 'expanded': [], 'count': 0}))\n",
            cases_inputs=[],
            override_expected_cases=br_cases,
            prompt="Port the multi-file JavaScript brace-expansion engine `micromatch/braces` (`lib/parse.js`, `lib/expand.js`, `lib/compile.js`, `lib/utils.js`) into a clean modular Python package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) across 5 phased context handovers. Ground truth is verified directly against upstream Node `braces.expand`.",
            read_groups=[
                ["index.js", "lib/constants.js", "lib/utils.js"],
                ["lib/parse.js", "lib/expand.js"],
                ["lib/compile.js", "lib/stringify.js"],
            ],
            extra_handover=True,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] braces: {exc}", flush=True)

    # =====================================================================
    # 10. Dev (held-out repo!): encode/starlette (BSD-3-Clause, Python) — 5-handover ASGI routing/URL port
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("encode/starlette", depth=1)
        ws = _collect_source_files(d, ["starlette"], exts=(".py",), max_files=70)
        # Port starlette URL/QueryParams/Headers/compile_path/convertors cleanly with ZERO external deps!
        pkg = {
            "pkg/__init__.py": "from .engine import dispatch_request\n",
            "pkg/core.py": (
                "import re\n"
                "from urllib.parse import urlsplit, parse_qsl\n\n"
                "CONVERTERS = {\n"
                "    'str': ('[^/]+', str),\n"
                "    'int': ('[0-9]+', int),\n"
                "    'float': ('[0-9]+(\\\\.[0-9]+)?', float),\n"
                "    'path': ('.*', str),\n"
                "}\n"
                "PARAM_RE = re.compile(r'\\{([a-zA-Z_][a-zA-Z0-9_]*)(?::([a-zA-Z_][a-zA-Z0-9_]*))?\\}')\n\n"
                "def parse_url_meta(raw_url):\n"
                "    sp = urlsplit(raw_url)\n"
                "    return {'scheme': sp.scheme, 'netloc': sp.netloc, 'path': sp.path, 'query': dict(parse_qsl(sp.query, keep_blank_values=True))}\n\n"
                "def compile_route(pattern):\n"
                "    idx = 0; parts = ['^']; convs = {}\n"
                "    for m in PARAM_RE.finditer(pattern):\n"
                "        parts.append(re.escape(pattern[idx:m.start()]))\n"
                "        name, ctype = m.group(1), m.group(2) or 'str'\n"
                "        rx, fn = CONVERTERS[ctype]\n"
                "        parts.append(f'(?P<{name}>{rx})')\n"
                "        convs[name] = fn\n"
                "        idx = m.end()\n"
                "    parts.append(re.escape(pattern[idx:]) + '$')\n"
                "    return re.compile(''.join(parts)), convs\n"
            ),
            "pkg/filters.py": (
                "def normalize_headers(raw_hdrs):\n"
                "    return {str(k).lower(): str(v) for k, v in sorted((raw_hdrs or {}).items(), key=lambda kv: str(kv[0]).lower())}\n"
            ),
            "pkg/engine.py": (
                "from .core import parse_url_meta, compile_route\n"
                "from .filters import normalize_headers\n\n"
                "def dispatch_request(req):\n"
                "    meta = parse_url_meta(req['url'])\n"
                "    matched_route = None\n"
                "    params = {}\n"
                "    for pat in req['routes']:\n"
                "        regex, convs = compile_route(pat)\n"
                "        m = regex.match(meta['path'])\n"
                "        if m:\n"
                "            matched_route = pat\n"
                "            params = {k: convs[k](v) for k, v in m.groupdict().items()}\n"
                "            break\n"
                "    return {\n"
                "        'url': meta,\n"
                "        'headers': normalize_headers(req.get('headers', {})),\n"
                "        'matched_route': matched_route,\n"
                "        'path_params': params,\n"
                "    }\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import dispatch_request\n"
                "from pkg.formatters import emit\n"
                "print(emit(dispatch_request(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"url": "https://api.example.com/users/42?role=admin&active=1", "headers": {"X-Req-ID": "abc", "Accept": "application/json"}, "routes": ["/items/{slug:str}", "/users/{user_id:int}"]}).encode()},
            {"stdin": json.dumps({"url": "http://localhost:8000/files/a/b/c.txt", "headers": {"Content-Type": "text/plain"}, "routes": ["/files/{path:path}"]}).encode()},
            {"stdin": json.dumps({"url": "https://shop.test/orders/99/items/7?fmt=json", "headers": {"Host": "shop.test"}, "routes": ["/orders/{oid:int}/items/{iid:int}"]}).encode()},
            {"stdin": json.dumps({"url": "https://site.test/unknown", "headers": {}, "routes": ["/a/{id:int}", "/b/{name:str}"]}).encode()},
            {"stdin": json.dumps({"url": "https://api.test/metrics/3.5", "headers": {"X-Env": "prod"}, "routes": ["/metrics/{val:float}"]}).encode()},
        ]
        dev.append(_make_handover_task(
            task_id="fr1-t4-dev-starlette-asgi-router",
            split="dev",
            slug="encode/starlette",
            source_language="python",
            ws_files=ws,
            starter_files=None,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Refactor and port the zero-dependency URL-parser, case-insensitive header normalizer, and typed path-converter router (`str`, `int`, `float`, `path`) from real-OSS `encode/starlette` (`starlette/datastructures.py`, `starlette/convertors.py`, `starlette/routing.py`) into a standalone modular package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) across 5 phased context handovers.",
            read_groups=[
                ["starlette/datastructures.py", "starlette/convertors.py"],
                ["starlette/routing.py", "starlette/requests.py"],
                ["starlette/responses.py", "starlette/types.py"],
            ],
            extra_handover=True,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] starlette: {exc}", flush=True)

    # =====================================================================
    # 11. Dev (held-out repo!): Delgan/loguru (MIT, Python) — 4-handover log sink/filter pipeline
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("Delgan/loguru", depth=1)
        ws = _collect_source_files(d, ["loguru"], exts=(".py",), max_files=40)
        starter = _py_pkg_starter(d, "loguru", max_files=30)
        pkg = {
            "pkg/__init__.py": "from .engine import run_loguru_pipeline\n",
            "pkg/core.py": (
                "from loguru import logger\n\n"
                "def setup_sink(captured, min_level, fmt):\n"
                "    logger.remove()\n"
                "    return logger.add(lambda m: captured.append(m.rstrip('\\n')), level=min_level, format=fmt, colorize=False)\n"
            ),
            "pkg/filters.py": (
                "def allowed_tag(record, required_tag):\n"
                "    if not required_tag: return True\n"
                "    return record['extra'].get('tag') == required_tag\n"
            ),
            "pkg/engine.py": (
                "from loguru import logger\n"
                "from .core import setup_sink\n"
                "from .filters import allowed_tag\n\n"
                "def run_loguru_pipeline(req):\n"
                "    captured = []\n"
                "    req_tag = req.get('required_tag')\n"
                "    logger.remove()\n"
                "    logger.add(\n"
                "        lambda m: captured.append(m.rstrip('\\n')),\n"
                "        level=req.get('min_level', 'INFO'),\n"
                "        format='{level.name}|{extra[tag]}|{message}',\n"
                "        filter=lambda rec: allowed_tag(rec, req_tag),\n"
                "        colorize=False,\n"
                "    )\n"
                "    for ev in req['events']:\n"
                "        bound = logger.bind(tag=ev.get('tag', 'default'))\n"
                "        bound.log(ev['level'], ev['msg'])\n"
                "    return {'lines': captured, 'count': len(captured)}\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import run_loguru_pipeline\n"
                "from pkg.formatters import emit\n"
                "print(emit(run_loguru_pipeline(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"min_level": "INFO", "required_tag": None, "events": [{"level": "DEBUG", "tag": "db", "msg": "skip"}, {"level": "INFO", "tag": "api", "msg": "ready"}, {"level": "ERROR", "tag": "db", "msg": "timeout"}]}).encode()},
            {"stdin": json.dumps({"min_level": "WARNING", "required_tag": "sec", "events": [{"level": "ERROR", "tag": "api", "msg": "other"}, {"level": "WARNING", "tag": "sec", "msg": "bad_token"}, {"level": "CRITICAL", "tag": "sec", "msg": "breach"}]}).encode()},
            {"stdin": json.dumps({"min_level": "DEBUG", "required_tag": "jobs", "events": [{"level": "DEBUG", "tag": "jobs", "msg": "tick"}, {"level": "INFO", "tag": "jobs", "msg": "done"}]}).encode()},
            {"stdin": json.dumps({"min_level": "ERROR", "required_tag": None, "events": [{"level": "INFO", "tag": "a", "msg": "x"}, {"level": "WARNING", "tag": "b", "msg": "y"}]}).encode()},
            {"stdin": json.dumps({"min_level": "INFO", "required_tag": "net", "events": [{"level": "INFO", "tag": "net", "msg": "up"}, {"level": "ERROR", "tag": "net", "msg": "drop"}, {"level": "DEBUG", "tag": "net", "msg": "pkt"}]}).encode()},
        ]
        dev.append(_make_handover_task(
            task_id="fr1-t4-dev-loguru-sink-pipeline",
            split="dev",
            slug="Delgan/loguru",
            source_language="python",
            ws_files=ws,
            starter_files=starter,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Build a modular structured loguru sink, level-filter, and tag-binding pipeline (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) over real-OSS `Delgan/loguru` across 4 phased context handovers.",
            read_groups=[
                ["loguru/_logger.py", "loguru/_handler.py"],
                ["loguru/_defaults.py", "loguru/_recattrs.py"],
                ["loguru/_colorizer.py", "loguru/_datetime.py"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] loguru: {exc}", flush=True)

    # =====================================================================
    # 12. Dev (held-out repo!): iamkun/dayjs (MIT, JS -> Python) — 4-handover date format/diff port
    # =====================================================================
    try:
        d, _ = ensure_oss_repo("iamkun/dayjs", depth=1)
        ws = _collect_source_files(d, ["src"], exts=(".js",), max_files=75)
        pkg = {
            "pkg/__init__.py": "from .engine import run_dayjs_ops\n",
            "pkg/core.py": (
                "from datetime import datetime, timezone\n"
                "import calendar\n\n"
                "def parse_utc(s):\n"
                "    if s.endswith('Z'): s = s[:-1] + '+00:00'\n"
                "    dt = datetime.fromisoformat(s)\n"
                "    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)\n\n"
                "def add_months(dt, months):\n"
                "    total = (dt.year * 12 + (dt.month - 1)) + months\n"
                "    y, m0 = divmod(total, 12)\n"
                "    m = m0 + 1\n"
                "    day = min(dt.day, calendar.monthrange(y, m)[1])\n"
                "    return dt.replace(year=y, month=m, day=day)\n"
            ),
            "pkg/filters.py": (
                "import re\n"
                "MONTHS = ['January','February','March','April','May','June','July','August','September','October','November','December']\n"
                "DAYS = ['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday']\n"
                "TOKEN_RE = re.compile(r'\\[([^\\]]+)\\]|YYYY|YY|MMMM|MMM|MM|M|DD|D|dddd|ddd|HH|H|mm|m|ss|s')\n\n"
                "def format_dayjs(dt, fmt):\n"
                "    dow = (dt.weekday() + 1) % 7\n"
                "    def repl(m):\n"
                "        if m.group(1) is not None: return m.group(1)\n"
                "        t = m.group(0)\n"
                "        return {\n"
                "            'YYYY': f'{dt.year:04d}', 'YY': f'{dt.year % 100:02d}',\n"
                "            'MMMM': MONTHS[dt.month - 1], 'MMM': MONTHS[dt.month - 1][:3],\n"
                "            'MM': f'{dt.month:02d}', 'M': str(dt.month),\n"
                "            'DD': f'{dt.day:02d}', 'D': str(dt.day),\n"
                "            'dddd': DAYS[dow], 'ddd': DAYS[dow][:3],\n"
                "            'HH': f'{dt.hour:02d}', 'H': str(dt.hour),\n"
                "            'mm': f'{dt.minute:02d}', 'm': str(dt.minute),\n"
                "            'ss': f'{dt.second:02d}', 's': str(dt.second),\n"
                "        }[t]\n"
                "    return TOKEN_RE.sub(repl, fmt)\n"
            ),
            "pkg/engine.py": (
                "from datetime import timedelta\n"
                "from .core import parse_utc, add_months\n"
                "from .filters import format_dayjs\n\n"
                "def run_dayjs_ops(req):\n"
                "    dt = parse_utc(req['date'])\n"
                "    dt2 = add_months(dt, int(req.get('add_months', 0))) + timedelta(days=int(req.get('add_days', 0)))\n"
                "    diff_days = int((dt2 - dt).total_seconds() // 86400)\n"
                "    return {\n"
                "        'formatted': format_dayjs(dt2, req['format']),\n"
                "        'iso': dt2.strftime('%Y-%m-%dT%H:%M:%S.000Z'),\n"
                "        'diff_days': diff_days,\n"
                "        'days_in_month': __import__('calendar').monthrange(dt2.year, dt2.month)[1],\n"
                "    }\n"
            ),
            "pkg/formatters.py": "import json\ndef emit(obj): return json.dumps(obj, sort_keys=True)\n",
            "main.py": (
                "import json, sys\n"
                "from pkg.engine import run_dayjs_ops\n"
                "from pkg.formatters import emit\n"
                "print(emit(run_dayjs_ops(json.loads(sys.stdin.read()))))\n"
            ),
        }
        cases = [
            {"stdin": json.dumps({"date": "2024-01-31T10:05:09Z", "add_months": 1, "add_days": 0, "format": "YYYY-MM-DD ddd [at] HH:mm:ss"}).encode()},
            {"stdin": json.dumps({"date": "2025-01-31T08:00:00Z", "add_months": 1, "add_days": 5, "format": "MMMM D, YYYY (dddd)"}).encode()},
            {"stdin": json.dumps({"date": "2024-02-29T23:59:59Z", "add_months": 12, "add_days": 1, "format": "YY/MM/DD HH:mm"}).encode()},
            {"stdin": json.dumps({"date": "2023-11-15T12:30:00Z", "add_months": 2, "add_days": -3, "format": "MMM DD, YYYY"}).encode()},
            {"stdin": json.dumps({"date": "2026-06-01T00:00:00Z", "add_months": -3, "add_days": 14, "format": "[UTC] YYYY-MM-DD"}).encode()},
        ]
        dev.append(_make_handover_task(
            task_id="fr1-t4-dev-dayjs-js-to-python-port",
            split="dev",
            slug="iamkun/dayjs",
            source_language="javascript",
            ws_files=ws,
            starter_files=None,
            pkg_files=pkg,
            neg_main_py="import json, sys\nsys.stdin.read()\nprint(json.dumps({}))\n",
            cases_inputs=cases,
            prompt="Port the core UTC parsing, month-clamping `add`, token `format` (including escaped `[literal]` spans), and day-diff semantics from real-OSS JavaScript `iamkun/dayjs` (`src/index.js`, `src/constant.js`, `src/utils.js`) into a modular Python package (`dst://pkg/{__init__,core,filters,engine,formatters}.py` + `dst://main.py`) across 4 phased context handovers.",
            read_groups=[
                ["src/index.js", "src/constant.js"],
                ["src/utils.js", "src/plugin/utc/index.js"],
                ["src/plugin/duration/index.js", "src/index.js"],
            ],
            extra_handover=False,
            out_dir=out_dir,
        ))
    except Exception as exc:
        print(f"[Track 4 WARN] dayjs: {exc}", flush=True)

    return train, dev
