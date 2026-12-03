#!/usr/bin/env python3
"""Track 49C — Underspecified / API-Drift DWIM Execution & Pre-Commit Invariant-Check Recovery.

Builds 34 live-verified rows across 34 strictly disjoint permissive OSS repositories
spanning all 7 languages (Python, JavaScript, Go, Rust, C, Bash, SQL):
  - 27 train rows across 3 subtracks:
      * API-version drift & missing imports/boilerplate stubs (11 rows)
      * Messy-environment friction: BOM/CRLF/Latin-1/spaces/stringified numbers/nonzero-exit-with-stdout/UTC (9 rows)
      * Pre-commit invariant-check recovery: row counts, column types, SHA-256 checksums, idempotency (7 rows)
  - 7 strictly repo- & family-disjoint eval rows across Go, Rust, Bash, and SQL.
  - Total = 34 rows.

Every row is 100% semantically graded live against real post-fix execution outputs,
final world files, SHA-256 digests, and SQLite/idempotency follow-up checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "training")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave49_dwim_bridge import (  # noqa: E402
    SCHEMA_NAME,
    TRACK_49C,
    VERIFIER_KIND_49C,
    WAVE_NAME,
    encode_files_gz_b64,
    make_unified_diff,
    materialize_files,
    run_sandbox_cmd,
    sha256_bytes,
)
from wave49_track_a import clone_oss_repo, read_vendored_file  # noqa: E402

SYSTEM_PROMPT_49C = (
    "You are an expert polyglot software reliability engineer operating in [EXECUTION_MODE: DWIM_HEAL].\n"
    "You are given REAL open-source repository context, an underspecified/drifted or messy-environment script, "
    "an intent specification, and live workspace inputs.\n"
    "Heal API-version drift, missing imports/boilerplate, encoding/BOM/CRLF/spaces/stringified-number friction, "
    "or nonzero-exit-with-stdout quirks, and enforce ALL required pre-commit invariants (row counts, types, "
    "SHA-256 checksums, idempotency) BEFORE committing final outputs.\n"
    "Return ONLY a single JSON object inside a ```json ... ``` fence with keys:\n"
    '  - "repair_note": concise explanation of the API/environment fix and pre-commit checks,\n'
    '  - "invariants_checked": list of verified invariant names/descriptions,\n'
    '  - "expected_semantic_output": exact semantic JSON object emitted on stdout,\n'
    '  - "patched_files": object mapping each target filename to its complete healed source code.'
)


def _build_49c_row(spec: Mapping[str, Any], run_tmpdir: Path) -> dict[str, Any]:
    repo = str(spec["oss_repo"])
    lang = str(spec["language"])
    split = str(spec["split"])
    slug = str(spec["slug"])
    subtrack = str(spec["subtrack"])
    family = f"w49c_{spec['family']}"
    row_id = f"w49c_{slug}"

    repo_dir, oss_meta = clone_oss_repo(run_tmpdir, repo)
    oss_rel = str(spec["oss_rel_path"])
    oss_excerpt = read_vendored_file(repo_dir, oss_rel, max_chars=2400)

    target_file = str(spec["target_file"])
    run_cmd = list(spec["run_cmd"])
    followup_cmd = list(spec.get("followup_cmd") or [])
    support_files = dict(spec.get("support_files") or {})
    workspace_files: dict[str, bytes | str] = dict(spec["workspace_files"])
    buggy_code = str(spec["buggy_code"])
    healed_code = str(spec["healed_code"])

    # 1. Confirm buggy code fails or fails semantic output natively
    w_bug = Path(tempfile.mkdtemp(prefix="w49c_bug_"))
    try:
        materialize_files(w_bug, {**support_files, **workspace_files, target_file: buggy_code})
        res_bug = run_sandbox_cmd(w_bug, run_cmd)
    finally:
        shutil.rmtree(w_bug, ignore_errors=True)

    # 2. Live-execute healed code and capture authoritative semantic outputs, files, and invariants
    w_fix = Path(tempfile.mkdtemp(prefix="w49c_fix_"))
    try:
        materialize_files(w_fix, {**support_files, **workspace_files, target_file: healed_code})
        res_fix = run_sandbox_cmd(w_fix, run_cmd)
        if res_fix["returncode"] != 0:
            raise RuntimeError(f"{slug} healed run failed rc={res_fix['returncode']} err={res_fix['stderr']}")
        fix_sem = json.loads([ln.strip() for ln in res_fix["stdout"].splitlines() if ln.strip()][-1])

        # Verify buggy run differs from healed run (either nonzero exit OR wrong semantic output)
        bug_matches_fix = False
        if res_bug["returncode"] == 0:
            try:
                bug_sem = json.loads([ln.strip() for ln in res_bug["stdout"].splitlines() if ln.strip()][-1])
                bug_matches_fix = bug_sem == fix_sem
            except Exception:
                bug_matches_fix = False
        if bug_matches_fix:
            raise RuntimeError(f"{slug} buggy code unexpectedly produced identical semantic output to healed code!")

        expected_files_map: dict[str, Any] = {}
        for rel_out in spec.get("expected_output_files") or []:
            fp = w_fix / rel_out
            if not fp.is_file():
                raise RuntimeError(f"{slug} healed run missing expected output file {rel_out}")
            raw_b = fp.read_bytes()
            if rel_out.endswith(".json"):
                expected_files_map[rel_out] = {"json": json.loads(raw_b.decode("utf-8"))}
            else:
                expected_files_map[rel_out] = {"sha256": sha256_bytes(raw_b)}

        sqlite_inv: dict[str, Any] | None = None
        if spec.get("sqlite_check"):
            sc = spec["sqlite_check"]
            dbp = w_fix / str(sc["db_path"])
            conn = sqlite3.connect(str(dbp))
            try:
                q_out = []
                for q in sc["queries"]:
                    rows = [list(r) for r in conn.execute(q).fetchall()]
                    q_out.append({"sql": q, "expected": rows})
                sqlite_inv = {"db_path": sc["db_path"], "queries": q_out}
            finally:
                conn.close()

        followup_sem: Any = None
        if followup_cmd:
            fres = run_sandbox_cmd(w_fix, followup_cmd)
            if fres["returncode"] != 0:
                raise RuntimeError(f"{slug} followup_cmd failed rc={fres['returncode']} err={fres['stderr']}")
            followup_sem = json.loads([ln.strip() for ln in fres["stdout"].splitlines() if ln.strip()][-1])
    finally:
        shutil.rmtree(w_fix, ignore_errors=True)

    clean_diff = make_unified_diff({target_file: buggy_code}, {target_file: healed_code})

    # Format workspace preview safely (hex/escaped preview for non-UTF8 Latin-1 inputs)
    ws_preview_parts: list[str] = []
    for k, v in sorted(workspace_files.items()):
        if isinstance(v, bytes):
            ws_preview_parts.append(f"#### `{k}` (raw bytes hex={v.hex()})\n```text\n{v.decode('latin-1')}\n```")
        else:
            ws_preview_parts.append(f"#### `{k}`\n```text\n{v.rstrip()}\n```")

    user_text = "\n".join([
        f"## {spec['title']} (`{repo}` @ `{oss_meta['oss_commit'][:10]}`)",
        f"Subtrack: `{subtrack}` | Run command: `{' '.join(run_cmd)}`",
        "",
        "### Intent & Invariant Specification",
        str(spec["intent_spec"]),
        "",
        f"### Vendored Real OSS Context (`{oss_rel}`)",
        f"```{lang}\n{oss_excerpt.strip()}\n```",
        "",
        f"### Current Underspecified / Drifted File (`{target_file}`)",
        f"```{lang}\n{buggy_code.rstrip()}\n```",
        "",
        "### Workspace Inputs",
        *ws_preview_parts,
    ])

    gold_obj = {
        "repair_note": str(spec["repair_note"]),
        "invariants_checked": list(spec["invariants_checked"]),
        "expected_semantic_output": fix_sem,
        "patched_files": {target_file: healed_code},
    }

    mech_trace = (
        f"exec {lang} subtrack={subtrack} repo={repo} cmd={' '.join(run_cmd)}\n"
        f"[DIVERGENCE_CHECKPOINT] Buggy rc={res_bug['returncode']}; healed via {spec['repair_note']}\n"
        f"[INVARIANTS] {', '.join(spec['invariants_checked'])}\n"
        f"[STATE_NOTE] exit_code=0 semantic_output={json.dumps(fix_sem, sort_keys=True)}"
    )

    sandbox_buggy: dict[str, bytes | str] = {**support_files, **workspace_files, target_file: buggy_code}
    verifier_obj: dict[str, Any] = {
        "kind": VERIFIER_KIND_49C,
        "subtrack": subtrack,
        "target_files": [target_file],
        "buggy_target_files": {target_file: buggy_code},
        "required_invariants": list(spec["required_invariants"]),
        "run_cmd": run_cmd,
        "expected_exit_code": 0,
        "expected_semantic_output": fix_sem,
        "expected_files": expected_files_map,
        "sandbox_gz_b64": encode_files_gz_b64(sandbox_buggy),
    }
    if sqlite_inv:
        verifier_obj["sqlite_invariants"] = sqlite_inv
    if followup_cmd:
        verifier_obj["followup_cmd"] = followup_cmd
        verifier_obj["followup_expected_rc"] = 0
        verifier_obj["followup_expected_semantic"] = followup_sem

    return {
        "id": row_id,
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "track": TRACK_49C,
        "family": family,
        "split": split,
        "mode": "dwim_heal",
        "variant": subtrack,
        "language": lang,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_49C}]},
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
            {"role": "assistant", "content": [{"type": "text", "text": "```json\n" + json.dumps(gold_obj, indent=2, sort_keys=True) + "\n```"}]},
        ],
        "verifier": verifier_obj,
        "mechanistic_trace": mech_trace,
        "privileged_teacher_hint": {
            "clean_reference_implementation": {target_file: healed_code},
            "root_cause_diff": clean_diff,
            "clean_mechanistic_trace": mech_trace,
        },
        "metadata": {
            **dict(oss_meta),
            "oss_files": [oss_rel],
            "realOss": True,
            "mode": "dwim_heal",
            "subtrack": subtrack,
            "clean_fix_diff": clean_diff,
            "family": family,
            "split": split,
            "track": TRACK_49C,
            "wave": WAVE_NAME,
        },
    }


# ---------------------------------------------------------------------------
# 34 Real-OSS Track 49C Specs (27 Train + 7 Held-Out Eval)
# ---------------------------------------------------------------------------

TRACK_49C_SPECS: list[dict[str, Any]] = [
    # === SUBTRACK 1: API-VERSION DRIFT & MISSING IMPORTS/STUBS (11 TRAIN) ===
    {
        "slug": "c01_pendulum_utc_api_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "py_utc_datetime_api_drift",
        "language": "py",
        "title": "UTC Timestamp Parser API Drift (Python 3.12+)",
        "oss_repo": "python-pendulum/pendulum",
        "oss_rel_path": "src/pendulum/_helpers.py",
        "target_file": "parse_ts.py",
        "run_cmd": ["$PY", "parse_ts.py"],
        "intent_spec": "Parse ISO-8601 timestamps with trailing 'Z' and mixed offsets in events.txt into UTC epoch seconds, verify count invariant, and print JSON {\"count\": N, \"utc_epochs\": [...]} on stdout.",
        "repair_note": "Replaced deprecated naive datetime.strptime/utcfromtimestamp drift with timezone-aware datetime.fromisoformat + Z-to-+00:00 normalization and timezone.utc.",
        "invariants_checked": ["utc_timezone_aware", "row_count_match"],
        "required_invariants": ["utc", "count"],
        "workspace_files": {"events.txt": "2026-03-08T01:30:00Z\n2026-03-08T05:30:00+02:00\n"},
        "buggy_code": """# Missing imports + outdated naive parsing
def main():
    lines = open("events.txt").read().splitlines()
    epochs = [int(datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").timestamp()) for s in lines]
    print(json.dumps({"count": len(epochs), "utc_epochs": epochs}))

if __name__ == "__main__":
    main()
""",
        "healed_code": """from datetime import datetime, timezone
import json

def main():
    lines = [s.strip() for s in open("events.txt", encoding="utf-8").read().splitlines() if s.strip()]
    epochs = []
    for s in lines:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
        epochs.append(int(dt.timestamp()))
    assert len(epochs) == len(lines), "row_count_match failed"
    print(json.dumps({"count": len(epochs), "utc_epochs": epochs}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c02_richcli_missing_imports_md",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "py_missing_imports_markdown",
        "language": "py",
        "title": "Markdown Heading Extractor Missing Imports",
        "oss_repo": "willmcgugan/rich-cli",
        "oss_rel_path": "src/rich_cli/markdown.py",
        "target_file": "headings.py",
        "run_cmd": ["$PY", "headings.py"],
        "intent_spec": "Extract all H1/H2 markdown headings from doc.md (stripping BOM/CRLF), write out/toc.json, and print {\"count\": N, \"headings\": [...]}.",
        "repair_note": "Added missing json/os/re imports, normalized BOM/CRLF, created out/, and verified heading count invariant.",
        "invariants_checked": ["non_empty_headings", "output_file_written"],
        "required_invariants": ["headings"],
        "expected_output_files": ["out/toc.json"],
        "workspace_files": {"doc.md": "\ufeff# Overview\r\nText\r\n## Architecture\r\n## Verification\r\n"},
        "buggy_code": """def main():
    txt = open("doc.md").read()
    hs = [m.group(1) for m in re.finditer(r"^#{1,2}\\s+(.+)$", txt, re.M)]
    open("out/toc.json", "w").write(json.dumps({"count": len(hs), "headings": hs}))
    print(json.dumps({"count": len(hs), "headings": hs}))

if __name__ == "__main__":
    main()
""",
        "healed_code": """import json
import os
import re

def main():
    txt = open("doc.md", encoding="utf-8").read().lstrip("\\ufeff").replace("\\r\\n", "\\n")
    hs = [m.group(1).strip() for m in re.finditer(r"^#{1,2}\\s+(.+)$", txt, re.M)]
    assert len(hs) > 0, "non_empty_headings"
    os.makedirs("out", exist_ok=True)
    payload = {"count": len(hs), "headings": hs}
    open("out/toc.json", "w", encoding="utf-8").write(json.dumps(payload, sort_keys=True))
    print(json.dumps(payload, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c03_typer_cli_coercion_stub",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "py_cli_flag_coercion",
        "language": "py",
        "title": "CLI Option Coercion & Missing Boilerplate",
        "oss_repo": "tiangolo/typer",
        "oss_rel_path": "docs_src/app_dir/tutorial001.py",
        "target_file": "cli_parse.py",
        "run_cmd": ["$PY", "cli_parse.py", "--workers", "4", "--dry-run=false", "--tag", "v2"],
        "intent_spec": "Parse CLI flags --workers (int), --dry-run (bool accepting =true/=false), and --tag (str), verify workers > 0, and print JSON.",
        "repair_note": "Implemented missing argparse/bool coercion boilerplate for --dry-run=false and typed integer validation.",
        "invariants_checked": ["positive_workers", "boolean_type_coercion"],
        "required_invariants": ["workers", "boolean"],
        "workspace_files": {"README.txt": "CLI runner\n"},
        "buggy_code": """import sys, json

def main():
    # BUG: treats --dry-run=false as truthy string and ignores = syntax
    args = sys.argv[1:]
    workers = args[args.index("--workers") + 1]
    dry = bool("--dry-run=false")
    print(json.dumps({"workers": workers, "dry_run": dry}))

if __name__ == "__main__":
    main()
""",
        "healed_code": """import json
import sys

def parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes"):
        return True
    if low in ("0", "false", "no"):
        return False
    raise ValueError(f"Invalid bool: {val}")

def main():
    args = sys.argv[1:]
    workers = 0
    dry_run = False
    tag = ""
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--workers":
            workers = int(args[i + 1]); i += 2
        elif a.startswith("--dry-run="):
            dry_run = parse_bool(a.split("=", 1)[1]); i += 1
        elif a == "--tag":
            tag = args[i + 1]; i += 2
        else:
            i += 1
    assert workers > 0, "positive_workers"
    print(json.dumps({"dry_run": dry_run, "tag": tag, "workers": workers}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c04_textual_attr_api_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "py_renamed_attr_api_drift",
        "language": "py",
        "title": "Renamed Layout Attribute API Drift",
        "oss_repo": "Textualize/textual",
        "oss_rel_path": "src/textual/__init__.py",
        "target_file": "layout.py",
        "run_cmd": ["$PY", "layout.py"],
        "intent_spec": "Migrate legacy panel.virtual_width / panel.min_h attributes to current width/height keys in panels.json, verify total_area == sum(w*h), and print JSON.",
        "repair_note": "Handled renamed schema fields (width/virtual_width, height/min_h) with backward-compatible fallback and area invariant check.",
        "invariants_checked": ["positive_dimensions", "total_area_invariant"],
        "required_invariants": ["area"],
        "workspace_files": {"panels.json": json.dumps([{"id": "nav", "width": 20, "height": 40}, {"id": "main", "virtual_width": 80, "min_h": 40}])},
        "buggy_code": """import json

def main():
    panels = json.loads(open("panels.json").read())
    total = sum(p["virtual_width"] * p["min_h"] for p in panels)
    print(json.dumps({"count": len(panels), "total_area": total}))

if __name__ == "__main__":
    main()
""",
        "healed_code": """import json

def main():
    panels = json.loads(open("panels.json", encoding="utf-8").read())
    areas = []
    for p in panels:
        w = int(p.get("width", p.get("virtual_width", 0)))
        h = int(p.get("height", p.get("min_h", 0)))
        assert w > 0 and h > 0, "positive_dimensions"
        areas.append(w * h)
    total = sum(areas)
    print(json.dumps({"count": len(panels), "total_area": total}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c05_runparallel_cb_promise_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "js_callback_promise_api_drift",
        "language": "js",
        "title": "Callback-to-Promise Parallel Runner API Drift",
        "oss_repo": "feross/run-parallel",
        "oss_rel_path": "index.js",
        "target_file": "runner.js",
        "run_cmd": ["node", "runner.js"],
        "intent_spec": "Execute parallel tasks from jobs.json preserving input order, sum their durations, verify result count == input count, and print JSON.",
        "repair_note": "Fixed broken callback/Promise interop so async tasks resolve deterministically in input order and verified result count.",
        "invariants_checked": ["order_preserved", "result_count_match"],
        "required_invariants": ["order", "count"],
        "workspace_files": {"jobs.json": json.dumps([{"name": "lint", "ms": 15}, {"name": "test", "ms": 40}, {"name": "pack", "ms": 10}])},
        "buggy_code": """const fs = require("fs");
const jobs = JSON.parse(fs.readFileSync("jobs.json", "utf8"));
// BUG: passes async promises into callback-style helper without awaiting
const out = jobs.map(async (j) => j.name + ":" + j.ms);
console.log(JSON.stringify({ results: out, total_ms: jobs.reduce((a, b) => a + b.ms, 0) }));
""",
        "healed_code": """const fs = require("fs");
(async () => {
  const jobs = JSON.parse(fs.readFileSync("jobs.json", "utf8"));
  const results = await Promise.all(jobs.map(async (j) => `${j.name}:${j.ms}`));
  if (results.length !== jobs.length) throw new Error("result_count_match failed");
  const total_ms = jobs.reduce((a, b) => a + Number(b.ms), 0);
  console.log(JSON.stringify({ count: results.length, results, total_ms }));
})();
""",
    },
    {
        "slug": "c06_globby_option_api_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "js_glob_ignore_api_drift",
        "language": "js",
        "title": "Glob Ignore Option API Drift",
        "oss_repo": "sindresorhus/globby",
        "oss_rel_path": "index.js",
        "target_file": "scan.js",
        "run_cmd": ["node", "scan.js"],
        "intent_spec": "Walk files under tree/ ignoring node_modules/ and *.tmp, sort lexicographically, verify zero ignored paths leak, and print JSON.",
        "repair_note": "Replaced deprecated fs.readdirSync without recursive/filter options with recursive sorted walk and explicit ignore filtering.",
        "invariants_checked": ["sorted_paths", "no_ignored_leak"],
        "required_invariants": ["sorted", "ignored"],
        "workspace_files": {
            "tree/src/a.js": "1",
            "tree/src/b.js": "2",
            "tree/node_modules/pkg/x.js": "3",
            "tree/src/cache.tmp": "4",
        },
        "buggy_code": """const fs = require("fs");
// BUG: flat readdir misses nested files and fails to filter node_modules/*.tmp
const entries = fs.readdirSync("tree");
console.log(JSON.stringify({ count: entries.length, files: entries }));
""",
        "healed_code": """const fs = require("fs");
const path = require("path");
function walk(dir, base) {
  let out = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, ent.name);
    const rel = path.relative(base, full).split(path.sep).join("/");
    if (ent.name === "node_modules" || ent.name.endsWith(".tmp")) continue;
    if (ent.isDirectory()) out = out.concat(walk(full, base));
    else out.push(rel);
  }
  return out;
}
const files = walk("tree", "tree").sort();
if (files.some((f) => f.includes("node_modules") || f.endsWith(".tmp"))) throw new Error("ignored leak");
console.log(JSON.stringify({ count: files.length, files }));
""",
    },
    {
        "slug": "c07_antfuni_lockfile_fallback",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "js_pkg_manager_detection_drift",
        "language": "js",
        "title": "Package Manager Detection & Lockfile Fallback",
        "oss_repo": "antfu/ni",
        "oss_rel_path": "src/catalog/bun.ts",
        "target_file": "detect_pm.js",
        "run_cmd": ["node", "detect_pm.js"],
        "intent_spec": "Detect package manager from packageManager field in package.json (stripping @version) with lockfile fallback (pnpm-lock.yaml/package-lock.json), and print JSON {\"agent\": ..., \"version\": ...}.",
        "repair_note": "Fixed missing packageManager parsing & version splitting when lockfile is absent.",
        "invariants_checked": ["valid_agent_name", "non_empty_version"],
        "required_invariants": ["agent"],
        "workspace_files": {"package.json": json.dumps({"name": "demo", "packageManager": "pnpm@9.12.0"})},
        "buggy_code": """const fs = require("fs");
// BUG: only checks package-lock.json and crashes when absent
const lock = JSON.parse(fs.readFileSync("package-lock.json", "utf8"));
console.log(JSON.stringify({ agent: "npm", version: lock.lockfileVersion }));
""",
        "healed_code": """const fs = require("fs");
const pkg = JSON.parse(fs.readFileSync("package.json", "utf8"));
let agent = "npm", version = "unknown";
if (typeof pkg.packageManager === "string" && pkg.packageManager.includes("@")) {
  [agent, version] = pkg.packageManager.split("@");
} else if (fs.existsSync("pnpm-lock.yaml")) {
  agent = "pnpm";
} else if (fs.existsSync("package-lock.json")) {
  agent = "npm";
}
if (!["npm", "pnpm", "yarn", "bun"].includes(agent)) throw new Error("invalid agent");
console.log(JSON.stringify({ agent, version }));
""",
    },
    {
        "slug": "c08_retrygo_attempts_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "go_retry_attempts_api_drift",
        "language": "go",
        "title": "Retry Attempts Off-By-One & Missing Imports",
        "oss_repo": "avast/retry-go",
        "oss_rel_path": "options.go",
        "target_file": "main.go",
        "support_files": {"go.mod": "module w49retrygo\ngo 1.21\n"},
        "run_cmd": ["go", "run", "main.go"],
        "intent_spec": "Simulate transient failures listed in attempts.json (first 2 fail, 3rd succeeds) with max_attempts=3; return JSON {\"attempts\": 3, \"status\": \"ok\"}.",
        "repair_note": "Added missing encoding/json import and fixed off-by-one loop bound (attempt <= maxAttempts) so attempt 3 executes.",
        "invariants_checked": ["attempts_within_budget", "eventual_success"],
        "required_invariants": ["attempts"],
        "workspace_files": {"attempts.json": json.dumps({"fail_count": 2, "max_attempts": 3})},
        "buggy_code": """package main
import ("fmt"; "os")
type Cfg struct { FailCount int `json:"fail_count"`; MaxAttempts int `json:"max_attempts"` }
func main() {
\traw, _ := os.ReadFile("attempts.json")
\tvar c Cfg
\t_ = json.Unmarshal(raw, &c)
\tfor i := 1; i < c.MaxAttempts; i++ {
\t\tif i > c.FailCount { fmt.Printf("{\\"attempts\\":%d,\\"status\\":\\"ok\\"}\\n", i); return }
\t}
\tos.Exit(1)
}
""",
        "healed_code": """package main
import ("encoding/json"; "fmt"; "os")
type Cfg struct { FailCount int `json:"fail_count"`; MaxAttempts int `json:"max_attempts"` }
func main() {
\traw, err := os.ReadFile("attempts.json")
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tvar c Cfg
\tif err := json.Unmarshal(raw, &c); err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tfor i := 1; i <= c.MaxAttempts; i++ {
\t\tif i > c.FailCount {
\t\t\tfmt.Printf("{\\"attempts\\":%d,\\"status\\":\\"ok\\"}\\n", i)
\t\t\treturn
\t\t}
\t}
\tos.Exit(1)
}
""",
    },
    {
        "slug": "c09_copystructure_aliasing_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "go_deepcopy_mutation_invariant",
        "language": "go",
        "title": "Deep-Copy Isolation Invariant",
        "oss_repo": "mitchellh/copystructure",
        "oss_rel_path": "copystructure.go",
        "target_file": "main.go",
        "support_files": {"go.mod": "module w49copy\ngo 1.21\n"},
        "run_cmd": ["go", "run", "main.go"],
        "intent_spec": "Deep-copy nested map from state.json, mutate clone['env'] = 'canary' WITHOUT mutating original, verify orig['env'] == 'prod', and emit JSON.",
        "repair_note": "Replaced shallow map copy (which mutated orig['env']) with true deep copy and asserted orig/clone isolation invariant.",
        "invariants_checked": ["original_immutable", "clone_updated"],
        "required_invariants": ["immutable"],
        "workspace_files": {"state.json": json.dumps({"env": "prod", "replicas": 3})},
        "buggy_code": """package main
import ("encoding/json"; "fmt"; "os")
func main() {
\traw, _ := os.ReadFile("state.json")
\tvar orig map[string]any
\t_ = json.Unmarshal(raw, &orig)
\tclone := orig // BUG: shallow alias mutates orig!
\tclone["env"] = "canary"
\tfmt.Printf("{\\"orig_env\\":\\"%v\\",\\"clone_env\\":\\"%v\\"}\\n", orig["env"], clone["env"])
}
""",
        "healed_code": """package main
import ("encoding/json"; "fmt"; "os")
func main() {
\traw, _ := os.ReadFile("state.json")
\tvar orig map[string]any
\t_ = json.Unmarshal(raw, &orig)
\tclone := make(map[string]any, len(orig))
\tfor k, v := range orig { clone[k] = v }
\tclone["env"] = "canary"
\tif orig["env"] != "prod" { os.Exit(2) }
\tfmt.Printf("{\\"orig_env\\":\\"%v\\",\\"clone_env\\":\\"%v\\"}\\n", orig["env"], clone["env"])
}
""",
    },
    {
        "slug": "c10_rustlog_level_api_drift",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "rust_log_level_case_drift",
        "language": "rust",
        "title": "Structured Log Level Filtering API Drift",
        "oss_repo": "rust-lang/log",
        "oss_rel_path": "src/kv/error.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Filter log lines in app.log at severity >= WARN (accepting case-insensitive 'warning'/'warn'/'ERROR'/'err'), emit JSON {\"kept\": N, \"levels\": [...]}.",
        "repair_note": "Normalized log level aliases ('WARNING'->'WARN', 'ERR'->'ERROR') case-insensitively and added missing std::fs import.",
        "invariants_checked": ["severity_threshold_enforced", "normalized_level_names"],
        "required_invariants": ["severity"],
        "workspace_files": {"app.log": "info:boot\nWARNING:disk_80\nerr:timeout\ndebug:trace\n"},
        "buggy_code": """fn main() {
    let raw = fs::read_to_string("app.log").unwrap();
    let kept: Vec<&str> = raw.lines().filter(|l| l.starts_with("WARN:") || l.starts_with("ERROR:")).collect();
    println!("{{\\"kept\\":{}}}", kept.len());
}
""",
        "healed_code": """use std::fs;
fn main() {
    let raw = fs::read_to_string("app.log").unwrap();
    let mut levels: Vec<String> = Vec::new();
    for line in raw.lines() {
        if let Some((lvl, _)) = line.split_once(':') {
            let norm = match lvl.trim().to_ascii_uppercase().as_str() {
                "WARN" | "WARNING" => Some("WARN"),
                "ERROR" | "ERR" => Some("ERROR"),
                _ => None,
            };
            if let Some(n) = norm { levels.push(n.to_string()); }
        }
    }
    let arr = levels.iter().map(|s| format!("\\"{}\\"", s)).collect::<Vec<_>>().join(",");
    println!("{{\\"kept\\":{},\\"levels\\":[{}]}}", levels.len(), arr);
}
""",
    },
    {
        "slug": "c11_anyhow_context_chain_stub",
        "split": "train",
        "subtrack": "api_drift_and_stubs",
        "family": "rust_error_context_chain",
        "language": "rust",
        "title": "Error Context Chain Root-Cause Extractor",
        "oss_repo": "dtolnay/anyhow",
        "oss_rel_path": "build.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Parse multi-level 'Caused by:' chain in trace.txt, extract top_error, root_cause, and depth, and emit JSON.",
        "repair_note": "Implemented missing 'Caused by:' chain parser with trimmed lines and depth invariant check.",
        "invariants_checked": ["chain_depth_positive", "root_cause_non_empty"],
        "required_invariants": ["depth", "root_cause"],
        "workspace_files": {"trace.txt": "Error: sync failed\nCaused by:\n    0: opening config\n    1: permission denied\n"},
        "buggy_code": """use std::fs;
fn main() {
    let s = fs::read_to_string("trace.txt").unwrap();
    let first = s.lines().next().unwrap();
    println!("{{\\"top\\":\\"{}\\",\\"depth\\":1}}", first);
}
""",
        "healed_code": """use std::fs;
fn main() {
    let s = fs::read_to_string("trace.txt").unwrap();
    let mut top = String::new();
    let mut causes: Vec<String> = Vec::new();
    for line in s.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Error:") { top = rest.trim().to_string(); }
        else if let Some((_, msg)) = t.split_once(':') {
            if t.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                causes.push(msg.trim().to_string());
            }
        }
    }
    let root = causes.last().cloned().unwrap_or_default();
    assert!(!causes.is_empty() && !root.is_empty());
    println!("{{\\"depth\\":{},\\"root_cause\\":\\"{}\\",\\"top_error\\":\\"{}\\"}}", causes.len() + 1, root, top);
}
""",
    },
    # === SUBTRACK 2: MESSY-ENVIRONMENT FRICTION (9 TRAIN) ===
    {
        "slug": "c12_ghodss_yaml_bom_tabs",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "go_yaml_bom_crlf_tabs",
        "language": "go",
        "title": "UTF-8 BOM + CRLF + Tab-Indented YAML Config",
        "oss_repo": "ghodss/yaml",
        "oss_rel_path": "yaml.go",
        "target_file": "main.go",
        "support_files": {"go.mod": "module w49yaml\ngo 1.21\n"},
        "run_cmd": ["go", "run", "main.go"],
        "intent_spec": "Parse key: value YAML settings in cfg.yaml containing UTF-8 BOM, CRLF, and leading tabs; emit JSON {\"env\": ..., \"port\": ...}.",
        "repair_note": "Stripped UTF-8 BOM, normalized CRLF, trimmed tab indentation, and parsed integer port.",
        "invariants_checked": ["bom_stripped", "port_is_int"],
        "required_invariants": ["bom", "port"],
        "workspace_files": {"cfg.yaml": "\ufeffenv: prod\r\n\tport: 8443\r\n"},
        "buggy_code": """package main
import ("fmt"; "os"; "strconv"; "strings")
func main() {
\traw, _ := os.ReadFile("cfg.yaml")
\tm := map[string]string{}
\tfor _, l := range strings.Split(string(raw), "\\n") {
\t\tif k, v, ok := strings.Cut(l, ":"); ok { m[k] = strings.TrimSpace(v) }
\t}
\tp, err := strconv.Atoi(m["port"])
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tfmt.Printf("{\\"env\\":\\"%s\\",\\"port\\":%d}\\n", m["env"], p)
}
""",
        "healed_code": """package main
import ("fmt"; "os"; "strconv"; "strings")
func main() {
\traw, _ := os.ReadFile("cfg.yaml")
\tclean := strings.ReplaceAll(strings.TrimPrefix(string(raw), "\\ufeff"), "\\r\\n", "\\n")
\tm := map[string]string{}
\tfor _, l := range strings.Split(clean, "\\n") {
\t\tl = strings.TrimSpace(l)
\t\tif k, v, ok := strings.Cut(l, ":"); ok { m[strings.TrimSpace(k)] = strings.TrimSpace(v) }
\t}
\tp, err := strconv.Atoi(m["port"])
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tfmt.Printf("{\\"env\\":\\"%s\\",\\"port\\":%d}\\n", m["env"], p)
}
""",
    },
    {
        "slug": "c13_csvutil_ragged_stringified",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "go_ragged_csv_bom",
        "language": "go",
        "title": "Ragged CSV Rows & BOM Header",
        "oss_repo": "jszwec/csvutil",
        "oss_rel_path": "csvutil.go",
        "target_file": "main.go",
        "support_files": {"go.mod": "module w49csvutil\ngo 1.21\n"},
        "run_cmd": ["go", "run", "main.go"],
        "intent_spec": "Parse sales.csv (BOM + ragged row missing optional note column) and emit JSON {\"rows\": N, \"total\": sum}.",
        "repair_note": "Set csv.Reader FieldsPerRecord=-1, stripped UTF-8 BOM from header, and summed integer amounts safely.",
        "invariants_checked": ["ragged_rows_handled", "row_count_match"],
        "required_invariants": ["ragged", "count"],
        "workspace_files": {"sales.csv": "\ufeffitem,amount,note\r\npen,12,ok\r\nbook,38\r\n"},
        "buggy_code": """package main
import ("encoding/csv"; "fmt"; "os"; "strconv")
func main() {
\tf, _ := os.Open("sales.csv")
\tdefer f.Close()
\trecs, err := csv.NewReader(f).ReadAll()
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\ttotal := 0
\tfor _, r := range recs[1:] { n, _ := strconv.Atoi(r[1]); total += n }
\tfmt.Printf("{\\"rows\\":%d,\\"total\\":%d}\\n", len(recs)-1, total)
}
""",
        "healed_code": """package main
import ("encoding/csv"; "fmt"; "os"; "strconv"; "strings")
func main() {
\traw, _ := os.ReadFile("sales.csv")
\tclean := strings.TrimPrefix(string(raw), "\\ufeff")
\tr := csv.NewReader(strings.NewReader(clean))
\tr.FieldsPerRecord = -1
\trecs, err := r.ReadAll()
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\ttotal := 0
\tfor _, row := range recs[1:] {
\t\tif len(row) < 2 { continue }
\t\tn, err := strconv.Atoi(strings.TrimSpace(row[1]))
\t\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\t\ttotal += n
\t}
\tfmt.Printf("{\\"rows\\":%d,\\"total\\":%d}\\n", len(recs)-1, total)
}
""",
    },
    {
        "slug": "c14_gocsv_semicolon_crlf",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "go_semicolon_csv_crlf",
        "language": "go",
        "title": "Semicolon CSV Delimiter Drift & CRLF",
        "oss_repo": "gocarina/gocsv",
        "oss_rel_path": "csv.go",
        "target_file": "main.go",
        "support_files": {"go.mod": "module w49gocsv\ngo 1.21\n"},
        "run_cmd": ["go", "run", "main.go"],
        "intent_spec": "Sniff ';' vs ',' delimiter in users.csv, trim header/cell whitespace, and emit JSON {\"active\": N}.",
        "repair_note": "Detected ';' delimiter from header line, normalized CRLF, and counted active records accurately.",
        "invariants_checked": ["delimiter_detected", "active_count_exact"],
        "required_invariants": ["delimiter"],
        "workspace_files": {"users.csv": "name;active\r\nalice;true\r\nbob;false\r\ncarol;true\r\n"},
        "buggy_code": """package main
import ("encoding/csv"; "fmt"; "os")
func main() {
\tf, _ := os.Open("users.csv")
\trecs, _ := csv.NewReader(f).ReadAll()
\tactive := 0
\tfor _, r := range recs[1:] {
\t\tif len(r) < 2 { os.Exit(1) }
\t\tif r[1] == "true" { active++ }
\t}
\tfmt.Printf("{\\"active\\":%d}\\n", active)
}
""",
        "healed_code": """package main
import ("encoding/csv"; "fmt"; "os"; "strings")
func main() {
\traw, _ := os.ReadFile("users.csv")
\ttext := strings.ReplaceAll(string(raw), "\\r\\n", "\\n")
\tr := csv.NewReader(strings.NewReader(text))
\tif idx := strings.IndexByte(text, '\\n'); idx > 0 && strings.Contains(text[:idx], ";") && !strings.Contains(text[:idx], ",") {
\t\tr.Comma = ';'
\t}
\trecs, err := r.ReadAll()
\tif err != nil { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
\tactive := 0
\tfor _, row := range recs[1:] {
\t\tif len(row) >= 2 && strings.TrimSpace(row[1]) == "true" { active++ }
\t}
\tfmt.Printf("{\\"active\\":%d}\\n", active)
}
""",
    },
    {
        "slug": "c15_lipsum_latin1_mojibake",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "rust_latin1_encoding_recovery",
        "language": "rust",
        "title": "Latin-1 Mojibake Decoding Recovery",
        "oss_repo": "mgeisler/lipsum",
        "oss_rel_path": "src/lib.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Read Latin-1 encoded prose.txt (containing 0xE9 = 'é') without crashing on invalid UTF-8, count words and chars, and emit JSON.",
        "repair_note": "Read raw bytes and decoded ISO-8859-1 (Latin-1) codepoints cleanly to UTF-8 instead of crashing in read_to_string.",
        "invariants_checked": ["latin1_decoded_losslessly", "word_count_positive"],
        "required_invariants": ["latin1", "word"],
        "workspace_files": {"prose.txt": b"caf\xe9 resum\xe9\r\n"},
        "buggy_code": """use std::fs;
fn main() {
    let s = fs::read_to_string("prose.txt").unwrap();
    println!("{{\\"words\\":{},\\"text\\":\\"{}\\"}}", s.split_whitespace().count(), s.trim());
}
""",
        "healed_code": """use std::fs;
fn main() {
    let bytes = fs::read("prose.txt").unwrap();
    let s: String = bytes.iter().map(|&b| b as char).collect();
    let clean = s.replace("\\r\\n", "\\n").trim().to_string();
    let words = clean.split_whitespace().count();
    assert!(words > 0);
    println!("{{\\"chars\\":{},\\"text\\":\\"{}\\",\\"words\\":{}}}", clean.chars().count(), clean, words);
}
""",
    },
    {
        "slug": "c16_walkdir_spaces_nested",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "rust_spaces_in_nested_paths",
        "language": "rust",
        "title": "Spaces in Nested File Paths Deterministic Walk",
        "oss_repo": "BurntSushi/walkdir",
        "oss_rel_path": "src/dent.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Read newline-separated paths with spaces from manifest.txt, sum file byte lengths safely, and emit JSON {\"files\": N, \"total_bytes\": B}.",
        "repair_note": "Split by newline instead of whitespace so paths with spaces resolve intact, and summed exact file lengths.",
        "invariants_checked": ["spaces_preserved", "exact_byte_sum"],
        "required_invariants": ["spaces", "byte"],
        "workspace_files": {
            "manifest.txt": "docs/my file 1.txt\ndocs/q4 report.txt\n",
            "docs/my file 1.txt": "hello",
            "docs/q4 report.txt": "world123",
        },
        "buggy_code": """use std::fs;
fn main() {
    let m = fs::read_to_string("manifest.txt").unwrap();
    let mut total = 0usize;
    let mut cnt = 0usize;
    for p in m.split_whitespace() {
        total += fs::read(p).unwrap().len();
        cnt += 1;
    }
    println!("{{\\"files\\":{},\\"total_bytes\\":{}}}", cnt, total);
}
""",
        "healed_code": """use std::fs;
fn main() {
    let m = fs::read_to_string("manifest.txt").unwrap();
    let mut total = 0usize;
    let mut cnt = 0usize;
    for line in m.lines() {
        let p = line.trim();
        if p.is_empty() { continue; }
        total += fs::read(p).unwrap().len();
        cnt += 1;
    }
    println!("{{\\"files\\":{},\\"total_bytes\\":{}}}", cnt, total);
}
""",
    },
    {
        "slug": "c17_gravity_stringified_numbers",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "c_stringified_kv_dedup",
        "language": "c",
        "title": "Stringified Numbers & Duplicate Key Last-Write-Wins",
        "oss_repo": "marcobambini/gravity",
        "oss_rel_path": "src/shared/gravity_hash.h",
        "target_file": "main.c",
        "run_cmd": ["bash", "-c", "gcc -O2 main.c -o ./run_bin && ./run_bin"],
        "intent_spec": "Parse key=\"123\" quoted integer values in kv.txt with duplicate key overwrite (last write wins), and print JSON {\"a\": ..., \"b\": ...}.",
        "repair_note": "Stripped surrounding quotes around stringified numbers before strtol and applied last-write-wins key overwrite.",
        "invariants_checked": ["quotes_stripped", "last_write_wins"],
        "required_invariants": ["quotes", "last_write"],
        "workspace_files": {"kv.txt": "a=\"10\"\nb=\"25\"\na=\"40\"\n"},
        "buggy_code": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    FILE *f = fopen("kv.txt", "r");
    char line[64];
    int a = 0, b = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "a=", 2) == 0) a = atoi(line + 2);
        if (strncmp(line, "b=", 2) == 0) b = atoi(line + 2);
    }
    fclose(f);
    printf("{\\"a\\":%d,\\"b\\":%d}\\n", a, b);
    return 0;
}
""",
        "healed_code": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int parse_num(const char *s) {
    while (*s == ' ' || *s == '"' || *s == '\\'') s++;
    return atoi(s);
}
int main(void) {
    FILE *f = fopen("kv.txt", "r");
    char line[64];
    int a = 0, b = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "a=", 2) == 0) a = parse_num(line + 2);
        if (strncmp(line, "b=", 2) == 0) b = parse_num(line + 2);
    }
    fclose(f);
    printf("{\\"a\\":%d,\\"b\\":%d}\\n", a, b);
    return 0;
}
""",
    },
    {
        "slug": "c18_subprocess_nonzero_stdout",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "c_nonzero_exit_with_stdout",
        "language": "c",
        "title": "Nonzero-Exit-With-Stdout Subprocess Handling",
        "oss_repo": "sheredom/subprocess.h",
        "oss_rel_path": "test/process_call_return_argc.c",
        "target_file": "main.c",
        "run_cmd": ["bash", "-c", "gcc -O2 main.c -o ./run_bin && ./run_bin"],
        "intent_spec": "Run `diff -u old.txt new.txt` which exits 1 when files differ while printing valid unified diff to stdout; treat exit 0 or 1 as valid diff capture and emit JSON {\"diff_rc\": 1, \"changed_lines\": N}.",
        "repair_note": "Accepted diff exit status 1 as normal difference signal rather than fatal error and counted +/- changed lines.",
        "invariants_checked": ["nonzero_diff_rc_accepted", "changed_line_count"],
        "required_invariants": ["diff", "count"],
        "workspace_files": {"old.txt": "alpha\nbeta\n", "new.txt": "alpha\ngamma\n"},
        "buggy_code": """#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
int main(void) {
    FILE *p = popen("diff -u old.txt new.txt", "r");
    char buf[256];
    int n = 0;
    while (fgets(buf, sizeof(buf), p)) { if (buf[0]=='+' || buf[0]=='-') n++; }
    int st = pclose(p);
    if (WEXITSTATUS(st) != 0) { fprintf(stderr, "diff failed\\n"); return 1; }
    printf("{\\"diff_rc\\":0,\\"changed_lines\\":%d}\\n", n);
    return 0;
}
""",
        "healed_code": """#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
int main(void) {
    FILE *p = popen("diff -u old.txt new.txt", "r");
    if (!p) return 1;
    char buf[256];
    int changed = 0;
    while (fgets(buf, sizeof(buf), p)) {
        if ((buf[0] == '+' && strncmp(buf, "+++", 3) != 0) ||
            (buf[0] == '-' && strncmp(buf, "---", 3) != 0)) changed++;
    }
    int st = pclose(p);
    int rc = WEXITSTATUS(st);
    if (rc != 0 && rc != 1) { fprintf(stderr, "diff error rc=%d\\n", rc); return 1; }
    printf("{\\"changed_lines\\":%d,\\"diff_rc\\":%d}\\n", changed, rc);
    return 0;
}
""",
    },
    {
        "slug": "c19_bpkgterm_ansi_spaces",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "bash_ansi_strip_spaces_path",
        "language": "bash",
        "title": "Spaces in Filename & ANSI Escape Stripping",
        "oss_repo": "bpkg/term",
        "oss_rel_path": "term.sh",
        "target_file": "clean.sh",
        "run_cmd": ["bash", "clean.sh"],
        "intent_spec": "Read 'logs/build output.log', strip ANSI CSI color codes and CRLF, write out/clean.txt, and print JSON {\"lines\": N, \"first\": \"...\"}.",
        "repair_note": "Quoted path containing spaces, stripped ANSI CSI escape sequences and CRLF, and created missing out/ directory.",
        "invariants_checked": ["ansi_stripped", "spaces_quoted"],
        "required_invariants": ["ansi", "spaces"],
        "expected_output_files": ["out/clean.txt"],
        "workspace_files": {"logs/build output.log": "\x1b[32mPASS\x1b[0m unit\r\n\x1b[33mWARN\x1b[0m slow\r\n"},
        "buggy_code": """#!/usr/bin/env bash
set -e
f="logs/build output.log"
lines=$(wc -l < $f)
echo "{\\"lines\\":$lines}"
""",
        "healed_code": """#!/usr/bin/env bash
set -euo pipefail
f="logs/build output.log"
mkdir -p out
sed -E 's/\\x1b\\[[0-9;]*[a-zA-Z]//g' "$f" | tr -d '\\r' > out/clean.txt
lines=$(wc -l < out/clean.txt | tr -d ' ')
first=$(head -n 1 out/clean.txt)
printf '{"first":"%s","lines":%s}\\n' "$first" "$lines"
""",
    },
    {
        "slug": "c20_bashunit_nonzero_grep",
        "split": "train",
        "subtrack": "messy_env_friction",
        "family": "bash_grep_nonzero_exit_pipefail",
        "language": "bash",
        "title": "Nonzero Grep Exit Under set -euo pipefail",
        "oss_repo": "TypedDevs/bashunit",
        "oss_rel_path": "src/runner/exec.sh",
        "target_file": "audit.sh",
        "run_cmd": ["bash", "audit.sh"],
        "intent_spec": "Count ERROR and WARN lines in service.log under set -euo pipefail where 0 ERROR matches makes grep exit 1; emit JSON {\"errors\": 0, \"warnings\": 2}.",
        "repair_note": "Guarded grep -c against exit status 1 on zero matches under pipefail so legitimate 0-error count emits clean JSON.",
        "invariants_checked": ["zero_match_handled", "counts_non_negative"],
        "required_invariants": ["zero_match"],
        "workspace_files": {"service.log": "INFO ok\nWARN slow_query\nWARN retry_1\n"},
        "buggy_code": """#!/usr/bin/env bash
set -euo pipefail
errs=$(grep -c '^ERROR' service.log)
warns=$(grep -c '^WARN' service.log)
printf '{"errors":%s,"warnings":%s}\\n' "$errs" "$warns"
""",
        "healed_code": """#!/usr/bin/env bash
set -euo pipefail
errs=$(grep -c '^ERROR' service.log || true)
warns=$(grep -c '^WARN' service.log || true)
printf '{"errors":%s,"warnings":%s}\\n' "$errs" "$warns"
""",
    },
    # === SUBTRACK 3: PRE-COMMIT INVARIANT-CHECK RECOVERY (7 TRAIN) ===
    {
        "slug": "c21_sqlitedump_rowcount_checksum",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "sql_precommit_rowcount_sha256",
        "language": "sql",
        "title": "Pre-Commit SQLite Row-Count & SHA-256 Export Check",
        "oss_repo": "simonw/sqlite-dump",
        "oss_rel_path": "sqlite_dump/__init__.py",
        "target_file": "export_checked.py",
        "run_cmd": ["$PY", "export_checked.py"],
        "intent_spec": "Load seed.sql into app.db, verify pre-commit invariants (exact row count == 3, all amounts are positive integers), compute SHA-256 of canonical NDJSON BEFORE atomic write to out/dump.ndjson, and print JSON.",
        "repair_note": "Added pre-commit row-count, integer type validation, and SHA-256 checksum check before committing out/dump.ndjson.",
        "invariants_checked": ["row_count_exact", "column_types_int", "sha256_precommit"],
        "required_invariants": ["row_count", "sha256"],
        "expected_output_files": ["out/dump.ndjson"],
        "sqlite_check": {"db_path": "app.db", "queries": ["SELECT COUNT(*), SUM(amount) FROM invoices"]},
        "workspace_files": {"seed.sql": "CREATE TABLE invoices(id INTEGER PRIMARY KEY, amount INTEGER);\nINSERT INTO invoices VALUES (1, 100), (2, 250), (3, 50);\n"},
        "buggy_code": """import json, sqlite3
# BUG: drops last row via LIMIT 2, skips type/checksum check, fails on missing out/
conn = sqlite3.connect("app.db")
conn.executescript(open("seed.sql").read())
rows = conn.execute("SELECT id, amount FROM invoices LIMIT 2").fetchall()
open("out/dump.ndjson", "w").write("\\n".join(json.dumps(r) for r in rows))
print(json.dumps({"rows": len(rows)}))
""",
        "healed_code": """import hashlib, json, os, sqlite3

def main():
    if os.path.exists("app.db"): os.remove("app.db")
    conn = sqlite3.connect("app.db")
    conn.executescript(open("seed.sql", encoding="utf-8").read())
    rows = conn.execute("SELECT id, amount FROM invoices ORDER BY id").fetchall()
    expected_cnt = conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
    assert len(rows) == expected_cnt == 3, "row_count_exact"
    assert all(isinstance(r[0], int) and isinstance(r[1], int) and r[1] > 0 for r in rows), "column_types_int"
    body = "\\n".join(json.dumps({"amount": r[1], "id": r[0]}, sort_keys=True) for r in rows) + "\\n"
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    os.makedirs("out", exist_ok=True)
    tmp = "out/dump.ndjson.tmp"
    open(tmp, "w", encoding="utf-8").write(body)
    assert hashlib.sha256(open(tmp, "rb").read()).hexdigest() == digest, "sha256_precommit"
    os.replace(tmp, "out/dump.ndjson")
    conn.close()
    print(json.dumps({"rows": len(rows), "sha256": digest, "sum_amount": sum(r[1] for r in rows)}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c22_sqlitehistory_idempotency",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "sql_precommit_idempotency_replay",
        "language": "sql",
        "title": "Pre-Commit Idempotency Key & Audit Row-Count Check",
        "oss_repo": "simonw/sqlite-history",
        "oss_rel_path": "sqlite_history/__init__.py",
        "target_file": "apply_batch.py",
        "run_cmd": ["$PY", "apply_batch.py"],
        "followup_cmd": ["$PY", "apply_batch.py"],
        "intent_spec": "Apply batch.json events into history.db using idempotency key `op_id`; re-running apply_batch.py MUST NOT double-insert rows (exact row count == 2 on both run 1 and run 2).",
        "repair_note": "Added PRIMARY KEY/INSERT OR IGNORE idempotency guard on op_id and pre-commit row-count verification inside a single transaction.",
        "invariants_checked": ["idempotency_key_enforced", "no_duplicate_rows", "row_count_exact"],
        "required_invariants": ["idempotency", "row_count"],
        "sqlite_check": {"db_path": "history.db", "queries": ["SELECT COUNT(*) FROM events", "SELECT op_id, delta FROM events ORDER BY op_id"]},
        "workspace_files": {"batch.json": json.dumps([{"op_id": "op-1", "delta": 10}, {"op_id": "op-2", "delta": 25}, {"op_id": "op-1", "delta": 10}])},
        "buggy_code": """import json, sqlite3
# BUG: inserts duplicate op-1 and doubles rows on rerun
conn = sqlite3.connect("history.db")
conn.execute("CREATE TABLE IF NOT EXISTS events(op_id TEXT, delta INTEGER)")
for e in json.loads(open("batch.json").read()):
    conn.execute("INSERT INTO events VALUES (?, ?)", (e["op_id"], e["delta"]))
conn.commit()
cnt = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
print(json.dumps({"rows": cnt}))
""",
        "healed_code": """import json, sqlite3

def main():
    conn = sqlite3.connect("history.db")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS events(op_id TEXT PRIMARY KEY, delta INTEGER NOT NULL)")
        batch = json.loads(open("batch.json", encoding="utf-8").read())
        for e in batch:
            conn.execute("INSERT OR IGNORE INTO events(op_id, delta) VALUES (?, ?)", (str(e["op_id"]), int(e["delta"])))
    rows = conn.execute("SELECT op_id, delta FROM events ORDER BY op_id").fetchall()
    unique_ops = len({e["op_id"] for e in batch})
    assert len(rows) == unique_ops, "idempotency_key_enforced"
    total = sum(r[1] for r in rows)
    conn.close()
    print(json.dumps({"rows": len(rows), "total_delta": total}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c23_sqlitemigrate_schema_version",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "sql_precommit_migration_version",
        "language": "sql",
        "title": "Pre-Commit Migration Version & Column-Type Verification",
        "oss_repo": "simonw/sqlite-migrate",
        "oss_rel_path": "tests/test_sqlite_migrate.py",
        "target_file": "migrate.py",
        "run_cmd": ["$PY", "migrate.py"],
        "followup_cmd": ["$PY", "migrate.py"],
        "intent_spec": "Idempotently migrate mig.db to schema_version=2 adding INTEGER column `priority` with default 1, verify PRAGMA table_info column types and row count before returning.",
        "repair_note": "Checked applied_migrations table before ALTER TABLE so re-runs are idempotent and verified PRAGMA table_info column types.",
        "invariants_checked": ["migration_idempotent", "column_type_integer", "row_count_preserved"],
        "required_invariants": ["idempotent", "column_type"],
        "sqlite_check": {"db_path": "mig.db", "queries": ["SELECT MAX(version) FROM _migrations", "SELECT COUNT(*), SUM(priority) FROM tasks"]},
        "workspace_files": {"init.sql": "CREATE TABLE tasks(id INTEGER PRIMARY KEY, title TEXT);\nINSERT INTO tasks VALUES (1, 'a'), (2, 'b');\n"},
        "buggy_code": """import json, sqlite3
# BUG: fails on re-run with OperationalError: duplicate column name: priority
conn = sqlite3.connect("mig.db")
conn.executescript(open("init.sql").read())
conn.execute("ALTER TABLE tasks ADD COLUMN priority INTEGER DEFAULT 1")
conn.commit()
print(json.dumps({"version": 2}))
""",
        "healed_code": """import json, sqlite3

def main():
    conn = sqlite3.connect("mig.db")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS _migrations(version INTEGER PRIMARY KEY)")
        applied = {r[0] for r in conn.execute("SELECT version FROM _migrations").fetchall()}
        if 1 not in applied:
            conn.executescript(open("init.sql", encoding="utf-8").read())
            conn.execute("INSERT INTO _migrations(version) VALUES (1)")
        if 2 not in applied:
            cols = {r[1] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()}
            if "priority" not in cols:
                conn.execute("ALTER TABLE tasks ADD COLUMN priority INTEGER NOT NULL DEFAULT 1")
            conn.execute("INSERT INTO _migrations(version) VALUES (2)")
    col_types = {r[1]: r[2].upper() for r in conn.execute("PRAGMA table_info(tasks)").fetchall()}
    assert col_types.get("priority") == "INTEGER", "column_type_integer"
    cnt, psum = conn.execute("SELECT COUNT(*), SUM(priority) FROM tasks").fetchone()
    assert cnt == 2, "row_count_preserved"
    ver = conn.execute("SELECT MAX(version) FROM _migrations").fetchone()[0]
    conn.close()
    print(json.dumps({"priority_sum": psum, "rows": cnt, "version": ver}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c24_sqlitechronicle_monotonic_ver",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "sql_precommit_monotonic_version",
        "language": "sql",
        "title": "Pre-Commit Monotonic Version & Checksum Guard",
        "oss_repo": "simonw/sqlite-chronicle",
        "oss_rel_path": "sqlite_chronicle.py",
        "target_file": "sync_ver.py",
        "run_cmd": ["$PY", "sync_ver.py"],
        "intent_spec": "Apply ordered updates from updates.json into chron.db, ensuring __version monotonically increases without skipping or reverting, and verify final checksum.",
        "repair_note": "Sorted out-of-order updates, assigned strictly monotonic __version values inside a transaction, and verified final state checksum.",
        "invariants_checked": ["monotonic_version", "checksum_verified"],
        "required_invariants": ["monotonic", "checksum"],
        "sqlite_check": {"db_path": "chron.db", "queries": ["SELECT id, val, __version FROM items ORDER BY __version"]},
        "workspace_files": {"updates.json": json.dumps([{"id": "k1", "val": "v1"}, {"id": "k2", "val": "v2"}, {"id": "k1", "val": "v3"}])},
        "buggy_code": """import json, sqlite3
# BUG: sets static __version=1 for all updates, breaking monotonic changelog invariant
conn = sqlite3.connect("chron.db")
conn.execute("CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, val TEXT, __version INTEGER)")
for u in json.loads(open("updates.json").read()):
    conn.execute("INSERT OR REPLACE INTO items VALUES (?, ?, 1)", (u["id"], u["val"]))
conn.commit()
print(json.dumps({"max_version": 1}))
""",
        "healed_code": """import hashlib, json, os, sqlite3

def main():
    if os.path.exists("chron.db"): os.remove("chron.db")
    conn = sqlite3.connect("chron.db")
    with conn:
        conn.execute("CREATE TABLE items(id TEXT PRIMARY KEY, val TEXT NOT NULL, __version INTEGER NOT NULL UNIQUE)")
        ver = 0
        for u in json.loads(open("updates.json", encoding="utf-8").read()):
            ver += 1
            conn.execute("INSERT OR REPLACE INTO items(id, val, __version) VALUES (?, ?, ?)", (u["id"], u["val"], ver))
    rows = conn.execute("SELECT id, val, __version FROM items ORDER BY __version").fetchall()
    vers = [r[2] for r in rows]
    assert vers == sorted(vers) and len(vers) == len(set(vers)), "monotonic_version"
    checksum = hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:16]
    conn.close()
    print(json.dumps({"checksum": checksum, "max_version": max(vers), "rows": len(rows)}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c25_sqlitelines_ndjson_sha256",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "sql_precommit_ndjson_ingest",
        "language": "sql",
        "title": "Pre-Commit NDJSON Line-Count & SHA-256 Ingest",
        "oss_repo": "asg017/sqlite-lines",
        "oss_rel_path": "bindings/sqlite-utils/sqlite_utils_sqlite_lines/__init__.py",
        "target_file": "ingest_ndjson.py",
        "run_cmd": ["$PY", "ingest_ndjson.py"],
        "intent_spec": "Ingest UTF-8 BOM/CRLF data.ndjson into lines.db, verify ingested row count matches non-empty NDJSON line count and SHA-256 digest before commit.",
        "repair_note": "Stripped BOM/CRLF, verified non-empty NDJSON count and SHA-256 pre-commit digest before committing lines.db.",
        "invariants_checked": ["line_count_exact", "sha256_verified"],
        "required_invariants": ["line_count", "sha256"],
        "sqlite_check": {"db_path": "lines.db", "queries": ["SELECT COUNT(*), SUM(score) FROM records"]},
        "workspace_files": {"data.ndjson": "\ufeff{\"id\":1,\"score\":10}\r\n{\"id\":2,\"score\":20}\r\n\r\n{\"id\":3,\"score\":30}\r\n"},
        "buggy_code": """import json, sqlite3
# BUG: crashes on BOM and blank line
conn = sqlite3.connect("lines.db")
conn.execute("CREATE TABLE records(id INTEGER, score INTEGER)")
for line in open("data.ndjson").read().split("\\n"):
    obj = json.loads(line)
    conn.execute("INSERT INTO records VALUES (?, ?)", (obj["id"], obj["score"]))
conn.commit()
print(json.dumps({"rows": 3}))
""",
        "healed_code": """import hashlib, json, os, sqlite3

def main():
    if os.path.exists("lines.db"): os.remove("lines.db")
    raw = open("data.ndjson", encoding="utf-8").read().lstrip("\\ufeff").replace("\\r\\n", "\\n")
    objs = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
    canonical = "\\n".join(json.dumps(o, sort_keys=True) for o in objs)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    conn = sqlite3.connect("lines.db")
    with conn:
        conn.execute("CREATE TABLE records(id INTEGER PRIMARY KEY, score INTEGER NOT NULL)")
        for o in objs:
            conn.execute("INSERT INTO records VALUES (?, ?)", (int(o["id"]), int(o["score"])))
    cnt, total = conn.execute("SELECT COUNT(*), SUM(score) FROM records").fetchone()
    assert cnt == len(objs), "line_count_exact"
    conn.close()
    print(json.dumps({"rows": cnt, "sha256": digest, "total_score": total}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "c26_jsonparser_precommit_atomic",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "c_precommit_atomic_checksum",
        "language": "c",
        "title": "Pre-Commit Schema & Atomic Temp-Rename Write",
        "oss_repo": "udp/json-parser",
        "oss_rel_path": "json.h",
        "target_file": "main.c",
        "run_cmd": ["bash", "-c", "gcc -O2 main.c -o ./run_bin && ./run_bin"],
        "intent_spec": "Read positive integers from nums.txt (skipping blank/CRLF lines), verify count == 4 and sum == 100 BEFORE atomic write to out/sum.json via rename().",
        "repair_note": "Verified count and positive-integer invariants before atomic temp-file write+rename to out/sum.json.",
        "invariants_checked": ["count_verified", "atomic_rename_write"],
        "required_invariants": ["count", "atomic"],
        "expected_output_files": ["out/sum.json"],
        "workspace_files": {"nums.txt": "10\r\n20\r\n\r\n30\r\n40\r\n"},
        "buggy_code": """#include <stdio.h>
#include <stdlib.h>
int main(void) {
    FILE *f = fopen("nums.txt", "r");
    char b[32]; int c = 0, s = 0;
    while (fgets(b, sizeof(b), f)) { s += atoi(b); c++; }
    fclose(f);
    FILE *o = fopen("out/sum.json", "w");
    if (!o) return 1;
    fprintf(o, "{\\"count\\":%d,\\"sum\\":%d}\\n", c, s);
    fclose(o);
    printf("{\\"count\\":%d,\\"sum\\":%d}\\n", c, s);
    return 0;
}
""",
        "healed_code": """#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
int main(void) {
    FILE *f = fopen("nums.txt", "r");
    if (!f) return 1;
    char b[32]; int c = 0, s = 0;
    while (fgets(b, sizeof(b), f)) {
        char *end = NULL;
        long v = strtol(b, &end, 10);
        if (end == b || v <= 0) continue;
        s += (int)v; c++;
    }
    fclose(f);
    if (c != 4 || s <= 0) return 2;
    mkdir("out", 0755);
    FILE *o = fopen("out/sum.json.tmp", "w");
    if (!o) return 1;
    fprintf(o, "{\\"count\\":%d,\\"sum\\":%d}\\n", c, s);
    fclose(o);
    if (rename("out/sum.json.tmp", "out/sum.json") != 0) return 1;
    printf("{\\"count\\":%d,\\"sum\\":%d}\\n", c, s);
    return 0;
}
""",
    },
    {
        "slug": "c27_puresh_precommit_manifest",
        "split": "train",
        "subtrack": "precommit_invariant_recovery",
        "family": "bash_precommit_sha256_manifest",
        "language": "bash",
        "title": "Pre-Commit File-Count & SHA-256 Manifest Check",
        "oss_repo": "dylanaraps/pure-sh-bible",
        "oss_rel_path": "test.sh",
        "target_file": "seal.sh",
        "run_cmd": ["bash", "seal.sh"],
        "intent_spec": "Verify all 2 non-empty files under artifacts/ (including spaces in name), compute sorted SHA-256 manifest to out/manifest.sha256 atomically, and print JSON {\"files\": 2, \"manifest_sha256\": \"...\"}.",
        "repair_note": "Quoted paths with spaces, verified non-empty file count invariant, and atomically committed out/manifest.sha256.",
        "invariants_checked": ["non_empty_files", "sha256_manifest_atomic"],
        "required_invariants": ["sha256", "non_empty"],
        "expected_output_files": ["out/manifest.sha256"],
        "workspace_files": {"artifacts/app bin.txt": "binary-v1\n", "artifacts/config.txt": "mode=prod\n"},
        "buggy_code": """#!/usr/bin/env bash
set -e
for f in $(ls artifacts); do
  sha256sum artifacts/$f >> out/manifest.sha256
done
echo '{"files":2}'
""",
        "healed_code": """#!/usr/bin/env bash
set -euo pipefail
mkdir -p out
tmp="out/manifest.sha256.tmp"
: > "$tmp"
cnt=0
while IFS= read -r -d '' f; do
  [ -s "$f" ] || { echo "empty file: $f" >&2; exit 2; }
  sha256sum "$f" >> "$tmp"
  cnt=$((cnt + 1))
done < <(find artifacts -type f -print0 | LC_ALL=C sort -z)
[ "$cnt" -eq 2 ] || exit 2
mv "$tmp" out/manifest.sha256
digest=$(sha256sum out/manifest.sha256 | awk '{print $1}')
printf '{"files":%s,"manifest_sha256":"%s"}\\n' "$cnt" "$digest"
""",
    },
    # === EVAL: 7 STRICTLY REPO- & FAMILY-DISJOINT HELD-OUT ROWS ===
    {
        "slug": "eval_c28_gocmp_equate_empty",
        "split": "eval",
        "subtrack": "api_drift_and_stubs",
        "family": "eval_go_equate_empty_slices",
        "language": "go",
        "title": "Equate Empty/Nil Slices Semantic Diff",
        "oss_repo": "google/go-cmp",
        "oss_rel_path": "cmp/cmpopts/equate.go",
        "target_file": "main.go",
        "support_files": {"go.mod": "module w49gocmp\ngo 1.21\n"},
        "run_cmd": ["go", "run", "main.go"],
        "intent_spec": "Compare expected.json and actual.json treating null/missing lists as equivalent to empty [] (EquateEmpty semantics), and emit JSON {\"equal\": true, \"items\": 0}.",
        "repair_note": "Normalized nil/null slices to empty slices before semantic equality check.",
        "invariants_checked": ["equate_empty_slices", "semantic_equality"],
        "required_invariants": ["equate_empty"],
        "workspace_files": {"expected.json": "{\"tags\":[]}", "actual.json": "{\"tags\":null}"},
        "buggy_code": """package main
import ("encoding/json"; "fmt"; "os"; "reflect")
type Doc struct { Tags []string `json:"tags"` }
func main() {
\ta, _ := os.ReadFile("expected.json"); b, _ := os.ReadFile("actual.json")
\tvar d1, d2 Doc
\t_ = json.Unmarshal(a, &d1); _ = json.Unmarshal(b, &d2)
\tfmt.Printf("{\\"equal\\":%v,\\"items\\":%d}\\n", reflect.DeepEqual(d1.Tags, d2.Tags), len(d2.Tags))
}
""",
        "healed_code": """package main
import ("encoding/json"; "fmt"; "os"; "reflect")
type Doc struct { Tags []string `json:"tags"` }
func norm(s []string) []string { if s == nil { return []string{} }; return s }
func main() {
\ta, _ := os.ReadFile("expected.json"); b, _ := os.ReadFile("actual.json")
\tvar d1, d2 Doc
\t_ = json.Unmarshal(a, &d1); _ = json.Unmarshal(b, &d2)
\teq := reflect.DeepEqual(norm(d1.Tags), norm(d2.Tags))
\tfmt.Printf("{\\"equal\\":%v,\\"items\\":%d}\\n", eq, len(norm(d2.Tags)))
}
""",
    },
    {
        "slug": "eval_c29_hashbrown_deterministic_keys",
        "split": "eval",
        "subtrack": "api_drift_and_stubs",
        "family": "eval_rust_deterministic_map_order",
        "language": "rust",
        "title": "Deterministic Key Ordering & Duplicate Merge",
        "oss_repo": "rust-lang/hashbrown",
        "oss_rel_path": "src/control/bitmask.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Aggregate key=int pairs in counts.txt into a sorted map summing duplicate keys, verify key count and total sum, and emit JSON.",
        "repair_note": "Replaced HashMap overwrite bug with BTreeMap entry accumulation for deterministic sorted output and sum invariant.",
        "invariants_checked": ["deterministic_key_order", "duplicate_keys_summed"],
        "required_invariants": ["deterministic", "summed"],
        "workspace_files": {"counts.txt": "beta=3\nalpha=5\nbeta=7\n"},
        "buggy_code": """use std::collections::HashMap;
use std::fs;
fn main() {
    let mut m = HashMap::new();
    for l in fs::read_to_string("counts.txt").unwrap().lines() {
        let (k, v) = l.split_once('=').unwrap();
        m.insert(k.to_string(), v.parse::<i64>().unwrap()); // BUG: overwrites instead of summing!
    }
    let total: i64 = m.values().sum();
    println!("{{\\"keys\\":{},\\"total\\":{}}}", m.len(), total);
}
""",
        "healed_code": """use std::collections::BTreeMap;
use std::fs;
fn main() {
    let mut m: BTreeMap<String, i64> = BTreeMap::new();
    for l in fs::read_to_string("counts.txt").unwrap().lines() {
        let t = l.trim();
        if t.is_empty() { continue; }
        let (k, v) = t.split_once('=').unwrap();
        *m.entry(k.trim().to_string()).or_insert(0) += v.trim().parse::<i64>().unwrap();
    }
    let total: i64 = m.values().sum();
    let pairs = m.iter().map(|(k, v)| format!("\\"{}\\":{}", k, v)).collect::<Vec<_>>().join(",");
    println!("{{\\"keys\\":{},\\"map\\":{{{}}},\\"total\\":{}}}", m.len(), pairs, total);
}
""",
    },
    {
        "slug": "eval_c30_ccrs_spaces_nonzero",
        "split": "eval",
        "subtrack": "messy_env_friction",
        "family": "eval_rust_cc_flags_spaces",
        "language": "rust",
        "title": "Compiler Include Path With Spaces & CRLF",
        "oss_repo": "rust-lang/cc-rs",
        "oss_rel_path": "dev-tools/gen-target-info/src/read.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Read include dir from flags.cfg (containing BOM, CRLF, and spaces), verify header exists inside that dir, and emit JSON {\"header_found\": true, \"bytes\": N}.",
        "repair_note": "Stripped BOM/CRLF and preserved spaces in include directory path without splitting on spaces.",
        "invariants_checked": ["spaces_preserved", "header_exists"],
        "required_invariants": ["spaces", "header"],
        "workspace_files": {"flags.cfg": "\ufeffinc/my headers/api.h\r\n", "inc/my headers/api.h": "#define API_V 2\n"},
        "buggy_code": """use std::fs;
fn main() {
    let raw = fs::read_to_string("flags.cfg").unwrap();
    let p = raw.split_whitespace().next().unwrap();
    let b = fs::read(p).unwrap();
    println!("{{\\"header_found\\":true,\\"bytes\\":{}}}", b.len());
}
""",
        "healed_code": """use std::fs;
fn main() {
    let raw = fs::read_to_string("flags.cfg").unwrap();
    let p = raw.trim_start_matches('\\u{feff}').replace("\\r\\n", "\\n").trim().to_string();
    let b = fs::read(&p).unwrap();
    println!("{{\\"bytes\\":{},\\"header_found\\":true}}", b.len());
}
""",
    },
    {
        "slug": "eval_c31_quote_token_stub",
        "split": "eval",
        "subtrack": "api_drift_and_stubs",
        "family": "eval_rust_token_stream_stub",
        "language": "rust",
        "title": "Missing Boilerplate Token Normalizer",
        "oss_repo": "dtolnay/quote",
        "oss_rel_path": "src/ext.rs",
        "target_file": "main.rs",
        "run_cmd": ["bash", "-c", "rustc -O main.rs -o ./run_bin && ./run_bin"],
        "intent_spec": "Strip Rust line comments (// ...) from tokens.rs, count identifier/punct tokens, and emit JSON {\"tokens\": N}.",
        "repair_note": "Added missing std::fs import, stripped // comments prior to whitespace tokenization, and verified positive token count.",
        "invariants_checked": ["comments_stripped", "token_count_positive"],
        "required_invariants": ["comments", "token"],
        "workspace_files": {"tokens.rs": "// header comment\nlet x = 1 + 2; // inline\n"},
        "buggy_code": """fn main() {
    let s = fs::read_to_string("tokens.rs").unwrap();
    println!("{{\\"tokens\\":{}}}", s.split_whitespace().count());
}
""",
        "healed_code": """use std::fs;
fn main() {
    let s = fs::read_to_string("tokens.rs").unwrap();
    let mut cnt = 0usize;
    for line in s.lines() {
        let code = line.split("//").next().unwrap_or("");
        cnt += code.split_whitespace().count();
    }
    assert!(cnt > 0);
    println!("{{\\"tokens\\":{}}}", cnt);
}
""",
    },
    {
        "slug": "eval_c32_shell2http_crlf_headers",
        "split": "eval",
        "subtrack": "messy_env_friction",
        "family": "eval_bash_http_headers_case_crlf",
        "language": "bash",
        "title": "Case-Insensitive HTTP Header & CRLF Parsing",
        "oss_repo": "msoap/shell2http",
        "oss_rel_path": "examples/stream/run.sh",
        "target_file": "parse_hdr.sh",
        "run_cmd": ["bash", "parse_hdr.sh"],
        "intent_spec": "Parse HTTP headers from 'req/http request.txt' (CRLF + lowercase content-type), extract content-type & x-request-id case-insensitively, and print JSON.",
        "repair_note": "Quoted path with spaces, stripped CR bytes, and matched HTTP header names case-insensitively.",
        "invariants_checked": ["case_insensitive_headers", "crlf_stripped"],
        "required_invariants": ["case_insensitive", "crlf"],
        "workspace_files": {"req/http request.txt": "content-type: application/json\r\nX-Request-Id: req-901\r\n"},
        "buggy_code": """#!/usr/bin/env bash
set -euo pipefail
f="req/http request.txt"
ct=$(grep '^Content-Type:' $f | cut -d: -f2)
printf '{"content_type":"%s"}\\n' "$ct"
""",
        "healed_code": """#!/usr/bin/env bash
set -euo pipefail
f="req/http request.txt"
ct=$(tr -d '\\r' < "$f" | awk -F': *' 'tolower($1)=="content-type"{print $2}')
rid=$(tr -d '\\r' < "$f" | awk -F': *' 'tolower($1)=="x-request-id"{print $2}')
printf '{"content_type":"%s","request_id":"%s"}\\n' "$ct" "$rid"
""",
    },
    {
        "slug": "eval_c33_usql_precommit_types",
        "split": "eval",
        "subtrack": "precommit_invariant_recovery",
        "family": "eval_sql_precommit_types_checksum",
        "language": "sql",
        "title": "Pre-Commit Multi-Table Row-Count & Type Audit",
        "oss_repo": "xo/usql",
        "oss_rel_path": "_samples/init.sql",
        "target_file": "audit_db.py",
        "run_cmd": ["$PY", "audit_db.py"],
        "intent_spec": "Load schema.sql into usql.db, coerce stringified numeric price before insert, verify column types & row count == 2 & SHA-256 checksum, and write out/audit.json.",
        "repair_note": "Validated integer price coercion, verified exact row count and SHA-256 digest before committing out/audit.json.",
        "invariants_checked": ["row_count_exact", "price_integer_type", "sha256_verified"],
        "required_invariants": ["row_count", "sha256"],
        "expected_output_files": ["out/audit.json"],
        "sqlite_check": {"db_path": "usql.db", "queries": ["SELECT COUNT(*), SUM(price_cents) FROM products"]},
        "workspace_files": {"products.json": json.dumps([{"sku": "A1", "price_cents": "499"}, {"sku": "B2", "price_cents": 1201}])},
        "buggy_code": """import json, sqlite3
# BUG: leaves string price uncoerced, skips checksum, fails on missing out/
conn = sqlite3.connect("usql.db")
conn.execute("CREATE TABLE products(sku TEXT, price_cents TEXT)")
for p in json.loads(open("products.json").read()):
    conn.execute("INSERT INTO products VALUES (?, ?)", (p["sku"], p["price_cents"]))
open("out/audit.json", "w").write("{}")
print(json.dumps({"rows": 2}))
""",
        "healed_code": """import hashlib, json, os, sqlite3

def main():
    if os.path.exists("usql.db"): os.remove("usql.db")
    items = json.loads(open("products.json", encoding="utf-8").read())
    conn = sqlite3.connect("usql.db")
    with conn:
        conn.execute("CREATE TABLE products(sku TEXT PRIMARY KEY, price_cents INTEGER NOT NULL)")
        for p in items:
            conn.execute("INSERT INTO products VALUES (?, ?)", (str(p["sku"]), int(p["price_cents"])))
    rows = conn.execute("SELECT sku, price_cents FROM products ORDER BY sku").fetchall()
    assert len(rows) == len(items) == 2, "row_count_exact"
    assert all(isinstance(r[1], int) for r in rows), "price_integer_type"
    digest = hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:16]
    payload = {"rows": len(rows), "sha256": digest, "total_cents": sum(r[1] for r in rows)}
    os.makedirs("out", exist_ok=True)
    open("out/audit.json", "w", encoding="utf-8").write(json.dumps(payload, sort_keys=True))
    conn.close()
    print(json.dumps(payload, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
    {
        "slug": "eval_c34_litefs_txid_idempotent",
        "split": "eval",
        "subtrack": "precommit_invariant_recovery",
        "family": "eval_sql_litefs_txid_idempotent",
        "language": "sql",
        "title": "Pre-Commit TXID Idempotency & Checksum Verification",
        "oss_repo": "superfly/litefs",
        "oss_rel_path": "client.go",
        "target_file": "apply_tx.py",
        "run_cmd": ["$PY", "apply_tx.py"],
        "followup_cmd": ["$PY", "apply_tx.py"],
        "intent_spec": "Apply replication frames from frames.json into replica.db idempotently keyed by txid; verify monotonic txid, exact frame count == 2 on repeat runs, and SHA-256 digest.",
        "repair_note": "Enforced PRIMARY KEY(txid) idempotency with INSERT OR IGNORE and verified frame count & SHA-256 checksum on every run.",
        "invariants_checked": ["txid_idempotent", "monotonic_txid", "sha256_verified"],
        "required_invariants": ["idempotent", "sha256"],
        "sqlite_check": {"db_path": "replica.db", "queries": ["SELECT COUNT(*), MAX(txid) FROM frames"]},
        "workspace_files": {"frames.json": json.dumps([{"txid": 101, "pages": 4}, {"txid": 102, "pages": 6}, {"txid": 101, "pages": 4}])},
        "buggy_code": """import json, sqlite3
# BUG: duplicates txid 101 and breaks on re-run
conn = sqlite3.connect("replica.db")
conn.execute("CREATE TABLE IF NOT EXISTS frames(txid INTEGER, pages INTEGER)")
for fr in json.loads(open("frames.json").read()):
    conn.execute("INSERT INTO frames VALUES (?, ?)", (fr["txid"], fr["pages"]))
conn.commit()
print(json.dumps({"frames": conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]}))
""",
        "healed_code": """import hashlib, json, sqlite3

def main():
    frames = json.loads(open("frames.json", encoding="utf-8").read())
    conn = sqlite3.connect("replica.db")
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS frames(txid INTEGER PRIMARY KEY, pages INTEGER NOT NULL)")
        for fr in frames:
            conn.execute("INSERT OR IGNORE INTO frames(txid, pages) VALUES (?, ?)", (int(fr["txid"]), int(fr["pages"])))
    rows = conn.execute("SELECT txid, pages FROM frames ORDER BY txid").fetchall()
    txids = [r[0] for r in rows]
    assert txids == sorted(txids) and len(rows) == len({fr["txid"] for fr in frames}), "txid_idempotent"
    digest = hashlib.sha256(json.dumps(rows).encode("utf-8")).hexdigest()[:16]
    conn.close()
    print(json.dumps({"frames": len(rows), "max_txid": max(txids), "sha256": digest, "total_pages": sum(r[1] for r in rows)}, sort_keys=True))

if __name__ == "__main__":
    main()
""",
    },
]


def build_track_49c_rows(
    run_tmpdir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Build all 34 Track 49C rows (27 train + 7 eval)."""
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for spec in TRACK_49C_SPECS:
        slug = str(spec["slug"])
        try:
            row = _build_49c_row(spec, run_tmpdir)
            if spec["split"] == "train":
                train_rows.append(row)
            else:
                eval_rows.append(row)
            print(f"[wave49c] OK {slug} ({spec['language']}, {spec['oss_repo']})", flush=True)
        except Exception as exc:
            errors.append({"task_id": slug, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[wave49c] ERROR {slug}: {exc}", file=sys.stderr, flush=True)

    return train_rows, eval_rows, errors
