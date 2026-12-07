"""Strictly sequential multi-language real-OSS git bugfix miner for LargeRepoExecLoopEnv.

Supports Python, Go, JavaScript/TypeScript (Node 22), C/C++, Ruby, and PHP inside Bubblewrap
(`LargeRepoExecLoopEnv`, `isolate_test_commands=True`).

Shared cleanly by:
  - Track S3-B (Multi-File OSS Web / SVG / CSS / HTML / DOM / Color git bugfixes)
  - Track S3-C (Multi-File OSS 3D / CAD / Geometry / Shader / DSP git bugfixes)
  - Track S4-A (Large Multi-File OSS Crash / Corrupt-State / Resilience git bugfixes, >=20 files)
"""
from __future__ import annotations

import difflib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import time
from typing import Any

from stage6_stretch_polyglot.track_s1_miner import (
    _PHP_RUNNER_SRC,
    _compute_minimal_replace_ops,
    _export_git_tree,
    _git_out,
    _git_show_bytes,
    _slug_id,
)
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, _is_test_path

from .catalog import RepoCandidate
from .common import (
    LINEAGE,
    OUT_DIR,
    append_jsonl_checkpoint,
    clone_repo_ephemeral,
    count_tree_scale,
    dir_has_bug_comment,
    load_jsonl_checkpoint,
    low_ram_env,
    make_work_tempdir,
    pack_dir_to_workspace_tar_gz,
    trim_huge_non_source_blobs,
)

_BUG_GREP_RE = re.compile(
    r"\b(fix|fixed|fixes|fixing|bug|crash|panic|leak|overflow|underflow|race|"
    r"regression|error|wrong|incorrect|edge|nil|null|bounds|escape|parse|invalid|"
    r"fail|fails|failing|hang|deadlock|corrupt|handle|prevent|avoid|issue|resolve|"
    r"correct|broken|missing|check|guard|clamp|truncate|utf|unicode|empty|zero|"
    r"exception|typeerror|syntax|encoding|decode|encode|regex|match|split|trim|"
    r"eof|recover|recovery|wal|lock|stale|atomic|rollback|checksum|crc|malformed|"
    r"render|layout|color|svg|path|mesh|matrix|polygon|clip|scale|axis|arc|curve)\b",
    re.IGNORECASE,
)

_CRASH_HEALING_PRIORITY_RE = re.compile(
    r"\b(crash|panic|corrupt|corrupted|truncat|eof|malformed|invalid|recover|recovery|"
    r"wal|journal|lock|stale|atomic|rollback|tx|transaction|checksum|crc|bounds|"
    r"overflow|underflow|deadlock|race|leak|nil|null|segfault|abort|repair|"
    r"partial|incomplete|unclosed|unexpected|bad|broken|fail|error|exception|"
    r"fsync|flush|close|cleanup|temp|tmp|permission|symlink|traversal|zip|tar|gzip|sqlite)\b",
    re.IGNORECASE,
)

_SKIP_SUBJECT_RE = re.compile(
    r"^(merge\b|revert\b|bump\b|chore\b|ci\b|docs?\b|style\b|release\b|version\b|"
    r"deps\b|build\(deps\)|prepare release|update readme|format\b|lint\b|typo\b)",
    re.IGNORECASE,
)

_LANG_SRC_EXTS: dict[str, frozenset[str]] = {
    "python": frozenset({".py"}),
    "go": frozenset({".go"}),
    "javascript": frozenset({".js", ".mjs", ".cjs"}),
    "typescript": frozenset({".ts", ".mts", ".cts", ".js", ".mjs", ".cjs"}),
    "c": frozenset({".c", ".h"}),
    "cpp": frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".inl"}),
    "ruby": frozenset({".rb"}),
    "php": frozenset({".php"}),
}

_DOC_OR_META_EXTS = frozenset({
    ".md", ".rst", ".txt", ".yml", ".yaml", ".toml", ".lock", ".sum", ".json",
    ".gitignore", ".editorconfig", ".png", ".jpg", ".ico", ".pdf",
    ".xml", ".gemspec", ".neon", ".dist", ".ini", ".cfg",
})

_INFRA_FAIL_PATTERNS = (
    "ModuleNotFoundError",
    "No module named",
    "Cannot find module",
    "ERR_MODULE_NOT_FOUND",
    "no required module provides package",
    "cannot find package",
    "lookup proxy.golang.org",
    "network is unreachable",
    "Temporary failure in name resolution",
    "command not found",
    "cannot load such file --",
    "LoadError",
    "Class \"PHPUnit\\",
    "Fatal error: Uncaught Error: Class",
    "Fatal error: Uncaught Error: Trait",
    "go: updates to go.mod needed",
    "missing go.sum entry",
)


def _is_doc_or_ci_path(rel: str) -> bool:
    low = rel.lower()
    if low.startswith((".github/", ".gitlab/", ".circleci/", "docs/", "doc/", "examples/", "benchmarks/", "bench/")):
        return True
    name = PurePosixPath(rel).name.lower()
    if name in ("changelog.md", "changelog", "readme.md", "readme.rst", "readme", "history.md", "news.md", "authors", "contributors", "license", "license.md", "license.txt"):
        return True
    return False


def _is_probable_test_file(rel: str, language: str) -> bool:
    if _is_test_path(rel):
        return True
    low = rel.lower()
    name = PurePosixPath(rel).name.lower()
    if language == "go":
        return name.endswith("_test.go")
    if language == "python":
        return (
            name.startswith("test_")
            or name.endswith("_test.py")
            or "/tests/" in f"/{low}"
            or "/test/" in f"/{low}"
        )
    if language in ("javascript", "typescript"):
        return (
            ".test." in name
            or ".spec." in name
            or name.endswith("-test.js")
            or name.endswith("-test.mjs")
            or "/test/" in f"/{low}"
            or "/tests/" in f"/{low}"
            or "/__tests__/" in f"/{low}"
        )
    if language == "ruby":
        return name.endswith("_test.rb") or name.endswith("_spec.rb") or name.startswith("test_") or "/test/" in f"/{low}" or "/spec/" in f"/{low}"
    if language == "php":
        return name.endswith("test.php") or "/tests/" in f"/{low}" or "/test/" in f"/{low}"
    if language in ("c", "cpp"):
        return "/test" in f"/{low}" or name.startswith("test_") or name.endswith("_test.c") or name.endswith("_test.cpp")
    return False


def _is_infra_failure(res: dict[str, Any]) -> bool:
    if res.get("timed_out"):
        return True
    blob = (res.get("stdout") or "") + "\n" + (res.get("stderr") or "")
    return any(p in blob for p in _INFRA_FAIL_PATTERNS)


def _run_in_bwrap(ws: Path, language: str, test_cmd: str, timeout_s: float) -> dict[str, Any]:
    env_upd = low_ram_env()
    for k in ("PATH", "OMP_NUM_THREADS", "MAKEFLAGS", "GOMAXPROCS"):
        os.environ[k] = env_upd[k]
    dummy_row = {
        "id": "probe",
        "language": language,
        "verifier": {
            "kind": "large_repo_bugfix",
            "language": language,
            "workspace_dir": str(ws),
            "test_cmd": test_cmd,
            "isolate_test_commands": True,
            "timeout_s": timeout_s,
            "forbid_test_edits": False,
        },
        "messages": [{"role": "user", "content": "probe"}],
    }
    with LargeRepoExecLoopEnv(dummy_row, max_turns=2) as env:
        env.workspace_dir = ws
        return env._exec_command(test_cmd, cwd=ws, timeout_s=timeout_s)


def _candidate_test_commands(
    cand: RepoCandidate,
    ws: Path,
    src_files: list[str],
    test_files: list[str],
) -> list[tuple[str, float]]:
    lang = cand.language
    cmds: list[tuple[str, float]] = []

    if lang == "go":
        # Collect unique package directories touched by tests or sources
        pkg_dirs: list[str] = []
        for tf in test_files:
            if tf.endswith("_test.go"):
                d = str(PurePosixPath(tf).parent)
                rel_pkg = "./" if d in (".", "") else f"./{d}"
                if rel_pkg not in pkg_dirs:
                    pkg_dirs.append(rel_pkg)
        if not pkg_dirs:
            pkg_dirs = ["./..."]
        pkgs = " ".join(pkg_dirs[:4])
        cmds.append((f"GOMAXPROCS=1 go test -count=1 -p 1 -timeout 25s {pkgs}", 35.0))
        if pkgs != "./...":
            cmds.append(("GOMAXPROCS=1 go test -count=1 -p 1 -timeout 25s ./...", 40.0))
        return cmds

    if lang == "python":
        py_tests = [tf for tf in test_files if tf.endswith(".py")]
        # Check src/ layout for PYTHONPATH
        pypath = ".:src" if (ws / "src").is_dir() else "."
        if py_tests:
            tlist = " ".join(py_tests[:4])
            cmds.append((f"PYTHONPATH={pypath} pytest -q --no-header -o addopts='' {tlist}", 30.0))
            cmds.append((f"PYTHONPATH={pypath} python3 -m unittest {' '.join(py_tests[:4])}", 30.0))
        else:
            cmds.append((f"PYTHONPATH={pypath} pytest -q --no-header -o addopts=''", 35.0))
        return cmds

    if lang in ("javascript", "typescript"):
        js_tests = [tf for tf in test_files if tf.endswith((".js", ".mjs", ".cjs", ".ts", ".mts"))]
        # Check for tiny inline mocha/tape/assert shim if needed
        shim_js = (
            "const assert = require('assert');\n"
            "let _tests = [];\n"
            "global.describe = (n, fn) => fn();\n"
            "global.context = (n, fn) => fn();\n"
            "global.suite = (n, fn) => fn();\n"
            "global.it = global.test = (n, fn) => _tests.push([n, fn]);\n"
            "global.before = global.beforeEach = global.after = global.afterEach = () => {};\n"
            "global.expect = (v) => ({\n"
            "  toBe: (e) => assert.strictEqual(v, e),\n"
            "  toEqual: (e) => assert.deepStrictEqual(v, e),\n"
            "  toStrictEqual: (e) => assert.deepStrictEqual(v, e),\n"
            "  toBeTruthy: () => assert.ok(v),\n"
            "  toBeFalsy: () => assert.ok(!v),\n"
            "  toBeNull: () => assert.strictEqual(v, null),\n"
            "  toBeUndefined: () => assert.strictEqual(v, undefined),\n"
            "  toBeDefined: () => assert.notStrictEqual(v, undefined),\n"
            "  toContain: (e) => assert.ok(v && v.includes(e)),\n"
            "  toHaveLength: (n) => assert.strictEqual(v.length, n),\n"
            "  toMatch: (r) => assert.match(String(v), r instanceof RegExp ? r : new RegExp(r)),\n"
            "  toThrow: () => assert.throws(v),\n"
            "  toBeCloseTo: (e, p=2) => assert.ok(Math.abs(v - e) < Math.pow(10, -p)/2),\n"
            "});\n"
        )
        for tf in js_tests[:3]:
            if tf.endswith((".ts", ".mts")):
                cmds.append((f"node --experimental-strip-types --test {tf}", 25.0))
                cmds.append((f"node --experimental-strip-types {tf}", 25.0))
            else:
                cmds.append((f"node --test {tf}", 25.0))
                cmds.append((f"node {tf}", 25.0))
        if js_tests and all(t.endswith((".js", ".cjs")) for t in js_tests[:2]):
            t_req = "; ".join(f"require('./{t}')" for t in js_tests[:2])
            b64_shim = __import__("base64").b64encode(
                (shim_js + f"\n(async () => {{ {t_req}; for (const [n, fn] of _tests) {{ await fn(); }} console.log('PASSED', _tests.length); }})().catch(e => {{ console.error(e); process.exit(1); }});\n").encode("utf-8")
            ).decode("ascii")
            cmds.append((f"node -e \"eval(Buffer.from('{b64_shim}','base64').toString())\"", 25.0))
        return cmds

    if lang == "ruby":
        rb_tests = [tf for tf in test_files if tf.endswith(".rb")]
        inc = "-Ilib:test" if (ws / "test").is_dir() else "-Ilib"
        for tf in rb_tests[:3]:
            cmds.append((f"ruby {inc} {tf}", 25.0))
        if len(rb_tests) > 1:
            reqs = " ".join(f"-r./{t}" for t in rb_tests[:4])
            cmds.append((f"ruby {inc} {reqs} -e ''", 30.0))
        return cmds

    if lang == "php":
        php_tests = [tf for tf in test_files if tf.endswith(".php")]
        if php_tests:
            b64 = __import__("base64").b64encode(_PHP_RUNNER_SRC.encode("utf-8")).decode("ascii")
            targs = " ".join(php_tests[:4])
            cmds.append((
                f"php -r \"file_put_contents('/tmp/_pu.php', base64_decode('{b64}'));\" && php /tmp/_pu.php {targs}",
                30.0,
            ))
        return cmds

    if lang in ("c", "cpp"):
        if (ws / "Makefile").is_file() or (ws / "GNUmakefile").is_file():
            cmds.append(("MAKEFLAGS=-j1 make -j1 test", 35.0))
            cmds.append(("MAKEFLAGS=-j1 make -j1 check", 35.0))
        c_tests = [tf for tf in test_files if tf.endswith((".c", ".cc", ".cpp"))]
        if c_tests:
            t0 = c_tests[0]
            if t0.endswith(".c"):
                c_srcs = " ".join(s for s in src_files if s.endswith(".c"))
                cmds.append((f"gcc -O1 -I. -Iinclude -Isrc {c_srcs} {t0} -lm -o /tmp/tbin && /tmp/tbin", 30.0))
            else:
                cpp_srcs = " ".join(s for s in src_files if s.endswith((".c", ".cc", ".cpp")))
                cmds.append((f"g++ -std=c++17 -O1 -I. -Iinclude -Isrc {cpp_srcs} {t0} -lm -o /tmp/tbin && /tmp/tbin", 30.0))
        return cmds

    return cmds


def build_bugfix_teacher_plans(
    slug: str,
    src_files: list[str],
    test_files: list[str],
    subject: str,
    old_src_map: dict[str, str],
    new_src_map: dict[str, str],
    *,
    use_handover: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build clean multi-turn teacher plan: repo.atlas -> repo.run_test (FAIL) -> parallel repo.read ->
    optional context.handover -> zero-escape <write_file> / surgical repo.edit -> repo.run_test (PASS) -> submit."""
    read_reqs: list[dict[str, Any]] = []
    for sf in src_files[:6]:
        read_reqs.append({"path": sf, "outline": True})
    for tf in test_files[:4]:
        read_reqs.append({"path": tf, "start_line": 1, "max_lines": 180})

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Inspect `{slug}` module layout via `repo.atlas` before running upstream tests.",
            "tool": "repo.atlas",
            "args": {},
        },
        {
            "thinking": "Run the real upstream test suite on the parent checkout to observe exact failure diagnostics.",
            "tool": "repo.run_test",
            "args": {},
            "allow_fail": True,
        },
        {
            "thinking": "Parallel-batch read the outlines of affected source files and the failing upstream regression test.",
            "tool": "repo.read",
            "args": {"requests": read_reqs[:12]},
        },
    ]

    # Targeted line-range parallel read around edited hunks
    hunk_reads: list[dict[str, Any]] = []
    for sf in src_files[:5]:
        old_lines = old_src_map[sf].splitlines()
        new_lines = new_src_map[sf].splitlines()
        sm = difflib.SequenceMatcher(a=old_lines, b=new_lines)
        for tag, i1, i2, _, _ in sm.get_opcodes():
            if tag != "equal":
                start = max(1, i1 - 15)
                hunk_reads.append({"path": sf, "start_line": start, "max_lines": 70})
                break
    if hunk_reads:
        gold_plan.append({
            "thinking": "Parallel-read the exact faulty code regions identified from the test failure.",
            "tool": "repo.read",
            "args": {"requests": hunk_reads[:8]},
        })

    if use_handover:
        gold_plan.append({
            "thinking": "Compact diagnostic context with `context.handover` before applying multi-file edits.",
            "tool": "context.handover",
            "args": {
                "state": (
                    f"Repo: {slug}. Reproduced failing upstream test(s) ({', '.join(test_files[:3])}). "
                    f"Target source file(s) to patch: {', '.join(src_files)}. Next: apply minimal fix and re-run repo.run_test."
                )
            },
        })

    compact_batch: dict[str, str] = {}
    large_edits: list[tuple[str, list[dict[str, Any]]]] = []
    for sf in src_files:
        old_txt = old_src_map[sf]
        new_txt = new_src_map[sf]
        if len(new_txt) <= 7000:
            compact_batch[sf] = new_txt
        else:
            ops = _compute_minimal_replace_ops(sf, old_txt, new_txt)
            if sum(len(o["old"]) + len(o["new"]) for o in ops) > 24000:
                raise RuntimeError(f"Edit diff too large for compact teacher turn in {sf}")
            large_edits.append((sf, ops))

    if compact_batch:
        items = list(compact_batch.items())
        for i in range(0, len(items), 2):
            chunk = dict(items[i : i + 2])
            fnames = ", ".join(chunk.keys())
            gold_plan.append({
                "thinking": f"Apply the root-cause fix in `{fnames}` using zero-escape `<write_file>` to resolve: {subject}",
                "write_files": chunk,
            })

    for sf, ops in large_edits:
        gold_plan.append({
            "thinking": f"Apply surgical fix hunk(s) in `{sf}` via `repo.edit` to resolve: {subject}",
            "tool": "repo.edit",
            "args": {"edits": ops},
        })

    gold_plan.extend([
        {
            "thinking": "Re-run the real upstream test suite inside Bubblewrap to confirm the fix passes with zero regressions.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All upstream regression tests pass cleanly. Emit final concise summary without tool calls.",
            "submit": f"Fixed the upstream issue in `{slug}` ({', '.join(src_files)}): {subject}. Verified upstream tests pass cleanly.",
        },
    ])

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: submit unmodified parent checkout without fixing the bug.",
            "submit": "No edits applied (negative control for parent commit failure).",
        }
    ]
    return gold_plan, neg_plan


def _scan_candidate_commits(
    cand: RepoCandidate,
    repo_dir: Path,
    *,
    max_scan: int = 50,
    prefer_crash_healing: bool = False,
) -> list[dict[str, Any]]:
    raw = _git_out(repo_dir, ["log", "--no-merges", f"-n{max_scan}", "--format=%H\t%P\t%s"])
    src_exts = _LANG_SRC_EXTS[cand.language]
    candidates: list[dict[str, Any]] = []

    for line in raw.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        fix_sha, parents_str, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
        parents = parents_str.split()
        if len(parents) != 1:
            continue
        parent_sha = parents[0]
        if _SKIP_SUBJECT_RE.search(subject):
            continue
        if not _BUG_GREP_RE.search(subject):
            continue

        try:
            ns_out = _git_out(repo_dir, ["diff", "--name-status", "--no-renames", parent_sha, fix_sha], timeout_s=10)
        except Exception:
            continue

        src_files: list[str] = []
        test_files: list[str] = []
        disqualify = False
        for dline in ns_out.splitlines():
            cols = dline.split("\t")
            if len(cols) < 2:
                continue
            status, rel = cols[0].strip(), cols[1].strip()
            if status not in ("M", "A"):
                disqualify = True
                break
            if _is_doc_or_ci_path(rel):
                continue
            if _is_probable_test_file(rel, cand.language):
                test_files.append(rel)
                continue
            ext = PurePosixPath(rel).suffix.lower()
            if ext in src_exts:
                if status != "M":
                    disqualify = True
                    break
                src_files.append(rel)
            elif ext in _DOC_OR_META_EXTS:
                if PurePosixPath(rel).name in (
                    "go.mod", "go.sum", "package.json", "package-lock.json",
                    "composer.json", "composer.lock", "pyproject.toml", "setup.py",
                ):
                    disqualify = True
                    break
            else:
                disqualify = True
                break

        if disqualify or not (1 <= len(src_files) <= 8) or not (1 <= len(test_files) <= 8):
            continue
        if any(_is_test_path(sf) for sf in src_files):
            continue

        try:
            numstat = _git_out(repo_dir, ["diff", "--numstat", parent_sha, fix_sha, "--", *src_files], timeout_s=10)
            changed = 0
            for nl in numstat.splitlines():
                cols = nl.split("\t")
                if len(cols) >= 2 and cols[0].isdigit() and cols[1].isdigit():
                    changed += int(cols[0]) + int(cols[1])
            if not (1 <= changed <= 280):
                continue
        except Exception:
            continue

        is_crash = bool(_CRASH_HEALING_PRIORITY_RE.search(subject))
        candidates.append({
            "fix_sha": fix_sha,
            "parent_sha": parent_sha,
            "subject": subject,
            "src_files": sorted(src_files),
            "test_files": sorted(test_files),
            "changed_lines": changed,
            "is_crash_priority": is_crash,
        })

    if prefer_crash_healing:
        candidates.sort(key=lambda c: (0 if c["is_crash_priority"] else 1, 0 if len(c["src_files"]) >= 2 else 1, c["changed_lines"]))
    else:
        candidates.sort(key=lambda c: (0 if len(c["src_files"]) >= 2 else 1, c["changed_lines"]))
    return candidates


def mine_single_git_repo(
    cand: RepoCandidate,
    *,
    track: str,
    subtrack: str,
    id_prefix: str,
    checkpoint_path: Path,
    out_dir: Path = OUT_DIR,
    prefer_crash_healing: bool = False,
    max_commits_to_try: int = 7,
) -> dict[str, Any]:
    """Strictly sequential, ephemeral shallow-clone (--depth 50) single-repo git bugfix miner."""
    t0 = time.monotonic()
    summary: dict[str, Any] = {
        "slug": cand.slug,
        "language": cand.language,
        "domain": cand.domain,
        "tasks": [],
        "status": "ok",
        "error": None,
        "commits_scanned": 0,
        "commits_tried": 0,
    }
    try:
        with clone_repo_ephemeral(cand.slug, depth=50, timeout_s=90, out_dir=out_dir) as (repo_dir, prov):
            head_files, _ = count_tree_scale(repo_dir)
            if head_files < cand.min_files:
                summary["status"] = f"skipped_too_few_files({head_files}<{cand.min_files})"
                return summary

            bug_hit = dir_has_bug_comment(repo_dir)
            if bug_hit:
                summary["status"] = f"skipped_upstream_bug_comment({bug_hit})"
                return summary

            commits = _scan_candidate_commits(
                cand, repo_dir, max_scan=50, prefer_crash_healing=prefer_crash_healing
            )
            summary["commits_scanned"] = len(commits)
            if not commits:
                summary["status"] = "no_candidate_commits"
                return summary

            used_file_sets: list[set[str]] = []
            infra_failures = 0
            eff_max_try = 4 if cand.language in ("c", "cpp") else min(max_commits_to_try, 7)

            for cm in commits:
                if len(summary["tasks"]) >= cand.max_tasks:
                    break
                if summary["commits_tried"] >= eff_max_try:
                    break
                if infra_failures >= 2:
                    summary["status"] = "stopped_infra_deps"
                    break

                sf_set = set(cm["src_files"])
                if sf_set in used_file_sets and len(sf_set) == 1 and len(summary["tasks"]) >= 1:
                    continue

                summary["commits_tried"] += 1
                fix_sha = cm["fix_sha"]
                parent_sha = cm["parent_sha"]
                src_files = cm["src_files"]
                test_files = cm["test_files"]
                subject = cm["subject"]

                old_src_map: dict[str, str] = {}
                new_src_map: dict[str, str] = {}
                bad_src = False
                for sf in src_files:
                    try:
                        raw_old = _git_show_bytes(repo_dir, parent_sha, sf)
                        raw_new = _git_show_bytes(repo_dir, fix_sha, sf)
                        if len(raw_old) > 220_000 or len(raw_new) > 220_000 or b"\x00" in raw_old[:4096]:
                            bad_src = True
                            break
                        old_src_map[sf] = raw_old.decode("utf-8")
                        new_src_map[sf] = raw_new.decode("utf-8")
                        if old_src_map[sf] == new_src_map[sf]:
                            bad_src = True
                            break
                    except Exception:
                        bad_src = True
                        break
                if bad_src:
                    continue

                with make_work_tempdir("git_ws_", out_dir=out_dir) as td:
                    ws = td / "repo"
                    ws.mkdir()
                    _export_git_tree(repo_dir, parent_sha, ws)
                    trim_huge_non_source_blobs(ws, set(src_files) | set(test_files))

                    try:
                        for tf in test_files:
                            raw_t = _git_show_bytes(repo_dir, fix_sha, tf)
                            tp = ws / tf
                            tp.parent.mkdir(parents=True, exist_ok=True)
                            tp.write_bytes(raw_t)
                    except Exception:
                        continue

                    fcount, _ = count_tree_scale(ws)
                    if fcount < cand.min_files:
                        continue
                    if dir_has_bug_comment(ws) is not None:
                        continue

                    cmd_cands = _candidate_test_commands(cand, ws, src_files, test_files)
                    if not cmd_cands:
                        continue

                    verified_cmd = None
                    for test_cmd, timeout_s in cmd_cands:
                        parent_res = _run_in_bwrap(ws, cand.language, test_cmd, timeout_s)
                        if parent_res.get("passed"):
                            continue
                        if _is_infra_failure(parent_res):
                            infra_failures += 1
                            continue

                        for sf in src_files:
                            (ws / sf).write_text(new_src_map[sf], encoding="utf-8")
                        child_res = _run_in_bwrap(ws, cand.language, test_cmd, timeout_s)
                        for sf in src_files:
                            (ws / sf).write_text(old_src_map[sf], encoding="utf-8")

                        if child_res.get("passed") and child_res.get("exit_code") == 0:
                            verified_cmd = (test_cmd, timeout_s, parent_res, child_res)
                            break
                        elif _is_infra_failure(child_res):
                            infra_failures += 1

                    if verified_cmd is None:
                        continue

                    test_cmd, timeout_s, parent_res, child_res = verified_cmd
                    short_sha = fix_sha[:10]
                    task_id = f"{id_prefix}-{cand.language}-{_slug_id(cand.slug)}-{short_sha}"

                    try:
                        gold_plan, neg_plan = build_bugfix_teacher_plans(
                            cand.slug,
                            src_files,
                            test_files,
                            subject,
                            old_src_map,
                            new_src_map,
                            use_handover=(len(src_files) >= 2),
                        )
                    except Exception:
                        continue

                    ws_rel, ws_sha, packed_files, packed_bytes = pack_dir_to_workspace_tar_gz(
                        task_id, ws, out_dir=out_dir
                    )

                    fail_tail = ((parent_res.get("stderr") or "") + "\n" + (parent_res.get("stdout") or "")).strip()
                    fail_tail = "\n".join(fail_tail.splitlines()[-18:])[:1200]
                    domain_desc = {
                        "web_svg_ui": "web/SVG/DOM/CSS rendering",
                        "3d_geom_dsp": "3D/geometry/CAD/DSP",
                        "crash_healing": "crash-recovery/resilience/storage",
                    }.get(cand.domain, cand.domain)
                    prompt_text = (
                        f"You are working on a real upstream {cand.language.upper()} {domain_desc} repository "
                        f"(`{cand.slug}`, {packed_files} files, {packed_bytes // 1024} KB).\n"
                        f"A regression test suite is currently failing on this checkout. "
                        f"Explore the repository with `repo.atlas`, `repo.search`, `repo.read`, and `repo.run_test`, "
                        f"diagnose the root cause, apply the minimal fix in the non-test source files without modifying tests, "
                        f"re-run `repo.run_test` until all tests pass, and then submit a concise summary.\n\n"
                        f"Reported issue summary: {subject}"
                    )

                    row: dict[str, Any] = {
                        "schema": "lm-exe-large-repo/v1",
                        "id": task_id,
                        "split": "pending",
                        "track": track,
                        "subtrack": subtrack,
                        "domain": cand.domain,
                        "operator": "large_repo_bugfix",
                        "engine_family": "large_repo_exec_loop",
                        "env_type": "LargeRepoExecLoopEnv",
                        "lineage": LINEAGE,
                        "language": cand.language,
                        "source_language": cand.language,
                        "oss_repo": prov["repo"],
                        "oss_commit": fix_sha,
                        "oss_parent_commit": parent_sha,
                        "oss_license": prov["license"],
                        "file_count": packed_files,
                        "workspace_bytes": packed_bytes,
                        "edited_file_count": len(src_files),
                        "changed_lines": cm["changed_lines"],
                        "provenance": [
                            {
                                "repo": prov["repo"],
                                "slug": cand.slug,
                                "revision": fix_sha,
                                "parent_revision": parent_sha,
                                "license": prov["license"],
                                "commit_subject": subject,
                                "src_files": src_files,
                                "test_files": test_files,
                            }
                        ],
                        "prompt": prompt_text,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "verifier": {
                            "kind": "large_repo_bugfix",
                            "language": cand.language,
                            "workspace_tar_gz": ws_rel,
                            "workspace_tar_sha256": ws_sha,
                            "test_cmd": test_cmd,
                            "isolate_test_commands": True,
                            "timeout_s": max(25.0, float(timeout_s)),
                            "forbid_test_edits": True,
                            "allow_custom_test_cmd": False,
                            "failing_symptom": fail_tail,
                            "target_files": src_files,
                        },
                    }
                    rec = {
                        "row": row,
                        "gold_plan": gold_plan,
                        "neg_plan": neg_plan,
                        "mine_receipt": {
                            "parent_exit_code": parent_res.get("exit_code"),
                            "parent_passed": bool(parent_res.get("passed")),
                            "parent_duration_s": parent_res.get("duration_s"),
                            "child_exit_code": child_res.get("exit_code"),
                            "child_passed": bool(child_res.get("passed")),
                            "child_duration_s": child_res.get("duration_s"),
                        },
                    }
                    append_jsonl_checkpoint(checkpoint_path, rec)
                    summary["tasks"].append(task_id)
                    used_file_sets.append(sf_set)
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
    finally:
        summary["elapsed_s"] = round(time.monotonic() - t0, 1)

    return summary


def mine_git_catalog_sequential(
    candidates: list[RepoCandidate],
    *,
    track: str,
    subtrack: str,
    id_prefix: str,
    ckpt_name: str,
    done_log_name: str,
    target_total: int,
    lang_cap: int = 8,
    prefer_crash_healing: bool = False,
    out_dir: Path = OUT_DIR,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Strictly sequential (--workers 1) resumable real-OSS git bugfix mining loop."""
    ckpts_dir = out_dir / "checkpoints"
    ckpt_path = ckpts_dir / ckpt_name
    done_log_path = ckpts_dir / done_log_name

    existing = load_jsonl_checkpoint(ckpt_path) if resume else []
    tried_slugs: set[str] = set()
    if resume and done_log_path.is_file():
        for rec in load_jsonl_checkpoint(done_log_path):
            if rec.get("slug"):
                tried_slugs.add(str(rec["slug"]))

    lang_counts: dict[str, int] = {}
    for rec in existing:
        lg = str((rec.get("row") or {}).get("language") or "")
        lang_counts[lg] = lang_counts.get(lg, 0) + 1

    print(
        f"[{id_prefix}] Starting sequential mine (--workers 1): {len(existing)} resumed "
        f"({lang_counts}), target={target_total}, tried={len(tried_slugs)}.",
        flush=True,
    )

    for idx, cand in enumerate(candidates, 1):
        if len(existing) >= target_total:
            break
        if cand.slug in tried_slugs:
            continue
        if lang_counts.get(cand.language, 0) >= lang_cap:
            continue

        print(
            f"  [{id_prefix} {idx:3d}/{len(candidates)}] Cloning & mining {cand.language:10s} {cand.slug} "
            f"(have {len(existing)}/{target_total}, {cand.language}={lang_counts.get(cand.language, 0)})...",
            flush=True,
        )
        summary = mine_single_git_repo(
            cand,
            track=track,
            subtrack=subtrack,
            id_prefix=id_prefix,
            checkpoint_path=ckpt_path,
            out_dir=out_dir,
            prefer_crash_healing=prefer_crash_healing,
        )
        append_jsonl_checkpoint(done_log_path, summary)
        tried_slugs.add(cand.slug)

        n_new = len(summary["tasks"])
        if n_new > 0:
            existing = load_jsonl_checkpoint(ckpt_path)
            lang_counts = {}
            for rec in existing:
                lg = str((rec.get("row") or {}).get("language") or "")
                lang_counts[lg] = lang_counts.get(lg, 0) + 1
            print(
                f"      + FOUND {n_new} task(s) from {cand.slug} in {summary['elapsed_s']}s "
                f"-> {lang_counts} (total={len(existing)})",
                flush=True,
            )
        else:
            print(
                f"      - 0 tasks from {cand.slug} ({summary['status']}"
                f"{': ' + summary['error'] if summary.get('error') else ''}, "
                f"scanned={summary['commits_scanned']}, tried={summary['commits_tried']}, {summary['elapsed_s']}s)",
                flush=True,
            )

    return load_jsonl_checkpoint(ckpt_path)
