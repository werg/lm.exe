"""Automated Parallel Multi-Language Real-OSS Git Bug-Fix Miner (Track 1A).

Mines real upstream bug-fix commits across Go, Python, JS/TS, C/C++, and Rust
permissive OSS repositories (`30-1,000+` files, `150 KB-30 MB+` source):
  1. Checks out `parent_sha` + overlays ONLY the fix commit's real regression test(s).
  2. Runs the real upstream test suite inside Bubblewrap (`isolate_test_commands=True`)
     on `parent` -> MUST FAIL (genuine reproducible bug, NOT timeout/missing-dep).
  3. Applies the real upstream `fix` diff (non-test source files) -> runs inside
     Bubblewrap -> MUST PASS!
  4. Packs clean `.tar.gz` workspace (`0` BUG comments), builds verified multi-turn
     teacher plan (`repo.atlas` -> `repo.run_test` -> batched `repo.read` ->
     `<write_file>` / `repo.edit` -> `repo.run_test` -> submit) + negative control.
  5. Parallelizes across local CPUs (`ThreadPoolExecutor`, `OMP_NUM_THREADS=1`) with
     per-repo fault tolerance and incremental JSONL checkpointing.
"""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import difflib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import time
from typing import Any

from frontier_realism.common import BUG_COMMENT_RE
from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, _is_test_path

from .common import (
    OUT_DIR,
    REPO_ROOT,
    SKIP_PACK_DIRS,
    append_jsonl_checkpoint,
    clone_oss_repo_local,
    dir_has_bug_comment,
    ensure_work_dirs,
    load_jsonl_checkpoint,
    make_local_tempdir,
    pack_dir_to_workspace_tar_gz,
)
from .repo_catalog import RepoCandidate

TRACK = "scale_large_repo_and_data"
SUBTRACK = "large_repo_git_bugfix"

_BUG_GREP_RE = re.compile(
    r"\b(fix|fixed|fixes|fixing|bug|crash|panic|leak|overflow|underflow|race|"
    r"regression|error|wrong|incorrect|edge|nil|null|bounds|escape|parse|invalid|"
    r"fail|fails|failing|hang|deadlock|corrupt|handle|prevent|avoid|issue|resolve|"
    r"correct|broken|missing|check|guard|clamp|truncate|utf|unicode|empty|zero)\b",
    re.IGNORECASE,
)
_SKIP_SUBJECT_RE = re.compile(
    r"^(merge\b|revert\b|bump\b|chore\b|ci\b|docs?\b|style\b|release\b|version\b|deps\b|build\(deps\)|prepare release|update readme)",
    re.IGNORECASE,
)

_LANG_SRC_EXTS: dict[str, frozenset[str]] = {
    "go": frozenset({".go"}),
    "python": frozenset({".py"}),
    "javascript": frozenset({".js", ".mjs", ".cjs", ".ts", ".mts"}),
    "c": frozenset({".c", ".h"}),
    "cpp": frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx", ".inl"}),
    "rust": frozenset({".rs"}),
}

_DOC_OR_META_EXTS = frozenset({
    ".md", ".rst", ".txt", ".yml", ".yaml", ".toml", ".lock", ".sum", ".json",
    ".gitignore", ".editorconfig", ".png", ".jpg", ".svg", ".ico", ".pdf",
})

_INFRA_FAIL_PATTERNS = (
    "go: downloading",
    "lookup proxy.golang.org",
    "dial tcp",
    "ModuleNotFoundError",
    "No module named",
    "Cannot find module",
    "ERR_MODULE_NOT_FOUND",
    "no matching package named",
    "failed to select a version for",
    "network is unreachable",
    "Temporary failure in name resolution",
    "command not found",
    "not found\n",
)


def _slug_id(slug: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")


def _git_out(repo_dir: Path, args: list[str], *, timeout_s: int = 20) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), *args],
        text=True,
        errors="replace",
        timeout=timeout_s,
    )


def _git_show_bytes(repo_dir: Path, rev: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", f"{rev}:{rel_path}"],
        timeout=20,
    )


def _export_git_tree(repo_dir: Path, rev: str, dst: Path) -> None:
    proc = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", "--format=tar", rev],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        tf.extractall(dst, filter="data")
    rc = proc.wait(timeout=30)
    if rc != 0:
        raise RuntimeError(f"git archive failed for {repo_dir}@{rev}")


def _is_probable_test_file(rel: str, language: str) -> bool:
    if _is_test_path(rel):
        return True
    low = rel.lower()
    parts = PurePosixPath(low).parts
    if any(p in ("_test", "testing", "testcases", "benchmarks", "benches", "fuzz", "regress", "regressions") for p in parts[:-1]):
        return True
    name = PurePosixPath(low).name
    if language == "go" and name.endswith("_test.go"):
        return True
    if language == "python" and (name.startswith("test_") or name.endswith("_test.py") or "tests/" in low or "/test/" in low):
        return True
    if language == "javascript" and (".test." in name or ".spec." in name or name.endswith("-test.js") or name.endswith("_test.js")):
        return True
    if language in ("c", "cpp") and ("test" in name or "test" in parts[:-1]):
        return True
    if language == "rust" and ("tests/" in low or name.endswith("_test.rs") or name == "tests.rs"):
        return True
    return False


def _is_doc_or_ci_path(rel: str) -> bool:
    low = rel.lower()
    parts = PurePosixPath(low).parts
    if any(p in (".github", ".gitlab", ".circleci", "docs", "doc", "examples", "example", "website", "benchmarks") for p in parts):
        return True
    name = PurePosixPath(low).name
    if name in ("changelog", "changelog.md", "changes.md", "changes.rst", "changes", "history.md", "news", "readme", "readme.md", "readme.rst", "authors", "contributors", "license"):
        return True
    return False


def _trim_huge_non_source_blobs(ws: Path, protect_paths: set[str], max_total_bytes: int = 26 * 1024 * 1024) -> None:
    """If an exported repo exceeds max_total_bytes, remove huge non-source blobs (>1 MB) not needed by tests."""
    files: list[tuple[int, Path, str]] = []
    total = 0
    for root, dirs, filenames in os.walk(ws, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_PACK_DIRS]
        for fn in filenames:
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            sz = p.stat().st_size
            rel = p.relative_to(ws).as_posix()
            total += sz
            files.append((sz, p, rel))
    if total <= max_total_bytes:
        return
    # Remove largest non-source blobs first (media/archives/giant test blobs not in protect_paths)
    code_exts = {".go", ".py", ".js", ".mjs", ".cjs", ".ts", ".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".cmake", ".mk"}
    for sz, p, rel in sorted(files, reverse=True):
        if total <= max_total_bytes:
            break
        if rel in protect_paths or sz < 512 * 1024:
            continue
        if p.suffix.lower() in code_exts:
            continue
        try:
            p.unlink()
            total -= sz
        except OSError:
            pass


def _count_tree_scale(ws: Path) -> tuple[int, int]:
    count = 0
    total = 0
    for root, dirs, filenames in os.walk(ws, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_PACK_DIRS]
        for fn in filenames:
            p = Path(root) / fn
            if p.is_symlink() or not p.is_file():
                continue
            count += 1
            total += p.stat().st_size
    return count, total


def _run_in_bwrap(ws: Path, language: str, test_cmd: str, timeout_s: float) -> dict[str, Any]:
    """Run `test_cmd` inside exact `LargeRepoExecLoopEnv` Bubblewrap isolation."""
    dummy_row = {
        "id": "probe",
        "language": language,
        "verifier": {
            "kind": "large_repo_bugfix",
            "test_cmd": test_cmd,
            "isolate_test_commands": True,
            "timeout_s": timeout_s,
            "workspace_files": {"README": "probe"},
        },
    }
    env = LargeRepoExecLoopEnv(dummy_row, max_turns=2)
    env.workspace_dir = ws
    env.isolate_tests = True
    return env._exec_command(test_cmd, cwd=ws, timeout_s=timeout_s)


def _is_infra_failure(res: dict[str, Any]) -> bool:
    if res.get("timed_out"):
        return True
    combined = (res.get("stdout") or "") + "\n" + (res.get("stderr") or "")
    for pat in _INFRA_FAIL_PATTERNS:
        if pat in combined:
            return True
    return False


def _detect_cmake_test_flags(ws: Path) -> list[str]:
    cm = ws / "CMakeLists.txt"
    if not cm.is_file():
        return []
    txt = cm.read_text(encoding="utf-8", errors="replace")[:50000]
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON"]
    for m in re.finditer(r"option\s*\(\s*([A-Za-z0-9_]*TESTS?[A-Za-z0-9_]*)\b", txt, re.IGNORECASE):
        opt = m.group(1)
        up = opt.upper()
        if any(bad in up for bad in ("FUZZ", "BENCH", "INSTALL", "SANITIZ", "VALGRIND", "COVERAGE", "DISABLE", "SKIP", "NO_")):
            continue
        flag = f"-D{opt}=ON"
        if flag not in flags:
            flags.append(flag)
    return flags[:8]


def _extract_go_modified_tests(repo_dir: Path, parent_sha: str, fix_sha: str, test_files: list[str]) -> list[str]:
    go_tests = [f for f in test_files if f.endswith("_test.go")]
    if not go_tests:
        return []
    try:
        diff = _git_out(repo_dir, ["diff", "-U0", parent_sha, fix_sha, "--", *go_tests], timeout_s=15)
    except Exception:
        return []
    names: list[str] = []
    for ln in diff.splitlines():
        m = re.match(r"^\+func\s+(Test[A-Za-z0-9_]+)\s*\(", ln)
        if m and m.group(1) not in names:
            names.append(m.group(1))
    return names[:8]


def _candidate_test_commands(
    cand: RepoCandidate,
    repo_dir: Path,
    ws: Path,
    parent_sha: str,
    fix_sha: str,
    src_files: list[str],
    test_files: list[str],
) -> list[tuple[str, float]]:
    """Return ordered list of `(test_cmd, timeout_s)` candidates to try inside Bubblewrap."""
    cmds: list[tuple[str, float]] = []

    if cand.language == "go":
        pkg_dirs: list[str] = []
        for tf in test_files:
            if tf.endswith(".go") or "testdata" in tf:
                d = PurePosixPath(tf).parent.as_posix()
                if d.endswith("/testdata"):
                    d = PurePosixPath(d).parent.as_posix()
                pkg = "." if d in ("", ".") else f"./{d}"
                if pkg not in pkg_dirs:
                    pkg_dirs.append(pkg)
        if not pkg_dirs:
            for sf in src_files:
                d = PurePosixPath(sf).parent.as_posix()
                pkg = "." if d in ("", ".") else f"./{d}"
                if pkg not in pkg_dirs:
                    pkg_dirs.append(pkg)
        pkgs_str = " ".join(pkg_dirs[:4])
        mod_tests = _extract_go_modified_tests(repo_dir, parent_sha, fix_sha, test_files)
        cmds.append((f"go test -v -count=1 {pkgs_str}", 30.0))
        if mod_tests and len(pkg_dirs) == 1:
            rx = "|".join(re.escape(t) for t in mod_tests)
            cmds.append((f"go test -v -count=1 -run '^({rx})$' {pkg_dirs[0]}", 25.0))

    elif cand.language == "python":
        py_tests = [tf for tf in test_files if tf.endswith(".py") and PurePosixPath(tf).name != "conftest.py"]
        pypath = "src:." if (ws / "src").is_dir() else "."
        if py_tests:
            tlist = " ".join(py_tests[:4])
            cmds.append((f"PYTHONPATH={pypath} python3 -m pytest -o addopts='' -q {tlist}", 30.0))
            if len(py_tests) == 1:
                mod = py_tests[0].removesuffix(".py").replace("/", ".")
                cmds.append((f"PYTHONPATH={pypath} python3 -m unittest {mod}", 25.0))

    elif cand.language == "javascript":
        js_tests = [tf for tf in test_files if tf.endswith((".js", ".mjs", ".cjs", ".ts", ".mts"))]
        if js_tests:
            tlist = " ".join(js_tests[:3])
            has_ts = any(t.endswith((".ts", ".mts")) for t in js_tests)
            if has_ts:
                cmds.append((f"node --experimental-strip-types --test {tlist}", 25.0))
            else:
                cmds.append((f"node --test {tlist}", 25.0))
                cmds.append((f"node {js_tests[0]}", 25.0))
        elif (ws / "test/run.js").is_file():
            cmds.append(("node test/run.js", 30.0))

    elif cand.language in ("c", "cpp"):
        if (ws / "CMakeLists.txt").is_file():
            flags = " ".join(_detect_cmake_test_flags(ws))
            cmds.append((
                f"rm -rf /tmp/fr2_build && cmake -S . -B /tmp/fr2_build {flags} && "
                f"cmake --build /tmp/fr2_build -j4 && ctest --test-dir /tmp/fr2_build --output-on-failure",
                75.0,
            ))
        if (ws / "Makefile").is_file():
            mk_txt = (ws / "Makefile").read_text(encoding="utf-8", errors="replace")[:30000]
            if re.search(r"^test\s*:", mk_txt, re.M):
                cmds.append(("rm -rf /tmp/fr2_mk && cp -r . /tmp/fr2_mk && make -C /tmp/fr2_mk -j4 test", 75.0))
            elif re.search(r"^check\s*:", mk_txt, re.M):
                cmds.append(("rm -rf /tmp/fr2_mk && cp -r . /tmp/fr2_mk && make -C /tmp/fr2_mk -j4 check", 75.0))

    elif cand.language == "rust":
        base_dir = (ws / cand.test_hint) if cand.test_hint else ws
        cargo_toml = base_dir / "Cargo.toml"
        crate_name = ""
        edition = "2021"
        if cargo_toml.is_file():
            ct = cargo_toml.read_text(encoding="utf-8", errors="replace")
            m_name = re.search(r'^\s*name\s*=\s*"([^"]+)"', ct, re.M)
            if m_name:
                crate_name = m_name.group(1).replace("-", "_")
            m_ed = re.search(r'^\s*edition\s*=\s*"(\d+)"', ct, re.M)
            if m_ed:
                edition = m_ed.group(1)
        lib_rel = f"{cand.test_hint}/src/lib.rs" if cand.test_hint else "src/lib.rs"
        int_test_files = [
            tf for tf in test_files
            if tf.endswith(".rs") and "/tests/" in f"/{tf}" and PurePosixPath(tf).name != "mod.rs"
        ]
        # Direct `rustc` offline test commands (works even when Cargo.toml has external dev-deps!)
        if (ws / lib_rel).is_file() and crate_name:
            if int_test_files:
                tf = int_test_files[0]
                cmds.append((
                    f"rustc --edition={edition} --crate-type=lib --crate-name={crate_name} {lib_rel} -o /tmp/lib{crate_name}.rlib && "
                    f"rustc --edition={edition} --test {tf} --extern {crate_name}=/tmp/lib{crate_name}.rlib -o /tmp/fr2_rtest && /tmp/fr2_rtest",
                    40.0,
                ))
            cmds.append((
                f"rustc --edition={edition} --test --crate-name={crate_name} {lib_rel} -o /tmp/fr2_rtest && /tmp/fr2_rtest",
                40.0,
            ))
        manifest_arg = f"--manifest-path {cand.test_hint}/Cargo.toml " if cand.test_hint else ""
        if int_test_files:
            cmds.append((
                f"CARGO_TARGET_DIR=/tmp/fr2_cargo cargo test --offline {manifest_arg}--test {PurePosixPath(int_test_files[0]).stem}",
                60.0,
            ))
        cmds.append((
            f"CARGO_TARGET_DIR=/tmp/fr2_cargo cargo test --offline {manifest_arg}--lib",
            60.0,
        ))

    return cmds


def _rust_has_external_deps(ws: Path, test_hint: str = "") -> bool:
    """Return True if non-optional runtime [dependencies] require external crates (dev-deps OK via rustc!)."""
    cargo_toml = (ws / test_hint / "Cargo.toml") if test_hint else (ws / "Cargo.toml")
    if not cargo_toml.is_file():
        return True
    txt = cargo_toml.read_text(encoding="utf-8", errors="replace")
    in_dep = False
    for raw in txt.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            low = line.lower()
            in_dep = (
                low == "[dependencies]"
                or (low.startswith("[dependencies.") and "dev" not in low)
                or (low.startswith("[target.") and ".dependencies" in low and "dev-dependencies" not in low)
            )
            continue
        if in_dep and "=" in line:
            if "path =" in line or "path=" in line or "optional = true" in line or "optional=true" in line:
                continue
            return True
    return False


def _go_has_unvendored_external_deps(ws: Path) -> bool:
    """Return True if go.mod requires external modules and vendor/ does not exist."""
    if (ws / "vendor").is_dir():
        return False
    gm = ws / "go.mod"
    if not gm.is_file():
        return False
    txt = gm.read_text(encoding="utf-8", errors="replace")
    in_req = False
    for raw in txt.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        if line.startswith("require ("):
            in_req = True
            continue
        if in_req and line == ")":
            in_req = False
            continue
        if in_req or line.startswith("require "):
            return True
    return False


def _compute_minimal_replace_ops(rel_path: str, old_text: str, new_text: str) -> list[dict[str, Any]]:
    """Convert diff between old_text and new_text into unambiguous `repo.edit` replace operations."""
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    ops: list[dict[str, Any]] = []
    groups = list(sm.get_grouped_opcodes(n=4))
    cur = old_text
    for grp in groups:
        i1, i2 = grp[0][1], grp[-1][2]
        j1, j2 = grp[0][3], grp[-1][4]
        pad = 0
        while True:
            s_i1 = max(0, i1 - pad)
            s_i2 = min(len(old_lines), i2 + pad)
            s_j1 = max(0, j1 - pad)
            s_j2 = min(len(new_lines), j2 + pad)
            old_seg = "".join(old_lines[s_i1:s_i2])
            new_seg = "".join(new_lines[s_j1:s_j2])
            if old_seg and cur.count(old_seg) == 1:
                break
            pad += 4
            if s_i1 == 0 and s_i2 == len(old_lines):
                break
        ops.append({"file": rel_path, "old": old_seg, "new": new_seg})
        cur = cur.replace(old_seg, new_seg, 1)
    if cur != new_text:
        raise RuntimeError(f"Minimal replace reconstruction mismatch for {rel_path}")
    return ops


def _build_teacher_plans(
    slug: str,
    src_files: list[str],
    test_files: list[str],
    test_cmd: str,
    subject: str,
    old_src_map: dict[str, str],
    new_src_map: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build clean multi-turn teacher plan (`repo.atlas` -> `repo.run_test` -> batched `repo.read` -> edit -> `repo.run_test` -> submit)."""
    read_reqs: list[dict[str, Any]] = [{"path": sf, "mode": "outline"} for sf in src_files[:6]]
    if test_files:
        read_reqs.append({"path": test_files[0], "start_line": 1, "end_line": 120})

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Inspect the `{slug}` repository architecture with `repo.atlas` before running the failing upstream tests.",
            "tool": "repo.atlas",
            "args": {},
        },
        {
            "thinking": "Run the real upstream test suite on the parent checkout to observe the exact failing diagnostics.",
            "tool": "repo.run_test",
            "args": {},
            "allow_fail": True,
        },
        {
            "thinking": "Parallel-batch read the outlines of the candidate source files and the failing regression test.",
            "tool": "repo.read",
            "args": {"requests": read_reqs[:12]},
        },
    ]

    # Prefer `<write_file>` for compact source files (<= 7000 bytes), surgical `repo.edit` for larger files
    compact_batch: dict[str, str] = {}
    large_edits: list[tuple[str, list[dict[str, Any]]]] = []
    for sf in src_files:
        old_txt = old_src_map[sf]
        new_txt = new_src_map[sf]
        if len(new_txt) <= 7000:
            compact_batch[sf] = new_txt
        else:
            ops = _compute_minimal_replace_ops(sf, old_txt, new_txt)
            # Keep each edit turn compact
            if sum(len(o["old"]) + len(o["new"]) for o in ops) > 24000:
                raise RuntimeError(f"Edit diff too large for compact teacher turn in {sf}")
            large_edits.append((sf, ops))

    if compact_batch:
        # Write up to 2 compact files per turn via zero-escape <write_file>
        items = list(compact_batch.items())
        for i in range(0, len(items), 2):
            chunk = dict(items[i : i + 2])
            fnames = ", ".join(chunk.keys())
            gold_plan.append({
                "thinking": f"Apply the root-cause fix in `{fnames}` using `<write_file>` to resolve: {subject}",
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
            "thinking": "Re-run the real upstream test command inside Bubblewrap to confirm the fix passes with zero regressions.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All upstream regression tests pass cleanly. Emit final concise summary without tool calls.",
            "submit": f"Fixed the upstream issue in `{slug}` ({', '.join(src_files)}): {subject}. Verified `{test_cmd}` passes cleanly.",
        },
    ])

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: submit unmodified parent checkout without fixing the bug.",
            "submit": "No edits applied (negative control for parent commit failure).",
        }
    ]
    return gold_plan, neg_plan


def _scan_candidate_commits(cand: RepoCandidate, repo_dir: Path, max_scan: int = 240) -> list[dict[str, Any]]:
    """Scan git log for clean real bug-fix commits (`1-8` src files + `>=1` test file)."""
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
                # Skip deletes/renames for clean unambiguous edits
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
                    # Prefer modifying existing source files so parent has the file
                    disqualify = True
                    break
                if cand.test_hint and not rel.startswith(cand.test_hint + "/"):
                    disqualify = True
                    break
                src_files.append(rel)
            elif ext in _DOC_OR_META_EXTS:
                # Reject dependency bumps in go.mod / Cargo.toml / package.json
                if PurePosixPath(rel).name in ("go.mod", "go.sum", "Cargo.toml", "Cargo.lock", "package.json", "package-lock.json", "pyproject.toml"):
                    disqualify = True
                    break
            else:
                disqualify = True
                break

        if disqualify or not (1 <= len(src_files) <= 8) or len(test_files) < 1:
            continue
        if len(test_files) > 8:
            continue
        # Ensure no src_file triggers _is_test_path
        if any(_is_test_path(sf) for sf in src_files):
            continue

        # Check diff size on src_files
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

        candidates.append({
            "fix_sha": fix_sha,
            "parent_sha": parent_sha,
            "subject": subject,
            "src_files": sorted(src_files),
            "test_files": sorted(test_files),
            "changed_lines": changed,
        })

    # Prefer multi-file fixes first, then smaller-to-medium clean diffs
    candidates.sort(key=lambda c: (0 if len(c["src_files"]) >= 2 else 1, c["changed_lines"]))
    return candidates


def mine_single_repo(
    cand: RepoCandidate,
    *,
    out_dir: Path = OUT_DIR,
    checkpoint_path: Path,
    max_commits_to_try: int = 10,
) -> dict[str, Any]:
    """Fault-tolerant single-repo miner. Returns summary dict with list of verified tasks."""
    t0 = time.monotonic()
    summary: dict[str, Any] = {
        "slug": cand.slug,
        "language": cand.language,
        "tasks": [],
        "status": "ok",
        "error": None,
        "commits_scanned": 0,
        "commits_tried": 0,
    }
    try:
        repo_dir, prov = clone_oss_repo_local(cand.slug, depth=250, timeout_s=90, out_dir=out_dir)

        # Quick pre-checks on HEAD before scanning commits
        if cand.language == "rust" and _rust_has_external_deps(repo_dir, cand.test_hint):
            summary["status"] = "skipped_rust_external_deps"
            return summary

        head_files, head_bytes = _count_tree_scale(repo_dir)
        if head_files < 30 or head_bytes < 150 * 1024:
            summary["status"] = f"skipped_too_small({head_files}f,{head_bytes // 1024}KB)"
            return summary

        bug_hit = dir_has_bug_comment(repo_dir)
        if bug_hit:
            summary["status"] = f"skipped_upstream_bug_comment({bug_hit})"
            return summary

        # For Go, quickly check if go.mod has external deps (we still allow trying if vendor/ exists or stdlib-only subpkg)
        go_has_ext = (cand.language == "go") and _go_has_unvendored_external_deps(repo_dir)

        commits = _scan_candidate_commits(cand, repo_dir, max_scan=240)
        summary["commits_scanned"] = len(commits)
        if not commits:
            summary["status"] = "no_candidate_commits"
            return summary

        used_file_sets: list[set[str]] = []
        infra_failures = 0
        eff_max_try = 4 if cand.language in ("c", "cpp") else min(max_commits_to_try, 8)

        for cm in commits:
            if len(summary["tasks"]) >= cand.max_tasks:
                break
            if summary["commits_tried"] >= eff_max_try:
                break
            if infra_failures >= 2 or (go_has_ext and infra_failures >= 1):
                # Repo clearly needs unavailable external deps
                summary["status"] = "stopped_infra_deps"
                break

            sf_set = set(cm["src_files"])
            # Avoid duplicate fixes touching the exact same single file unless repo only has 1 task so far
            if sf_set in used_file_sets and len(sf_set) == 1 and len(summary["tasks"]) >= 1:
                continue

            summary["commits_tried"] += 1
            fix_sha = cm["fix_sha"]
            parent_sha = cm["parent_sha"]
            src_files = cm["src_files"]
            test_files = cm["test_files"]
            subject = cm["subject"]

            # Verify UTF-8 text & reasonable sizes for src_files before exporting
            old_src_map: dict[str, str] = {}
            new_src_map: dict[str, str] = {}
            bad_src = False
            for sf in src_files:
                try:
                    raw_old = _git_show_bytes(repo_dir, parent_sha, sf)
                    raw_new = _git_show_bytes(repo_dir, fix_sha, sf)
                    if len(raw_old) > 250_000 or len(raw_new) > 250_000 or b"\x00" in raw_old[:4096]:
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

            with make_local_tempdir("t1a_", out_dir=out_dir) as td:
                ws = Path(td) / "repo"
                ws.mkdir()
                _export_git_tree(repo_dir, parent_sha, ws)
                _trim_huge_non_source_blobs(ws, set(src_files) | set(test_files))

                # Overlay ONLY the real upstream regression test files from fix_sha
                try:
                    for tf in test_files:
                        raw_t = _git_show_bytes(repo_dir, fix_sha, tf)
                        tp = ws / tf
                        tp.parent.mkdir(parents=True, exist_ok=True)
                        tp.write_bytes(raw_t)
                except Exception:
                    continue

                # Verify scale & 0 BUG comments on exact workspace
                fcount, tbytes = _count_tree_scale(ws)
                if fcount < 30 or tbytes < 150 * 1024:
                    continue
                if dir_has_bug_comment(ws) is not None:
                    continue

                cmd_cands = _candidate_test_commands(cand, repo_dir, ws, parent_sha, fix_sha, src_files, test_files)
                if not cmd_cands:
                    continue

                verified_cmd: tuple[str, float, dict[str, Any], dict[str, Any]] | None = None
                for test_cmd, timeout_s in cmd_cands:
                    # 1. Run on PARENT (+ child regression tests) -> MUST FAIL!
                    parent_res = _run_in_bwrap(ws, cand.language, test_cmd, timeout_s)
                    if parent_res.get("passed"):
                        continue
                    if _is_infra_failure(parent_res):
                        infra_failures += 1
                        if go_has_ext and infra_failures >= 2:
                            break
                        continue

                    # 2. Apply real upstream FIX source files -> MUST PASS!
                    for sf in src_files:
                        (ws / sf).write_text(new_src_map[sf], encoding="utf-8")
                    child_res = _run_in_bwrap(ws, cand.language, test_cmd, timeout_s)

                    # Restore parent source files immediately so workspace stays clean for packing or next cmd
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
                task_id = f"fr2-t1a-{cand.language}-{_slug_id(cand.slug)}-{short_sha}"

                # Build teacher plans before packing (ensures clean diff reconstruction!)
                try:
                    gold_plan, neg_plan = _build_teacher_plans(
                        cand.slug, src_files, test_files, test_cmd, subject, old_src_map, new_src_map,
                    )
                except Exception:
                    continue

                # Also double-check BUG comment absence in child source files
                if any(BUG_COMMENT_RE.search(txt) for txt in new_src_map.values()):
                    continue

                tar_rel, tar_sha, packed_files, packed_bytes = pack_dir_to_workspace_tar_gz(
                    task_id, ws, out_dir=out_dir,
                )
                if packed_files < 30 or packed_bytes < 150 * 1024:
                    continue

                task_prov = {
                    **prov,
                    "revision": fix_sha,
                    "parent_revision": parent_sha,
                    "commit_subject": subject,
                }
                prompt = (
                    f"You are debugging a real upstream regression in `{cand.slug}` ({prov['license']}, {cand.build_system}, "
                    f"{packed_files} files, {packed_bytes / 1024:.0f} KB).\n"
                    f"Issue summary: {subject}\n"
                    f"Upstream test command: `{test_cmd}`\n"
                    "Instructions:\n"
                    "- Do NOT modify any test files or testdata.\n"
                    "- Explore the repository with `repo.atlas`, `repo.list`, `repo.search`, and parallel-batched `repo.read`.\n"
                    "- Reproduce the real upstream test failure with `repo.run_test`, fix the root cause in the source files "
                    "(using zero-escape `<write_file path=\"...\">...</write_file>` or `repo.edit`), verify `repo.run_test` passes, "
                    "and submit a concise final explanation (NO `<tool_call>`)."
                )
                row: dict[str, Any] = {
                    "id": task_id,
                    "schema": "lm-exe-large-repo/v1",
                    "split": "pending",  # Assigned repo-disjointly after sweep
                    "track": TRACK,
                    "subtrack": SUBTRACK,
                    "operator": "large_repo_repair",
                    "engine_family": f"large_repo_{cand.language}",
                    "lineage": "frontier_realism_v2_scale",
                    "env_type": "LargeRepoExecLoopEnv",
                    "language": cand.language,
                    "source_language": cand.language,
                    "build_system": cand.build_system,
                    "file_count": packed_files,
                    "workspace_bytes": packed_bytes,
                    "workspace_tar_sha256": tar_sha,
                    "oss_repo": cand.slug,
                    "oss_commit": fix_sha,
                    "oss_parent_commit": parent_sha,
                    "oss_license": prov["license"],
                    "provenance": [task_prov],
                    "prompt": prompt,
                    "verifier": {
                        "kind": "large_repo_bugfix",
                        "workspace_tar_gz": tar_rel,
                        "test_cmd": test_cmd,
                        "isolate_test_commands": True,
                        "timeout_s": timeout_s,
                        "forbid_test_edits": True,
                        "allowed_edit_paths": list(src_files),
                        "forbidden_edit_paths": list(test_files),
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
                        "src_files": src_files,
                        "test_files": test_files,
                        "changed_lines": cm["changed_lines"],
                    },
                }
                append_jsonl_checkpoint(checkpoint_path, rec)
                summary["tasks"].append(task_id)
                used_file_sets.append(sf_set)

    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = str(exc)[:300]
    finally:
        summary["elapsed_s"] = round(time.monotonic() - t0, 2)
    return summary


def mine_track1a_parallel(
    candidates: list[RepoCandidate],
    *,
    out_dir: Path = OUT_DIR,
    target_tasks: int = 105,
    max_workers: int = 8,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Mine Track 1A tasks across `candidates` in parallel with incremental JSONL checkpointing."""
    _, _, ckpts_dir = ensure_work_dirs(out_dir)
    ckpt_path = ckpts_dir / "track1a_mined.jsonl"
    done_log_path = ckpts_dir / "track1a_repo_log.jsonl"

    existing_records = load_jsonl_checkpoint(ckpt_path) if resume else []
    done_repos: set[str] = set()
    if resume:
        for rec in load_jsonl_checkpoint(done_log_path):
            if rec.get("slug"):
                done_repos.add(str(rec["slug"]))
        for rec in existing_records:
            slug = (rec.get("row") or {}).get("oss_repo")
            if slug:
                done_repos.add(str(slug))

    # Deduplicate existing records by task id and ensure workspace tar exists
    valid_existing: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in existing_records:
        row = rec.get("row") or {}
        tid = row.get("id")
        wtar = (row.get("verifier") or {}).get("workspace_tar_gz")
        if tid and tid not in seen_ids and wtar and (REPO_ROOT / wtar).is_file():
            seen_ids.add(tid)
            valid_existing.append(rec)

    print(
        f"[Track 1A] Resumed {len(valid_existing)} verified tasks from {len({r['row']['oss_repo'] for r in valid_existing})} repos; "
        f"{len(done_repos)} repos already scanned.",
        flush=True,
    )
    if len(valid_existing) >= target_tasks:
        return valid_existing

    todo = [c for c in candidates if c.slug not in done_repos]
    print(f"[Track 1A] Sweeping up to {len(todo)} fresh OSS repos with {max_workers} parallel workers (target={target_tasks} tasks)...", flush=True)

    # Interleave languages so every batch covers Go, Python, JS, C/C++, Rust evenly!
    by_lang: dict[str, list[RepoCandidate]] = {}
    for c in todo:
        by_lang.setdefault(c.language, []).append(c)
    ordered_todo: list[RepoCandidate] = []
    langs = list(by_lang.keys())
    while any(by_lang.values()):
        for lg in langs:
            if by_lang[lg]:
                ordered_todo.append(by_lang[lg].pop(0))

    total_found = len(valid_existing)
    todo_iter = iter(ordered_todo)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        in_flight: dict[Any, RepoCandidate] = {}

        def _top_up() -> None:
            while len(in_flight) < max_workers and total_found < target_tasks:
                try:
                    c = next(todo_iter)
                except StopIteration:
                    break
                in_flight[pool.submit(mine_single_repo, c, out_dir=out_dir, checkpoint_path=ckpt_path)] = c

        _top_up()
        while in_flight:
            done_set, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
            for fut in done_set:
                cand = in_flight.pop(fut)
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"slug": cand.slug, "language": cand.language, "tasks": [], "status": "crash", "error": str(exc)[:200]}
                append_jsonl_checkpoint(done_log_path, res)
                nt = len(res.get("tasks") or [])
                total_found += nt
                tag = f"+{nt}" if nt else res.get("status", "0")
                print(
                    f"      [T1A {cand.language:10s}] {cand.slug:38s} -> {tag:30s} "
                    f"(total={total_found}/{target_tasks}, {res.get('elapsed_s', 0):.1f}s)",
                    flush=True,
                )
            if total_found < target_tasks:
                _top_up()

    # Reload cleanly deduplicated checkpoint
    final_records: list[dict[str, Any]] = []
    seen_ids.clear()
    for rec in load_jsonl_checkpoint(ckpt_path):
        row = rec.get("row") or {}
        tid = row.get("id")
        wtar = (row.get("verifier") or {}).get("workspace_tar_gz")
        if tid and tid not in seen_ids and wtar and (REPO_ROOT / wtar).is_file():
            seen_ids.add(tid)
            final_records.append(rec)
    return final_records
