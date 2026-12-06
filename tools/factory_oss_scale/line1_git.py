"""Assembly Line 1 — Automated Upstream `git` Bug-Fix Factory (`LargeRepoExecLoopEnv`).

Programmatically sweeps permissive Go, Python, JS/TS, C/C++, and Rust repositories,
mines real upstream bug-fix commits (1-10 non-test source files + >=1 test file),
packages `parent_sha` + upstream `child_sha` regression tests into compact `.tar.gz`,
and proves LIVE inside Bubblewrap (`isolate_test_commands=True`) that:
  - `parent_sha` FAILS the real upstream test suite (negative control REJECT)
  - applying real upstream `child_sha` fix PASSES the real upstream test suite (gold PASS, loops=0)
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from typing import Any

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv

from .common import (
    REPO_ROOT,
    clone_oss_repo,
    compute_minimal_replace_ops,
    dir_has_bug_comments,
    pack_directory_to_tar_gz,
    run_env_episode,
)

BUGFIX_SUBJECT_RE = re.compile(
    r"\b(fix|bug|edge|error|err|handle|correct|panic|nil|null|crash|race|parse|escape|wrong|invalid|empty|"
    r"issue|prevent|avoid|regression|check|guard|overflow|underflow|bound|trim|strip|encode|decode|quote|"
    r"utf|unicode|path|split|join|sort|match|filter|resolve|fallback|default|preserve|missing|broken|fail)\b",
    re.IGNORECASE,
)

LANG_EXTS: dict[str, tuple[str, ...]] = {
    "go": (".go",),
    "python": (".py",),
    "javascript": (".js", ".mjs", ".cjs"),
    "c": (".c", ".h"),
    "cpp": (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".h"),
    "rust": (".rs",),
}


def _is_test_file(lang: str, rel_path: str) -> bool:
    p = rel_path.lower()
    name = Path(p).name
    parts = Path(p).parts
    if lang == "go":
        return name.endswith("_test.go")
    if lang == "python":
        return (
            name.startswith("test_")
            or name.endswith("_test.py")
            or name == "tests.py"
            or any(seg in ("test", "tests", "testing") for seg in parts[:-1])
        )
    if lang == "javascript":
        return (
            name.endswith((".test.js", ".test.mjs", ".test.cjs", ".spec.js", ".spec.mjs", ".spec.cjs"))
            or name.startswith("test")
            or any(seg in ("test", "tests", "__tests__") for seg in parts[:-1])
        )
    if lang in ("c", "cpp"):
        return (
            "test" in name
            or any(seg in ("test", "tests", "t") for seg in parts[:-1])
        )
    if lang == "rust":
        return "test" in name or any(seg in ("tests",) for seg in parts[:-1])
    return False


def _is_source_file(lang: str, rel_path: str) -> bool:
    exts = LANG_EXTS.get(lang, ())
    if not rel_path.lower().endswith(exts):
        return False
    parts = [s.lower() for s in Path(rel_path).parts]
    if any(seg in ("vendor", "node_modules", "third_party", "testdata", "examples", "example", "bench", "benchmarks", "docs", "scripts") for seg in parts):
        return False
    return not _is_test_file(lang, rel_path)


def _detect_repo_lang_and_build(repo_dir: Path, hint_lang: str) -> tuple[str, str] | None:
    """Detect offline-testable language & build system quickly before scanning commits."""
    if (repo_dir / "go.mod").is_file():
        gomod = (repo_dir / "go.mod").read_text(encoding="utf-8", errors="replace")
        has_vendor = (repo_dir / "vendor").is_dir()
        req_lines = [
            ln.strip() for ln in gomod.splitlines()
            if ln.strip() and not ln.strip().startswith("//")
            and ("github.com/" in ln or "golang.org/" in ln or "gopkg.in/" in ln or "google.golang.org/" in ln)
            and not ln.strip().startswith("module ")
        ]
        if has_vendor or len(req_lines) == 0:
            return "go", "go.mod"
        if len(req_lines) <= 10:
            return "go", "go.mod_vendor"
        return None  # Too many external deps for compact offline tarball
    elif list(repo_dir.glob("*_test.go")):
        # Older pure-Go stdlib repo without go.mod
        has_ext = False
        for gf in list(repo_dir.glob("*.go"))[:10]:
            txt = gf.read_text(encoding="utf-8", errors="replace")
            if re.search(r'"[a-zA-Z0-9_-]+\.[a-zA-Z0-9_.-]+/', txt):
                has_ext = True
                break
        if not has_ext:
            return "go", "go_stdlib"

    if (repo_dir / "Cargo.toml").is_file():
        cargo = (repo_dir / "Cargo.toml").read_text(encoding="utf-8", errors="replace")
        # Allow zero-dependency Rust crates (no external deps in [dependencies] / [dev-dependencies])
        if "[workspace]" not in cargo:
            # Check sections
            dep_block = False
            has_ext_dep = False
            for ln in cargo.splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("["):
                    dep_block = s in ("[dependencies]", "[dev-dependencies]", "[build-dependencies]") or ".dependencies]" in s
                    continue
                if dep_block and "=" in s:
                    has_ext_dep = True
                    break
            if not has_ext_dep:
                return "rust", "Cargo.toml"

    # Python pure-python package
    if hint_lang == "python" or (repo_dir / "pyproject.toml").is_file() or (repo_dir / "setup.py").is_file() or (repo_dir / "pytest.ini").is_file():
        py_files = list(repo_dir.rglob("*.py"))
        has_tests = any(_is_test_file("python", str(p.relative_to(repo_dir))) for p in py_files[:400])
        has_c_ext = any(repo_dir.rglob("*.pyx"))
        if has_tests and not has_c_ext:
            bs = "pyproject.toml" if (repo_dir / "pyproject.toml").is_file() else ("setup.py" if (repo_dir / "setup.py").is_file() else "pytest")
            return "python", bs

    # JavaScript (Node built-in test runner / zero-dep scripts)
    if (repo_dir / "package.json").is_file() or hint_lang == "javascript":
        pkg_path = repo_dir / "package.json"
        if pkg_path.is_file():
            txt = pkg_path.read_text(encoding="utf-8", errors="replace")
            # Zero-dep or node:test repos work offline inside Bubblewrap
            if '"dependencies": {}' in txt or '"dependencies"' not in txt:
                js_tests = [
                    p for p in repo_dir.rglob("*.js")
                    if "node_modules" not in p.parts and _is_test_file("javascript", str(p.relative_to(repo_dir)))
                ] + [
                    p for p in repo_dir.rglob("*.mjs")
                    if "node_modules" not in p.parts and _is_test_file("javascript", str(p.relative_to(repo_dir)))
                ]
                if js_tests:
                    return "javascript", "node"

    # C / C++
    if (repo_dir / "Makefile").is_file() or (repo_dir / "CMakeLists.txt").is_file():
        c_files = list(repo_dir.rglob("*.c"))
        cpp_files = list(repo_dir.rglob("*.cpp")) + list(repo_dir.rglob("*.cc"))
        if c_files or cpp_files:
            lang = "cpp" if len(cpp_files) > len(c_files) else "c"
            if (repo_dir / "Makefile").is_file():
                mk = (repo_dir / "Makefile").read_text(encoding="utf-8", errors="replace")
                if re.search(r"(?m)^(test|check)\s*:", mk):
                    return lang, "Makefile"
            if (repo_dir / "CMakeLists.txt").is_file():
                cm = (repo_dir / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
                if "enable_testing" in cm.lower() or "add_test" in cm.lower():
                    return lang, "CMake"
    return None


def _git_show_bytes(repo_dir: Path, rev: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", f"{rev}:{rel_path}"],
        timeout=15,
    )


def _export_git_tree(repo_dir: Path, rev: str, dst: Path) -> None:
    proc = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", "--format=tar", rev],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        tf.extractall(dst, filter="data")
    rc = proc.wait(timeout=30)
    if rc != 0:
        raise RuntimeError(f"git archive failed for {rev}")


def _mine_candidate_commits(repo_dir: Path, lang: str, max_scan: int = 75) -> list[dict[str, Any]]:
    """Mine real upstream commits touching 1-10 source files + >=1 test file."""
    log_out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "log", f"-n{max_scan}", "--no-merges", "--format=%H\t%P\t%s"],
        text=True,
        errors="replace",
        timeout=20,
    )
    candidates: list[dict[str, Any]] = []
    for line in log_out.splitlines():
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        sha, parents_str, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
        parents = parents_str.split()
        if len(parents) != 1:
            continue
        parent_sha = parents[0]

        try:
            ns = subprocess.check_output(
                ["git", "-C", str(repo_dir), "diff-tree", "--no-commit-id", "--name-status", "-r", parent_sha, sha],
                text=True,
                errors="replace",
                timeout=10,
            )
            numstat = subprocess.check_output(
                ["git", "-C", str(repo_dir), "diff-tree", "--no-commit-id", "--numstat", "-r", parent_sha, sha],
                text=True,
                errors="replace",
                timeout=10,
            )
        except Exception:
            continue

        src_files: list[str] = []
        test_files: list[str] = []
        bad = False
        for row in ns.splitlines():
            cols = row.split("\t")
            if len(cols) < 2:
                continue
            status, fpath = cols[0].strip(), cols[-1].strip()
            if status.startswith(("R", "C")):
                bad = True
                break
            if _is_test_file(lang, fpath):
                if status in ("M", "A"):
                    test_files.append(fpath)
                else:
                    bad = True
                    break
            elif _is_source_file(lang, fpath):
                if status == "M":
                    src_files.append(fpath)
                else:
                    bad = True
                    break
            else:
                # Ignore doc/changelog/config noise only if small; skip build-system changes
                if Path(fpath).name in ("go.mod", "go.sum", "Cargo.toml", "package.json", "pyproject.toml", "setup.py", "Makefile", "CMakeLists.txt"):
                    bad = True
                    break
        if bad or not (1 <= len(src_files) <= 10) or not (1 <= len(test_files) <= 6):
            continue

        changed_lines = 0
        for row in numstat.splitlines():
            cols = row.split("\t")
            if len(cols) >= 3 and cols[0].isdigit() and cols[1].isdigit():
                changed_lines += int(cols[0]) + int(cols[1])
        if changed_lines < 2 or changed_lines > 380:
            continue

        is_bugfix_msg = bool(BUGFIX_SUBJECT_RE.search(subject))
        candidates.append({
            "child_sha": sha,
            "parent_sha": parent_sha,
            "subject": subject,
            "src_files": sorted(src_files),
            "test_files": sorted(test_files),
            "changed_lines": changed_lines,
            "priority": (0 if is_bugfix_msg else 1, len(src_files), changed_lines),
        })

    candidates.sort(key=lambda c: c["priority"])
    return candidates


def _build_test_cmd(lang: str, build_system: str, ws: Path, test_files: list[str]) -> str | None:
    if lang == "go":
        pkg_dirs = sorted({
            "." if str(Path(tf).parent) in (".", "") else "./" + Path(tf).parent.as_posix()
            for tf in test_files
        })
        vendor_flag = " -mod=vendor" if (ws / "vendor").is_dir() else ""
        prefix = "GO111MODULE=off " if build_system == "go_stdlib" else ""
        return f"{prefix}go test{vendor_flag} -count=1 " + " ".join(shlex.quote(d) for d in pkg_dirs)

    if lang == "python":
        tf_args = " ".join(shlex.quote(tf) for tf in test_files)
        extra_pp = ".:src" if (ws / "src").is_dir() else "."
        return f"PYTHONPATH={extra_pp} /usr/bin/pytest -q --tb=short {tf_args}"

    if lang == "javascript":
        # Check if any test file uses node:test
        uses_node_test = False
        for tf in test_files:
            p = ws / tf
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="replace")[:4000]
                if "node:test" in txt or "from 'node:test'" in txt or 'from "node:test"' in txt:
                    uses_node_test = True
                    break
                if any(fw in txt for fw in ("require('tape')", "require('mocha')", "require('ava')", "from 'vitest'", "from 'jest'", "describe(")):
                    return None
        tf_args = " ".join(shlex.quote(tf) for tf in test_files)
        return f"node --test {tf_args}" if uses_node_test else f"node {shlex.quote(test_files[0])}"

    if lang in ("c", "cpp"):
        if build_system == "Makefile":
            mk = (ws / "Makefile").read_text(encoding="utf-8", errors="replace")
            if re.search(r"(?m)^test\s*:", mk):
                return "make test"
            if re.search(r"(?m)^check\s*:", mk):
                return "make check"
        if build_system == "CMake":
            return "cmake -S . -B _build -DCMAKE_BUILD_TYPE=Release && cmake --build _build -j2 && ctest --test-dir _build --output-on-failure"
        return None

    if lang == "rust":
        return "cargo test --offline"

    return None


def _prepare_go_vendor_if_needed(ws: Path, build_system: str) -> None:
    if build_system != "go.mod_vendor" or (ws / "vendor").is_dir():
        return
    env = {
        **os.environ,
        "CGO_ENABLED": "0",
        "GOTOOLCHAIN": "local",
        "OMP_NUM_THREADS": "1",
    }
    proc = subprocess.run(
        ["go", "mod", "vendor"],
        cwd=ws, env=env, capture_output=True, text=True, timeout=25,
    )
    if proc.returncode != 0 or not (ws / "vendor").is_dir():
        raise RuntimeError(f"go_mod_vendor_failed:{proc.stderr[-200:]}")
    # Keep tarballs compact: reject if vendor/ > 2.5 MB
    v_bytes = sum(p.stat().st_size for p in (ws / "vendor").rglob("*") if p.is_file() and not p.is_symlink())
    if v_bytes > 2_500_000:
        raise RuntimeError(f"vendor_too_large:{v_bytes}")


def process_repo_git_bugfix(
    candidate: dict[str, Any],
    *,
    out_dir: Path,
    max_commits_per_repo: int = 6,
    max_try_commits: int = 16,
    timeout_s: float = 25.0,
    repo_budget_s: float = 95.0,
) -> dict[str, Any]:
    """Process one real-OSS repo in an isolated temp dir and return all verified git bugfix tasks."""
    t_start = time.monotonic()
    slug = candidate["slug"]
    norm_url = candidate["norm_url"]
    hint_lang = candidate.get("language", "")
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="fos_git_") as td:
        repo_dir = Path(td) / "repo"
        try:
            repo_dir, prov = clone_oss_repo(slug, repo_dir, depth=200, timeout_s=45)
        except Exception as exc:
            return {"norm_url": norm_url, "slug": slug, "status": "clone_or_license_skip", "error": str(exc), "tasks": []}

        # Quick repo-level BUG comment check at HEAD before wasting time on commits
        if dir_has_bug_comments(repo_dir):
            return {"norm_url": norm_url, "slug": slug, "status": "bug_comment_skip", "error": "repo_contains_bug_comment", "tasks": []}

        detected = _detect_repo_lang_and_build(repo_dir, hint_lang)
        if not detected:
            return {"norm_url": norm_url, "slug": slug, "status": "not_offline_testable", "error": "unsupported_or_external_deps", "tasks": []}
        lang, build_system = detected

        commits = _mine_candidate_commits(repo_dir, lang, max_scan=200)
        if not commits:
            return {"norm_url": norm_url, "slug": slug, "status": "no_candidate_commits", "error": "0_matching_commits", "tasks": []}

        tried = 0
        for cm in commits:
            if len(results) >= max_commits_per_repo or tried >= max_try_commits:
                break
            if time.monotonic() - t_start > repo_budget_s:
                break
            tried += 1
            child_sha = cm["child_sha"]
            parent_sha = cm["parent_sha"]
            src_files = cm["src_files"]
            test_files = cm["test_files"]
            subject = cm["subject"]

            safe_slug = re.sub(r"[^a-z0-9_]+", "_", slug.lower()).strip("_")[:48]
            task_id = f"fos1_git_{lang}_{safe_slug}_{child_sha[:10]}"
            tar_rel: str | None = None

            try:
                # Validate UTF-8 and compact size of modified source files
                parent_src: dict[str, str] = {}
                child_src: dict[str, str] = {}
                for sf in src_files:
                    p_raw = _git_show_bytes(repo_dir, parent_sha, sf)
                    c_raw = _git_show_bytes(repo_dir, child_sha, sf)
                    if len(c_raw) > 220_000 or len(p_raw) > 220_000:
                        raise RuntimeError("source_file_too_large")
                    parent_src[sf] = p_raw.decode("utf-8")
                    child_src[sf] = c_raw.decode("utf-8")

                with tempfile.TemporaryDirectory(prefix="fos_ws_") as wtd:
                    ws = Path(wtd) / "ws"
                    ws.mkdir()
                    _export_git_tree(repo_dir, parent_sha, ws)
                    for tf in test_files:
                        t_raw = _git_show_bytes(repo_dir, child_sha, tf)
                        tp = ws / tf
                        tp.parent.mkdir(parents=True, exist_ok=True)
                        tp.write_bytes(t_raw)

                    _prepare_go_vendor_if_needed(ws, build_system)
                    test_cmd = _build_test_cmd(lang, build_system, ws, test_files)
                    if not test_cmd:
                        raise RuntimeError("no_offline_test_cmd")

                    tar_rel, tar_sha, file_count, total_bytes = pack_directory_to_tar_gz(
                        task_id, ws, out_dir=out_dir, max_total_bytes=6 * 1024 * 1024,
                    )

                if file_count < 2:
                    raise RuntimeError("too_few_files")

                clean_subject = re.sub(r"\s+", " ", subject).strip()[:220]
                prompt = (
                    f"You are fixing a real upstream regression in `{slug}` ({prov['license']}, {build_system}, "
                    f"{file_count} files, {total_bytes / 1024:.0f} KB).\n"
                    f"Upstream issue/commit context: {clean_subject}\n"
                    f"Upstream test command: `{test_cmd}`\n"
                    "Instructions:\n"
                    "- Do NOT modify any test files or testdata.\n"
                    "- Explore the repository with `repo.atlas`, `repo.list`, `repo.search`, and parallel-batched `repo.read`.\n"
                    "- Reproduce the real upstream test failure with `repo.run_test`, fix the root cause in the source files "
                    "(using zero-escape `<write_file path=\"...\">...</write_file>` or `repo.edit`), verify `repo.run_test` passes, "
                    "and submit a concise final summary (NO `<tool_call>`)."
                )

                task_prov = {
                    **prov,
                    "revision": child_sha,
                    "parent_revision": parent_sha,
                    "commit_subject": clean_subject,
                }
                row: dict[str, Any] = {
                    "id": task_id,
                    "schema": "lm-exe-large-repo/v1",
                    "assembly_line": "git",
                    "track": "factory_git_bugfix",
                    "subtrack": f"git_bugfix_{lang}",
                    "operator": "large_repo_repair",
                    "engine_family": f"large_repo_{lang}",
                    "lineage": "factory_oss_scale_v1",
                    "env_type": "LargeRepoExecLoopEnv",
                    "language": lang,
                    "source_language": lang,
                    "build_system": build_system,
                    "file_count": file_count,
                    "workspace_bytes": total_bytes,
                    "workspace_tar_sha256": tar_sha,
                    "oss_repo": prov["slug"],
                    "oss_commit": child_sha,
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

                # 1. Negative control FIRST (fast fail if parent doesn't fail the test suite!)
                neg_plan = [
                    {
                        "thinking": "Negative control: submit unmodified parent checkout without applying any fix.",
                        "submit": "Unmodified parent checkout (negative control).",
                    }
                ]
                nr = run_env_episode(LargeRepoExecLoopEnv, row, neg_plan, expect_pass=False, max_turns=6)

                # 2. Gold teacher plan: atlas -> run_test (FAIL) -> batched read -> edits -> run_test (PASS) -> submit
                read_reqs: list[dict[str, Any]] = []
                for sf in src_files[:6]:
                    read_reqs.append({"path": sf, "mode": "outline"})
                for tf in test_files[:2]:
                    read_reqs.append({"path": tf, "start_line": 1, "end_line": 100})

                gold_plan: list[dict[str, Any]] = [
                    {
                        "thinking": f"Inspect `{slug}` structure and run the upstream test command to reproduce the failing test.",
                        "tool": "repo.atlas",
                        "args": {},
                    },
                    {
                        "thinking": "Run the real upstream test suite on the parent checkout to observe the exact failure.",
                        "tool": "repo.run_test",
                        "args": {},
                        "allow_fail": True,
                    },
                    {
                        "thinking": "Parallel-read outlines of the candidate source files and the failing regression test.",
                        "tool": "repo.read",
                        "args": {"requests": read_reqs[:12]},
                    },
                ]

                small_writes: dict[str, str] = {}
                for sf in src_files:
                    if len(child_src[sf]) <= 5500:
                        small_writes[sf] = child_src[sf]
                    else:
                        ops = compute_minimal_replace_ops(sf, parent_src[sf], child_src[sf])
                        if len(ops) == 1 and "content" in ops[0]:
                            gold_plan.append({
                                "thinking": f"Update `{sf}` with the root-cause fix for: {clean_subject}",
                                "write_files": {sf: child_src[sf]},
                            })
                        else:
                            gold_plan.append({
                                "thinking": f"Apply surgical hunks in `{sf}` to resolve: {clean_subject}",
                                "tool": "repo.edit",
                                "args": {"edits": ops[:16]},
                            })
                if small_writes:
                    # Batch compact file writes cleanly via zero-escape <write_file>
                    items = list(small_writes.items())
                    for i in range(0, len(items), 3):
                        chunk = dict(items[i:i + 3])
                        gold_plan.append({
                            "thinking": f"Write the root-cause fix to {', '.join(chunk.keys())} addressing: {clean_subject}",
                            "write_files": chunk,
                        })

                gold_plan.extend([
                    {
                        "thinking": "Re-run the real upstream test suite inside Bubblewrap to confirm all tests pass.",
                        "tool": "repo.run_test",
                        "args": {},
                    },
                    {
                        "thinking": "All upstream tests pass cleanly inside Bubblewrap. Submit concise final summary.",
                        "submit": f"Fixed the upstream issue in `{slug}` ({', '.join(src_files)}): {clean_subject}. Verified `{test_cmd}` passes.",
                    },
                ])

                gr = run_env_episode(LargeRepoExecLoopEnv, row, gold_plan, expect_pass=True, max_turns=25)

                pos_receipt = {
                    "passed": True,
                    "score": gr["score"],
                    "loops": gr["loops"],
                    "telemetry": gr["telemetry"],
                    "oss_repo": prov["slug"],
                    "oss_commit": child_sha,
                    "oss_parent_commit": parent_sha,
                    "oss_license": prov["license"],
                }
                neg_receipt = {
                    "passed": False,
                    "score": nr["score"],
                    "reason": nr["reason"],
                }
                results.append({
                    "line": "git",
                    "row": row,
                    "pos_receipt": pos_receipt,
                    "neg_receipt": neg_receipt,
                    "teacher_segments": gr["segments"] if gr["loops"] == 0 else None,
                })
            except Exception as exc:
                errors.append(f"{child_sha[:8]}:{exc}")
                # Remove orphan workspace tarball on failed attempt
                if tar_rel:
                    (REPO_ROOT / tar_rel).unlink(missing_ok=True)
                continue

    status = "ok" if results else "no_verified_commits"
    return {
        "norm_url": norm_url,
        "slug": slug,
        "status": status,
        "error": "; ".join(errors[:3]) if not results else "",
        "tasks": results,
    }
