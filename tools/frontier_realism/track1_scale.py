"""Track 1: True Scale (`scale_large_repo_and_data`, 10 train + 3 dev = 13 tasks).

Sub-track 1A (`large_repo_git_bugfix`, 6 train + 2 dev = 8 tasks):
  Real multi-file upstream git bug-fix commits on large permissive OSS repositories
  (50-700+ files, 200 KB-15 MB source, real build systems: go.mod, CMake, pyproject.toml),
  packaged as deterministic `workspace_tar_gz` for `LargeRepoExecLoopEnv` (Bubblewrap).
  ZERO synthetic bug injection, ZERO `// BUG:` comments: every task proves `parent`
  genuinely FAILS the real upstream test suite and `child` genuinely PASSES it!

Sub-track 1B (`out_of_core_big_data`, 4 train + 1 dev = 5 tasks):
  Mandatory out-of-core real-OSS data artifacts (2 MB-10 MB under `src://data/`),
  exceeding 64K context by 10x-40x, forcing `artifact.inspect`, batched cursor-based
  `artifact.slice`, `scratch://`, `scratch.mem`, and `context.handover` in `StreamingScratchEnv`.
"""
from __future__ import annotations

import base64
import csv
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tarfile
import tempfile
from typing import Any

from .common import (
    CACHE_DIR,
    OUT_DIR,
    REPO_ROOT,
    ensure_oss_repo,
    find_license_text,
    observe_cli_case,
    pack_directory_to_tar_gz,
    sha256_bytes,
    write_workspace_tar_gz,
)

TRACK = "scale_large_repo_and_data"


# ===========================================================================
# Sub-track 1A: Real Upstream Multi-File Git Bug-Fix Commits (Large Repos)
# ===========================================================================


def _git_show_bytes(repo_dir: Path, rev: str, rel_path: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo_dir), "show", f"{rev}:{rel_path}"])


def _git_commit_meta(repo_dir: Path, rev: str) -> tuple[str, str, str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", "-s", "--format=%H\n%P\n%s", rev],
        text=True,
    )
    lines = out.splitlines()
    sha = lines[0].strip()
    parent = lines[1].strip().split()[0]
    subject = lines[2].strip() if len(lines) > 2 else ""
    return sha, parent, subject


def _export_git_tree(repo_dir: Path, rev: str, dst: Path) -> None:
    """Cleanly export a git tree at `rev` into `dst` without .git metadata."""
    proc = subprocess.Popen(
        ["git", "-C", str(repo_dir), "archive", "--format=tar", rev],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        tf.extractall(dst, filter="data")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"git archive failed for {repo_dir}@{rev}")


def _build_git_bugfix_task(
    *,
    task_id: str,
    split: str,
    slug: str,
    language: str,
    build_system: str,
    child_rev: str,
    src_files: list[str],
    test_files: list[str],
    test_cmd: str,
    symptom_summary: str,
    out_dir: Path,
    fetch_tag: str | None = None,
    trim_large_globs: tuple[str, ...] = (),
    timeout_s: float = 45.0,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_dir, prov = ensure_oss_repo(slug, depth=80)
    if fetch_tag:
        chk = subprocess.run(["git", "-C", str(repo_dir), "cat-file", "-e", f"{child_rev}^{{commit}}"], capture_output=True)
        if chk.returncode != 0:
            subprocess.run(
                ["git", "-C", str(repo_dir), "fetch", "--quiet", "--depth", "60", "origin", "tag", fetch_tag],
                check=True,
                timeout=90,
            )
    child_sha, parent_sha, subject = _git_commit_meta(repo_dir, child_rev)
    prov = {**prov, "revision": child_sha, "parent_revision": parent_sha, "commit_subject": subject}

    # Build workspace at `parent_sha`, overlaying ONLY the real upstream regression test files from `child_sha`.
    child_src_contents: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="fr1_t1a_") as td:
        ws = Path(td) / "repo"
        ws.mkdir()
        _export_git_tree(repo_dir, parent_sha, ws)

        # Remove huge non-source benchmark blobs if requested (keeping >=50 real repo files & 200KB-5MB source)
        for pat in trim_large_globs:
            for matched in ws.glob(pat):
                if matched.is_file():
                    matched.unlink()
                elif matched.is_dir():
                    shutil.rmtree(matched, ignore_errors=True)

        # Overlay real upstream regression test files from child_sha
        for tf_rel in test_files:
            raw_t = _git_show_bytes(repo_dir, child_sha, tf_rel)
            tp = ws / tf_rel
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_bytes(raw_t)

        # Read exact upstream child source files (for the verified teacher trajectory)
        for sf_rel in src_files:
            raw_s = _git_show_bytes(repo_dir, child_sha, sf_rel)
            child_src_contents[sf_rel] = raw_s.decode("utf-8")

        tar_rel, tar_sha, file_count, total_bytes = pack_directory_to_tar_gz(task_id, ws, out_dir=out_dir)

    if file_count < 50:
        raise RuntimeError(f"{task_id}: expected >=50 files for Track 1A, got {file_count}")
    if total_bytes < 180 * 1024:
        raise RuntimeError(f"{task_id}: expected >=180 KB source for Track 1A, got {total_bytes}")

    prompt = (
        f"You are debugging a real upstream regression in `{slug}` ({prov['license']}, {build_system}, "
        f"{file_count} files, {total_bytes / 1024:.0f} KB).\n"
        f"Issue summary: {symptom_summary}\n"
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
        "split": split,
        "track": TRACK,
        "subtrack": "large_repo_git_bugfix",
        "operator": "large_repo_repair",
        "engine_family": f"large_repo_{language}",
        "lineage": "frontier_realism_v1",
        "env_type": "LargeRepoExecLoopEnv",
        "language": language,
        "source_language": language,
        "build_system": build_system,
        "file_count": file_count,
        "workspace_bytes": total_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": child_sha,
        "oss_parent_commit": parent_sha,
        "oss_license": prov["license"],
        "provenance": [prov],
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

    # Build genuine multi-turn teacher plan:
    # 1. repo.atlas + repo.list
    # 2. repo.run_test (reproduce real failure on parent commit!)
    # 3. parallel-batched repo.read on affected source & test files
    # 4. apply upstream child fix via <write_file> (in batches of <= 2 files to stay crisp)
    # 5. repo.run_test (confirm PASS on real upstream test suite!)
    # 6. final text submission
    read_reqs = [{"path": sf, "mode": "outline"} for sf in src_files[:6]]
    if test_files:
        read_reqs.append({"path": test_files[0], "start_line": 1, "end_line": 120})

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Inspect the `{slug}` repository layout and run the upstream test suite to observe the exact failing assertion on the parent checkout.",
            "tool": "repo.atlas",
            "args": {"tree": "src"} if False else {},
        },
        {
            "thinking": "Run the real upstream test suite before editing so we have exact failing diagnostics.",
            "tool": "repo.run_test",
            "args": {},
            "allow_fail": True,
        },
        {
            "thinking": "Batch-read outlines of the candidate source files and the failing regression test.",
            "tool": "repo.read",
            "args": {"requests": read_reqs[:12]},
        },
    ]

    # Split source file writes cleanly across turns: surgical replace for large files, <write_file> for compact files
    for sf in src_files:
        new_txt = child_src_contents[sf]
        old_txt = _git_show_bytes(repo_dir, parent_sha, sf).decode("utf-8")
        if len(new_txt) <= 6000:
            gold_plan.append({
                "thinking": f"Apply the root-cause fix in `{sf}` addressing: {symptom_summary}",
                "write_files": {sf: new_txt},
            })
        else:
            replace_ops = _compute_minimal_replace_ops(sf, old_txt, new_txt)
            gold_plan.append({
                "thinking": f"Apply surgical hunks in `{sf}` ({len(old_txt)} bytes) addressing: {symptom_summary}",
                "tool": "repo.edit",
                "args": {"edits": replace_ops},
            })

    gold_plan.extend([
        {
            "thinking": "Re-run the full upstream test command inside Bubblewrap to confirm the regression is resolved with zero test regressions.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "The upstream test suite passes cleanly on the fixed source files. Summarize the fix and submit.",
            "submit": f"Fixed the upstream issue in `{slug}` ({', '.join(src_files)}): {symptom_summary}. Verified `{test_cmd}` passes cleanly.",
        },
    ])

    # Negative control: unmodified parent commit -> must FAIL real upstream test suite!
    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: submit unmodified parent checkout without fixing the bug.",
            "submit": "No edits applied (negative control for parent commit failure).",
        }
    ]
    return row, gold_plan, neg_plan


def _compute_minimal_replace_ops(rel_path: str, old_text: str, new_text: str) -> list[dict[str, Any]]:
    """Convert diff between old_text and new_text into unambiguous `repo.edit` replace operations."""
    import difflib

    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    ops: list[dict[str, Any]] = []
    # Group nearby non-equal opcodes with 3 lines of context so each `old` block is unique
    groups = list(sm.get_grouped_opcodes(n=4))
    cur = old_text
    for grp in groups:
        i1 = grp[0][1]
        i2 = grp[-1][2]
        j1 = grp[0][3]
        j2 = grp[-1][4]
        # Expand context if needed to guarantee uniqueness in cur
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


# ===========================================================================
# Sub-track 1B: Mandatory Out-of-Core Big Data (1.5 MB - 12 MB in src://data/)
# ===========================================================================


def _build_t1b_streaming_task(
    *,
    task_id: str,
    split: str,
    slug: str,
    data_rel: str,
    data_bytes: bytes,
    data_kind_hint: str,
    prompt_body: str,
    gold_py: str,
    neg_py: str,
    cases_inputs: list[tuple[list[str], bytes]],
    out_dir: Path,
    extra_src_files: dict[str, bytes | str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    if len(data_bytes) < 1_000_000:
        raise RuntimeError(f"{task_id}: Track 1B data must be >= 1 MB, got {len(data_bytes)} bytes")

    ws_files: dict[str, bytes | str] = {
        "LICENSE": lic_text,
        data_rel: data_bytes,
    }
    if extra_src_files:
        ws_files.update(extra_src_files)

    tar_rel, tar_sha = write_workspace_tar_gz(task_id, ws_files, out_dir=out_dir)

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }

    # Observe authoritative outputs LIVE inside Bubblewrap using the real upstream data
    target_files = {"LICENSE": lic_text, "main.py": gold_py}
    all_cases = []
    for argv, stdin_b in cases_inputs:
        case_files = {data_rel.removeprefix("data/"): data_bytes}
        obs_case = observe_cli_case(
            target_files,
            target_contract,
            argv=argv,
            stdin_bytes=stdin_b,
            files=case_files,
            stdout_codec="json",
        )
        all_cases.append(obs_case)

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": "out_of_core_big_data",
        "operator": "out_of_core_stream_synth",
        "engine_family": "streaming_scratch_python",
        "lineage": "frontier_realism_v1",
        "env_type": "StreamingScratchEnv",
        "language": "python",
        "source_language": data_kind_hint,
        "artifact_bytes": len(data_bytes),
        "workspace_bytes": len(data_bytes) + len(lic_text.encode("utf-8")),
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt_body,
        "verifier": {
            "kind": "streaming_scratch_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
            "streaming_config": {
                "max_slice_bytes": 4096,
                "max_single_read_bytes": 4096,
                "large_artifact_threshold": 65536,
            },
            "streaming_constraints": {
                "max_case_seconds": 15.0,
            },
        },
    }

    src_uri = f"src://{data_rel}"
    sz = len(data_bytes)
    mid_off = (sz // 2) & ~0xFFF
    tail_off = max(0, (sz - 4096) & ~0xFFF)
    enc = "hex" if data_rel.endswith((".sqlite", ".db", ".tar")) else "utf8"
    sl_len = 512 if enc == "hex" else 2048

    # Genuine multi-phase out-of-core teacher trajectory:
    # inspect -> parallel-batched cursor slices -> persist schema to scratch:// + scratch.mem -> context.handover ->
    # write streaming processor via <write_file> -> repo.run_test -> submit!
    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"The artifact `{src_uri}` is {sz / 1e6:.2f} MB (far larger than context). Inspect its structure first via `artifact.inspect`.",
            "tool": "artifact.inspect",
            "args": {"path": src_uri},
        },
        {
            "thinking": "Prefetch bounded head, midpoint, and tail slices in a single parallel batch to confirm exact record boundaries, formatting, and edge cases.",
            "tool": "artifact.slice",
            "args": {
                "requests": [
                    {"path": src_uri, "offset": 0, "length": sl_len, "encoding": enc},
                    {"path": src_uri, "offset": mid_off, "length": sl_len, "encoding": enc},
                    {"path": src_uri, "offset": tail_off, "length": sl_len, "encoding": enc},
                ]
            },
        },
        {
            "thinking": "Persist discovered schema and streaming algorithm notes into `scratch://schema_notes.json` and `scratch.mem` before compacting context.",
            "write_files": {
                "scratch://schema_notes.json": json.dumps(
                    {"artifact": src_uri, "bytes": sz, "encoding": enc, "strategy": "single-pass bounded streaming"},
                    indent=2,
                )
            },
        },
        {
            "thinking": "Store compact key-value index metadata in `scratch.mem` for handover.",
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "artifact_path", "value": src_uri},
                    {"op": "set", "key": "artifact_bytes", "value": sz},
                ]
            },
        },
        {
            "thinking": "Compact context window via `context.handover` now that schema exploration is complete and persisted in `scratch://` and `scratch.mem`.",
            "tool": "context.handover",
            "args": {
                "state": f"Phase 1 complete: inspected {src_uri} ({sz} bytes) and sampled head/mid/tail chunks. Next: read scratch://schema_notes.json, implement streaming dst://main.py, test with repo.run_test, and submit."
            },
        },
        {
            "thinking": "Reload persisted schema notes from `scratch://schema_notes.json` and verify `scratch.mem` state.",
            "tool": "repo.read",
            "args": {"path": "scratch://schema_notes.json"},
        },
        {
            "thinking": "Implement the single-pass streaming processor in `dst://main.py` using zero-escape `<write_file>`.",
            "write_files": {"dst://main.py": gold_py},
        },
        {
            "thinking": "Verify `dst://main.py` against Bubblewrap public cases using `repo.run_test`.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All public streaming checks passed cleanly within time limits. Submit final response.",
            "submit": f"Implemented out-of-core streaming processor in `dst://main.py` for `{src_uri}` ({sz / 1e6:.2f} MB) and verified all public cases.",
        },
    ]

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: write broken processor returning wrong aggregates.",
            "write_files": {"dst://main.py": neg_py},
        },
        {
            "thinking": "Submit broken negative control.",
            "submit": "Negative control submission.",
        },
    ]
    return row, gold_plan, neg_plan


def _prepare_northwind_sqlite(repo_dir: Path) -> bytes:
    """Create a deterministic ~5 MB real-OSS SQLite DB directly from upstream `dist/northwind.db`."""
    src_db = repo_dir / "dist/northwind.db"
    with tempfile.TemporaryDirectory(prefix="fr1_nw_") as td:
        out_db = Path(td) / "northwind_orders.sqlite"
        shutil.copy2(src_db, out_db)
        conn = sqlite3.connect(str(out_db))
        try:
            # Keep ALL schema & dimension tables verbatim; keep first 90,000 real Order Details rows (~5 MB after VACUUM)
            conn.execute(
                'DELETE FROM "Order Details" WHERE rowid NOT IN (SELECT rowid FROM "Order Details" ORDER BY rowid LIMIT 90000)'
            )
            conn.commit()
            conn.execute("VACUUM")
            conn.commit()
        finally:
            conn.close()
        return out_db.read_bytes()


def _prepare_corpora_tar(repo_dir: Path) -> bytes:
    """Pack real upstream `dariusk/corpora/data/**/*.json` files into an uncompressed ~6 MB POSIX tar archive."""
    buf = io.BytesIO()
    data_root = repo_dir / "data"
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in sorted(data_root.rglob("*.json")):
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()
            rel = p.relative_to(data_root).as_posix()
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def build_track1_tasks(*, out_dir: Path = OUT_DIR) -> tuple[list[tuple[str, dict, Any, Any]], list[tuple[str, dict, Any, Any]]]:
    """Build Track 1 (10 train: 6 T1A + 4 T1B; 3 dev: 2 T1A + 1 T1B).

    Returns `(train_items, dev_items)` where each item is `(env_tag, row, gold_plan, neg_plan)`.
    """
    train_items: list[tuple[str, dict, Any, Any]] = []
    dev_items: list[tuple[str, dict, Any, Any]] = []

    # ---- Track 1A: 6 Train + 2 Dev Real Upstream Multi-File Git Bug-Fix Commits ----
    t1a_specs = [
        # TRAIN (6)
        dict(
            task_id="fr1-t1a-goldmark-blockquote-parser-fix",
            split="train",
            slug="yuin/goldmark",
            language="go",
            build_system="go.mod",
            fetch_tag="v1.7.8",
            child_rev="697e44ce881f",
            src_files=["parser/blockquote.go", "parser/parser.go", "text/segment.go", "util/util.go"],
            test_files=["_test/extra.txt"],
            test_cmd="go test -v -run TestExtra .",
            symptom_summary="Fix blockquote / lazy-continuation parser and segment handling (#464, #465) across parser/blockquote.go, parser/parser.go, text/segment.go, and util/util.go.",
        ),
        dict(
            task_id="fr1-t1a-xz-lzma-header-rw-security",
            split="train",
            slug="ulikunitz/xz",
            language="go",
            build_system="go.mod",
            child_rev="88ddf1d0d98d",
            src_files=["lzma/header.go", "lzma/reader.go", "lzma/writer.go"],
            test_files=["lzma/header2_test.go", "lzma/header_test.go", "lzma/reader_test.go"],
            test_cmd="go test -v ./lzma/...",
            symptom_summary="Fix LZMA header validation and reader/writer bounds checks (GHSA-jc7w-c686-c4v9) across lzma/header.go, lzma/reader.go, and lzma/writer.go.",
            trim_large_globs=("testdata/*.bin", "testdata/*.xz"),
        ),
        dict(
            task_id="fr1-t1a-cmark-fence-length-truncation",
            split="train",
            slug="commonmark/cmark",
            language="c",
            build_system="CMakeLists.txt",
            child_rev="ce2acf594ee6",
            src_files=["src/blocks.c", "src/node.h"],
            test_files=["api_test/main.c"],
            test_cmd="rm -rf /tmp/cmark_build && cmake -S . -B /tmp/cmark_build -DCMAKE_BUILD_TYPE=Release -DCMARK_TESTS=ON && cmake --build /tmp/cmark_build --target api_test -j4 && /tmp/cmark_build/api_test/api_test",
            symptom_summary="Do not truncate fenced code block fence_length to 255 bytes in open_new_blocks (src/blocks.c, src/node.h).",
            timeout_s=60.0,
        ),
        dict(
            task_id="fr1-t1a-md4c-list-item-closure",
            split="train",
            slug="mity/md4c",
            language="c",
            build_system="CMakeLists.txt",
            child_rev="205b7f758a09",
            src_files=["src/md4c.c"],
            test_files=["test/regressions.txt"],
            test_cmd="rm -rf /tmp/md4c_build && cmake -S . -B /tmp/md4c_build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF && cmake --build /tmp/md4c_build --target md2html -j4 && python3 test/run-testsuite.py --spec test/regressions.txt --program /tmp/md4c_build/md2html/md2html",
            symptom_summary="Fix list item closure after two blank lines in src/md4c.c so upstream regressions.txt passes.",
            timeout_s=60.0,
        ),
        dict(
            task_id="fr1-t1a-dateutil-leap-yearday366",
            split="train",
            slug="dateutil/dateutil",
            language="python",
            build_system="pyproject.toml",
            child_rev="d23ff760f844",
            src_files=["src/dateutil/relativedelta.py"],
            test_files=["tests/test_relativedelta.py"],
            test_cmd="PYTHONPATH=src python3 -m pytest -q tests/test_relativedelta.py",
            symptom_summary="Fix relativedelta yearday=366 incorrectly resolving to Dec 30 in leap years in src/dateutil/relativedelta.py.",
        ),
        dict(
            task_id="fr1-t1a-pcre2-dfa-regional-indicator",
            split="train",
            slug="PCRE2Project/pcre2",
            language="c",
            build_system="CMakeLists.txt",
            child_rev="280006ddc223",
            src_files=["src/pcre2_dfa_match.c", "src/pcre2_intmodedep.h"],
            test_files=["testdata/testinput14", "testdata/testoutput14-8", "testdata/testoutput14-16", "testdata/testoutput14-32"],
            test_cmd="rm -rf /tmp/pcre2_build && cmake -S . -B /tmp/pcre2_build -DCMAKE_BUILD_TYPE=Release -DPCRE2_BUILD_PCRE2GREP=OFF -DPCRE2_BUILD_TESTS=ON && cmake --build /tmp/pcre2_build --target pcre2test -j4 && /tmp/pcre2_build/pcre2test -q -dfa testdata/testinput14 /tmp/pcre2_out14 && diff -u testdata/testoutput14-8 /tmp/pcre2_out14",
            symptom_summary="Fix DFA \\X regional-indicator back-scan reading unchecked UTF bytes in src/pcre2_dfa_match.c and src/pcre2_intmodedep.h.",
            timeout_s=90.0,
        ),
        # DEV (2 — strictly held-out repos!)
        dict(
            task_id="fr1-t1a-dev-lz4-writer-flush-latch",
            split="dev",
            slug="pierrec/lz4",
            language="go",
            build_system="go.mod",
            child_rev="7084d3902d14",
            src_files=["writer.go"],
            test_files=["writer_test.go"],
            test_cmd="go test -v -run TestWriterZeroValue .",
            symptom_summary="Latch sticky error state in lz4 Writer.Flush (#321) in writer.go.",
            trim_large_globs=("testdata/vmlinux*", "testdata/issue43*", "testdata/issue102*", "internal/testdata/*"),
        ),
        dict(
            task_id="fr1-t1a-dev-zerolog-cbor-uint64-decode",
            split="dev",
            slug="rs/zerolog",
            language="go",
            build_system="go.mod",
            child_rev="284f7c889533",
            src_files=["internal/cbor/decode_stream.go"],
            test_files=["internal/cbor/decoder_test.go"],
            test_cmd="go test -v ./internal/cbor",
            symptom_summary="Decode CBOR major type 0 integers over their full unsigned 64-bit range (#796) in internal/cbor/decode_stream.go.",
        ),
    ]

    for spec in t1a_specs:
        try:
            row, gplan, nplan = _build_git_bugfix_task(out_dir=out_dir, **spec)
            bucket = train_items if spec["split"] == "train" else dev_items
            bucket.append(("large_repo", row, gplan, nplan))
        except Exception as exc:
            print(f"[Track 1A WARN] skipped {spec['task_id']}: {exc}", flush=True)

    # ---- Track 1B: 4 Train + 1 Dev Mandatory Out-of-Core Big Data (1.5-10 MB) ----
    # 1B-1 (Train): dwyl/english-words (Unlicense) — words_alpha.txt (4.23 MB)
    try:
        ew_dir, _ = ensure_oss_repo("dwyl/english-words", depth=1)
        words_raw = (ew_dir / "words_alpha.txt").read_bytes()
        gold_ew = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "path = req['file']\n"
            "prefix = req['prefix'].lower()\n"
            "min_len = int(req.get('min_len', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "longest = ''\n"
            "len_hist = collections.Counter()\n"
            "anagram_groups = collections.Counter()\n"
            "with open(path, 'r', encoding='utf-8') as fh:\n"
            "    for raw in fh:\n"
            "        w = raw.strip().lower()\n"
            "        if not w:\n"
            "            continue\n"
            "        total += 1\n"
            "        if w.startswith(prefix) and len(w) >= min_len:\n"
            "            matched += 1\n"
            "            len_hist[len(w)] += 1\n"
            "            if len(w) > len(longest) or (len(w) == len(longest) and w < longest):\n"
            "                longest = w\n"
            "            anagram_groups[''.join(sorted(w))] += 1\n"
            "top_anagrams = sorted(((c, k) for k, c in anagram_groups.items() if c > 1), key=lambda x: (-x[0], x[1]))[:top_k]\n"
            "out = {\n"
            "    'total_words': total,\n"
            "    'matched_words': matched,\n"
            "    'longest_word': longest,\n"
            "    'top_lengths': [[ln, cnt] for ln, cnt in sorted(len_hist.items(), key=lambda x: (-x[1], x[0]))[:top_k]],\n"
            "    'top_anagram_signatures': [[sig, cnt] for cnt, sig in top_anagrams],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_ew = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_words': 0, 'matched_words': 0, 'longest_word': '', 'top_lengths': [], 'top_anagram_signatures': []}))\n"
        ew_cases = [
            ([], json.dumps({"file": "words_alpha.txt", "prefix": "pre", "min_len": 8, "top_k": 5}).encode()),
            ([], json.dumps({"file": "words_alpha.txt", "prefix": "sub", "min_len": 10, "top_k": 4}).encode()),
            ([], json.dumps({"file": "words_alpha.txt", "prefix": "anti", "min_len": 12, "top_k": 5}).encode()),
            ([], json.dumps({"file": "words_alpha.txt", "prefix": "astro", "min_len": 6, "top_k": 5}).encode()),
            ([], json.dumps({"file": "words_alpha.txt", "prefix": "zy", "min_len": 4, "top_k": 5}).encode()),
        ]
        row, gp, np = _build_t1b_streaming_task(
            task_id="fr1-t1b-english-words-4mb-stream",
            split="train",
            slug="dwyl/english-words",
            data_rel="data/words_alpha.txt",
            data_bytes=words_raw,
            data_kind_hint="text_lexicon",
            prompt_body=(
                "Inspect the 4.23 MB real-OSS English lexicon at `src://data/words_alpha.txt` using out-of-core "
                "`artifact.inspect` and cursor-based `artifact.slice`, then implement a single-pass streaming CLI "
                "at `dst://main.py`. Stdin is JSON `{file, prefix, min_len, top_k}`. Stream line-by-line (stripping "
                "CRLF/whitespace and lowercasing) and emit JSON `{total_words, matched_words, longest_word (tie-break "
                "lexicographically smallest), top_lengths: [[len, count]...], top_anagram_signatures: [[sorted_sig, count]...]}` "
                "(only anagram signatures with count > 1, sorted by count desc then key asc)."
            ),
            gold_py=gold_ew,
            neg_py=neg_ew,
            cases_inputs=ew_cases,
            out_dir=out_dir,
        )
        train_items.append(("streaming", row, gp, np))
    except Exception as exc:
        print(f"[Track 1B WARN] skipped english-words: {exc}", flush=True)

    # 1B-2 (Train): vega/vega-datasets (BSD-3-Clause) — flights-200k.json (9.86 MB)
    try:
        vg_dir, _ = ensure_oss_repo("vega/vega-datasets", depth=1)
        fl_raw = (vg_dir / "data/flights-200k.json").read_bytes()
        gold_vg = (
            "import json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "path = req['file']\n"
            "min_dist = int(req.get('min_distance', 0))\n"
            "delay_thresh = int(req.get('delay_threshold', 0))\n"
            "bucket_size = int(req.get('bucket_size', 500))\n"
            "total = 0\n"
            "eligible = 0\n"
            "delayed = 0\n"
            "delay_sum = 0\n"
            "max_delay = None\n"
            "buckets = {}\n"
            "with open(path, 'r', encoding='utf-8') as fh:\n"
            "    data = json.load(fh)\n"
            "for rec in data:\n"
            "    total += 1\n"
            "    dist = int(rec['distance'])\n"
            "    dly = int(rec['delay'])\n"
            "    if dist >= min_dist:\n"
            "        eligible += 1\n"
            "        delay_sum += dly\n"
            "        if max_delay is None or dly > max_delay:\n"
            "            max_delay = dly\n"
            "        if dly >= delay_thresh:\n"
            "            delayed += 1\n"
            "        b = str((dist // bucket_size) * bucket_size)\n"
            "        buckets[b] = buckets.get(b, 0) + 1\n"
            "out = {\n"
            "    'total_records': total,\n"
            "    'eligible_records': eligible,\n"
            "    'delayed_records': delayed,\n"
            "    'delay_sum': delay_sum,\n"
            "    'max_delay': max_delay,\n"
            "    'distance_buckets': dict(sorted(buckets.items(), key=lambda kv: int(kv[0]))),\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_vg = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_records': 0, 'eligible_records': 0, 'delayed_records': 0, 'delay_sum': 0, 'max_delay': None, 'distance_buckets': {}}))\n"
        vg_cases = [
            ([], json.dumps({"file": "flights-200k.json", "min_distance": 500, "delay_threshold": 30, "bucket_size": 500}).encode()),
            ([], json.dumps({"file": "flights-200k.json", "min_distance": 1500, "delay_threshold": 60, "bucket_size": 500}).encode()),
            ([], json.dumps({"file": "flights-200k.json", "min_distance": 0, "delay_threshold": 15, "bucket_size": 1000}).encode()),
            ([], json.dumps({"file": "flights-200k.json", "min_distance": 2000, "delay_threshold": 0, "bucket_size": 250}).encode()),
            ([], json.dumps({"file": "flights-200k.json", "min_distance": 2400, "delay_threshold": 10, "bucket_size": 500}).encode()),
        ]
        row, gp, np = _build_t1b_streaming_task(
            task_id="fr1-t1b-vega-flights-10mb-json",
            split="train",
            slug="vega/vega-datasets",
            data_rel="data/flights-200k.json",
            data_bytes=fl_raw,
            data_kind_hint="json_array",
            prompt_body=(
                "Inspect the 9.86 MB real-OSS flight telemetry JSON array at `src://data/flights-200k.json` using "
                "out-of-core `artifact.inspect` and batched `artifact.slice`, then build `dst://main.py`. "
                "Stdin is JSON `{file, min_distance, delay_threshold, bucket_size}`. Emit JSON with keys "
                "`total_records`, `eligible_records` (distance >= min_distance), `delayed_records` (eligible & delay >= delay_threshold), "
                "`delay_sum` (sum of integer delays over eligible records), `max_delay`, and `distance_buckets` "
                "(map of `str((distance // bucket_size) * bucket_size)` -> count over eligible records)."
            ),
            gold_py=gold_vg,
            neg_py=neg_vg,
            cases_inputs=vg_cases,
            out_dir=out_dir,
        )
        train_items.append(("streaming", row, gp, np))
    except Exception as exc:
        print(f"[Track 1B WARN] skipped vega-datasets: {exc}", flush=True)

    # 1B-3 (Train): plotly/datasets (MIT) — 26k-consumer-complaints.csv (4.76 MB)
    try:
        pl_dir, _ = ensure_oss_repo("plotly/datasets", depth=1)
        cc_raw = (pl_dir / "26k-consumer-complaints.csv").read_bytes()
        gold_cc = (
            "import collections, csv, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "path = req['file']\n"
            "state_filter = req.get('state')\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "timely_yes = 0\n"
            "disputed_yes = 0\n"
            "products = collections.Counter()\n"
            "with open(path, 'r', encoding='utf-8', errors='replace', newline='') as fh:\n"
            "    reader = csv.DictReader(fh)\n"
            "    for row in reader:\n"
            "        total += 1\n"
            "        st = (row.get('State') or '').strip()\n"
            "        if state_filter and st != state_filter:\n"
            "            continue\n"
            "        matched += 1\n"
            "        if (row.get('Timely response?') or '').strip() == 'Yes':\n"
            "            timely_yes += 1\n"
            "        if (row.get('Consumer disputed?') or '').strip() == 'Yes':\n"
            "            disputed_yes += 1\n"
            "        prod = (row.get('Product') or '').strip()\n"
            "        products[prod] += 1\n"
            "top_prods = [[p, c] for p, c in sorted(products.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]]\n"
            "out = {\n"
            "    'total_rows': total,\n"
            "    'matched_rows': matched,\n"
            "    'timely_yes': timely_yes,\n"
            "    'disputed_yes': disputed_yes,\n"
            "    'top_products': top_prods,\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_cc = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_rows': 0, 'matched_rows': 0, 'timely_yes': 0, 'disputed_yes': 0, 'top_products': []}))\n"
        cc_cases = [
            ([], json.dumps({"file": "26k-consumer-complaints.csv", "state": "CA", "top_k": 5}).encode()),
            ([], json.dumps({"file": "26k-consumer-complaints.csv", "state": "NY", "top_k": 4}).encode()),
            ([], json.dumps({"file": "26k-consumer-complaints.csv", "state": "TX", "top_k": 5}).encode()),
            ([], json.dumps({"file": "26k-consumer-complaints.csv", "state": None, "top_k": 6}).encode()),
            ([], json.dumps({"file": "26k-consumer-complaints.csv", "state": "FL", "top_k": 3}).encode()),
        ]
        row, gp, np = _build_t1b_streaming_task(
            task_id="fr1-t1b-plotly-complaints-5mb-csv",
            split="train",
            slug="plotly/datasets",
            data_rel="data/26k-consumer-complaints.csv",
            data_bytes=cc_raw,
            data_kind_hint="csv",
            prompt_body=(
                "Inspect the 4.76 MB real-OSS CSV at `src://data/26k-consumer-complaints.csv` via `artifact.inspect` "
                "and batched `artifact.slice`, then implement a streaming CSV aggregator at `dst://main.py`. "
                "Stdin is JSON `{file, state (or null for all), top_k}`. Stream rows with proper RFC-4180 CSV quoting "
                "and emit JSON `{total_rows, matched_rows, timely_yes, disputed_yes, top_products: [[product, count]...]}` "
                "sorted by count desc then product name asc."
            ),
            gold_py=gold_cc,
            neg_py=neg_cc,
            cases_inputs=cc_cases,
            out_dir=out_dir,
        )
        train_items.append(("streaming", row, gp, np))
    except Exception as exc:
        print(f"[Track 1B WARN] skipped plotly-datasets: {exc}", flush=True)

    # 1B-4 (Train): jpwhite3/northwind-SQLite3 (MIT) — ~5 MB real Northwind SQLite DB
    try:
        nw_dir, _ = ensure_oss_repo("jpwhite3/northwind-SQLite3", depth=1)
        nw_bytes = _prepare_northwind_sqlite(nw_dir)
        gold_nw = (
            "import json, sqlite3, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "conn = sqlite3.connect(req['file'])\n"
            "try:\n"
            "    country = req.get('ship_country')\n"
            "    top_k = int(req.get('top_k', 5))\n"
            "    params = []\n"
            "    where = ''\n"
            "    if country:\n"
            "        where = 'WHERE o.ShipCountry = ?'\n"
            "        params.append(country)\n"
            "    row_summary = conn.execute(\n"
            "        f'SELECT COUNT(DISTINCT o.OrderID), COUNT(*), ROUND(SUM(od.UnitPrice * od.Quantity * (1.0 - od.Discount)), 2) '\n"
            "        f'FROM Orders o JOIN \"Order Details\" od ON o.OrderID = od.OrderID {where}',\n"
            "        params,\n"
            "    ).fetchone()\n"
            "    cats = conn.execute(\n"
            "        f'SELECT c.CategoryName, COUNT(*), ROUND(SUM(od.UnitPrice * od.Quantity * (1.0 - od.Discount)), 2) AS rev '\n"
            "        f'FROM Orders o JOIN \"Order Details\" od ON o.OrderID = od.OrderID '\n"
            "        f'JOIN Products p ON od.ProductID = p.ProductID '\n"
            "        f'JOIN Categories c ON p.CategoryID = c.CategoryID {where} '\n"
            "        f'GROUP BY c.CategoryName ORDER BY rev DESC, c.CategoryName ASC LIMIT ?',\n"
            "        [*params, top_k],\n"
            "    ).fetchall()\n"
            "finally:\n"
            "    conn.close()\n"
            "out = {\n"
            "    'distinct_orders': int(row_summary[0] or 0),\n"
            "    'line_items': int(row_summary[1] or 0),\n"
            "    'net_revenue': float(row_summary[2] or 0.0),\n"
            "    'top_categories': [[str(n), int(cnt), float(rev)] for n, cnt, rev in cats],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_nw = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'distinct_orders': 0, 'line_items': 0, 'net_revenue': 0.0, 'top_categories': []}))\n"
        nw_cases = [
            ([], json.dumps({"file": "northwind_orders.sqlite", "ship_country": "USA", "top_k": 4}).encode()),
            ([], json.dumps({"file": "northwind_orders.sqlite", "ship_country": "Germany", "top_k": 4}).encode()),
            ([], json.dumps({"file": "northwind_orders.sqlite", "ship_country": "Brazil", "top_k": 5}).encode()),
            ([], json.dumps({"file": "northwind_orders.sqlite", "ship_country": None, "top_k": 5}).encode()),
            ([], json.dumps({"file": "northwind_orders.sqlite", "ship_country": "France", "top_k": 3}).encode()),
        ]
        row, gp, np = _build_t1b_streaming_task(
            task_id="fr1-t1b-northwind-5mb-sqlite",
            split="train",
            slug="jpwhite3/northwind-SQLite3",
            data_rel="data/northwind_orders.sqlite",
            data_bytes=nw_bytes,
            data_kind_hint="sqlite",
            prompt_body=(
                "Inspect the ~5 MB real-OSS Northwind SQLite database at `src://data/northwind_orders.sqlite` "
                "using `artifact.inspect` and `artifact.slice`, then implement a SQLite analytics CLI at `dst://main.py`. "
                "Stdin is JSON `{file, ship_country (or null for all), top_k}`. Join `Orders`, `\"Order Details\"`, "
                "`Products`, and `Categories` to emit JSON `{distinct_orders, line_items, net_revenue (rounded to 2 decimals "
                "using UnitPrice*Quantity*(1-Discount)), top_categories: [[category_name, line_items, revenue]...]}` "
                "ordered by revenue desc, category_name asc."
            ),
            gold_py=gold_nw,
            neg_py=neg_nw,
            cases_inputs=nw_cases,
            out_dir=out_dir,
        )
        train_items.append(("streaming", row, gp, np))
    except Exception as exc:
        print(f"[Track 1B WARN] skipped northwind: {exc}", flush=True)

    # 1B-5 (Dev — strictly held-out repo!): dariusk/corpora (MIT) — ~7.5 MB POSIX tar archive
    try:
        cp_dir, _ = ensure_oss_repo("dariusk/corpora", depth=1)
        tar_bytes = _prepare_corpora_tar(cp_dir)
        gold_cp = (
            "import collections, json, sys, tarfile\n"
            "req = json.loads(sys.stdin.read())\n"
            "path = req['file']\n"
            "prefix = req.get('category_prefix', '')\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total_files = 0\n"
            "matched_files = 0\n"
            "total_bytes = 0\n"
            "by_cat = collections.Counter()\n"
            "largest = []\n"
            "with tarfile.open(path, 'r:') as tf:\n"
            "    for m in tf:\n"
            "        if not m.isfile():\n"
            "            continue\n"
            "        total_files += 1\n"
            "        if prefix and not m.name.startswith(prefix):\n"
            "            continue\n"
            "        matched_files += 1\n"
            "        total_bytes += int(m.size)\n"
            "        cat = m.name.split('/', 1)[0]\n"
            "        by_cat[cat] += 1\n"
            "        f = tf.extractfile(m)\n"
            "        obj = json.loads(f.read().decode('utf-8'))\n"
            "        top_keys = len(obj) if isinstance(obj, dict) else len(obj)\n"
            "        largest.append((int(m.size), m.name, top_keys))\n"
            "largest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'total_files': total_files,\n"
            "    'matched_files': matched_files,\n"
            "    'matched_bytes': total_bytes,\n"
            "    'categories': dict(sorted(by_cat.items())),\n"
            "    'largest_entries': [[n, sz, tk] for sz, n, tk in largest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_cp = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_files': 0, 'matched_files': 0, 'matched_bytes': 0, 'categories': {}, 'largest_entries': []}))\n"
        cp_cases = [
            ([], json.dumps({"file": "corpora_archive.tar", "category_prefix": "animals/", "top_k": 4}).encode()),
            ([], json.dumps({"file": "corpora_archive.tar", "category_prefix": "colors/", "top_k": 4}).encode()),
            ([], json.dumps({"file": "corpora_archive.tar", "category_prefix": "games/", "top_k": 5}).encode()),
            ([], json.dumps({"file": "corpora_archive.tar", "category_prefix": "", "top_k": 5}).encode()),
            ([], json.dumps({"file": "corpora_archive.tar", "category_prefix": "words/", "top_k": 4}).encode()),
        ]
        row, gp, np = _build_t1b_streaming_task(
            task_id="fr1-t1b-dev-corpora-7mb-tar",
            split="dev",
            slug="dariusk/corpora",
            data_rel="data/corpora_archive.tar",
            data_bytes=tar_bytes,
            data_kind_hint="tar_archive",
            prompt_body=(
                "Inspect the ~7 MB real-OSS POSIX tar archive at `src://data/corpora_archive.tar` using "
                "`artifact.inspect` and batched `artifact.slice`, then implement a streaming tar JSON indexer at "
                "`dst://main.py`. Stdin is JSON `{file, category_prefix, top_k}`. Stream archive members in order, "
                "filter regular files whose path starts with `category_prefix`, parse each JSON document, and emit JSON "
                "`{total_files, matched_files, matched_bytes, categories: {top_dir: count}, largest_entries: [[name, bytes, top_level_len]...]}` "
                "sorted by bytes desc then name asc."
            ),
            gold_py=gold_cp,
            neg_py=neg_cp,
            cases_inputs=cp_cases,
            out_dir=out_dir,
        )
        dev_items.append(("streaming", row, gp, np))
    except Exception as exc:
        print(f"[Track 1B WARN] skipped corpora: {exc}", flush=True)

    return train_items, dev_items
