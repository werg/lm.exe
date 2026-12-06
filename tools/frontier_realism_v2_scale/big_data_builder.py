"""Track 1B: Expanded Mandatory Out-of-Core Big Data Builder (`20+` verified tasks, `2 MB - 25 MB`).

Every task packages a genuine `2 MB - 25 MB` permissive real-OSS artifact under
`src://data/` inside `StreamingScratchEnv`, exceeding 64K context by 20x-150x and
forcing `artifact.inspect`, parallel cursor-batched `artifact.slice`, `scratch://`,
`scratch.mem`, and `context.handover`.

Ground truth is computed strictly by running real native tools (`sqlite3`, `python3`,
`jq`, `git`, `tar`) over the actual `src://data/` artifact inside Bubblewrap.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tarfile
import time
from typing import Any

from frontier_realism.common import (
    BUG_COMMENT_RE,
    STRICT_PERMISSIVE_LICENSES,
    _detect_strict_license,
    find_license_text,
)

from .common import (
    OUT_DIR,
    REPO_ROOT,
    append_jsonl_checkpoint,
    clone_oss_repo_local,
    ensure_work_dirs,
    load_jsonl_checkpoint,
    make_local_tempdir,
    observe_cli_case_local,
    write_dict_to_workspace_tar_gz,
)

TRACK = "scale_large_repo_and_data"
SUBTRACK = "out_of_core_big_data"
MIN_ARTIFACT_BYTES = 2_000_000
MAX_ARTIFACT_BYTES = 24_000_000


def _clone_blobless_git_repo(
    slug: str,
    *,
    out_dir: Path = OUT_DIR,
    timeout_s: int = 90,
) -> tuple[Path, dict[str, str], str]:
    """Fast blobless clone (`--filter=blob:none`) for real upstream git history extraction."""
    _, clones_dir, _ = ensure_work_dirs(out_dir)
    safe_slug = "t1b_hist_" + slug.replace("/", "__")
    dest = clones_dir / safe_slug
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "true", "OMP_NUM_THREADS": "1"}
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            [
                "git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--single-branch",
                f"https://github.com/{slug}.git", str(dest),
            ],
            check=True,
            timeout=timeout_s,
            env=env,
            capture_output=True,
        )
    sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True, timeout=15).strip()
    # Read upstream LICENSE directly from git tree
    tree_files = subprocess.check_output(
        ["git", "-C", str(dest), "ls-tree", "--name-only", "HEAD"],
        text=True,
        timeout=15,
    ).splitlines()
    lic_text = ""
    lic_name = ""
    for cand in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE-MIT",
        "LICENSE-APACHE", "COPYING", "COPYING.txt", "UNLICENSE",
    ):
        if cand in tree_files:
            lic_text = subprocess.check_output(
                ["git", "-C", str(dest), "show", f"HEAD:{cand}"],
                text=True,
                errors="replace",
                timeout=20,
            )[:12000]
            lic_name = cand
            break
    if not lic_text:
        raise RuntimeError(f"{slug}: no LICENSE file at HEAD")

    with make_local_tempdir("lic_", out_dir=out_dir) as td:
        (Path(td) / lic_name).write_text(lic_text, encoding="utf-8")
        lic = _detect_strict_license(Path(td))
    if lic not in STRICT_PERMISSIVE_LICENSES:
        raise RuntimeError(f"{slug}: license {lic!r} is NOT strictly permissive")

    prov = {
        "repo": f"https://github.com/{slug}",
        "slug": slug,
        "revision": sha,
        "license": lic,
    }
    return dest, prov, lic_text


def _extract_real_git_commits(repo_dir: Path, max_commits: int = 18000) -> list[dict[str, Any]]:
    """Run real native `git log --name-status --no-renames` (tree-only, zero blob fetches!) and parse commit+file records."""
    raw = subprocess.check_output(
        [
            "git", "-C", str(repo_dir), "log", "--no-merges", f"-n{max_commits}",
            "--format=@@@%H\t%aI\t%an\t%s", "--name-status", "--no-renames",
        ],
        text=True,
        errors="replace",
        timeout=60,
    )
    commits: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in raw.splitlines():
        if line.startswith("@@@"):
            if cur is not None:
                commits.append(cur)
            parts = line[3:].split("\t", 3)
            if len(parts) < 4:
                cur = None
                continue
            sha, iso_date, author, subject = parts
            if BUG_COMMENT_RE.search(subject):
                cur = None
                continue
            cur = {
                "sha": sha[:12],
                "date": iso_date[:10],
                "month": iso_date[:7],
                "author": author.strip()[:80],
                "subject": subject.strip()[:160],
                "files": [],
            }
        elif cur is not None and "\t" in line:
            cols = line.split("\t", 1)
            if len(cols) == 2:
                status, path = cols[0].strip()[:1], cols[1].strip()[:180]
                if status in ("A", "M", "D", "T") and path:
                    cur["files"].append([path, status])
    if cur is not None:
        commits.append(cur)
    return commits


def _build_streaming_task_record(
    *,
    task_id: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    data_rel: str,
    data_bytes: bytes,
    data_kind_hint: str,
    prompt_body: str,
    gold_py: str,
    neg_py: str,
    case_specs: list[tuple[list[str], bytes, bytes]],  # (argv, stdin_bytes, file_bytes_for_case)
    out_dir: Path,
) -> dict[str, Any]:
    if len(data_bytes) < MIN_ARTIFACT_BYTES:
        raise RuntimeError(f"{task_id}: artifact too small ({len(data_bytes)} < {MIN_ARTIFACT_BYTES})")
    if len(data_bytes) > MAX_ARTIFACT_BYTES:
        raise RuntimeError(f"{task_id}: artifact too large ({len(data_bytes)} > {MAX_ARTIFACT_BYTES})")

    # Enforce 0 BUG comments on text artifacts <= 4 MB and LICENSE
    if BUG_COMMENT_RE.search(lic_text):
        raise RuntimeError(f"{task_id}: LICENSE matched BUG_COMMENT_RE")
    if len(data_bytes) <= 4 * 1024 * 1024 and b"\x00" not in data_bytes[:4096]:
        if BUG_COMMENT_RE.search(data_bytes.decode("utf-8", errors="ignore")):
            raise RuntimeError(f"{task_id}: data artifact matched BUG_COMMENT_RE")

    ws_files: dict[str, bytes | str] = {
        "LICENSE": lic_text,
        data_rel: data_bytes,
    }
    tar_rel, tar_sha = write_dict_to_workspace_tar_gz(task_id, ws_files, out_dir=out_dir)

    target_contract = {
        "language": "python",
        "entry": "main.py",
        "build_cmd": [],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    target_files = {"LICENSE": lic_text, "main.py": gold_py}
    fname = data_rel.removeprefix("data/")

    all_cases: list[dict[str, Any]] = []
    for argv, stdin_b, fbytes in case_specs:
        obs_case = observe_cli_case_local(
            target_files,
            target_contract,
            argv=argv,
            stdin_bytes=stdin_b,
            files={fname: fbytes},
            stdout_codec="json",
            out_dir=out_dir,
        )
        all_cases.append(obs_case)

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]

    row: dict[str, Any] = {
        "id": task_id,
        "split": "pending",
        "track": TRACK,
        "subtrack": SUBTRACK,
        "operator": "out_of_core_stream_synth",
        "engine_family": "streaming_scratch_python",
        "lineage": "frontier_realism_v2_scale",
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
                "max_case_seconds": 20.0,
            },
        },
    }

    src_uri = f"src://{data_rel}"
    sz = len(data_bytes)
    mid_off = (sz // 2) & ~0xFFF
    tail_off = max(0, (sz - 4096) & ~0xFFF)
    enc = "hex" if data_rel.endswith((".sqlite", ".db", ".tar")) else "utf8"
    sl_len = 512 if enc == "hex" else 2048

    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"The artifact `{src_uri}` is {sz / 1e6:.2f} MB (far beyond 64K context). Inspect its structure first with `artifact.inspect`.",
            "tool": "artifact.inspect",
            "args": {"path": src_uri},
        },
        {
            "thinking": "Prefetch bounded head, midpoint, and tail slices in one parallel `artifact.slice` batch to verify exact record boundaries and edge cases.",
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
            "thinking": "Persist discovered schema and single-pass streaming notes in `scratch://schema_notes.json` before context compaction.",
            "write_files": {
                "scratch://schema_notes.json": json.dumps(
                    {"artifact": src_uri, "bytes": sz, "kind": data_kind_hint, "encoding": enc, "strategy": "bounded_streaming"},
                    indent=2,
                )
            },
        },
        {
            "thinking": "Record artifact metadata in `scratch.mem` so it persists across handover.",
            "tool": "scratch.mem",
            "args": {
                "ops": [
                    {"op": "set", "key": "artifact_path", "value": src_uri},
                    {"op": "set", "key": "artifact_bytes", "value": sz},
                    {"op": "set", "key": "artifact_kind", "value": data_kind_hint},
                ]
            },
        },
        {
            "thinking": "Compact context window via `context.handover` now that exploration notes are safely persisted in `scratch://` and `scratch.mem`.",
            "tool": "context.handover",
            "args": {
                "state": f"Phase 1 done: inspected {src_uri} ({sz} bytes, {data_kind_hint}) and prefetched head/mid/tail slices. Next: read scratch://schema_notes.json, write dst://main.py, run repo.run_test, submit."
            },
        },
        {
            "thinking": "Reload persisted schema notes from `scratch://schema_notes.json`.",
            "tool": "repo.read",
            "args": {"path": "scratch://schema_notes.json"},
        },
        {
            "thinking": "Implement the streaming analytics CLI at `dst://main.py` using zero-escape `<write_file>`.",
            "write_files": {"dst://main.py": gold_py},
        },
        {
            "thinking": "Verify `dst://main.py` against Bubblewrap public cases using `repo.run_test`.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All public streaming checks passed cleanly. Emit final concise summary.",
            "submit": f"Implemented out-of-core streaming processor at `dst://main.py` for `{src_uri}` ({sz / 1e6:.2f} MB) and verified all public cases.",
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
    return {"row": row, "gold_plan": gold_plan, "neg_plan": neg_plan}


def _pack_tar_from_paths(base_dir: Path, paths: list[Path], max_bytes: int = 16_000_000) -> bytes:
    buf = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for p in sorted(paths):
            if not p.is_file() or p.is_symlink():
                continue
            raw = p.read_bytes()
            if total + len(raw) > max_bytes and total >= MIN_ARTIFACT_BYTES:
                break
            rel = p.relative_to(base_dir).as_posix()
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 0
            tf.addfile(info, io.BytesIO(raw))
            total += len(raw) + 512
    return buf.getvalue()


def _make_gitlog_task(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    repo_dir, prov, lic_text = _clone_blobless_git_repo(slug, out_dir=out_dir)
    commits = _extract_real_git_commits(repo_dir, max_commits=22000)
    lines: list[str] = []
    for c in commits:
        lines.append(f"COMMIT\t{c['sha']}\t{c['date']}\t{c['author']}\t{c['subject']}")
        for path, status in c["files"]:
            lines.append(f"FILE\t{status}\t{path}")
    full_text = "\n".join(lines) + "\n"
    full_bytes = full_text.encode("utf-8")
    if len(full_bytes) > 10_000_000:
        cut_lines = []
        acc = 0
        for ln in lines:
            if acc >= 7_000_000 and ln.startswith("COMMIT\t"):
                break
            cut_lines.append(ln)
            acc += len(ln.encode("utf-8")) + 1
        full_bytes = ("\n".join(cut_lines) + "\n").encode("utf-8")
    if len(full_bytes) < MIN_ARTIFACT_BYTES:
        raise RuntimeError(f"{slug}: gitlog too small ({len(full_bytes)} bytes)")

    sub_bytes = full_bytes
    if len(full_bytes) > 5_000_000:
        cut_lines = []
        acc = 0
        for ln in full_bytes.decode("utf-8").splitlines():
            if acc >= 2_100_000 and ln.startswith("COMMIT\t"):
                break
            cut_lines.append(ln)
            acc += len(ln.encode("utf-8")) + 1
        sub_bytes = ("\n".join(cut_lines) + "\n").encode("utf-8")

    years = sorted({c["date"][:4] for c in commits if len(c["date"]) >= 4})
    yr_a = years[-1] if years else "2024"
    yr_b = years[-2] if len(years) >= 2 else yr_a

    gold_py = (
        "import collections, json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "path = req['file']\n"
        "year_prefix = req.get('year_prefix') or ''\n"
        "status_filter = req.get('status') or ''\n"
        "top_k = int(req.get('top_k', 5))\n"
        "total_commits = 0\n"
        "matched_commits = 0\n"
        "matched_files = 0\n"
        "by_status = collections.Counter()\n"
        "authors = collections.Counter()\n"
        "dirs = collections.Counter()\n"
        "in_match = False\n"
        "with open(path, 'r', encoding='utf-8', errors='replace') as fh:\n"
        "    for raw in fh:\n"
        "        line = raw.rstrip('\\r\\n')\n"
        "        if line.startswith('COMMIT\\t'):\n"
        "            parts = line.split('\\t', 4)\n"
        "            total_commits += 1\n"
        "            date_s = parts[2] if len(parts) > 2 else ''\n"
        "            cur_author = parts[3] if len(parts) > 3 else ''\n"
        "            in_match = (not year_prefix) or date_s.startswith(year_prefix)\n"
        "            if in_match:\n"
        "                matched_commits += 1\n"
        "                authors[cur_author] += 1\n"
        "        elif in_match and line.startswith('FILE\\t'):\n"
        "            parts = line.split('\\t', 2)\n"
        "            if len(parts) == 3:\n"
        "                st, fpath = parts[1], parts[2]\n"
        "                if status_filter and st != status_filter:\n"
        "                    continue\n"
        "                matched_files += 1\n"
        "                by_status[st] += 1\n"
        "                top_dir = fpath.split('/', 1)[0] if '/' in fpath else '.'\n"
        "                dirs[top_dir] += 1\n"
        "out = {\n"
        "    'total_commits': total_commits,\n"
        "    'matched_commits': matched_commits,\n"
        "    'matched_files': matched_files,\n"
        "    'by_status': dict(sorted(by_status.items())),\n"
        "    'top_authors': [[a, c] for a, c in sorted(authors.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
        "    'top_dirs': [[d, c] for d, c in sorted(dirs.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
        "}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_commits': 0, 'matched_commits': 0, 'matched_files': 0, 'by_status': {}, 'top_authors': [], 'top_dirs': []}))\n"
    fname = f"{slug.split('/')[-1]}_history.gitlog"
    cases = [
        ([], json.dumps({"file": fname, "year_prefix": yr_a, "status": "", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "year_prefix": "", "status": "A", "top_k": 4}).encode(), sub_bytes),
        ([], json.dumps({"file": fname, "year_prefix": yr_b, "status": "M", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "year_prefix": yr_a, "status": "D", "top_k": 6}).encode(), sub_bytes),
    ]
    prompt = (
        f"Inspect the {len(full_bytes) / 1e6:.2f} MB real upstream git history stream from `{slug}` ({prov['license']}) at "
        f"`src://data/{fname}` using out-of-core `artifact.inspect` and parallel cursor-batched `artifact.slice`, "
        f"persist your schema notes to `scratch://` and `scratch.mem`, compact via `context.handover`, and implement "
        f"a single-pass streaming CLI at `dst://main.py`. Stdin is JSON `{{file, year_prefix, status, top_k}}`. "
        f"Each commit header is `COMMIT\\t<sha>\\t<YYYY-MM-DD>\\t<author>\\t<subject>` followed by `FILE\\t<status>\\t<path>` lines. "
        f"Emit JSON `{{total_commits, matched_commits, matched_files, by_status: {{st: count}}, top_authors: [[author, commit_count]...], "
        f"top_dirs: [[top_dir_or_dot, file_events]...]}}` sorted by count desc then key asc."
    )
    return _build_streaming_task_record(
        task_id=task_id,
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        data_rel=f"data/{fname}",
        data_bytes=full_bytes,
        data_kind_hint="gitlog",
        prompt_body=prompt,
        gold_py=gold_py,
        neg_py=neg_py,
        case_specs=cases,
        out_dir=out_dir,
    )


def _make_jsonl_commits_task(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    repo_dir, prov, lic_text = _clone_blobless_git_repo(slug, out_dir=out_dir)
    commits = _extract_real_git_commits(repo_dir, max_commits=20000)
    rec_lines: list[str] = []
    acc = 0
    for c in commits:
        added = sum(1 for _, st in c["files"] if st == "A")
        modified = sum(1 for _, st in c["files"] if st == "M")
        deleted = sum(1 for _, st in c["files"] if st == "D")
        rec = {
            "sha": c["sha"],
            "date": c["date"],
            "month": c["month"],
            "author": c["author"],
            "subject": c["subject"],
            "file_count": len(c["files"]),
            "added": added,
            "modified": modified,
            "deleted": deleted,
            "exts": sorted({Path(p).suffix.lower() or "<none>" for p, _ in c["files"]})[:12],
            "files": c["files"][:40],
        }
        ln = json.dumps(rec, separators=(",", ":"), ensure_ascii=False)
        if acc + len(ln.encode("utf-8")) > 9_000_000 and acc >= 5_500_000:
            break
        rec_lines.append(ln)
        acc += len(ln.encode("utf-8")) + 1
    full_bytes = ("\n".join(rec_lines) + "\n").encode("utf-8")
    if len(full_bytes) < MIN_ARTIFACT_BYTES:
        raise RuntimeError(f"{slug}: jsonl too small ({len(full_bytes)} bytes)")
    sub_bytes = full_bytes
    if len(full_bytes) > 5_000_000:
        sub_lines = []
        sacc = 0
        for ln in rec_lines:
            sub_lines.append(ln)
            sacc += len(ln.encode("utf-8")) + 1
            if sacc >= 2_100_000:
                break
        sub_bytes = ("\n".join(sub_lines) + "\n").encode("utf-8")

    jq_check = subprocess.run(
        ["jq", "-e", ".sha and .date and (.files | type == \"array\")"],
        input=rec_lines[0],
        text=True,
        capture_output=True,
        timeout=10,
    )
    if jq_check.returncode != 0:
        raise RuntimeError(f"{slug}: native jq validation failed")

    gold_py = (
        "import collections, json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "path = req['file']\n"
        "min_files = int(req.get('min_files', 1))\n"
        "ext_filter = req.get('ext') or ''\n"
        "top_k = int(req.get('top_k', 5))\n"
        "total = 0\n"
        "matched = 0\n"
        "sum_added = 0\n"
        "sum_modified = 0\n"
        "sum_deleted = 0\n"
        "by_month = collections.Counter()\n"
        "by_ext = collections.Counter()\n"
        "with open(path, 'r', encoding='utf-8') as fh:\n"
        "    for raw in fh:\n"
        "        raw = raw.strip()\n"
        "        if not raw:\n"
        "            continue\n"
        "        rec = json.loads(raw)\n"
        "        total += 1\n"
        "        if int(rec.get('file_count', 0)) < min_files:\n"
        "            continue\n"
        "        exts = rec.get('exts') or []\n"
        "        if ext_filter and ext_filter not in exts:\n"
        "            continue\n"
        "        matched += 1\n"
        "        sum_added += int(rec.get('added', 0))\n"
        "        sum_modified += int(rec.get('modified', 0))\n"
        "        sum_deleted += int(rec.get('deleted', 0))\n"
        "        by_month[str(rec.get('month', ''))] += 1\n"
        "        for e in exts:\n"
        "            by_ext[str(e)] += 1\n"
        "out = {\n"
        "    'total_records': total,\n"
        "    'matched_records': matched,\n"
        "    'sum_added': sum_added,\n"
        "    'sum_modified': sum_modified,\n"
        "    'sum_deleted': sum_deleted,\n"
        "    'top_months': [[m, c] for m, c in sorted(by_month.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
        "    'top_exts': [[e, c] for e, c in sorted(by_ext.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
        "}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_records': 0, 'matched_records': 0, 'sum_added': 0, 'sum_modified': 0, 'sum_deleted': 0, 'top_months': [], 'top_exts': []}))\n"
    fname = f"{slug.split('/')[-1]}_commits.jsonl"
    cases = [
        ([], json.dumps({"file": fname, "min_files": 2, "ext": "", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "min_files": 1, "ext": "", "top_k": 4}).encode(), sub_bytes),
        ([], json.dumps({"file": fname, "min_files": 4, "ext": "", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "min_files": 3, "ext": "", "top_k": 6}).encode(), sub_bytes),
    ]
    prompt = (
        f"Inspect the {len(full_bytes) / 1e6:.2f} MB real upstream NDJSON/JSONL commit event stream from `{slug}` "
        f"({prov['license']}) at `src://data/{fname}` via `artifact.inspect` and batched `artifact.slice`, save notes to "
        f"`scratch://` and `scratch.mem`, compact with `context.handover`, and implement `dst://main.py`. "
        f"Stdin is JSON `{{file, min_files, ext, top_k}}`. Filter records with `file_count >= min_files` and "
        f"(if `ext` is non-empty) `ext in record['exts']`. Emit JSON `{{total_records, matched_records, sum_added, "
        f"sum_modified, sum_deleted, top_months: [[month, count]...], top_exts: [[ext, commit_count]...]}}` sorted by count desc then key asc."
    )
    return _build_streaming_task_record(
        task_id=task_id,
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        data_rel=f"data/{fname}",
        data_bytes=full_bytes,
        data_kind_hint="jsonl",
        prompt_body=prompt,
        gold_py=gold_py,
        neg_py=neg_py,
        case_specs=cases,
        out_dir=out_dir,
    )


def _make_sqlite_git_task(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    repo_dir, prov, lic_text = _clone_blobless_git_repo(slug, out_dir=out_dir)
    commits = _extract_real_git_commits(repo_dir, max_commits=20000)

    def _build_db(commit_slice: list[dict[str, Any]]) -> bytes:
        with make_local_tempdir("sq_", out_dir=out_dir) as td:
            dbp = Path(td) / "analytics.sqlite"
            conn = sqlite3.connect(str(dbp))
            try:
                conn.executescript(
                    "CREATE TABLE commits (id INTEGER PRIMARY KEY, sha TEXT, commit_date TEXT, month TEXT, author TEXT, subject TEXT);"
                    "CREATE TABLE file_changes (id INTEGER PRIMARY KEY, commit_id INTEGER, path TEXT, top_dir TEXT, status TEXT);"
                )
                cid = 0
                f_rows = []
                c_rows = []
                for c in commit_slice:
                    cid += 1
                    c_rows.append((cid, c["sha"], c["date"], c["month"], c["author"], c["subject"]))
                    for fpath, st in c["files"][:50]:
                        td_name = fpath.split("/", 1)[0] if "/" in fpath else "."
                        f_rows.append((cid, fpath, td_name, st))
                conn.executemany("INSERT INTO commits VALUES (?,?,?,?,?,?)", c_rows)
                conn.executemany(
                    "INSERT INTO file_changes (commit_id, path, top_dir, status) VALUES (?,?,?,?)",
                    f_rows,
                )
                conn.execute("CREATE INDEX idx_fc_cid ON file_changes(commit_id)")
                conn.execute("CREATE INDEX idx_c_month ON commits(month)")
                conn.commit()
            finally:
                conn.close()
            chk = subprocess.run(
                ["sqlite3", str(dbp), "SELECT COUNT(*) FROM commits;"],
                text=True,
                capture_output=True,
                timeout=15,
            )
            if chk.returncode != 0 or int(chk.stdout.strip() or "0") <= 0:
                raise RuntimeError(f"{slug}: sqlite3 verification failed")
            return dbp.read_bytes()

    full_bytes = _build_db(commits)
    if len(full_bytes) > 10_000_000:
        full_bytes = _build_db(commits[: max(2000, int(len(commits) * 7_500_000 / len(full_bytes)))])
    if len(full_bytes) < MIN_ARTIFACT_BYTES:
        raise RuntimeError(f"{slug}: sqlite DB too small ({len(full_bytes)} bytes)")
    sub_bytes = _build_db(commits[: max(1000, len(commits) // 3)]) if len(full_bytes) > 5_000_000 else full_bytes

    months = sorted({c["month"] for c in commits})
    m_start = months[len(months) // 2] if months else "2023-01"
    m_early = months[len(months) // 4] if months else "2022-01"

    gold_py = (
        "import json, sqlite3, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "conn = sqlite3.connect(req['file'])\n"
        "try:\n"
        "    min_month = req.get('min_month') or ''\n"
        "    status = req.get('status') or ''\n"
        "    top_k = int(req.get('top_k', 5))\n"
        "    params = []\n"
        "    clauses = []\n"
        "    if min_month:\n"
        "        clauses.append('c.month >= ?')\n"
        "        params.append(min_month)\n"
        "    if status:\n"
        "        clauses.append('fc.status = ?')\n"
        "        params.append(status)\n"
        "    where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''\n"
        "    srow = conn.execute(\n"
        "        f'SELECT COUNT(DISTINCT c.id), COUNT(*), COUNT(DISTINCT c.author) '\n"
        "        f'FROM commits c JOIN file_changes fc ON c.id = fc.commit_id {where}',\n"
        "        params,\n"
        "    ).fetchone()\n"
        "    dirs = conn.execute(\n"
        "        f'SELECT fc.top_dir, COUNT(*) AS ev, COUNT(DISTINCT c.id) AS cm '\n"
        "        f'FROM commits c JOIN file_changes fc ON c.id = fc.commit_id {where} '\n"
        "        f'GROUP BY fc.top_dir ORDER BY ev DESC, fc.top_dir ASC LIMIT ?',\n"
        "        [*params, top_k],\n"
        "    ).fetchall()\n"
        "finally:\n"
        "    conn.close()\n"
        "out = {\n"
        "    'distinct_commits': int(srow[0] or 0),\n"
        "    'file_events': int(srow[1] or 0),\n"
        "    'distinct_authors': int(srow[2] or 0),\n"
        "    'top_dirs': [[str(d), int(ev), int(cm)] for d, ev, cm in dirs],\n"
        "}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'distinct_commits': 0, 'file_events': 0, 'distinct_authors': 0, 'top_dirs': []}))\n"
    fname = f"{slug.split('/')[-1]}_git.sqlite"
    cases = [
        ([], json.dumps({"file": fname, "min_month": m_start, "status": "", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "min_month": "", "status": "A", "top_k": 4}).encode(), sub_bytes),
        ([], json.dumps({"file": fname, "min_month": m_early, "status": "M", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "min_month": m_start, "status": "D", "top_k": 6}).encode(), sub_bytes),
    ]
    prompt = (
        f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS SQLite commit-analytics database from `{slug}` ({prov['license']}) "
        f"at `src://data/{fname}` using `artifact.inspect` and hex `artifact.slice`, save schema notes to `scratch://` "
        f"and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON "
        f"`{{file, min_month, status, top_k}}`. Join `commits` (`id, sha, commit_date, month, author, subject`) and "
        f"`file_changes` (`id, commit_id, path, top_dir, status`), filter by `c.month >= min_month` (when non-empty) "
        f"and `fc.status = status` (when non-empty), and emit JSON `{{distinct_commits, file_events, distinct_authors, "
        f"top_dirs: [[top_dir, event_count, distinct_commits]...]}}` ordered by event_count desc then top_dir asc."
    )
    return _build_streaming_task_record(
        task_id=task_id,
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        data_rel=f"data/{fname}",
        data_bytes=full_bytes,
        data_kind_hint="sqlite",
        prompt_body=prompt,
        gold_py=gold_py,
        neg_py=neg_py,
        case_specs=cases,
        out_dir=out_dir,
    )


def _make_tsv_churn_task(slug: str, task_id: str, out_dir: Path) -> dict[str, Any]:
    repo_dir, prov, lic_text = _clone_blobless_git_repo(slug, out_dir=out_dir)
    commits = _extract_real_git_commits(repo_dir, max_commits=22000)
    rows = ["sha\tdate\tmonth\tauthor\tpath\text\tstatus"]
    acc = len(rows[0]) + 1
    for c in commits:
        for fpath, st in c["files"]:
            ext = Path(fpath).suffix.lower() or "<none>"
            clean_a = c["author"].replace("\t", " ")
            clean_p = fpath.replace("\t", " ")
            ln = f"{c['sha']}\t{c['date']}\t{c['month']}\t{clean_a}\t{clean_p}\t{ext}\t{st}"
            if acc + len(ln.encode("utf-8")) > 9_000_000 and acc >= 5_000_000:
                break
            rows.append(ln)
            acc += len(ln.encode("utf-8")) + 1
        if acc >= 9_000_000:
            break
    full_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    if len(full_bytes) < MIN_ARTIFACT_BYTES:
        raise RuntimeError(f"{slug}: TSV too small ({len(full_bytes)} bytes)")
    sub_bytes = full_bytes
    if len(full_bytes) > 5_000_000:
        sub_rows = [rows[0]]
        sacc = len(rows[0]) + 1
        for ln in rows[1:]:
            sub_rows.append(ln)
            sacc += len(ln.encode("utf-8")) + 1
            if sacc >= 2_100_000:
                break
        sub_bytes = ("\n".join(sub_rows) + "\n").encode("utf-8")

    gold_py = (
        "import collections, csv, json, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "path = req['file']\n"
        "ext_filter = req.get('ext') or ''\n"
        "status_filter = req.get('status') or ''\n"
        "top_k = int(req.get('top_k', 5))\n"
        "total_rows = 0\n"
        "matched_rows = 0\n"
        "by_status = collections.Counter()\n"
        "by_ext = collections.Counter()\n"
        "by_file = collections.Counter()\n"
        "with open(path, 'r', encoding='utf-8', errors='replace', newline='') as fh:\n"
        "    reader = csv.DictReader(fh, delimiter='\\t')\n"
        "    for r in reader:\n"
        "        total_rows += 1\n"
        "        ext = r['ext']\n"
        "        st = r['status']\n"
        "        if ext_filter and ext != ext_filter:\n"
        "            continue\n"
        "        if status_filter and st != status_filter:\n"
        "            continue\n"
        "        matched_rows += 1\n"
        "        by_status[st] += 1\n"
        "        by_ext[ext] += 1\n"
        "        by_file[r['path']] += 1\n"
        "out = {\n"
        "    'total_rows': total_rows,\n"
        "    'matched_rows': matched_rows,\n"
        "    'by_status': dict(sorted(by_status.items())),\n"
        "    'top_exts': [[e, c] for e, c in sorted(by_ext.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
        "    'top_files': [[p, c] for p, c in sorted(by_file.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
        "}\n"
        "print(json.dumps(out, sort_keys=True))\n"
    )
    neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_rows': 0, 'matched_rows': 0, 'by_status': {}, 'top_exts': [], 'top_files': []}))\n"
    fname = f"{slug.split('/')[-1]}_changes.tsv"
    cases = [
        ([], json.dumps({"file": fname, "ext": "", "status": "M", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "ext": "", "status": "A", "top_k": 4}).encode(), sub_bytes),
        ([], json.dumps({"file": fname, "ext": "", "status": "", "top_k": 5}).encode(), full_bytes),
        ([], json.dumps({"file": fname, "ext": "", "status": "D", "top_k": 6}).encode(), sub_bytes),
    ]
    prompt = (
        f"Inspect the {len(full_bytes) / 1e6:.2f} MB real upstream TSV file-change dataset from `{slug}` ({prov['license']}) "
        f"at `src://data/{fname}` via `artifact.inspect` and parallel cursor-batched `artifact.slice`, save schema notes "
        f"to `scratch://` and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. "
        f"Stdin is JSON `{{file, ext, status, top_k}}`. Columns are `sha, date, month, author, path, ext, status`. "
        f"Filter rows matching `ext` and `status` (when non-empty) and emit JSON "
        f"`{{total_rows, matched_rows, by_status: {{st: count}}, top_exts: [[ext, count]...], top_files: [[path, count]...]}}`."
    )
    return _build_streaming_task_record(
        task_id=task_id,
        slug=slug,
        prov=prov,
        lic_text=lic_text,
        data_rel=f"data/{fname}",
        data_bytes=full_bytes,
        data_kind_hint="tsv",
        prompt_body=prompt,
        gold_py=gold_py,
        neg_py=neg_py,
        case_specs=cases,
        out_dir=out_dir,
    )


def _build_direct_dataset_tasks(out_dir: Path) -> list[tuple[str, Any]]:
    """Return list of `(task_id, callable)` for diverse direct real-OSS dataset tasks."""

    def _task_cities_json() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("lutangar/cities.json", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        full_bytes = (repo_dir / "cities.json").read_bytes()
        data = json.loads(full_bytes.decode("utf-8"))
        sub_bytes = json.dumps(data[:22000], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        gold_py = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "min_lat = float(req.get('min_lat', -90.0))\n"
            "max_lat = float(req.get('max_lat', 90.0))\n"
            "country_filter = req.get('country') or ''\n"
            "top_k = int(req.get('top_k', 5))\n"
            "with open(req['file'], 'r', encoding='utf-8') as fh:\n"
            "    items = json.load(fh)\n"
            "total = len(items)\n"
            "matched = 0\n"
            "lat_sum = 0.0\n"
            "countries = collections.Counter()\n"
            "for it in items:\n"
            "    cc = str(it.get('country') or '')\n"
            "    lat = float(it['lat'])\n"
            "    if country_filter and cc != country_filter:\n"
            "        continue\n"
            "    if not (min_lat <= lat <= max_lat):\n"
            "        continue\n"
            "    matched += 1\n"
            "    lat_sum += lat\n"
            "    countries[cc] += 1\n"
            "out = {\n"
            "    'total_cities': total,\n"
            "    'matched_cities': matched,\n"
            "    'mean_lat': round(lat_sum / matched, 4) if matched else 0.0,\n"
            "    'top_countries': [[c, n] for c, n in sorted(countries.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_cities': 0, 'matched_cities': 0, 'mean_lat': 0.0, 'top_countries': []}))\n"
        cases = [
            ([], json.dumps({"file": "cities.json", "min_lat": 40.0, "max_lat": 60.0, "country": "", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "cities.json", "min_lat": -40.0, "max_lat": 40.0, "country": "", "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": "cities.json", "min_lat": 0.0, "max_lat": 90.0, "country": "US", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "cities.json", "min_lat": 30.0, "max_lat": 55.0, "country": "DE", "top_k": 3}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-cities-20mb-json",
            slug="lutangar/cities.json",
            prov=prov,
            lic_text=lic,
            data_rel="data/cities.json",
            data_bytes=full_bytes,
            data_kind_hint="json_array",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS world cities JSON array at `src://data/cities.json` "
                "using out-of-core `artifact.inspect` and batched `artifact.slice`, save schema notes to `scratch://` "
                "and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON "
                "`{file, min_lat, max_lat, country, top_k}`. Filter entries with `min_lat <= float(lat) <= max_lat` "
                "(and matching `country` when non-empty) and emit JSON `{total_cities, matched_cities, mean_lat (rounded to 4 decimals), "
                "top_countries: [[country, count]...]}` sorted by count desc then country asc."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_words_json() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("words/an-array-of-english-words", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        full_bytes = (repo_dir / "index.json").read_bytes()
        gold_py = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "suffix = req['suffix'].lower()\n"
            "min_len = int(req.get('min_len', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "with open(req['file'], 'r', encoding='utf-8') as fh:\n"
            "    words = json.load(fh)\n"
            "matched = 0\n"
            "longest = ''\n"
            "first_letters = collections.Counter()\n"
            "lengths = collections.Counter()\n"
            "for w in words:\n"
            "    lw = w.lower()\n"
            "    if lw.endswith(suffix) and len(lw) >= min_len:\n"
            "        matched += 1\n"
            "        first_letters[lw[0]] += 1\n"
            "        lengths[len(lw)] += 1\n"
            "        if len(lw) > len(longest) or (len(lw) == len(longest) and lw < longest):\n"
            "            longest = lw\n"
            "out = {\n"
            "    'total_words': len(words),\n"
            "    'matched_words': matched,\n"
            "    'longest_word': longest,\n"
            "    'top_first_letters': [[k, c] for k, c in sorted(first_letters.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'top_lengths': [[k, c] for k, c in sorted(lengths.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_words': 0, 'matched_words': 0, 'longest_word': '', 'top_first_letters': [], 'top_lengths': []}))\n"
        cases = [
            ([], json.dumps({"file": "english_words.json", "suffix": "tion", "min_len": 8, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "english_words.json", "suffix": "ing", "min_len": 10, "top_k": 4}).encode(), full_bytes),
            ([], json.dumps({"file": "english_words.json", "suffix": "ology", "min_len": 7, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "english_words.json", "suffix": "ness", "min_len": 9, "top_k": 5}).encode(), full_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-english-words-json",
            slug="words/an-array-of-english-words",
            prov=prov,
            lic_text=lic,
            data_rel="data/english_words.json",
            data_bytes=full_bytes,
            data_kind_hint="json_array",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS JSON lexicon at `src://data/english_words.json` "
                "using `artifact.inspect` and cursor-batched `artifact.slice`, persist notes to `scratch://` and `scratch.mem`, "
                "compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON `{file, suffix, min_len, top_k}`. "
                "Filter words (lowercased) ending with `suffix` and `len >= min_len` and emit JSON "
                "`{total_words, matched_words, longest_word (tie-break lexicographically smallest), "
                "top_first_letters: [[ch, count]...], top_lengths: [[len, count]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_movies_json() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("prust/wikipedia-movie-data", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        full_bytes = (repo_dir / "movies.json").read_bytes()
        data = json.loads(full_bytes.decode("utf-8"))
        if len(full_bytes) > 14_000_000:
            data = data[:24000]
            full_bytes = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        sub_bytes = json.dumps(data[:6000], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        gold_py = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "min_year = int(req.get('min_year', 0))\n"
            "max_year = int(req.get('max_year', 9999))\n"
            "genre_filter = req.get('genre') or ''\n"
            "top_k = int(req.get('top_k', 5))\n"
            "with open(req['file'], 'r', encoding='utf-8') as fh:\n"
            "    items = json.load(fh)\n"
            "matched = 0\n"
            "genres = collections.Counter()\n"
            "decades = collections.Counter()\n"
            "for m in items:\n"
            "    yr = int(m.get('year') or 0)\n"
            "    gs = m.get('genres') or []\n"
            "    if not (min_year <= yr <= max_year):\n"
            "        continue\n"
            "    if genre_filter and genre_filter not in gs:\n"
            "        continue\n"
            "    matched += 1\n"
            "    decades[str((yr // 10) * 10)] += 1\n"
            "    for g in gs:\n"
            "        genres[str(g)] += 1\n"
            "out = {\n"
            "    'total_movies': len(items),\n"
            "    'matched_movies': matched,\n"
            "    'by_decade': dict(sorted(decades.items())),\n"
            "    'top_genres': [[g, c] for g, c in sorted(genres.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_movies': 0, 'matched_movies': 0, 'by_decade': {}, 'top_genres': []}))\n"
        cases = [
            ([], json.dumps({"file": "movies.json", "min_year": 1990, "max_year": 2025, "genre": "", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "movies.json", "min_year": 1900, "max_year": 1980, "genre": "Drama", "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": "movies.json", "min_year": 2000, "max_year": 2025, "genre": "Comedy", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "movies.json", "min_year": 1950, "max_year": 2000, "genre": "", "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-wikipedia-movies-json",
            slug="prust/wikipedia-movie-data",
            prov=prov,
            lic_text=lic,
            data_rel="data/movies.json",
            data_bytes=full_bytes,
            data_kind_hint="json_array",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS Wikipedia movie catalog JSON at `src://data/movies.json` "
                "using `artifact.inspect` and batched `artifact.slice`, persist schema notes in `scratch://` and `scratch.mem`, "
                "compact with `context.handover`, and implement `dst://main.py`. Stdin is JSON `{file, min_year, max_year, genre, top_k}`. "
                "Filter movies with `min_year <= year <= max_year` (and `genre in genres` when non-empty) and emit JSON "
                "`{total_movies, matched_movies, by_decade: {decade_str: count}, top_genres: [[genre, count]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_us_cities_csv() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("kelvins/US-Cities-Database", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        csv_p = repo_dir / "csv/us_cities.csv"
        if not csv_p.is_file():
            csv_cands = sorted(repo_dir.rglob("*.csv"))
            csv_p = csv_cands[0]
        full_bytes = csv_p.read_bytes()
        gold_py = (
            "import collections, csv, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "state_code = (req.get('state_code') or '').upper()\n"
            "min_lat = float(req.get('min_lat', -90.0))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "counties = collections.Counter()\n"
            "states = collections.Counter()\n"
            "with open(req['file'], 'r', encoding='utf-8', errors='replace', newline='') as fh:\n"
            "    reader = csv.DictReader(fh)\n"
            "    for r in reader:\n"
            "        total += 1\n"
            "        sc = (r.get('STATE_CODE') or '').strip().upper()\n"
            "        lat = float(r.get('LATITUDE') or 0.0)\n"
            "        if state_code and sc != state_code:\n"
            "            continue\n"
            "        if lat < min_lat:\n"
            "            continue\n"
            "        matched += 1\n"
            "        states[sc] += 1\n"
            "        counties[(r.get('COUNTY') or '').strip()] += 1\n"
            "out = {\n"
            "    'total_rows': total,\n"
            "    'matched_rows': matched,\n"
            "    'top_states': [[s, c] for s, c in sorted(states.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'top_counties': [[k, c] for k, c in sorted(counties.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_rows': 0, 'matched_rows': 0, 'top_states': [], 'top_counties': []}))\n"
        cases = [
            ([], json.dumps({"file": "us_cities.csv", "state_code": "CA", "min_lat": 34.0, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "us_cities.csv", "state_code": "TX", "min_lat": 29.0, "top_k": 4}).encode(), full_bytes),
            ([], json.dumps({"file": "us_cities.csv", "state_code": "", "min_lat": 42.0, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "us_cities.csv", "state_code": "NY", "min_lat": 40.0, "top_k": 5}).encode(), full_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-us-cities-csv",
            slug="kelvins/US-Cities-Database",
            prov=prov,
            lic_text=lic,
            data_rel="data/us_cities.csv",
            data_bytes=full_bytes,
            data_kind_hint="csv",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS US Cities CSV at `src://data/us_cities.csv` via "
                "`artifact.inspect` and batched `artifact.slice`, save schema notes to `scratch://` and `scratch.mem`, "
                "compact with `context.handover`, and implement `dst://main.py`. Stdin is JSON `{file, state_code, min_lat, top_k}`. "
                "Stream CSV rows (matching `STATE_CODE` when non-empty and `float(LATITUDE) >= min_lat`) and emit JSON "
                "`{total_rows, matched_rows, top_states: [[state_code, count]...], top_counties: [[county, count]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_tldr_tar() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("tldr-pages/tldr", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        pages_dir = repo_dir / "pages"
        md_paths = sorted(p for p in pages_dir.rglob("*.md") if not BUG_COMMENT_RE.search(p.read_text("utf-8", errors="ignore")))
        full_bytes = _pack_tar_from_paths(pages_dir, md_paths, max_bytes=9_000_000)
        sub_bytes = _pack_tar_from_paths(pages_dir, md_paths[: len(md_paths) // 2], max_bytes=3_000_000) if len(full_bytes) > 5_000_000 else full_bytes
        gold_py = (
            "import collections, json, sys, tarfile\n"
            "req = json.loads(sys.stdin.read())\n"
            "plat_filter = req.get('platform') or ''\n"
            "min_examples = int(req.get('min_examples', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total_pages = 0\n"
            "matched_pages = 0\n"
            "total_examples = 0\n"
            "by_plat = collections.Counter()\n"
            "largest = []\n"
            "with tarfile.open(req['file'], 'r:') as tf:\n"
            "    for m in tf:\n"
            "        if not m.isfile():\n"
            "            continue\n"
            "        total_pages += 1\n"
            "        plat = m.name.split('/', 1)[0]\n"
            "        if plat_filter and plat != plat_filter:\n"
            "            continue\n"
            "        txt = tf.extractfile(m).read().decode('utf-8', errors='replace')\n"
            "        ex_cnt = sum(1 for ln in txt.splitlines() if ln.startswith('`') and ln.endswith('`'))\n"
            "        if ex_cnt < min_examples:\n"
            "            continue\n"
            "        matched_pages += 1\n"
            "        total_examples += ex_cnt\n"
            "        by_plat[plat] += 1\n"
            "        largest.append((ex_cnt, m.name))\n"
            "largest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'total_pages': total_pages,\n"
            "    'matched_pages': matched_pages,\n"
            "    'total_examples': total_examples,\n"
            "    'by_platform': dict(sorted(by_plat.items())),\n"
            "    'top_pages_by_examples': [[n, c] for c, n in largest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_pages': 0, 'matched_pages': 0, 'total_examples': 0, 'by_platform': {}, 'top_pages_by_examples': []}))\n"
        cases = [
            ([], json.dumps({"file": "tldr_pages.tar", "platform": "common", "min_examples": 4, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "tldr_pages.tar", "platform": "linux", "min_examples": 3, "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": "tldr_pages.tar", "platform": "", "min_examples": 6, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "tldr_pages.tar", "platform": "osx", "min_examples": 2, "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-tldr-pages-tar",
            slug="tldr-pages/tldr",
            prov=prov,
            lic_text=lic,
            data_rel="data/tldr_pages.tar",
            data_bytes=full_bytes,
            data_kind_hint="tar_archive",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS POSIX tar archive of tldr markdown manpages at "
                "`src://data/tldr_pages.tar` via `artifact.inspect` and hex `artifact.slice`, save schema notes to `scratch://` "
                "and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON "
                "`{file, platform, min_examples, top_k}`. Count command-example lines starting AND ending with backtick `` ` ``, "
                "filter by top-level directory `platform` (when non-empty) and `examples >= min_examples`, and emit JSON "
                "`{total_pages, matched_pages, total_examples, by_platform: {plat: count}, top_pages_by_examples: [[name, count]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_schemastore_tar() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("SchemaStore/schemastore", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        sroot = repo_dir / "src/schemas/json"
        jpaths = sorted(p for p in sroot.glob("*.json") if p.stat().st_size < 500_000)
        clean_paths = []
        for p in jpaths:
            raw = p.read_text("utf-8", errors="replace")
            if BUG_COMMENT_RE.search(raw):
                continue
            try:
                json.loads(raw)
                clean_paths.append(p)
            except Exception:
                continue
        full_bytes = _pack_tar_from_paths(sroot, clean_paths, max_bytes=10_000_000)
        sub_bytes = _pack_tar_from_paths(sroot, clean_paths[: max(50, len(clean_paths) // 3)], max_bytes=3_000_000)
        gold_py = (
            "import collections, json, sys, tarfile\n"
            "req = json.loads(sys.stdin.read())\n"
            "min_props = int(req.get('min_props', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "total_props = 0\n"
            "drafts = collections.Counter()\n"
            "largest = []\n"
            "with tarfile.open(req['file'], 'r:') as tf:\n"
            "    for m in tf:\n"
            "        if not m.isfile():\n"
            "            continue\n"
            "        total += 1\n"
            "        obj = json.loads(tf.extractfile(m).read().decode('utf-8'))\n"
            "        if not isinstance(obj, dict):\n"
            "            continue\n"
            "        props = obj.get('properties')\n"
            "        pc = len(props) if isinstance(props, dict) else 0\n"
            "        if pc < min_props:\n"
            "            continue\n"
            "        matched += 1\n"
            "        total_props += pc\n"
            "        draft = str(obj.get('$schema') or '<none>')\n"
            "        drafts[draft] += 1\n"
            "        largest.append((pc, m.name))\n"
            "largest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'total_schemas': total,\n"
            "    'matched_schemas': matched,\n"
            "    'total_top_properties': total_props,\n"
            "    'top_drafts': [[d, c] for d, c in sorted(drafts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'top_schemas_by_props': [[n, c] for c, n in largest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_schemas': 0, 'matched_schemas': 0, 'total_top_properties': 0, 'top_drafts': [], 'top_schemas_by_props': []}))\n"
        cases = [
            ([], json.dumps({"file": "schemastore.tar", "min_props": 5, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "schemastore.tar", "min_props": 1, "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": "schemastore.tar", "min_props": 15, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "schemastore.tar", "min_props": 10, "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-schemastore-tar",
            slug="SchemaStore/schemastore",
            prov=prov,
            lic_text=lic,
            data_rel="data/schemastore.tar",
            data_bytes=full_bytes,
            data_kind_hint="tar_archive",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS POSIX tar archive of JSON Schemas at "
                "`src://data/schemastore.tar` via `artifact.inspect` and hex `artifact.slice`, save schema notes to "
                "`scratch://` and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. "
                "Stdin is JSON `{file, min_props, top_k}`. Parse each JSON Schema member, count top-level `properties` "
                "(0 if absent/non-dict), filter `props >= min_props`, and emit JSON `{total_schemas, matched_schemas, "
                "total_top_properties, top_drafts: [[$schema_or_none, count]...], top_schemas_by_props: [[name, props]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_svg_tar(slug: str, task_id: str, subdir: str) -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local(slug, depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        base = repo_dir / subdir
        svgs = sorted(p for p in base.rglob("*.svg") if p.stat().st_size < 200_000)
        full_bytes = _pack_tar_from_paths(base, svgs, max_bytes=8_000_000)
        sub_bytes = _pack_tar_from_paths(base, svgs[: max(200, len(svgs) // 3)], max_bytes=2_600_000) if len(full_bytes) > 4_500_000 else full_bytes
        fname = f"{slug.split('/')[-1]}_svg.tar"
        gold_py = (
            "import collections, json, re, sys, tarfile\n"
            "req = json.loads(sys.stdin.read())\n"
            "min_paths = int(req.get('min_paths', 1))\n"
            "name_prefix = req.get('name_prefix') or ''\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "sum_bytes = 0\n"
            "sum_paths = 0\n"
            "by_first = collections.Counter()\n"
            "most_complex = []\n"
            "tag_re = re.compile(r'<(?:path|circle|rect|line|polygon|polyline|ellipse)\\b')\n"
            "with tarfile.open(req['file'], 'r:') as tf:\n"
            "    for m in tf:\n"
            "        if not m.isfile():\n"
            "            continue\n"
            "        total += 1\n"
            "        base = m.name.rsplit('/', 1)[-1]\n"
            "        if name_prefix and not base.startswith(name_prefix):\n"
            "            continue\n"
            "        txt = tf.extractfile(m).read().decode('utf-8', errors='replace')\n"
            "        pc = len(tag_re.findall(txt))\n"
            "        if pc < min_paths:\n"
            "            continue\n"
            "        matched += 1\n"
            "        sum_bytes += int(m.size)\n"
            "        sum_paths += pc\n"
            "        by_first[base[0].lower() if base else '_'] += 1\n"
            "        most_complex.append((pc, int(m.size), m.name))\n"
            "most_complex.sort(key=lambda x: (-x[0], -x[1], x[2]))\n"
            "out = {\n"
            "    'total_svgs': total,\n"
            "    'matched_svgs': matched,\n"
            "    'matched_bytes': sum_bytes,\n"
            "    'total_primitives': sum_paths,\n"
            "    'top_first_chars': [[k, c] for k, c in sorted(by_first.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'most_complex': [[n, pc, sz] for pc, sz, n in most_complex[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_svgs': 0, 'matched_svgs': 0, 'matched_bytes': 0, 'total_primitives': 0, 'top_first_chars': [], 'most_complex': []}))\n"
        cases = [
            ([], json.dumps({"file": fname, "min_paths": 2, "name_prefix": "", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "min_paths": 1, "name_prefix": "a", "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": fname, "min_paths": 4, "name_prefix": "", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "min_paths": 1, "name_prefix": "c", "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id=task_id,
            slug=slug,
            prov=prov,
            lic_text=lic,
            data_rel=f"data/{fname}",
            data_bytes=full_bytes,
            data_kind_hint="tar_archive",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS POSIX tar archive of SVG icons from `{slug}` ({prov['license']}) "
                f"at `src://data/{fname}` via `artifact.inspect` and hex `artifact.slice`, save schema notes to `scratch://` "
                "and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON "
                "`{file, min_paths, name_prefix, top_k}`. Count SVG geometry primitive tags "
                "(`<path`, `<circle`, `<rect`, `<line`, `<polygon`, `<polyline`, `<ellipse`), filter by basename prefix and "
                "`primitives >= min_paths`, and emit JSON `{total_svgs, matched_svgs, matched_bytes, total_primitives, "
                "top_first_chars: [[ch, count]...], most_complex: [[name, primitives, bytes]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_geojson_natural_earth() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("martynafford/natural-earth-geojson", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        # Pick largest 2MB-12MB real .json/.geojson file
        cands = sorted(
            (p.stat().st_size, p)
            for p in repo_dir.rglob("*.json")
            if MIN_ARTIFACT_BYTES <= p.stat().st_size <= 14_000_000
        )
        if not cands:
            raise RuntimeError("natural-earth-geojson: no 2MB-14MB geojson file found")
        chosen = cands[-1][1]
        full_bytes = chosen.read_bytes()
        obj = json.loads(full_bytes.decode("utf-8"))
        feats = obj.get("features") or []
        sub_obj = {**obj, "features": feats[: max(20, len(feats) // 3)]}
        sub_bytes = json.dumps(sub_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        fname = "natural_earth.geojson"
        gold_py = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "geom_filter = req.get('geom_type') or ''\n"
            "min_vertices = int(req.get('min_vertices', 0))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "def count_pts(coords):\n"
            "    if not isinstance(coords, list) or not coords:\n"
            "        return 0\n"
            "    if isinstance(coords[0], (int, float)):\n"
            "        return 1\n"
            "    return sum(count_pts(c) for c in coords)\n"
            "with open(req['file'], 'r', encoding='utf-8') as fh:\n"
            "    fc = json.load(fh)\n"
            "feats = fc.get('features') or []\n"
            "matched = 0\n"
            "total_verts = 0\n"
            "by_type = collections.Counter()\n"
            "heaviest = []\n"
            "for idx, f in enumerate(feats):\n"
            "    g = f.get('geometry') or {}\n"
            "    gt = str(g.get('type') or '')\n"
            "    if geom_filter and gt != geom_filter:\n"
            "        continue\n"
            "    vc = count_pts(g.get('coordinates') or [])\n"
            "    if vc < min_vertices:\n"
            "        continue\n"
            "    matched += 1\n"
            "    total_verts += vc\n"
            "    by_type[gt] += 1\n"
            "    props = f.get('properties') or {}\n"
            "    label = str(props.get('name') or props.get('NAME') or props.get('ADMIN') or f'feature_{idx}')\n"
            "    heaviest.append((vc, label))\n"
            "heaviest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'total_features': len(feats),\n"
            "    'matched_features': matched,\n"
            "    'total_vertices': total_verts,\n"
            "    'by_geom_type': dict(sorted(by_type.items())),\n"
            "    'top_features': [[lbl, vc] for vc, lbl in heaviest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_features': 0, 'matched_features': 0, 'total_vertices': 0, 'by_geom_type': {}, 'top_features': []}))\n"
        cases = [
            ([], json.dumps({"file": fname, "geom_type": "", "min_vertices": 50, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "geom_type": "", "min_vertices": 10, "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": fname, "geom_type": "", "min_vertices": 500, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "geom_type": "", "min_vertices": 0, "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-natural-earth-geojson",
            slug="martynafford/natural-earth-geojson",
            prov=prov,
            lic_text=lic,
            data_rel=f"data/{fname}",
            data_bytes=full_bytes,
            data_kind_hint="geojson",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS Natural Earth GeoJSON FeatureCollection at "
                f"`src://data/{fname}` via `artifact.inspect` and cursor-batched `artifact.slice`, save schema notes "
                "to `scratch://` and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. "
                "Stdin is JSON `{file, geom_type, min_vertices, top_k}`. Count coordinate vertices recursively in each "
                "feature geometry, filter by `geom_type` (when non-empty) and `vertices >= min_vertices`, and emit JSON "
                "`{total_features, matched_features, total_vertices, by_geom_type: {type: count}, top_features: [[label, vertices]...]}` "
                "(label = `properties.name or properties.NAME or properties.ADMIN or f'feature_{idx}'`)."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_loghub_logs() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("logpai/loghub", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        # Concatenate all real upstream *.log files into one clean ~2.5-6 MB real multi-system log stream
        log_files = sorted(repo_dir.rglob("*.log"))
        chunks: list[str] = []
        for lf in log_files:
            rel = lf.relative_to(repo_dir).as_posix()
            sys_name = rel.split("/", 1)[0]
            txt = lf.read_text("utf-8", errors="replace")
            for ln in txt.splitlines():
                if not ln.strip() or BUG_COMMENT_RE.search(ln):
                    continue
                chunks.append(f"[{sys_name}] {ln}")
        full_text = "\n".join(chunks) + "\n"
        full_bytes = full_text.encode("utf-8")
        if len(full_bytes) < MIN_ARTIFACT_BYTES:
            raise RuntimeError(f"loghub: combined logs too small ({len(full_bytes)} bytes)")
        gold_py = (
            "import collections, json, re, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "system_filter = req.get('system') or ''\n"
            "keyword = (req.get('keyword') or '').lower()\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "by_sys = collections.Counter()\n"
            "by_level = collections.Counter()\n"
            "lvl_re = re.compile(r'\\b(ERROR|WARN|WARNING|INFO|FATAL|DEBUG|NOTICE|CRITICAL)\\b', re.I)\n"
            "with open(req['file'], 'r', encoding='utf-8', errors='replace') as fh:\n"
            "    for raw in fh:\n"
            "        ln = raw.rstrip('\\r\\n')\n"
            "        if not ln.startswith('['):\n"
            "            continue\n"
            "        end = ln.find(']')\n"
            "        if end < 0:\n"
            "            continue\n"
            "        total += 1\n"
            "        sname = ln[1:end]\n"
            "        body = ln[end + 1:].strip()\n"
            "        if system_filter and sname != system_filter:\n"
            "            continue\n"
            "        if keyword and keyword not in body.lower():\n"
            "            continue\n"
            "        matched += 1\n"
            "        by_sys[sname] += 1\n"
            "        m = lvl_re.search(body)\n"
            "        by_level[m.group(1).upper() if m else 'OTHER'] += 1\n"
            "out = {\n"
            "    'total_lines': total,\n"
            "    'matched_lines': matched,\n"
            "    'top_systems': [[s, c] for s, c in sorted(by_sys.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'by_level': dict(sorted(by_level.items())),\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_lines': 0, 'matched_lines': 0, 'top_systems': [], 'by_level': {}}))\n"
        fname = "loghub_combined.log"
        cases = [
            ([], json.dumps({"file": fname, "system": "", "keyword": "error", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "system": "HDFS", "keyword": "", "top_k": 4}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "system": "", "keyword": "fail", "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "system": "", "keyword": "block", "top_k": 5}).encode(), full_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-loghub-systems-log",
            slug="logpai/loghub",
            prov=prov,
            lic_text=lic,
            data_rel=f"data/{fname}",
            data_bytes=full_bytes,
            data_kind_hint="text_log",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS multi-system log stream from `logpai/loghub` at "
                f"`src://data/{fname}` via `artifact.inspect` and batched `artifact.slice`, save schema notes to `scratch://` "
                "and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON "
                "`{file, system, keyword, top_k}`. Each line is `[<system>] <body>`. Filter by `system` (when non-empty) and "
                "case-insensitive `keyword` substring in body; extract first severity token "
                "`ERROR|WARN|WARNING|INFO|FATAL|DEBUG|NOTICE|CRITICAL` (else `OTHER`) and emit JSON "
                "`{total_lines, matched_lines, top_systems: [[system, count]...], by_level: {level: count}}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_adambom_dict() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("adambom/dictionary", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        full_bytes = (repo_dir / "dictionary.json").read_bytes()
        obj = json.loads(full_bytes.decode("utf-8"))
        keys = sorted(obj.keys())
        sub_obj = {k: obj[k] for k in keys[: max(8000, len(keys) // 4)]}
        sub_bytes = json.dumps(sub_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        gold_py = (
            "import collections, json, sys\n"
            "req = json.loads(sys.stdin.read())\n"
            "prefix = req.get('prefix', '').upper()\n"
            "min_def_len = int(req.get('min_def_len', 0))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "with open(req['file'], 'r', encoding='utf-8') as fh:\n"
            "    d = json.load(fh)\n"
            "matched = 0\n"
            "total_def_chars = 0\n"
            "by_len = collections.Counter()\n"
            "longest = []\n"
            "for word, defn in d.items():\n"
            "    w = str(word).upper()\n"
            "    ds = str(defn)\n"
            "    if prefix and not w.startswith(prefix):\n"
            "        continue\n"
            "    if len(ds) < min_def_len:\n"
            "        continue\n"
            "    matched += 1\n"
            "    total_def_chars += len(ds)\n"
            "    by_len[len(w)] += 1\n"
            "    longest.append((len(ds), w))\n"
            "longest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'total_entries': len(d),\n"
            "    'matched_entries': matched,\n"
            "    'total_def_chars': total_def_chars,\n"
            "    'top_word_lengths': [[ln, c] for ln, c in sorted(by_len.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]],\n"
            "    'longest_definitions': [[w, ln] for ln, w in longest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_entries': 0, 'matched_entries': 0, 'total_def_chars': 0, 'top_word_lengths': [], 'longest_definitions': []}))\n"
        cases = [
            ([], json.dumps({"file": "dictionary.json", "prefix": "PRO", "min_def_len": 100, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "dictionary.json", "prefix": "A", "min_def_len": 200, "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": "dictionary.json", "prefix": "BIO", "min_def_len": 50, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": "dictionary.json", "prefix": "CO", "min_def_len": 150, "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-webster-dictionary-json",
            slug="adambom/dictionary",
            prov=prov,
            lic_text=lic,
            data_rel="data/dictionary.json",
            data_bytes=full_bytes,
            data_kind_hint="json_object",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS English dictionary JSON object at `src://data/dictionary.json` "
                "using `artifact.inspect` and batched `artifact.slice`, save schema notes to `scratch://` and `scratch.mem`, "
                "compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON `{file, prefix, min_def_len, top_k}`. "
                "Filter entries whose uppercased word starts with `prefix.upper()` and `len(definition) >= min_def_len` and emit JSON "
                "`{total_entries, matched_entries, total_def_chars, top_word_lengths: [[len, count]...], longest_definitions: [[word, def_len]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    def _task_otel_tar() -> dict[str, Any]:
        repo_dir, prov = clone_oss_repo_local("open-telemetry/semantic-conventions", depth=1, out_dir=out_dir)
        lic = find_license_text(repo_dir)
        base = repo_dir / "model"
        if not base.is_dir():
            base = repo_dir
        ypaths = sorted(p for p in base.rglob("*.yaml") if not BUG_COMMENT_RE.search(p.read_text("utf-8", errors="ignore")))
        # Also include markdown docs if model/*.yaml alone < 2 MB
        if sum(p.stat().st_size for p in ypaths) < MIN_ARTIFACT_BYTES:
            ypaths = sorted(
                p for p in repo_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".md")
                and not BUG_COMMENT_RE.search(p.read_text("utf-8", errors="ignore"))
            )
            base = repo_dir
        full_bytes = _pack_tar_from_paths(base, ypaths, max_bytes=8_000_000)
        sub_bytes = _pack_tar_from_paths(base, ypaths[: max(100, len(ypaths) // 2)], max_bytes=2_600_000) if len(full_bytes) > 4_500_000 else full_bytes
        fname = "otel_semconv.tar"
        gold_py = (
            "import collections, json, sys, tarfile\n"
            "req = json.loads(sys.stdin.read())\n"
            "ext_filter = req.get('ext') or ''\n"
            "min_lines = int(req.get('min_lines', 1))\n"
            "top_k = int(req.get('top_k', 5))\n"
            "total = 0\n"
            "matched = 0\n"
            "sum_lines = 0\n"
            "by_dir = collections.Counter()\n"
            "largest = []\n"
            "with tarfile.open(req['file'], 'r:') as tf:\n"
            "    for m in tf:\n"
            "        if not m.isfile():\n"
            "            continue\n"
            "        total += 1\n"
            "        if ext_filter and not m.name.endswith(ext_filter):\n"
            "            continue\n"
            "        lines = tf.extractfile(m).read().decode('utf-8', errors='replace').splitlines()\n"
            "        lc = len(lines)\n"
            "        if lc < min_lines:\n"
            "            continue\n"
            "        matched += 1\n"
            "        sum_lines += lc\n"
            "        top_d = m.name.split('/', 1)[0] if '/' in m.name else '.'\n"
            "        by_dir[top_d] += 1\n"
            "        largest.append((lc, m.name))\n"
            "largest.sort(key=lambda x: (-x[0], x[1]))\n"
            "out = {\n"
            "    'total_files': total,\n"
            "    'matched_files': matched,\n"
            "    'total_lines': sum_lines,\n"
            "    'by_top_dir': dict(sorted(by_dir.items())),\n"
            "    'top_files_by_lines': [[n, c] for c, n in largest[:top_k]],\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'total_files': 0, 'matched_files': 0, 'total_lines': 0, 'by_top_dir': {}, 'top_files_by_lines': []}))\n"
        cases = [
            ([], json.dumps({"file": fname, "ext": ".yaml", "min_lines": 20, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "ext": ".md", "min_lines": 30, "top_k": 4}).encode(), sub_bytes),
            ([], json.dumps({"file": fname, "ext": "", "min_lines": 50, "top_k": 5}).encode(), full_bytes),
            ([], json.dumps({"file": fname, "ext": ".yaml", "min_lines": 5, "top_k": 5}).encode(), sub_bytes),
        ]
        return _build_streaming_task_record(
            task_id="fr2-t1b-otel-semconv-tar",
            slug="open-telemetry/semantic-conventions",
            prov=prov,
            lic_text=lic,
            data_rel=f"data/{fname}",
            data_bytes=full_bytes,
            data_kind_hint="tar_archive",
            prompt_body=(
                f"Inspect the {len(full_bytes) / 1e6:.2f} MB real-OSS POSIX tar archive of OpenTelemetry semantic conventions "
                f"at `src://data/{fname}` via `artifact.inspect` and hex `artifact.slice`, save schema notes to `scratch://` "
                "and `scratch.mem`, compact via `context.handover`, and implement `dst://main.py`. Stdin is JSON "
                "`{file, ext, min_lines, top_k}`. Filter regular members matching suffix `ext` (when non-empty) and "
                "`line_count >= min_lines`, and emit JSON `{total_files, matched_files, total_lines, by_top_dir: {dir: count}, "
                "top_files_by_lines: [[name, line_count]...]}`."
            ),
            gold_py=gold_py,
            neg_py=neg_py,
            case_specs=cases,
            out_dir=out_dir,
        )

    return [
        ("fr2-t1b-cities-20mb-json", _task_cities_json),
        ("fr2-t1b-english-words-json", _task_words_json),
        ("fr2-t1b-wikipedia-movies-json", _task_movies_json),
        ("fr2-t1b-us-cities-csv", _task_us_cities_csv),
        ("fr2-t1b-tldr-pages-tar", _task_tldr_tar),
        ("fr2-t1b-schemastore-tar", _task_schemastore_tar),
        ("fr2-t1b-lucide-svg-tar", lambda: _task_svg_tar("lucide-icons/lucide", "fr2-t1b-lucide-svg-tar", "icons")),
        ("fr2-t1b-tabler-svg-tar", lambda: _task_svg_tar("tabler/tabler-icons", "fr2-t1b-tabler-svg-tar", "icons")),
        ("fr2-t1b-simple-icons-svg-tar", lambda: _task_svg_tar("simple-icons/simple-icons", "fr2-t1b-simple-icons-svg-tar", "icons")),
        ("fr2-t1b-natural-earth-geojson", _task_geojson_natural_earth),
        ("fr2-t1b-loghub-systems-log", _task_loghub_logs),
        ("fr2-t1b-webster-dictionary-json", _task_adambom_dict),
        ("fr2-t1b-otel-semconv-tar", _task_otel_tar),
        # Real Git-History .gitlog streams (4 distinct OSS repos)
        ("fr2-t1b-prometheus-gitlog", lambda: _make_gitlog_task("prometheus/prometheus", "fr2-t1b-prometheus-gitlog", out_dir)),
        ("fr2-t1b-caddy-gitlog", lambda: _make_gitlog_task("caddyserver/caddy", "fr2-t1b-caddy-gitlog", out_dir)),
        ("fr2-t1b-helm-gitlog", lambda: _make_gitlog_task("helm/helm", "fr2-t1b-helm-gitlog", out_dir)),
        ("fr2-t1b-gh-cli-gitlog", lambda: _make_gitlog_task("cli/cli", "fr2-t1b-gh-cli-gitlog", out_dir)),
        # Real NDJSON/JSONL commit event streams (4 distinct OSS repos)
        ("fr2-t1b-vue-commits-jsonl", lambda: _make_jsonl_commits_task("vuejs/core", "fr2-t1b-vue-commits-jsonl", out_dir)),
        ("fr2-t1b-svelte-commits-jsonl", lambda: _make_jsonl_commits_task("sveltejs/svelte", "fr2-t1b-svelte-commits-jsonl", out_dir)),
        ("fr2-t1b-bootstrap-commits-jsonl", lambda: _make_jsonl_commits_task("twbs/bootstrap", "fr2-t1b-bootstrap-commits-jsonl", out_dir)),
        ("fr2-t1b-nushell-commits-jsonl", lambda: _make_jsonl_commits_task("nushell/nushell", "fr2-t1b-nushell-commits-jsonl", out_dir)),
        # Real SQLite commit-analytics DBs (4 distinct OSS repos)
        ("fr2-t1b-ruff-git-sqlite", lambda: _make_sqlite_git_task("astral-sh/ruff", "fr2-t1b-ruff-git-sqlite", out_dir)),
        ("fr2-t1b-uv-git-sqlite", lambda: _make_sqlite_git_task("astral-sh/uv", "fr2-t1b-uv-git-sqlite", out_dir)),
        ("fr2-t1b-pydantic-git-sqlite", lambda: _make_sqlite_git_task("pydantic/pydantic", "fr2-t1b-pydantic-git-sqlite", out_dir)),
        ("fr2-t1b-pytest-git-sqlite", lambda: _make_sqlite_git_task("pytest-dev/pytest", "fr2-t1b-pytest-git-sqlite", out_dir)),
        # Real TSV file-churn datasets (3 distinct OSS repos)
        ("fr2-t1b-fastapi-churn-tsv", lambda: _make_tsv_churn_task("fastapi/fastapi", "fr2-t1b-fastapi-churn-tsv", out_dir)),
        ("fr2-t1b-sklearn-churn-tsv", lambda: _make_tsv_churn_task("scikit-learn/scikit-learn", "fr2-t1b-sklearn-churn-tsv", out_dir)),
        ("fr2-t1b-pandas-churn-tsv", lambda: _make_tsv_churn_task("pandas-dev/pandas", "fr2-t1b-pandas-churn-tsv", out_dir)),
        ("fr2-t1b-deno-gitlog", lambda: _make_gitlog_task("denoland/deno", "fr2-t1b-deno-gitlog", out_dir)),
        ("fr2-t1b-duckdb-git-sqlite", lambda: _make_sqlite_git_task("duckdb/duckdb", "fr2-t1b-duckdb-git-sqlite", out_dir)),
    ]


def build_track1b_parallel(
    *,
    out_dir: Path = OUT_DIR,
    target_tasks: int = 24,
    max_workers: int = 6,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Build Track 1B out-of-core tasks in parallel with per-task fault tolerance and JSONL checkpointing."""
    _, _, ckpts_dir = ensure_work_dirs(out_dir)
    ckpt_path = ckpts_dir / "track1b_built.jsonl"

    existing = load_jsonl_checkpoint(ckpt_path) if resume else []
    valid_existing: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    for rec in existing:
        row = rec.get("row") or {}
        tid = row.get("id")
        wtar = (row.get("verifier") or {}).get("workspace_tar_gz")
        if tid and tid not in done_ids and wtar and (REPO_ROOT / wtar).is_file():
            done_ids.add(tid)
            valid_existing.append(rec)

    print(f"[Track 1B] Resumed {len(valid_existing)} built out-of-core tasks.", flush=True)
    if len(valid_existing) >= target_tasks:
        return valid_existing[:target_tasks]

    specs = _build_direct_dataset_tasks(out_dir)
    todo = [(tid, fn) for tid, fn in specs if tid not in done_ids]
    print(f"[Track 1B] Building up to {len(todo)} out-of-core big-data tasks ({max_workers} workers, target={target_tasks})...", flush=True)

    def _run_one(tid: str, fn: Any) -> tuple[str, dict[str, Any] | None, str | None, float]:
        t0 = time.monotonic()
        try:
            rec = fn()
            append_jsonl_checkpoint(ckpt_path, rec)
            return tid, rec, None, round(time.monotonic() - t0, 2)
        except Exception as exc:
            return tid, None, str(exc)[:260], round(time.monotonic() - t0, 2)

    found = len(valid_existing)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, tid, fn) for tid, fn in todo]
        for fut in as_completed(futs):
            tid, rec, err, elapsed = fut.result()
            if rec is not None:
                found += 1
                ab = rec["row"]["artifact_bytes"]
                print(
                    f"      [T1B PASS] {tid:36s} ({ab / 1e6:5.2f} MB, {rec['row']['source_language']:11s}, "
                    f"{rec['row']['oss_repo']}, {elapsed:.1f}s) [{found}/{target_tasks}]",
                    flush=True,
                )
            else:
                print(f"      [T1B SKIP] {tid:36s} ({elapsed:.1f}s): {err}", flush=True)

    final_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rec in load_jsonl_checkpoint(ckpt_path):
        row = rec.get("row") or {}
        tid = row.get("id")
        wtar = (row.get("verifier") or {}).get("workspace_tar_gz")
        if tid and tid not in seen_ids and wtar and (REPO_ROOT / wtar).is_file():
            seen_ids.add(tid)
            final_records.append(rec)
    return final_records
