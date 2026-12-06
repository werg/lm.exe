"""Shared infrastructure for Section 4 Untouched Computational Frontiers.

Supports:
  - Real permissive OSS cloning into `/tmp/frontier-s4-cache` with strict license verification.
  - Comprehensive zero-leakage audit across `real-polyglot-bench-v2`, `wave48`, `wave54`,
    `wave55`, `stage6-frontier-higher-order`, `eval-stage5-operators.py`, and
    `specialist-inputs.json`.
  - Live Bubblewrap `TransformRepoEnv` runner (Tracks 1B, 2, 4, 5) with batched parallel
    `repo.read.requests` and `repo.edit.edits`.
  - Live Bubblewrap `LargeRepoExecLoopEnv` runner (Track 3 ASan/UBSan) with native
    `-fsanitize=address,undefined` positive + negative control verification.
  - Live `causal_concurrency_grader.py` runner (Track 1A) verifying parallel `<tool_call>`
    turns, commutative topological leniency, and strict causal/mutex/barrier/channel failure.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_EXTRA_PATHS = [
    str(Path.home() / ".local" / "bin"),
    str(Path.home() / ".local" / "go" / "bin"),
    str(Path.home() / ".nix-profile" / "bin"),
]
_cur_path = os.environ.get("PATH", "")
_parts = _cur_path.split(os.pathsep) if _cur_path else []
for _ep in reversed(_EXTRA_PATHS):
    if _ep not in _parts and Path(_ep).is_dir():
        _parts.insert(0, _ep)
os.environ["PATH"] = os.pathsep.join(_parts)
os.environ["OMP_NUM_THREADS"] = "1"

from tinker_js.causal_concurrency_grader import (  # noqa: E402
    build_causal_concurrency_dag,
    grade_concurrent_trace,
    grade_messages_against_causal_dag,
)
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from wave54_common import PERMISSIVE_LICENSES, detect_permissive_license  # noqa: E402

CACHE_DIR = Path(os.environ.get("FRONTIER_S4_CACHE", "/tmp/frontier-s4-cache"))
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536

EXTRA_PERMISSIVE_LICENSES = frozenset({"Public-Domain"}) | PERMISSIVE_LICENSES


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def world_digest(files: Mapping[str, bytes] | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="fs4_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def norm_repo_slug(val: Any) -> str:
    if not val:
        return ""
    s = str(val).strip().lower()
    for pfx in ("https://github.com/", "http://github.com/", "github.com/"):
        if s.startswith(pfx):
            s = s[len(pfx):]
    return s.removesuffix(".git").strip("/")


def detect_license_extended(repo_dir: Path) -> tuple[str, str]:
    """Detect permissive license and return `(spdx_like_license, license_text)`."""
    # Check lib/LICENSE first for repos like lz4 where lib/ is pure BSD-2-Clause
    lib_lic = repo_dir / "lib" / "LICENSE"
    if lib_lic.is_file():
        txt = lib_lic.read_text(encoding="utf-8", errors="replace")
        if "redistribution and use in source and binary forms" in txt.lower():
            lic = "BSD-3-Clause" if "neither the name of" in txt.lower() else "BSD-2-Clause"
            return lic, txt

    lic = detect_permissive_license(repo_dir)
    if lic not in PERMISSIVE_LICENSES:
        pkg = repo_dir / "package.json"
        if pkg.is_file():
            try:
                pl = json.loads(pkg.read_text(encoding="utf-8")).get("license", "")
                if isinstance(pl, str) and pl in PERMISSIVE_LICENSES:
                    lic = pl
            except Exception:
                pass
    if lic not in PERMISSIVE_LICENSES:
        # Check README/headers for explicit Public Domain or MIT declaration
        for rel in ("README.md", "README.txt", "README", "base64.c", "poly1305-donna.c"):
            p = repo_dir / rel
            if p.is_file():
                txt = p.read_text(encoding="utf-8", errors="replace")
                low = txt.lower()
                if "mit" in low and "public domain" in low:
                    return "MIT", txt[:4000]
                if "public domain" in low and "gpl" not in low:
                    return "Unlicense", txt[:4000]
    if lic not in EXTRA_PERMISSIVE_LICENSES:
        raise RuntimeError(f"Repository {repo_dir} license {lic!r} is not verified permissive")

    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "LICENSE.BSD",
        "COPYING", "LICENCE", "License.txt", "license.txt", "license",
        "UNLICENSE", "README.md", "README.txt",
    ):
        p = repo_dir / name
        if p.is_file():
            return lic, p.read_text(encoding="utf-8", errors="replace")[:8000]
    return lic, f"Permissive OSS license: {lic}\n"


def ensure_oss_repo(repo_slug: str) -> tuple[Path, dict[str, str], str]:
    """Ensure clean shallow clone of `owner/repo` in `/tmp/frontier-s4-cache` and return `(path, prov, lic_text)`."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / repo_slug.replace("/", "__")
    git_url = f"https://github.com/{repo_slug}.git"
    if not (dest / ".git").exists():
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", git_url, str(dest)],
            check=True,
            timeout=90,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
    ).strip()
    lic, lic_text = detect_license_extended(dest)
    prov = {
        "repo": f"https://github.com/{repo_slug}",
        "slug": repo_slug,
        "revision": commit,
        "license": lic,
    }
    return dest, prov, lic_text


def make_json_cli_case(
    stdin_obj: Any,
    expected_obj: Any,
    *,
    argv: list[str] | None = None,
    files: dict[str, bytes] | None = None,
    exit_code: int = 0,
    stderr_text: str = "",
) -> dict[str, Any]:
    encoded_files = {k: b64_bytes(v) for k, v in (files or {}).items()}
    w_sha = world_digest(files) if files else EMPTY_WORLD_SHA256
    stdin_str = json.dumps(stdin_obj, separators=(",", ":"), ensure_ascii=False) + "\n" if stdin_obj is not None else ""
    stdout_str = json.dumps(expected_obj, separators=(",", ":"), ensure_ascii=False) + "\n"
    case: dict[str, Any] = {
        "argv": argv or [],
        "stdin": b64_text(stdin_str),
        "stdout_codec": "json",
        "expected": {
            "exit": exit_code,
            "stdout": b64_text(stdout_str),
            "stderr": b64_text(stderr_text),
            "world_sha256": w_sha,
        },
    }
    if encoded_files:
        case["files"] = encoded_files
    return case


def load_all_forbidden_ids_and_repos() -> tuple[set[str], set[str], dict[str, int]]:
    """Collect ALL IDs and OSS repo slugs from all frozen benchmarks and training pools."""
    forbidden_ids: set[str] = set()
    forbidden_repos: set[str] = set()
    stats: dict[str, int] = {}

    def _ingest_jsonl(label: str, paths: Sequence[Path]) -> None:
        id_cnt = 0
        for p in paths:
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        forbidden_ids.add(str(r[k]))
                        id_cnt += 1
                for val in (r.get("oss_repo"), (r.get("metadata") or {}).get("oss_repo")):
                    nr = norm_repo_slug(val)
                    if nr:
                        forbidden_repos.add(nr)
                for pr in (r.get("provenance") or []):
                    if isinstance(pr, Mapping):
                        nr = norm_repo_slug(pr.get("repo"))
                        if nr:
                            forbidden_repos.add(nr)
        stats[label] = id_cnt

    bench_dirs = {
        "real_polyglot_bench_v2": "runs/real-polyglot-bench-v2",
        "wave48": "runs/wave48-c-bash-wasm-bridge-exec",
        "wave54": "runs/wave54-hard-c-bash-wasm-compressed",
        "wave55": "runs/wave55-stateful-concurrent-cbw",
        "stage6_frontier_higher_order": "runs/stage6-frontier-higher-order",
    }
    for label, rel in bench_dirs.items():
        d = REPO_ROOT / rel
        _ingest_jsonl(label, sorted(d.glob("*.jsonl")) if d.is_dir() else [])

    # eval-stage5-operators.py
    spec = importlib.util.spec_from_file_location(
        "eval_s5_s4", REPO_ROOT / "tools/eval-stage5-operators.py"
    )
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eval_tasks, _ = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])
        cnt = 0
        for t in eval_tasks:
            for k in ("id", "task_id", "_eval_id"):
                if t.get(k):
                    forbidden_ids.add(str(t[k]))
                    cnt += 1
            for pr in (t.get("provenance") or []):
                if isinstance(pr, Mapping):
                    nr = norm_repo_slug(pr.get("repo"))
                    if nr:
                        forbidden_repos.add(nr)
        stats["eval_stage5_operators"] = cnt

    # specialist-inputs.json
    manifest_p = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        paths: list[Path] = []
        for pools in manifest.get("specialists", {}).values():
            for items in pools.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if p.is_file():
                        paths.append(p)
        _ingest_jsonl("specialist_inputs", paths)

    return forbidden_ids, forbidden_repos, stats


def _read_sources_batched(
    env: Any,
    workspace_files: Mapping[str, str],
    *,
    prefix: str = "src://",
    skip_names: frozenset[str] = frozenset({"LICENSE"}),
    read_only_names: Sequence[str] | None = None,
) -> tuple[list[tuple[str, str]], int]:
    """Read workspace files using batched `repo.read.requests` (parallel batch reads!) with 0 loops."""
    thoughts: list[tuple[str, str]] = []
    batched_read_turns = 0
    names_to_read = (
        list(read_only_names)
        if read_only_names is not None
        else [n for n in sorted(workspace_files) if n not in skip_names]
    )

    small_files: list[tuple[str, str]] = []
    large_files: list[tuple[str, str]] = []
    for name in names_to_read:
        if name not in workspace_files:
            continue
        body = workspace_files[name]
        if len(body.encode("utf-8")) <= 5200:
            small_files.append((name, body))
        else:
            large_files.append((name, body))

    batch: list[tuple[str, str]] = []
    batch_bytes = 0

    def _flush() -> None:
        nonlocal batch, batch_bytes, batched_read_turns
        if not batch:
            return
        names = [n for n, _ in batch]
        if len(batch) == 1:
            req = {"path": f"{prefix}{names[0]}", "mode": "file", "maxBytes": 6500}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {names[0]}: {res}")
            thoughts.append((f"Read {prefix}{names[0]} to inspect its logic and contract.", tc))
        else:
            req = {"requests": [{"path": f"{prefix}{n}", "mode": "file", "maxBytes": 5500} for n in names]}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read batch failed on {names}: {res}")
            batched_read_turns += 1
            thoughts.append(
                (f"Batch-read {', '.join(prefix + n for n in names)} in parallel to inspect the multi-file source.", tc)
            )
            retry_from = res.get("retryFrom")
            results = res.get("results") or []
            for idx_item, n in enumerate(names):
                need_retry = (retry_from is not None and idx_item >= retry_from) or (
                    idx_item < len(results) and not results[idx_item].get("ok")
                )
                if need_retry:
                    r2_req = {"path": f"{prefix}{n}", "mode": "file", "maxBytes": 6500}
                    tc2 = format_tool_call("repo.read", r2_req)
                    r2 = env.step(tc2).tool_result
                    if not r2.get("ok"):
                        raise RuntimeError(f"repo.read retry failed on {n}: {r2}")
                    thoughts.append((f"Read remaining file {prefix}{n} directly.", tc2))
        batch, batch_bytes = [], 0

    for name, body in small_files:
        b_len = len(body.encode("utf-8"))
        if batch and (len(batch) >= 8 or batch_bytes + b_len > 9000):
            _flush()
        batch.append((name, body))
        batch_bytes += b_len
    _flush()

    for name, _ in large_files:
        req_l: dict[str, Any] = {"path": f"{prefix}{name}", "mode": "file", "maxBytes": 8000}
        page = 0
        for _ in range(25):
            tc = format_tool_call("repo.read", req_l)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {name}: {res}")
            page += 1
            think = f"Read {prefix}{name} to inspect its implementation." if page == 1 else f"Continue reading {prefix}{name} (page {page})."
            thoughts.append((think, tc))
            if not res.get("truncated"):
                break
            nxt = res.get("nextCursor")
            if not nxt or nxt == req_l.get("cursor"):
                raise RuntimeError(f"pagination stalled on {name}")
            req_l["cursor"] = nxt
    return thoughts, batched_read_turns


def _build_edit_batches(edit_ops: list[dict[str, Any]], max_batch_bytes: int = 20000) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_bytes = 0
    for op in edit_ops:
        op_bytes = len(json.dumps(op, ensure_ascii=False).encode("utf-8"))
        if cur and (cur_bytes + op_bytes > max_batch_bytes or len(cur) >= 6):
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(op)
        cur_bytes += op_bytes
    if cur:
        batches.append(cur)
    return batches


def _extract_minimal_patch(old_text: str, new_text: str, context_lines: int = 3) -> tuple[str, str] | None:
    """Return a unique minimal `(old_str, new_str)` surgical patch hunk if `old_text != new_text`."""
    if old_text == new_text:
        return None
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    # Find first differing line
    lo = 0
    while lo < len(old_lines) and lo < len(new_lines) and old_lines[lo] == new_lines[lo]:
        lo += 1
    # Find last differing line
    hi_old = len(old_lines)
    hi_new = len(new_lines)
    while hi_old > lo and hi_new > lo and old_lines[hi_old - 1] == new_lines[hi_new - 1]:
        hi_old -= 1
        hi_new -= 1
    for ctx in (context_lines, 6, 12):
        s_lo = max(0, lo - ctx)
        s_hi_old = min(len(old_lines), hi_old + ctx)
        s_hi_new = min(len(new_lines), hi_new + ctx)
        o_chunk = "".join(old_lines[s_lo:s_hi_old])
        n_chunk = "".join(new_lines[s_lo:s_hi_new])
        if o_chunk and old_text.count(o_chunk) == 1:
            return o_chunk, n_chunk
    return None


def _diff_line_range(old_text: str, new_text: str, pad: int = 25) -> tuple[int, int]:
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    lo = 0
    while lo < len(old_lines) and lo < len(new_lines) and old_lines[lo] == new_lines[lo]:
        lo += 1
    hi = len(old_lines)
    hi_new = len(new_lines)
    while hi > lo and hi_new > lo and old_lines[hi - 1] == new_lines[hi_new - 1]:
        hi -= 1
        hi_new -= 1
    start = max(1, lo + 1 - pad)
    end = min(len(old_lines), max(lo + 1, hi) + pad)
    return start, end


def run_transform_episode(
    row: dict[str, Any],
    ref_spec: dict[str, Any],
    *,
    store: Path,
    read_sources: bool = True,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step a TransformRepoEnv (`repo_transform_cli`) task live in Bubblewrap."""
    with tempfile.TemporaryDirectory(prefix="fs4_tf_") as td:
        with create_interactive_env(
            row,
            artifact_dir=Path(td),
            repo_store=store,
            max_turns=40,
            obs_role="tool",
        ) as env:
            turn_thoughts: list[str] = []
            batched_read_turns = 0
            src_ws = row["verifier"]["workspace_files"]
            if read_sources:
                # For huge source files (>24KB) with a localized bugfix edit, read localized slice + companion files in parallel!
                large_bugfix_slices: list[dict[str, Any]] = []
                normal_files: dict[str, str] = {}
                edit_map = {fn: pl for fn, pl in ref_spec["edits"] if isinstance(pl, str)}
                for fn, body in src_ws.items():
                    if fn == "LICENSE":
                        continue
                    if len(body.encode("utf-8")) > 24000 and fn in edit_map and edit_map[fn] != body:
                        sl, el = _diff_line_range(body, edit_map[fn], pad=35)
                        large_bugfix_slices.append({"path": f"src://{fn}", "mode": "file", "start_line": sl, "end_line": el})
                    else:
                        normal_files[fn] = body
                if large_bugfix_slices:
                    for fn in sorted(normal_files):
                        if len(normal_files[fn].encode("utf-8")) <= 6000:
                            large_bugfix_slices.append({"path": f"src://{fn}", "mode": "file", "maxBytes": 6500})
                            del normal_files[fn]
                    tc = format_tool_call("repo.read", {"requests": large_bugfix_slices})
                    res = env.step(tc).tool_result
                    if not res.get("ok"):
                        raise RuntimeError(f"{row['id']}: batched slice read failed: {res}")
                    if len(large_bugfix_slices) >= 2:
                        batched_read_turns += 1
                    turn_thoughts.append(
                        f"Batch-read {', '.join(r['path'] for r in large_bugfix_slices)} in parallel to localize the concurrency bug."
                    )
                if normal_files:
                    read_meta, br = _read_sources_batched(env, normal_files, prefix="src://")
                    batched_read_turns += br
                    turn_thoughts.extend(t for t, _ in read_meta)

            # Build repo.edit ops: use copy_from for unchanged files AND copy_from + surgical patch for large edited files!
            copy_ops: list[dict[str, Any]] = []
            patch_ops: list[dict[str, Any]] = []
            write_ops: list[dict[str, Any]] = []
            req_copies = row["verifier"].get("required_source_copies", {})
            for dst_name, src_name in sorted(req_copies.items()):
                copy_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{src_name}"})

            for dst_name, payload in ref_spec["edits"]:
                if isinstance(payload, dict) and "__json__" in payload:
                    write_ops.append({"file": f"dst://{dst_name}", "json_content": payload["__json__"]})
                elif isinstance(payload, dict) and "__copy_from__" in payload:
                    copy_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{payload['__copy_from__']}"})
                else:
                    s_pay = str(payload)
                    if dst_name in src_ws and src_ws[dst_name] == s_pay:
                        copy_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{dst_name}"})
                    elif dst_name in src_ws and len(s_pay.encode("utf-8")) > 10000:
                        hunk = _extract_minimal_patch(src_ws[dst_name], s_pay)
                        if hunk is not None:
                            copy_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{dst_name}"})
                            patch_ops.append({"file": f"dst://{dst_name}", "old_str": hunk[0], "new_str": hunk[1]})
                        else:
                            write_ops.append({"file": f"dst://{dst_name}", "content": s_pay})
                    else:
                        write_ops.append({"file": f"dst://{dst_name}", "content": s_pay})

            edit_thinking = ref_spec.get("edit_thinking", "Write the verified target implementation into dst:// in batched edits.")
            if copy_ops and patch_ops:
                # Step 1: batch copy_from + any small writes; Step 2: apply surgical patches cleanly
                step1 = [*copy_ops, *write_ops]
                for bi, batch in enumerate(_build_edit_batches(step1), 1):
                    tc = format_tool_call("repo.edit", {"edits": batch})
                    edit_res = env.step(tc).tool_result
                    if not edit_res.get("ok"):
                        raise RuntimeError(f"{row['id']}: repo.edit copy batch {bi} failed: {edit_res}")
                    turn_thoughts.append(f"Copy upstream source files and notices into dst:// via batched repo.edit ({len(batch)} files).")
                tc_p = format_tool_call("repo.edit", {"edits": patch_ops})
                p_res = env.step(tc_p).tool_result
                if not p_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: repo.edit surgical patch failed: {p_res}")
                turn_thoughts.append(edit_thinking)
                total_edit_ops = len(step1) + len(patch_ops)
            else:
                edit_ops = [*copy_ops, *write_ops]
                batches = _build_edit_batches(edit_ops)
                for bi, batch in enumerate(batches, 1):
                    tc = format_tool_call("repo.edit", {"edits": batch})
                    edit_res = env.step(tc).tool_result
                    if not edit_res.get("ok"):
                        raise RuntimeError(f"{row['id']}: repo.edit batch {bi} failed: {edit_res}")
                    if len(batches) == 1:
                        turn_thoughts.append(edit_thinking)
                    else:
                        names = [e["file"] for e in batch]
                        turn_thoughts.append(f"{edit_thinking} (Batch {bi}/{len(batches)}: {', '.join(names)}.)")
                total_edit_ops = len(edit_ops)

            test_res = env.step(format_tool_call("repo.run_test", {})).tool_result
            turn_thoughts.append("Run public Bubblewrap verification via repo.run_test to check build and semantic outputs.")

            submit_text = ref_spec.get("submit_text", "Public verification passed; submit the verified artifact.")
            final_res = env.step(submit_text)
            turn_thoughts.append("Public verification passed; submit the verified artifact for private grading.")

            passed = bool(final_res.passed)
            if expect_pass and not (test_res.get("passed") and passed):
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got test={test_res.get('passed')} "
                    f"({test_res.get('reason')}, diff={test_res.get('public_diff')}) "
                    f"final={passed} ({final_res.metrics.get('reason')})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            messages = copy.deepcopy(env.messages)
            a_idx = 0
            for m in messages:
                if m.get("role") == "assistant":
                    thought = turn_thoughts[a_idx] if a_idx < len(turn_thoughts) else "Proceed to the next verified step."
                    m["content"] = [
                        {"type": "thinking", "thinking": thought},
                        {"type": "text", "text": str(m["content"])},
                    ]
                    a_idx += 1

            return {
                "passed": passed,
                "public_passed": bool(test_res.get("passed")),
                "public_reason": test_res.get("reason"),
                "final_reason": final_res.metrics.get("reason"),
                "verified_cases": final_res.metrics.get("verified_cases"),
                "artifact": final_res.metrics.get("artifact"),
                "messages": messages,
                "loops": int(final_res.metrics.get("loops", 0) or 0),
                "batched_read_turns": batched_read_turns,
                "batched_edit_ops": total_edit_ops,
                "used_parallel_batching": batched_read_turns > 0 or total_edit_ops > 1,
            }


def run_bugfix_episode(
    row: dict[str, Any],
    ref_spec: dict[str, Any],
    *,
    read_sources: bool = True,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step a LargeRepoExecLoopEnv (`large_repo_bugfix`) ASan/UBSan task live in Bubblewrap."""
    with tempfile.TemporaryDirectory(prefix="fs4_bf_") as td:
        with create_interactive_env(
            row,
            artifact_dir=Path(td),
            max_turns=25,
            obs_role="tool",
        ) as env:
            turn_thoughts: list[str] = []
            batched_read_turns = 0
            ws = row["verifier"]["workspace_files"]
            if read_sources:
                # Always issue a parallel batched repo.read combining localized bug-region slice + test repro + header!
                edit_map = {fn: str(body) for fn, body in ref_spec["edits"]}
                reqs: list[dict[str, Any]] = []
                seen_r: set[str] = set()
                for fn, new_body in edit_map.items():
                    if fn in ws:
                        seen_r.add(fn)
                        if len(ws[fn].encode("utf-8")) > 5000:
                            sl, el = _diff_line_range(ws[fn], new_body, pad=30)
                            reqs.append({"path": fn, "mode": "file", "start_line": sl, "end_line": el})
                        else:
                            reqs.append({"path": fn, "mode": "file", "maxBytes": 6000})
                for fn in ref_spec.get("read_files") or sorted(ws):
                    if fn in seen_r or fn == "LICENSE" or fn not in ws:
                        continue
                    seen_r.add(fn)
                    if len(ws[fn].encode("utf-8")) <= 5200:
                        reqs.append({"path": fn, "mode": "file", "maxBytes": 5500})
                    else:
                        reqs.append({"path": fn, "mode": "file", "start_line": 1, "end_line": 70})
                    if len(reqs) >= 4:
                        break
                if len(reqs) >= 2:
                    tc = format_tool_call("repo.read", {"requests": reqs})
                    res = env.step(tc).tool_result
                    if not res.get("ok"):
                        raise RuntimeError(f"{row['id']}: batched repo.read failed: {res}")
                    batched_read_turns += 1
                    turn_thoughts.append(
                        f"Batch-read {', '.join(r['path'] for r in reqs)} in parallel to inspect the sanitizer stack trace location and repro test."
                    )
                elif len(reqs) == 1:
                    tc = format_tool_call("repo.read", reqs[0])
                    res = env.step(tc).tool_result
                    if not res.get("ok"):
                        raise RuntimeError(f"{row['id']}: repo.read failed: {res}")
                    turn_thoughts.append(f"Read {reqs[0]['path']} around the sanitizer crash frame.")

            # Use surgical old_str/new_str patches for clean, compact edits!
            edit_ops: list[dict[str, Any]] = []
            for fn, body in ref_spec["edits"]:
                s_body = str(body)
                if fn in ws and ws[fn] != s_body:
                    hunk = _extract_minimal_patch(ws[fn], s_body)
                    if hunk is not None:
                        edit_ops.append({"file": fn, "old_str": hunk[0], "new_str": hunk[1]})
                    else:
                        edit_ops.append({"file": fn, "content": s_body})
                else:
                    # Negative control: no-op write or exact unchanged patch
                    edit_ops.append({"file": fn, "content": s_body})
            if edit_ops:
                tc = format_tool_call("repo.edit", {"edits": edit_ops})
                edit_res = env.step(tc).tool_result
                if not edit_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: repo.edit failed: {edit_res}")
                turn_thoughts.append(ref_spec.get("edit_thinking", "Apply the sanitizer-clean bug fix via surgical repo.edit."))

            test_res = env.step(format_tool_call("repo.run_test", {})).tool_result
            turn_thoughts.append("Run Bubblewrap ASan/UBSan test suite via repo.run_test to verify the fix is sanitizer-clean.")

            submit_text = ref_spec.get("submit_text", "ASan/UBSan verification passed cleanly; submitting the fix.")
            final_res = env.step(submit_text)
            turn_thoughts.append("Sanitizer-instrumented tests passed cleanly; submit the verified fix.")

            passed = bool(final_res.passed)
            if expect_pass and not (test_res.get("passed") and passed):
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got test={test_res.get('passed')} "
                    f"(stderr={str(test_res.get('stderr', ''))[-400:]}) final={passed} ({final_res.metrics})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: ASan/UBSan negative control unexpectedly PASSED!")

            messages = copy.deepcopy(env.messages)
            a_idx = 0
            for m in messages:
                if m.get("role") == "assistant":
                    thought = turn_thoughts[a_idx] if a_idx < len(turn_thoughts) else "Proceed to next step."
                    m["content"] = [
                        {"type": "thinking", "thinking": thought},
                        {"type": "text", "text": str(m["content"])},
                    ]
                    a_idx += 1

            return {
                "passed": passed,
                "public_passed": bool(test_res.get("passed")),
                "public_stderr_snippet": str(test_res.get("stderr", ""))[:260],
                "final_reason": final_res.metrics.get("reason") or ("passed" if passed else "sanitizer_failed"),
                "messages": messages,
                "loops": 0,
                "batched_read_turns": batched_read_turns,
                "batched_edit_ops": len(edit_ops),
                "used_parallel_batching": batched_read_turns > 0 or len(edit_ops) > 1,
            }


def run_causal_concurrency_episode(
    row: dict[str, Any],
    ref_spec: dict[str, Any],
    *,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Build & grade a Track 1A parallel-tool-call trajectory via `causal_concurrency_grader.py`."""
    v = row["verifier"]
    dag = build_causal_concurrency_dag(
        v["causal_dag"]["events"],
        happens_before=v["causal_dag"].get("happens_before", ()),
        critical_sections=v["causal_dag"].get("critical_sections", ()),
        auto_infer=v["causal_dag"].get("auto_infer", True),
        fifo_channels=v["causal_dag"].get("fifo_channels", True),
    )

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": row["prompt"]},
    ]
    for step in ref_spec["turns"]:
        thinking = step["thinking"]
        calls = step["calls"]
        call_blocks = "\n".join(
            "<tool_call>\n"
            + json.dumps({"name": c["operation"], "arguments": c["arguments"]}, ensure_ascii=False)
            + "\n</tool_call>"
            for c in calls
        )
        messages.append({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": thinking},
                {"type": "text", "text": call_blocks},
            ],
        })
        for c in calls:
            resp = {"status": c.get("status", "fulfilled"), "result": c.get("result", {"ok": True})}
            messages.append({
                "role": "tool",
                "name": c["operation"],
                "content": json.dumps(resp, ensure_ascii=False),
            })

    final_payload = {
        "return_value": ref_spec["actual_return"],
        "final_world_state": ref_spec["actual_world_state"],
    }
    messages.append({
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": ref_spec.get("final_thinking", "All causal phases complete; emit final return value and world state.")},
            {"type": "text", "text": json.dumps(final_payload, separators=(",", ":"), ensure_ascii=False)},
        ],
    })

    grade = grade_messages_against_causal_dag(
        dag,
        messages,
        expected_world_state=v["expected_world_state"],
        actual_world_state=ref_spec["actual_world_state"],
        expected_return=v["expected_return"],
        actual_return=ref_spec["actual_return"],
        require_parallel_calls=bool(expect_pass),
    )

    if expect_pass and not grade.passed:
        raise RuntimeError(f"{row['id']}: causal grader FAILED gold trajectory: {[x.to_dict() for x in grade.violations]}")
    if not expect_pass and grade.passed:
        raise RuntimeError(f"{row['id']}: causal grader unexpectedly PASSED negative control!")

    # Also prove leniency on commuted valid order (if provided in ref_spec)
    commuted_passed = None
    if expect_pass and "commuted_turns" in ref_spec:
        cg = grade_concurrent_trace(
            dag,
            ref_spec["commuted_turns"],
            expected_world_state=v["expected_world_state"],
            actual_world_state=v["expected_world_state"],
            expected_return=v["expected_return"],
            actual_return=v["expected_return"],
        )
        if not cg.passed:
            raise RuntimeError(f"{row['id']}: commuted valid linearization FAILED: {[x.to_dict() for x in cg.violations]}")
        commuted_passed = True

    return {
        "passed": grade.passed,
        "public_passed": grade.passed,
        "final_reason": "passed" if grade.passed else "; ".join(x.code + ":" + x.message for x in grade.violations[:2]),
        "violations": [x.to_dict() for x in grade.violations],
        "parallelism": grade.parallelism,
        "commuted_lenient_passed": commuted_passed,
        "messages": messages,
        "loops": 0,
        "used_parallel_batching": bool(grade.parallelism.get("used_parallel_tool_calls")),
    }


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)
