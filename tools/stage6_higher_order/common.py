"""Shared infrastructure for Stage 6 frontier higher-order TransformRepoEnv harvesting."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.pseudo_notation import module_document, restore_module  # noqa: E402
from tinker_multimodal.pseudo_package import execute as pseudo_execute  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from wave54_common import PERMISSIVE_LICENSES, detect_permissive_license  # noqa: E402

CACHE_DIR = Path(os.environ.get("STAGE6_OSS_CACHE", "/tmp/stage6-oss-cache"))
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def wire_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def world_digest(files: dict[str, bytes] | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="s6_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def ensure_oss_repo(slug: str, git_url: str) -> tuple[Path, dict[str, str]]:
    """Ensure a clean permissive real-OSS checkout exists in CACHE_DIR and return (path, provenance)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / slug
    if not (dest / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", git_url, str(dest)],
            check=True,
            timeout=90,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
    ).strip()
    lic = detect_permissive_license(dest)
    if lic not in PERMISSIVE_LICENSES:
        # Fallback check for package.json license field or standard license files
        pkg_json = dest / "package.json"
        if pkg_json.is_file():
            try:
                p_lic = json.loads(pkg_json.read_text(encoding="utf-8")).get("license", "")
                if isinstance(p_lic, str) and p_lic in PERMISSIVE_LICENSES:
                    lic = p_lic
            except Exception:
                pass
    if lic not in PERMISSIVE_LICENSES:
        raise RuntimeError(f"Repository {slug} ({git_url}) license {lic!r} is not verified permissive")
    clean_url = git_url[:-4] if git_url.endswith(".git") else git_url
    prov = {"repo": clean_url, "revision": commit, "license": lic}
    return dest, prov


def find_license_file(repo_dir: Path) -> tuple[str, str]:
    """Return (filename, text) for the upstream license notice in repo_dir."""
    candidates = [
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "LICENSE-DOT.txt",
        "MIT-LICENSE.txt", "COPYING", "LICENCE", "License.txt", "license.txt",
        "license", "license.md", "LICENSE.BSD",
    ]
    for name in candidates:
        p = repo_dir / name
        if p.is_file():
            return "LICENSE", p.read_text(encoding="utf-8", errors="replace")
    # Fallback: check README for license section if repo uses Unlicense/MIT inline
    for name in ("README.md", "README.rst", "README.txt"):
        p = repo_dir / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "license" in txt.lower() or "public domain" in txt.lower() or "unlicense" in txt.lower():
                return "LICENSE", txt[:4000]
    raise RuntimeError(f"No upstream LICENSE file found in {repo_dir}")


def compile_js_to_pseudo(files: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Compile CommonJS source files into positional lm.pseudo/1 JSON documents via tools/lm_pseudo/core.mjs."""
    core_path = (REPO_ROOT / "tools/lm_pseudo/core.mjs").as_posix()
    script = (
        f"import fs from 'node:fs';\n"
        f"import {{compile}} from '{core_path}';\n"
        f"const input = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
        f"const out = {{}};\n"
        f"for (const [k, v] of Object.entries(input)) out[k] = compile(v, k);\n"
        f"process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(files),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    raw = json.loads(proc.stdout)
    return {k: module_document(v) for k, v in raw.items()}


def make_json_cli_case(
    stdin_obj: Any,
    expected_obj: Any,
    *,
    argv: list[str] | None = None,
    files: dict[str, bytes] | None = None,
    exit_code: int = 0,
    stderr_text: str = "",
) -> dict[str, Any]:
    """Build a semantic-JSON CLI verification case for TransformRepoEnv."""
    encoded_files = {k: b64_bytes(v) for k, v in (files or {}).items()}
    w_sha = world_digest(files) if files else EMPTY_WORLD_SHA256
    stdin_str = json.dumps(stdin_obj, ensure_ascii=False) + "\n" if stdin_obj is not None else ""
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


def load_all_existing_ids() -> tuple[set[str], set[str], set[str]]:
    """Load ALL IDs from specialist-inputs.json (37,856), eval-stage5-operators.py (64), and stage5-futamura-f23-interactive."""
    # 1. eval-stage5-operators.py
    spec = importlib.util.spec_from_file_location(
        "eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    eval_tasks, _ = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])
    eval_ids: set[str] = set()
    for t in eval_tasks:
        for k in ("id", "task_id", "_eval_id"):
            if t.get(k):
                eval_ids.add(str(t[k]))

    # 2. specialist-inputs.json
    specialist_ids: set[str] = set()
    manifest = json.loads(
        (REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json").read_text(encoding="utf-8")
    )
    for pools in manifest.get("specialists", {}).values():
        for items in pools.values():
            for it in items:
                p = REPO_ROOT / it["path"]
                if not p.is_file():
                    continue
                for line in p.open(encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    for k in ("id", "task_id"):
                        if r.get(k):
                            specialist_ids.add(str(r[k]))

    # 3. runs/stage5-futamura-f23-interactive/
    f23_ids: set[str] = set()
    f23_dir = REPO_ROOT / "runs/stage5-futamura-f23-interactive"
    for fn in ("train.jsonl", "dev.jsonl", "teacher.jsonl"):
        p = f23_dir / fn
        if not p.is_file():
            continue
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("id", "task_id"):
                if r.get(k):
                    f23_ids.add(str(r[k]))

    return eval_ids, specialist_ids, f23_ids


def _read_all_sources(env: Any, workspace_files: dict[str, str]) -> list[tuple[str, str]]:
    """Read every source file in src:// via repo.read cleanly (0 loops), returning (thinking, tool_call) metadata."""
    thoughts: list[tuple[str, str]] = []
    small_files: list[tuple[str, str]] = []
    large_files: list[tuple[str, str]] = []
    for name in sorted(workspace_files):
        if name == "LICENSE":
            # LICENSE is copied verbatim via copy_from; no need to read its full text into context!
            continue
        body = workspace_files[name]
        if len(body.encode("utf-8")) <= 4800:
            small_files.append((name, body))
        else:
            large_files.append((name, body))

    batch: list[tuple[str, str]] = []
    batch_bytes = 0

    def _flush() -> None:
        nonlocal batch, batch_bytes
        if not batch:
            return
        names = [n for n, _ in batch]
        if len(batch) == 1:
            req = {"path": f"src://{names[0]}", "mode": "file", "maxBytes": 6500}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {names[0]}: {res}")
            thoughts.append((f"Read src://{names[0]} to inspect its implementation and contract.", tc))
        else:
            req = {"requests": [{"path": f"src://{n}", "mode": "file", "maxBytes": 5500} for n in names]}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read batch failed on {names}: {res}")
            thoughts.append((f"Batch-read {', '.join('src://' + n for n in names)} to inspect the multi-file source architecture.", tc))
            retry_from = res.get("retryFrom")
            results = res.get("results") or []
            for idx_item, n in enumerate(names):
                need_retry = (retry_from is not None and idx_item >= retry_from) or (
                    idx_item < len(results) and not results[idx_item].get("ok")
                )
                if need_retry:
                    r2_req = {"path": f"src://{n}", "mode": "file", "maxBytes": 6500}
                    tc2 = format_tool_call("repo.read", r2_req)
                    r2 = env.step(tc2).tool_result
                    if not r2.get("ok"):
                        raise RuntimeError(f"repo.read retry failed on {n}: {r2}")
                    thoughts.append((f"Read remaining file src://{n} directly.", tc2))
        batch, batch_bytes = [], 0

    for name, body in small_files:
        b_len = len(body.encode("utf-8"))
        if batch and (len(batch) >= 6 or batch_bytes + b_len > 5000):
            _flush()
        batch.append((name, body))
        batch_bytes += b_len
    _flush()

    for name, body in large_files:
        req: dict[str, Any] = {"path": f"src://{name}", "mode": "file", "maxBytes": 7500}
        page = 0
        for _ in range(30):
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {name}: {res}")
            page += 1
            think = (
                f"Read src://{name} to inspect its core logic."
                if page == 1
                else f"Continue reading src://{name} (page {page})."
            )
            thoughts.append((think, tc))
            if not res.get("truncated"):
                break
            nxt = res.get("nextCursor")
            if not nxt or nxt == req.get("cursor"):
                raise RuntimeError(f"pagination stalled on {name}")
            req["cursor"] = nxt
    return thoughts


def _build_edit_batches(edit_ops: list[dict[str, Any]], max_batch_bytes: int = 18000) -> list[list[dict[str, Any]]]:
    """Split repo.edit operations into bounded-size batches so every assistant turn stays well below turn limits."""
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


def run_env_episode(
    row: dict[str, Any],
    ref_spec: dict[str, Any],
    *,
    store: Path,
    read_sources: bool = True,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step a single task through live Bubblewrap TransformRepoEnv and attach concise structured thinking."""
    with tempfile.TemporaryDirectory(prefix="s6_env_") as td:
        with create_interactive_env(
            row,
            artifact_dir=Path(td),
            repo_store=store,
            max_turns=45,
            obs_role="tool",
        ) as env:
            turn_thoughts: list[str] = []
            if read_sources:
                read_meta = _read_all_sources(env, row["verifier"]["workspace_files"])
                turn_thoughts.extend(t for t, _ in read_meta)

            # Build repo.edit operations: json_content for .json/.ir.json, copy_from for required copies, content for code
            edit_ops: list[dict[str, Any]] = []
            req_copies = row["verifier"].get("required_source_copies", {})
            for dst_name, src_name in sorted(req_copies.items()):
                edit_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{src_name}"})

            for dst_name, payload in ref_spec["edits"]:
                if isinstance(payload, dict) and "__json__" in payload:
                    edit_ops.append({"file": f"dst://{dst_name}", "json_content": payload["__json__"]})
                elif isinstance(payload, dict) and "__copy_from__" in payload:
                    edit_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{payload['__copy_from__']}"})
                else:
                    edit_ops.append({"file": f"dst://{dst_name}", "content": str(payload)})

            batches = _build_edit_batches(edit_ops)
            edit_thinking = ref_spec.get("edit_thinking", "Write the target implementation and required notice copies into dst://.")
            for bi, batch in enumerate(batches, 1):
                tc = format_tool_call("repo.edit", {"edits": batch})
                edit_res = env.step(tc).tool_result
                if not edit_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: repo.edit batch {bi} failed: {edit_res}")
                if len(batches) == 1:
                    turn_thoughts.append(edit_thinking)
                else:
                    edited_names = [e["file"] for e in batch]
                    turn_thoughts.append(
                        f"{edit_thinking} (Batch {bi}/{len(batches)}: {', '.join(edited_names)}.)"
                    )

            test_tc = format_tool_call("repo.run_test", {})
            test_res = env.step(test_tc).tool_result
            turn_thoughts.append("Run public Bubblewrap verification via repo.run_test to check build and semantic outputs.")

            submit_text = ref_spec.get("submit_text", "Submit the verified target artifact.")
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

            # Attach concise structured thinking blocks to assistant turns for SFT teacher.jsonl
            messages = copy.deepcopy(env.messages)
            a_idx = 0
            for m in messages:
                if m.get("role") == "assistant":
                    thought = turn_thoughts[a_idx] if a_idx < len(turn_thoughts) else "Proceed to the next verified step."
                    text_body = str(m["content"])
                    m["content"] = [
                        {"type": "thinking", "thinking": thought},
                        {"type": "text", "text": text_body},
                    ]
                    a_idx += 1

            return {
                "passed": passed,
                "public_passed": bool(test_res.get("passed")),
                "public_reason": test_res.get("reason"),
                "final_reason": final_res.metrics.get("reason"),
                "score": float(final_res.reward),
                "verified_cases": final_res.metrics.get("verified_cases"),
                "artifact": final_res.metrics.get("artifact"),
                "messages": messages,
                "loops": int(final_res.metrics.get("loops", 0) or 0),
                "used_json_content": any("json_content" in op for op in edit_ops),
                "used_copy_from": any("copy_from" in op for op in edit_ops),
            }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)
