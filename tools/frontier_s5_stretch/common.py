"""Shared infrastructure for Section 5 Stretch Frontier (StreamingScratchEnv) harvesting."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop  # noqa: E402
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.pseudo_notation import module_document, restore_module  # noqa: E402
from tinker_multimodal.pseudo_package import execute as pseudo_execute  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from tinker_multimodal.streaming_scratch_env import StreamingScratchEnv  # noqa: E402
from wave54_common import PERMISSIVE_LICENSES, detect_permissive_license  # noqa: E402

CACHE_DIR = Path(os.environ.get("FRONTIER_S5_CACHE", "/tmp/frontier-s5-cache"))
OUT_DIR = REPO_ROOT / "runs/frontier-s5-stretch-streaming"
WORKSPACES_DIR = OUT_DIR / "workspaces"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536

EXTRA_PERMISSIVE = PERMISSIVE_LICENSES | {"CC0-1.0", "Unlicense", "0BSD", "Zlib", "Python-2.0", "BlueOak-1.0.0"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def world_digest(files: dict[str, bytes] | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="s5_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def ensure_oss_repo(slug: str, git_url: str, *, depth: int = 1, branch: str | None = None) -> tuple[Path, dict[str, str]]:
    """Ensure a clean permissive real-OSS checkout exists in CACHE_DIR and return (path, provenance)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / slug
    if not (dest / ".git").exists():
        cmd = ["git", "clone", "--quiet", "--depth", str(depth)]
        if branch:
            cmd.extend(["--branch", branch])
        cmd.extend([git_url, str(dest)])
        subprocess.run(cmd, check=True, timeout=90)
    commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    lic = detect_permissive_license(dest)
    if lic not in EXTRA_PERMISSIVE:
        pkg_json = dest / "package.json"
        if pkg_json.is_file():
            try:
                p_lic = json.loads(pkg_json.read_text(encoding="utf-8", errors="replace")).get("license", "")
                if isinstance(p_lic, str) and p_lic in EXTRA_PERMISSIVE:
                    lic = p_lic
            except Exception:
                pass
    if lic not in EXTRA_PERMISSIVE:
        raise RuntimeError(f"Repository {slug} ({git_url}) license {lic!r} is not verified permissive")
    clean_url = git_url[:-4] if git_url.endswith(".git") else git_url
    prov = {"repo": clean_url, "revision": commit, "license": lic}
    return dest, prov


def find_license_text(repo_dir: Path) -> str:
    """Return upstream license notice text from repo_dir."""
    candidates = [
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE.rst", "LICENSE-MIT",
        "MIT-LICENSE.txt", "COPYING", "COPYING.txt", "LICENCE", "License.txt",
        "license.txt", "license", "license.md", "LICENSE.BSD", "LICENSE.APACHE",
    ]
    for name in candidates:
        p = repo_dir / name
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")[:8000]
    for name in ("README.md", "README.rst", "README.txt"):
        p = repo_dir / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if any(k in txt.lower() for k in ("license", "public domain", "unlicense", "mit", "bsd")):
                return txt[:4000]
    raise RuntimeError(f"No upstream LICENSE file found in {repo_dir}")


def write_workspace_tar_gz(task_id: str, files: dict[str, bytes | str], *, out_dir: Path | None = None) -> str:
    """Pack a workspace dict (text and/or large binary files) into a deterministic .tar.gz under workspaces/."""
    ws_dir = (out_dir or OUT_DIR) / "workspaces"
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_id) + ".tar.gz"
    tar_path = ws_dir / safe_name
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
        for rel in sorted(files):
            val = files[rel]
            raw = val if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
            info = tarfile.TarInfo(name=rel)
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            tf.addfile(info, io.BytesIO(raw))
    return tar_path.relative_to(REPO_ROOT).as_posix()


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
        timeout=90,
    )
    raw = json.loads(proc.stdout)
    return {k: module_document(v) for k, v in raw.items()}


def make_json_cli_case(
    stdin_obj: Any,
    expected_obj: Any,
    *,
    argv: list[str] | None = None,
    files: dict[str, bytes] | None = None,
    expected_files: dict[str, bytes] | None = None,
    sqlite_databases: list[str] | None = None,
    expected_world_sha256: str | None = None,
    exit_code: int = 0,
    stderr_text: str = "",
) -> dict[str, Any]:
    """Build a semantic-JSON CLI verification case for TransformRepoEnv / StreamingScratchEnv."""
    encoded_files = {k: b64_bytes(v) for k, v in (files or {}).items()}
    if expected_world_sha256 is not None:
        w_sha = expected_world_sha256
    elif expected_files is not None:
        w_sha = world_digest(expected_files)
    else:
        w_sha = world_digest(files) if files else EMPTY_WORLD_SHA256
    if isinstance(stdin_obj, bytes):
        stdin_b64 = b64_bytes(stdin_obj)
    elif isinstance(stdin_obj, str):
        stdin_b64 = b64_text(stdin_obj)
    elif stdin_obj is not None:
        stdin_b64 = b64_text(json.dumps(stdin_obj, ensure_ascii=False) + "\n")
    else:
        stdin_b64 = ""
    stdout_str = json.dumps(expected_obj, separators=(",", ":"), ensure_ascii=False) + "\n"
    case: dict[str, Any] = {
        "argv": argv or [],
        "stdin": stdin_b64,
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
    if sqlite_databases:
        case["sqlite_databases"] = list(sqlite_databases)
    return case


def observe_cli_case(
    target_files: dict[str, str | bytes],
    target_contract: dict[str, Any],
    *,
    argv: list[str] | None = None,
    stdin_bytes: bytes = b"",
    files: dict[str, bytes] | None = None,
    sqlite_databases: list[str] | None = None,
    stdout_codec: str = "json",
) -> dict[str, Any]:
    """Run the gold candidate inside real Bubblewrap via transform_cli.observe to record exact world_sha256 & stdout."""
    from tinker_multimodal import transform_cli, transform_script

    with tempfile.TemporaryDirectory(prefix="s5_obs_") as td:
        root = Path(td)
        for rel, val in target_files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(val, (bytes, bytearray)):
                p.write_bytes(bytes(val))
            else:
                p.write_text(str(val), encoding="utf-8")
        if target_contract["language"] in ("python", "javascript", "ruby"):
            candidate = transform_script.prepare(root, target_contract)
        else:
            candidate = transform_cli.build_native(root, target_contract)
        case: dict[str, Any] = {
            "argv": list(argv or []),
            "stdin": b64_bytes(stdin_bytes),
            "stdout_codec": stdout_codec,
        }
        if files:
            case["files"] = {k: b64_bytes(v) for k, v in files.items()}
        if sqlite_databases:
            case["sqlite_databases"] = list(sqlite_databases)
        obs, _elapsed = transform_cli.observe(case, candidate)
        if obs["exit"] != 0:
            raise RuntimeError(
                f"Gold candidate exited {obs['exit']}: stderr={base64.b64decode(obs['stderr']).decode('utf-8', 'replace')[:400]}"
            )
        case["expected"] = obs
        return case


def load_all_leakage_pools() -> dict[str, set[str]]:
    """Load ALL IDs across specialist-inputs, eval-stage5-operators, stage5-f23, stage6, polyglot-v2, wave48/54/55."""
    pools: dict[str, set[str]] = {}

    def _scan_jsonl(path: Path, bucket: set[str]) -> None:
        if not path.is_file():
            return
        for line in path.open(encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            for k in ("id", "task_id", "_eval_id", "parent_task_id"):
                if r.get(k):
                    bucket.add(str(r[k]))

    # 1. eval-stage5-operators.py
    eval_ids: set[str] = set()
    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eval_tasks, _ = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])
        for t in eval_tasks:
            for k in ("id", "task_id", "_eval_id"):
                if t.get(k):
                    eval_ids.add(str(t[k]))
    pools["eval_stage5_operators"] = eval_ids

    # 2. specialist-inputs.json
    spec_ids: set[str] = set()
    manifest_p = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for pools_d in manifest.get("specialists", {}).values():
            for items in pools_d.values():
                for it in items:
                    _scan_jsonl(REPO_ROOT / it["path"], spec_ids)
    pools["specialist_inputs"] = spec_ids

    # 3. Directory pools
    dir_map = {
        "stage5_futamura_f23": REPO_ROOT / "runs/stage5-futamura-f23-interactive",
        "stage6_frontier_higher_order": REPO_ROOT / "runs/stage6-frontier-higher-order",
        "real_polyglot_bench_v2": REPO_ROOT / "runs/real-polyglot-bench-v2",
        "wave48_cbw": REPO_ROOT / "runs/wave48-c-bash-wasm-bridge-exec",
        "wave54_cbw": REPO_ROOT / "runs/wave54-hard-c-bash-wasm-compressed",
        "wave55_cbw": REPO_ROOT / "runs/wave55-stateful-concurrent-cbw",
    }
    for name, dpath in dir_map.items():
        ids: set[str] = set()
        if dpath.is_dir():
            for jf in sorted(dpath.glob("*.jsonl")):
                _scan_jsonl(jf, ids)
        pools[name] = ids

    return pools


def _assistant_has_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        c = m.get("content")
        texts: list[str] = []
        if isinstance(c, str):
            texts.append(c)
        elif isinstance(c, list):
            for part in c:
                if isinstance(part, dict):
                    if part.get("thinking"):
                        texts.append(str(part["thinking"]))
                    if part.get("text"):
                        texts.append(str(part["text"]))
        for t in texts:
            if t and bool(detect_repetition_loop(t).get("is_loop")):
                return True
    return False


def _clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        nm: dict[str, Any] = {"role": role, "content": m["content"]}
        if role == "tool" and m.get("name"):
            nm["name"] = m["name"]
        cleaned.append(nm)
    return cleaned


def format_compact_tool_call(name: str, args: dict[str, Any]) -> str:
    """Format a compact wire-JSON `<tool_call>` (saves tokens and avoids whitespace n-gram false positives on IR)."""
    body = json.dumps({"name": name, "arguments": args}, separators=(",", ":"), ensure_ascii=False)
    return f"<tool_call>\n{body}\n</tool_call>"


def run_streaming_teacher_episode(
    row: dict[str, Any],
    plan_steps: list[dict[str, Any]],
    *,
    store: Path,
    expect_pass: bool = True,
    max_turns: int = 60,
) -> dict[str, Any]:
    """Step a task LIVE through StreamingScratchEnv executing scripted verified teacher actions.

    Each item in ``plan_steps`` is either:
      - ``{"tool": "<name>", "args": {...}, "thinking": "..."}``
      - ``{"submit": "<final text>", "thinking": "..."}``

    Returns full verification receipts, streaming telemetry, AND segmented handover windows
    suitable for ``teacher.jsonl`` (`build_multimodal_sft_datums` with `max_ctx=65536`).
    """
    with tempfile.TemporaryDirectory(prefix="s5_senv_") as td:
        with StreamingScratchEnv(
            row,
            artifact_dir=Path(td),
            repo_store=store,
            max_turns=max_turns,
            obs_role="tool",
        ) as env:
            env.reset()
            last_test_res: dict[str, Any] | None = None
            final_res = None

            for idx, step_spec in enumerate(plan_steps, 1):
                thinking = str(step_spec.get("thinking") or "").strip() or None
                if "submit" in step_spec:
                    final_res = env.step(str(step_spec["submit"]), thinking=thinking)
                    break
                tool_name = str(step_spec["tool"])
                tool_args = step_spec.get("args") or {}
                tc = format_compact_tool_call(tool_name, tool_args)
                res = env.step(tc, thinking=thinking)
                tr = res.tool_result or {}
                if tool_name == "repo.run_test":
                    last_test_res = tr
                elif not tr.get("ok"):
                    raise RuntimeError(
                        f"{row['id']}: step {idx} ({tool_name}) failed: {json.dumps(tr, ensure_ascii=False)[:500]}"
                    )

            if final_res is None:
                raise RuntimeError(f"{row['id']}: plan_steps did not include a final submit step")

            passed = bool(final_res.passed)
            if expect_pass and not passed:
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got final={passed} "
                    f"(reason={final_res.metrics.get('reason')}, "
                    f"pub_diff={last_test_res.get('public_diff') if last_test_res else None})"
                )
            if expect_pass and last_test_res is not None and not last_test_res.get("passed"):
                raise RuntimeError(
                    f"{row['id']}: repo.run_test failed: {json.dumps(last_test_res, ensure_ascii=False)[:500]}"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            # Collect ALL handover segments (pre-handover segments + final active window)
            segments: list[list[dict[str, Any]]] = []
            for ho in env.handover_events:
                segments.append(_clean_messages(copy.deepcopy(ho["pre_handover_messages"])))
            segments.append(_clean_messages(copy.deepcopy(env.messages)))

            any_loop = any(_assistant_has_loop(seg) for seg in segments)
            ws = env._require_ws()
            scratch_leaked = (ws / "dst" / "scratch").exists()
            if scratch_leaked:
                raise RuntimeError(f"{row['id']}: scratch/ leaked into dst://")

            return {
                "passed": passed,
                "public_passed": bool(last_test_res.get("passed")) if last_test_res else None,
                "public_reason": last_test_res.get("reason") if last_test_res else None,
                "final_reason": final_res.metrics.get("reason"),
                "score": float(final_res.reward),
                "verified_cases": final_res.metrics.get("verified_cases"),
                "artifact": final_res.metrics.get("artifact"),
                "telemetry": env.streaming_telemetry(),
                "segments": segments,
                "loops": 1 if any_loop else 0,
            }


def chunk_edit_ops(ops: list[dict[str, Any]], *, max_batch_bytes: int = 16000, max_items: int = 6) -> list[list[dict[str, Any]]]:
    """Split repo.edit operations into bounded-size batches so every assistant turn stays crisp."""
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_bytes = 0
    for op in ops:
        sz = len(json.dumps(op, ensure_ascii=False).encode("utf-8"))
        if cur and (cur_bytes + sz > max_batch_bytes or len(cur) >= max_items):
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(op)
        cur_bytes += sz
    if cur:
        batches.append(cur)
    return batches


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)
