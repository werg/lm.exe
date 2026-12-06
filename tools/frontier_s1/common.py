"""Shared real-OSS harvesting, oracle capture, and TransformRepoEnv stepping utilities for Frontier Section 1."""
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
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_s1.verifiers import (  # noqa: E402
    build_performance_spec,
    materialize_files,
    prepare_impl_target,
)
from tinker_multimodal import repo_snapshot, transform_cli  # noqa: E402
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from wave54_common import PERMISSIVE_LICENSES, detect_permissive_license  # noqa: E402

CACHE_DIR = Path(os.environ.get("FRONTIER_S1_OSS_CACHE", "/tmp/frontier-s1-cache"))
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def world_digest(files: Mapping[str, bytes] | None = None, directories: Sequence[str] = ()) -> str:
    with tempfile.TemporaryDirectory(prefix="fs1_wd_") as td:
        root = Path(td)
        for d in directories:
            (root / d).mkdir(parents=True, exist_ok=True)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return repo_snapshot.snapshot(root)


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
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True,
    ).strip()
    lic = detect_permissive_license(dest)
    if lic not in PERMISSIVE_LICENSES:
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
    return dest, {"repo": clean_url, "revision": commit, "license": lic}


def find_license_file(repo_dir: Path) -> tuple[str, str]:
    candidates = [
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "LICENSE.rst",
        "MIT-LICENSE.txt", "COPYING", "LICENCE", "License.txt", "license.txt",
        "license", "license.md", "LICENSE.BSD",
    ]
    for name in candidates:
        p = repo_dir / name
        if p.is_file():
            return "LICENSE", p.read_text(encoding="utf-8", errors="replace")
    for name in ("README.md", "README.rst", "README.txt"):
        p = repo_dir / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "license" in txt.lower() or "public domain" in txt.lower():
                return "LICENSE", txt[:4000]
    raise RuntimeError(f"No upstream LICENSE file found in {repo_dir}")


def capture_oracle_cases(
    source_files: Mapping[str, str | bytes],
    source_cmd: Mapping[str, Any],
    raw_cases: Sequence[Mapping[str, Any]],
    *,
    include_public_manifest: bool = False,
    allow_nonzero: bool = False,
) -> list[dict[str, Any]]:
    """Run the real-OSS source program inside Bubblewrap on each raw case and capture ground-truth
    `expected` (`exit`, `stdout`, `stderr`, `world_sha256`) and optional `public_world_manifest`.
    """
    captured: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="fs1_oracle_") as td:
        src_root = materialize_files(Path(td) / "src", source_files)
        target = prepare_impl_target(src_root, source_cmd)
        for idx, rc in enumerate(raw_cases):
            case: dict[str, Any] = {
                "argv": list(rc.get("argv") or []),
                "stdin": rc.get("stdin", ""),
            }
            if rc.get("stdout_codec"):
                case["stdout_codec"] = rc["stdout_codec"]
            if rc.get("directories"):
                case["directories"] = list(rc["directories"])
            if rc.get("files"):
                case["files"] = {
                    k: (v if isinstance(v, str) else b64_bytes(v))
                    for k, v in rc["files"].items()
                }
            if rc.get("env"):
                case["env"] = dict(rc["env"])
            manifest: list[Any] | None = [] if include_public_manifest else None
            obs, _ = transform_cli.observe(dict(case), target, manifest_out=manifest)
            if not allow_nonzero and obs["exit"] != 0:
                err_txt = base64.b64decode(obs["stderr"]).decode("utf-8", errors="replace")[:500]
                raise RuntimeError(f"Oracle case {idx} exited with {obs['exit']}: {err_txt}")
            case["expected"] = obs
            if include_public_manifest and manifest is not None:
                case["public_world_manifest"] = manifest
            captured.append(case)
    return captured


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


def load_all_existing_ids() -> dict[str, set[str]]:
    """Load ALL IDs across eval-stage5-operators.py, specialist-inputs.json,
    runs/stage5-futamura-f23-interactive/, and runs/stage6-frontier-higher-order/.
    """
    # 1. eval-stage5-operators.py
    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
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

    # 3. stage5-futamura-f23-interactive
    f23_ids: set[str] = set()
    for fn in ("train.jsonl", "dev.jsonl", "teacher.jsonl"):
        p = REPO_ROOT / "runs/stage5-futamura-f23-interactive" / fn
        if p.is_file():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    for k in ("id", "task_id"):
                        if r.get(k):
                            f23_ids.add(str(r[k]))

    # 4. stage6-frontier-higher-order
    s6_ids: set[str] = set()
    for fn in ("train.jsonl", "dev.jsonl", "teacher.jsonl"):
        p = REPO_ROOT / "runs/stage6-frontier-higher-order" / fn
        if p.is_file():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    for k in ("id", "task_id"):
                        if r.get(k):
                            s6_ids.add(str(r[k]))

    return {
        "eval_stage5": eval_ids,
        "specialist_inputs": specialist_ids,
        "stage5_f23": f23_ids,
        "stage6_higher_order": s6_ids,
    }


def _read_selected_sources(
    env: Any,
    workspace_files: Mapping[str, str],
    read_paths: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    """Batch-read source files cleanly (0 loops) while staying well under context budgets."""
    thoughts: list[tuple[str, str]] = []
    chosen = list(read_paths) if read_paths is not None else [
        n for n in sorted(workspace_files) if not n.startswith("LICENSE")
    ]
    small_files: list[tuple[str, str]] = []
    large_files: list[tuple[str, str]] = []
    for name in chosen:
        if name not in workspace_files:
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
            thoughts.append((f"Read src://{names[0]} to inspect the source implementation and static specification.", tc))
        else:
            req = {"requests": [{"path": f"src://{n}", "mode": "file", "maxBytes": 5200} for n in names]}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read batch failed on {names}: {res}")
            thoughts.append((f"Batch-read {', '.join('src://' + n for n in names)} in parallel to inspect source modules.", tc))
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
        if batch and (len(batch) >= 6 or batch_bytes + b_len > 4800):
            _flush()
        batch.append((name, body))
        batch_bytes += b_len
    _flush()

    for name, _ in large_files:
        req: dict[str, Any] = {"path": f"src://{name}", "mode": "file", "maxBytes": 7200}
        tc = format_tool_call("repo.read", req)
        res = env.step(tc).tool_result
        if not res.get("ok"):
            raise RuntimeError(f"repo.read failed on {name}: {res}")
        thoughts.append((f"Read leading section of src://{name} to verify core logic and exports.", tc))
        if res.get("truncated") and res.get("nextCursor"):
            # Read one continuation page for larger files while keeping context tight
            req2 = {"path": f"src://{name}", "mode": "file", "maxBytes": 7200, "cursor": res["nextCursor"]}
            tc2 = format_tool_call("repo.read", req2)
            res2 = env.step(tc2).tool_result
            if not res2.get("ok"):
                raise RuntimeError(f"repo.read page 2 failed on {name}: {res2}")
            thoughts.append((f"Read continuation page of src://{name} to inspect remaining handlers.", tc2))
    return thoughts


def _build_edit_batches(edit_ops: list[dict[str, Any]], max_batch_bytes: int = 18000) -> list[list[dict[str, Any]]]:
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
    """Step a Frontier Section 1 task through live Bubblewrap TransformRepoEnv and attach structured thinking."""
    with tempfile.TemporaryDirectory(prefix="fs1_env_") as td:
        with create_interactive_env(
            row,
            artifact_dir=Path(td),
            repo_store=store,
            max_turns=45,
            obs_role="tool",
        ) as env:
            turn_thoughts: list[str] = []
            if read_sources:
                read_meta = _read_selected_sources(
                    env,
                    row["verifier"]["workspace_files"],
                    read_paths=ref_spec.get("read_paths"),
                )
                turn_thoughts.extend(t for t, _ in read_meta)

            # Optional scratch:// working notes (structured planning / analysis offloading)
            if read_sources and ref_spec.get("scratch_note"):
                scratch_path = ref_spec.get("scratch_path", "scratch://analysis.json")
                s_edit = format_tool_call(
                    "repo.edit",
                    {"edits": [{"file": scratch_path, "json_content": ref_spec["scratch_note"]}]},
                )
                s_res = env.step(s_edit).tool_result
                if not s_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: scratch edit failed: {s_res}")
                turn_thoughts.append(f"Record structured specialization/analysis notes in {scratch_path} via json_content.")
                s_read = format_tool_call("repo.read", {"path": scratch_path, "mode": "file", "maxBytes": 4000})
                sr_res = env.step(s_read).tool_result
                if not sr_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: scratch read failed: {sr_res}")
                turn_thoughts.append(f"Verify recorded constraints from {scratch_path} before authoring dst://.")

            # Build dst:// edit operations (copy_from notices + target edits)
            edit_ops: list[dict[str, Any]] = []
            req_copies = row["verifier"].get("required_source_copies", {})
            if not ref_spec.get("skip_required_copies"):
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
                    turn_thoughts.append(f"{edit_thinking} (Batch {bi}/{len(batches)}: {', '.join(edited_names)}.)")

            test_tc = format_tool_call("repo.run_test", {})
            test_res = env.step(test_tc).tool_result
            turn_thoughts.append("Run public Bubblewrap verification via repo.run_test to verify build and semantics.")

            submit_text = ref_spec.get("submit_text", "Submit the verified target artifact.")
            final_res = env.step(submit_text)
            turn_thoughts.append("Public verification passed; submit the artifact for private and performance grading.")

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
                "performance": final_res.metrics.get("performance"),
                "artifact": final_res.metrics.get("artifact"),
                "messages": messages,
                "loops": int(final_res.metrics.get("loops", 0) or 0),
                "scratch_writes": int(final_res.metrics.get("scratch_writes", 0) or 0),
                "scratch_reads": int(final_res.metrics.get("scratch_reads", 0) or 0),
                "used_json_content": any("json_content" in op for op in edit_ops) or bool(ref_spec.get("scratch_note")),
                "used_copy_from": any("copy_from" in op for op in edit_ops),
            }


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)
