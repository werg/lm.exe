"""Shared infrastructure for Frontier Section 3 Unified Superpower Revival."""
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
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from wave54_common import PERMISSIVE_LICENSES, detect_permissive_license  # noqa: E402

MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
OUT_DIR = REPO_ROOT / "runs/frontier-s3-unified-revival"
CACHE_S3 = Path("/tmp/frontier-s3-cache")
CACHE_S6 = Path("/tmp/stage6-oss-cache")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def world_digest(files: dict[str, bytes] | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="fs3_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def load_local_oss_repo(repo_dir: Path, git_url: str) -> tuple[Path, dict[str, str]]:
    """Verify a local real-OSS git checkout has a verified permissive license and return (path, provenance)."""
    if not (repo_dir / ".git").exists():
        raise RuntimeError(f"Expected local OSS git repo at {repo_dir}")
    commit = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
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
        raise RuntimeError(f"Repo {repo_dir} ({git_url}) license {lic!r} is not verified permissive")
    clean_url = git_url[:-4] if git_url.endswith(".git") else git_url
    return repo_dir, {"repo": clean_url, "revision": commit, "license": lic}


def find_license_text(repo_dir: Path) -> str:
    """Return upstream license notice text from repo_dir."""
    candidates = [
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "COPYING",
        "COPYING.txt", "LICENCE", "License.txt", "license", "license.txt",
        "license.md", "LICENSE.BSD", "LICENSE-APACHE", "LICENSE.rst",
    ]
    for name in candidates:
        p = repo_dir / name
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    for name in ("README.md", "README.rst", "README.txt"):
        p = repo_dir / name
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if "license" in txt.lower() or "bsd" in txt.lower() or "mit" in txt.lower():
                return txt[:4000]
    raise RuntimeError(f"No upstream license notice found in {repo_dir}")


def read_repo_snippet(repo_dir: Path, rel_paths: list[str], max_bytes_per_file: int = 12000) -> dict[str, str]:
    """Read verified real-OSS source files from repo_dir (plus LICENSE)."""
    out: dict[str, str] = {"LICENSE": find_license_text(repo_dir)}
    for rel in rel_paths:
        p = repo_dir / rel
        if not p.is_file():
            raise RuntimeError(f"Missing real-OSS file {rel} in {repo_dir}")
        raw = p.read_text(encoding="utf-8", errors="replace")
        if len(raw.encode("utf-8")) > max_bytes_per_file:
            raw = raw[:max_bytes_per_file] + "\n/* ... [upstream excerpt truncated for context budget] ... */\n"
        out[rel] = raw
    return out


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


def load_all_existing_ids() -> dict[str, set[str]]:
    """Load ALL task IDs across existing benchmarks and train pools for strict zero-leakage audit."""
    buckets: dict[str, set[str]] = {
        "eval_stage5_operators": set(),
        "specialist_inputs": set(),
        "stage5_futamura_f23": set(),
        "stage6_frontier_higher_order": set(),
        "wave28e_verilog_rtl": set(),
        "wave46_47_50_51": set(),
    }

    # 1. eval-stage5-operators.py
    spec = importlib.util.spec_from_file_location("eval_s5", REPO_ROOT / "tools/eval-stage5-operators.py")
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        eval_tasks, _ = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])
        for t in eval_tasks:
            for k in ("id", "task_id", "_eval_id"):
                if t.get(k):
                    buckets["eval_stage5_operators"].add(str(t[k]))

    # 2. specialist-inputs.json
    sp_manifest = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if sp_manifest.is_file():
        manifest = json.loads(sp_manifest.read_text(encoding="utf-8"))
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
                                buckets["specialist_inputs"].add(str(r[k]))

    # 3. Other pools
    extra_dirs = [
        ("stage5_futamura_f23", REPO_ROOT / "runs/stage5-futamura-f23-interactive"),
        ("stage6_frontier_higher_order", REPO_ROOT / "runs/stage6-frontier-higher-order"),
        ("wave28e_verilog_rtl", REPO_ROOT / "runs/wave28e-verilog-rtl"),
        ("wave46_47_50_51", REPO_ROOT / "runs/wave46-self-healing-opsd"),
        ("wave46_47_50_51", REPO_ROOT / "runs/wave47-ambiguous-recovery-idempotency"),
        ("wave46_47_50_51", REPO_ROOT / "runs/wave50-end-to-end-optimality-rl"),
        ("wave46_47_50_51", REPO_ROOT / "runs/universal-ir-wave51"),
    ]
    for bname, d in extra_dirs:
        if not d.is_dir():
            continue
        for fn in ("train.jsonl", "dev.jsonl", "eval.jsonl", "teacher.jsonl"):
            p = d / fn
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        buckets[bname].add(str(r[k]))
    return buckets


def _batch_read_workspace(env: Any, src_files: dict[str, str], dst_starter: dict[str, str] | None = None) -> list[str]:
    """Read all non-LICENSE source files (and any dst starter files) using batched `repo.read(requests=[...])`."""
    paths: list[str] = [f"src://{k}" for k in sorted(src_files) if k != "LICENSE"]
    if dst_starter:
        paths.extend(f"dst://{k}" for k in sorted(dst_starter))
    thoughts: list[str] = []
    # Chunk into batches of up to 8 paths (~12KB budget per batch)
    batch_size = 6
    for i in range(0, len(paths), batch_size):
        chunk = paths[i : i + batch_size]
        if len(chunk) == 1:
            req = {"path": chunk[0], "mode": "file", "maxBytes": 7500}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {chunk[0]}: {res}")
            thoughts.append(f"Read {chunk[0]} to inspect the source implementation and interface.")
        else:
            req = {"requests": [{"path": p, "mode": "file", "maxBytes": 4800} for p in chunk]}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"Batched repo.read failed on {chunk}: {res}")
            thoughts.append(
                f"Batch-read {len(chunk)} workspace files ({', '.join(chunk)}) in one parallel repo.read(requests=[...]) call."
            )
    return thoughts


def _build_edit_batches(edit_ops: list[dict[str, Any]], max_batch_bytes: int = 20000) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_bytes = 0
    for op in edit_ops:
        sz = len(json.dumps(op, ensure_ascii=False).encode("utf-8"))
        if cur and (cur_bytes + sz > max_batch_bytes or len(cur) >= 8):
            batches.append(cur)
            cur, cur_bytes = [], 0
        cur.append(op)
        cur_bytes += sz
    if cur:
        batches.append(cur)
    return batches


def run_transform_episode(
    row: dict[str, Any],
    ref_spec: dict[str, Any],
    *,
    store: Path,
    read_sources: bool = True,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step a TransformRepoEnv task through live Bubblewrap (supporting scratch://, <state_note>, context.handover)."""
    with tempfile.TemporaryDirectory(prefix="fs3_env_") as td:
        with create_interactive_env(
            row,
            artifact_dir=Path(td),
            repo_store=store,
            max_turns=30,
            obs_role="tool",
        ) as env:
            turn_thoughts: list[str] = []
            ver = row["verifier"]
            dst_starter = ver.get("target_starter_files") or {}

            if read_sources:
                turn_thoughts.extend(_batch_read_workspace(env, ver["workspace_files"], dst_starter))

            # Optional Track D long-horizon self-healing flow: scratch:// + <state_note> + context.handover!
            scratch_note = ref_spec.get("scratch_note") if expect_pass else None
            if scratch_note:
                sc_edits = [
                    {"file": "scratch://diagnosis.json", "json_content": scratch_note["diagnosis"]},
                    {"file": "scratch://recovery_plan.md", "content": scratch_note["plan_md"]},
                ]
                tc_sc = format_tool_call("repo.edit", {"edits": sc_edits})
                res_sc = env.step(tc_sc).tool_result
                if not res_sc.get("ok"):
                    raise RuntimeError(f"{row['id']}: scratch:// write failed: {res_sc}")
                turn_thoughts.append(
                    "Record structured root-cause diagnosis and recovery checklist in scratch:// "
                    "(batched repo.edit) before context.handover.\n"
                    f"<state_note>\n{scratch_note['state_note']}\n</state_note>"
                )

                if scratch_note.get("use_handover", True):
                    ho_raw = scratch_note["handover_state"]
                    ho_text = ho_raw if isinstance(ho_raw, str) else json.dumps(ho_raw, separators=(",", ":"))
                    tc_ho = format_tool_call(
                        "context.handover",
                        {"state": ho_text, "reason": "phase_boundary_diagnosis_to_repair"},
                    )
                    res_ho = env.step(tc_ho).tool_result
                    if not res_ho.get("ok"):
                        raise RuntimeError(f"{row['id']}: context.handover failed: {res_ho}")
                    turn_thoughts.append(
                        "Trigger context.handover to compact exploration history while retaining scratch://diagnosis.json and dst://."
                    )

                    # Read back scratch://diagnosis.json after handover to demonstrate durable scratch persistence!
                    tc_r_sc = format_tool_call(
                        "repo.read",
                        {"requests": [
                            {"path": "scratch://diagnosis.json", "mode": "file", "maxBytes": 4000},
                            {"path": "scratch://recovery_plan.md", "mode": "file", "maxBytes": 4000},
                        ]},
                    )
                    res_r_sc = env.step(tc_r_sc).tool_result
                    if not res_r_sc.get("ok"):
                        raise RuntimeError(f"{row['id']}: post-handover scratch read failed: {res_r_sc}")
                    turn_thoughts.append(
                        "Batch-read scratch://diagnosis.json and scratch://recovery_plan.md in the fresh window to execute the verified repair."
                    )

            # Build batched dst:// edits (always include required_source_copies via copy_from,
            # including on negative controls so negative controls are rejected on true semantic failure!)
            edit_ops: list[dict[str, Any]] = []
            req_copies = ver.get("required_source_copies", {})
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
            edit_thinking = ref_spec.get("edit_thinking", "Commit all target files in a single batched repo.edit call.")
            for bi, batch in enumerate(batches, 1):
                tc = format_tool_call("repo.edit", {"edits": batch})
                res = env.step(tc).tool_result
                if not res.get("ok"):
                    raise RuntimeError(f"{row['id']}: repo.edit batch {bi} failed: {res}")
                if len(batches) == 1:
                    turn_thoughts.append(edit_thinking)
                else:
                    turn_thoughts.append(f"{edit_thinking} (Batch {bi}/{len(batches)}.)")

            tc_test = format_tool_call("repo.run_test", {})
            test_res = env.step(tc_test).tool_result
            turn_thoughts.append("Run public Bubblewrap verification via repo.run_test.")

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

            # Attach thinking blocks to all assistant turns in full history (including pre-handover if any!)
            # Note: after context.handover, env.messages holds the active window; for SFT we verify env.messages!
            messages = copy.deepcopy(env.messages)
            # Align thoughts from the tail of turn_thoughts to assistant messages in env.messages
            asst_indices = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
            tail_thoughts = turn_thoughts[-len(asst_indices):] if len(asst_indices) <= len(turn_thoughts) else turn_thoughts
            for idx_pos, msg_i in enumerate(asst_indices):
                th = tail_thoughts[idx_pos] if idx_pos < len(tail_thoughts) else "Proceed cleanly to the next verified step."
                messages[msg_i]["content"] = [
                    {"type": "thinking", "thinking": th},
                    {"type": "text", "text": str(messages[msg_i]["content"])},
                ]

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
                "handover_count": len(getattr(env, "handover_events", []) or []),
                "used_scratch": bool(scratch_note),
            }


def run_rtl_episode(
    row: dict[str, Any],
    ref_spec: dict[str, Any],
    *,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step a real-OSS Verilog RTL task through live `RtlLoopEnv` (`iverilog` + `vvp` + VCD waveform diff)."""
    env = create_interactive_env(row, max_turns=4, obs_role="tool")
    env.reset()
    thoughts: list[str] = []

    if expect_pass:
        # Turn 1: simulate buggy starting module to observe the exact VCD waveform divergence!
        buggy_code = ref_spec["buggy_verilog"]
        tc1 = format_tool_call("simulate_verilog", {"verilog_code": buggy_code})
        step1 = env.step(tc1)
        r1 = step1.tool_result
        if r1.get("passed"):
            raise RuntimeError(f"{row['id']}: buggy_verilog unexpectedly passed RtlLoopEnv!")
        thoughts.append(
            "Simulate the provided buggy Verilog module with simulate_verilog to capture the exact "
            "iverilog/vvp VCD waveform divergence table."
        )

        # Turn 2: apply root-cause RTL fix and confirm 100% cycle-accurate VCD match!
        gold_code = ref_spec["golden_verilog"]
        tc2 = format_tool_call("simulate_verilog", {"verilog_code": gold_code})
        step2 = env.step(tc2)
        r2 = step2.tool_result
        if not r2.get("passed"):
            raise RuntimeError(f"{row['id']}: golden_verilog failed RtlLoopEnv: {r2}")
        thoughts.append(
            f"Waveform diff pinpointed the defect ({ref_spec['bug_summary']}). "
            "Apply the exact RTL repair and re-verify cycle-accurate VCD agreement."
        )

        # Turn 3: submit verified Verilog module
        final = env.step(f"```verilog\n{gold_code.strip()}\n```")
        thoughts.append("VCD simulation passed with 100% cycle accuracy; submit the verified Verilog module.")
        if not final.passed:
            raise RuntimeError(f"{row['id']}: final RTL submit failed: {final.metrics}")

        messages = copy.deepcopy(env.messages)
        ai = 0
        for m in messages:
            if m.get("role") == "assistant":
                th = thoughts[ai] if ai < len(thoughts) else "Submit verified Verilog module."
                m["content"] = [
                    {"type": "thinking", "thinking": th},
                    {"type": "text", "text": str(m["content"])},
                ]
                ai += 1
        return {
            "passed": True,
            "public_passed": True,
            "final_reason": "ok",
            "score": float(final.reward),
            "verified_cases": int(r2.get("total_cycles") or 1),
            "artifact": None,
            "messages": messages,
            "loops": 0,
            "rtl_cycle_accuracy": r2.get("cycle_accuracy"),
        }
    else:
        # Negative control: directly submit buggy Verilog and assert REJECT!
        final = env.step(f"```verilog\n{ref_spec['buggy_verilog'].strip()}\n```")
        if final.passed:
            raise RuntimeError(f"{row['id']}: negative RTL control unexpectedly PASSED!")
        return {
            "passed": False,
            "public_passed": False,
            "final_reason": final.metrics.get("reason") or "vcd_mismatch",
            "score": float(final.reward),
            "loops": 0,
        }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)
