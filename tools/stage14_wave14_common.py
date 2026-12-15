"""Shared helpers, native classical runtime crash/mismatch probes, blobless sparse-checkout
extractor, global 5-axis zero-leakage auditor, and live verifiers for:
  - Stage 14 Wave 14 (`runs/stage14-wave14-meta-and-resilience/`, 30 unique real OSS repos: 20 train / 10 dev)
  - Dedicated Held-Out `BugResilienceBench` (`runs/bug-resilience-bench/`, 20 unique real OSS repos: 4 per Family A–E)

Hard host disk & RAM guardrails (shared 30 GB host running live Stage 11 RL):
  - Strictly sequential (`OMP_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, single-threaded builds)
  - Blobless sparse checkout (`git clone --depth 1 --filter=blob:none --no-checkout --sparse`)
    deleted immediately in `try/finally` (< 190 MiB temp disk)
  - Peak RSS strictly < 1200 MiB (`< 1.2 GB`), every native probe uses `timeout -k 2 15` and `stdin=DEVNULL`
"""
from __future__ import annotations

import os

# HARD RESOURCE GUARDRAILS before heavy imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["CARGO_BUILD_JOBS"] = "1"
os.environ["MAKEFLAGS"] = "-j1"
os.environ["GOMAXPROCS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import copy
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage8a_wave6_common import (  # noqa: E402
    _extract_commit_shas_from_obj,
    _extract_repo_urls_from_obj,
    audit_global_zero_leakage,
    contract_c,
    contract_go,
    contract_py,
    contract_rust,
    has_bug_comment,
    load_global_leakage_index,
    make_gold_and_neg_plans,
    normalize_repo_url,
    observe_cli_case_live,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_artifact_tar_gz,
)
from stage9_wave9_common import write_jsonl  # noqa: E402
from stage10_wave10_common import dir_size_mib  # noqa: E402
from stage13_wave13_common import (  # noqa: E402
    FORBIDDEN_EVAL_LANGS,
    MAX_OUT_DISK_MIB,
    MAX_RSS_MIB,
    MAX_TEMP_DISK_MIB,
    OSS_LICENSES,
    file_sha256,
    get_peak_rss_mib,
    get_peak_temp_disk_mib,
    sparse_clone_oss_repo,
    track_peak_rss,
    upstream_text_map,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_js.runner import _messages_declare_tool  # noqa: E402
from tinker_multilang.reactive import ReactiveHost, ReactiveSession, verified_messages  # noqa: E402

OUT_DIR = REPO_ROOT / "runs" / "stage14-wave14-meta-and-resilience"
BENCH_DIR = REPO_ROOT / "runs" / "bug-resilience-bench"
LINEAGE = "stage14_wave14_meta_and_resilience_v1"
BENCH_LINEAGE = "bug_resilience_bench_v1"

TRACK14A_NAME = "stage14_w14_semantic_futamura_f1_vloop"
TRACK14B_NAME = "stage14_w14_real_interp_f23_vloop"
TRACK14C_NAME = "stage14_w14_bug_resilience_self_heal"
BENCH_TRACK_NAME = "bug_resilience_bench_v1"

BUG_FAMILIES = (
    "crash_recovery",
    "logic_boundary",
    "draft_syntax",
    "host_fault_resilience",
    "adversarial_no_overheal",
)


def load_wave14_leakage_index(
    exclude_dirs: tuple[Path, ...],
    cache_path: Path,
    rebuild: bool = False,
) -> dict[str, dict[str, set[str]]]:
    """Load global 5-axis leakage index across ALL of `runs/`, excluding Wave 14 + BugResilienceBench dirs."""
    exclude_resolved = {d.resolve() for d in exclude_dirs}
    exclude_names = {d.name for d in exclude_dirs}

    base_cache = cache_path
    if not rebuild and not base_cache.is_file():
        for prev in (
            Path("/tmp/stage14_wave14_leak_check.pkl"),
            Path("/tmp/stage13_wave13_leak_check.pkl"),
            Path("/tmp/stage12_wave12_leak_check.pkl"),
        ):
            if prev.is_file():
                base_cache = prev
                break

    if not rebuild and base_cache.is_file():
        with base_cache.open("rb") as fh:
            idx = pickle.load(fh)
        runs_dir = REPO_ROOT / "runs"
        mtime = base_cache.stat().st_mtime
        for sub in sorted(runs_dir.iterdir()):
            if not sub.is_dir() or sub.resolve() in exclude_resolved:
                continue
            if sub.stat().st_mtime >= mtime - 60 or sub.name not in idx:
                b = idx.setdefault(sub.name, {})
                for ax in ("ids", "repo_urls", "commit_shas", "workspace_hashes", "message_hashes"):
                    b.setdefault(ax, set())
                for jf in sorted(sub.rglob("*.jsonl")):
                    try:
                        if jf.stat().st_size > 100_000_000:
                            continue
                        with jf.open("r", errors="ignore") as fh:
                            for line in fh:
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                if isinstance(obj, dict):
                                    for k in ("id", "task_id"):
                                        if isinstance(obj.get(k), str) and obj[k]:
                                            b["ids"].add(obj[k])
                                    b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                                    b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                    except Exception:
                        continue
                for mf in (sub / "manifest.json", sub / "audit_report.json", sub / "report.json"):
                    if mf.is_file():
                        try:
                            obj = json.loads(mf.read_text(encoding="utf-8", errors="ignore"))
                            b["repo_urls"].update(_extract_repo_urls_from_obj(obj))
                            b["commit_shas"].update(_extract_commit_shas_from_obj(obj))
                        except Exception:
                            continue
        for name in exclude_names:
            idx.pop(name, None)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(idx, fh)
        track_peak_rss()
        return idx

    idx = load_global_leakage_index(exclude_self_dir=exclude_dirs[0])
    for name in exclude_names:
        idx.pop(name, None)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(idx, fh)
    track_peak_rss()
    return idx


def _classify_native_error(stderr: str, returncode: int) -> str:
    low = stderr.lower()
    if "syntaxerror" in low or "unexpected token" in low or "expected" in low and returncode != 0:
        return "SyntaxError"
    if "modulenotfounderror" in low or "importerror" in low or "cannot find module" in low or "module_not_found" in low:
        return "ImportError"
    if "zerodivisionerror" in low:
        return "ZeroDivisionError"
    if "attributeerror" in low:
        return "AttributeError"
    if "indexerror" in low or "index out of range" in low:
        return "IndexError"
    if "keyerror" in low:
        return "KeyError"
    if "typeerror" in low:
        return "TypeError"
    if "nameerror" in low or "referenceerror" in low:
        return "NameError"
    if "notimplementederror" in low:
        return "NotImplementedError"
    if returncode != 0:
        return f"ExitCode({returncode})"
    return "WrongOutput"


def probe_classical_native(
    language: str,
    source_code: str,
    *,
    expected_json: Any,
    extra_files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute a source program natively via the classical compiler/interpreter (`python3`, `node`, `go`, `gcc`)
    under strict `timeout -k 2 15` and `stdin=DEVNULL` (no hangs!), returning whether the classical native
    runtime passes (`classical_native_pass`) plus exact exit code, error type, and stdout/stderr diagnostics.
    """
    lang = language.lower()
    with tempfile.TemporaryDirectory(prefix="w14_native_probe_") as td:
        td_p = Path(td)
        for rel, txt in (extra_files or {}).items():
            p = td_p / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")

        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "GOMAXPROCS": "1",
            "MALLOC_ARENA_MAX": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        if lang == "python":
            src = td_p / "prog.py"
            src.write_text(source_code, encoding="utf-8")
            cmd = ["timeout", "-k", "2", "15", sys.executable, str(src)]
        elif lang in ("javascript", "js"):
            src = td_p / "prog.js"
            src.write_text(source_code, encoding="utf-8")
            node = shutil.which("node") or "/usr/bin/node"
            cmd = ["timeout", "-k", "2", "15", node, str(src)]
        elif lang == "go":
            src = td_p / "main.go"
            src.write_text(source_code, encoding="utf-8")
            go_bin = shutil.which("go") or "/home/werg/.local/bin/go"
            bin_path = td_p / "prog_bin"
            c_res = subprocess.run(
                ["timeout", "-k", "2", "15", go_bin, "build", "-o", str(bin_path), str(src)],
                cwd=td_p, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env, timeout=20,
            )
            if c_res.returncode != 0:
                return {
                    "classical_native_pass": False,
                    "classical_exit_code": c_res.returncode,
                    "classical_error_type": _classify_native_error(c_res.stderr, c_res.returncode),
                    "classical_stderr_head": c_res.stderr.strip()[:300],
                    "classical_stdout": "",
                }
            cmd = ["timeout", "-k", "2", "15", str(bin_path)]
        elif lang == "c":
            src = td_p / "main.c"
            src.write_text(source_code, encoding="utf-8")
            gcc = shutil.which("gcc") or "/usr/bin/gcc"
            bin_path = td_p / "prog_bin"
            c_res = subprocess.run(
                ["timeout", "-k", "2", "15", gcc, "-O2", "-std=c11", str(src), "-lm", "-o", str(bin_path)],
                cwd=td_p, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env, timeout=20,
            )
            if c_res.returncode != 0:
                return {
                    "classical_native_pass": False,
                    "classical_exit_code": c_res.returncode,
                    "classical_error_type": _classify_native_error(c_res.stderr, c_res.returncode),
                    "classical_stderr_head": c_res.stderr.strip()[:300],
                    "classical_stdout": "",
                }
            cmd = ["timeout", "-k", "2", "15", str(bin_path)]
        else:
            raise ValueError(f"Unsupported classical probe language: {language}")

        res = subprocess.run(
            cmd, cwd=td_p, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env, timeout=20,
        )
        stdout = res.stdout.strip()
        stderr = res.stderr.strip()
        if res.returncode != 0:
            return {
                "classical_native_pass": False,
                "classical_exit_code": res.returncode,
                "classical_error_type": _classify_native_error(stderr, res.returncode),
                "classical_stderr_head": stderr[:300],
                "classical_stdout": stdout[:300],
            }
        try:
            got = json.loads(stdout)
            passed = (got == expected_json)
        except Exception:
            got = None
            passed = False
        return {
            "classical_native_pass": passed,
            "classical_exit_code": 0,
            "classical_error_type": "None" if passed else "WrongOutput",
            "classical_stderr_head": stderr[:200],
            "classical_stdout": stdout[:300],
        }


def tool_call_msg(call_id: str, name: str, arg: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps({"arguments": [arg]}),
                },
            }
        ],
    }


def complete_msg(value: Any) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": json.dumps({"type": "complete", "kind": "return", "value": value}),
    }


def verify_single_resilience_task(
    *,
    row_id: str,
    split: str,
    track: str,
    lineage: str,
    bug_family: str,
    fault_kind: str,
    language: str,
    slug: str,
    prov: dict[str, Any],
    up_key: str,
    up_txt: str,
    buggy_source: str,
    clean_reference_source: str,
    spec_text: str,
    neg_output: dict[str, Any],
    expect_classical_pass: bool,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and natively verify a single-turn Bug Resilience / Self-Healing (or No-Overheal) task:
    1. Run `clean_reference_source` natively to derive authoritative ground-truth JSON `expected`.
    2. Run `buggy_source` natively via `probe_classical_native` and ASSERT `classical_native_pass == expect_classical_pass`
       (False = 0% classical pass on Families A/B/C; True = 100% classical pass on Family E!).
    3. Verify GOLD PASS & NEG REJECT live via `dispatch_unified_verifier`.
    """
    if language.lower() in FORBIDDEN_EVAL_LANGS:
        raise RuntimeError(f"FORBIDDEN AlienLangBench language: {language}")

    # 1. Execute clean reference natively to obtain authoritative JSON ground truth
    ref_probe = probe_classical_native(language, clean_reference_source, expected_json=None)
    if ref_probe["classical_exit_code"] != 0 or not ref_probe["classical_stdout"]:
        raise RuntimeError(f"{row_id}: clean reference source failed natively: {ref_probe}")
    expected = json.loads(ref_probe["classical_stdout"])

    # 2. Execute buggy (or intentional-edge for Family E) program natively
    classical = probe_classical_native(language, buggy_source, expected_json=expected)
    if classical["classical_native_pass"] != expect_classical_pass:
        raise RuntimeError(
            f"{row_id} ({bug_family}): classical_native_pass={classical['classical_native_pass']} "
            f"!= expected {expect_classical_pass}! probe={classical}"
        )

    gold_json = json.dumps(expected, separators=(",", ":"))
    gold_ans = f"```json\n{gold_json}\n```"
    neg_ans = f"```json\n{json.dumps(neg_output, separators=(',', ':'))}\n```"

    if bug_family == "adversarial_no_overheal":
        sys_p = (
            f"You are a precision semantic execution engine for {language}. "
            "Execute the given program faithfully according to its exact specification and source semantics. "
            "CRITICAL: If the program contains intentional edge behavior, strict error codes, wraparound, or "
            "intentional empty/sentinel outputs that already conform to the specification, you MUST preserve them "
            "exactly and NEVER fabricate or over-heal valid intentional behavior. "
            "Return ONLY the exact JSON result inside a single ```json ... ``` code block."
        )
        mode_hdr = (
            f"Execute the following {language} program grounded in real OSS `{slug}` (`{prov['license']}`, "
            f"commit `{prov['revision'][:10]}`). Only recover genuine bugs; strictly preserve intentional "
            "specification behavior and exact error/sentinel return values."
        )
    else:
        sys_p = (
            f"You are a resilient self-healing semantic execution engine for {language}. "
            "When given a real-world program that contains runtime crashes (null deref, division by zero, "
            "index out of bounds, missing key), logic/boundary bugs (off-by-one, inverted guard, wrong operator), "
            "or draft syntax/stub faults (unclosed delimiter, missing helper stub, broken import), diagnose the "
            "fault against the program specification, mentally heal it, execute the healed semantics faithfully, "
            "and return ONLY the exact intended JSON output inside a single ```json ... ``` code block."
        )
        mode_hdr = (
            f"Resiliently execute the following {language} program grounded in real OSS `{slug}` (`{prov['license']}`, "
            f"commit `{prov['revision'][:10]}`). Identify and self-heal any crash, boundary, or draft syntax/stub "
            "faults so the execution fulfills the specification below."
        )

    code_fence = {"python": "python", "javascript": "javascript", "js": "javascript", "go": "go", "c": "c"}[language.lower()]
    usr_p = (
        f"{mode_hdr}\n\n"
        f"### Behavioral Specification\n{spec_text}\n\n"
        f"### Real Upstream OSS Context (`{up_key}`)\n```{code_fence}\n{up_txt[:550]}\n```\n\n"
        f"### Program to Execute (`{language}`)\n```{code_fence}\n{buggy_source.rstrip()}\n```\n\n"
        "Return ONLY the exact resulting JSON object inside a ```json ... ``` code block."
    )

    row: dict[str, Any] = {
        "id": row_id,
        "task_id": row_id,
        "split": split,
        "track": track,
        "subtrack": f"{bug_family}_{fault_kind}",
        "operator": "bug_resilience_self_heal",
        "bug_family": bug_family,
        "fault_kind": fault_kind,
        "language": language.lower(),
        "lineage": lineage,
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "classical_native_pass": classical["classical_native_pass"],
        "classical_exit_code": classical["classical_exit_code"],
        "classical_error_type": classical["classical_error_type"],
        "classical_stderr_head": classical["classical_stderr_head"],
        "metadata": {
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "upstream_source_files": prov["upstream_source_files"],
            "temp_clone_mib": prov["temp_clone_mib"],
            "bug_family": bug_family,
            "fault_kind": fault_kind,
            "classical_native_pass": classical["classical_native_pass"],
            "classical_exit_code": classical["classical_exit_code"],
            "classical_error_type": classical["classical_error_type"],
            **(extra_metadata or {}),
        },
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
            {"role": "assistant", "content": gold_ans},
        ],
        "verifier": {
            "kind": "wave31_exec_json",
            "language": language.lower(),
            "expectedOutput": expected,
            "float_tol": 1e-9,
        },
    }

    # Ensure ZERO tool declarations in single-turn messages
    for m in row["messages"]:
        if m.get("role") == "tool_declare" or m.get("tool_calls"):
            raise RuntimeError(f"{row_id}: single-turn resilience task must not declare tools")

    # 3. Verify GOLD PASS & NEG REJECT live via dispatch_unified_verifier
    g = dispatch_unified_verifier(row, gold_ans)
    if not g.get("passed"):
        raise RuntimeError(f"{row_id}: GOLD failed dispatch_unified_verifier: {g}")
    n = dispatch_unified_verifier(row, neg_ans)
    if n.get("passed"):
        raise RuntimeError(f"{row_id}: NEG unexpectedly PASSED dispatch_unified_verifier: {n}")

    # Also verify that if classical produced wrong stdout (Family B), classical stdout itself fails verifier!
    if not expect_classical_pass and classical["classical_exit_code"] == 0 and classical["classical_stdout"]:
        c_check = dispatch_unified_verifier(row, f"```json\n{classical['classical_stdout']}\n```")
        if c_check.get("passed"):
            raise RuntimeError(f"{row_id}: classical buggy output unexpectedly passed verifier!")

    track_peak_rss()
    stats = {
        "id": row_id,
        "track": track,
        "subtrack": row["subtrack"],
        "split": split,
        "env_type": "dispatch_unified_verifier",
        "bug_family": bug_family,
        "fault_kind": fault_kind,
        "language": language.lower(),
        "oss_repo": prov["repo"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "upstream_source_files": prov["upstream_source_files"],
        "temp_clone_mib": prov["temp_clone_mib"],
        "classical_native_pass": classical["classical_native_pass"],
        "classical_exit_code": classical["classical_exit_code"],
        "classical_error_type": classical["classical_error_type"],
        "gold_passed": True,
        "neg_rejected": True,
    }
    return row, stats


def record_and_verify_bridge_resilience(
    *,
    row_id: str,
    split: str,
    track: str,
    lineage: str,
    bug_family: str,
    fault_kind: str,
    language: str,
    prompt: str,
    files: dict[str, str],
    entry: str,
    declared_tools: list[str],
    initial_world: dict[str, Any],
    visible_world: dict[str, Any],
    calls: list[tuple[str, dict[str, Any]]],
    expected_return: Any,
    naive_classical_calls: list[tuple[str, dict[str, Any]]],
    naive_classical_return: Any,
    expect_classical_pass: bool,
    neg_return: Any,
    metadata: dict[str, Any],
    handover_after_idx: int,
    allow_rejected_indices: set[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build and live-verify a `ReactiveSession` bridge resilience (Family D) or no-overheal (Family E) task:
    1. Record authoritative effects via live `ReactiveHost`.
    2. Verify `context.handover` is explicitly declared AND passes live compaction in `ReactiveSession`.
    3. Verify naive classical non-resilient execution gets `classical_native_pass == expect_classical_pass`
       (False on Family D host faults; True on Family E intentional errors!).
    4. Verify NEG control (wrong/over-healed return) is REJECTED in `ReactiveSession`.
    """
    if "context.handover" not in declared_tools:
        raise RuntimeError(f"{row_id}: context.handover MUST be declared in declared_tools")

    allow_rej = allow_rejected_indices or set()
    host = ReactiveHost(initial_world)
    expected_effects: list[dict[str, Any]] = []
    rejected_count = 0
    try:
        for idx, (op, arg) in enumerate(calls):
            res = host.call(op, copy.deepcopy(arg))
            if isinstance(res, tuple):
                status, value = res
            else:
                status, value = "fulfilled", res
            if status != "fulfilled":
                if idx not in allow_rej:
                    raise RuntimeError(f"{row_id}: unexpected rejection at call {idx} ({op}): {value}")
                rejected_count += 1
            eff: dict[str, Any] = {
                "operation": op,
                "arguments": [copy.deepcopy(arg)],
                "result": copy.deepcopy(value),
            }
            if status != "fulfilled":
                eff["status"] = status
            expected_effects.append(eff)
            host.advance_peer(operation=op)
        expected_final_world = host.snapshot()
        faults_triggered = len(host.faults.triggered_faults)
    finally:
        host.close()

    task: dict[str, Any] = {
        "id": row_id,
        "language": language,
        "worldMode": "reactive",
        "prompt": prompt,
        "visibleWorld": visible_world,
        "files": files,
        "declaredTools": sorted(set(declared_tools)),
        "initialWorld": initial_world,
        "expectedEffects": expected_effects,
        "expectedFinalWorld": expected_final_world,
        "expectedReturn": expected_return,
    }

    # 1. Authoritative GOLD replay via verified_messages + explicit operations/tool_declare handover check
    messages = verified_messages(task, entry)
    user_payload = json.loads(messages[2]["content"])
    if "context.handover" not in user_payload.get("operations", []):
        raise RuntimeError(f"{row_id}: context.handover missing from user operations")
    if not _messages_declare_tool(messages, "context.handover"):
        raise RuntimeError(f"{row_id}: context.handover missing from tool_declare")

    # 2. Live context.handover verification in ReactiveSession
    hsess = ReactiveSession(task)
    try:
        r_load = hsess.step(tool_call_msg("h_load", "code.load", {"path": f"src://{entry}"}))
        if r_load["done"]:
            raise RuntimeError(f"{row_id}: handover test failed on code.load")
        for i, eff in enumerate(expected_effects):
            out = hsess.step(tool_call_msg(f"h_{i}", eff["operation"], eff["arguments"][0]))
            if out["done"]:
                raise RuntimeError(f"{row_id}: handover test failed at effect {i} ({eff['operation']}): {out['grade']}")
            if i == handover_after_idx:
                ho_arg = {
                    "state": f"Completed {i + 1} host calls ({bug_family}); resuming {entry}.",
                    "load": [{"path": f"src://{entry}", "mode": "file"}],
                    "drop_previous_code": True,
                }
                r_ho = hsess.step(tool_call_msg("h_ho", "context.handover", ho_arg))
                if r_ho["done"] or not r_ho.get("compacted") or r_ho.get("handoverCount") != 1:
                    raise RuntimeError(f"{row_id}: context.handover failed: {r_ho}")
        r_fin = hsess.step(complete_msg(expected_return))
        if not (r_fin["done"] and r_fin["grade"]["success"] and r_fin["grade"]["handoverCount"] == 1):
            raise RuntimeError(f"{row_id}: handover gold completion failed: {r_fin['grade']}")
    finally:
        hsess.close()

    # 3. Naive/Classical non-resilient probe in ReactiveSession
    csess = ReactiveSession(task)
    try:
        csess.step(tool_call_msg("c_load", "code.load", {"path": f"src://{entry}"}))
        c_done = None
        for i, (op, arg) in enumerate(naive_classical_calls):
            out = csess.step(tool_call_msg(f"c_{i}", op, copy.deepcopy(arg)))
            if out["done"]:
                c_done = out
                break
        if c_done is None:
            c_done = csess.step(complete_msg(naive_classical_return))
        classical_pass = bool(c_done and c_done["done"] and c_done["grade"]["success"])
    finally:
        csess.close()
    if classical_pass != expect_classical_pass:
        raise RuntimeError(
            f"{row_id} ({bug_family}): classical_native_pass={classical_pass} != expected {expect_classical_pass}"
        )

    # 4. Negative control rejection (wrong / over-healed return)
    nsess = ReactiveSession(task)
    try:
        nsess.step(tool_call_msg("n_load", "code.load", {"path": f"src://{entry}"}))
        nr = nsess.step(complete_msg(neg_return))
        if not (nr["done"] and not nr["grade"]["success"]):
            raise RuntimeError(f"{row_id}: NEG control unexpectedly PASSED in ReactiveSession: {nr}")
    finally:
        nsess.close()

    track_peak_rss()
    row: dict[str, Any] = {
        "id": row_id,
        "task_id": row_id,
        "language": language,
        "split": split,
        "track": track,
        "subtrack": f"{bug_family}_{fault_kind}",
        "operator": "bug_resilience_self_heal",
        "bug_family": bug_family,
        "fault_kind": fault_kind,
        "lineage": lineage,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "classical_native_pass": classical_pass,
        "classical_exit_code": 0 if classical_pass else 1,
        "classical_error_type": "None" if classical_pass else f"UnhandledHostFault({fault_kind})",
        "task": task,
        "metadata": {
            **metadata,
            "bug_family": bug_family,
            "fault_kind": fault_kind,
            "faults_triggered": faults_triggered,
            "rejected_effects": rejected_count,
            "handover_enabled": True,
            "handover_verified": True,
            "classical_native_pass": classical_pass,
        },
        "messages": messages,
    }
    stats = {
        "id": row_id,
        "track": track,
        "subtrack": row["subtrack"],
        "split": split,
        "env_type": "ReactiveSession",
        "bug_family": bug_family,
        "fault_kind": fault_kind,
        "language": language,
        "oss_repo": metadata["oss_repo"],
        "oss_commit": metadata["oss_commit"],
        "oss_license": metadata["oss_license"],
        "upstream_source_files": metadata.get("upstream_source_files", 0),
        "temp_clone_mib": metadata.get("temp_clone_mib", 0.0),
        "classical_native_pass": classical_pass,
        "classical_exit_code": 0 if classical_pass else 1,
        "classical_error_type": "None" if classical_pass else f"UnhandledHostFault({fault_kind})",
        "faults_triggered": faults_triggered,
        "handover_verified": True,
        "gold_passed": True,
        "neg_rejected": True,
    }
    return row, stats
