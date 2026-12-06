"""Performance-gated & effectful specialization, self-hosting T-diagram fixpoint,
and differential counterexample verifiers — natively compatible with TransformRepoEnv
(`repo_transform_cli`) and `transform_cli.compare_performance` inside Bubblewrap.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from tinker_multimodal import repo_snapshot, transform_cli, transform_script
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.semantic_json import observation as semantic_json_observation

DEFAULT_DYNAMIC_EVAL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("python_eval", r"\beval\s*\("),
    ("python_exec", r"\bexec\s*\("),
    ("js_new_function", r"\bnew\s+Function\s*\("),
    ("js_vm_run", r"\bvm\.runIn(?:New|This|Host)?Context\s*\("),
    ("c_system_exec", r"\b(?:system|popen)\s*\("),
    ("py_subprocess", r"\bsubprocess\.(?:run|Popen|check_output|call)\s*\("),
)

SOURCE_EXTENSIONS: frozenset[str] = frozenset({
    ".c", ".h", ".cc", ".cpp", ".hpp", ".go", ".py", ".js", ".mjs", ".cjs", ".rb", ".rs", ".zig",
})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def materialize_files(root: Path, files: Mapping[str, str | bytes]) -> Path:
    """Write a mapping of relative paths -> str/bytes into `root`."""
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            p.write_bytes(content)
        else:
            p.write_text(content, encoding="utf-8")
    return root


def build_performance_spec(
    source_files: Mapping[str, str | bytes],
    source_cmd: Mapping[str, Any] | list[str],
    case_indices: Sequence[int],
    *,
    pairs: int = 6,
    seed: int = 24163,
    reward_artifact_size: bool = True,
) -> dict[str, Any]:
    """Compute a cryptographically pinned `verifier['performance']` spec for TransformRepoEnv."""
    if not (6 <= pairs <= 20 and pairs % 2 == 0):
        raise ValueError(f"pairs must be an even integer in [6, 20], got {pairs}")
    if not case_indices:
        raise ValueError("case_indices must be non-empty")
    with tempfile.TemporaryDirectory(prefix="fs1_perf_fp_") as td:
        src_root = materialize_files(Path(td) / "src", source_files)
        identity, _, _ = transform_cli.fingerprint_source(src_root, source_cmd)
    return {
        "source": identity,
        "case_indices": [int(i) for i in case_indices],
        "pairs": int(pairs),
        "seed": int(seed),
        "reward_artifact_size": bool(reward_artifact_size),
    }


def _deployed_tree_bytes(root: Path, *, ignore_names: frozenset[str] = frozenset()) -> int:
    total = 0
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink() and p.name not in ignore_names:
            total += p.stat().st_size
    return total


def check_residual_optimality(
    target_root: Path,
    *,
    source_root: Path | None = None,
    max_size_ratio: float | None = None,
    max_target_bytes: int | None = None,
    forbidden_patterns: Sequence[str] = (),
    required_patterns: Sequence[str] = (),
    forbid_dynamic_eval: bool = True,
    allowed_extensions: frozenset[str] | None = None,
    ignore_files: frozenset[str] = frozenset({"LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE"}),
) -> dict[str, Any]:
    """Static optimality / compactness / constant-folding gate on a specialized target tree."""
    exts = allowed_extensions if allowed_extensions is not None else SOURCE_EXTENSIONS
    target_bytes = _deployed_tree_bytes(target_root, ignore_names=ignore_files)
    source_bytes = _deployed_tree_bytes(source_root, ignore_names=ignore_files) if source_root is not None else None
    size_ratio = (target_bytes / source_bytes) if (source_bytes and source_bytes > 0) else None

    code_chunks: list[tuple[str, str]] = []
    for p in sorted(target_root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(target_root).as_posix()
        if p.name in ignore_files or rel in ignore_files:
            continue
        if p.suffix.lower() in exts or p.suffix == "":
            try:
                code_chunks.append((rel, p.read_text(encoding="utf-8")))
            except UnicodeDecodeError:
                continue

    combined_code = "\n".join(text for _, text in code_chunks)
    reasons: list[str] = []
    matched_forbidden: list[dict[str, str]] = []
    matched_required: list[str] = []
    missing_required: list[str] = []

    if max_target_bytes is not None and target_bytes > max_target_bytes:
        reasons.append(f"target_bytes_exceeded:{target_bytes}>{max_target_bytes}")
    if max_size_ratio is not None and size_ratio is not None and size_ratio > max_size_ratio:
        reasons.append(f"size_ratio_exceeded:{size_ratio:.3f}>{max_size_ratio:.3f}")

    if forbid_dynamic_eval:
        for label, pat in DEFAULT_DYNAMIC_EVAL_PATTERNS:
            for rel, text in code_chunks:
                if re.search(pat, text):
                    matched_forbidden.append({"file": rel, "rule": label, "pattern": pat})
                    reasons.append(f"dynamic_eval_forbidden:{label}:{rel}")
                    break

    for pat in forbidden_patterns:
        for rel, text in code_chunks:
            if re.search(pat, text, flags=re.MULTILINE):
                matched_forbidden.append({"file": rel, "rule": "custom_forbidden", "pattern": pat})
                reasons.append(f"forbidden_pattern_matched:{pat}:{rel}")
                break

    for pat in required_patterns:
        if re.search(pat, combined_code, flags=re.MULTILINE):
            matched_required.append(pat)
        else:
            missing_required.append(pat)
            reasons.append(f"required_pattern_missing:{pat}")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "target_bytes": target_bytes,
        "source_bytes": source_bytes,
        "size_ratio": round(size_ratio, 4) if size_ratio is not None else None,
        "scanned_files": [rel for rel, _ in code_chunks],
        "matched_required": matched_required,
        "missing_required": missing_required,
        "matched_forbidden": matched_forbidden,
    }


def grade_compositional_specialization(
    store: Path,
    handle: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    source_root: Path,
    source_cmd: Mapping[str, Any] | list[str],
    perf_spec: Mapping[str, Any],
    min_speedup: float = 1.25,
    max_median_ratio: float | None = None,
    min_faster_pairs: int | None = None,
    min_seconds_saved: float = 0.001,
    optimality_spec: Mapping[str, Any] | None = None,
    public_feedback: bool = False,
) -> dict[str, Any]:
    """Multi-stage compositional grading:
    1) Semantic equivalence in Bubblewrap via `transform_cli.verify`
    2) Real wall-clock speedup measurement via `transform_cli.compare_performance` (AB/BA pinned CPU)
    3) Residual compactness & constant-folding optimality check
    """
    perf_tuple = (source_root, source_cmd, dict(perf_spec))
    base = transform_cli.verify(
        store, dict(handle), list(cases),
        public_feedback=public_feedback,
        performance=perf_tuple,
    )
    semantic_passed = bool(base.get("passed"))
    if not semantic_passed:
        return {
            **base,
            "passed": False,
            "semantic_passed": False,
            "performance_passed": False,
            "optimality_passed": False,
            "reason": str(base.get("reason") or "semantic_mismatch"),
        }

    perf = base.get("performance") or {}
    summaries = perf.get("summaries") or []
    ratio_limit = max_median_ratio if max_median_ratio is not None else (1.0 / max(min_speedup, 1e-6))
    pairs = int(perf_spec.get("pairs", 6))
    req_faster = min_faster_pairs if min_faster_pairs is not None else max(1, pairs - 1)

    perf_reasons: list[str] = []
    if perf.get("status") != "measured" or not summaries:
        perf_reasons.append(f"performance_unavailable:{perf.get('status')}:{perf.get('reason', '')}")
        conservative_ratio = None
        conservative_speedup = None
    else:
        conservative_ratio = max(float(s["median_ratio"]) for s in summaries)
        conservative_speedup = (1.0 / conservative_ratio) if conservative_ratio > 0 else float("inf")
        if conservative_ratio > ratio_limit:
            perf_reasons.append(
                f"speedup_gate_failed:ratio={conservative_ratio:.4f}>limit={ratio_limit:.4f}"
                f"(speedup={conservative_speedup:.2f}x<min={min_speedup:.2f}x)"
            )
        for s in summaries:
            if float(s["median_seconds_saved"]) < min_seconds_saved:
                perf_reasons.append(
                    f"seconds_saved_below_floor:case={s['case_index']}:"
                    f"{float(s['median_seconds_saved']):.5f}s<{min_seconds_saved:.5f}s"
                )
            if int(s["faster_pairs"]) < req_faster:
                perf_reasons.append(
                    f"faster_pairs_insufficient:case={s['case_index']}:"
                    f"{int(s['faster_pairs'])}/{pairs}<{req_faster}"
                )

    performance_passed = len(perf_reasons) == 0

    with checkout(store, handle["artifact_id"]) as (_, target_root):
        opt_kwargs = dict(optimality_spec or {})
        optimality = check_residual_optimality(
            target_root,
            source_root=source_root,
            **opt_kwargs,
        )
    optimality_passed = bool(optimality["passed"])

    overall_passed = semantic_passed and performance_passed and optimality_passed
    if overall_passed:
        reason = "ok"
    elif not performance_passed:
        reason = perf_reasons[0]
    else:
        reason = optimality["reasons"][0] if optimality["reasons"] else "optimality_failed"

    return {
        **base,
        "passed": overall_passed,
        "reason": reason,
        "semantic_passed": semantic_passed,
        "performance_passed": performance_passed,
        "performance_reasons": perf_reasons,
        "conservative_median_ratio": round(conservative_ratio, 5) if conservative_ratio is not None else None,
        "conservative_speedup": round(conservative_speedup, 3) if conservative_speedup is not None else None,
        "optimality_passed": optimality_passed,
        "optimality": optimality,
    }


def grade_effectful_specialization(
    store: Path,
    handle: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    source_root: Path | None = None,
    source_cmd: Mapping[str, Any] | list[str] | None = None,
    perf_spec: Mapping[str, Any] | None = None,
    optimality_spec: Mapping[str, Any] | None = None,
    require_world_mutation: bool = True,
    require_stderr_or_nonzero: bool = False,
    min_speedup: float | None = None,
    public_feedback: bool = False,
) -> dict[str, Any]:
    """Grade effectful & stateful specialization preserving exact observable I/O effects:
    - Exact filesystem tree state (`world_sha256`), `stdout`, `stderr`, and `exit` codes
    - Verifies genuine observable effect coverage across cases
    - Optional residual optimality & speedup checks
    """
    mutated_cases = 0
    stderr_cases = 0
    nonzero_cases = 0
    for case in cases:
        exp = case.get("expected") or {}
        init_files = {
            name: base64.b64decode(encoded, validate=True)
            for name, encoded in (case.get("files") or {}).items()
        }
        with tempfile.TemporaryDirectory(prefix="fs1_init_world_") as td:
            w = Path(td) / "world"
            w.mkdir()
            for d in case.get("directories", []):
                (w / transform_cli.guest_path(d)).mkdir(parents=True, exist_ok=True)
            for name, raw in init_files.items():
                f = w / transform_cli.guest_path(name)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(raw)
            init_sha = repo_snapshot.snapshot(w)
        if exp.get("world_sha256") != init_sha:
            mutated_cases += 1
        if base64.b64decode(exp.get("stderr", ""), validate=True):
            stderr_cases += 1
        if int(exp.get("exit", 0)) != 0:
            nonzero_cases += 1

    effect_summary = {
        "total_cases": len(cases),
        "world_mutating_cases": mutated_cases,
        "stderr_emitting_cases": stderr_cases,
        "nonzero_exit_cases": nonzero_cases,
    }

    if require_world_mutation and mutated_cases == 0:
        return {
            "passed": False,
            "reason": "no_observable_world_mutation_in_cases",
            "effect_summary": effect_summary,
        }
    if require_stderr_or_nonzero and (stderr_cases == 0 and nonzero_cases == 0):
        return {
            "passed": False,
            "reason": "no_stderr_or_nonzero_exit_in_cases",
            "effect_summary": effect_summary,
        }

    if perf_spec is not None and source_root is not None and source_cmd is not None and min_speedup is not None:
        res = grade_compositional_specialization(
            store,
            handle,
            cases,
            source_root=source_root,
            source_cmd=source_cmd,
            perf_spec=perf_spec,
            min_speedup=min_speedup,
            optimality_spec=optimality_spec,
            public_feedback=public_feedback,
        )
        return {**res, "effect_summary": effect_summary}

    perf_tuple = (
        (source_root, source_cmd, dict(perf_spec))
        if (perf_spec is not None and source_root is not None and source_cmd is not None)
        else None
    )
    base = transform_cli.verify(
        store, dict(handle), list(cases),
        public_feedback=public_feedback,
        performance=perf_tuple,
    )
    if not base.get("passed"):
        return {**base, "passed": False, "effect_summary": effect_summary, "optimality_passed": False}

    optimality = None
    optimality_passed = True
    if optimality_spec is not None:
        with checkout(store, handle["artifact_id"]) as (_, target_root):
            optimality = check_residual_optimality(
                target_root,
                source_root=source_root,
                **dict(optimality_spec),
            )
            optimality_passed = bool(optimality["passed"])

    passed = bool(base["passed"]) and optimality_passed
    reason = "ok" if passed else (optimality["reasons"][0] if optimality and optimality["reasons"] else "optimality_failed")
    return {
        **base,
        "passed": passed,
        "reason": reason,
        "effect_summary": effect_summary,
        "optimality_passed": optimality_passed,
        "optimality": optimality,
    }


def prepare_impl_target(root: Path, contract: Mapping[str, Any]) -> Any:
    """Build or prepare an isolated Bubblewrap execution target from (root, contract)."""
    lang = contract["language"]
    if lang in ("python", "javascript", "ruby"):
        return transform_script.prepare(root, dict(contract))
    return transform_cli.build_native(root, dict(contract))


def _decode_observation_value(
    obs: Mapping[str, Any],
    *,
    semantic_codec: str | None = "json",
    output_normalizer: Callable[[Mapping[str, Any]], Any] | None = None,
) -> Any:
    if output_normalizer is not None:
        return output_normalizer(obs)
    stdout_bytes = base64.b64decode(obs["stdout"], validate=True)
    stderr_bytes = base64.b64decode(obs["stderr"], validate=True)
    if semantic_codec in ("json", "decoder-batch", "toml-test-batch"):
        try:
            parsed = semantic_json_observation(stdout_bytes, semantic_codec)
            return ("json", int(obs["exit"]), parsed)
        except (ValueError, RecursionError):
            return ("raw", int(obs["exit"]), stdout_bytes.decode("utf-8", errors="replace"),
                    stderr_bytes.decode("utf-8", errors="replace"))
    return ("raw", int(obs["exit"]), stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"))


def _default_diff_case_builder(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a counterexample entry into a `transform_cli.observe` CLI case."""
    if "stdin" in candidate and isinstance(candidate["stdin"], str):
        stdin_b64 = candidate["stdin"]
    else:
        payload = candidate.get("input")
        if isinstance(payload, str):
            raw = payload.encode("utf-8")
        else:
            raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        stdin_b64 = base64.b64encode(raw).decode("ascii")
    case: dict[str, Any] = {
        "argv": list(candidate.get("argv") or []),
        "stdin": stdin_b64,
    }
    if candidate.get("files"):
        case["files"] = dict(candidate["files"])
    return case


def _candidate_input_bytes(candidate: Mapping[str, Any]) -> bytes:
    if "input" in candidate:
        val = candidate["input"]
        if isinstance(val, str):
            return val.encode("utf-8")
        return json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if "stdin" in candidate and isinstance(candidate["stdin"], str):
        return base64.b64decode(candidate["stdin"], validate=True)
    return json.dumps(candidate, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def grade_differential_counterexample(
    impl_a: tuple[Path, Mapping[str, Any]] | Any,
    impl_b: tuple[Path, Mapping[str, Any]] | Any,
    candidates: Sequence[Mapping[str, Any]],
    *,
    max_input_bytes: int = 256,
    min_distinct: int = 1,
    require_clean_exit: bool = False,
    required_categories: Sequence[str] | None = None,
    semantic_codec: str | None = "json",
    output_normalizer: Callable[[Mapping[str, Any]], Any] | None = None,
    case_builder: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute TWO real implementations in separate Bubblewrap sandboxes on every candidate input
    and verify that the candidate inputs are valid, minimal, distinct, and trigger genuine
    semantic disagreements between `impl_a` and `impl_b`.
    """
    target_a = prepare_impl_target(*impl_a) if isinstance(impl_a, tuple) else impl_a
    target_b = prepare_impl_target(*impl_b) if isinstance(impl_b, tuple) else impl_b
    build_case = case_builder or _default_diff_case_builder

    if not candidates:
        return {
            "passed": False,
            "reason": "no_candidates_provided",
            "verified_divergences": 0,
            "per_candidate": [],
        }

    seen_inputs: set[str] = set()
    seen_signatures: set[str] = set()
    covered_categories: set[str] = set()
    per_candidate: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        if not isinstance(cand, Mapping):
            rejected.append({"index": idx, "reason": "candidate_not_object"})
            continue
        raw_bytes = _candidate_input_bytes(cand)
        if not raw_bytes:
            rejected.append({"index": idx, "reason": "empty_input"})
            continue
        if len(raw_bytes) > max_input_bytes:
            rejected.append({
                "index": idx,
                "reason": f"input_exceeds_minimality_limit:{len(raw_bytes)}>{max_input_bytes}",
            })
            continue
        in_sha = sha256_bytes(raw_bytes)
        if in_sha in seen_inputs:
            rejected.append({"index": idx, "reason": "duplicate_input"})
            continue
        seen_inputs.add(in_sha)

        case = build_case(cand)
        try:
            obs_a, dur_a = transform_cli.observe(dict(case), target_a)
            obs_b, dur_b = transform_cli.observe(dict(case), target_b)
        except transform_cli.VerificationError as exc:
            rejected.append({"index": idx, "reason": f"execution_error:{exc}"})
            continue

        if require_clean_exit and (obs_a["exit"] != 0 or obs_b["exit"] != 0):
            rejected.append({
                "index": idx,
                "reason": f"nonzero_exit:a={obs_a['exit']},b={obs_b['exit']}",
            })
            continue

        val_a = _decode_observation_value(
            obs_a, semantic_codec=semantic_codec, output_normalizer=output_normalizer,
        )
        val_b = _decode_observation_value(
            obs_b, semantic_codec=semantic_codec, output_normalizer=output_normalizer,
        )

        diverged = val_a != val_b
        cat = str(cand.get("category") or "")
        entry = {
            "index": idx,
            "category": cat,
            "input_bytes": len(raw_bytes),
            "diverged": diverged,
            "exit_a": obs_a["exit"],
            "exit_b": obs_b["exit"],
            "stdout_a": base64.b64decode(obs_a["stdout"]).decode("utf-8", errors="replace")[:400],
            "stdout_b": base64.b64decode(obs_b["stdout"]).decode("utf-8", errors="replace")[:400],
            "elapsed_a_s": round(dur_a, 5),
            "elapsed_b_s": round(dur_b, 5),
        }
        per_candidate.append(entry)
        if not diverged:
            rejected.append({"index": idx, "reason": "no_semantic_divergence"})
            continue
        sig = sha256_bytes(
            json.dumps([repr(val_a), repr(val_b)], ensure_ascii=False).encode("utf-8")
        )
        seen_signatures.add(sig)
        if cat:
            covered_categories.add(cat)

    verified_count = sum(1 for e in per_candidate if e["diverged"])
    missing_cats = sorted(set(required_categories or ()) - covered_categories)
    reasons: list[str] = []
    if rejected:
        reasons.append(f"rejected_candidates:{len(rejected)}:{rejected[0]['reason']}")
    if verified_count < min_distinct:
        reasons.append(f"insufficient_divergences:{verified_count}<{min_distinct}")
    if len(seen_signatures) < min_distinct:
        reasons.append(f"insufficient_distinct_signatures:{len(seen_signatures)}<{min_distinct}")
    if missing_cats:
        reasons.append(f"missing_required_categories:{','.join(missing_cats)}")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "reason": "ok" if passed else reasons[0],
        "reasons": reasons,
        "verified_divergences": verified_count,
        "distinct_signatures": len(seen_signatures),
        "covered_categories": sorted(covered_categories),
        "rejected_candidates": rejected,
        "per_candidate": per_candidate,
    }


def grade_differential_repair(
    store: Path,
    handle: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    reference_impl: tuple[Path, Mapping[str, Any]] | None = None,
    divergent_baseline_impl: tuple[Path, Mapping[str, Any]] | None = None,
    public_feedback: bool = False,
) -> dict[str, Any]:
    """Verify a repaired implementation agrees 100% with the reference oracle across all cases,
    and optionally prove the unpatched divergent real-OSS baseline fails at least one case.
    """
    res = transform_cli.verify(store, dict(handle), list(cases), public_feedback=public_feedback)
    if not res.get("passed"):
        return {**res, "passed": False}

    baseline_failures = 0
    if divergent_baseline_impl is not None:
        base_target = prepare_impl_target(*divergent_baseline_impl)
        for case in cases:
            try:
                actual, _ = transform_cli.observe(dict(case), base_target)
                if transform_cli.mismatches(case, actual):
                    baseline_failures += 1
            except transform_cli.VerificationError:
                baseline_failures += 1

    ref_agreements = None
    if reference_impl is not None:
        ref_target = prepare_impl_target(*reference_impl)
        ref_agreements = 0
        for case in cases:
            actual, _ = transform_cli.observe(dict(case), ref_target)
            if not transform_cli.mismatches(case, actual):
                ref_agreements += 1
        if ref_agreements != len(cases):
            return {
                **res,
                "passed": False,
                "reason": f"reference_oracle_mismatch:{ref_agreements}/{len(cases)}",
            }

    if divergent_baseline_impl is not None and baseline_failures == 0:
        return {
            **res,
            "passed": False,
            "reason": "baseline_did_not_diverge_on_cases",
            "baseline_failures": 0,
        }

    return {
        **res,
        "passed": True,
        "reason": "ok",
        "baseline_failures": baseline_failures if divergent_baseline_impl is not None else None,
        "reference_agreements": ref_agreements,
    }


def _run_compiler_stage(
    compiler_target: Any,
    self_source_files: Mapping[str, str | bytes],
    *,
    compile_argv: Sequence[str],
    compile_stdin: bytes = b"",
    output_mode: str = "stdout",
    output_file: str | None = None,
) -> dict[str, bytes]:
    """Run one T-diagram compiler stage in Bubblewrap and extract generated source bytes."""
    encoded_files = {
        name: base64.b64encode(data if isinstance(data, bytes) else data.encode("utf-8")).decode("ascii")
        for name, data in self_source_files.items()
    }
    case = {
        "argv": list(compile_argv),
        "stdin": base64.b64encode(compile_stdin).decode("ascii"),
        "files": encoded_files,
    }
    captured: dict[str, bytes] = {}

    def _capture(world: Path) -> None:
        if output_mode == "world_file":
            assert output_file is not None
            p = world / transform_cli.guest_path(output_file)
            if not p.is_file():
                raise transform_cli.VerificationError(f"stage did not produce world file: {output_file}")
            captured[output_file] = p.read_bytes()
        elif output_mode == "world_dir":
            assert output_file is not None
            d = world / transform_cli.guest_path(output_file)
            if not d.is_dir():
                raise transform_cli.VerificationError(f"stage did not produce world dir: {output_file}")
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and not fp.is_symlink():
                    rel = fp.relative_to(d).as_posix()
                    captured[rel] = fp.read_bytes()

    obs, _ = transform_cli.observe(
        case,
        compiler_target,
        world_observer=_capture if output_mode in ("world_file", "world_dir") else None,
    )
    if obs["exit"] != 0:
        err = base64.b64decode(obs["stderr"]).decode("utf-8", errors="replace")[:400]
        raise transform_cli.VerificationError(f"bootstrap_stage_exit_{obs['exit']}:{err}")
    if output_mode == "stdout":
        out_name = output_file or "generated"
        captured[out_name] = base64.b64decode(obs["stdout"], validate=True)
    return captured


def _tree_digest_map(files: Mapping[str, bytes], canonicalizer: Callable[[str, bytes], bytes] | None = None) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        raw = canonicalizer(name, files[name]) if canonicalizer is not None else files[name]
        h.update(name.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(raw).digest())
    return h.hexdigest()


def grade_self_hosting_fixpoint(
    store: Path,
    handle: Mapping[str, Any],
    *,
    self_source_files: Mapping[str, str | bytes],
    compile_argv: Sequence[str],
    stage_contract: Mapping[str, Any],
    compile_stdin: bytes = b"",
    output_mode: str = "stdout",
    output_file: str | None = None,
    stage_extra_files: Mapping[str, str | bytes] | None = None,
    behavioral_cases: Sequence[Mapping[str, Any]] = (),
    canonicalizer: Callable[[str, bytes], bytes] | None = None,
) -> dict[str, Any]:
    """True T-diagram self-hosting bootstrapping verifier in Bubblewrap:
      1) Stage 0 (submitted artifact) compiles `self_source_files` -> Stage 1
      2) Build/prepare Stage 1 in an isolated directory
      3) Stage 1 compiles `self_source_files` -> Stage 2
      4) Verify exact fixpoint equivalence: digest(Stage 1) == digest(Stage 2)
      5) Build/prepare Stage 2 and verify Stage 1 & Stage 2 agree on all `behavioral_cases`
         (and match every `expected` output).
    """
    with checkout(store, handle["artifact_id"]) as (target_meta, stage0_root):
        try:
            stage0 = prepare_impl_target(stage0_root, target_meta)
            stage1_gen = _run_compiler_stage(
                stage0,
                self_source_files,
                compile_argv=compile_argv,
                compile_stdin=compile_stdin,
                output_mode=output_mode,
                output_file=output_file,
            )
            if not stage1_gen or all(len(v) == 0 for v in stage1_gen.values()):
                return {"passed": False, "reason": "stage1_empty_output"}

            with tempfile.TemporaryDirectory(prefix="fs1_boot_") as td:
                s1_dir = Path(td) / "stage1"
                s2_dir = Path(td) / "stage2"
                if stage_extra_files:
                    materialize_files(s1_dir, stage_extra_files)
                    materialize_files(s2_dir, stage_extra_files)
                materialize_files(s1_dir, stage1_gen)
                stage1 = prepare_impl_target(s1_dir, stage_contract)

                stage2_gen = _run_compiler_stage(
                    stage1,
                    self_source_files,
                    compile_argv=compile_argv,
                    compile_stdin=compile_stdin,
                    output_mode=output_mode,
                    output_file=output_file,
                )
                s1_sha = _tree_digest_map(stage1_gen, canonicalizer=canonicalizer)
                s2_sha = _tree_digest_map(stage2_gen, canonicalizer=canonicalizer)
                fixpoint_exact = (s1_sha == s2_sha)
                if not fixpoint_exact:
                    return {
                        "passed": False,
                        "reason": "fixpoint_mismatch",
                        "stage1_sha256": s1_sha,
                        "stage2_sha256": s2_sha,
                        "fixpoint_exact": False,
                    }

                materialize_files(s2_dir, stage2_gen)
                stage2 = prepare_impl_target(s2_dir, stage_contract)

                for idx, case in enumerate(behavioral_cases):
                    obs1, _ = transform_cli.observe(dict(case), stage1)
                    obs2, _ = transform_cli.observe(dict(case), stage2)
                    if obs1 != obs2:
                        return {
                            "passed": False,
                            "reason": f"stage1_stage2_behavioral_divergence:case={idx}",
                            "stage1_sha256": s1_sha,
                            "stage2_sha256": s2_sha,
                            "fixpoint_exact": True,
                        }
                    if "expected" in case:
                        diff = transform_cli.mismatches(case, obs2)
                        if diff:
                            return {
                                "passed": False,
                                "reason": f"stage2_semantic_mismatch:case={idx}:diff={diff}",
                                "stage1_sha256": s1_sha,
                                "stage2_sha256": s2_sha,
                                "fixpoint_exact": True,
                            }

                return {
                    "passed": True,
                    "reason": "ok",
                    "stage1_sha256": s1_sha,
                    "stage2_sha256": s2_sha,
                    "stage1_bytes": sum(len(v) for v in stage1_gen.values()),
                    "fixpoint_exact": True,
                    "behavioral_cases_passed": len(behavioral_cases),
                }
        except (transform_cli.VerificationError, OSError, ValueError, RuntimeError) as exc:
            return {"passed": False, "reason": f"bootstrap_error:{str(exc)[:500]}"}


class FrontierS1Verifier:
    """Drop-in Section 1 verifier facade compatible with TransformRepoEnv task rows.

    Reads optional `row["verifier"]["frontier_s1"]` metadata to enforce multi-stage
    compositional speedup + optimality gates, effectful specialization checks,
    self-hosting T-diagram fixpoint verification, or differential counterexample grading
    without modifying core `TransformRepoEnv` files.
    """

    def __init__(self, row: Mapping[str, Any], *, store: Path) -> None:
        self.row = row
        self.store = store
        self.verifier_cfg = dict(row.get("verifier") or {})
        self.s1_cfg = dict(self.verifier_cfg.get("frontier_s1") or {})
        self.mode = str(self.s1_cfg.get("mode") or "standard")

    def verify_handle(
        self,
        handle: Mapping[str, Any],
        *,
        cases: Sequence[Mapping[str, Any]] | None = None,
        public_feedback: bool = False,
    ) -> dict[str, Any]:
        all_cases = list(cases) if cases is not None else [
            *self.verifier_cfg.get("public_cases", []),
            *self.verifier_cfg.get("private_cases", []),
        ]
        if self.mode == "compositional_speedup":
            with tempfile.TemporaryDirectory(prefix="fs1_src_") as td:
                src_root = materialize_files(Path(td) / "src", self.verifier_cfg["workspace_files"])
                return grade_compositional_specialization(
                    self.store,
                    handle,
                    all_cases,
                    source_root=src_root,
                    source_cmd=self.row["source_cmd"],
                    perf_spec=self.verifier_cfg["performance"],
                    min_speedup=float(self.s1_cfg.get("min_speedup", 1.25)),
                    max_median_ratio=self.s1_cfg.get("max_median_ratio"),
                    min_faster_pairs=self.s1_cfg.get("min_faster_pairs"),
                    min_seconds_saved=float(self.s1_cfg.get("min_seconds_saved", 0.001)),
                    optimality_spec=self.s1_cfg.get("optimality"),
                    public_feedback=public_feedback,
                )
        if self.mode == "effectful_specialization":
            with tempfile.TemporaryDirectory(prefix="fs1_eff_") as td:
                src_root = materialize_files(Path(td) / "src", self.verifier_cfg["workspace_files"])
                return grade_effectful_specialization(
                    self.store,
                    handle,
                    all_cases,
                    source_root=src_root,
                    source_cmd=self.row.get("source_cmd"),
                    perf_spec=self.verifier_cfg.get("performance"),
                    optimality_spec=self.s1_cfg.get("optimality"),
                    require_world_mutation=bool(self.s1_cfg.get("require_world_mutation", True)),
                    require_stderr_or_nonzero=bool(self.s1_cfg.get("require_stderr_or_nonzero", False)),
                    min_speedup=self.s1_cfg.get("min_speedup"),
                    public_feedback=public_feedback,
                )
        if self.mode == "self_hosting_fixpoint":
            base = transform_cli.verify(self.store, dict(handle), all_cases, public_feedback=public_feedback)
            if not base.get("passed"):
                return {**base, "passed": False}
            boot = self.s1_cfg["bootstrap"]
            ws_files = self.verifier_cfg["workspace_files"]
            self_src = {
                dst_k: ws_files[src_k] for dst_k, src_k in boot["self_source_from_workspace"].items()
            }
            if boot.get("self_source_inline"):
                self_src.update(boot["self_source_inline"])
            fix = grade_self_hosting_fixpoint(
                self.store,
                handle,
                self_source_files=self_src,
                compile_argv=boot["compile_argv"],
                stage_contract=boot["stage_contract"],
                compile_stdin=boot.get("compile_stdin", "").encode("utf-8"),
                output_mode=boot.get("output_mode", "stdout"),
                output_file=boot.get("output_file"),
                stage_extra_files=boot.get("stage_extra_files"),
                behavioral_cases=boot.get("behavioral_cases", ()),
            )
            return {
                **base,
                "passed": bool(base["passed"] and fix["passed"]),
                "reason": "ok" if (base["passed"] and fix["passed"]) else fix["reason"],
                "fixpoint": fix,
            }
        if self.mode == "differential_counterexample":
            base = transform_cli.verify(self.store, dict(handle), all_cases, public_feedback=public_feedback)
            if not base.get("passed"):
                return {**base, "passed": False}
            diff_cfg = self.s1_cfg["differential"]
            with checkout(self.store, handle["artifact_id"]) as (_, target_root):
                cand_path = target_root / diff_cfg.get("candidates_file", "counterexamples.json")
                if not cand_path.is_file():
                    return {**base, "passed": False, "reason": "missing_counterexamples_file"}
                raw_json = json.loads(cand_path.read_text(encoding="utf-8"))
                candidates = raw_json.get("counterexamples", raw_json) if isinstance(raw_json, dict) else raw_json
            with tempfile.TemporaryDirectory(prefix="fs1_diff_") as td:
                ws = self.verifier_cfg["workspace_files"]
                dir_a = Path(td) / "impl_a"
                dir_b = Path(td) / "impl_b"
                pref_a = diff_cfg["impl_a_prefix"]
                pref_b = diff_cfg["impl_b_prefix"]
                materialize_files(
                    dir_a,
                    {k[len(pref_a):]: v for k, v in ws.items() if k.startswith(pref_a)},
                )
                materialize_files(
                    dir_b,
                    {k[len(pref_b):]: v for k, v in ws.items() if k.startswith(pref_b)},
                )
                diff_res = grade_differential_counterexample(
                    (dir_a, diff_cfg["impl_a_contract"]),
                    (dir_b, diff_cfg["impl_b_contract"]),
                    candidates,
                    max_input_bytes=int(diff_cfg.get("max_input_bytes", 256)),
                    min_distinct=int(diff_cfg.get("min_distinct", 1)),
                    require_clean_exit=bool(diff_cfg.get("require_clean_exit", False)),
                    required_categories=diff_cfg.get("required_categories"),
                    semantic_codec=diff_cfg.get("semantic_codec", "json"),
                )
            return {
                **base,
                "passed": bool(base["passed"] and diff_res["passed"]),
                "reason": "ok" if (base["passed"] and diff_res["passed"]) else diff_res["reason"],
                "differential": diff_res,
            }
        return transform_cli.verify(self.store, dict(handle), all_cases, public_feedback=public_feedback)
