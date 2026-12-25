"""Shared evidence requirements for producing and consuming a canary verdict."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

POLYGLOT_TASKS = 16
WAVE_TASKS_PER_SUITE = 12
ALIEN_OSS_TASKS = 50
NUM_SUBTRACKS = 21
STAGE6_CANARY_TASKS = 12
STAGE7_8A_CANARY_TASKS = 12
CORE_COT_TASKS = 3 * WAVE_TASKS_PER_SUITE
COT_TASKS = CORE_COT_TASKS

PHASE_THRESHOLDS = {
    "bootstrap": {
        "polyglot_min_acc": 0.30,
        "base_retention_min_acc": 0.75,
        "wave31_min_acc": 0.25,
        "num_min_subtracks_beat_zero": 10,
        "max_empty_think_pct": 0.05,
        "max_cap_trunc_pct": 0.25,
        "max_loop_rep_pct": 0.12,
    },
    "tier1": {
        "polyglot_min_acc": 0.50,
        "base_retention_min_acc": 0.80,
        "wave31_min_acc": 0.33,
        "num_min_subtracks_beat_zero": 0,
        "max_empty_think_pct": 0.05,
        "max_cap_trunc_pct": 0.25,
        "max_loop_rep_pct": 0.12,
    },
    "rl": {
        "polyglot_min_acc": 0.50,
        "base_retention_min_acc": 0.80,
        "wave31_min_acc": 0.33,
        "num_min_subtracks_beat_zero": 12,
        "max_empty_think_pct": 0.05,
        "max_cap_trunc_pct": 0.25,
        "max_loop_rep_pct": 0.12,
    },
}


def _has_count(bucket: dict[str, Any], key: str, expected: int) -> bool:
    return type(bucket.get(key)) is int and bucket[key] == expected


def evaluate_gate_verdict(
    metrics: dict[str, Any], *, phase: str = "bootstrap"
) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluate core computational pillars as hard gates and AlienLangBench as an OOD control diagnostic."""
    th = PHASE_THRESHOLDS[phase]
    checks: list[dict[str, Any]] = []

    def add(
        name: str,
        actual: float | int | None,
        op: str,
        threshold: float | int,
        *,
        diagnostic: bool = False,
    ) -> None:
        passed = actual is not None and (actual >= threshold if op == ">=" else actual <= threshold)
        checks.append(
            {
                "check": name,
                "actual": actual,
                "op": op,
                "threshold": threshold,
                "passed": passed,
                "diagnostic": diagnostic,
            }
        )

    for name, prefix, total, threshold in (
        ("pillar1_polyglot_bridge_acc", "polyglot", POLYGLOT_TASKS, th["polyglot_min_acc"]),
        ("pillar2_base_retention_acc", "base_retention", 2 * WAVE_TASKS_PER_SUITE, th["base_retention_min_acc"]),
        ("pillar4_wave31_frontier_acc", "wave31", WAVE_TASKS_PER_SUITE, th["wave31_min_acc"]),
    ):
        passed = metrics.get(f"{prefix}_passed")
        count_ok = _has_count(metrics, f"{prefix}_total", total)
        accuracy = passed / total if count_ok and type(passed) is int and 0 <= passed <= total else None
        add(name, accuracy, ">=", threshold)

    # Pillar 3 (AlienLangBench OOD control): always reported for transparency, never blocks core tier promotion.
    alien_passed = metrics.get("alien_oss_passed")
    alien_ok = _has_count(metrics, "alien_oss_total", ALIEN_OSS_TASKS)
    alien_acc = alien_passed / ALIEN_OSS_TASKS if alien_ok and type(alien_passed) is int and 0 <= alien_passed <= ALIEN_OSS_TASKS else None
    add("pillar3_alien_oss_control_acc", alien_acc, ">=", 14 / ALIEN_OSS_TASKS, diagnostic=True)

    beat_zero = metrics.get("num_subtracks_beat_zero")
    num_complete = _has_count(metrics, "num_subtracks_total", NUM_SUBTRACKS)
    num_valid = num_complete and type(beat_zero) is int and 0 <= beat_zero <= NUM_SUBTRACKS
    add("pillar5_tinker_num_beat_zero", beat_zero if num_valid else None, ">=", th["num_min_subtracks_beat_zero"])

    # CoT health gated strictly on core computational tasks (Pillar 2 + Pillar 4 = 36 tasks).
    cot = metrics.get("cot_health")
    if not isinstance(cot, dict):
        cot = {}
    cot_complete = _has_count(cot, "total_tasks", CORE_COT_TASKS) and _has_count(cot, "telemetry_tasks", CORE_COT_TASKS)
    for check, threshold in (
        ("empty_think_pct", "max_empty_think_pct"),
        ("cap_trunc_pct", "max_cap_trunc_pct"),
        ("loop_rep_pct", "max_loop_rep_pct"),
    ):
        fraction = cot.get(check)
        valid = cot_complete and type(fraction) in (float, int) and math.isfinite(fraction) and 0 <= fraction <= 1
        add(f"cot_{check}", fraction if valid else None, "<=", th[threshold])

    if "stage6_canary_total" in metrics:
        s6_passed = metrics.get("stage6_canary_passed")
        s6_ok = _has_count(metrics, "stage6_canary_total", STAGE6_CANARY_TASKS)
        s6_acc = (
            s6_passed / STAGE6_CANARY_TASKS
            if s6_ok and type(s6_passed) is int and 0 <= s6_passed <= STAGE6_CANARY_TASKS
            else None
        )
        add("pillar6_stage6_canary_acc", s6_acc, ">=", 0.25)

    if "stage7_8a_canary_total" in metrics:
        s78_passed = metrics.get("stage7_8a_canary_passed")
        s78_ok = _has_count(metrics, "stage7_8a_canary_total", STAGE7_8A_CANARY_TASKS)
        s78_acc = (
            s78_passed / STAGE7_8A_CANARY_TASKS
            if s78_ok and type(s78_passed) is int and 0 <= s78_passed <= STAGE7_8A_CANARY_TASKS
            else None
        )
        add("pillar7_stage7_8a_canary_acc", s78_acc, ">=", 0.25)

    return all(check["passed"] for check in checks if not check.get("diagnostic")), checks


def require_passing_canary(
    report_path: Path, *, model: str, initial_checkpoint: str | None
) -> tuple[str, str]:
    """Return the paired training state and sampler for a fully approved checkpoint."""
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read canary gate report {report_path}: {exc}") from exc
    if not isinstance(report, dict) or report.get("model") != model:
        raise ValueError(f"Canary report {report_path} does not match model {model}")
    phase, metrics = report.get("phase"), report.get("metrics")
    if (
        report.get("passed") is not True
        or phase not in PHASE_THRESHOLDS
        or not isinstance(metrics, dict)
        or not evaluate_gate_verdict(metrics, phase=phase)[0]
    ):
        raise ValueError(f"Canary report {report_path} does not contain a complete passing verdict")
    sampler = report.get("checkpoint")
    if not isinstance(sampler, str):
        raise ValueError(f"Canary report {report_path} must evaluate a sampler checkpoint")
    run, sep, name = sampler.partition("/sampler_weights/")
    if not sep or not run.startswith("tinker://") or not name or "/" in name:
        raise ValueError(f"Invalid Tinker sampler checkpoint in {report_path}")
    training = f"{run}/weights/{name}"
    if initial_checkpoint is not None and initial_checkpoint not in (training, sampler):
        raise ValueError(f"Initial checkpoint must match the gated sampler {sampler} or its training state {training}")
    return (initial_checkpoint or training), sampler
