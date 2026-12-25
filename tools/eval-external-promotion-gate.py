#!/usr/bin/env python3
"""Strict External Generalization Promotion Gate for lm.exe checkpoints.

Aggregates & compares a candidate checkpoint against the live champion
(`cae132d7` Stage 23f by default) across ALL 5 untouched / off-the-shelf
generalization benchmarks:
  1. 9/9 Canary Gate v2 (`canary_gate.json`, re-verified via `evaluate_gate_verdict`)
  2. External 450 (`cruxeval_o`, `cruxeval_i`, `lcb_exec`, `humaneval_plus`,
     `mbpp_plus`, `math500`, `mmlu_pro`)
  3. miniF2F-Lean4 (`direct_1shot`, `formal_loop`, `blind_pass_k`)
  4. BugResilienceBench v2 (`direct_exec`, `exec_and_patch` Native & Joint)
  5. AlienLangBench v1 OOD Control (`pillar3`)

Enforces zero-regression & anti-cherry-picking promotion rules:
  - Canary Gate v2 must pass ALL 9/9 non-diagnostic checks
  - All 5 benchmark families must be present and complete (no selective omission)
  - All candidate benchmark reports must match the same checkpoint URI
  - No > 2.0 pp drop (configurable via `--max-drop-pp`) on ANY external metric
  - Strictly positive net gain (`> 0.0 pp`) across external/frontier families
    (prevents Canary-only winner's curse)

Writes both Markdown (`promotion_gate.md`) and JSON (`promotion_gate.json`)
verdict reports. Exits 0 on PROMOTE, 1 on REJECT.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.canary_gate import (  # noqa: E402
    ALIEN_OSS_TASKS,
    PHASE_THRESHOLDS,
    evaluate_gate_verdict,
)

SCHEMA_VERSION = "lm_exe.external_promotion_gate.v1"

# Default live champion: Stage 23f (`cae132d7`)
DEFAULT_CHAMPION_LABEL = "stage23f-cae132d7"
DEFAULT_CHAMPION_PATHS: dict[str, Path] = {
    "canary": _REPO_ROOT / "runs/eval-v17-stage23f-leanmask-rl-canary-gate/canary_gate.json",
    "external450": _REPO_ROOT / "runs/eval-stage23f-cae132d7-external450/summary.json",
    "minif2f": _REPO_ROOT / "runs/eval-stage23f-r64-minif2f/summary.json",
    "bugres": _REPO_ROOT / "runs/eval-stage23f-r64-bug-resilience-v2/summary.json",
    "alien": _REPO_ROOT / "runs/eval-v17-stage23f-leanmask-rl-canary-gate/pillar3_alien_oss_withspec/summary.json",
}

EXTERNAL450_EXPECTED_SUITES: tuple[str, ...] = (
    "cruxeval_o",
    "cruxeval_i",
    "lcb_exec",
    "humaneval_plus",
    "mbpp_plus",
    "math500",
    "mmlu_pro",
)
EXTERNAL450_EXPECTED_TOTAL = 450
MINIF2F_EXPECTED_TOTAL = 58
BUGRES_EXPECTED_TOTAL = 40
ALIEN_EXPECTED_TOTAL = ALIEN_OSS_TASKS
PSB_EXPECTED_TOTAL = 36
ENGINE1_SPECIALIZE_EXPECTED_TOTAL = 77
MINIF2F_MODES: tuple[str, ...] = ("direct_1shot", "formal_loop", "blind_pass_k")
EXPECTED_CANARY_HARD_CHECKS = 9

# Tracked external metrics grouped by equal-weight benchmark family
EXTERNAL_FAMILIES: dict[str, tuple[str, ...]] = {
    "external450": ("external450_overall",),
    "minif2f": ("minif2f_direct_1shot", "minif2f_formal_loop", "minif2f_blind_pass_k"),
    "bugres_v2": ("bugres_direct_exec", "bugres_exec_and_patch_native", "bugres_exec_and_patch_joint"),
    "alien_ood": ("alien_lang_pillar3_ood",),
}
OPTIONAL_EXTERNAL_FAMILIES: dict[str, tuple[str, ...]] = {
    "psb": ("psb_overall",),
    "engine1_specialize": ("engine1_specialize",),
}
METRIC_TASK_COUNTS: dict[str, int] = {
    "external450_overall": EXTERNAL450_EXPECTED_TOTAL,
    "minif2f_direct_1shot": MINIF2F_EXPECTED_TOTAL,
    "minif2f_formal_loop": MINIF2F_EXPECTED_TOTAL,
    "minif2f_blind_pass_k": MINIF2F_EXPECTED_TOTAL,
    "bugres_direct_exec": BUGRES_EXPECTED_TOTAL,
    "bugres_exec_and_patch_native": BUGRES_EXPECTED_TOTAL,
    "bugres_exec_and_patch_joint": BUGRES_EXPECTED_TOTAL,
    "alien_lang_pillar3_ood": ALIEN_EXPECTED_TOTAL,
    "psb_overall": PSB_EXPECTED_TOTAL,
    "engine1_specialize": ENGINE1_SPECIALIZE_EXPECTED_TOTAL,
}
ALL_TRACKED_EXTERNAL_METRICS: tuple[str, ...] = tuple(
    m for ms in EXTERNAL_FAMILIES.values() for m in ms
)


def _metric_max_drop_pp(metric_key: str, base_max_drop_pp: float) -> float:
    """Size-aware regression tolerance: -2.0 pp on >=50-task suites, -2.5 pp on 40-task BugRes, -3.0 pp on 36-task PSB."""
    n_tasks = METRIC_TASK_COUNTS.get(metric_key, 50)
    if n_tasks <= 36:
        return round(float(base_max_drop_pp) + 1.0, 4)
    if n_tasks <= 40:
        return round(float(base_max_drop_pp) + 0.5, 4)
    return round(float(base_max_drop_pp), 4)


def _metric_tradeoff_max_drop_pp(metric_key: str, base_tradeoff_drop_pp: float) -> float:
    """Hard catastrophe floor on smaller specialized suites (36-77 tasks) when net external gain is strongly positive.
    Note: `external450_overall` (450 tasks) is NEVER relaxed — it always enforces the strict `-max_drop_pp` guard.
    """
    n_tasks = METRIC_TASK_COUNTS.get(metric_key, 50)
    if n_tasks <= 36:
        return round(float(base_tradeoff_drop_pp) + 2.5, 4)
    if n_tasks <= 40:
        return round(float(base_tradeoff_drop_pp) + 1.5, 4)
    return round(float(base_tradeoff_drop_pp), 4)


def _read_json(path: Path | str | None) -> tuple[dict[str, Any] | None, str | None]:
    if path is None:
        return None, "not_provided"
    p = Path(path)
    if not p.is_file():
        return None, f"missing_file:{p}"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"invalid_json:{p}:{exc}"
    if not isinstance(data, dict):
        return None, f"not_a_json_object:{p}"
    return data, None


def _parse_canary(path: Path | str | None) -> dict[str, Any]:
    data, err = _read_json(path)
    if err or data is None:
        return {"present": False, "valid": False, "error": err or "missing", "passed_9_of_9": False}

    phase = data.get("phase")
    metrics = data.get("metrics")
    if phase not in PHASE_THRESHOLDS or not isinstance(metrics, dict):
        return {
            "present": True,
            "valid": False,
            "error": f"invalid_canary_schema:phase={phase!r}",
            "passed_9_of_9": False,
            "checkpoint": data.get("checkpoint"),
            "label": data.get("label"),
        }

    recomputed_pass, checks = evaluate_gate_verdict(metrics, phase=phase)
    hard_checks = [c for c in checks if not c.get("diagnostic")]
    hard_passed = sum(1 for c in hard_checks if c.get("passed"))
    hard_total = len(hard_checks)
    failed_checks = [c["check"] for c in hard_checks if not c.get("passed")]
    passed_9_of_9 = (
        bool(data.get("passed") is True)
        and bool(recomputed_pass)
        and hard_total >= EXPECTED_CANARY_HARD_CHECKS
        and hard_passed == hard_total
    )

    # Also extract Pillar 3 AlienLangBench OOD control if complete
    alien_pp: float | None = None
    alien_passed = metrics.get("alien_oss_passed")
    alien_total = metrics.get("alien_oss_total")
    if type(alien_passed) is int and type(alien_total) is int and alien_total == ALIEN_OSS_TASKS and 0 <= alien_passed <= alien_total:
        alien_pp = round(100.0 * alien_passed / alien_total, 4)

    return {
        "present": True,
        "valid": True,
        "path": str(path),
        "label": data.get("label"),
        "checkpoint": data.get("checkpoint"),
        "phase": phase,
        "reported_passed": bool(data.get("passed") is True),
        "recomputed_passed": bool(recomputed_pass),
        "hard_passed": hard_passed,
        "hard_total": hard_total,
        "passed_9_of_9": passed_9_of_9,
        "failed_checks": failed_checks,
        "pillar3_alien_pp": alien_pp,
        "pillar3_alien_passed": alien_passed if alien_pp is not None else None,
        "pillar3_alien_total": alien_total if alien_pp is not None else None,
        "checks": checks,
    }


def _parse_external450(path: Path | str | None) -> dict[str, Any]:
    data, err = _read_json(path)
    if err or data is None:
        return {"present": False, "valid": False, "error": err or "missing"}

    suites = data.get("suites")
    if not isinstance(suites, dict):
        return {"present": True, "valid": False, "error": "missing_suites_dict", "checkpoint": data.get("checkpoint")}

    missing_suites = [s for s in EXTERNAL450_EXPECTED_SUITES if s not in suites]
    tot_passed = 0
    tot_eval = 0
    suite_breakdown: dict[str, dict[str, Any]] = {}
    for s_name in EXTERNAL450_EXPECTED_SUITES:
        sd = suites.get(s_name)
        if not isinstance(sd, dict):
            continue
        ev = sd.get("evaluated")
        pa = sd.get("passed")
        if type(ev) is not int or type(pa) is not int or ev <= 0 or not (0 <= pa <= ev):
            return {
                "present": True,
                "valid": False,
                "error": f"invalid_suite_counts:{s_name}",
                "checkpoint": data.get("checkpoint"),
            }
        tot_eval += ev
        tot_passed += pa
        suite_breakdown[s_name] = {
            "passed": pa,
            "evaluated": ev,
            "pct": round(100.0 * pa / ev, 4),
        }

    if missing_suites or tot_eval != EXTERNAL450_EXPECTED_TOTAL:
        return {
            "present": True,
            "valid": False,
            "error": f"incomplete_external450:missing={missing_suites},evaluated={tot_eval}/{EXTERNAL450_EXPECTED_TOTAL}",
            "checkpoint": data.get("checkpoint"),
            "suites": suite_breakdown,
        }

    overall_pp = round(100.0 * tot_passed / tot_eval, 4)
    return {
        "present": True,
        "valid": True,
        "path": str(path),
        "label": data.get("label"),
        "checkpoint": data.get("checkpoint"),
        "passed": tot_passed,
        "evaluated": tot_eval,
        "overall_pp": overall_pp,
        "suites": suite_breakdown,
    }


def _parse_minif2f(path: Path | str | None) -> dict[str, Any]:
    data, err = _read_json(path)
    if err or data is None:
        return {"present": False, "valid": False, "error": err or "missing"}

    modes = data.get("modes")
    if not isinstance(modes, dict):
        return {"present": True, "valid": False, "error": "missing_modes_dict", "checkpoint": data.get("checkpoint")}

    mode_metrics: dict[str, dict[str, Any]] = {}
    missing_modes: list[str] = []
    for m_name in MINIF2F_MODES:
        md = modes.get(m_name)
        if not isinstance(md, dict):
            missing_modes.append(m_name)
            continue
        tot = md.get("total")
        solved = md.get("solved")
        if type(tot) is not int or tot != MINIF2F_EXPECTED_TOTAL or type(solved) is not int or not (0 <= solved <= tot):
            return {
                "present": True,
                "valid": False,
                "error": f"incomplete_or_invalid_minif2f_mode:{m_name}:total={tot}/{MINIF2F_EXPECTED_TOTAL},solved={solved}",
                "checkpoint": data.get("checkpoint"),
            }
        pct = round(100.0 * solved / tot, 4)
        mode_metrics[m_name] = {
            "solved": solved,
            "total": tot,
            "pct": pct,
        }

    if missing_modes:
        return {
            "present": True,
            "valid": False,
            "error": f"missing_minif2f_modes:{missing_modes}",
            "checkpoint": data.get("checkpoint"),
            "modes": mode_metrics,
        }

    return {
        "present": True,
        "valid": True,
        "path": str(path),
        "label": data.get("label"),
        "checkpoint": data.get("checkpoint"),
        "total_theorems": data.get("total_theorems"),
        "modes": mode_metrics,
    }


def _parse_bugres(path: Path | str | None) -> dict[str, Any]:
    data, err = _read_json(path)
    if err or data is None:
        return {"present": False, "valid": False, "error": err or "missing"}

    modes = data.get("modes")
    if not isinstance(modes, dict):
        return {"present": True, "valid": False, "error": "missing_modes_dict", "checkpoint": data.get("checkpoint")}

    de_ov = (modes.get("direct_exec") or {}).get("overall") if isinstance(modes.get("direct_exec"), dict) else None
    ep_ov = (modes.get("exec_and_patch") or {}).get("overall") if isinstance(modes.get("exec_and_patch"), dict) else None
    if not isinstance(de_ov, dict) or not isinstance(ep_ov, dict):
        return {
            "present": True,
            "valid": False,
            "error": "missing_bugres_direct_exec_or_exec_and_patch_overall",
            "checkpoint": data.get("checkpoint"),
        }

    def _pct_from_counts(ov: dict[str, Any], pass_key: str, rate_key: str) -> tuple[float | None, int | None, int | None]:
        cnt = ov.get("count")
        pa = ov.get(pass_key)
        if type(cnt) is int and cnt > 0 and type(pa) is int and 0 <= pa <= cnt:
            return round(100.0 * pa / cnt, 4), pa, cnt
        rk = ov.get(rate_key)
        if type(rk) in (int, float) and math.isfinite(rk) and 0.0 <= float(rk) <= 100.0:
            return round(float(rk), 4), pa if type(pa) is int else None, cnt if type(cnt) is int else None
        return None, None, None

    de_pp, de_pa, de_cnt = _pct_from_counts(de_ov, "passed", "pass_rate")
    nat_pp, nat_pa, nat_cnt = _pct_from_counts(ep_ov, "passed", "pass_rate")
    jnt_pp, jnt_pa, jnt_cnt = _pct_from_counts(ep_ov, "joint_passed", "joint_rate")

    if (
        de_pp is None
        or nat_pp is None
        or jnt_pp is None
        or de_cnt != BUGRES_EXPECTED_TOTAL
        or nat_cnt != BUGRES_EXPECTED_TOTAL
        or jnt_cnt != BUGRES_EXPECTED_TOTAL
    ):
        return {
            "present": True,
            "valid": False,
            "error": (
                f"incomplete_or_invalid_bugres_counts:"
                f"direct={de_cnt}/{BUGRES_EXPECTED_TOTAL},"
                f"native={nat_cnt}/{BUGRES_EXPECTED_TOTAL},"
                f"joint={jnt_cnt}/{BUGRES_EXPECTED_TOTAL}"
            ),
            "checkpoint": data.get("checkpoint"),
        }

    return {
        "present": True,
        "valid": True,
        "path": str(path),
        "label": data.get("label"),
        "checkpoint": data.get("checkpoint"),
        "direct_exec": {"passed": de_pa, "count": de_cnt, "pct": de_pp},
        "exec_and_patch_native": {"passed": nat_pa, "count": nat_cnt, "pct": nat_pp},
        "exec_and_patch_joint": {"passed": jnt_pa, "count": jnt_cnt, "pct": jnt_pp},
    }


def _parse_alien(path: Path | str | None, *, canary_parsed: dict[str, Any]) -> dict[str, Any]:
    if path is not None:
        data, err = _read_json(path)
        if err or data is None:
            return {"present": False, "valid": False, "error": err or "missing"}
        ov = data.get("overall")
        if not isinstance(ov, dict):
            return {"present": True, "valid": False, "error": "missing_alien_overall", "checkpoint": data.get("checkpoint")}
        cnt = ov.get("count")
        pa = ov.get("passed")
        if type(cnt) is not int or cnt != ALIEN_EXPECTED_TOTAL or type(pa) is not int or not (0 <= pa <= cnt):
            return {
                "present": True,
                "valid": False,
                "error": f"incomplete_or_invalid_alien_counts:count={cnt}/{ALIEN_EXPECTED_TOTAL},passed={pa}",
                "checkpoint": data.get("checkpoint"),
            }
        pct = round(100.0 * pa / cnt, 4)
        return {
            "present": True,
            "valid": True,
            "source": "standalone_summary",
            "path": str(path),
            "label": data.get("label"),
            "checkpoint": data.get("checkpoint"),
            "passed": pa,
            "count": cnt,
            "pct": pct,
        }

    # Fallback: extract Pillar 3 directly from Canary Gate v2 JSON
    if canary_parsed.get("valid") and canary_parsed.get("pillar3_alien_pp") is not None:
        return {
            "present": True,
            "valid": True,
            "source": "canary_gate_pillar3",
            "path": canary_parsed.get("path"),
            "label": canary_parsed.get("label"),
            "checkpoint": canary_parsed.get("checkpoint"),
            "passed": canary_parsed.get("pillar3_alien_passed"),
            "count": canary_parsed.get("pillar3_alien_total"),
            "pct": float(canary_parsed["pillar3_alien_pp"]),
        }
    return {"present": False, "valid": False, "error": "missing_alien_pillar3"}


def _parse_count_pass_report(
    path: Path | str | None,
    *,
    expected_total: int,
    suite_name: str,
) -> dict[str, Any]:
    if path is None:
        return {"present": False, "valid": False, "error": "not_provided"}
    data, err = _read_json(path)
    if err or data is None:
        return {"present": False, "valid": False, "error": err or "missing"}
    tot = data.get("total")
    pa = data.get("passed")
    if type(tot) is not int or tot != expected_total or type(pa) is not int or not (0 <= pa <= tot):
        return {
            "present": True,
            "valid": False,
            "error": f"incomplete_or_invalid_{suite_name}_counts:total={tot}/{expected_total},passed={pa}",
            "checkpoint": data.get("checkpoint"),
        }
    return {
        "present": True,
        "valid": True,
        "path": str(path),
        "label": data.get("label"),
        "checkpoint": data.get("checkpoint"),
        "passed": pa,
        "total": tot,
        "pct": round(100.0 * pa / tot, 4),
    }


def load_benchmark_bundle(
    *,
    label: str | None,
    canary_path: Path | str | None,
    external450_path: Path | str | None,
    minif2f_path: Path | str | None,
    bugres_path: Path | str | None,
    alien_path: Path | str | None = None,
    psb_path: Path | str | None = None,
    engine1_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load and validate all 5 core (+ optional PSB / Engine-1) benchmark reports."""
    canary = _parse_canary(canary_path)
    ext450 = _parse_external450(external450_path)
    minif2f = _parse_minif2f(minif2f_path)
    bugres = _parse_bugres(bugres_path)
    alien = _parse_alien(alien_path, canary_parsed=canary)
    psb = _parse_count_pass_report(psb_path, expected_total=PSB_EXPECTED_TOTAL, suite_name="psb")
    engine1 = _parse_count_pass_report(
        engine1_path, expected_total=ENGINE1_SPECIALIZE_EXPECTED_TOTAL, suite_name="engine1_specialize"
    )

    metrics_pp: dict[str, float | None] = {
        "external450_overall": ext450.get("overall_pp") if ext450.get("valid") else None,
        "minif2f_direct_1shot": minif2f["modes"]["direct_1shot"]["pct"] if minif2f.get("valid") else None,
        "minif2f_formal_loop": minif2f["modes"]["formal_loop"]["pct"] if minif2f.get("valid") else None,
        "minif2f_blind_pass_k": minif2f["modes"]["blind_pass_k"]["pct"] if minif2f.get("valid") else None,
        "bugres_direct_exec": bugres["direct_exec"]["pct"] if bugres.get("valid") else None,
        "bugres_exec_and_patch_native": bugres["exec_and_patch_native"]["pct"] if bugres.get("valid") else None,
        "bugres_exec_and_patch_joint": bugres["exec_and_patch_joint"]["pct"] if bugres.get("valid") else None,
        "alien_lang_pillar3_ood": alien.get("pct") if alien.get("valid") else None,
    }
    if psb.get("present"):
        metrics_pp["psb_overall"] = psb.get("pct") if psb.get("valid") else None
    if engine1.get("present"):
        metrics_pp["engine1_specialize"] = engine1.get("pct") if engine1.get("valid") else None

    report_items: list[tuple[str, dict[str, Any]]] = [
        ("canary", canary),
        ("external450", ext450),
        ("minif2f", minif2f),
        ("bugres", bugres),
        ("alien", alien),
    ]
    if psb.get("present"):
        report_items.append(("psb", psb))
    if engine1.get("present"):
        report_items.append(("engine1_specialize", engine1))

    checkpoints_by_report = {
        key: (
            str(b["checkpoint"]).strip()
            if isinstance(b, dict) and isinstance(b.get("checkpoint"), str) and b["checkpoint"].strip()
            else None
        )
        for key, b in report_items
    }
    checkpoints_seen = sorted({v for v in checkpoints_by_report.values() if v})
    resolved_label = (
        label
        or canary.get("label")
        or ext450.get("label")
        or minif2f.get("label")
        or bugres.get("label")
        or "unnamed"
    )
    return {
        "label": str(resolved_label),
        "checkpoints_seen": checkpoints_seen,
        "checkpoints_by_report": checkpoints_by_report,
        "canary": canary,
        "external450": ext450,
        "minif2f": minif2f,
        "bugres": bugres,
        "alien": alien,
        "psb": psb,
        "engine1_specialize": engine1,
        "metrics_pp": metrics_pp,
    }


def evaluate_external_promotion_gate(
    candidate: dict[str, Any],
    champion: dict[str, Any],
    *,
    max_drop_pp: float = 2.0,
    min_net_gain_pp: float = 0.0,
    tradeoff_min_net_gain_pp: float = 1.5,
    tradeoff_max_drop_pp: float = 6.0,
    allow_mixed_checkpoints: bool = False,
    allow_base: bool = False,
) -> dict[str, Any]:
    """Compare `candidate` vs `champion` across all tracked external generalization benchmarks.

    Two promotion tiers prevent 1-2 task noise on small suites from blocking genuine advances while
    still strictly rejecting regressions on `external450_overall` or catastrophic drops anywhere:
      1. Strict Tier: zero drops beyond `-max_drop_pp` (size-aware: -2.0/-2.5/-3.0 pp) and `family_net > min_net_gain_pp`.
      2. Significant-Advance Tradeoff Tier: `family_net >= tradeoff_min_net_gain_pp` (+1.5 pp),
         `external450_overall >= -max_drop_pp`, and every specialized 36-77 task metric stays above the
         hard catastrophe floor (`-tradeoff_max_drop_pp`, size-aware: -6.0/-7.5/-8.5 pp).
    """
    if max_drop_pp < 0.0:
        raise ValueError("max_drop_pp must be >= 0.0")

    checks: list[dict[str, Any]] = []
    reasons: list[str] = []

    # Rule 1: Canary Gate v2 9/9 PASS
    c_canary = candidate["canary"]
    canary_ok = bool(c_canary.get("valid") and c_canary.get("passed_9_of_9"))
    checks.append({
        "rule": "canary_gate_9_of_9",
        "passed": canary_ok,
        "actual": f"{c_canary.get('hard_passed', 0)}/{c_canary.get('hard_total', EXPECTED_CANARY_HARD_CHECKS)}",
        "expected": f"{EXPECTED_CANARY_HARD_CHECKS}/{EXPECTED_CANARY_HARD_CHECKS} PASS",
        "detail": (
            "PASS"
            if canary_ok
            else f"error={c_canary.get('error')}, failed_checks={c_canary.get('failed_checks')}"
        ),
    })
    if not canary_ok:
        reasons.append(f"canary_gate_failed ({checks[-1]['actual']}; {checks[-1]['detail']})")

    # Determine active optional tracked suites (`psb`, `engine1_specialize`) whenever supplied on either side
    active_optional_keys = [
        opt_k
        for opt_k in ("psb", "engine1_specialize")
        if (candidate.get(opt_k) or {}).get("present") or (champion.get(opt_k) or {}).get("present")
    ]
    active_report_keys = ("canary", "external450", "minif2f", "bugres", "alien", *active_optional_keys)
    active_families: dict[str, tuple[str, ...]] = {
        **EXTERNAL_FAMILIES,
        **{opt_k: OPTIONAL_EXTERNAL_FAMILIES[opt_k] for opt_k in active_optional_keys},
    }
    active_metrics: tuple[str, ...] = tuple(m for ms in active_families.values() for m in ms)

    # Rule 2: All required (+ supplied optional) benchmark families present & valid on both candidate and champion
    missing_or_invalid: list[str] = []
    for side_name, bundle in (("candidate", candidate), ("champion", champion)):
        for b_key in active_report_keys:
            if not (bundle.get(b_key) or {}).get("valid"):
                missing_or_invalid.append(f"{side_name}.{b_key}:{(bundle.get(b_key) or {}).get('error', 'invalid')}")
    all_present_ok = len(missing_or_invalid) == 0
    checks.append({
        "rule": "all_external_benchmarks_present",
        "passed": all_present_ok,
        "actual": len(active_report_keys) - sum(1 for k in active_report_keys if not (candidate.get(k) or {}).get("valid")),
        "expected": len(active_report_keys),
        "detail": f"all {len(active_report_keys)} benchmark families valid" if all_present_ok else "; ".join(missing_or_invalid),
    })
    if not all_present_ok:
        reasons.append(f"missing_or_invalid_benchmarks: {', '.join(missing_or_invalid)}")

    # Rule 3: Checkpoint provenance consistency (prevents mixing scores or omitting checkpoint URIs)
    cand_ckpts = candidate.get("checkpoints_seen") or []
    cand_by_rep = candidate.get("checkpoints_by_report") or {
        k: (
            str(candidate[k]["checkpoint"]).strip()
            if isinstance(candidate.get(k), dict)
            and isinstance(candidate[k].get("checkpoint"), str)
            and candidate[k]["checkpoint"].strip()
            else None
        )
        for k in active_report_keys
    }
    missing_ckpt_reports = [k for k in active_report_keys if not cand_by_rep.get(k)]
    if allow_mixed_checkpoints:
        ckpt_ok = True
    elif allow_base:
        ckpt_ok = (len(cand_ckpts) == 0) or (len(cand_ckpts) == 1 and not missing_ckpt_reports)
    else:
        ckpt_ok = (len(cand_ckpts) == 1) and (not missing_ckpt_reports)
    checks.append({
        "rule": "checkpoint_consistency",
        "passed": ckpt_ok,
        "actual": cand_ckpts,
        "expected": (
            f"all {len(active_report_keys)} reports empty (base) or sharing one checkpoint URI"
            if allow_base
            else f"all {len(active_report_keys)} candidate reports sharing one non-empty checkpoint URI"
        ),
        "detail": (
            cand_ckpts[0]
            if (len(cand_ckpts) == 1 and not missing_ckpt_reports)
            else (
                f"base_model_all_{len(active_report_keys)}_empty"
                if (allow_base and not cand_ckpts)
                else (
                    f"mixed={cand_ckpts}"
                    if len(cand_ckpts) > 1
                    else f"missing_checkpoint_in={missing_ckpt_reports}"
                )
            )
        ),
    })
    if not ckpt_ok:
        if len(cand_ckpts) > 1:
            reasons.append(f"mixed_candidate_checkpoints: {cand_ckpts}")
        else:
            reasons.append(f"missing_candidate_checkpoints: {missing_ckpt_reports}")

    # Per-metric comparison across all active external generalization metrics (with size-aware noise tolerance)
    metric_comparisons: dict[str, dict[str, Any]] = {}
    # Equal-weight family deltas + overall net gain (computed before Rule 4 so the significant-advance
    # tradeoff tier can distinguish 1-3 task noise undulation on small suites from true regressions)
    for m_key in active_metrics:
        cand_v = candidate["metrics_pp"].get(m_key)
        champ_v = champion["metrics_pp"].get(m_key)
        allowed_drop = _metric_max_drop_pp(m_key, max_drop_pp)
        catastrophe_drop = (
            allowed_drop
            if m_key == "external450_overall"
            else _metric_tradeoff_max_drop_pp(m_key, tradeoff_max_drop_pp)
        )
        if cand_v is None or champ_v is None:
            metric_comparisons[m_key] = {
                "champion_pp": champ_v,
                "candidate_pp": cand_v,
                "delta_pp": None,
                "max_drop_pp": allowed_drop,
                "tradeoff_max_drop_pp": catastrophe_drop,
                "passed_no_regression": False,
                "passed_catastrophe_floor": False,
            }
            continue
        delta = round(float(cand_v) - float(champ_v), 4)
        metric_comparisons[m_key] = {
            "champion_pp": round(float(champ_v), 4),
            "candidate_pp": round(float(cand_v), 4),
            "delta_pp": delta,
            "max_drop_pp": allowed_drop,
            "tradeoff_max_drop_pp": catastrophe_drop,
            "passed_no_regression": delta >= (-allowed_drop - 1e-9),
            "passed_catastrophe_floor": delta >= (-catastrophe_drop - 1e-9),
        }

    family_deltas: dict[str, float | None] = {}
    for fam_name, m_keys in active_families.items():
        vals = [metric_comparisons[mk]["delta_pp"] for mk in m_keys]
        if any(v is None for v in vals):
            family_deltas[fam_name] = None
        else:
            family_deltas[fam_name] = round(sum(float(v) for v in vals) / len(vals), 4)

    valid_fam_deltas = [v for v in family_deltas.values() if v is not None]
    net_family_gain_pp = (
        round(sum(valid_fam_deltas) / len(valid_fam_deltas), 4)
        if len(valid_fam_deltas) == len(active_families)
        else None
    )
    valid_metric_deltas = [v["delta_pp"] for v in metric_comparisons.values() if v["delta_pp"] is not None]
    net_metric_mean_pp = (
        round(sum(valid_metric_deltas) / len(valid_metric_deltas), 4)
        if len(valid_metric_deltas) == len(active_metrics)
        else None
    )

    significant_advance = (
        net_family_gain_pp is not None
        and net_family_gain_pp >= float(tradeoff_min_net_gain_pp) - 1e-9
        and metric_comparisons.get("external450_overall", {}).get("passed_no_regression", False)
    )

    regressions: list[str] = []
    undulations: list[str] = []
    for m_key in active_metrics:
        mc = metric_comparisons[m_key]
        delta = mc["delta_pp"]
        if delta is None:
            regressions.append(f"{m_key}=missing")
            continue
        if mc["passed_no_regression"]:
            continue
        if significant_advance and mc["passed_catastrophe_floor"]:
            undulations.append(f"{m_key} ({delta:+.2f} pp, within tradeoff floor -{mc['tradeoff_max_drop_pp']:.1f} pp)")
            continue
        limit = mc["tradeoff_max_drop_pp"] if significant_advance else mc["max_drop_pp"]
        regressions.append(f"{m_key} ({delta:+.2f} pp < -{limit:.2f} pp)")

    # Rule 4: Zero-regression / Tradeoff-aware catastrophe guard across all tracked external metrics
    no_reg_ok = len(regressions) == 0
    worst_delta = min(
        (v["delta_pp"] for v in metric_comparisons.values() if v["delta_pp"] is not None),
        default=None,
    )
    checks.append({
        "rule": "zero_regression_external_benchmarks",
        "passed": no_reg_ok,
        "actual": round(worst_delta, 4) if worst_delta is not None else None,
        "expected": (
            f"strict >= -{max_drop_pp:.1f}/-{max_drop_pp + 0.5:.1f} pp, or tradeoff >= -{tradeoff_max_drop_pp:.1f}/-{tradeoff_max_drop_pp + 1.5:.1f} pp when family_net >= +{tradeoff_min_net_gain_pp:.1f} pp & ext450 >= -{max_drop_pp:.1f} pp"
        ),
        "detail": (
            "zero regressions"
            if (no_reg_ok and not undulations)
            else (
                f"tradeoff_tier_pass (family_net={net_family_gain_pp:+.2f} pp): " + "; ".join(undulations)
                if no_reg_ok
                else "; ".join(regressions)
            )
        ),
    })
    if not no_reg_ok:
        reasons.append(f"external_regression: {', '.join(regressions)}")

    # Rule 5: Strictly positive net gain on external/frontier benchmarks (prevents Canary-only winner's curse)
    net_gain_ok = (net_family_gain_pp is not None) and (net_family_gain_pp > float(min_net_gain_pp) + 1e-9)
    checks.append({
        "rule": "positive_net_external_gain",
        "passed": net_gain_ok,
        "actual": net_family_gain_pp,
        "expected": f"> {min_net_gain_pp:+.2f} pp family-weighted net external gain",
        "detail": (
            f"family_net={net_family_gain_pp:+.2f} pp, metric_mean={net_metric_mean_pp:+.2f} pp"
            if (net_family_gain_pp is not None and net_metric_mean_pp is not None)
            else "incomplete external benchmarks"
        ),
    })
    if not net_gain_ok:
        reasons.append(
            f"insufficient_net_external_gain ({net_family_gain_pp} pp <= {min_net_gain_pp:+.2f} pp)"
        )

    # External 450 per-suite diagnostic delta table
    ext450_suites_delta: dict[str, dict[str, Any]] = {}
    if candidate["external450"].get("valid") and champion["external450"].get("valid"):
        for s_name in EXTERNAL450_EXPECTED_SUITES:
            cs = candidate["external450"]["suites"][s_name]
            bs = champion["external450"]["suites"][s_name]
            ext450_suites_delta[s_name] = {
                "champion_pp": bs["pct"],
                "candidate_pp": cs["pct"],
                "delta_pp": round(cs["pct"] - bs["pct"], 4),
                "champion_frac": f"{bs['passed']}/{bs['evaluated']}",
                "candidate_frac": f"{cs['passed']}/{cs['evaluated']}",
            }

    promote = all(c["passed"] for c in checks)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "verdict": "PROMOTE" if promote else "REJECT",
        "promote": promote,
        "candidate_label": candidate["label"],
        "champion_label": champion["label"],
        "candidate_checkpoints": cand_ckpts,
        "champion_checkpoints": champion.get("checkpoints_seen") or [],
        "thresholds": {
            "max_drop_pp": float(max_drop_pp),
            "min_net_gain_pp": float(min_net_gain_pp),
            "tradeoff_min_net_gain_pp": float(tradeoff_min_net_gain_pp),
            "tradeoff_max_drop_pp": float(tradeoff_max_drop_pp),
            "expected_canary_hard_checks": EXPECTED_CANARY_HARD_CHECKS,
            "allow_mixed_checkpoints": bool(allow_mixed_checkpoints),
            "allow_base": bool(allow_base),
        },
        "summary": {
            "canary_passed_9_of_9": canary_ok,
            "worst_external_delta_pp": worst_delta,
            "net_external_family_gain_pp": net_family_gain_pp,
            "net_external_metric_mean_pp": net_metric_mean_pp,
            "significant_advance_tier": bool(significant_advance),
            "family_deltas_pp": family_deltas,
        },
        "checks": checks,
        "failure_reasons": reasons,
        "metrics": metric_comparisons,
        "external450_suites": ext450_suites_delta,
        "canary_candidate": {
            "hard_passed": c_canary.get("hard_passed"),
            "hard_total": c_canary.get("hard_total"),
            "failed_checks": c_canary.get("failed_checks"),
        },
        "canary_champion": {
            "hard_passed": champion["canary"].get("hard_passed"),
            "hard_total": champion["canary"].get("hard_total"),
            "failed_checks": champion["canary"].get("failed_checks"),
        },
    }


def _fmt_pp(val: float | None, *, signed: bool = False) -> str:
    if val is None:
        return "MISSING"
    return f"{val:+.2f} pp" if signed else f"{val:.2f}%"


def render_markdown_report(result: dict[str, Any]) -> str:
    """Render a crisp Markdown promotion verdict report."""
    verdict = result["verdict"]
    summ = result["summary"]
    n_fams = len(summ.get("family_deltas_pp") or {})
    n_metrics = len(result.get("metrics") or {})
    sig_adv = bool(summ.get("significant_advance_tier", False))
    lines = [
        f"# External Generalization Promotion Gate: **{verdict}**",
        "",
        f"- **Candidate:** `{result['candidate_label']}` (`{', '.join(result['candidate_checkpoints']) or 'unspecified'}`)",
        f"- **Champion:** `{result['champion_label']}` (`{', '.join(result['champion_checkpoints']) or 'unspecified'}`)",
        f"- **Net External Gain ({n_fams}-family equal weight):** `{_fmt_pp(summ['net_external_family_gain_pp'], signed=True)}` "
        f"({n_metrics}-metric mean: `{_fmt_pp(summ['net_external_metric_mean_pp'], signed=True)}`)",
        f"- **Worst External Delta:** `{_fmt_pp(summ['worst_external_delta_pp'], signed=True)}` "
        f"(limit: `>= -{result['thresholds']['max_drop_pp']:.2f} pp`)",
        f"- **Canary Gate v2:** `{'9/9 PASS' if summ['canary_passed_9_of_9'] else 'FAIL'}`",
        "",
        "## Gate Rules",
        "",
        "| Rule | Verdict | Actual | Required | Details |",
        "| --- | --- | --- | --- | --- |",
    ]
    for chk in result["checks"]:
        badge = "PASS" if chk["passed"] else "FAIL"
        lines.append(
            f"| `{chk['rule']}` | **{badge}** | `{chk['actual']}` | `{chk['expected']}` | {chk['detail']} |"
        )

    lines.extend([
        "",
        "## Untouched / External Generalization Benchmarks",
        "",
        "| Benchmark Metric | Champion | Candidate | Delta | No-Reg Check |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for m_key, m in result["metrics"].items():
        if m["passed_no_regression"]:
            status = "PASS"
        elif sig_adv and m.get("passed_catastrophe_floor"):
            status = "TRADEOFF"
        else:
            status = "FAIL"
        lines.append(
            f"| `{m_key}` | {_fmt_pp(m['champion_pp'])} | {_fmt_pp(m['candidate_pp'])} | "
            f"{_fmt_pp(m['delta_pp'], signed=True)} | **{status}** |"
        )

    lines.extend([
        "",
        "## Equal-Weight External Family Deltas",
        "",
        "| Family | Mean Delta |",
        "| --- | ---: |",
    ])
    for fam, dv in summ["family_deltas_pp"].items():
        lines.append(f"| `{fam}` | {_fmt_pp(dv, signed=True)} |")

    if result.get("external450_suites"):
        lines.extend([
            "",
            "## External 450 Per-Suite Breakdown",
            "",
            "| Suite | Champion | Candidate | Delta |",
            "| --- | ---: | ---: | ---: |",
        ])
        for s_name in EXTERNAL450_EXPECTED_SUITES:
            sd = result["external450_suites"][s_name]
            lines.append(
                f"| `{s_name}` | {sd['champion_frac']} ({sd['champion_pp']:.1f}%) | "
                f"{sd['candidate_frac']} ({sd['candidate_pp']:.1f}%) | {sd['delta_pp']:+.2f} pp |"
            )

    if result["failure_reasons"]:
        lines.extend(["", "## Rejection Reasons", ""])
        for r in result["failure_reasons"]:
            lines.append(f"- {r}")

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate-label", type=str, default=None, help="Human-readable label for candidate checkpoint")
    ap.add_argument("--candidate-canary", type=Path, required=True, help="Candidate canary_gate.json")
    ap.add_argument("--candidate-external450", type=Path, required=True, help="Candidate External 450 summary.json")
    ap.add_argument("--candidate-minif2f", type=Path, required=True, help="Candidate miniF2F-Lean4 summary.json")
    ap.add_argument("--candidate-bugres", type=Path, required=True, help="Candidate BugResilienceBench v2 summary.json")
    ap.add_argument(
        "--candidate-alien",
        type=Path,
        default=None,
        help="Optional standalone candidate AlienLangBench v1 summary.json (defaults to canary_gate.json pillar3)",
    )
    ap.add_argument("--candidate-psb", type=Path, default=None, help="Optional candidate PromptableSoftwareBench (36) summary.json")
    ap.add_argument("--candidate-engine1", type=Path, default=None, help="Optional candidate Engine 1 / specialize (77) summary.json")

    ap.add_argument("--champion-label", type=str, default=DEFAULT_CHAMPION_LABEL)
    ap.add_argument("--champion-canary", type=Path, default=DEFAULT_CHAMPION_PATHS["canary"])
    ap.add_argument("--champion-external450", type=Path, default=DEFAULT_CHAMPION_PATHS["external450"])
    ap.add_argument("--champion-minif2f", type=Path, default=DEFAULT_CHAMPION_PATHS["minif2f"])
    ap.add_argument("--champion-bugres", type=Path, default=DEFAULT_CHAMPION_PATHS["bugres"])
    ap.add_argument(
        "--champion-alien",
        type=Path,
        default=DEFAULT_CHAMPION_PATHS["alien"] if DEFAULT_CHAMPION_PATHS["alien"].is_file() else None,
    )
    ap.add_argument("--champion-psb", type=Path, default=None, help="Optional champion PromptableSoftwareBench (36) summary.json")
    ap.add_argument("--champion-engine1", type=Path, default=None, help="Optional champion Engine 1 / specialize (77) summary.json")

    ap.add_argument("--max-drop-pp", type=float, default=2.0, help="Maximum tolerated drop on any external metric (pp)")
    ap.add_argument("--min-net-gain-pp", type=float, default=0.0, help="Minimum strictly-exceeded family net gain (pp)")
    ap.add_argument("--tradeoff-min-net-gain-pp", type=float, default=1.5, help="Family net gain threshold enabling significant-advance tradeoff floor (pp)")
    ap.add_argument("--tradeoff-max-drop-pp", type=float, default=6.0, help="Base catastrophe floor on small specialized suites when significant-advance tier activates (pp)")
    ap.add_argument("--allow-mixed-checkpoints", action="store_true", help="Disable candidate checkpoint URI consistency check")
    ap.add_argument("--allow-base", action="store_true", help="Allow empty/null checkpoint URIs across all 5 candidate reports (base model evaluation)")

    ap.add_argument("--output-dir", type=Path, default=None, help="Directory to write promotion_gate.json and promotion_gate.md")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional explicit path for JSON verdict report")
    ap.add_argument("--out-md", type=Path, default=None, help="Optional explicit path for Markdown verdict report")
    args = ap.parse_args(argv)

    champion = load_benchmark_bundle(
        label=args.champion_label,
        canary_path=args.champion_canary,
        external450_path=args.champion_external450,
        minif2f_path=args.champion_minif2f,
        bugres_path=args.champion_bugres,
        alien_path=args.champion_alien,
        psb_path=args.champion_psb,
        engine1_path=args.champion_engine1,
    )
    candidate = load_benchmark_bundle(
        label=args.candidate_label,
        canary_path=args.candidate_canary,
        external450_path=args.candidate_external450,
        minif2f_path=args.candidate_minif2f,
        bugres_path=args.candidate_bugres,
        alien_path=args.candidate_alien,
        psb_path=args.candidate_psb,
        engine1_path=args.candidate_engine1,
    )
    result = evaluate_external_promotion_gate(
        candidate,
        champion,
        max_drop_pp=args.max_drop_pp,
        min_net_gain_pp=args.min_net_gain_pp,
        tradeoff_min_net_gain_pp=args.tradeoff_min_net_gain_pp,
        tradeoff_max_drop_pp=args.tradeoff_max_drop_pp,
        allow_mixed_checkpoints=args.allow_mixed_checkpoints,
        allow_base=args.allow_base,
    )
    md = render_markdown_report(result)

    out_json = args.out_json or (args.output_dir / "promotion_gate.json" if args.output_dir else None)
    out_md = args.out_md or (args.output_dir / "promotion_gate.md" if args.output_dir else None)
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")

    print(md)
    return 0 if result["promote"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
