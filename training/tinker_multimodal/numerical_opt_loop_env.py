"""Engine-1 Interactive Numerical Optimization & Visual-Residual Environment (`NumericalOptLoopEnv`).

Inherits `TransformRepoEnv` (`src://`, `dst://`, `scratch://`, `<write_file>`, `repo.atlas`,
parallel `repo.read`, `context.handover`, Bubblewrap OS sandboxing, `AUTO_GRADE_ON_TURN_LIMIT=True`)
and layers two Engine-1 superpowers cleanly on top:

  1. **Direct Continuous RL Optimization Rewards (`reward in [0.0, 1.5]`)**:
     - Monotonic log-accuracy base score in `[0.0, 1.0]` giving smooth GRPO gradient even before
       reaching tight tolerances (`1e-1 -> 1e-2 -> 1e-4 -> 1e-8`).
     - Strictly accuracy-gated optimization bonus in `[0.0, 0.5]` (ZERO reward hacking — returns
       `0.0` bonus if accuracy fails!) rewarding:
         * Iteration-count reduction (`preconditioner_warmstart`: `1 - iters / baseline_iters`)
         * Wall-clock speedup (`numerical_f1_specializer` / `adjoint_jacobian_synth`: `log2(speedup) / 4`)
         * Worst-case ULP precision reduction (`ulp_stability_repair`: `1 - log2(ulp) / log2(baseline_ulp)`).
  2. **Visual-Residual Closed-Loop Debugging (`ImageChunk`)**:
     - Whenever a public `repo.run_test` run returns diagnostic arrays (`residual_curve`,
       `error_grid`, or `spectrum`), renders a crisp pure-PIL/NumPy diagnostic PNG (`< 15 ms`,
       no matplotlib dependency) into `artifact_dir` and attaches `{"type": "image_path", ...}`
       to the tool observation message so `Inkling-2-Mini` literally *sees* stiffness, aliasing,
       oscillation, or boundary blowup.
"""

from __future__ import annotations

import base64
import copy
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from . import repo_snapshot, transform_cli, transform_script
from .repo_artifact import publish
from .transform_env import TransformRepoEnv, missing_source_copy
from .visual_tool_wire import _to_repo_rel_or_abs

KIND = "numerical_opt_loop"

NUMERICAL_OPT_MODES: tuple[str, ...] = (
    "preconditioner_warmstart",
    "visual_residual_debug",
    "ulp_stability_repair",
    "adjoint_jacobian_synth",
    "numerical_f1_specializer",
    "numerical_free_pseudo",
)


def compute_numerical_opt_reward(
    metrics: Mapping[str, Any],
    *,
    mode: str = "visual_residual_debug",
    target_tol: float = 1e-6,
    baseline_iters: float | None = None,
    baseline_ulp: float | None = None,
    min_speedup: float = 1.0,
) -> dict[str, Any]:
    """Compute strictly monotonic, reward-hacking-proof continuous RL reward in `[0.0, 1.5]`.

    - Accuracy term in `[0.0, 1.0]` uses smooth `-log10(err)` progress toward `target_tol`.
    - Optimization bonus in `[0.0, 0.5]` is ONLY granted when `accuracy_passed` is True.
    """
    tol = max(float(target_tol), 1e-15)

    # Identify primary scalar error metric & reject any non-finite (NaN/Inf) error or max_ulp immediately
    has_non_finite = False
    err_val: float | None = None
    for key in ("rel_residual", "l2_err", "kkt_gap", "max_abs_err", "error"):
        v = metrics.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if not math.isfinite(fv):
                has_non_finite = True
            elif fv >= 0.0 and err_val is None:
                err_val = fv

    max_ulp = metrics.get("max_ulp")
    max_ulp_f: float | None = None
    if isinstance(max_ulp, (int, float)) and not isinstance(max_ulp, bool):
        fv = float(max_ulp)
        if not math.isfinite(fv):
            has_non_finite = True
        else:
            max_ulp_f = fv
    max_ulp_tol = metrics.get("max_ulp_tol")
    max_ulp_tol_f = (
        float(max_ulp_tol)
        if isinstance(max_ulp_tol, (int, float)) and not isinstance(max_ulp_tol, bool) and math.isfinite(float(max_ulp_tol))
        else None
    )

    if has_non_finite:
        acc_passed = False
    elif "accuracy_passed" in metrics:
        acc_passed = bool(metrics["accuracy_passed"])
    else:
        has_ulp_check = max_ulp_f is not None and max_ulp_tol_f is not None
        has_err_check = err_val is not None
        if has_ulp_check and has_err_check:
            acc_passed = (max_ulp_f <= max_ulp_tol_f) and (err_val <= tol)
        elif has_ulp_check:
            acc_passed = max_ulp_f <= max_ulp_tol_f
        elif has_err_check:
            acc_passed = err_val <= tol
        else:
            acc_passed = bool(metrics.get("passed", False))

    if has_non_finite:
        acc_score = 0.0
    elif acc_passed:
        acc_score = 1.0
    elif err_val is not None:
        # Smooth log-residual shaping: err >= 1.0 -> 0.0, err == tol -> 0.90 (strictly below 1.0 until passed)
        denom = max(-math.log10(tol), 1.0)
        if err_val <= 0.0:
            acc_score = 0.90
        elif err_val >= 1.0:
            acc_score = max(0.0, 0.15 / (1.0 + math.log10(err_val)))
        else:
            progress = max(0.0, min(1.0, -math.log10(max(err_val, 1e-15)) / denom))
            acc_score = 0.15 + 0.75 * progress
    elif max_ulp_f is not None and baseline_ulp and baseline_ulp > 1.0:
        # Smooth log-ULP progress when error is measured in ULPs
        ulp_prog = 1.0 - (math.log2(max(max_ulp_f, 1.0)) / math.log2(max(float(baseline_ulp), 2.0)))
        acc_score = max(0.0, min(0.85, 0.85 * ulp_prog))
    else:
        acc_score = 0.0

    # Optimization bonus strictly gated on `acc_passed` (prevents returning fast garbage)
    opt_bonus = 0.0
    passed = acc_passed
    fail_reason: str | None = None
    speedup_val = metrics.get("speedup")
    speedup_f = (
        float(speedup_val)
        if isinstance(speedup_val, (int, float)) and not isinstance(speedup_val, bool) and math.isfinite(float(speedup_val))
        else None
    )
    iters_val = metrics.get("iters")
    iters_f = (
        float(iters_val)
        if isinstance(iters_val, (int, float)) and not isinstance(iters_val, bool) and math.isfinite(float(iters_val))
        else None
    )
    b_iters = baseline_iters if baseline_iters is not None else metrics.get("baseline_iters")
    b_iters_f = float(b_iters) if isinstance(b_iters, (int, float)) and not isinstance(b_iters, bool) and float(b_iters) > 0.0 else None
    b_ulp = baseline_ulp if baseline_ulp is not None else metrics.get("baseline_ulp")
    b_ulp_f = float(b_ulp) if isinstance(b_ulp, (int, float)) and not isinstance(b_ulp, bool) and float(b_ulp) > 1.0 else None

    if acc_passed:
        if float(min_speedup) > 1.0 and (speedup_f is None or speedup_f < float(min_speedup)):
            passed = False
            acc_score = 0.85  # Accurate but missed required speedup gate
            opt_bonus = 0.0
            fail_reason = "speedup_gate_failed"
        elif mode == "preconditioner_warmstart" and iters_f is not None and b_iters_f is not None:
            red = max(0.0, min(0.95, 1.0 - (iters_f / b_iters_f)))
            opt_bonus = 0.5 * red
        elif mode in ("numerical_f1_specializer", "adjoint_jacobian_synth") and speedup_f is not None:
            if speedup_f < float(min_speedup):
                passed = False
                acc_score = 0.85  # Accurate but missed required speedup gate
                fail_reason = "speedup_gate_failed"
            else:
                opt_bonus = 0.5 * max(0.0, min(1.0, math.log2(max(speedup_f, 1.0)) / 4.0))
        elif mode == "ulp_stability_repair" and max_ulp_f is not None and b_ulp_f is not None:
            ulp_red = max(0.0, min(1.0, 1.0 - math.log2(max(max_ulp_f, 1.0)) / math.log2(b_ulp_f)))
            opt_bonus = 0.4 * ulp_red
        else:
            # Generic continuous bonus if speedup or iteration reduction is reported
            if iters_f is not None and b_iters_f is not None:
                opt_bonus = max(opt_bonus, 0.4 * max(0.0, min(0.95, 1.0 - (iters_f / b_iters_f))))
            if speedup_f is not None and speedup_f > 1.0:
                opt_bonus = max(opt_bonus, 0.4 * max(0.0, min(1.0, math.log2(speedup_f) / 4.0)))

    total_score = round(max(0.0, min(1.5, acc_score + opt_bonus)), 5)
    return {
        "passed": bool(passed),
        "accuracy_passed": bool(acc_passed),
        "reason": fail_reason or ("ok" if passed else ("non_finite_metric" if has_non_finite else "numerical_tol_failed")),
        "score": total_score,
        "accuracy_score": round(acc_score, 5),
        "optimization_bonus": round(opt_bonus, 5),
        "rel_error": err_val,
        "max_ulp": max_ulp_f,
        "iters": iters_f,
        "speedup": speedup_f,
    }


def _color_diverging(norm_val: float) -> tuple[int, int, int]:
    """Map `norm_val in [0, 1]` to a clean dark-blue -> cyan -> yellow -> red heatmap."""
    fv = float(norm_val)
    if not math.isfinite(fv):
        return (255, 40, 40)
    v = max(0.0, min(1.0, fv))
    if v < 0.33:
        t = v / 0.33
        return (int(15 + 20 * t), int(30 + 160 * t), int(90 + 140 * t))
    if v < 0.66:
        t = (v - 0.33) / 0.33
        return (int(35 + 215 * t), int(190 + 55 * t), int(230 - 180 * t))
    t = (v - 0.66) / 0.34
    return (int(250 - 30 * t), int(245 - 195 * t), int(50 - 30 * t))


def render_numerical_diagnostic_png(
    metrics: Mapping[str, Any],
    out_path: Path,
    *,
    title: str = "Numerical Diagnostic",
) -> Path | None:
    """Render a compact pure-PIL/NumPy diagnostic plot (residual curve, 2D error heatmap, or spectrum).

    Returns `out_path` if at least one diagnostic array was present, else `None`.
    """
    curve = metrics.get("residual_curve")
    grid = metrics.get("error_grid")
    spectrum = metrics.get("spectrum")

    panels: list[tuple[str, Any]] = []
    if isinstance(curve, Sequence) and len(curve) >= 2:
        panels.append(("log10(residual) vs iter", [float(x) for x in curve if isinstance(x, (int, float))]))
    if isinstance(spectrum, Sequence) and len(spectrum) >= 2:
        panels.append(("log10(spectrum)", [float(x) for x in spectrum if isinstance(x, (int, float))]))
    if isinstance(grid, Sequence) and len(grid) >= 2 and isinstance(grid[0], Sequence):
        panels.append(("2D |error| heatmap", grid))

    panels = [(label, data) for label, data in panels if data]
    if not panels:
        return None

    pw, ph = 260, 200
    pad = 16
    w = pad + len(panels) * (pw + pad)
    h = ph + 44
    img = Image.new("RGB", (w, h), (18, 22, 30))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 8), title[:72], fill=(235, 240, 250))

    for pi, (label, data) in enumerate(panels):
        x0 = pad + pi * (pw + pad)
        y0 = 30
        x1 = x0 + pw
        y1 = y0 + ph - 12
        draw.rectangle([x0, y0, x1, y1], fill=(28, 34, 46), outline=(85, 95, 115), width=1)
        draw.text((x0 + 6, y0 + 4), label, fill=(200, 215, 235))
        px0, py0, px1, py1 = x0 + 10, y0 + 22, x1 - 10, y1 - 16

        if label == "2D |error| heatmap":
            arr = np.abs(np.asarray(data, dtype=np.float64))
            finite = arr[np.isfinite(arr)]
            hi = float(np.percentile(finite, 98)) if finite.size else 1.0
            arr = np.nan_to_num(arr, nan=1e15, posinf=1e15, neginf=1e15)
            hi = max(hi, 1e-12) if math.isfinite(hi) else 1e15
            norm = np.clip(arr / hi, 0.0, 1.0)
            gh, gw = norm.shape[0], norm.shape[1]
            rgb = np.zeros((gh, gw, 3), dtype=np.uint8)
            for r in range(gh):
                for c in range(gw):
                    rgb[r, c] = _color_diverging(norm[r, c])
            hm = Image.fromarray(rgb, mode="RGB").resize((max(1, px1 - px0), max(1, py1 - py0)), Image.Resampling.NEAREST)
            img.paste(hm, (px0, py0))
            draw.text((x0 + 8, y1 - 13), f"max={float(arr.max()):.2e}", fill=(180, 195, 215))
        else:
            vals = np.asarray(data, dtype=np.float64)
            vals = np.nan_to_num(vals, nan=1e15, posinf=1e15, neginf=-1e15)
            vals = np.log10(np.clip(np.abs(vals), 1e-15, 1e15))
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            if not (math.isfinite(vmin) and math.isfinite(vmax)):
                vmin, vmax = -15.0, 15.0
            if vmax - vmin < 1e-6:
                vmax = vmin + 1.0
            # Draw horizontal reference gridlines
            for frac in (0.0, 0.5, 1.0):
                gy = int(py1 - frac * (py1 - py0))
                draw.line([(px0, gy), (px1, gy)], fill=(50, 58, 72), width=1)
            pts: list[tuple[int, int]] = []
            n = len(vals)
            for idx, v in enumerate(vals):
                gx = int(px0 + (idx / max(1, n - 1)) * (px1 - px0))
                gy = int(py1 - ((v - vmin) / (vmax - vmin)) * (py1 - py0))
                pts.append((gx, gy))
            if len(pts) >= 2:
                color = (90, 210, 255) if "residual" in label else (255, 190, 90)
                draw.line(pts, fill=color, width=2)
            draw.text((x0 + 8, y1 - 13), f"[{vmin:.1f}, {vmax:.1f}]", fill=(180, 195, 215))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _extract_numeric_metrics_from_grade(result: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract structured JSON numerical metrics from verifier result or case stdout."""
    if isinstance(result.get("numeric_metrics"), Mapping):
        return dict(result["numeric_metrics"])
    for key in ("stdout", "actual_stdout", "details", "diagnostic"):
        raw = result.get(key)
        if isinstance(raw, str) and "{" in raw:
            for line in reversed(raw.splitlines()):
                s = line.strip()
                if s.startswith("{") and s.endswith("}"):
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict) and any(
                            k in obj
                            for k in (
                                "rel_residual",
                                "l2_err",
                                "kkt_gap",
                                "max_ulp",
                                "iters",
                                "speedup",
                                "residual_curve",
                                "error_grid",
                                "spectrum",
                                "accuracy_passed",
                            )
                        ):
                            return obj
                    except Exception:
                        continue
    return None


class NumericalOptLoopEnv(TransformRepoEnv):
    """Multi-turn Engine-1 Numerical Optimization & Visual-Residual Environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        repo_store: Path | None = None,
        **kwargs: Any,
    ) -> None:
        v = row.get("verifier") or {}
        self.numerical_cfg: dict[str, Any] = dict(v.get("numerical_opt") or row.get("numerical_opt") or {})
        self.numerical_mode: str = str(self.numerical_cfg.get("mode") or "visual_residual_debug")
        self.target_tol: float = float(self.numerical_cfg.get("target_tol", 1e-6))
        self.baseline_iters: float | None = (
            float(self.numerical_cfg["baseline_iters"]) if self.numerical_cfg.get("baseline_iters") is not None else None
        )
        self.baseline_ulp: float | None = (
            float(self.numerical_cfg["baseline_ulp"]) if self.numerical_cfg.get("baseline_ulp") is not None else None
        )
        self.min_speedup: float = float(self.numerical_cfg.get("min_speedup", 1.0))
        raw_case_timeout = self.numerical_cfg.get("case_timeout_s")
        self.case_timeout_s: float = (
            max(1.0, min(20.0, float(raw_case_timeout)))
            if isinstance(raw_case_timeout, (int, float)) and not isinstance(raw_case_timeout, bool) and math.isfinite(float(raw_case_timeout))
            else 5.0
        )
        self._last_diag_image: str | None = None
        super().__init__(row, repo_store=repo_store, **kwargs)

    def _aggregate_case_metrics(
        self,
        per_case_raw: list[dict[str, Any]],
        per_case_scored: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Aggregate per-case numerical metrics conservatively (worst-case error/ULP, mean iters, geo-mean speedup)."""
        agg: dict[str, Any] = {
            "accuracy_passed": all(bool(s["accuracy_passed"]) for s in per_case_scored),
            "cases_evaluated": len(per_case_raw),
        }
        for key in ("rel_residual", "l2_err", "kkt_gap", "max_abs_err", "error"):
            vals = [
                float(m[key])
                for m in per_case_raw
                if isinstance(m.get(key), (int, float)) and math.isfinite(float(m[key]))
            ]
            if vals:
                agg[key] = max(vals)
        ulp_vals = [
            float(m["max_ulp"])
            for m in per_case_raw
            if isinstance(m.get("max_ulp"), (int, float)) and math.isfinite(float(m["max_ulp"]))
        ]
        if ulp_vals:
            agg["max_ulp"] = max(ulp_vals)
        ulp_tols = [
            float(m["max_ulp_tol"])
            for m in per_case_raw
            if isinstance(m.get("max_ulp_tol"), (int, float)) and math.isfinite(float(m["max_ulp_tol"]))
        ]
        if ulp_tols:
            agg["max_ulp_tol"] = min(ulp_tols)
        iter_vals = [
            float(m["iters"])
            for m in per_case_raw
            if isinstance(m.get("iters"), (int, float)) and math.isfinite(float(m["iters"]))
        ]
        if iter_vals:
            agg["iters"] = round(sum(iter_vals) / len(iter_vals), 3)
        sp_vals = [
            float(m["speedup"])
            for m in per_case_raw
            if isinstance(m.get("speedup"), (int, float)) and math.isfinite(float(m["speedup"])) and float(m["speedup"]) > 0.0
        ]
        if sp_vals:
            agg["speedup"] = round(math.exp(sum(math.log(v) for v in sp_vals) / len(sp_vals)), 4)

        # Pick diagnostic arrays from the lowest-scoring (hardest/failing) case that emitted arrays
        ranked = sorted(
            range(len(per_case_raw)),
            key=lambda i: (float(per_case_scored[i]["score"]), -(float(per_case_scored[i]["rel_error"] or 0.0))),
        )
        for idx in ranked:
            m = per_case_raw[idx]
            has_arr = False
            for akey in ("residual_curve", "spectrum", "error_grid"):
                if m.get(akey) is not None and akey not in agg:
                    agg[akey] = m[akey]
                    has_arr = True
            if has_arr:
                break
        return agg

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        locked_driver = self.numerical_cfg.get("locked_driver")
        use_num_runner = bool(self.numerical_cfg.get("use_numerical_case_runner")) or isinstance(locked_driver, Mapping)
        if not use_num_runner:
            return super()._grade(cases, public_feedback=public_feedback, measure_performance=measure_performance)

        root = self._require_ws()
        if repo_snapshot.snapshot(root / "src") != self.source_digest:
            return {"passed": False, "reason": "source_changed"}
        req_copies = self.verifier.get("required_source_copies", {})
        missing_reason = missing_source_copy(root / "src", root / "dst", req_copies)
        try:
            handle = publish(root / "dst", self.store, **self.target_contract)
        except (OSError, ValueError, RuntimeError) as exc:
            return {"passed": False, "reason": str(exc)[:2400]}
        if missing_reason:
            copy_ops = [{"file": f"dst://{d}", "copy_from": f"src://{s}"} for d, s in req_copies.items()]
            return {
                "passed": False,
                "reason": missing_reason,
                "hint": "Copy required upstream files verbatim via repo.edit: " + json.dumps({"edits": copy_ops}),
                "artifact": handle,
                "candidate_sha256": handle["tree_sha256"],
            }

        driver_contract = dict(self.numerical_cfg.get("driver_contract") or self.target_contract)
        baseline_subdir = self.numerical_cfg.get("copy_src_baseline_to")
        try:
            with tempfile.TemporaryDirectory(prefix="num_eval_") as td:
                eval_root = Path(td) / "eval"
                shutil.copytree(root / "dst", eval_root, symlinks=False)
                if isinstance(baseline_subdir, str) and baseline_subdir.strip():
                    bdir = eval_root / baseline_subdir.strip().lstrip("/")
                    if bdir.exists():
                        shutil.rmtree(bdir)
                    shutil.copytree(root / "src", bdir, symlinks=False)
                if isinstance(locked_driver, Mapping):
                    for rel_path, content in locked_driver.items():
                        rel_norm = str(rel_path).lstrip("/")
                        target_p = (eval_root / rel_norm).resolve()
                        if not target_p.is_relative_to(eval_root.resolve()):
                            raise ValueError(f"locked_driver path escapes eval root: {rel_path}")
                        target_p.parent.mkdir(parents=True, exist_ok=True)
                        if isinstance(content, str):
                            target_p.write_text(content, encoding="utf-8")
                        else:
                            target_p.write_bytes(bytes(content))
                if driver_contract["language"] in ("python", "javascript", "ruby"):
                    candidate = transform_script.prepare(eval_root, driver_contract)
                else:
                    candidate = transform_cli.build_native(eval_root, driver_contract)

                per_case_raw: list[dict[str, Any]] = []
                per_case_scored: list[dict[str, Any]] = []
                durations: list[float] = []
                for idx, case in enumerate(cases):
                    actual, elapsed = transform_cli.observe(case, candidate, seconds=self.case_timeout_s)
                    durations.append(round(float(elapsed), 5))
                    out_txt = base64.b64decode(actual.get("stdout", "")).decode("utf-8", errors="replace")
                    err_txt = base64.b64decode(actual.get("stderr", "")).decode("utf-8", errors="replace")
                    if int(actual.get("exit", 1)) != 0:
                        return {
                            "passed": False,
                            "reason": "nonzero_exit",
                            "case_index": idx,
                            "exit": int(actual.get("exit", 1)),
                            "stderr": err_txt[-1200:],
                            "stdout": out_txt[-600:],
                            "artifact": handle,
                            "candidate_sha256": handle["tree_sha256"],
                        }
                    m = _extract_numeric_metrics_from_grade({"stdout": out_txt})
                    if m is None:
                        return {
                            "passed": False,
                            "reason": "missing_numeric_metrics",
                            "case_index": idx,
                            "stdout": out_txt[-600:],
                            "stderr": err_txt[-600:],
                            "artifact": handle,
                            "candidate_sha256": handle["tree_sha256"],
                        }
                    cs = compute_numerical_opt_reward(
                        m,
                        mode=self.numerical_mode,
                        target_tol=self.target_tol,
                        baseline_iters=self.baseline_iters,
                        baseline_ulp=self.baseline_ulp,
                        min_speedup=self.min_speedup,
                    )
                    per_case_raw.append(m)
                    per_case_scored.append(cs)
        except (OSError, ValueError, RuntimeError) as exc:
            return {
                "passed": False,
                "reason": str(exc)[:2400],
                "artifact": handle,
                "candidate_sha256": handle["tree_sha256"],
            }

        agg_metrics = self._aggregate_case_metrics(per_case_raw, per_case_scored)
        agg_scored = compute_numerical_opt_reward(
            agg_metrics,
            mode=self.numerical_mode,
            target_tol=self.target_tol,
            baseline_iters=self.baseline_iters,
            baseline_ulp=self.baseline_ulp,
            min_speedup=self.min_speedup,
        )
        return {
            "passed": bool(agg_scored["passed"]),
            "reason": str(agg_scored.get("reason") or ("ok" if agg_scored["passed"] else "numerical_tol_failed")),
            "verified_cases": len(cases),
            "numeric_metrics": agg_metrics,
            "run_seconds": durations,
            "artifact": handle,
            "candidate_sha256": handle["tree_sha256"],
        }

    def _apply_numerical_scoring(self, result: dict[str, Any], *, is_public: bool) -> dict[str, Any]:
        if result.get("reason") == "source_changed" or (result.get("code_passed") and not result.get("passed")):
            return result
        num_metrics = _extract_numeric_metrics_from_grade(result)
        if num_metrics is None:
            # If the underlying CLI passed with exact expected stdout, respect binary pass + speedup if present
            perf = result.get("performance") or {}
            if result.get("passed") and isinstance(perf, Mapping) and perf.get("speedup"):
                num_metrics = {"accuracy_passed": True, "speedup": float(perf["speedup"])}
            else:
                return result

        scored = compute_numerical_opt_reward(
            num_metrics,
            mode=self.numerical_mode,
            target_tol=self.target_tol,
            baseline_iters=self.baseline_iters,
            baseline_ulp=self.baseline_ulp,
            min_speedup=self.min_speedup,
        )
        out = {
            **result,
            "passed": bool(scored["passed"]),
            "score": float(scored["score"]),
            "numeric_metrics": {
                k: v
                for k, v in num_metrics.items()
                if k not in ("residual_curve", "error_grid", "spectrum")
            },
            "numeric_reward": scored,
        }
        if not scored["passed"] and scored.get("reason") == "speedup_gate_failed":
            out["reason"] = "speedup_gate_failed"
        if is_public and not scored["passed"]:
            gap_parts: list[str] = []
            for err_k in ("rel_residual", "l2_err", "kkt_gap", "max_abs_err", "error"):
                if num_metrics.get(err_k) is not None:
                    try:
                        ev = float(num_metrics[err_k])
                        if not math.isfinite(ev) or ev > self.target_tol:
                            gap_parts.append(f"{err_k}={ev:.3e} > target_tol={self.target_tol:.3e}")
                    except (TypeError, ValueError):
                        pass
            if num_metrics.get("max_ulp") is not None:
                ulp_tol_raw = num_metrics.get("max_ulp_tol")
                if ulp_tol_raw is not None:
                    ulp_label = "max_ulp_tol"
                    ulp_thresh_raw = ulp_tol_raw
                else:
                    ulp_label = "baseline_ulp"
                    ulp_thresh_raw = self.baseline_ulp
                if ulp_thresh_raw is not None:
                    try:
                        uv = float(num_metrics["max_ulp"])
                        ut = float(ulp_thresh_raw)
                        if not math.isfinite(uv) or uv > ut:
                            gap_parts.append(f"max_ulp={uv:.2f} > {ulp_label}={ut:.2f}")
                    except (TypeError, ValueError):
                        pass
            if num_metrics.get("speedup") is not None:
                try:
                    sp = float(num_metrics["speedup"])
                    if sp < self.min_speedup:
                        gap_parts.append(f"speedup={sp:.2f}x < min_speedup={self.min_speedup:.2f}x")
                except (TypeError, ValueError):
                    pass
            elif float(self.min_speedup) > 1.0:
                gap_parts.append(f"speedup=missing < min_speedup={self.min_speedup:.2f}x")
            if num_metrics.get("accuracy_passed") is False:
                gap_parts.append("accuracy_passed=False")
            sign_note = ""
            if num_metrics.get("l2_err") is not None:
                try:
                    l2v = float(num_metrics["l2_err"])
                    if 1.95 <= l2v <= 2.05:
                        sign_note = (
                            " Note: l2_err ≈ 2.0 often indicates an inverted sign on the gradient or vector."
                        )
                except (TypeError, ValueError):
                    pass
            if gap_parts:
                out["numeric_gap_hint"] = (
                    "Public numerical target not yet met ("
                    + "; ".join(gap_parts)
                    + "). Diagnose the numerical bottleneck and refine your solver before re-testing."
                    + sign_note
                )
        # On public test turns, render visual-residual diagnostic plot as an `ImageChunk` observation!
        if is_public and self.artifact_dir is not None:
            safe_prefix = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(self.file_prefix)).strip("_") or "num"
            png_path = Path(self.artifact_dir) / f"obs_num_{safe_prefix}_t{self.turn}.png"
            rendered = render_numerical_diagnostic_png(
                num_metrics,
                png_path,
                title=f"{self.numerical_mode} (t={self.turn}, score={scored['score']:.3f})",
            )
            if rendered is not None:
                rel_or_abs = _to_repo_rel_or_abs(rendered)
                out["diagnostic_image_path"] = rel_or_abs
                self._last_diag_image = rel_or_abs
        return out

    def _tool_run_test(self, args: Any) -> dict[str, Any]:
        self._last_diag_image = None
        res = super()._tool_run_test(args)
        if not res.get("ok"):
            return res
        scored = self._apply_numerical_scoring(res, is_public=True)
        if isinstance(getattr(self, "_last_test", None), dict):
            self._last_test["passed"] = bool(scored.get("passed"))
        return scored

    def _run_final_verification(self, assistant_text: str) -> dict[str, Any]:
        res = super()._run_final_verification(assistant_text)
        return self._apply_numerical_scoring(res, is_public=False)

    def step(
        self,
        assistant_text: str,
        *,
        thinking: str | None = None,
        truncated: bool = False,
        loop_detected: bool = False,
    ):
        self._last_diag_image = None
        step_res = super().step(assistant_text, thinking=thinking, truncated=truncated, loop_detected=loop_detected)
        # Upgrade tool observation message to multimodal (`image_path` + `text`) when a diagnostic plot was rendered!
        diag_path = self._last_diag_image or (step_res.tool_result or {}).get("diagnostic_image_path")
        if diag_path and step_res.observation_message is not None and isinstance(step_res.observation_message.get("content"), str):
            text_content = step_res.observation_message["content"]
            multimodal_content = [
                {"type": "image_path", "path": str(diag_path)},
                {"type": "text", "text": text_content},
            ]
            step_res.observation_message["content"] = multimodal_content
            if self.messages and self.messages[-1].get("role") == self.obs_role:
                self.messages[-1]["content"] = multimodal_content
        return step_res


__all__ = [
    "KIND",
    "NUMERICAL_OPT_MODES",
    "NumericalOptLoopEnv",
    "compute_numerical_opt_reward",
    "render_numerical_diagnostic_png",
]
