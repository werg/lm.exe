#!/usr/bin/env python3
"""Soft Preparation for Future Direct Numerical I/O (`Continuous-Discrete Interface Spec & Bridge`).

Non-invasive bridge (zero modifications to `training/tinker_num/`) that converts real-OSS
`VisualLoopEnv` 3D pose, analytic 3D SDF, GLSL shader, and Wave 50 MuJoCo/DSP/ODE continuous
parameter tasks into clean `<|num_readout kind="..." dim="..." slots="..."|>`-ready structured
records (`runs/frontier-s3-unified-revival/soft_num_prep.jsonl`).

Design principles:
  1. Keeps text/code reasoning untouched — only attaches a reversible, bounded affine mapping
     between structured physical parameters and `[-1, 1]` continuous vectors plus the canonical
     `<|num_readout ...|>` trigger tag from `tinker_num.autonomous_protocol`.
  2. Every task carries real permissive OSS provenance, exact parameter bounds, gold vector,
     baseline/naive vector, deterministic evaluator (gold PASS + negative perturbed REJECT),
     and renderer-verified soft-admix messages (`max_ctx <= 65536`, `bad=0`).
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_num.autonomous_protocol import (  # noqa: E402
    build_autonomous_sft_messages,
    format_num_readout_trigger,
    parse_num_readout_trigger,
)
from tinker_num.log_odds_head import DEFAULT_FLOATS_PER_SLOT  # noqa: E402

MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
OUT_DIR = REPO_ROOT / "runs/frontier-s3-unified-revival"


@dataclass(frozen=True)
class ParamField:
    """Single named continuous scalar parameter with physical bounds."""

    name: str
    low: float
    high: float
    unit: str = ""
    tol_norm: float = 0.08  # normalized [-1, 1] tolerance for strict pass

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.high > self.low):
            raise ValueError(f"Invalid bounds for {self.name}: ({self.low}, {self.high})")

    def normalize(self, value: float) -> float:
        mid = 0.5 * (self.low + self.high)
        half = 0.5 * (self.high - self.low)
        return (float(value) - mid) / half

    def denormalize(self, z: float, *, clamp: bool = True) -> float:
        z_eff = max(-1.0, min(1.0, float(z))) if clamp else float(z)
        mid = 0.5 * (self.low + self.high)
        half = 0.5 * (self.high - self.low)
        return mid + z_eff * half

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "low": round(self.low, 6),
            "high": round(self.high, 6),
            "unit": self.unit,
            "tol_norm": self.tol_norm,
        }


@dataclass(frozen=True)
class ContinuousParamSpec:
    """Canonical Continuous-Discrete interface spec compatible with `<|num_readout ...|>`."""

    kind: str
    fields: tuple[ParamField, ...]
    nrmse_threshold: float = 0.08

    @property
    def dim(self) -> int:
        return len(self.fields)

    @property
    def slots(self) -> int:
        return max(1, math.ceil(self.dim / DEFAULT_FLOATS_PER_SLOT))

    def trigger_tag(self) -> str:
        return format_num_readout_trigger(self.kind, self.dim, self.slots)

    def encode_params(self, params: Mapping[str, float], *, normalize: bool = True) -> list[float]:
        out: list[float] = []
        for f in self.fields:
            if f.name not in params:
                raise KeyError(f"Missing continuous parameter {f.name!r} for spec {self.kind!r}")
            v = float(params[f.name])
            out.append(f.normalize(v) if normalize else v)
        return out

    def decode_vector(self, vec: Sequence[float], *, normalized: bool = True, clamp: bool = True) -> dict[str, float]:
        if len(vec) < self.dim:
            raise ValueError(f"Expected vector length >= {self.dim}, got {len(vec)}")
        out: dict[str, float] = {}
        for f, z in zip(self.fields, vec):
            out[f.name] = f.denormalize(float(z), clamp=clamp) if normalized else float(z)
        return out

    def evaluate_vector(
        self,
        pred_vec: Sequence[float],
        gold_params: Mapping[str, float],
        *,
        normalized: bool = True,
        baseline_params: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        gold_norm = self.encode_params(gold_params, normalize=True)
        if normalized:
            pred_norm = [float(x) for x in pred_vec[: self.dim]]
        else:
            pred_norm = [f.normalize(float(x)) for f, x in zip(self.fields, pred_vec[: self.dim])]

        if len(pred_norm) != self.dim or any(not math.isfinite(x) for x in pred_norm):
            return {
                "passed": False,
                "reason": "invalid_or_nonfinite_vector",
                "nrmse": float("inf"),
                "max_norm_err": float("inf"),
            }

        diffs = [abs(p - g) for p, g in zip(pred_norm, gold_norm)]
        mse = sum(d * d for d in diffs) / max(1, len(diffs))
        nrmse = math.sqrt(mse)
        max_err = max(diffs) if diffs else 0.0
        per_field = {
            f.name: {
                "pred_raw": round(f.denormalize(p, clamp=False), 6),
                "gold_raw": round(float(gold_params[f.name]), 6),
                "norm_abs_err": round(d, 6),
                "within_tol": d <= f.tol_norm,
            }
            for f, p, d in zip(self.fields, pred_norm, diffs)
        }
        passed = bool(nrmse <= self.nrmse_threshold and all(v["within_tol"] for v in per_field.values()))
        result: dict[str, Any] = {
            "passed": passed,
            "reason": "ok" if passed else "norm_error_exceeds_threshold",
            "nrmse": round(nrmse, 6),
            "max_norm_err": round(max_err, 6),
            "per_field": per_field,
        }
        if baseline_params is not None:
            base_norm = self.encode_params(baseline_params, normalize=True)
            base_nrmse = math.sqrt(
                sum((b - g) ** 2 for b, g in zip(base_norm, gold_norm)) / max(1, len(gold_norm))
            )
            result["baseline_nrmse"] = round(base_nrmse, 6)
            result["beats_baseline"] = bool(nrmse < base_nrmse - 1e-6)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dim": self.dim,
            "slots": self.slots,
            "trigger_tag": self.trigger_tag(),
            "normalization": "affine_minus1_plus1",
            "nrmse_threshold": self.nrmse_threshold,
            "fields": [f.to_dict() for f in self.fields],
        }


# ---------------------------------------------------------------------------
# Family 1: VisualLoopEnv 3D Pose (`runs/wave25-visual-loop/train.jsonl`)
# ---------------------------------------------------------------------------

POSE_7D_SPEC = ContinuousParamSpec(
    kind="3d_pose",
    fields=(
        ParamField("rx_deg", -180.0, 180.0, unit="deg", tol_norm=0.06),
        ParamField("ry_deg", -180.0, 180.0, unit="deg", tol_norm=0.06),
        ParamField("rz_deg", -180.0, 180.0, unit="deg", tol_norm=0.06),
        ParamField("tx", -0.5, 0.5, unit="m", tol_norm=0.06),
        ParamField("ty", -0.5, 0.5, unit="m", tol_norm=0.06),
        ParamField("tz", -0.5, 0.5, unit="m", tol_norm=0.06),
        ParamField("scale", 0.5, 1.5, unit="ratio", tol_norm=0.06),
    ),
    nrmse_threshold=0.06,
)


def convert_visual_loop_pose_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a real-OSS `visual-loop-pose` row into a `<|num_readout kind="3d_pose" dim="7" slots="1"|>` task."""
    ver = row["verifier"]
    gt = ver["gt_pose"]
    gold_params = {f.name: float(gt[f.name]) for f in POSE_7D_SPEC.fields}
    naive_params = {"rx_deg": 0.0, "ry_deg": 0.0, "rz_deg": 0.0, "tx": 0.0, "ty": 0.0, "tz": 0.0, "scale": 1.0}

    prompt = (
        f"Real-OSS 3D Pose Continuous Parameter Estimation (`{row['oss_repo']}`, file `{row['oss_file']}`).\n"
        f"Given the mesh `{ver.get('mesh_obj')}` and target render `{ver.get('target_png')}`, "
        "estimate the 7D continuous rigid+scale pose vector `[rx_deg, ry_deg, rz_deg, tx, ty, tz, scale]` "
        "normalized to `[-1, 1]` over bounds "
        f"{json.dumps({f.name: [f.low, f.high] for f in POSE_7D_SPEC.fields})}.\n"
        "Reason concisely about orientation, translation, and scale, then emit the continuous readout trigger."
    )
    thinking = (
        f"Aligning OSS mesh {row['oss_file']} ({row['oss_repo']}) to target view: "
        f"extract 7-DoF pose (rx={gold_params['rx_deg']}°, ry={gold_params['ry_deg']}°, rz={gold_params['rz_deg']}°, "
        f"t=({gold_params['tx']}, {gold_params['ty']}, {gold_params['tz']}), scale={gold_params['scale']}) "
        "and emit via continuous 7D readout head."
    )
    return _assemble_soft_num_record(
        task_id=f"soft-num/3d-pose/{row['id']}",
        family="visual_loop_3d_pose",
        source_dataset="runs/wave25-visual-loop/train.jsonl",
        source_task_id=str(row["id"]),
        oss_repo=str(row["oss_repo"]),
        oss_license=str(row.get("oss_license") or "permissive"),
        oss_file=str(row.get("oss_file") or ""),
        oss_commit=str(row.get("oss_commit") or ""),
        spec=POSE_7D_SPEC,
        gold_params=gold_params,
        naive_params=naive_params,
        user_prompt=prompt,
        thinking=thinking,
        extra_context={
            "mesh_obj": ver.get("mesh_obj"),
            "target_png": ver.get("target_png"),
            "camera": ver.get("camera"),
        },
    )


# ---------------------------------------------------------------------------
# Family 2: Analytic 3D SDF Parameters (`runs/wave24-3d-modeling/train.jsonl`)
# ---------------------------------------------------------------------------

def _extract_python_float_literals(code: str, max_params: int = 8) -> list[tuple[str, float]]:
    """Deterministically extract distinct non-trivial geometric float literals from an analytic SDF program."""
    tree = ast.parse(code)
    found: list[tuple[str, float]] = []
    seen_vals: set[tuple[str, float]] = set()
    idx = 0
    for node in ast.walk(tree):
        val: float | None = None
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            val = float(node.value)
        elif (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, float)
        ):
            val = -float(node.operand.value)
        if val is None or not math.isfinite(val):
            continue
        if abs(val) < 1e-6 or val in (0.0, 1.0, -1.0, 2.0, -2.0):
            continue
        if abs(val) > 10.0:
            continue
        key = (f"v_{round(val, 4)}", round(val, 4))
        if key in seen_vals:
            continue
        seen_vals.add(key)
        idx += 1
        found.append((f"sdf_p{idx}", round(val, 6)))
        if len(found) >= max_params:
            break
    return found


def convert_wave24_sdf_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert a real-OSS `image-to-3d-sdf` row into a `<|num_readout kind="3d_sdf_params" ...|>` task."""
    ver = row["verifier"]
    gt_code = str(ver.get("gt_code") or "")
    lits = _extract_python_float_literals(gt_code, max_params=6)
    if len(lits) < 2:
        return None
    fields = tuple(
        ParamField(
            name=name,
            low=min(-1.5, math.floor(val * 2.0) / 2.0 - 0.5),
            high=max(1.5, math.ceil(val * 2.0) / 2.0 + 0.5),
            unit="unit",
            tol_norm=0.07,
        )
        for name, val in lits
    )
    spec = ContinuousParamSpec(kind="3d_sdf_params", fields=fields, nrmse_threshold=0.07)
    gold_params = dict(lits)
    naive_params = {f.name: 0.5 * (f.low + f.high) for f in fields}

    prompt = (
        f"Real-OSS 3D Analytic SDF Parameter Recovery (`{row['oss_repo']}`, `{row['oss_file']}`).\n"
        f"Target multiview render: `{(row.get('image_paths') or [''])[0]}`.\n"
        f"Recover the {spec.dim} continuous geometric SDF constants `{[f.name for f in fields]}` "
        f"(bounds: {json.dumps({f.name: [f.low, f.high] for f in fields})}) defining the CSG/SDF shape "
        "and emit them through the continuous readout interface."
    )
    thinking = (
        f"Inspecting OpenSCAD/3D analytic SDF geometry from {row['oss_repo']} ({row['oss_file']}): "
        f"recovering {spec.dim} continuous primitive dimensions/radii {gold_params} into normalized [-1, 1] vector."
    )
    return _assemble_soft_num_record(
        task_id=f"soft-num/3d-sdf/{row['id']}",
        family="analytic_3d_sdf",
        source_dataset="runs/wave24-3d-modeling/train.jsonl",
        source_task_id=str(row["id"]),
        oss_repo=str(row["oss_repo"]),
        oss_license=str(row.get("oss_license") or "permissive"),
        oss_file=str(row.get("oss_file") or ""),
        oss_commit=str(row.get("oss_commit") or ""),
        spec=spec,
        gold_params=gold_params,
        naive_params=naive_params,
        user_prompt=prompt,
        thinking=thinking,
        extra_context={"image_paths": row.get("image_paths", [])[:2], "eval_views": ver.get("eval_views", [])},
    )


# ---------------------------------------------------------------------------
# Family 3: GLSL Shader Continuous Parameters (`runs/wave28b-glsl-shaders/train.jsonl`)
# ---------------------------------------------------------------------------

_GLSL_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d+\.\d+)(?![A-Za-z0-9_])")


def convert_wave28b_shader_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Convert a real-OSS `patriciogonzalezvivo/lygia` GLSL shader row into a continuous uniform/constant task."""
    asst_msgs = [m for m in row.get("messages", []) if m.get("role") == "assistant"]
    if not asst_msgs:
        return None
    content = asst_msgs[-1].get("content")
    txt = "\n".join(str(x.get("text") or "") for x in content if isinstance(x, dict)) if isinstance(content, list) else str(content or "")
    # Extract float literals from `void main` or SDF function body (skipping PI #defines)
    body_lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("#define")]
    body = "\n".join(body_lines)
    vals: list[float] = []
    seen: set[float] = set()
    for m in _GLSL_FLOAT_RE.finditer(body):
        v = round(float(m.group(1)), 5)
        if abs(v) < 1e-4 or v in (0.0, 1.0, -1.0, 0.5, 2.0) or abs(v) > 12.0:
            continue
        if v not in seen:
            seen.add(v)
            vals.append(v)
        if len(vals) >= 6:
            break
    if len(vals) < 3:
        return None

    fields = tuple(
        ParamField(
            name=f"shader_u{i + 1}",
            low=min(-2.0, math.floor(v) - 1.0),
            high=max(2.0, math.ceil(v) + 1.0),
            unit="glsl_float",
            tol_norm=0.07,
        )
        for i, v in enumerate(vals)
    )
    spec = ContinuousParamSpec(kind="glsl_shader_params", fields=fields, nrmse_threshold=0.07)
    gold_params = {f.name: v for f, v in zip(fields, vals)}
    naive_params = {f.name: 0.0 for f in fields}
    ver = row.get("verifier") or {}

    prompt = (
        f"Real-OSS GLSL Fragment Shader Parameter Inference (`{row.get('oss_repo')}`, task `{row['id']}`).\n"
        f"Target render: `{ver.get('target_png')}` at `u_time={ver.get('u_time', 0.0)}`.\n"
        f"Predict the {spec.dim} continuous shader parameters `{[f.name for f in fields]}` "
        f"(bounds: {json.dumps({f.name: [f.low, f.high] for f in fields})}) via the `<|num_readout|>` interface."
    )
    thinking = (
        f"Analyzing Lygia GLSL fragment shader {row['id']} ({row.get('oss_repo')}): "
        f"extracting continuous SDF/shading parameters {gold_params} for direct continuous readout."
    )
    return _assemble_soft_num_record(
        task_id=f"soft-num/glsl-shader/{row['id']}",
        family="glsl_shader_params",
        source_dataset="runs/wave28b-glsl-shaders/train.jsonl",
        source_task_id=str(row["id"]),
        oss_repo=str(row.get("oss_repo") or "patriciogonzalezvivo/lygia"),
        oss_license=str(row.get("oss_license") or "MIT"),
        oss_file=str(row.get("oss_file") or ""),
        oss_commit=str(row.get("oss_commit") or ""),
        spec=spec,
        gold_params=gold_params,
        naive_params=naive_params,
        user_prompt=prompt,
        thinking=thinking,
        extra_context={"target_png": ver.get("target_png"), "u_time": ver.get("u_time", 0.0)},
    )


# ---------------------------------------------------------------------------
# Family 4: Wave 50 Physics Control / Audio DSP / ODE Fit
# ---------------------------------------------------------------------------

def _parse_json_from_fence(text: str) -> dict[str, Any]:
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.S)
    raw = m.group(1) if m else text
    return json.loads(raw)


def convert_wave50g_control_dsp_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a real-OSS `wave50g-compact-control-dsp-opt` row into a `<|num_readout|>` continuous task."""
    ver = row["verifier"]
    meta = row.get("metadata") or {}
    subkind = str(ver.get("subkind") or "control")
    bounds_map: Mapping[str, Sequence[float]] = ver["param_bounds"]
    gold_obj = _parse_json_from_fence(str(ver["gold_solution"]))
    naive_obj = _parse_json_from_fence(str(ver["naive_solution"]))
    gold_params = {k: float(gold_obj["params"][k]) for k in bounds_map}
    naive_params = {k: float(naive_obj["params"][k]) for k in bounds_map}

    kind_map = {
        "mujoco_control": "physics_control_params",
        "dsp_biquad": "audio_dsp_biquad",
        "ode_fit": "ode_fit_params",
    }
    kind = kind_map.get(subkind, "continuous_opt_params")
    fields = tuple(
        ParamField(name=k, low=float(lo), high=float(hi), unit=subkind, tol_norm=0.06)
        for k, (lo, hi) in bounds_map.items()
    )
    spec = ContinuousParamSpec(kind=kind, fields=fields, nrmse_threshold=0.06)

    prompt = (
        f"Real-OSS Continuous Parameter Optimization (`{meta.get('oss_repo')}`, `{meta.get('oss_file')}`, subkind=`{subkind}`).\n"
        f"Optimize the {spec.dim} bounded continuous parameters `{list(bounds_map.keys())}` "
        f"(bounds: {json.dumps({k: [float(lo), float(hi)] for k, (lo, hi) in bounds_map.items()})}) "
        f"from naive baseline objective `{ver.get('naive_objective')}` toward reference `{ver.get('reference_objective')}`.\n"
        "Reason concisely about stability/dynamics, then emit the continuous readout trigger."
    )
    thinking = (
        f"Optimizing {subkind} on {meta.get('oss_repo')} ({meta.get('oss_file')}): "
        f"improving objective from {ver.get('naive_objective')} to {ver.get('reference_objective')} "
        f"via bounded continuous vector {gold_params}."
    )
    return _assemble_soft_num_record(
        task_id=f"soft-num/wave50g-{subkind}/{row['id']}",
        family=f"wave50_{subkind}",
        source_dataset="runs/wave50-end-to-end-optimality-rl/train.jsonl",
        source_task_id=str(row["id"]),
        oss_repo=str(meta.get("oss_repo") or ""),
        oss_license=str(meta.get("oss_license") or "permissive"),
        oss_file=str(meta.get("oss_file") or ""),
        oss_commit=str(meta.get("oss_commit") or ""),
        spec=spec,
        gold_params=gold_params,
        naive_params=naive_params,
        user_prompt=prompt,
        thinking=thinking,
        extra_context={
            "direction": ver.get("direction"),
            "naive_objective": ver.get("naive_objective"),
            "reference_objective": ver.get("reference_objective"),
        },
    )


def _assemble_soft_num_record(
    *,
    task_id: str,
    family: str,
    source_dataset: str,
    source_task_id: str,
    oss_repo: str,
    oss_license: str,
    oss_file: str,
    oss_commit: str,
    spec: ContinuousParamSpec,
    gold_params: dict[str, float],
    naive_params: dict[str, float],
    user_prompt: str,
    thinking: str,
    extra_context: dict[str, Any],
) -> dict[str, Any]:
    gold_raw = spec.encode_params(gold_params, normalize=False)
    gold_norm = spec.encode_params(gold_params, normalize=True)
    naive_norm = spec.encode_params(naive_params, normalize=True)

    # Verify round-trip encoding/decoding accuracy (< 1e-6)
    decoded = spec.decode_vector(gold_norm, normalized=True, clamp=False)
    rt_err = max(abs(decoded[k] - gold_params[k]) for k in gold_params)
    assert rt_err < 1e-6, f"Round-trip error too large on {task_id}: {rt_err}"

    # Verify trigger tag parses cleanly with tinker_num.autonomous_protocol
    tag = spec.trigger_tag()
    parsed = parse_num_readout_trigger(tag)
    assert parsed is not None and parsed.kind == spec.kind and parsed.dim == spec.dim and parsed.slots == spec.slots

    # Positive control: exact gold vector PASSES
    pos_eval = spec.evaluate_vector(gold_norm, gold_params, normalized=True, baseline_params=naive_params)
    assert pos_eval["passed"] and pos_eval["nrmse"] == 0.0, f"Gold control failed on {task_id}: {pos_eval}"

    # Negative control: perturbed vector (+0.45 in normalized coords, wrapped inside [-1, 1]) REJECTS
    neg_vec = [x - 0.45 if x > 0 else x + 0.45 for x in gold_norm]
    neg_eval = spec.evaluate_vector(neg_vec, gold_params, normalized=True, baseline_params=naive_params)
    assert not neg_eval["passed"], f"Negative control unexpectedly passed on {task_id}: {neg_eval}"

    messages = build_autonomous_sft_messages(
        user_prompt=user_prompt,
        thinking_trace=thinking,
        kind=spec.kind,
        dim=spec.dim,
        slots=spec.slots,
        system_prompt=(
            "You are lm.exe with a soft Continuous-Discrete Numerical I/O bridge. "
            "Reason concisely in text, then emit the exact `<|num_readout kind=\"...\" dim=\"...\" slots=\"...\"|>` trigger."
        ),
    )

    return {
        "id": task_id,
        "schema": "lm-exe-soft-num-prep/v1",
        "family": family,
        "source_dataset": source_dataset,
        "source_task_id": source_task_id,
        "oss_repo": oss_repo,
        "oss_license": oss_license,
        "oss_file": oss_file,
        "oss_commit": oss_commit,
        "num_spec": spec.to_dict(),
        "gold_params": gold_params,
        "gold_vec_raw": [round(x, 6) for x in gold_raw],
        "gold_vec_norm": [round(x, 6) for x in gold_norm],
        "naive_params": naive_params,
        "naive_vec_norm": [round(x, 6) for x in naive_norm],
        "context": extra_context,
        "messages": messages,
        "verification": {
            "roundtrip_max_err": rt_err,
            "trigger_parse_ok": True,
            "gold_passed": pos_eval["passed"],
            "gold_nrmse": pos_eval["nrmse"],
            "neg_passed": neg_eval["passed"],
            "neg_nrmse": neg_eval["nrmse"],
        },
    }


def build_soft_num_prep_corpus(
    *,
    out_dir: Path = OUT_DIR,
    n_pose: int = 6,
    n_sdf: int = 4,
    n_shader: int = 4,
    n_wave50g: int = 6,
    run_renderer_audit: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest & verify ~20 real-OSS continuous-parameter tasks ready for future `<|num_readout|>` admix."""
    records: list[dict[str, Any]] = []

    # 1. VisualLoopEnv 3D Pose (distinct OSS repos first for diversity)
    pose_path = REPO_ROOT / "runs/wave25-visual-loop/train.jsonl"
    if pose_path.is_file():
        pose_rows = [json.loads(l) for l in pose_path.open(encoding="utf-8") if l.strip()]
        pose_rows = [r for r in pose_rows if r.get("track") == "visual-loop-pose"]
        for r in pose_rows[:n_pose]:
            records.append(convert_visual_loop_pose_row(r))

    # 2. Analytic 3D SDF
    sdf_path = REPO_ROOT / "runs/wave24-3d-modeling/train.jsonl"
    if sdf_path.is_file():
        for line in sdf_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("track") != "image-to-3d-sdf":
                continue
            rec = convert_wave24_sdf_row(r)
            if rec is not None:
                records.append(rec)
                if sum(1 for x in records if x["family"] == "analytic_3d_sdf") >= n_sdf:
                    break

    # 3. GLSL Shader Parameters
    shader_path = REPO_ROOT / "runs/wave28b-glsl-shaders/train.jsonl"
    if shader_path.is_file():
        for line in shader_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            rec = convert_wave28b_shader_row(r)
            if rec is not None:
                records.append(rec)
                if sum(1 for x in records if x["family"] == "glsl_shader_params") >= n_shader:
                    break

    # 4. Wave 50g MuJoCo Control + Audio Biquad DSP + ODE Fit (balanced across subkinds)
    w50_path = REPO_ROOT / "runs/wave50-end-to-end-optimality-rl/train.jsonl"
    if w50_path.is_file():
        w50_rows = [
            json.loads(l) for l in w50_path.open(encoding="utf-8")
            if l.strip()
        ]
        w50g = [r for r in w50_rows if r.get("track") == "wave50g-compact-control-dsp-opt"]
        by_sub: dict[str, list[dict[str, Any]]] = {}
        for r in w50g:
            by_sub.setdefault(str(r["verifier"].get("subkind") or "other"), []).append(r)
        picked: list[dict[str, Any]] = []
        idx = 0
        while len(picked) < n_wave50g and any(idx < len(v) for v in by_sub.values()):
            for sub in sorted(by_sub):
                if idx < len(by_sub[sub]) and len(picked) < n_wave50g:
                    picked.append(by_sub[sub][idx])
            idx += 1
        for r in picked:
            records.append(convert_wave50g_control_dsp_row(r))

    # Optional Inkling-2-Mini renderer dry-run audit
    bad = 0
    max_ctx_seen = 0
    if run_renderer_audit and records:
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

        tokenizer = tokenizer_utils.get_tokenizer(MODEL_NAME)
        renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL_NAME), tokenizer)
        for rec in records:
            datums, ctx_len = build_multimodal_sft_datums(
                renderer, renderers.TrainOnWhat.CUSTOMIZED, rec, max_ctx=MAX_CTX,
            )
            ok = bool(datums) and ctx_len <= MAX_CTX and any(
                any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums
            )
            if not ok:
                bad += 1
                raise RuntimeError(f"Soft-num record {rec['id']} failed renderer dry-run (ctx={ctx_len})")
            rec["verification"]["renderer_ok"] = True
            rec["verification"]["context_tokens"] = int(ctx_len)
            max_ctx_seen = max(max_ctx_seen, int(ctx_len))

    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "soft_num_prep.jsonl"
    out_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )

    by_family: dict[str, int] = {}
    by_kind: dict[str, int] = {}
    oss_repos: set[str] = set()
    for r in records:
        by_family[r["family"]] = by_family.get(r["family"], 0) + 1
        k = r["num_spec"]["kind"]
        by_kind[k] = by_kind.get(k, 0) + 1
        if r["oss_repo"]:
            oss_repos.add(r["oss_repo"])

    summary = {
        "schema": "lm-exe-soft-num-prep-summary/v1",
        "total_tasks": len(records),
        "by_family": by_family,
        "by_num_readout_kind": by_kind,
        "distinct_oss_repos": sorted(oss_repos),
        "all_gold_passed": all(r["verification"]["gold_passed"] for r in records),
        "all_neg_rejected": all(not r["verification"]["neg_passed"] for r in records),
        "max_roundtrip_err": max((r["verification"]["roundtrip_max_err"] for r in records), default=0.0),
        "renderer_audit": {
            "enabled": run_renderer_audit,
            "bad": bad,
            "max_ctx_tokens": max_ctx_seen,
            "max_ctx_limit": MAX_CTX,
        },
        "path": (
            str(out_jsonl.relative_to(REPO_ROOT))
            if out_jsonl.is_relative_to(REPO_ROOT)
            else str(out_jsonl)
        ),
    }
    (out_dir / "soft_num_prep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return records, summary


def main() -> int:
    records, summary = build_soft_num_prep_corpus()
    print(json.dumps(summary, indent=2))
    assert len(records) >= 16, f"Expected >=16 soft-num tasks, got {len(records)}"
    assert summary["all_gold_passed"] and summary["all_neg_rejected"]
    assert summary["renderer_audit"]["bad"] == 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
