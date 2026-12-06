"""Unit tests for `tools/frontier_s3/soft_num_bridge.py`."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_s3.soft_num_bridge import (  # noqa: E402
    POSE_7D_SPEC,
    ContinuousParamSpec,
    ParamField,
    build_soft_num_prep_corpus,
    convert_visual_loop_pose_row,
    convert_wave50g_control_dsp_row,
)
from tinker_num.autonomous_protocol import parse_num_readout_trigger  # noqa: E402


def test_param_field_affine_roundtrip() -> None:
    f = ParamField("ktheta", -20.0, 20.0, unit="gain")
    for raw in (-20.0, -14.2143, 0.0, 7.5, 20.0):
        z = f.normalize(raw)
        assert -1.0 <= z <= 1.0
        assert math.isclose(f.denormalize(z), raw, abs_tol=1e-9)
    # Clamping behavior
    assert f.denormalize(1.8, clamp=True) == 20.0
    assert f.denormalize(-2.3, clamp=True) == -20.0
    assert f.denormalize(1.5, clamp=False) == 30.0


def test_param_field_invalid_bounds_rejected() -> None:
    with pytest.raises(ValueError):
        ParamField("bad", 5.0, 5.0)
    with pytest.raises(ValueError):
        ParamField("bad2", 10.0, -1.0)


def test_continuous_param_spec_trigger_and_eval() -> None:
    spec = ContinuousParamSpec(
        kind="audio_dsp_biquad",
        fields=(
            ParamField("b0", -2.0, 2.0, tol_norm=0.05),
            ParamField("a1", -1.95, 1.95, tol_norm=0.05),
            ParamField("a2", -0.98, 0.98, tol_norm=0.05),
        ),
        nrmse_threshold=0.05,
    )
    tag = spec.trigger_tag()
    trig = parse_num_readout_trigger(tag)
    assert trig is not None
    assert trig.kind == "audio_dsp_biquad"
    assert trig.dim == 3
    assert trig.slots == 1

    gold = {"b0": 0.94, "a1": 1.12, "a2": 0.86}
    base = {"b0": 0.0, "a1": 0.0, "a2": 0.0}
    z_gold = spec.encode_params(gold, normalize=True)

    # Exact gold passes & beats baseline
    res_gold = spec.evaluate_vector(z_gold, gold, normalized=True, baseline_params=base)
    assert res_gold["passed"] is True
    assert res_gold["nrmse"] == 0.0
    assert res_gold["beats_baseline"] is True

    # Small perturbation within tolerance passes
    z_near = [x + 0.01 for x in z_gold]
    res_near = spec.evaluate_vector(z_near, gold, normalized=True)
    assert res_near["passed"] is True

    # Large perturbation fails
    z_bad = [x - 0.35 for x in z_gold]
    res_bad = spec.evaluate_vector(z_bad, gold, normalized=True)
    assert res_bad["passed"] is False

    # Non-finite fails cleanly
    res_nan = spec.evaluate_vector([float("nan"), 0.0, 0.0], gold, normalized=True)
    assert res_nan["passed"] is False


def test_real_oss_pose_and_wave50g_converters() -> None:
    pose_path = REPO_ROOT / "runs/wave25-visual-loop/train.jsonl"
    pose_row = next(
        r for r in (json.loads(l) for l in pose_path.open(encoding="utf-8") if l.strip())
        if r.get("track") == "visual-loop-pose"
    )
    rec_pose = convert_visual_loop_pose_row(pose_row)
    assert rec_pose["num_spec"]["kind"] == "3d_pose"
    assert rec_pose["num_spec"]["dim"] == 7
    assert rec_pose["verification"]["gold_passed"] is True
    assert rec_pose["verification"]["neg_passed"] is False

    w50_path = REPO_ROOT / "runs/wave50-end-to-end-optimality-rl/train.jsonl"
    w50_row = next(
        r for r in (json.loads(l) for l in w50_path.open(encoding="utf-8") if l.strip())
        if r.get("track") == "wave50g-compact-control-dsp-opt"
    )
    rec_w50 = convert_wave50g_control_dsp_row(w50_row)
    assert rec_w50["verification"]["gold_passed"] is True
    assert rec_w50["verification"]["neg_passed"] is False
    assert rec_w50["oss_repo"] != ""


def test_build_soft_num_prep_corpus_fast(tmp_path: Path) -> None:
    records, summary = build_soft_num_prep_corpus(
        out_dir=tmp_path,
        n_pose=6,
        n_sdf=4,
        n_shader=4,
        n_wave50g=6,
        run_renderer_audit=False,
    )
    assert len(records) == 20
    assert summary["all_gold_passed"] is True
    assert summary["all_neg_rejected"] is True
    assert summary["max_roundtrip_err"] < 1e-6
    assert (tmp_path / "soft_num_prep.jsonl").is_file()
    assert len(summary["distinct_oss_repos"]) >= 5
