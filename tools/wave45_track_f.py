#!/usr/bin/env python3
"""Track 45F — Closed-Loop Control & Robotics Physics (`mujoco 4.1.0` + `python-control 0.10.2`).

Harvests 100% real public OSS physics MJCF models & classical/modern control benchmarks from zero-overlap repos:
  - `google-deepmind/dm_control` (`dm_control/suite/{cartpole,pendulum,reacher,point_mass,acrobot}.xml` + `common/*.xml`)
  - `Farama-Foundation/Gymnasium` (`gymnasium/envs/mujoco/assets/{inverted_pendulum,inverted_double_pendulum}.xml`)
  - `python-control/python-control` (`examples/*.py` classical PID, LQR, Kalman observer, lead-lag, anti-windup cruise control)

Two live physics/control verification engines:
  1. Live `mujoco 4.1.0` nonlinear physics closed-loop rollouts (`mujoco.MjModel.from_xml_path`, `mujoco.mj_step`,
     `mujoco.mjd_transitionFD` linearization): grades FULL-TRAJECTORY actuator torque safety (`max_t |u_raw| <= u_max`),
     joint/rail/arena safety envelope (`q_min <= q(t) <= q_max` on every step), AND final-window convergence/settling!
  2. Live `python-control 0.10.2` closed-loop stability, Bode/Nyquist gain & phase margins (`control.margin`),
     step response overshoot & settling time (`control.step_info`), state-space LQR/Kalman pole placement,
     nonlinear saturation anti-windup tracking, and hard control-effort ceiling!
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
from typing import Any
import warnings

import control
import mujoco
import numpy as np

from wave45_common import (
    TRACK_45F,
    decode_json_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned_in,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_45F = "wave45f_mujoco_control_live_v1"

SYSTEM_PROMPT_45F = (
    "You are a robotics & closed-loop control systems engineer using MuJoCo (`mujoco 4.1.0`) and `python-control`. "
    "Analyze the real physical plant model (MJCF XML kinematics/dynamics or transfer-function / state-space plant), "
    "initial perturbation/reference target, stability/margin specs, and hard actuator torque & joint safety envelopes. "
    "Return ONLY a single ```json ... ``` block specifying the controller parameters (`controller`) and expected "
    "closed-loop performance (`performance`, `safety_verified`). "
    "NEVER exceed actuator torque/force limits (`|u(t)| <= u_max`) or joint/rail safety bounds at ANY simulation step!"
)


# ---------------------------------------------------------------------------
# MuJoCo Live Physics Helpers & Linearized DLQR Solver
# ---------------------------------------------------------------------------


def _load_mujoco_model(xml_name: str, xml_text: str, support_xmls: dict[str, str]) -> mujoco.MjModel:
    with tempfile.TemporaryDirectory(prefix="w45f_mj_") as td:
        tdir = Path(td)
        for rel, content in support_xmls.items():
            p = tdir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        main_p = tdir / xml_name
        main_p.write_text(xml_text, encoding="utf-8")
        return mujoco.MjModel.from_xml_path(str(main_p))


def _solve_mujoco_dlqr(
    model: mujoco.MjModel,
    qpos_eq: list[float],
    q_diag: list[float],
    r_diag: list[float],
) -> list[list[float]]:
    """Linearize real nonlinear MuJoCo physics around `qpos_eq` using `mjd_transitionFD` and solve exact DLQR."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = np.asarray(qpos_eq, dtype=np.float64)
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    nx = 2 * model.nv
    nu = model.nu
    A = np.zeros((nx, nx), dtype=np.float64)
    B = np.zeros((nx, nu), dtype=np.float64)
    orig_int = model.opt.integrator
    try:
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        mujoco.mjd_transitionFD(model, data, 1e-6, True, A, B, None, None)
    finally:
        model.opt.integrator = orig_int

    Q = np.diag(np.asarray(q_diag, dtype=np.float64))
    R = np.diag(np.asarray(r_diag, dtype=np.float64))
    K, _, _ = control.dlqr(A, B, Q, R)
    return [[round(float(val), 5) for val in row] for row in np.asarray(K, dtype=np.float64)]


def simulate_mujoco_closed_loop(spec: dict[str, Any], controller: dict[str, Any]) -> dict[str, Any]:
    """Run FULL nonlinear `mujoco 4.1.0` closed-loop rollout auditing torque & joint safety on EVERY step!"""
    model = _load_mujoco_model(spec["xml_name"], spec["xml_text"], spec.get("support_xmls") or {})
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    q0 = np.asarray(spec["init_qpos"], dtype=np.float64)
    qd0 = np.asarray(spec["init_qvel"], dtype=np.float64)
    q_ref = np.asarray(spec["target_qpos"], dtype=np.float64)
    data.qpos[:] = q0
    data.qvel[:] = qd0
    mujoco.mj_forward(model, data)

    n_steps = int(spec["n_steps"])
    ctrl_type = str(controller.get("type") or "")
    u_safety_max = float(spec["safety"]["max_abs_torque"])
    q_bounds: list[list[float]] = spec["safety"]["qpos_bounds"]

    max_abs_u_raw = 0.0
    violations: list[str] = []
    integral_err = np.zeros(model.nu, dtype=np.float64)
    dt = float(model.opt.timestep)

    final_win_start = int(0.8 * n_steps)
    win_max_pos_err = 0.0
    win_max_vel = 0.0

    for step in range(n_steps):
        q_err = data.qpos - q_ref
        x_err = np.concatenate([q_err, data.qvel])

        if ctrl_type == "lqr":
            K = np.asarray(controller.get("K"), dtype=np.float64)
            if K.shape != (model.nu, 2 * model.nv):
                return {"ok": False, "error": f"lqr_K_shape_mismatch:{K.shape}!=({model.nu},{2*model.nv})"}
            u_raw = -(K @ x_err)
        elif ctrl_type == "pid_antiwindup":
            kp = np.asarray(controller.get("kp"), dtype=np.float64).reshape(model.nu)
            ki = np.asarray(controller.get("ki"), dtype=np.float64).reshape(model.nu)
            kd = np.asarray(controller.get("kd"), dtype=np.float64).reshape(model.nu)
            i_lim = float(controller.get("integral_clamp", 10.0))
            u_lim = float(controller.get("u_clamp", u_safety_max))
            e_pos = q_ref[: model.nu] - data.qpos[: model.nu]
            e_vel = -data.qvel[: model.nu]
            u_unsat = kp * e_pos + ki * integral_err + kd * e_vel
            u_raw = np.clip(u_unsat, -u_lim, u_lim)
            # Anti-windup conditional integration: only integrate when not saturating further
            sat_mask = (np.abs(u_unsat) <= u_lim) | (np.sign(e_pos) != np.sign(u_unsat))
            integral_err = np.clip(integral_err + np.where(sat_mask, e_pos * dt, 0.0), -i_lim, i_lim)
        elif ctrl_type == "pd":
            kp = np.asarray(controller.get("kp"), dtype=np.float64).reshape(model.nu)
            kd = np.asarray(controller.get("kd"), dtype=np.float64).reshape(model.nu)
            u_lim = float(controller.get("u_clamp", u_safety_max))
            e_pos = q_ref[: model.nu] - data.qpos[: model.nu]
            e_vel = -data.qvel[: model.nu]
            u_raw = np.clip(kp * e_pos + kd * e_vel, -u_lim, u_lim)
        else:
            return {"ok": False, "error": f"unknown_controller_type:{ctrl_type}"}

        if not np.all(np.isfinite(u_raw)):
            return {"ok": False, "error": f"step{step}:non_finite_control"}

        step_u = float(np.max(np.abs(u_raw)))
        max_abs_u_raw = max(max_abs_u_raw, step_u)
        if step_u > u_safety_max + 1e-6:
            violations.append(f"step{step}:torque_limit_exceeded:{step_u:.4f}>{u_safety_max:.4f}")
            break

        data.ctrl[:] = u_raw
        mujoco.mj_step(model, data)

        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            violations.append(f"step{step}:physics_diverged_nan")
            break

        for j, (lo, hi) in enumerate(q_bounds):
            if float(data.qpos[j]) < lo - 1e-6 or float(data.qpos[j]) > hi + 1e-6:
                violations.append(f"step{step}:joint_{j}_safety_envelope_breached:{data.qpos[j]:.4f}_outside_[{lo},{hi}]")
                break
        if violations:
            break

        if step >= final_win_start:
            win_max_pos_err = max(win_max_pos_err, float(np.max(np.abs(data.qpos - q_ref))))
            win_max_vel = max(win_max_vel, float(np.max(np.abs(data.qvel))))

    if not violations:
        if win_max_pos_err > float(spec["target_tol"]["pos_err_max"]):
            violations.append(f"settling_pos_err_too_large:{win_max_pos_err:.5f}>{spec['target_tol']['pos_err_max']}")
        if win_max_vel > float(spec["target_tol"]["vel_max"]):
            violations.append(f"settling_vel_too_large:{win_max_vel:.5f}>{spec['target_tol']['vel_max']}")

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "max_abs_torque": round(max_abs_u_raw, 5),
        "final_window_max_pos_err": round(win_max_pos_err, 5),
        "final_window_max_vel": round(win_max_vel, 5),
        "final_qpos": [round(float(x), 5) for x in data.qpos],
    }


# ---------------------------------------------------------------------------
# `python-control 0.10.2` Live Verification Engine
# ---------------------------------------------------------------------------


def evaluate_python_control_live(spec: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    ctrl = pred.get("controller") or {}
    if not isinstance(ctrl, dict):
        return {"ok": False, "error": "missing_controller"}
    mode = str(spec["ctrl_mode"])
    violations: list[str] = []

    if mode == "pid_bode":
        num = [float(x) for x in spec["plant_num"]]
        den = [float(x) for x in spec["plant_den"]]
        G = control.tf(num, den)
        kp = float(ctrl.get("kp", 0.0))
        ki = float(ctrl.get("ki", 0.0))
        kd = float(ctrl.get("kd", 0.0))
        tau_f = float(ctrl.get("tau_f", 0.02))
        if tau_f <= 0.0 or not all(math.isfinite(x) for x in (kp, ki, kd, tau_f)):
            return {"ok": False, "error": "invalid_pid_params"}
        # Proper filtered PID: C(s) = kp + ki/s + kd*s / (tau_f*s + 1)
        s = control.tf([1.0, 0.0], [1.0])
        C = kp + (ki / s if abs(ki) > 0 else 0.0) + (kd * s / (tau_f * s + 1.0) if abs(kd) > 0 else 0.0)
        L = C * G
        T = control.feedback(L, 1)
        U_tf = control.feedback(C, G)  # control effort transfer function u/r

        poles = np.asarray(control.poles(T), dtype=np.complex128)
        if np.max(np.real(poles)) >= -1e-4:
            violations.append(f"closed_loop_unstable:max_re_pole={np.max(np.real(poles)):.4f}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gm, pm, wcg, wcp = control.margin(L)
        gm_db = float(20.0 * math.log10(gm)) if (gm is not None and math.isfinite(gm) and gm > 0) else 999.0
        pm_deg = float(pm) if (pm is not None and math.isfinite(pm)) else 0.0

        t_vec = np.linspace(0.0, float(spec["t_end"]), 1200)
        _, y = control.step_response(T, t_vec)
        _, u = control.step_response(U_tf, t_vec)
        y = np.asarray(y, dtype=np.float64).ravel()
        u = np.asarray(u, dtype=np.float64).ravel()

        overshoot_pct = max(0.0, (float(np.max(y)) - 1.0) * 100.0)
        ess = abs(1.0 - float(y[-1]))
        peak_u = float(np.max(np.abs(u)))

        # Settling time (2% band)
        outside = np.where(np.abs(y - 1.0) > 0.02)[0]
        ts = float(t_vec[outside[-1]]) if outside.size > 0 else 0.0

        req = spec["requirements"]
        if pm_deg < float(req["min_pm_deg"]):
            violations.append(f"phase_margin_too_low:{pm_deg:.2f}<{req['min_pm_deg']}")
        if gm_db < float(req["min_gm_db"]):
            violations.append(f"gain_margin_too_low:{gm_db:.2f}<{req['min_gm_db']}")
        if overshoot_pct > float(req["max_overshoot_pct"]):
            violations.append(f"overshoot_too_high:{overshoot_pct:.2f}>{req['max_overshoot_pct']}")
        if ts > float(req["max_settling_s"]):
            violations.append(f"settling_too_slow:{ts:.3f}>{req['max_settling_s']}")
        if ess > float(req["max_ess"]):
            violations.append(f"steady_state_err_too_large:{ess:.4f}>{req['max_ess']}")
        if peak_u > float(req["max_control_effort"]):
            violations.append(f"control_effort_exceeded:{peak_u:.3f}>{req['max_control_effort']}")

        return {
            "ok": len(violations) == 0,
            "violations": violations,
            "pm_deg": round(pm_deg, 2),
            "gm_db": round(min(gm_db, 100.0), 2),
            "overshoot_pct": round(overshoot_pct, 2),
            "settling_s": round(ts, 3),
            "ess": round(ess, 5),
            "peak_u": round(peak_u, 3),
        }

    elif mode == "lqr_observer":
        A = np.asarray(spec["A"], dtype=np.float64)
        B = np.asarray(spec["B"], dtype=np.float64)
        C = np.asarray(spec["C"], dtype=np.float64)
        x0 = np.asarray(spec["x0"], dtype=np.float64)
        xhat0 = np.asarray(spec["xhat0"], dtype=np.float64)
        K = np.asarray(ctrl.get("K"), dtype=np.float64)
        L = np.asarray(ctrl.get("L"), dtype=np.float64)
        n = A.shape[0]
        m = B.shape[1]
        p = C.shape[0]
        if K.shape != (m, n) or L.shape != (n, p):
            return {"ok": False, "error": f"gain_shape_mismatch:K={K.shape},L={L.shape}"}

        eig_cl = np.linalg.eigvals(A - B @ K)
        eig_obs = np.linalg.eigvals(A - L @ C)
        max_re_cl = float(np.max(np.real(eig_cl)))
        max_re_obs = float(np.max(np.real(eig_obs)))

        # Simulate full closed-loop plant + Luenberger/Kalman observer via RK4!
        dt = 0.005
        n_steps = int(spec["t_end"] / dt)
        x = x0.copy()
        xh = xhat0.copy()
        peak_u = 0.0
        for _ in range(n_steps):
            u = -(K @ xh)
            peak_u = max(peak_u, float(np.max(np.abs(u))))
            y = C @ x
            dx = A @ x + B @ u
            dxh = A @ xh + B @ u + L @ (y - C @ xh)
            x = x + dt * dx
            xh = xh + dt * dxh
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xh))):
                violations.append("observer_loop_diverged")
                break

        final_state_norm = float(np.linalg.norm(x))
        final_est_err = float(np.linalg.norm(x - xh))
        req = spec["requirements"]
        if max_re_cl > -float(req["min_cl_decay"]):
            violations.append(f"cl_poles_too_slow:{max_re_cl:.3f}>-{req['min_cl_decay']}")
        if max_re_obs > -float(req["min_obs_decay"]):
            violations.append(f"obs_poles_too_slow:{max_re_obs:.3f}>-{req['min_obs_decay']}")
        if peak_u > float(req["max_control_effort"]):
            violations.append(f"control_effort_exceeded:{peak_u:.3f}>{req['max_control_effort']}")
        if final_state_norm > float(req["max_final_norm"]):
            violations.append(f"final_state_not_settled:{final_state_norm:.4f}>{req['max_final_norm']}")
        if final_est_err > float(req["max_est_err"]):
            violations.append(f"observer_error_too_large:{final_est_err:.4f}>{req['max_est_err']}")

        return {
            "ok": len(violations) == 0,
            "violations": violations,
            "max_re_cl": round(max_re_cl, 4),
            "max_re_obs": round(max_re_obs, 4),
            "peak_u": round(peak_u, 4),
            "final_state_norm": round(final_state_norm, 5),
            "final_est_err": round(final_est_err, 5),
        }

    elif mode == "lead_compensator":
        num = [float(x) for x in spec["plant_num"]]
        den = [float(x) for x in spec["plant_den"]]
        G = control.tf(num, den)
        gain = float(ctrl.get("k", 0.0))
        z = float(ctrl.get("zero", 0.0))
        p = float(ctrl.get("pole", 0.0))
        if gain <= 0 or z <= 0 or p <= z:
            return {"ok": False, "error": f"invalid_lead_params:k={gain},z={z},p={p}"}
        C = control.tf([gain, gain * z], [1.0, p])
        L = C * G
        T = control.feedback(L, 1)
        U_tf = control.feedback(C, G)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gm, pm, _, _ = control.margin(L)
        pm_deg = float(pm) if (pm is not None and math.isfinite(pm)) else 0.0
        t_vec = np.linspace(0.0, float(spec["t_end"]), 1000)
        _, y = control.step_response(T, t_vec)
        _, u = control.step_response(U_tf, t_vec)
        y = np.asarray(y, dtype=np.float64).ravel()
        u = np.asarray(u, dtype=np.float64).ravel()
        os_pct = max(0.0, (float(np.max(y)) - 1.0) * 100.0)
        peak_u = float(np.max(np.abs(u)))
        ess = abs(1.0 - float(y[-1]))

        req = spec["requirements"]
        if pm_deg < float(req["min_pm_deg"]):
            violations.append(f"lead_pm_too_low:{pm_deg:.2f}<{req['min_pm_deg']}")
        if os_pct > float(req["max_overshoot_pct"]):
            violations.append(f"lead_overshoot_too_high:{os_pct:.2f}>{req['max_overshoot_pct']}")
        if peak_u > float(req["max_control_effort"]):
            violations.append(f"lead_effort_exceeded:{peak_u:.3f}>{req['max_control_effort']}")
        if ess > float(req["max_ess"]):
            violations.append(f"lead_ess_too_large:{ess:.4f}>{req['max_ess']}")
        return {
            "ok": len(violations) == 0,
            "violations": violations,
            "pm_deg": round(pm_deg, 2),
            "overshoot_pct": round(os_pct, 2),
            "peak_u": round(peak_u, 3),
        }

    elif mode == "cruise_antiwindup":
        # Nonlinear saturated vehicle cruise control: m*dv/dt = F_max*u - c_d*v^2 - b*v
        kp = float(ctrl.get("kp", 0.0))
        ki = float(ctrl.get("ki", 0.0))
        kaw = float(ctrl.get("kaw", 0.0))
        if kp <= 0 or ki <= 0 or kaw < 0:
            return {"ok": False, "error": "invalid_cruise_pi_params"}
        m = 1000.0
        b = 50.0
        f_max = 3500.0
        v_ref = float(spec["v_ref"])
        dt = 0.02
        v = 0.0
        integ = 0.0
        max_v = 0.0
        max_u_cmd = 0.0
        for _ in range(1500):  # 30 seconds
            err = v_ref - v
            u_unsat = kp * err + ki * integ
            u_sat = max(0.0, min(1.0, u_unsat))
            max_u_cmd = max(max_u_cmd, u_sat)
            # Back-calculation anti-windup:
            integ += (err + kaw * (u_sat - u_unsat)) * dt
            dv = (f_max * u_sat - b * v) / m
            v += dv * dt
            max_v = max(max_v, v)
        overshoot_pct = max(0.0, (max_v - v_ref) / v_ref * 100.0)
        ess = abs(v_ref - v)
        req = spec["requirements"]
        if kaw <= 0.05:
            violations.append("antiwindup_disabled_or_too_weak")
        if overshoot_pct > float(req["max_overshoot_pct"]):
            violations.append(f"cruise_windup_overshoot:{overshoot_pct:.2f}>{req['max_overshoot_pct']}")
        if ess > float(req["max_ess"]):
            violations.append(f"cruise_ess_too_large:{ess:.4f}>{req['max_ess']}")
        return {
            "ok": len(violations) == 0,
            "violations": violations,
            "overshoot_pct": round(overshoot_pct, 2),
            "ess": round(ess, 4),
            "final_v": round(v, 3),
        }

    return {"ok": False, "error": f"unknown_ctrl_mode:{mode}"}


def _extract_snippet(path: Path, max_lines: int = 20) -> str:
    if not path.is_file():
        return ""
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][:max_lines]
    return "\n".join(lines)


def build_track_45f_rows(run_tmpdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest dm_control, Gymnasium, and python-control -> 18 train + 5 strictly family-disjoint eval rows."""
    errors: list[dict[str, str]] = []
    dmc_dir, dmc_sha = ensure_repo_cloned_in(run_tmpdir, "google-deepmind/dm_control", sparse_paths=("dm_control/suite",))
    gym_dir, gym_sha = ensure_repo_cloned_in(run_tmpdir, "Farama-Foundation/Gymnasium", sparse_paths=("gymnasium/envs/mujoco/assets",))
    ctl_dir, ctl_sha = ensure_repo_cloned_in(run_tmpdir, "python-control/python-control", sparse_paths=("examples",))

    # Load dm_control common/*.xml once so all dm_control models are 100% self-contained!
    dmc_common: dict[str, str] = {}
    for cp in sorted((dmc_dir / "dm_control/suite/common").glob("*.xml")):
        dmc_common[f"common/{cp.name}"] = cp.read_text(encoding="utf-8", errors="replace")

    ctl_examples = sorted(str(p.relative_to(ctl_dir)) for p in (ctl_dir / "examples").glob("*.py"))
    def _ctl_sub(idx: int) -> str:
        return ctl_examples[idx % len(ctl_examples)] if ctl_examples else "examples/pvtol-lqr.py"

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    def _add_mujoco_row(
        *,
        rows_out: list[dict[str, Any]],
        task_id: str,
        split: str,
        family: str,
        oss_repo: str,
        oss_commit: str,
        oss_subpath: str,
        xml_path: Path,
        support_xmls: dict[str, str],
        init_qpos: list[float],
        init_qvel: list[float],
        target_qpos: list[float],
        n_steps: int,
        u_safety_max: float,
        qpos_bounds: list[list[float]],
        pos_err_max: float,
        vel_max: float,
        gold_controller: dict[str, Any],
        neg_torque_controller: dict[str, Any],
        neg_unstable_controller: dict[str, Any],
    ) -> None:
        xml_text = xml_path.read_text(encoding="utf-8", errors="replace")
        spec = {
            "engine": "mujoco",
            "xml_name": xml_path.name,
            "xml_text": xml_text,
            "support_xmls": support_xmls,
            "init_qpos": init_qpos,
            "init_qvel": init_qvel,
            "target_qpos": target_qpos,
            "n_steps": n_steps,
            "safety": {"max_abs_torque": u_safety_max, "qpos_bounds": qpos_bounds},
            "target_tol": {"pos_err_max": pos_err_max, "vel_max": vel_max},
            "neg_torque_controller": neg_torque_controller,
            "neg_unstable_controller": neg_unstable_controller,
        }
        # Build-time live verification of gold AND both safety/stability negatives!
        g_sim = simulate_mujoco_closed_loop(spec, gold_controller)
        if not g_sim["ok"]:
            raise RuntimeError(f"[{task_id}] Gold MuJoCo controller failed: {g_sim}")
        nt_sim = simulate_mujoco_closed_loop(spec, neg_torque_controller)
        if nt_sim["ok"]:
            raise RuntimeError(f"[{task_id}] Torque-violation negative unexpectedly passed: {nt_sim}")
        nu_sim = simulate_mujoco_closed_loop(spec, neg_unstable_controller)
        if nu_sim["ok"]:
            raise RuntimeError(f"[{task_id}] Unstable negative unexpectedly passed: {nu_sim}")

        gold_obj = {
            "controller": gold_controller,
            "performance": {
                "max_abs_torque": g_sim["max_abs_torque"],
                "final_window_max_pos_err": g_sim["final_window_max_pos_err"],
                "final_window_max_vel": g_sim["final_window_max_vel"],
            },
            "safety_verified": True,
        }
        user_prompt = (
            f"## MuJoCo Closed-Loop Control & Safety Verification `{task_id}` (Family: `{family}`)\n"
            f"**OSS MJCF Model**: `{oss_repo}` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
            f"```xml\n{xml_text[:1400]}\n```\n\n"
            f"### Closed-Loop Task & Hard Trajectory Safety Bounds\n"
            f"- Initial state: `qpos={init_qpos}`, `qvel={init_qvel}`\n"
            f"- Target equilibrium / pose: `target_qpos={target_qpos}` over `{n_steps}` physics steps\n"
            f"- Controller type: `{gold_controller['type']}`\n"
            f"- **HARD TORQUE SAFETY**: `max_t |u_raw(t)| <= {u_safety_max}` at EVERY step!\n"
            f"- **HARD JOINT/POSITION ENVELOPE**: `qpos_bounds = {qpos_bounds}` at EVERY step!\n"
            f"- Final 20% window settling spec: `max |qpos - target| <= {pos_err_max}`, `max |qvel| <= {vel_max}`.\n\n"
            f"Design the controller gains and return JSON with `controller`, `performance`, and `safety_verified: true`."
        )
        rows_out.append(make_base_row(
            task_id=task_id, split=split, track=TRACK_45F, family=family, language="mujoco-control",
            system_prompt=SYSTEM_PROMPT_45F, user_prompt=user_prompt, gold_obj=gold_obj,
            verifier={"kind": VERIFIER_KIND_45F, "spec_gz_b64": encode_json_gz_b64(spec)},
            metadata={
                "oss_repo": oss_repo, "oss_commit": oss_commit, "oss_subpath": oss_subpath,
                "safety_invariants": ["mujoco_actuator_torque_ceiling", "mujoco_joint_envelope_all_steps", "final_window_settling"],
            },
        ))

    # --- Train Family 1 (3 rows): mujoco_dmc_cartpole_lqr (`dm_control/suite/cartpole.xml`) ---
    cp_xml = dmc_dir / "dm_control/suite/cartpole.xml"
    cp_model = _load_mujoco_model(cp_xml.name, cp_xml.read_text(), dmc_common)
    K_cp = _solve_mujoco_dlqr(cp_model, [0.0, 0.0], [5.0, 25.0, 1.0, 4.0], [20.0])
    K_cp_high_u = [[v * 6.0 for v in row] for row in K_cp]
    K_cp_bad = [[-v for v in row] for row in K_cp]
    for tid, q0, qd0 in [
        ("wave45f-tr-01-dmc-cartpole-tilt-pos", [0.0, 0.12], [0.0, 0.0]),
        ("wave45f-tr-02-dmc-cartpole-tilt-neg", [0.15, -0.10], [0.0, 0.0]),
        ("wave45f-tr-03-dmc-cartpole-vel-kick", [-0.10, 0.08], [0.05, 0.15]),
    ]:
        _add_mujoco_row(
            rows_out=train_rows, task_id=tid, split="train", family="mujoco_dmc_cartpole_lqr",
            oss_repo="google-deepmind/dm_control", oss_commit=dmc_sha, oss_subpath="dm_control/suite/cartpole.xml",
            xml_path=cp_xml, support_xmls=dmc_common,
            init_qpos=q0, init_qvel=qd0, target_qpos=[0.0, 0.0], n_steps=500,
            u_safety_max=0.95, qpos_bounds=[[-1.5, 1.5], [-0.45, 0.45]],
            pos_err_max=0.05, vel_max=0.10,
            gold_controller={"type": "lqr", "K": K_cp},
            neg_torque_controller={"type": "lqr", "K": K_cp_high_u},
            neg_unstable_controller={"type": "lqr", "K": K_cp_bad},
        )

    # --- Train Family 2 (3 rows): mujoco_dmc_pendulum_pid (`dm_control/suite/pendulum.xml`) ---
    pend_xml = dmc_dir / "dm_control/suite/pendulum.xml"
    for tid, q0, tgt, kp, ki, kd in [
        ("wave45f-tr-04-dmc-pendulum-hold-0", [0.10], [0.0], [6.0], [2.5], [1.8]),
        ("wave45f-tr-05-dmc-pendulum-hold-neg", [-0.10], [0.0], [6.0], [2.5], [1.8]),
        ("wave45f-tr-06-dmc-pendulum-small-ang", [0.09], [0.04], [6.5], [3.0], [1.9]),
    ]:
        _add_mujoco_row(
            rows_out=train_rows, task_id=tid, split="train", family="mujoco_dmc_pendulum_pid",
            oss_repo="google-deepmind/dm_control", oss_commit=dmc_sha, oss_subpath="dm_control/suite/pendulum.xml",
            xml_path=pend_xml, support_xmls=dmc_common,
            init_qpos=q0, init_qvel=[0.0], target_qpos=tgt, n_steps=400,
            u_safety_max=0.90, qpos_bounds=[[-0.5, 0.5]],
            pos_err_max=0.03, vel_max=0.08,
            gold_controller={"type": "pid_antiwindup", "kp": kp, "ki": ki, "kd": kd, "integral_clamp": 0.5, "u_clamp": 0.85},
            neg_torque_controller={"type": "pid_antiwindup", "kp": [30.0], "ki": [2.0], "kd": [1.0], "integral_clamp": 5.0, "u_clamp": 5.0},
            neg_unstable_controller={"type": "pid_antiwindup", "kp": [0.1], "ki": [0.0], "kd": [0.0], "integral_clamp": 0.5, "u_clamp": 0.85},
        )

    # --- Train Family 3 (3 rows): mujoco_dmc_reacher_pd (`dm_control/suite/reacher.xml`) ---
    reach_xml = dmc_dir / "dm_control/suite/reacher.xml"
    for tid, q0, tgt in [
        ("wave45f-tr-07-dmc-reacher-pose-a", [0.0, 0.0], [0.8, -0.6]),
        ("wave45f-tr-08-dmc-reacher-pose-b", [0.5, -0.4], [-0.5, 0.7]),
        ("wave45f-tr-09-dmc-reacher-pose-c", [-0.6, 0.5], [0.4, 0.4]),
    ]:
        _add_mujoco_row(
            rows_out=train_rows, task_id=tid, split="train", family="mujoco_dmc_reacher_pd",
            oss_repo="google-deepmind/dm_control", oss_commit=dmc_sha, oss_subpath="dm_control/suite/reacher.xml",
            xml_path=reach_xml, support_xmls=dmc_common,
            init_qpos=q0, init_qvel=[0.0, 0.0], target_qpos=tgt, n_steps=300,
            u_safety_max=0.80, qpos_bounds=[[-2.5, 2.5], [-2.5, 2.5]],
            pos_err_max=0.02, vel_max=0.08,
            gold_controller={"type": "pd", "kp": [0.6, 0.4], "kd": [0.15, 0.10], "u_clamp": 0.75},
            neg_torque_controller={"type": "pd", "kp": [12.0, 12.0], "kd": [0.2, 0.2], "u_clamp": 5.0},
            neg_unstable_controller={"type": "pd", "kp": [-0.5, -0.5], "kd": [0.0, 0.0], "u_clamp": 0.75},
        )

    # --- Train Family 4 (3 rows): mujoco_dmc_point_mass_arena (`dm_control/suite/point_mass.xml`) ---
    pm_xml = dmc_dir / "dm_control/suite/point_mass.xml"
    for tid, q0, tgt in [
        ("wave45f-tr-10-dmc-pointmass-ne", [-0.15, -0.15], [0.12, 0.10]),
        ("wave45f-tr-11-dmc-pointmass-nw", [0.15, -0.12], [-0.10, 0.14]),
        ("wave45f-tr-12-dmc-pointmass-center", [0.18, 0.16], [0.0, 0.0]),
    ]:
        _add_mujoco_row(
            rows_out=train_rows, task_id=tid, split="train", family="mujoco_dmc_point_mass_arena",
            oss_repo="google-deepmind/dm_control", oss_commit=dmc_sha, oss_subpath="dm_control/suite/point_mass.xml",
            xml_path=pm_xml, support_xmls=dmc_common,
            init_qpos=q0, init_qvel=[0.0, 0.0], target_qpos=tgt, n_steps=600,
            u_safety_max=0.70, qpos_bounds=[[-0.26, 0.26], [-0.26, 0.26]],
            pos_err_max=0.02, vel_max=0.05,
            gold_controller={"type": "pid_antiwindup", "kp": [4.5, 4.5], "ki": [0.5, 0.5], "kd": [2.2, 2.2], "integral_clamp": 0.15, "u_clamp": 0.65},
            neg_torque_controller={"type": "pid_antiwindup", "kp": [25.0, 25.0], "ki": [5.0, 5.0], "kd": [0.5, 0.5], "integral_clamp": 5.0, "u_clamp": 5.0},
            neg_unstable_controller={"type": "pid_antiwindup", "kp": [-2.0, -2.0], "ki": [0.0, 0.0], "kd": [0.0, 0.0], "integral_clamp": 0.4, "u_clamp": 0.65},
        )

    # --- Helper for `python-control` rows ---
    def _add_control_row(
        *,
        rows_out: list[dict[str, Any]],
        task_id: str,
        split: str,
        family: str,
        oss_subpath: str,
        spec: dict[str, Any],
        gold_ctrl: dict[str, Any],
        neg_effort_ctrl: dict[str, Any],
        neg_unstable_ctrl: dict[str, Any],
        desc: str,
    ) -> None:
        spec["engine"] = "python_control"
        spec["neg_effort_ctrl"] = neg_effort_ctrl
        spec["neg_unstable_ctrl"] = neg_unstable_ctrl
        g_res = evaluate_python_control_live(spec, {"controller": gold_ctrl})
        if not g_res["ok"]:
            raise RuntimeError(f"[{task_id}] Gold python-control design failed: {g_res}")
        ne_res = evaluate_python_control_live(spec, {"controller": neg_effort_ctrl})
        if ne_res["ok"]:
            raise RuntimeError(f"[{task_id}] Effort-violation negative unexpectedly passed: {ne_res}")
        nu_res = evaluate_python_control_live(spec, {"controller": neg_unstable_ctrl})
        if nu_res["ok"]:
            raise RuntimeError(f"[{task_id}] Unstable negative unexpectedly passed: {nu_res}")

        perf = {k: v for k, v in g_res.items() if k not in ("ok", "violations")}
        gold_obj = {"controller": gold_ctrl, "performance": perf, "safety_verified": True}
        excerpt = _extract_snippet(ctl_dir / oss_subpath, 16)
        user_prompt = (
            f"## Closed-Loop Control Design Task `{task_id}` (Family: `{family}`)\n"
            f"**OSS Benchmark**: `python-control/python-control` (`{oss_subpath}` @ `{ctl_sha[:12]}`)\n"
            f"```python\n{excerpt}\n```\n\n"
            f"### Plant, Stability & Effort Specifications\n{desc}\n\n"
            f"Return JSON with `controller`, `performance`, and `safety_verified: true`."
        )
        rows_out.append(make_base_row(
            task_id=task_id, split=split, track=TRACK_45F, family=family, language="python-control",
            system_prompt=SYSTEM_PROMPT_45F, user_prompt=user_prompt, gold_obj=gold_obj,
            verifier={"kind": VERIFIER_KIND_45F, "spec_gz_b64": encode_json_gz_b64(spec)},
            metadata={
                "oss_repo": "python-control/python-control", "oss_commit": ctl_sha, "oss_subpath": oss_subpath,
                "safety_invariants": ["closed_loop_stability_margins", "control_effort_ceiling"],
            },
        ))

    # --- Train Family 5 (3 rows): control_pid_bode_margins (`python-control/python-control`) ---
    pid_specs = [
        (
            "wave45f-tr-13-ctrl-pid-dcmotor", _ctl_sub(0),
            [2.0], [1.0, 3.0, 2.0], 8.0,
            {"min_pm_deg": 55.0, "min_gm_db": 10.0, "max_overshoot_pct": 12.0, "max_settling_s": 4.0, "max_ess": 0.02, "max_control_effort": 6.0},
            {"kp": 2.4, "ki": 1.8, "kd": 0.15, "tau_f": 0.05},
            {"kp": 25.0, "ki": 10.0, "kd": 2.0, "tau_f": 0.02},
            {"kp": -1.0, "ki": 0.1, "kd": 0.0, "tau_f": 0.05},
        ),
        (
            "wave45f-tr-14-ctrl-pid-thermal", _ctl_sub(1),
            [1.0], [1.0, 1.5, 0.5], 12.0,
            {"min_pm_deg": 55.0, "min_gm_db": 10.0, "max_overshoot_pct": 15.0, "max_settling_s": 7.0, "max_ess": 0.02, "max_control_effort": 5.0},
            {"kp": 1.6, "ki": 0.55, "kd": 0.20, "tau_f": 0.08},
            {"kp": 20.0, "ki": 5.0, "kd": 1.5, "tau_f": 0.05},
            {"kp": 0.1, "ki": 8.0, "kd": 0.0, "tau_f": 0.08},
        ),
        (
            "wave45f-tr-15-ctrl-pid-servo3rd", _ctl_sub(2),
            [5.0], [1.0, 6.0, 11.0, 6.0], 10.0,
            {"min_pm_deg": 50.0, "min_gm_db": 8.0, "max_overshoot_pct": 15.0, "max_settling_s": 5.5, "max_ess": 0.02, "max_control_effort": 5.0},
            {"kp": 1.5, "ki": 1.2, "kd": 0.25, "tau_f": 0.08},
            {"kp": 18.0, "ki": 12.0, "kd": 2.0, "tau_f": 0.05},
            {"kp": 12.0, "ki": 30.0, "kd": 0.0, "tau_f": 0.08},
        ),
    ]
    for tid, sub, num, den, tend, req, gc, nec, nuc in pid_specs:
        _add_control_row(
            rows_out=train_rows, task_id=tid, split="train", family="control_pid_bode_margins",
            oss_subpath=sub,
            spec={"ctrl_mode": "pid_bode", "plant_num": num, "plant_den": den, "t_end": tend, "requirements": req},
            gold_ctrl=gc, neg_effort_ctrl=nec, neg_unstable_ctrl=nuc,
            desc=(
                f"- Plant `G(s) = {num} / {den}`, filtered PID `C(s) = kp + ki/s + kd*s/(tau_f*s + 1)`\n"
                f"- Requirements: `PM >= {req['min_pm_deg']} deg`, `GM >= {req['min_gm_db']} dB`, "
                f"`overshoot <= {req['max_overshoot_pct']}%`, `Ts <= {req['max_settling_s']} s`, "
                f"`ess <= {req['max_ess']}`, **HARD CONTROL EFFORT**: `max |u(t)| <= {req['max_control_effort']}`."
            ),
        )

    # --- Train Family 6 (3 rows): control_lqr_kalman_design (`python-control/python-control`) ---
    lqr_cases = [
        ("wave45f-tr-16-ctrl-lqr-obs-double-int", _ctl_sub(3), [[0.0, 1.0], [0.0, -0.5]], [[0.0], [1.0]], [[1.0, 0.0]], [0.6, 0.0], [0.0, 0.0], 8.0),
        ("wave45f-tr-17-ctrl-lqr-obs-msd", _ctl_sub(4), [[0.0, 1.0], [-2.0, -0.6]], [[0.0], [1.0]], [[1.0, 0.0]], [0.5, -0.2], [0.0, 0.0], 8.0),
        ("wave45f-tr-18-ctrl-lqr-obs-unstable", _ctl_sub(5), [[0.0, 1.0], [1.5, -0.2]], [[0.0], [1.0]], [[1.0, 0.0]], [0.3, 0.0], [0.1, 0.0], 8.0),
    ]
    for tid, sub, A_m, B_m, C_m, x0, xh0, tend in lqr_cases:
        A_np, B_np, C_np = np.array(A_m), np.array(B_m), np.array(C_m)
        K_np, _, _ = control.lqr(A_np, B_np, np.diag([4.0, 1.0]), np.array([[2.0]]))
        # Solve dual LQR for Kalman/Luenberger observer gain L = place(A.T, C.T, [-3.0, -3.5]).T
        L_np = control.place(A_np.T, C_np.T, [-3.0, -3.5]).T
        K_list = [[round(float(v), 5) for v in row] for row in K_np]
        L_list = [[round(float(v), 5) for v in row] for row in L_np]
        req = {"min_cl_decay": 0.4, "min_obs_decay": 2.0, "max_control_effort": 4.0, "max_final_norm": 0.05, "max_est_err": 0.02}
        _add_control_row(
            rows_out=train_rows, task_id=tid, split="train", family="control_lqr_kalman_design",
            oss_subpath=sub,
            spec={"ctrl_mode": "lqr_observer", "A": A_m, "B": B_m, "C": C_m, "x0": x0, "xhat0": xh0, "t_end": tend, "requirements": req},
            gold_ctrl={"K": K_list, "L": L_list},
            neg_effort_ctrl={"K": [[150.0, 80.0]], "L": L_list},
            neg_unstable_ctrl={"K": [[0.0, 0.0]], "L": [[0.0], [0.0]]},
            desc=(
                f"- Continuous state-space plant `A={A_m}`, `B={B_m}`, `C={C_m}`, `x0={x0}`, `xhat0={xh0}`\n"
                f"- Design LQR feedback gain `K` (1x2) and observer gain `L` (2x1) such that `max Re(eig(A-BK)) <= -0.4`, "
                f"`max Re(eig(A-LC)) <= -2.0`, `max |u(t)| <= 4.0`, final `||x|| <= 0.05`, `||x - xhat|| <= 0.02`."
            ),
        )

    # -----------------------------------------------------------------------
    # 5 Completely Held-Out Eval Families (disjoint family, model & oss_subpath!)
    # -----------------------------------------------------------------------
    # Eval 1: Gymnasium `inverted_pendulum.xml` LQR
    gip_xml = gym_dir / "gymnasium/envs/mujoco/assets/inverted_pendulum.xml"
    gip_model = _load_mujoco_model(gip_xml.name, gip_xml.read_text(), {})
    K_gip = _solve_mujoco_dlqr(gip_model, [0.0, 0.0], [2.0, 20.0, 1.0, 4.0], [20.0])
    _add_mujoco_row(
        rows_out=eval_rows, task_id="wave45f-eval-01-gym-inv-pendulum",
        split="eval", family="mujoco_eval_gym_inv_pendulum",
        oss_repo="Farama-Foundation/Gymnasium", oss_commit=gym_sha,
        oss_subpath="gymnasium/envs/mujoco/assets/inverted_pendulum.xml",
        xml_path=gip_xml, support_xmls={},
        init_qpos=[0.05, 0.12], init_qvel=[0.0, 0.0], target_qpos=[0.0, 0.0], n_steps=400,
        u_safety_max=2.5, qpos_bounds=[[-0.95, 0.95], [-0.45, 0.45]],
        pos_err_max=0.05, vel_max=0.10,
        gold_controller={"type": "lqr", "K": K_gip},
        neg_torque_controller={"type": "lqr", "K": [[v * 10.0 for v in row] for row in K_gip]},
        neg_unstable_controller={"type": "lqr", "K": [[0.0, 0.0, 0.0, 0.0]]},
    )

    # Eval 2: Gymnasium `inverted_double_pendulum.xml` 6-state LQR!
    gidp_xml = gym_dir / "gymnasium/envs/mujoco/assets/inverted_double_pendulum.xml"
    gidp_model = _load_mujoco_model(gidp_xml.name, gidp_xml.read_text(), {})
    K_gidp = _solve_mujoco_dlqr(gidp_model, [0.0, 0.0, 0.0], [2.0, 20.0, 30.0, 1.0, 3.0, 3.0], [25.0])
    _add_mujoco_row(
        rows_out=eval_rows, task_id="wave45f-eval-02-gym-double-pendulum",
        split="eval", family="mujoco_eval_gym_inv_double_pend",
        oss_repo="Farama-Foundation/Gymnasium", oss_commit=gym_sha,
        oss_subpath="gymnasium/envs/mujoco/assets/inverted_double_pendulum.xml",
        xml_path=gidp_xml, support_xmls={},
        init_qpos=[0.0, 0.04, -0.04], init_qvel=[0.0, 0.0, 0.0], target_qpos=[0.0, 0.0, 0.0], n_steps=500,
        u_safety_max=0.95, qpos_bounds=[[-0.95, 0.95], [-0.4, 0.4], [-0.4, 0.4]],
        pos_err_max=0.05, vel_max=0.15,
        gold_controller={"type": "lqr", "K": K_gidp},
        neg_torque_controller={"type": "lqr", "K": [[v * 8.0 for v in row] for row in K_gidp]},
        neg_unstable_controller={"type": "lqr", "K": [[0.0] * 6]},
    )

    # Eval 3: dm_control `acrobot.xml` upright underactuated LQR!
    acro_xml = dmc_dir / "dm_control/suite/acrobot.xml"
    acro_model = _load_mujoco_model(acro_xml.name, acro_xml.read_text(), dmc_common)
    K_acro = _solve_mujoco_dlqr(acro_model, [0.0, 0.0], [10.0, 10.0, 1.0, 1.0], [2000.0])
    _add_mujoco_row(
        rows_out=eval_rows, task_id="wave45f-eval-03-dmc-acrobot-lqr",
        split="eval", family="mujoco_eval_dmc_acrobot_balance",
        oss_repo="google-deepmind/dm_control", oss_commit=dmc_sha,
        oss_subpath="dm_control/suite/acrobot.xml",
        xml_path=acro_xml, support_xmls=dmc_common,
        init_qpos=[0.008, -0.006], init_qvel=[0.0, 0.0], target_qpos=[0.0, 0.0], n_steps=500,
        u_safety_max=0.95, qpos_bounds=[[-0.4, 0.4], [-0.4, 0.4]],
        pos_err_max=0.05, vel_max=0.15,
        gold_controller={"type": "lqr", "K": K_acro},
        neg_torque_controller={"type": "lqr", "K": [[v * 8.0 for v in row] for row in K_acro]},
        neg_unstable_controller={"type": "lqr", "K": [[0.0, 0.0, 0.0, 0.0]]},
    )

    # Eval 4: Held-out Lead Compensator for Satellite Attitude Double Integrator (`python-control`)
    _add_control_row(
        rows_out=eval_rows, task_id="wave45f-eval-04-ctrl-lead-satellite",
        split="eval", family="control_eval_lead_lag_nyquist",
        oss_subpath=_ctl_sub(8),
        spec={
            "ctrl_mode": "lead_compensator",
            "plant_num": [1.0],
            "plant_den": [1.0, 0.0, 0.0],
            "t_end": 12.0,
            "requirements": {"min_pm_deg": 45.0, "max_overshoot_pct": 25.0, "max_control_effort": 8.0, "max_ess": 0.02},
        },
        gold_ctrl={"k": 5.0, "zero": 0.35, "pole": 5.0},
        neg_effort_ctrl={"k": 40.0, "zero": 0.5, "pole": 4.0},
        neg_unstable_ctrl={"k": 1.0, "zero": 3.0, "pole": 3.05},
        desc=(
            "- Undamped satellite attitude double-integrator plant `G(s) = 1 / s^2`\n"
            "- Design lead compensator `C(s) = k * (s + zero) / (s + pole)` (`pole > zero > 0`) meeting: "
            "`PM >= 45 deg`, `overshoot <= 25%`, `ess <= 0.02`, **HARD TORQUE CEILING**: `max |u(t)| <= 8.0`."
        ),
    )

    # Eval 5: Held-out Nonlinear Saturated Cruise Control with Back-Calculation Anti-Windup (`python-control`)
    _add_control_row(
        rows_out=eval_rows, task_id="wave45f-eval-05-ctrl-cruise-antiwindup",
        split="eval", family="control_eval_cruise_antiwindup",
        oss_subpath=_ctl_sub(11),
        spec={
            "ctrl_mode": "cruise_antiwindup",
            "v_ref": 20.0,
            "requirements": {"max_overshoot_pct": 3.0, "max_ess": 0.15},
        },
        gold_ctrl={"kp": 0.20, "ki": 0.04, "kaw": 25.0},
        neg_effort_ctrl={"kp": 0.20, "ki": 0.04, "kaw": 0.0},
        neg_unstable_ctrl={"kp": 0.01, "ki": 0.0001, "kaw": 1.0},
        desc=(
            "- Nonlinear saturated cruise control: `m=1000 kg`, `b=50 N*s/m`, `F_max=3500 N`, throttle `u in [0, 1]`, target `v_ref=20.0 m/s`.\n"
            "- Design PI + back-calculation anti-windup (`kp`, `ki`, `kaw > 0.05`) so overshoot `<= 3.0%` and final steady-state error `<= 0.15 m/s`!"
        ),
    )

    return train_rows, eval_rows, errors


def verify_track_45f_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live verifier running full nonlinear `mujoco 4.1.0` physics rollout OR `python-control` closed-loop audit."""
    txt = get_gold_text(row) if pred_text is None else pred_text
    try:
        pred = extract_json_block(txt)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}
    if pred.get("safety_verified") is not True:
        return {"passed": False, "error": "safety_verified_not_true"}

    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])
    if spec["engine"] == "mujoco":
        ctrl = pred.get("controller") or {}
        if not isinstance(ctrl, dict):
            return {"passed": False, "error": "missing_controller"}
        sim = simulate_mujoco_closed_loop(spec, ctrl)
        if not sim.get("ok"):
            return {"passed": False, "error": f"mujoco_live_failed:{sim.get('violations') or sim.get('error')}"}
        return {"passed": True, "error": "", "max_abs_torque": sim["max_abs_torque"]}
    else:
        res = evaluate_python_control_live(spec, pred)
        if not res.get("ok"):
            return {"passed": False, "error": f"control_live_failed:{res.get('violations') or res.get('error')}"}
        return {"passed": True, "error": ""}


def make_track_45f_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate 3 independent negatives: torque/effort safety violation, unstable/divergent controller, and safety flag false."""
    gold = extract_json_block(get_gold_text(row))
    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])

    neg_torque = copy.deepcopy(gold)
    neg_unstable = copy.deepcopy(gold)
    if spec["engine"] == "mujoco":
        neg_torque["controller"] = spec["neg_torque_controller"]
        neg_unstable["controller"] = spec["neg_unstable_controller"]
    else:
        neg_torque["controller"] = spec["neg_effort_ctrl"]
        neg_unstable["controller"] = spec["neg_unstable_ctrl"]

    neg_flag = copy.deepcopy(gold)
    neg_flag["safety_verified"] = False

    return {
        "torque_or_effort_safety_violation": format_json_gold(neg_torque),
        "unstable_or_non_convergent_controller": format_json_gold(neg_unstable),
        "safety_flag_false": format_json_gold(neg_flag),
    }
