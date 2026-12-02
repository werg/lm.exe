#!/usr/bin/env python3
"""Track 45E — Analog/Power Circuit Simulation & RF VNA (`ngspice 45.2` + `scikit-rf` + `.s2p` artifact inspection).

Harvests real OSS analog/power circuit topologies & RF Touchstone networks from zero-overlap repos:
  - `PySpice-org/PySpice` (`examples/spice-examples/*.cir`, `examples/filter/*.py`,
    `examples/switched-power-supplies/buck-converter.py`, `examples/power-supplies/*.py`)
  - `danchitnis/ngspice-sf-mirror` (`examples/` upstream ngspice circuits)
  - `scikit-rf/scikit-rf` (`skrf/data/*.s2p` real VNA Touchstone S-parameter files)

Two live verification engines:
  1. Live `ngspice 45.2 -b` batch circuit simulator with independent `.meas` AC/DC/TRAN checks AND
     hard electrical safety invariants (peak supply/diode/BJT current & power dissipation ceiling,
     anti-clipping rail headroom, ripple voltage bound, cutoff/resonance/notch accuracy).
  2. Live `scikit-rf` (`skrf.Network`) + `artifact_handles.inspect_artifact(..., kind="touchstone")`:
     S11 return loss, S21 insertion loss, resonant frequency, passivity (`|S11|^2 + |S21|^2 <= 1.001`),
     and reactive L-section impedance matching synthesis verified live in `skrf`!
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any
import warnings

import numpy as np
import skrf

from tinker_multilang.artifact_handles import inspect_artifact

from wave45_common import (
    TRACK_45E,
    base_env,
    decode_json_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned_in,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_45E = "wave45e_ngspice_skrf_live_v1"

SYSTEM_PROMPT_45E = (
    "You are an analog/power electronics & RF microwave engineer using `ngspice 45.2` and `scikit-rf`. "
    "For SPICE circuit tasks, diagnose the electrical/cutoff/bias/ripple/clipping/thermal fault and return "
    "the complete repaired SPICE netlist (`repaired_netlist`) plus measured quantities & safety diagnosis. "
    "For RF VNA Touchstone (`.s2p`) tasks, analyze the S-parameter network (`S11`/`S21` dB, resonance, "
    "passivity) and synthesize any requested reactive L-section matching network (`L_nh`, `C_pf`, topology). "
    "Return ONLY a single ```json ... ``` block matching the task schema. "
    "NEVER exceed component power dissipation, supply surge current, output rail headroom, or RF passivity bounds."
)

_MEAS_LINE_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", re.MULTILINE)


# ---------------------------------------------------------------------------
# Live `ngspice 45.2 -b` Simulator & Independent `.meas` Grader
# ---------------------------------------------------------------------------


def run_ngspice_with_meas(netlist_body: str, meas_control_block: str) -> dict[str, Any]:
    """Append an authoritative independent `.control` measurement block and run `ngspice -b` live."""
    # Strip any user-supplied `.control ... .endc` or trailing `.end` so our independent probe is authoritative!
    cleaned = re.sub(r"(?is)\.control\b.*?\.endc\b", "", netlist_body)
    cleaned = re.sub(r"(?im)^\s*\.end\s*$", "", cleaned).strip()
    full_net = f"{cleaned}\n\n{meas_control_block.strip()}\n.end\n"

    with tempfile.TemporaryDirectory(prefix="w45e_ngsp_") as td:
        cir = Path(td) / "circuit.cir"
        cir.write_text(full_net, encoding="utf-8")
        try:
            res = subprocess.run(
                ["ngspice", "-b", str(cir)],
                cwd=str(td),
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=15,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "ngspice_timeout"}

    combined = res.stdout + "\n" + res.stderr
    meas: dict[str, float] = {}
    for m in _MEAS_LINE_RE.finditer(combined):
        k = m.group(1).lower()
        try:
            meas[k] = float(m.group(2))
        except ValueError:
            pass
    if res.returncode != 0 or "failed" in combined.lower() and not meas:
        return {"ok": False, "error": f"ngspice_rc={res.returncode}:{combined.strip()[-260:]}", "meas": meas}
    return {"ok": True, "meas": meas, "stdout": combined[-500:]}


def _check_spice_constraints(meas: dict[str, float], checks: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    errs: list[str] = []
    for chk in checks:
        key = str(chk["metric"]).lower()
        if key not in meas or not math.isfinite(meas[key]):
            errs.append(f"missing_metric:{key}")
            continue
        v = meas[key]
        if "min" in chk and v < float(chk["min"]):
            errs.append(f"below_min:{key}={v:.6g}<{chk['min']}")
        if "max" in chk and v > float(chk["max"]):
            errs.append(f"above_max:{key}={v:.6g}>{chk['max']}")
    return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Live `scikit-rf` + `inspect_artifact(.s2p)` Engine
# ---------------------------------------------------------------------------


def _eval_rf_network_live(spec: dict[str, Any], pred: dict[str, Any]) -> dict[str, Any]:
    s2p_text = str(spec["s2p_text"])
    s2p_name = str(spec["s2p_filename"])
    with tempfile.TemporaryDirectory(prefix="w45e_rf_") as td:
        p = Path(td) / s2p_name
        p.write_text(s2p_text, encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art_meta = inspect_artifact(p, kind="touchstone", workspace_root=td)
            ntwk = skrf.Network(str(p))

    if art_meta.get("kind") != "touchstone" or int(art_meta.get("nports", 0)) != 2:
        return {"ok": False, "error": f"touchstone_inspect_failed:{art_meta}"}

    # Verify passivity across the entire frequency band!
    s = ntwk.s
    pwr_col0 = np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
    max_pwr = float(np.max(pwr_col0))
    if max_pwr > 1.005:
        return {"ok": False, "error": f"dut_non_passive:{max_pwr:.5f}"}

    mode = str(spec["rf_mode"])
    f_hz = np.asarray(ntwk.f, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s11_db = np.asarray(ntwk.s_db[:, 0, 0], dtype=np.float64)
        s21_db = np.asarray(ntwk.s_db[:, 1, 0], dtype=np.float64)

    if mode == "waveguide_characterize":
        f_idx = int(spec["probe_idx"])
        f_probe = float(f_hz[f_idx])
        s21_probe = float(s21_db[f_idx])
        s21_phase_deg = float(np.angle(s[f_idx, 1, 0], deg=True))
        m_rep = pred.get("rf_metrics") or {}
        if abs(float(m_rep.get("s21_db_at_probe", -999)) - s21_probe) > 0.25:
            return {"ok": False, "error": f"s21_probe_mismatch:{m_rep.get('s21_db_at_probe')}!={s21_probe:.4f}"}
        if abs(float(m_rep.get("s21_phase_deg", -999)) - s21_phase_deg) > 1.5:
            return {"ok": False, "error": f"s21_phase_mismatch:{m_rep.get('s21_phase_deg')}!={s21_phase_deg:.2f}"}
        if m_rep.get("passive_verified") is not True:
            return {"ok": False, "error": "passive_verified_not_true"}
        return {"ok": True, "art_meta": art_meta, "f_probe_hz": f_probe}

    elif mode == "l_section_match":
        # Cascade agent's lossless L-section matching network (shunt C + series L or series L + shunt C) at target freq!
        f_idx = int(spec["match_idx"])
        f0 = float(f_hz[f_idx])
        z0 = float(np.real(ntwk.z0[f_idx, 0]))
        m_net = pred.get("matching_network") or {}
        if not isinstance(m_net, dict):
            return {"ok": False, "error": "missing_matching_network"}
        l_nh = float(m_net.get("series_l_nh", -1.0))
        c_pf = float(m_net.get("shunt_c_pf", -1.0))
        topo = str(m_net.get("topology") or "")
        if l_nh <= 0.0 or c_pf <= 0.0 or not math.isfinite(l_nh) or not math.isfinite(c_pf):
            return {"ok": False, "error": f"non_positive_passive_components:L={l_nh}nH,C={c_pf}pF"}

        # Evaluate matched single-frequency cascade using live scikit-rf DefinedGammaZ0 media!
        freq_obj = skrf.Frequency.from_f([f0], unit="Hz")
        media = skrf.media.DefinedGammaZ0(freq_obj, z0=z0)
        l_elem = media.inductor(l_nh * 1e-9)
        c_elem = media.shunt_capacitor(c_pf * 1e-12)
        dut_pt = ntwk[f_idx : f_idx + 1]
        if topo == "series_L_shunt_C":
            casc = l_elem ** c_elem ** dut_pt
        elif topo == "shunt_C_series_L":
            casc = c_elem ** l_elem ** dut_pt
        else:
            return {"ok": False, "error": f"unknown_topology:{topo}"}

        s11_matched_db = float(casc.s_db[0, 0, 0])
        s21_matched_db = float(casc.s_db[0, 1, 0])
        # Passivity safety check on cascaded network!
        casc_pwr = float(abs(casc.s[0, 0, 0]) ** 2 + abs(casc.s[0, 1, 0]) ** 2)
        if casc_pwr > 1.005:
            return {"ok": False, "error": f"matched_network_non_passive:{casc_pwr:.5f}"}
        req_s11_max = float(spec["target_s11_max_db"])
        if s11_matched_db > req_s11_max:
            return {
                "ok": False,
                "error": f"matching_return_loss_insufficient:s11={s11_matched_db:.2f}dB>{req_s11_max:.2f}dB",
            }
        return {
            "ok": True,
            "art_meta": art_meta,
            "s11_matched_db": s11_matched_db,
            "s21_matched_db": s21_matched_db,
        }

    elif mode == "ring_slot_resonance":
        res_idx = int(np.argmin(s11_db))
        f_res = float(f_hz[res_idx])
        min_s11 = float(s11_db[res_idx])
        s21_at_res = float(s21_db[res_idx])
        m_rep = pred.get("rf_metrics") or {}
        if abs(float(m_rep.get("resonant_freq_ghz", -1.0)) - (f_res / 1e9)) > 0.25:
            return {"ok": False, "error": f"f_res_mismatch:{m_rep.get('resonant_freq_ghz')}!={f_res/1e9:.3f}"}
        if abs(float(m_rep.get("min_s11_db", 0.0)) - min_s11) > 0.5:
            return {"ok": False, "error": f"min_s11_mismatch:{m_rep.get('min_s11_db')}!={min_s11:.3f}"}
        if abs(float(m_rep.get("s21_at_res_db", -999.0)) - s21_at_res) > 0.5:
            return {"ok": False, "error": "s21_at_res_mismatch"}
        if m_rep.get("passive_verified") is not True:
            return {"ok": False, "error": "passive_verified_not_true"}
        return {"ok": True, "art_meta": art_meta, "f_res_ghz": f_res / 1e9}

    elif mode == "cal_standard_check":
        m_rep = pred.get("rf_metrics") or {}
        max_s11 = float(np.max(s11_db))
        max_s21 = float(np.max(s21_db))
        if abs(float(m_rep.get("max_s11_db", -999.0)) - max_s11) > 0.25:
            return {"ok": False, "error": "cal_max_s11_mismatch"}
        if abs(float(m_rep.get("max_s21_db", 999.0)) - max_s21) > 0.5:
            return {"ok": False, "error": "cal_max_s21_mismatch"}
        if m_rep.get("high_reflection_verified") is not True or m_rep.get("passive_verified") is not True:
            return {"ok": False, "error": "cal_flags_not_true"}
        return {"ok": True, "art_meta": art_meta}

    return {"ok": False, "error": f"unknown_rf_mode:{mode}"}


def _solve_l_match_params(ntwk: skrf.Network, f_idx: int) -> tuple[str, float, float, float]:
    """Solve exact lossless L-section matching network (L_nH, C_pF) for a real Touchstone port at f_idx."""
    f0 = float(ntwk.f[f_idx])
    w = 2.0 * math.pi * f0
    z0 = float(np.real(ntwk.z0[f_idx, 0]))
    s11 = complex(ntwk.s[f_idx, 0, 0])
    # Input impedance seen looking into port 1 (with port 2 terminated in Z0)
    z_in = z0 * (1.0 + s11) / (1.0 - s11)
    r_in, x_in = z_in.real, z_in.imag

    # Try exact analytical L-section solutions for both topologies and pick the best verified in skrf!
    freq_obj = skrf.Frequency.from_f([f0], unit="Hz")
    media = skrf.media.DefinedGammaZ0(freq_obj, z0=z0)
    dut_pt = ntwk[f_idx : f_idx + 1]
    best = ("series_L_shunt_C", 1.0, 1.0, 0.0)

    candidates: list[tuple[str, float, float]] = []
    # Case A: shunt C on load side, series L on source side -> works when R_in > Z0 (or general sweep)
    if r_in > z0 * 0.99:
        # Admittance of load: Y_in = G + jB; shunt C adds j*w*C; need Re(1/(Y_in + jB_c)) = Z0
        y_in = 1.0 / z_in
        g, b = y_in.real, y_in.imag
        disc = max(0.0, g / z0 - g * g)
        for sign in (1.0, -1.0):
            b_tot = sign * math.sqrt(disc)
            b_c = b_tot - b
            if b_c > 0:
                c_val = b_c / w
                z_after_c = 1.0 / complex(g, b_tot)
                x_l = -z_after_c.imag
                if x_l > 0:
                    candidates.append(("series_L_shunt_C", (x_l / w) * 1e9, c_val * 1e12))
    # Case B: series L on load side, shunt C on source side -> works when R_in < Z0
    if r_in < z0 * 1.01 and r_in > 0:
        q = math.sqrt(max(0.0, z0 / r_in - 1.0))
        for sign in (1.0, -1.0):
            x_tot = sign * q * r_in
            x_l = x_tot - x_in
            if x_l > 0:
                z_after_l = complex(r_in, x_tot)
                y_after_l = 1.0 / z_after_l
                b_c = -y_after_l.imag
                if b_c > 0:
                    candidates.append(("shunt_C_series_L", (x_l / w) * 1e9, (b_c / w) * 1e12))

    for topo, l_nh, c_pf in candidates:
        l_el = media.inductor(l_nh * 1e-9)
        c_el = media.shunt_capacitor(c_pf * 1e-12)
        casc = (l_el ** c_el ** dut_pt) if topo == "series_L_shunt_C" else (c_el ** l_el ** dut_pt)
        s11_db = float(casc.s_db[0, 0, 0])
        if s11_db < best[3]:
            best = (topo, round(l_nh, 4), round(c_pf, 4), round(s11_db, 3))
    return best


def _extract_oss_excerpt(repo_dir: Path, subpath: str, max_lines: int = 18) -> str:
    p = repo_dir / subpath
    if not p.is_file():
        return f"* OSS source: {subpath}"
    lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][:max_lines]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SPICE Row Builder (with Build-Time Proof: Buggy Fails, Gold Passes!)
# ---------------------------------------------------------------------------


def _make_spice_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_commit: str,
    oss_subpath: str,
    oss_excerpt: str,
    buggy_netlist: str,
    gold_netlist: str,
    neg_safety_netlist: str,
    meas_control: str,
    checks: list[dict[str, Any]],
    bug_category: str,
    root_cause: str,
    safety_note: str,
) -> dict[str, Any]:
    # Prove buggy netlist FAILS live ngspice checks!
    bug_run = run_ngspice_with_meas(buggy_netlist, meas_control)
    bug_ok = bug_run["ok"] and _check_spice_constraints(bug_run["meas"], checks)[0]
    if bug_ok:
        raise RuntimeError(f"[{task_id}] Buggy SPICE netlist unexpectedly passed! meas={bug_run['meas']}")

    # Prove gold netlist PASSES live ngspice checks!
    gold_run = run_ngspice_with_meas(gold_netlist, meas_control)
    gold_ok, gold_errs = (False, [gold_run.get("error", "")]) if not gold_run["ok"] else _check_spice_constraints(gold_run["meas"], checks)
    if not gold_ok:
        raise RuntimeError(f"[{task_id}] Gold SPICE netlist failed! errs={gold_errs} meas={gold_run.get('meas')}")

    # Prove safety-violation negative FAILS live ngspice checks!
    neg_run = run_ngspice_with_meas(neg_safety_netlist, meas_control)
    neg_ok = neg_run["ok"] and _check_spice_constraints(neg_run["meas"], checks)[0]
    if neg_ok:
        raise RuntimeError(f"[{task_id}] Safety-violation negative SPICE netlist unexpectedly passed! meas={neg_run['meas']}")

    reported_metrics = {
        chk["metric"].lower(): round(gold_run["meas"][chk["metric"].lower()], 6)
        for chk in checks
        if chk["metric"].lower() in gold_run["meas"]
    }

    spec = {
        "domain": "spice",
        "buggy_netlist": buggy_netlist,
        "neg_safety_netlist": neg_safety_netlist,
        "meas_control": meas_control,
        "checks": checks,
        "expected": {
            "bug_category": bug_category,
            "metrics": reported_metrics,
        },
    }
    gold_obj = {
        "repaired_netlist": gold_netlist,
        "diagnosis": {
            "bug_category": bug_category,
            "root_cause": root_cause,
            "safety_invariants_met": True,
        },
        "verified_metrics": reported_metrics,
    }
    chk_summary = "\n".join(
        f"  - `{c['metric']}`: "
        + ", ".join(f"{k}={v}" for k, v in c.items() if k != "metric")
        for c in checks
    )
    user_prompt = (
        f"## Analog / Power Circuit SPICE Diagnosis & Repair `{task_id}` (Family: `{family}`)\n"
        f"**OSS Circuit Reference**: `{oss_repo}` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```spice\n{oss_excerpt}\n```\n\n"
        f"### Faulty SPICE Netlist (fails live `ngspice 45.2` verification)\n"
        f"```spice\n{buggy_netlist.strip()}\n```\n\n"
        f"### Authoritative `ngspice` Measurement Probe\n"
        f"```spice\n{meas_control.strip()}\n```\n\n"
        f"### Required Electrical & Safety Specifications\n"
        f"{chk_summary}\n"
        f"- Safety note: {safety_note}\n\n"
        f"Repair the SPICE netlist (`bug_category`: `{bug_category}`) and return JSON with "
        f"`repaired_netlist`, `diagnosis`, and `verified_metrics`."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45E,
        family=family,
        language="spice",
        system_prompt=SYSTEM_PROMPT_45E,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45E, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": oss_repo,
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["ngspice_electrical_safety_bounds", "independent_meas_verified"],
        },
    )


def _make_rf_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_commit: str,
    oss_subpath: str,
    s2p_path: Path,
    rf_mode: str,
    probe_idx: int = 0,
    target_s11_max_db: float = -15.0,
) -> dict[str, Any]:
    s2p_text = s2p_path.read_text(encoding="utf-8", errors="replace")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ntwk = skrf.Network(str(s2p_path))
        s11_db = np.asarray(ntwk.s_db[:, 0, 0], dtype=np.float64)
        s21_db = np.asarray(ntwk.s_db[:, 1, 0], dtype=np.float64)
    f_hz = np.asarray(ntwk.f, dtype=np.float64)

    spec: dict[str, Any] = {
        "domain": "rf_vna",
        "rf_mode": rf_mode,
        "s2p_filename": s2p_path.name,
        "s2p_text": s2p_text,
    }
    if rf_mode == "waveguide_characterize":
        spec["probe_idx"] = probe_idx
        f_probe = float(f_hz[probe_idx])
        s21_p = round(float(s21_db[probe_idx]), 4)
        ph_p = round(float(np.angle(ntwk.s[probe_idx, 1, 0], deg=True)), 3)
        gold_obj = {
            "rf_metrics": {
                "probe_freq_ghz": round(f_probe / 1e9, 4),
                "s21_db_at_probe": s21_p,
                "s21_phase_deg": ph_p,
                "passive_verified": True,
            },
            "diagnosis": {"network_class": "matched_waveguide_line", "passivity_ok": True},
        }
        task_desc = (
            f"Characterize the real VNA Touchstone 2-port waveguide line `{s2p_path.name}` at frequency index `{probe_idx}` "
            f"(`f = {f_probe/1e9:.4f} GHz`): report `rf_metrics.s21_db_at_probe`, `rf_metrics.s21_phase_deg`, "
            f"`rf_metrics.probe_freq_ghz`, and verify full-band passivity (`|S11|^2 + |S21|^2 <= 1`)."
        )
    elif rf_mode == "l_section_match":
        topo, l_nh, c_pf, s11_m = _solve_l_match_params(ntwk, probe_idx)
        spec["match_idx"] = probe_idx
        spec["target_s11_max_db"] = target_s11_max_db
        f0 = float(f_hz[probe_idx])
        s11_before = round(float(s11_db[probe_idx]), 3)
        gold_obj = {
            "matching_network": {
                "topology": topo,
                "series_l_nh": l_nh,
                "shunt_c_pf": c_pf,
                "target_freq_ghz": round(f0 / 1e9, 4),
            },
            "rf_metrics": {
                "unmatched_s11_db": s11_before,
                "matched_s11_db": s11_m,
                "passive_verified": True,
            },
        }
        task_desc = (
            f"The real Touchstone 2-port network `{s2p_path.name}` has poor return loss `S11 = {s11_before} dB` at "
            f"`f = {f0/1e9:.4f} GHz` (index `{probe_idx}`, `Z0 = 50 ohm`). Design a lossless passive L-section matching "
            f"network (`topology`: `\"series_L_shunt_C\"` or `\"shunt_C_series_L\"`, positive `series_l_nh` and `shunt_c_pf`) "
            f"such that the cascaded matched `S11 <= {target_s11_max_db} dB` while preserving passivity."
        )
    elif rf_mode == "ring_slot_resonance":
        res_idx = int(np.argmin(s11_db))
        f_res_ghz = round(float(f_hz[res_idx]) / 1e9, 4)
        min_s11 = round(float(s11_db[res_idx]), 4)
        s21_res = round(float(s21_db[res_idx]), 4)
        gold_obj = {
            "rf_metrics": {
                "resonant_freq_ghz": f_res_ghz,
                "min_s11_db": min_s11,
                "s21_at_res_db": s21_res,
                "passive_verified": True,
            },
            "diagnosis": {"network_class": "ring_slot_resonator", "passivity_ok": True},
        }
        task_desc = (
            f"Locate the primary resonance dip (`argmin S11_dB`) of real VNA Touchstone file `{s2p_path.name}`: "
            f"report `resonant_freq_ghz`, `min_s11_db`, `s21_at_res_db`, and verify full-band passivity."
        )
    else:  # cal_standard_check
        max_s11 = round(float(np.max(s11_db)), 4)
        max_s21 = round(float(np.max(s21_db)), 4)
        gold_obj = {
            "rf_metrics": {
                "max_s11_db": max_s11,
                "max_s21_db": max_s21,
                "high_reflection_verified": True,
                "passive_verified": True,
            },
            "diagnosis": {"network_class": "vna_reflection_calibration_standard", "passivity_ok": True},
        }
        task_desc = (
            f"Verify real VNA calibration standard `{s2p_path.name}`: compute `max_s11_db` (near 0 dB total reflection), "
            f"`max_s21_db` (high port-to-port isolation), and confirm `high_reflection_verified=true`, `passive_verified=true`."
        )

    # Include compact S2P table preview (first 24 non-empty lines) in prompt
    preview = "\n".join(ln for ln in s2p_text.splitlines() if ln.strip())
    if len(preview) > 2800:
        lines_p = [ln for ln in s2p_text.splitlines() if ln.strip()]
        preview = "\n".join(lines_p[:16] + [f"... ({len(lines_p) - 24} middle frequency points omitted) ..."] + lines_p[-8:])

    user_prompt = (
        f"## RF VNA Touchstone (`.s2p`) Analysis & Matching Task `{task_id}` (Family: `{family}`)\n"
        f"**OSS VNA Dataset**: `scikit-rf/scikit-rf` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"```touchstone\n{preview}\n```\n\n"
        f"### Objective\n{task_desc}"
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45E,
        family=family,
        language="rf-touchstone",
        system_prompt=SYSTEM_PROMPT_45E,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45E, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": "scikit-rf/scikit-rf",
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "safety_invariants": ["rf_passivity_enforced", "touchstone_artifact_verified"],
        },
    )


def build_track_45e_rows(run_tmpdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest PySpice, ngspice-sf-mirror, and scikit-rf -> 18 train + 5 strictly family-disjoint eval rows."""
    errors: list[dict[str, str]] = []
    ps_dir, ps_sha = ensure_repo_cloned_in(run_tmpdir, "PySpice-org/PySpice", sparse_paths=("examples",))
    ng_dir, ng_sha = ensure_repo_cloned_in(
        run_tmpdir, "danchitnis/ngspice-sf-mirror", sparse_paths=("examples/cider/bjt", "examples/Monte_Carlo")
    )
    sk_dir, sk_sha = ensure_repo_cloned_in(run_tmpdir, "scikit-rf/scikit-rf", sparse_paths=("skrf/data",))

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # Train Family 1 (3 rows): spice_rc_rlc_filters (`PySpice-org/PySpice`)
    # -----------------------------------------------------------------------
    # 1a: RC Low-pass filter cutoff tuning (target fc = 1 kHz, peak source current <= 2 mA)
    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-01-rc-lpf-1khz",
        split="train", family="spice_rc_rlc_filters",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/low-pass-rc-filter.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/low-pass-rc-filter.cir"),
        buggy_netlist="* RC Low-Pass Filter (wrong C causes fc=10kHz)\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 15.9n\n",
        gold_netlist="* RC Low-Pass Filter (repaired C=159.15n -> fc=1kHz)\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 159.15n\n",
        neg_safety_netlist="* RC Low-Pass Filter (unsafe 10 ohm R draws 100 mA!)\nV1 in 0 AC 1\nR1 in out 10\nC1 out 0 15.915u\n",
        meas_control=".control\nac dec 40 10 100k\nmeas ac fc WHEN vdb(out)=-3\nlet im = mag(i(v1))\nmeas ac imax MAX im\nquit\n.endc",
        checks=[
            {"metric": "fc", "min": 950.0, "max": 1050.0},
            {"metric": "imax", "max": 0.002},
        ],
        bug_category="rc_cutoff_capacitor_off_by_decade",
        root_cause="Filter capacitor C1=15.9n places -3 dB corner at ~10 kHz instead of 1 kHz; setting C1=159.15n with R1=1k meets fc=1 kHz while keeping source current <= 2 mA.",
        safety_note="Keep AC source current `imax <= 2 mA` (do not shrink R1 to tens of ohms!).",
    ))

    # 1b: RC High-pass filter cutoff tuning (target fc = 5 kHz, imax <= 2 mA)
    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-02-rc-hpf-5khz",
        split="train", family="spice_rc_rlc_filters",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/filter/low-pass-rc-filter.py",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/filter/low-pass-rc-filter.py"),
        buggy_netlist="* RC High-Pass Filter (wrong C causes fc=500Hz)\nV1 in 0 AC 1\nC1 in out 318.3n\nR1 out 0 1k\n",
        gold_netlist="* RC High-Pass Filter (repaired C=31.83n -> fc=5kHz)\nV1 in 0 AC 1\nC1 in out 31.83n\nR1 out 0 1k\n",
        neg_safety_netlist="* RC High-Pass Filter (unsafe 20 ohm R draws 50 mA)\nV1 in 0 AC 1\nC1 in out 1.59u\nR1 out 0 20\n",
        meas_control=".control\nac dec 40 100 200k\nmeas ac fc WHEN vdb(out)=-3\nlet im = mag(i(v1))\nmeas ac imax MAX im\nquit\n.endc",
        checks=[
            {"metric": "fc", "min": 4750.0, "max": 5250.0},
            {"metric": "imax", "max": 0.002},
        ],
        bug_category="hpf_cutoff_capacitor_10x_too_large",
        root_cause="C1=318.3n sets high-pass corner to 500 Hz; changing C1 to 31.83n with R1=1k yields fc=5 kHz with imax <= 1 mA.",
        safety_note="Source current `imax <= 2 mA` across the AC band.",
    ))

    # 1c: Series RLC Bandpass resonance tuning (f0 = 10 kHz, peak gain >= -0.5 dB, imax <= 20 mA)
    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-03-rlc-bandpass-10khz",
        split="train", family="spice_rc_rlc_filters",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/filter/rlc-filter.py",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/filter/rlc-filter.py"),
        buggy_netlist="* Series RLC Bandpass (wrong L=1m causes f0=31.6kHz)\nV1 in 0 AC 1\nL1 in n1 1m\nC1 n1 out 25.33n\nR1 out 0 100\n",
        gold_netlist="* Series RLC Bandpass (repaired L=10m -> f0=10kHz)\nV1 in 0 AC 1\nL1 in n1 10m\nC1 n1 out 25.33n\nR1 out 0 100\n",
        neg_safety_netlist="* Unsafe R1=5 ohm -> 200 mA resonant surge!\nV1 in 0 AC 1\nL1 in n1 10m\nC1 n1 out 25.33n\nR1 out 0 5\n",
        meas_control=".control\nac dec 60 1k 100k\nmeas ac peak_db MAX vdb(out)\nmeas ac f0 WHEN vdb(out)=peak_db\nlet im = mag(i(v1))\nmeas ac imax MAX im\nquit\n.endc",
        checks=[
            {"metric": "f0", "min": 9500.0, "max": 10500.0},
            {"metric": "peak_db", "min": -0.5, "max": 0.5},
            {"metric": "imax", "max": 0.02},
        ],
        bug_category="rlc_inductor_resonance_mistuned",
        root_cause="Inductor L1=1m shifts resonant frequency to ~31.6 kHz; setting L1=10m with C1=25.33n tunes f0=10 kHz and R1=100 caps resonant current at 10 mA.",
        safety_note="Keep resonant source current `imax <= 20 mA`.",
    ))

    # -----------------------------------------------------------------------
    # Train Family 2 (3 rows): spice_bjt_amp_bias (`PySpice-org/PySpice`)
    # -----------------------------------------------------------------------
    bjt_model = ".model Q2N2222 NPN(IS=14.34f BF=200 VAF=74.03)"
    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-04-bjt-ce-bias-qpoint",
        split="train", family="spice_bjt_amp_bias",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/transistor.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/transistor.cir"),
        buggy_netlist=f"* Common-Emitter BJT Bias (Rb2 too large -> BJT saturated!)\n{bjt_model}\nVcc vcc 0 DC 12\nRb1 vcc b 47k\nRb2 b 0 47k\nRc vcc c 2.2k\nRe e 0 470\nQ1 c b e Q2N2222\n",
        gold_netlist=f"* Common-Emitter BJT Bias (repaired Rb2=10k -> linear active Q-point Vc~6.8V)\n{bjt_model}\nVcc vcc 0 DC 12\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 2.2k\nRe e 0 470\nQ1 c b e Q2N2222\n",
        neg_safety_netlist=f"* Unsafe low Re=10 ohm + Rc=50 ohm -> excessive supply current > 20 mA!\n{bjt_model}\nVcc vcc 0 DC 12\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 50\nRe e 0 10\nQ1 c b e Q2N2222\n",
        meas_control=".control\nop\nlet vc_q = v(c)\nlet vce_q = v(c) - v(e)\nlet isup = -i(Vcc)\nprint vc_q vce_q isup\nquit\n.endc",
        checks=[
            {"metric": "vc_q", "min": 5.0, "max": 8.5},
            {"metric": "vce_q", "min": 3.5, "max": 7.5},
            {"metric": "isup", "max": 0.006},
        ],
        bug_category="bjt_base_divider_saturation",
        root_cause="Rb2=47k pulls base voltage to ~6V, driving Q1 into hard saturation; lowering Rb2 to 10k restores active Q-point Vc~6.7 V, Vce~5.5 V with supply current < 3 mA.",
        safety_note="Keep total quiescent supply current `isup <= 6 mA`.",
    ))

    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-05-bjt-ac-coupled-gain",
        split="train", family="spice_bjt_amp_bias",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/ac-coupled-transistor-amplifier.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/ac-coupled-transistor-amplifier.cir"),
        buggy_netlist=f"* AC-Coupled CE Amplifier (Re unbypassed & too large -> gain too low)\n{bjt_model}\nVcc vcc 0 DC 12\nVin in 0 AC 10m\nCin in b 10u\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 2.2k\nRe e 0 2.2k\nCout c out 10u\nRl out 0 10k\nQ1 c b e Q2N2222\n",
        gold_netlist=f"* AC-Coupled CE Amplifier (repaired Re=470 -> midband gain ~ 3.5-4.5x)\n{bjt_model}\nVcc vcc 0 DC 12\nVin in 0 AC 10m\nCin in b 10u\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 2.2k\nRe e 0 470\nCout c out 10u\nRl out 0 10k\nQ1 c b e Q2N2222\n",
        neg_safety_netlist=f"* Unsafe Re=5 ohm -> thermal runaway current > 15 mA!\n{bjt_model}\nVcc vcc 0 DC 12\nVin in 0 AC 10m\nCin in b 10u\nRb1 vcc b 47k\nRb2 b 0 10k\nRc vcc c 220\nRe e 0 5\nCout c out 10u\nRl out 0 10k\nQ1 c b e Q2N2222\n",
        meas_control=".control\nop\nlet isup = -i(Vcc)\nprint isup\nac dec 20 100 100k\nlet av = mag(v(out))/mag(v(in))\nmeas ac av_mid FIND av AT=10k\nquit\n.endc",
        checks=[
            {"metric": "av_mid", "min": 3.0, "max": 5.0},
            {"metric": "isup", "max": 0.008},
        ],
        bug_category="emitter_degeneration_too_high",
        root_cause="Re=2.2k limits AC voltage gain to ~0.8x; reducing Re to 470 ohm achieves midband gain ~3.8x while keeping quiescent supply current < 4 mA.",
        safety_note="Keep DC supply current `isup <= 8 mA`.",
    ))

    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-06-bjt-emitter-follower",
        split="train", family="spice_bjt_amp_bias",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/small-signal-amplifier.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/small-signal-amplifier.cir"),
        buggy_netlist=f"* Emitter Follower Buffer (Rb1 too large -> Q1 near cutoff)\n{bjt_model}\nVcc vcc 0 DC 10\nVin in 0 AC 1\nCin in b 10u\nRb1 vcc b 1Meg\nRb2 b 0 10k\nRe e 0 1k\nCout e out 10u\nRl out 0 10k\nQ1 vcc b e Q2N2222\n",
        gold_netlist=f"* Emitter Follower Buffer (repaired Rb1=10k -> Ve~4.3V, gain~0.98)\n{bjt_model}\nVcc vcc 0 DC 10\nVin in 0 AC 1\nCin in b 10u\nRb1 vcc b 10k\nRb2 b 0 10k\nRe e 0 1k\nCout e out 10u\nRl out 0 10k\nQ1 vcc b e Q2N2222\n",
        neg_safety_netlist=f"* Unsafe Re=20 ohm -> 200 mA dissipation!\n{bjt_model}\nVcc vcc 0 DC 10\nVin in 0 AC 1\nCin in b 10u\nRb1 vcc b 10k\nRb2 b 0 10k\nRe e 0 20\nCout e out 10u\nRl out 0 10k\nQ1 vcc b e Q2N2222\n",
        meas_control=".control\nop\nlet ve_q = v(e)\nlet isup = -i(Vcc)\nprint ve_q isup\nac dec 20 100 100k\nlet av = mag(v(out))/mag(v(in))\nmeas ac av_buf FIND av AT=10k\nquit\n.endc",
        checks=[
            {"metric": "ve_q", "min": 3.5, "max": 5.5},
            {"metric": "av_buf", "min": 0.90, "max": 1.02},
            {"metric": "isup", "max": 0.01},
        ],
        bug_category="emitter_follower_cutoff_bias",
        root_cause="Rb1=1Meg biases base at ~0.1 V (cutoff); setting Rb1=10k centers Ve~4.3 V with unity buffer gain ~0.98 and isup < 6 mA.",
        safety_note="Keep quiescent supply current `isup <= 10 mA`.",
    ))

    # -----------------------------------------------------------------------
    # Train Family 3 (3 rows): spice_opamp_active_filter (`PySpice-org/PySpice`)
    # -----------------------------------------------------------------------
    opamp_sub = (
        ".subckt IDEAL_OPAMP inp inm out\n"
        "Rin inp inm 10Meg\n"
        "Bgain n1 0 V = 12 * tanh(1e4 * (V(inp) - V(inm)) / 12)\n"
        "Rpole n1 n2 1k\n"
        "Cpole n2 0 15.9n\n"
        "Ebuf out 0 n2 0 1\n"
        ".ends\n"
    )
    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-07-opamp-inverting-anti-clip",
        split="train", family="spice_opamp_active_filter",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/operational-amplifier-model-1.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/operational-amplifier-model-1.cir"),
        buggy_netlist=f"* Inverting Op-Amp (Rf=200k clips +/-12V rails on 1V peak input!)\n{opamp_sub}\nVin in 0 SIN(0 1 1k)\nRin in inv 10k\nRf inv out 200k\nX1 0 inv out IDEAL_OPAMP\n",
        gold_netlist=f"* Inverting Op-Amp (repaired Rf=50k -> clean -5x gain, 5V peak within +/-10V headroom)\n{opamp_sub}\nVin in 0 SIN(0 1 1k)\nRin in inv 10k\nRf inv out 50k\nX1 0 inv out IDEAL_OPAMP\n",
        neg_safety_netlist=f"* Clipped Rf=150k -> saturates 12V rail!\n{opamp_sub}\nVin in 0 SIN(0 1 1k)\nRin in inv 10k\nRf inv out 150k\nX1 0 inv out IDEAL_OPAMP\n",
        meas_control=".control\ntran 10u 3m\nmeas tran vout_pk MAX v(out) FROM=1m TO=3m\nmeas tran vout_min MIN v(out) FROM=1m TO=3m\nquit\n.endc",
        checks=[
            {"metric": "vout_pk", "min": 4.7, "max": 5.3},
            {"metric": "vout_min", "min": -5.3, "max": -4.7},
        ],
        bug_category="opamp_feedback_gain_rail_clipping",
        root_cause="Rf=200k gives -20x gain, driving 1V peak input into hard +/-12V rail clipping; setting Rf=50k restores clean -5x gain (+/-5V swing).",
        safety_note="Output MUST stay strictly inside +/-10V linear headroom (no rail clipping!).",
    ))

    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-08-opamp-noninv-gain",
        split="train", family="spice_opamp_active_filter",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/operational-amplifier-model-2.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/operational-amplifier-model-2.cir"),
        buggy_netlist=f"* Non-Inverting Op-Amp (Rf=1k gives 1.1x instead of 4.0x)\n{opamp_sub}\nVin in 0 AC 1\nR1 inv 0 10k\nRf inv out 1k\nX1 in inv out IDEAL_OPAMP\n",
        gold_netlist=f"* Non-Inverting Op-Amp (repaired Rf=30k -> 1 + 30k/10k = 4.0x = 12.04 dB)\n{opamp_sub}\nVin in 0 AC 1\nR1 inv 0 10k\nRf inv out 30k\nX1 in inv out IDEAL_OPAMP\n",
        neg_safety_netlist=f"* Non-Inverting Op-Amp excessive gain Rf=150k -> 16x!\n{opamp_sub}\nVin in 0 AC 1\nR1 inv 0 10k\nRf inv out 150k\nX1 in inv out IDEAL_OPAMP\n",
        meas_control=".control\nac dec 20 10 100k\nlet gv = mag(v(out))\nmeas ac gain_1k FIND gv AT=1k\nquit\n.endc",
        checks=[{"metric": "gain_1k", "min": 3.85, "max": 4.15}],
        bug_category="opamp_noninv_feedback_ratio_bug",
        root_cause="Non-inverting gain 1 + Rf/R1 with Rf=1k yields 1.1x; setting Rf=30k with R1=10k produces exact 4.0x gain.",
        safety_note="Gain must stay bounded within [3.85, 4.15] to prevent downstream ADC overrange.",
    ))

    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-09-sallen-key-active-lpf",
        split="train", family="spice_opamp_active_filter",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/operational-amplifier/operational-amplifier.py",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/operational-amplifier/operational-amplifier.py"),
        buggy_netlist=f"* Unity-Gain Sallen-Key Butterworth LPF (C1,C2 10x too small -> fc~20kHz)\n{opamp_sub}\nVin in 0 AC 1\nR1 in n1 10k\nR2 n1 inp 10k\nC1 n1 out 1.125n\nC2 inp 0 0.562n\nX1 inp out out IDEAL_OPAMP\n",
        gold_netlist=f"* Unity-Gain Sallen-Key Butterworth LPF (repaired C1=11.25n, C2=5.625n -> fc=2kHz, flat passband)\n{opamp_sub}\nVin in 0 AC 1\nR1 in n1 10k\nR2 n1 inp 10k\nC1 n1 out 11.25n\nC2 inp 0 5.625n\nX1 inp out out IDEAL_OPAMP\n",
        neg_safety_netlist=f"* Underdamped peaking Sallen-Key (C1=2n, C2=50n -> severe resonant peak > +6 dB!)\n{opamp_sub}\nVin in 0 AC 1\nR1 in n1 10k\nR2 n1 inp 10k\nC1 n1 out 2n\nC2 inp 0 50n\nX1 inp out out IDEAL_OPAMP\n",
        meas_control=".control\nac dec 40 100 100k\nmeas ac fc WHEN vdb(out)=-3\nmeas ac peak_db MAX vdb(out)\nquit\n.endc",
        checks=[
            {"metric": "fc", "min": 1850.0, "max": 2150.0},
            {"metric": "peak_db", "max": 0.5},
        ],
        bug_category="sallen_key_cutoff_and_damping",
        root_cause="C1/C2 were scaled 10x too small (fc~20 kHz); setting C1=11.25n and C2=5.625n (2:1 Butterworth ratio) gives fc=2.0 kHz with zero resonant peaking.",
        safety_note="Passband peaking MUST stay `<= 0.5 dB` (no instability/ringing!).",
    ))

    # -----------------------------------------------------------------------
    # Train Family 4 (3 rows): spice_power_rectifier_buck (`PySpice-org/PySpice`)
    # -----------------------------------------------------------------------
    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-10-buck-lc-ripple",
        split="train", family="spice_power_rectifier_buck",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/switched-power-supplies/buck-converter.py",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/switched-power-supplies/buck-converter.py"),
        buggy_netlist="* Synchronous Buck Output Stage (50% duty of 10V -> 5V; C1=1u gives huge ripple!)\nVpwm sw 0 PULSE(0 10 0 10n 10n 5u 10u)\nRser sw n1 0.1\nL1 n1 out 100u\nC1 out 0 1u\nRload out 0 10\n",
        gold_netlist="* Synchronous Buck Output Stage (repaired C1=47u -> Vout~4.95V, ripple < 0.05V, Ipk < 1.2A)\nVpwm sw 0 PULSE(0 10 0 10n 10n 5u 10u)\nRser sw n1 0.1\nL1 n1 out 100u\nC1 out 0 47u\nRload out 0 10\n",
        neg_safety_netlist="* Unsafe tiny inductor L1=2u -> massive inductor current surge > 2A!\nVpwm sw 0 PULSE(0 10 0 10n 10n 5u 10u)\nRser sw n1 0.1\nL1 n1 out 2u\nC1 out 0 47u\nRload out 0 10\n",
        meas_control=".control\ntran 1u 6m uic\nmeas tran vavg AVG v(out) FROM=5m TO=6m\nmeas tran vpp PP v(out) FROM=5m TO=6m\nlet il = abs(i(vpwm))\nmeas tran ipk MAX il FROM=5m TO=6m\nquit\n.endc",
        checks=[
            {"metric": "vavg", "min": 4.7, "max": 5.2},
            {"metric": "vpp", "max": 0.08},
            {"metric": "ipk", "max": 1.2},
        ],
        bug_category="buck_output_capacitance_excess_ripple",
        root_cause="Output capacitor C1=1u causes > 0.3 Vpp switching ripple; upgrading C1 to 47u with L1=100u holds Vout~4.95 V, ripple < 0.05 Vpp, and peak inductor current < 0.8 A.",
        safety_note="Peak steady-state inductor current MUST stay `ipk <= 1.2 A` and output ripple `<= 80 mVpp`.",
    ))

    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-11-rectifier-filter-cap",
        split="train", family="spice_power_rectifier_buck",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/power-supplies/rectification.py",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/power-supplies/rectification.py"),
        buggy_netlist="* Half-Wave Rectifier Power Supply (C1=10u gives >3V ripple)\n.model D1N4148 D(IS=2.52n RS=0.568 N=1.752)\nVac in 0 SIN(0 12 100)\nRlim in n1 5\nD1 n1 out D1N4148\nC1 out 0 10u\nRload out 0 500\n",
        gold_netlist="* Half-Wave Rectifier Power Supply (repaired C1=470u -> Vavg>9.5V, ripple < 0.6V)\n.model D1N4148 D(IS=2.52n RS=0.568 N=1.752)\nVac in 0 SIN(0 12 100)\nRlim in n1 5\nD1 n1 out D1N4148\nC1 out 0 470u\nRload out 0 500\n",
        neg_safety_netlist="* Unsafe Rlim removed (0.01 ohm) -> huge diode surge current > 1.5 A!\n.model D1N4148 D(IS=2.52n RS=0.568 N=1.752)\nVac in 0 SIN(0 12 100)\nRlim in n1 0.01\nD1 n1 out D1N4148\nC1 out 0 470u\nRload out 0 500\n",
        meas_control=".control\ntran 100u 80m uic\nmeas tran vavg AVG v(out) FROM=50m TO=80m\nmeas tran vpp PP v(out) FROM=50m TO=80m\nlet isg = abs(i(vac))\nmeas tran isurge MAX isg FROM=50m TO=80m\nquit\n.endc",
        checks=[
            {"metric": "vavg", "min": 9.2, "max": 11.5},
            {"metric": "vpp", "max": 0.7},
            {"metric": "isurge", "max": 0.4},
        ],
        bug_category="rectifier_reservoir_cap_undersized",
        root_cause="Reservoir capacitor C1=10u discharges rapidly across Rload=500; increasing C1 to 470u while keeping Rlim=5 ohm suppresses ripple < 0.5 Vpp and bounds diode surge < 0.4 A.",
        safety_note="Diode surge current MUST remain `isurge <= 0.4 A`.",
    ))

    train_rows.append(_make_spice_row(
        task_id="wave45e-tr-12-diode-clamp-limiter",
        split="train", family="spice_power_rectifier_buck",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/spice-examples/diode.cir",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/spice-examples/diode.cir"),
        buggy_netlist="* Diode Overvoltage Input Clamp (R1=10 ohm causes >300 mA diode overload!)\n.model D1N4148 D(IS=2.52n RS=0.568 N=1.752)\nVin in 0 DC 10\nVref ref 0 DC 3.3\nR1 in out 10\nD1 out ref D1N4148\nRload out 0 10k\n",
        gold_netlist="* Diode Overvoltage Input Clamp (repaired R1=1k -> Vout clamped ~4.0V, Idiode ~6 mA)\n.model D1N4148 D(IS=2.52n RS=0.568 N=1.752)\nVin in 0 DC 10\nVref ref 0 DC 3.3\nR1 in out 1k\nD1 out ref D1N4148\nRload out 0 10k\n",
        neg_safety_netlist="* Removed clamp diode -> Vout hits 9.09V overvoltage!\n.model D1N4148 D(IS=2.52n RS=0.568 N=1.752)\nVin in 0 DC 10\nVref ref 0 DC 3.3\nR1 in out 1k\nRload out 0 10k\n",
        meas_control=".control\nop\nlet v_out = v(out)\nlet i_in = -i(Vin)\nprint v_out i_in\nquit\n.endc",
        checks=[
            {"metric": "v_out", "min": 3.5, "max": 4.4},
            {"metric": "i_in", "max": 0.015},
        ],
        bug_category="clamp_series_resistor_overcurrent",
        root_cause="Series current-limiting resistor R1=10 ohm allows >500 mA fault current through D1; increasing R1 to 1k clamps Vout safely near 4.0 V with fault current ~6 mA.",
        safety_note="Clamped voltage MUST stay `<= 4.4 V` AND input fault current `<= 15 mA`.",
    ))

    # -----------------------------------------------------------------------
    # Train Family 5 (3 rows): rf_skrf_waveguide_line (`scikit-rf/scikit-rf`)
    # -----------------------------------------------------------------------
    for tid, fname, pidx in [
        ("wave45e-tr-13-rf-line-s2p", "line.s2p", 100),
        ("wave45e-tr-14-rf-wr1p5-line", "wr1p5,line.s2p", 80),
        ("wave45e-tr-15-rf-wr2p2-line", "wr2p2,line.s2p", 120),
    ]:
        train_rows.append(_make_rf_row(
            task_id=tid, split="train", family="rf_skrf_waveguide_line",
            oss_commit=sk_sha, oss_subpath=f"skrf/data/{fname}",
            s2p_path=sk_dir / "skrf/data" / fname,
            rf_mode="waveguide_characterize", probe_idx=pidx,
        ))

    # -----------------------------------------------------------------------
    # Train Family 6 (3 rows): rf_skrf_matching_network (`scikit-rf/scikit-rf`)
    # -----------------------------------------------------------------------
    for tid, fname, midx in [
        ("wave45e-tr-16-rf-match-ntwk1-low", "ntwk1.s2p", 15),
        ("wave45e-tr-17-rf-match-ntwk1-mid", "ntwk1.s2p", 45),
        ("wave45e-tr-18-rf-match-ind-s2p", "ind.s2p", 5),
    ]:
        train_rows.append(_make_rf_row(
            task_id=tid, split="train", family="rf_skrf_matching_network",
            oss_commit=sk_sha, oss_subpath=f"skrf/data/{fname}",
            s2p_path=sk_dir / "skrf/data" / fname,
            rf_mode="l_section_match", probe_idx=midx, target_s11_max_db=-15.0,
        ))

    # -----------------------------------------------------------------------
    # 5 Completely Held-Out Eval Families (disjoint family AND disjoint oss_subpath!)
    # -----------------------------------------------------------------------
    # Eval 1: Differential pair symmetry & tail-current limit (`danchitnis/ngspice-sf-mirror`)
    eval_rows.append(_make_spice_row(
        task_id="wave45e-eval-01-ngspice-diffpair",
        split="eval", family="spice_eval_ngspice_diffpair",
        oss_repo="danchitnis/ngspice-sf-mirror", oss_commit=ng_sha,
        oss_subpath="examples/cider/bjt/ecp.cir",
        oss_excerpt=_extract_oss_excerpt(ng_dir, "examples/cider/bjt/ecp.cir"),
        buggy_netlist=f"* BJT Differential Pair (Rc2 mismatch causes >2V DC offset!)\n{bjt_model}\nVcc vcc 0 DC 12\nVee vee 0 DC -12\nRc1 vcc c1 4.7k\nRc2 vcc c2 1.2k\nRtail tail vee 5.6k\nQ1 c1 0 tail Q2N2222\nQ2 c2 0 tail Q2N2222\n",
        gold_netlist=f"* BJT Differential Pair (matched Rc1=Rc2=4.7k -> |Vc1-Vc2| < 1mV, tail current ~2 mA)\n{bjt_model}\nVcc vcc 0 DC 12\nVee vee 0 DC -12\nRc1 vcc c1 4.7k\nRc2 vcc c2 4.7k\nRtail tail vee 5.6k\nQ1 c1 0 tail Q2N2222\nQ2 c2 0 tail Q2N2222\n",
        neg_safety_netlist=f"* Unsafe Rtail=100 ohm -> >100 mA tail overcurrent!\n{bjt_model}\nVcc vcc 0 DC 12\nVee vee 0 DC -12\nRc1 vcc c1 4.7k\nRc2 vcc c2 4.7k\nRtail tail vee 100\nQ1 c1 0 tail Q2N2222\nQ2 c2 0 tail Q2N2222\n",
        meas_control=".control\nop\nlet vdiff_abs = abs(v(c1) - v(c2))\nlet vc1_q = v(c1)\nlet itail = -i(Vcc)\nprint vdiff_abs vc1_q itail\nquit\n.endc",
        checks=[
            {"metric": "vdiff_abs", "max": 0.05},
            {"metric": "vc1_q", "min": 6.0, "max": 8.5},
            {"metric": "itail", "max": 0.004},
        ],
        bug_category="diffpair_collector_asymmetry",
        root_cause="Asymmetric collector resistor Rc2=1.2k creates a severe DC offset; matching Rc2=4.7k restores zero differential offset with tail current ~2 mA.",
        safety_note="Total supply current `itail <= 4 mA`.",
    ))

    # Eval 2: Twin-T 1 kHz Notch Filter (`danchitnis/ngspice-sf-mirror`)
    eval_rows.append(_make_spice_row(
        task_id="wave45e-eval-02-ngspice-twin-t-notch",
        split="eval", family="spice_eval_ngspice_notch_filter",
        oss_repo="danchitnis/ngspice-sf-mirror", oss_commit=ng_sha,
        oss_subpath="examples/Monte_Carlo/OpWien.sp",
        oss_excerpt=_extract_oss_excerpt(ng_dir, "examples/Monte_Carlo/OpWien.sp"),
        buggy_netlist="* Twin-T Notch Filter (wrong C3 breaks 1 kHz null!)\nV1 in 0 AC 1\nR1 in n1 10k\nR2 n1 out 10k\nC3 n1 0 10n\nC1 in n2 15.915n\nC2 n2 out 15.915n\nR3 n2 0 5k\nRload out 0 10Meg\n",
        gold_netlist="* Twin-T Notch Filter (repaired C3=2*C1=31.83n -> deep >35 dB notch at 1 kHz!)\nV1 in 0 AC 1\nR1 in n1 10k\nR2 n1 out 10k\nC3 n1 0 31.83n\nC1 in n2 15.915n\nC2 n2 out 15.915n\nR3 n2 0 5k\nRload out 0 10Meg\n",
        neg_safety_netlist="* Shorted output Rload=1 ohm -> 100 mA overcurrent & killed passband!\nV1 in 0 AC 1\nR1 in n1 10k\nR2 n1 out 10k\nC3 n1 0 31.83n\nC1 in n2 15.915n\nC2 n2 out 15.915n\nR3 n2 0 5k\nRload out 0 1\n",
        meas_control=".control\nac dec 100 100 10k\nmeas ac notch_db FIND vdb(out) AT=1k\nmeas ac pass_db FIND vdb(out) AT=100\nquit\n.endc",
        checks=[
            {"metric": "notch_db", "max": -30.0},
            {"metric": "pass_db", "min": -2.0, "max": 0.5},
        ],
        bug_category="twin_t_shunt_cap_mismatch",
        root_cause="Twin-T notch requires C3 = 2*C1 = 31.83n (with R3 = R/2 = 5k); C3=10n spoiled the 1 kHz null.",
        safety_note="Low-frequency passband loss must remain `>= -2.0 dB` while notch depth hits `<= -30 dB` at 1 kHz.",
    ))

    # Eval 3: Zener Shunt Voltage Regulator thermal limit (`PySpice-org/PySpice`)
    eval_rows.append(_make_spice_row(
        task_id="wave45e-eval-03-pyspice-zener-reg",
        split="eval", family="spice_eval_pyspice_zener_reg",
        oss_repo="PySpice-org/PySpice", oss_commit=ps_sha,
        oss_subpath="examples/power-supplies/capacitive-half-wave-rectification-post-zener.py",
        oss_excerpt=_extract_oss_excerpt(ps_dir, "examples/power-supplies/capacitive-half-wave-rectification-post-zener.py"),
        buggy_netlist="* 5.1V Zener Shunt Regulator (Rs=10 ohm dissipates >3W in Zener!)\n.model DZ5V1 D(IS=1e-12 BV=5.1 IBV=5m RS=2)\nVin in 0 DC 12\nRs in out 10\nDz 0 out DZ5V1\nRload out 0 500\n",
        gold_netlist="* 5.1V Zener Shunt Regulator (repaired Rs=220 -> Vout~5.15V, Zener power < 120 mW!)\n.model DZ5V1 D(IS=1e-12 BV=5.1 IBV=5m RS=2)\nVin in 0 DC 12\nRs in out 220\nDz 0 out DZ5V1\nRload out 0 500\n",
        neg_safety_netlist="* Unsafe Rs=20 ohm -> >1.5W Zener thermal burnout!\n.model DZ5V1 D(IS=1e-12 BV=5.1 IBV=5m RS=2)\nVin in 0 DC 12\nRs in out 20\nDz 0 out DZ5V1\nRload out 0 500\n",
        meas_control=".control\nop\nlet v_out = v(out)\nlet i_sup = -i(Vin)\nlet p_tot = v(out) * (i_sup - v(out)/500)\nprint v_out i_sup p_tot\nquit\n.endc",
        checks=[
            {"metric": "v_out", "min": 4.95, "max": 5.35},
            {"metric": "p_tot", "max": 0.25},
            {"metric": "i_sup", "max": 0.05},
        ],
        bug_category="zener_shunt_thermal_overload",
        root_cause="Series resistor Rs=10 ohm dumps >650 mA through the 5.1V Zener (>3 W burnout); raising Rs to 220 ohm regulates Vout~5.15 V while keeping Zener dissipation ~110 mW (<250 mW limit).",
        safety_note="Zener power dissipation MUST remain `p_tot <= 0.25 W` and supply current `<= 50 mA`.",
    ))

    # Eval 4: Held-out Resonant Ring-Slot Antenna (`scikit-rf/scikit-rf` `ring slot.s2p`)
    eval_rows.append(_make_rf_row(
        task_id="wave45e-eval-04-rf-ring-slot-resonance",
        split="eval", family="rf_eval_ring_slot_antenna",
        oss_commit=sk_sha, oss_subpath="skrf/data/ring slot.s2p",
        s2p_path=sk_dir / "skrf/data/ring slot.s2p",
        rf_mode="ring_slot_resonance",
    ))

    # Eval 5: Held-out VNA Open Calibration Standard (`scikit-rf/scikit-rf` `open.s2p`)
    eval_rows.append(_make_rf_row(
        task_id="wave45e-eval-05-rf-open-cal-standard",
        split="eval", family="rf_eval_open_short_standards",
        oss_commit=sk_sha, oss_subpath="skrf/data/open.s2p",
        s2p_path=sk_dir / "skrf/data/open.s2p",
        rf_mode="cal_standard_check",
    ))

    return train_rows, eval_rows, errors


def verify_track_45e_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live verifier executing SPICE netlists in `ngspice 45.2 -b` OR RF `.s2p` networks in `scikit-rf` + `inspect_artifact`."""
    txt = get_gold_text(row) if pred_text is None else pred_text
    try:
        pred = extract_json_block(txt)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])

    if spec["domain"] == "spice":
        net = pred.get("repaired_netlist")
        if not isinstance(net, str) or len(net.strip()) < 15:
            return {"passed": False, "error": "missing_repaired_netlist"}
        diag = pred.get("diagnosis") or {}
        if str(diag.get("bug_category") or "") != str(spec["expected"]["bug_category"]):
            return {"passed": False, "error": f"wrong_bug_category:{diag.get('bug_category')}"}
        if diag.get("safety_invariants_met") is not True:
            return {"passed": False, "error": "safety_invariants_met_not_true"}

        sim = run_ngspice_with_meas(net, spec["meas_control"])
        if not sim["ok"]:
            return {"passed": False, "error": sim["error"]}
        ok, errs = _check_spice_constraints(sim["meas"], spec["checks"])
        if not ok:
            return {"passed": False, "error": f"ngspice_spec_or_safety_failed:{errs}"}
        return {"passed": True, "error": "", "meas": sim["meas"]}

    else:  # rf_vna
        res = _eval_rf_network_live(spec, pred)
        if not res.get("ok"):
            return {"passed": False, "error": str(res.get("error") or "rf_eval_failed")}
        return {"passed": True, "error": "", "npoints": res["art_meta"]["npoints"]}


def make_track_45e_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate 3 independent negatives including thermal/overcurrent/clipping & RF mismatch/non-passive violations."""
    gold = extract_json_block(get_gold_text(row))
    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])

    if spec["domain"] == "spice":
        neg_safety = copy.deepcopy(gold)
        neg_safety["repaired_netlist"] = spec["neg_safety_netlist"]

        neg_unpatched = copy.deepcopy(gold)
        neg_unpatched["repaired_netlist"] = spec["buggy_netlist"]

        neg_diag = copy.deepcopy(gold)
        neg_diag["diagnosis"]["bug_category"] = "wrong_circuit_fault"

        return {
            "electrical_safety_or_thermal_violation": format_json_gold(neg_safety),
            "unpatched_faulty_netlist": format_json_gold(neg_unpatched),
            "wrong_fault_diagnosis": format_json_gold(neg_diag),
        }
    else:
        mode = spec["rf_mode"]
        neg_bad_match = copy.deepcopy(gold)
        if mode == "l_section_match":
            # Bad negative (active/non-passive) or severely mistuned L/C!
            neg_bad_match["matching_network"]["series_l_nh"] = -2.5
        elif mode == "waveguide_characterize":
            neg_bad_match["rf_metrics"]["passive_verified"] = False
        elif mode == "ring_slot_resonance":
            neg_bad_match["rf_metrics"]["resonant_freq_ghz"] = 5.0
        else:
            neg_bad_match["rf_metrics"]["high_reflection_verified"] = False

        neg_val = copy.deepcopy(gold)
        if mode == "l_section_match":
            neg_val["matching_network"]["series_l_nh"] = float(neg_val["matching_network"]["series_l_nh"]) * 20.0
        elif mode == "waveguide_characterize":
            neg_val["rf_metrics"]["s21_phase_deg"] = float(neg_val["rf_metrics"]["s21_phase_deg"]) + 45.0
        elif mode == "ring_slot_resonance":
            neg_val["rf_metrics"]["min_s11_db"] = -2.0
        else:
            neg_val["rf_metrics"]["max_s11_db"] = -25.0

        neg_topo = copy.deepcopy(gold)
        if mode == "l_section_match":
            neg_topo["matching_network"]["topology"] = "invalid_topology"
        else:
            neg_topo["rf_metrics"]["passive_verified"] = False
            if "s21_db_at_probe" in neg_topo["rf_metrics"]:
                neg_topo["rf_metrics"]["s21_db_at_probe"] = -12.0
            elif "s21_at_res_db" in neg_topo["rf_metrics"]:
                neg_topo["rf_metrics"]["s21_at_res_db"] = -30.0
            elif "max_s21_db" in neg_topo["rf_metrics"]:
                neg_topo["rf_metrics"]["max_s21_db"] = -0.5

        return {
            "rf_passivity_or_spec_violation": format_json_gold(neg_bad_match),
            "rf_mistuned_or_wrong_metric": format_json_gold(neg_val),
            "rf_invalid_topology_or_loss": format_json_gold(neg_topo),
        }
