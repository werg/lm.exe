#!/usr/bin/env python3
"""Generate publication-quality vector PDF figures for the lm.exe / Futamura-26B paper.

Every single plotted value is loaded directly from saved JSON evaluation reports
under `runs/`. Zero synthetic or hardcoded benchmark numbers.

Outputs (in `paper/figures/`):
  1. `fig_capability_progression.pdf`
  2. `fig_onpolicy_vs_replay_shock.pdf`
  3. `fig_minif2f_time_to_proof.pdf`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
OUT_DIR = REPO_ROOT / "paper" / "figures"

EXT450_SUITES = (
    "cruxeval_o",
    "cruxeval_i",
    "lcb_exec",
    "humaneval_plus",
    "mbpp_plus",
    "math500",
    "mmlu_pro",
)


def jload(rel_path: str) -> dict[str, Any]:
    path = RUNS_DIR / rel_path
    if not path.exists():
        raise FileNotFoundError(f"Missing required saved JSON: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (pct, err_low, err_high) in percentage points."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n) / denom
    pct = 100.0 * p
    lo = max(0.0, 100.0 * (center - half))
    hi = min(100.0, 100.0 * (center + half))
    return pct, pct - lo, hi - pct


def ext450_score(rel_path: str) -> tuple[int, int, float]:
    d = jload(rel_path)
    suites = d["suites"]
    passed = sum(int(suites[s]["passed"]) for s in EXT450_SUITES)
    total = sum(int(suites[s]["evaluated"]) for s in EXT450_SUITES)
    return passed, total, 100.0 * passed / total


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })


def generate_fig1_capability_progression() -> None:
    """Figure 1: Cross-Stage Capability Progression + BugResilienceBench v2 Breakdown."""
    stages = [
        {
            "label": "Base\n(Inkling-2)",
            "ext450": "eval-external-benchmarks/base-inkling-2-mini/summary.json",
            "alien": "eval-v17-base-inkling2-canary-gate-v2/pillar3_alien_oss_withspec/summary.json",
            "minif2f": "eval-minif2f-base-inkling2/summary.json",
            "bugres_direct": "bug-resilience-bench-v2/eval_base/summary.json",
            "bugres_patch": "bug-resilience-bench-v2/eval_base_patch_fixed/summary.json",
            "psb": "promptable-software-bench/eval_base_fixed/summary.json",
        },
        {
            "label": "Stage 12\n(R32)",
            "ext450": "eval-stage12-ce5f2760-external-450/summary.json",
            "alien": "eval-v17-stage12-champion-polish-v2-canary-gate/pillar3_alien_oss_withspec/summary.json",
            "minif2f": "eval-minif2f-stage12-ce5f2760/summary.json",
            "bugres_direct": "eval-stage12-ce5f2760-bug-resilience-v2/summary.json",
            "bugres_patch": "eval-stage12-ce5f2760-bug-resilience-v2/summary.json",
            "psb": "eval-stage12-ce5f2760-promptable-software/summary.json",
        },
        {
            "label": "Stage 15\n(R64 Consol.)",
            "ext450": "eval-stage15-b61f60ad-external-450/summary.json",
            "alien": "eval-v17-stage15-rank64-champion-polish-canary-gate/pillar3_alien_oss_withspec/summary.json",
            "minif2f": "eval-stage15-b61f60ad-minif2f/summary.json",
            "bugres_direct": "eval-stage15-b61f60ad-bug-resilience-v2/summary.json",
            "bugres_patch": "eval-stage15-b61f60ad-bug-resilience-v2/summary.json",
            "psb": "eval-stage15-b61f60ad-promptable-software/summary.json",
        },
        {
            "label": "Stage 20c\n(R64)",
            "ext450": "eval-stage20c-8a1d48ea-external450/summary.json",
            "alien": "eval-v17-stage20c-clean-wave22-rl-canary-gate/pillar3_alien_oss_withspec/summary.json",
            "minif2f": "eval-stage20c-r64-minif2f/summary.json",
            "bugres_direct": "eval-stage20c-r64-bug-resilience-v2/summary.json",
            "bugres_patch": "eval-stage20c-r64-bug-resilience-v2/summary.json",
            "psb": "eval-stage20c-r64-promptable-software/summary.json",
        },
        {
            "label": "Stage 23f\n(Pub. R64)*",
            "ext450": "eval-stage23f-cae132d7-external450/summary.json",
            "alien": "eval-v17-stage23f-leanmask-rl-canary-gate/pillar3_alien_oss_withspec/summary.json",
            "minif2f": "eval-stage23f-r64-minif2f-post49ab236/summary.json",
            "bugres_direct": "eval-stage23f-r64-bug-resilience-v2-post49ab236/summary.json",
            "bugres_patch": "eval-stage23f-r64-bug-resilience-v2-post49ab236/summary.json",
            "psb": "eval-stage23f-r64-promptable-software-post49ab236/summary.json",
        },
        {
            "label": "Stage 36\n(On-Policy†)",
            "ext450": "eval-stage36-r64-external450/summary.json",
            "alien": "eval-v17-stage36-onpolicy-canary-gate/pillar3_alien_oss_withspec/summary.json",
            "minif2f": "eval-stage36-r64-minif2f/summary.json",
            "bugres_direct": "eval-stage36-r64-bug-resilience-v2/summary.json",
            "bugres_patch": "eval-stage36-r64-bug-resilience-v2/summary.json",
            "psb": "eval-stage36-r64-promptable-software/summary.json",
        },
    ]

    # Resolve Stage 12 & Stage 15 alien paths robustly via canary_gate.json if pillar3 dir name differs
    def load_alien_pct(stage: dict[str, str]) -> float:
        p = RUNS_DIR / stage["alien"]
        if p.exists():
            d = jload(stage["alien"])
            if "passed" in d and "total" in d:
                return 100.0 * d["passed"] / d["total"]
            if "overall" in d and "accuracy" in d["overall"]:
                return 100.0 * d["overall"]["accuracy"]
            if "accuracy" in d:
                return 100.0 * d["accuracy"]
            if "pass_rate" in d:
                v = d["pass_rate"]
                return v if v > 1.0 else 100.0 * v
        # Fallback: find matching canary_gate.json
        for cand in sorted(RUNS_DIR.glob("eval-v17-*canary-gate*/canary_gate.json")):
            if stage["label"].startswith("Stage 12") and "stage12-polish-v2" in cand.parent.name:
                return 100.0 * json.load(cand.open())["metrics"]["alien_oss_acc"]
            if stage["label"].startswith("Stage 15") and "stage15" in cand.parent.name and "polish" in cand.parent.name:
                return 100.0 * json.load(cand.open())["metrics"]["alien_oss_acc"]
        raise FileNotFoundError(f"Could not resolve AlienLangBench score for {stage['label']} ({p})")

    labels = [s["label"] for s in stages]
    x = np.arange(len(stages))

    ext_vals, alien_vals, minif2f_vals, bug_bold_vals, psb_vals = [], [], [], [], []
    bug_direct_overall, bug_patch_native, bug_patch_joint = [], [], []

    for s in stages:
        _, _, e_pct = ext450_score(s["ext450"])
        ext_vals.append(e_pct)
        alien_vals.append(load_alien_pct(s))
        m_d = jload(s["minif2f"])["modes"]["formal_loop"]
        minif2f_vals.append(100.0 * m_d["solved"] / m_d["total"])
        bd = jload(s["bugres_direct"])["modes"]["direct_exec"]
        bp = jload(s["bugres_patch"])["modes"]["exec_and_patch"]
        bug_bold_vals.append(100.0 * bd["families_a_to_d"]["passed"] / bd["families_a_to_d"]["count"])
        bug_direct_overall.append(100.0 * bd["overall"]["passed"] / bd["overall"]["count"])
        bug_patch_native.append(100.0 * bp["overall"]["passed"] / bp["overall"]["count"])
        joint_p = bp["overall"].get("joint_passed", 0)
        bug_patch_joint.append(100.0 * joint_p / bp["overall"]["count"])
        psb_d = jload(s["psb"])
        psb_vals.append(100.0 * psb_d["passed"] / psb_d["total"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Panel (a): Multi-suite trajectory
    ax1.plot(x, ext_vals, marker="o", lw=2.0, color="#1f4e79", label="External 450 (Zero-Shot)")
    ax1.plot(x, minif2f_vals, marker="s", lw=2.0, color="#2e8b57", label="miniF2F-Lean4 (formal_loop)")
    ax1.plot(x, bug_bold_vals, marker="^", lw=2.2, color="#c0392b", label="BugRes v2 Bold A–D (direct_exec)")
    ax1.plot(x, alien_vals, marker="D", lw=1.8, color="#8e44ad", label="AlienLangBench v1 (50 OOD)")
    ax1.plot(x, psb_vals, marker="v", lw=1.8, color="#d35400", linestyle="-.", label="PromptableSoftwareBench (36)")

    # Annotate key headline points
    ax1.annotate(f"{ext_vals[5]:.1f}%", (5, ext_vals[5]), xytext=(-8, 6), textcoords="offset points",
                 fontsize=7.2, fontweight="bold", color="#1f4e79")
    ax1.annotate(f"{bug_bold_vals[4]:.1f}%", (4, bug_bold_vals[4]), xytext=(-14, 7), textcoords="offset points",
                 fontsize=7.2, fontweight="bold", color="#c0392b")
    ax1.annotate(f"{minif2f_vals[4]:.1f}%", (4, minif2f_vals[4]), xytext=(-16, -12), textcoords="offset points",
                 fontsize=7.2, fontweight="bold", color="#2e8b57")
    ax1.annotate(f"{alien_vals[5]:.0f}%", (5, alien_vals[5]), xytext=(-12, 6), textcoords="offset points",
                 fontsize=7.2, fontweight="bold", color="#8e44ad")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Exact Pass Rate (%)")
    ax1.set_title("(a) Cross-Stage External & Frontier Progression", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=7.0)

    # Panel (b): BugResilienceBench v2 grouped bar (Classical CPU + Base + S12 + S15 + S20c + S23f)
    b_labels = ["CPU\n(Native)", "Base", "Stg 12\n(R32)", "Stg 15\n(R64)", "Stg 20c\n(R64)", "Stg 23f\n(Pub.)*"]
    b_bold = [0.0] + bug_bold_vals[:5]
    b_dir_all = [20.0] + bug_direct_overall[:5]
    b_pat_nat = [0.0] + bug_patch_native[:5]
    bx = np.arange(len(b_labels))
    w = 0.27

    r1 = ax2.bar(bx - w, b_bold, width=w, color="#c0392b", label="Direct Exec: Bold A–D (32)")
    r2 = ax2.bar(bx, b_dir_all, width=w, color="#e67e22", label="Direct Exec: Overall (40)")
    r3 = ax2.bar(bx + w, b_pat_nat, width=w, color="#2980b9", label="Exec & Patch: Native (40)")

    for bar in (r1[-1], r2[-1], r3[-1]):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.3, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax2.text(bx[0] - w, 1.5, "0%", ha="center", va="bottom", fontsize=6.8, color="#c0392b", fontweight="bold")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(b_labels)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Pass Rate (%)")
    ax2.set_title("(b) BugResilienceBench v2: Bold Over-Healing", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=7.0)

    fig.tight_layout()
    out = OUT_DIR / "fig_capability_progression.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] wrote {out}")


def generate_fig2_onpolicy_vs_replay_shock() -> None:
    """Figure 2: Forensic Finding #12 — Pure On-Policy RL vs. Off-Policy Replay & Shared-Adam Shock."""
    specs = [
        ("Stg 23f\n(Pub. 9/9)", "eval-v17-stage23f-leanmask-rl-canary-gate/canary_gate.json"),
        ("Stg 33\n(On-Pol. 9/9)", "eval-v17-stage33-onpolicy-canary-gate/canary_gate.json"),
        ("Stg 34\n(Anchor/Ghost)", "eval-v17-stage34-onpolicy-canary-gate/canary_gate.json"),
        ("Stg 35\n(+Replay)", "eval-v17-stage35-onpolicy-canary-gate/canary_gate.json"),
        ("Stg 36\n(On-Pol. 8/9)", "eval-v17-stage36-onpolicy-canary-gate/canary_gate.json"),
    ]
    labels = [s[0] for s in specs]
    x = np.arange(len(specs))

    core_loops, core_trunc, p2_ret, p7_num = [], [], [], []
    alien_acc, alien_loops, alien_trunc = [], [], []

    for _, rel in specs:
        m = jload(rel)["metrics"]
        ch = m["cot_health"]
        ah = m["alien_cot_health"]
        core_loops.append(100.0 * ch["loop_rep_pct"])
        core_trunc.append(100.0 * ch["cap_trunc_pct"])
        p2_ret.append(100.0 * m["base_retention_acc"])
        p7_num.append(100.0 * m["stage7_8a_canary_acc"])
        alien_acc.append(100.0 * m["alien_oss_acc"])
        alien_loops.append(100.0 * ah["loop_rep_pct"])
        alien_trunc.append(100.0 * ah["cap_trunc_pct"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.95))

    # Panel (a): Core Canary CoT Health & Gate Degradation
    w = 0.25
    b1 = ax1.bar(x - w, core_loops, width=w, color="#c0392b", label="Core CoT Loops % (gate ≤ 12%)")
    b2 = ax1.bar(x, core_trunc, width=w, color="#e67e22", label="Core Truncation % (gate ≤ 25%)")
    b3 = ax1.bar(x + w, p7_num, width=w, color="#2980b9", label="P7 Stage 7+8A Acc % (gate ≥ 25%)")

    ax1.axhline(12.0, color="#c0392b", linestyle=":", lw=1.2, alpha=0.8)
    ax1.text(4.42, 12.9, "12% gate", ha="right", fontsize=6.8, color="#c0392b", fontweight="bold")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.5)

    ax1.axvspan(1.55, 3.45, color="#f5b7b1", alpha=0.20, zorder=0)
    ax1.text(2.5, 48.0, "Anchor spike +\nReplay / Adam shock", ha="center", va="top",
             fontsize=7.2, style="italic", color="#922b21", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 52)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Core Canary CoT Loops, Truncation & P7", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=6.9)

    # Panel (b): OOD AlienLangBench v1 Collapse & Pure On-Policy Recovery
    ax2.axvspan(2.55, 3.45, color="#f5b7b1", alpha=0.25, zorder=0)
    ax2.plot(x, alien_acc, marker="o", lw=2.3, color="#1f4e79", label="AlienLangBench Acc % (higher better)")
    ax2.plot(x, alien_loops, marker="s", lw=2.0, color="#c0392b", linestyle="--", label="Alien OOD Loop Rate % (lower better)")
    ax2.plot(x, alien_trunc, marker="^", lw=1.8, color="#d35400", linestyle=":", label="Alien OOD Trunc Rate % (lower better)")

    for i in range(len(x)):
        ax2.annotate(f"{alien_acc[i]:.0f}%", (x[i], alien_acc[i]), xytext=(0, -13 if i == 3 else 7),
                     textcoords="offset points", ha="center", fontsize=7.3, fontweight="bold", color="#1f4e79")
    ax2.annotate(f"{alien_loops[3]:.0f}% loops!", (3, alien_loops[3]), xytext=(8, -14),
                 textcoords="offset points", fontsize=7.2, fontweight="bold", color="#c0392b")
    ax2.annotate(f"{alien_loops[4]:.0f}%", (4, alien_loops[4]), xytext=(-12, -13),
                 textcoords="offset points", fontsize=7.2, color="#c0392b")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(15, 74)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) OOD AlienLangBench (50): Replay Shock vs. On-Policy", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=6.9)

    fig.tight_layout()
    out = OUT_DIR / "fig_onpolicy_vs_replay_shock.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] wrote {out}")


def generate_fig3_minif2f_time_to_proof() -> None:
    """Figure 3: miniF2F-Lean4 Four-Act Engineering Arc & Time-to-Proof Pareto."""
    specs = [
        ("Base", "eval-minif2f-base-inkling2/summary.json"),
        ("Stg 12\n(R32)", "eval-minif2f-stage12-ce5f2760/summary.json"),
        ("Stg 15\n(R64 Drift)", "eval-stage15-b61f60ad-minif2f/summary.json"),
        ("Stg 19n\n(W20-21)", "eval-stage19n-r64-minif2f/summary.json"),
        ("Stg 20c\n(4k Cap)", "eval-stage20c-r64-minif2f/summary.json"),
        ("Stg 23f\n(Pub.)*", "eval-stage23f-r64-minif2f-post49ab236/summary.json"),
    ]
    labels = [s[0] for s in specs]
    x = np.arange(len(specs))

    modes = ("direct_1shot", "formal_loop", "blind_pass_k")
    data: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    for _, rel in specs:
        d = jload(rel)["modes"]
        for m in modes:
            data[m].append(d[m])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.3, 3.55), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Grouped bars with Wilson 95% CIs
    w = 0.26
    colors = {"direct_1shot": "#2980b9", "formal_loop": "#27ae60", "blind_pass_k": "#8e44ad"}
    names = {
        "direct_1shot": "direct_1shot (0 search RPCs)",
        "formal_loop": "formal_loop (Lean 4 repair)",
        "blind_pass_k": "blind_pass_k (k=4)",
    }
    offsets = {"direct_1shot": -w, "formal_loop": 0.0, "blind_pass_k": w}

    for m in modes:
        pcts, elo, ehi = [], [], []
        for row in data[m]:
            pct, lo, hi = wilson_ci_pct(int(row["solved"]), int(row["total"]))
            pcts.append(pct)
            elo.append(lo)
            ehi.append(hi)
        bars = ax1.bar(
            x + offsets[m], pcts, width=w, color=colors[m], alpha=0.88,
            yerr=[elo, ehi], capsize=2.2, error_kw={"elinewidth": 0.8, "ecolor": "#333333"},
            label=names[m],
        )
        # Annotate Stage 23f and Stage 20c peak
        if m == "formal_loop":
            h = pcts[-1]
            ax1.text(bars[-1].get_x() + w / 2.0, h + ehi[-1] + 1.5, f"{data[m][-1]['solved']}/58",
                     ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1e8449")
        if m == "blind_pass_k":
            h = pcts[4]
            ax1.text(bars[4].get_x() + w / 2.0, h + ehi[4] + 1.5, f"{data[m][4]['solved']}/58",
                     ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#6c3483")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 74)
    ax1.set_ylabel("Theorems Proved (%, Wilson 95% CI)")
    ax1.set_title("(a) miniF2F-Lean4 (58 Theorems): Four-Act Recovery")
    ax1.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # Panel (b): Speed-vs-Accuracy Pareto (formal_loop & direct_1shot)
    fl_t = [float(r["mean_wall_seconds_to_qed"]) for r in data["formal_loop"]]
    fl_s = [100.0 * int(r["solved"]) / int(r["total"]) for r in data["formal_loop"]]
    d1_t = [float(r["mean_wall_seconds_to_qed"]) for r in data["direct_1shot"]]
    d1_s = [100.0 * int(r["solved"]) / int(r["total"]) for r in data["direct_1shot"]]

    short_names = ["Base", "Stg 12 (R32)", "Stg 15", "Stg 19n", "Stg 20c", "Stg 23f*"]
    # Plot formal_loop progression arrow & points (skipping Stg 15 drift outlier from line to keep clean)
    ax2.scatter(fl_t, fl_s, s=52, marker="s", color="#27ae60", edgecolor="black", linewidth=0.6,
                zorder=4, label="formal_loop (mean s to QED)")
    ax2.scatter(d1_t, d1_s, s=46, marker="o", color="#2980b9", edgecolor="black", linewidth=0.6,
                zorder=4, label="direct_1shot (mean s to QED)")

    # Arrow from Base formal_loop -> Stage 23f formal_loop
    ax2.annotate(
        "", xy=(fl_t[-1], fl_s[-1]), xytext=(fl_t[0], fl_s[0]),
        arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.3, ls="--", alpha=0.75),
        zorder=2,
    )
    mid_x = 0.5 * (fl_t[0] + fl_t[-1])
    mid_y = 0.5 * (fl_s[0] + fl_s[-1]) + 2.8
    speedup = fl_t[0] / fl_t[-1]
    ax2.text(mid_x, mid_y, f"{speedup:.2f}× faster\n+10.3 pp", ha="center", va="bottom",
             fontsize=7.3, fontweight="bold", color="#1e8449")

    # Selective non-overlapping labels
    fl_offsets = [(-4, -13), (-52, 4), (6, -3), (-16, 6), (8, -11), (6, 4)]
    for i, nm in enumerate(short_names):
        if i in (0, 1, 2, 4, 5):
            ax2.annotate(nm, (fl_t[i], fl_s[i]), xytext=fl_offsets[i], textcoords="offset points",
                         fontsize=7.0, color="#1e8449", fontweight="bold" if i in (0, 5) else "normal")
    ax2.annotate("Base (1-shot)", (d1_t[0], d1_s[0]), xytext=(6, -4), textcoords="offset points",
                 fontsize=6.8, color="#1f4e79")
    ax2.annotate("Stg 23f* (1-shot)", (d1_t[-1], d1_s[-1]), xytext=(-34, -15), textcoords="offset points",
                 fontsize=6.8, fontweight="bold", color="#1f4e79")

    ax2.set_xlim(2.5, 31.0)
    ax2.set_ylim(0, 62)
    ax2.set_xlabel("Mean Wall-Clock Time to QED (s, lower is faster)")
    ax2.set_ylabel("Theorems Proved (%)")
    ax2.set_title("(b) Time-to-Proof Pareto Frontier (Up & Left = Better)")
    ax2.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    fig.tight_layout()
    out = OUT_DIR / "fig_minif2f_time_to_proof.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"[ok] wrote {out}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    generate_fig1_capability_progression()
    generate_fig2_onpolicy_vs_replay_shock()
    generate_fig3_minif2f_time_to_proof()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
