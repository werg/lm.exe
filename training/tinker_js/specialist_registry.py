#!/usr/bin/env python3
"""Canonical registry & audit dashboard for Futamura-26B (`lm.exe`) Specialist LoRAs.

Tracks every trained specialist anchored to the frozen rank-64 generalist (`Stage 23f`),
its compact Rank-16 residual safetensors (`ΔW_spec = W_spec - W_gen`), eval headline score,
and Tinker sampler / training-state prune hygiene in a single atomic `registry.json`.

CLI:
  python -m training.tinker_js.specialist_registry scan --root /mnt/external/lm-exe-specialists
  python -m training.tinker_js.specialist_registry show --root /mnt/external/lm-exe-specialists
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

FROZEN_GENERALIST_WEIGHTS = (
    "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/weights/stage17b-rl-final-000002"
)
FROZEN_GENERALIST_SAMPLER = (
    "tinker://cae132d7-a0d0-569f-a037-3902932456fd:train:0/sampler_weights/stage17b-rl-final-000002"
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_registry(root: Path) -> dict[str, Any]:
    reg_path = root / "registry.json"
    if not reg_path.is_file():
        return {
            "schema": "lm.exe.specialist-registry/1",
            "generalist_weights": FROZEN_GENERALIST_WEIGHTS,
            "generalist_sampler": FROZEN_GENERALIST_SAMPLER,
            "specialists": {},
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    return json.loads(reg_path.read_text(encoding="utf-8"))


def save_registry(root: Path, reg: dict[str, Any]) -> Path:
    reg["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    reg_path = root / "registry.json"
    _atomic_write_json(reg_path, reg)
    return reg_path


def extract_eval_headline(spec_dir: Path) -> dict[str, Any]:
    """Normalize heterogeneous evaluator `summary.json` files into one canonical headline dict."""
    for sub in ("eval-polyglot", "eval-minif2f", "eval-alien", "eval-tinker-num", "eval-bugres", "eval-psb", "eval"):
        sfile = spec_dir / sub / "summary.json"
        if not sfile.is_file():
            continue
        try:
            data = json.loads(sfile.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data.get("modes"), dict) and isinstance(data["modes"].get("formal_loop"), dict):
            fl = data["modes"]["formal_loop"]
            d1 = data["modes"].get("direct_1shot") if isinstance(data["modes"].get("direct_1shot"), dict) else {}
            bp = data["modes"].get("blind_pass_k") if isinstance(data["modes"].get("blind_pass_k"), dict) else {}
            rate = fl.get("pass_rate", fl.get("pass@k", fl.get("accuracy")))
            if rate is not None:
                return {
                    "eval_suite": sub,
                    "metric_name": "formal_loop_pass_rate",
                    "score": round(float(rate), 4),
                    "passed": int(fl.get("passed", fl.get("successes", 0))),
                    "total": int(fl.get("total", fl.get("problems", 0))),
                    "direct_1shot": d1.get("pass_rate", d1.get("accuracy")),
                    "blind_pass_k": bp.get("pass_rate", bp.get("pass@k", bp.get("accuracy"))),
                    "summary_path": str(sfile),
                }
        if isinstance(data.get("overall"), dict) and "task_accuracy" in data["overall"]:
            ov = data["overall"]
            return {
                "eval_suite": sub,
                "metric_name": "task_accuracy",
                "score": round(float(ov["task_accuracy"]), 4),
                "passed": int(ov.get("successes", 0)),
                "total": int(ov.get("executions", 0)),
                "summary_path": str(sfile),
            }
        if isinstance(data.get("overall"), dict) and "accuracy" in data["overall"]:
            ov = data["overall"]
            return {
                "eval_suite": sub,
                "metric_name": "accuracy",
                "score": round(float(ov["accuracy"]), 4),
                "passed": int(ov.get("passed", ov.get("successes", 0))),
                "total": int(ov.get("total", ov.get("executions", 0))),
                "errors": int(ov.get("errors", 0)),
                "summary_path": str(sfile),
            }
        if "pass_rate" in data:
            return {
                "eval_suite": sub,
                "metric_name": "pass_rate",
                "score": round(float(data["pass_rate"]), 4),
                "passed": int(data.get("passed", 0)),
                "total": int(data.get("total", 0)),
                "summary_path": str(sfile),
            }
        if "subtracks_beating_zero" in data:
            return {
                "eval_suite": sub,
                "metric_name": "subtracks_beating_zero",
                "score": float(data["subtracks_beating_zero"]),
                "passed": int(data["subtracks_beating_zero"]),
                "total": int(data.get("total_subtracks", 21)),
                "summary_path": str(sfile),
            }
        return {"eval_suite": sub, "metric_name": "raw", "score": None, "summary_path": str(sfile)}
    return {}


def infer_family_from_dir(spec_dir: Path, cfg: dict[str, Any] | None = None) -> str:
    if isinstance(cfg, dict):
        meta = cfg.get("_specialist_meta")
        if isinstance(meta, dict) and meta.get("family"):
            return str(meta["family"])
    name = spec_dir.name
    if name.startswith("spec-"):
        name = name[len("spec-") :]
    for suffix in ("-v1", "-v2", "-v3", "-v4"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.replace("-", "_")


def scan_specialist_dir(spec_dir: Path) -> dict[str, Any] | None:
    """Inspect one `spec-*` directory and build its canonical registry record."""
    if not spec_dir.is_dir():
        return None
    cfg_path = spec_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
    train_summary_path = spec_dir / "train" / "summary.json"
    if not train_summary_path.is_file():
        train_summary_path = spec_dir / "summary.json"
    summary = (
        json.loads(train_summary_path.read_text(encoding="utf-8"))
        if train_summary_path.is_file()
        else {}
    )
    residuals = sorted(spec_dir.glob("*residual*.safetensors"))
    residual_file = residuals[0] if residuals else None
    rep_files = sorted(spec_dir.glob("*residual*report*.json"))
    rep: dict[str, Any] = {}
    if rep_files:
        try:
            rep = json.loads(rep_files[0].read_text(encoding="utf-8"))
        except Exception:
            rep = {}

    family = infer_family_from_dir(spec_dir, cfg)
    meta = cfg.get("_specialist_meta") if isinstance(cfg.get("_specialist_meta"), dict) else {}
    sampler_ckpt = (
        summary.get("sampler_checkpoint")
        or summary.get("final_sampler_checkpoint")
        or summary.get("final_sampler_path")
    )
    train_ckpt = summary.get("training_checkpoint") or summary.get("final_training_checkpoint")
    energy_r16 = None
    if isinstance(rep.get("mean_energy_retained_by_rank"), dict):
        energy_r16 = rep["mean_energy_retained_by_rank"].get("16")

    eval_info = extract_eval_headline(spec_dir)
    return {
        "id": spec_dir.name,
        "family": family,
        "axis": meta.get("axis") or ("language" if family.startswith("lang_") else "capability"),
        "dir": str(spec_dir),
        "rl_steps": summary.get("rl_steps") or cfg.get("rl_steps"),
        "sampler_checkpoint": sampler_ckpt,
        "training_checkpoint": train_ckpt,
        "training_state_pruned": bool(rep.get("pruned_spec_ckpt", False)),
        "residual_file": str(residual_file) if residual_file else None,
        "residual_size_mb": round(residual_file.stat().st_size / (1024 * 1024), 1)
        if residual_file and residual_file.is_file()
        else None,
        "residual_rank": rep.get("target_rank", 16) if residual_file else None,
        "energy_retained_r16": energy_r16,
        "eval": eval_info,
    }


def scan_and_update_registry(root: Path) -> dict[str, Any]:
    reg = load_registry(root)
    specialists = reg.setdefault("specialists", {})
    for child in sorted(root.glob("spec-*")):
        rec = scan_specialist_dir(child)
        if rec is None:
            continue
        prev = specialists.get(rec["id"], {})
        # Preserve manually-recorded prune status if already True
        if prev.get("training_state_pruned") and not rec["training_state_pruned"]:
            rec["training_state_pruned"] = True
        specialists[rec["id"]] = rec
    save_registry(root, reg)
    return reg


def format_leaderboard_markdown(reg: dict[str, Any]) -> str:
    lines = [
        "# Futamura-26B (`lm.exe`) Specialist LoRA Leaderboard",
        "",
        "| Specialist | Family | Steps | Residual (MB) | R16 Energy | Eval | Sampler |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for sid, rec in sorted(reg.get("specialists", {}).items()):
        ev = rec.get("eval") or {}
        if ev.get("score") is not None:
            if ev.get("total"):
                ev_str = f"{ev['passed']}/{ev['total']} ({100.0 * float(ev['score']):.1f}%)" if float(ev["score"]) <= 1.0 else f"{ev['passed']}/{ev['total']}"
            else:
                ev_str = str(ev["score"])
        else:
            ev_str = "—"
        res_mb = f"{rec['residual_size_mb']:.0f}" if rec.get("residual_size_mb") else "—"
        en = f"{100.0 * float(rec['energy_retained_r16']):.1f}%" if rec.get("energy_retained_r16") else "—"
        sm = "ready" if rec.get("sampler_checkpoint") else "—"
        lines.append(
            f"| `{sid}` | `{rec.get('family')}` | {rec.get('rl_steps') or '—'} | {res_mb} | {en} | {ev_str} | {sm} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scan", "show"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path("/mnt/external/lm-exe-specialists"))
        p.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    reg = scan_and_update_registry(args.root) if args.cmd == "scan" else load_registry(args.root)
    if args.json:
        print(json.dumps(reg, indent=2))
    else:
        print(format_leaderboard_markdown(reg), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
