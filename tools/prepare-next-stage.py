#!/usr/bin/env python3
"""End-of-Stage Flywheel & Next-Stage Launcher Generator for Futamura-26B (Stages 8B -> 9 -> 10 -> 11 -> 12 -> 13 -> 14).

Given a completed RL stage (`stage8b`, `stage9`, `stage10`, `stage11`, `stage12`, `stage13`, `stage14`):
  1. Filters the stage's `distill_trajectories.jsonl` through `tools/filter-zero-loop-sft.py`
     (`--max-top-line 3 --max-chars 10000`) into `runs/<stage>-ultra-concise-pools/<stage>_distill_uc.jsonl`.
  2. Rebuilds the fresh `Pass@k=0%`-prioritized, zero-loop `prefix_repair_ll.jsonl` for the NEXT stage
     via `tools/build-onpolicy-prefix-repair-ll.py`.
  3. Stamps the resolved champion checkpoint URIs (`weights` + `sampler_weights`) into:
       - the current stage's Zero-Loop Champion Polish config & systemd-capped launcher script, and/or
       - the next stage's RL config & systemd-capped launcher script (`MemoryHigh=3G`, `MemoryMax=4.5G`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGE_SPEC: dict[str, dict[str, Any]] = {
    "stage8b": {
        "rl_dir": "runs/inkling-v17-stage8b-frontier-stretch-rl",
        "uc_dir": "runs/stage8b-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage8b-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage8b-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage8b-champion-polish-canary-gate",
        "next_stage": "stage9",
        "next_prefix_dir": "runs/stage9-onpolicy-prefix-repair",
        "next_rl_config": "training/configs/inkling-v17-stage9-hard-frontier-rl.json",
        "next_rl_dir": "runs/inkling-v17-stage9-hard-frontier-rl",
        "next_rl_gate_dir": "runs/eval-v17-stage9-hard-frontier-rl-canary-gate",
        "max_prefix_rows": 800,
    },
    "stage9": {
        "rl_dir": "runs/inkling-v17-stage9-hard-frontier-rl",
        "uc_dir": "runs/stage9-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage9-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage9-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage9-champion-polish-canary-gate",
        "next_stage": "stage10",
        "next_prefix_dir": "runs/stage10-onpolicy-prefix-repair",
        "next_rl_config": "training/configs/inkling-v17-stage10-compositional-coro-rl.json",
        "next_rl_dir": "runs/inkling-v17-stage10-compositional-coro-rl",
        "next_rl_gate_dir": "runs/eval-v17-stage10-compositional-coro-rl-canary-gate",
        "max_prefix_rows": 880,
    },
    "stage10": {
        "rl_dir": "runs/inkling-v17-stage10-compositional-coro-rl",
        "uc_dir": "runs/stage10-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage10-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage10-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage10-champion-polish-canary-gate",
        "next_stage": "stage11",
        "next_prefix_dir": "runs/stage11-onpolicy-prefix-repair",
        "next_rl_config": "training/configs/inkling-v17-stage11-extreme-stretch-rl.json",
        "next_rl_dir": "runs/inkling-v17-stage11-extreme-stretch-rl",
        "next_rl_gate_dir": "runs/eval-v17-stage11-extreme-stretch-rl-canary-gate",
        "max_prefix_rows": 960,
    },
    "stage11": {
        "rl_dir": "runs/inkling-v17-stage11-extreme-stretch-rl",
        "uc_dir": "runs/stage11-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage11-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage11-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage11-champion-polish-canary-gate",
        "next_stage": "stage12",
        "next_prefix_dir": "runs/stage12-onpolicy-prefix-repair",
        "next_rl_config": "training/configs/inkling-v17-stage12-copyleft-giants-rl.json",
        "next_rl_dir": "runs/inkling-v17-stage12-copyleft-giants-rl",
        "next_rl_gate_dir": "runs/eval-v17-stage12-copyleft-giants-rl-canary-gate",
        "max_prefix_rows": 1040,
    },
    "stage12": {
        "rl_dir": "runs/inkling-v17-stage12-copyleft-giants-rl",
        "uc_dir": "runs/stage12-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage12-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage12-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage12-champion-polish-canary-gate",
        "next_stage": "stage13",
        "next_prefix_dir": "runs/stage13-onpolicy-prefix-repair",
        "next_rl_config": "training/configs/inkling-v17-stage13-faster-than-classical-rl.json",
        "next_rl_dir": "runs/inkling-v17-stage13-faster-than-classical-rl",
        "next_rl_gate_dir": "runs/eval-v17-stage13-faster-than-classical-rl-canary-gate",
        "max_prefix_rows": 1120,
    },
    "stage13": {
        "rl_dir": "runs/inkling-v17-stage13-faster-than-classical-rl",
        "uc_dir": "runs/stage13-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage13-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage13-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage13-champion-polish-canary-gate",
        "next_stage": "stage14",
        "next_prefix_dir": "runs/stage14-onpolicy-prefix-repair",
        "next_rl_config": "training/configs/inkling-v17-stage14-closing-consolidation-rl.json",
        "next_rl_dir": "runs/inkling-v17-stage14-closing-consolidation-rl",
        "next_rl_gate_dir": "runs/eval-v17-stage14-closing-consolidation-rl-canary-gate",
        "max_prefix_rows": 1200,
    },
    "stage14": {
        "rl_dir": "runs/inkling-v17-stage14-closing-consolidation-rl",
        "uc_dir": "runs/stage14-ultra-concise-pools",
        "polish_config": "training/configs/inkling-v17-stage14-champion-polish.json",
        "polish_dir": "runs/inkling-v17-stage14-champion-polish",
        "polish_gate_dir": "runs/eval-v17-stage14-champion-polish-canary-gate",
        "next_stage": None,
        "next_prefix_dir": None,
        "next_rl_config": None,
        "next_rl_dir": None,
        "next_rl_gate_dir": None,
        "max_prefix_rows": 1200,
    },
}


def render_polish_runner_script(
    stage: str,
    polish_config_rel: str,
    polish_dir_rel: str,
    gate_dir_rel: str,
    *,
    final_step: int = 6,
) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
cd "{REPO_ROOT}"
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
if [ -f "$HOME/tinker" ] && [ -z "${{TINKER_API_KEY:-}}" ]; then
  export TINKER_API_KEY="$(cat "$HOME/tinker" | tr -d '\\r\\n' | sed 's/^[^=]*=//')"
fi
if [ -f "$HOME/tinker2" ] && [ -z "${{TINKER_AUX_API_KEY:-}}" ]; then
  export TINKER_AUX_API_KEY="$(cat "$HOME/tinker2" | tr -d '\\r\\n' | sed 's/^[^=]*=//')"
fi
echo 500 > /proc/self/oom_score_adj 2>/dev/null || true

if [ ! -f "{polish_dir_rel}/summary.json" ]; then
  while true; do
    AVAIL_MB="$(awk '/MemAvailable:/ {{print int($2/1024)}}' /proc/meminfo 2>/dev/null || echo 4096)"
    if [ "$AVAIL_MB" -ge 3200 ]; then
      break
    fi
    echo "[$(date -Iseconds)] [{stage}-polish] Waiting for host MemAvailable >= 3200 MB (now ${{AVAIL_MB}} MB)..."
    sleep 30
  done
  .venv-tinker/bin/python -m tinker_js.multimodal_stage17 \\
    --config "{polish_config_rel}"
else
  echo "[{stage}-polish] Training already completed ({polish_dir_rel}/summary.json exists); skipping training."
fi

FINAL_CKPT="$(.venv-tinker/bin/python -c '
import json, pathlib
p = pathlib.Path("{polish_dir_rel}/summary.json")
d = json.loads(p.read_text())
print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or "")
')"
if [ ! -f "{gate_dir_rel}/canary_gate.json" ]; then
  echo "[{stage}-polish] Running mandatory Canary Gate v2 on $FINAL_CKPT"
  GATE_RC=0
  .venv-tinker/bin/python tools/eval-canary-gate.py \\
    --label "inkling-v17-{stage}-champion-polish-step{final_step}" \\
    --checkpoint "$FINAL_CKPT" \\
    --phase rl \\
    --allow-state-note \\
    --include-stage6-canary \\
    --include-stage7-8a-canary \\
    --concurrency 10 \\
    --output-dir "{gate_dir_rel}" || GATE_RC=$?
  if [ ! -f "{gate_dir_rel}/canary_gate.json" ]; then
    echo "[{stage}-polish] Canary Gate crashed before writing canary_gate.json (exit=$GATE_RC)"
    exit "$GATE_RC"
  fi
  echo "[{stage}-polish] Canary Gate v2 finished cleanly (verdict exit=$GATE_RC; report at {gate_dir_rel}/canary_gate.md)"
else
  echo "[{stage}-polish] Canary Gate report already exists ({gate_dir_rel}/canary_gate.json); done."
fi
"""


def render_rl_runner_script(
    stage: str,
    rl_config_rel: str,
    rl_dir_rel: str,
    gate_dir_rel: str,
) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
cd "{REPO_ROOT}"
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
if [ -f "$HOME/tinker" ] && [ -z "${{TINKER_API_KEY:-}}" ]; then
  export TINKER_API_KEY="$(cat "$HOME/tinker" | tr -d '\\r\\n' | sed 's/^[^=]*=//')"
fi
if [ -f "$HOME/tinker2" ] && [ -z "${{TINKER_AUX_API_KEY:-}}" ]; then
  export TINKER_AUX_API_KEY="$(cat "$HOME/tinker2" | tr -d '\\r\\n' | sed 's/^[^=]*=//')"
fi
echo 500 > /proc/self/oom_score_adj 2>/dev/null || true

if [ ! -f "{rl_dir_rel}/summary.json" ]; then
  RL_OK=0
  for attempt in 1 2 3 4 5 6; do
    while true; do
      AVAIL_MB="$(awk '/MemAvailable:/ {{print int($2/1024)}}' /proc/meminfo 2>/dev/null || echo 4096)"
      if [ "$AVAIL_MB" -ge 3200 ]; then
        break
      fi
      echo "[$(date -Iseconds)] [{stage}-rl] Waiting for host MemAvailable >= 3200 MB (now ${{AVAIL_MB}} MB)..."
      sleep 30
    done
    RESUME=""
    if [ -f "{rl_dir_rel}/state.json" ]; then
      RESUME="--resume"
    fi
    echo "[$(date -Iseconds)] [{stage}-rl] Attempt $attempt/6 (resume=${{RESUME:-none}})"
    if .venv-tinker/bin/python -m tinker_js.stage17b_unified_rl --config "{rl_config_rel}" $RESUME; then
      RL_OK=1
      break
    fi
    echo "[$(date -Iseconds)] [{stage}-rl] Attempt $attempt failed; retrying in 30s..."
    sleep 30
  done
  if [ "$RL_OK" -ne 1 ]; then
    echo "[{stage}-rl] Exhausted 6 attempts without completing RL."
    exit 1
  fi
else
  echo "[{stage}-rl] RL training already completed ({rl_dir_rel}/summary.json exists); skipping RL."
fi

FINAL_CKPT="$(.venv-tinker/bin/python -c '
import json, pathlib
p = pathlib.Path("{rl_dir_rel}/summary.json")
d = json.loads(p.read_text())
print(d.get("final_sampler_checkpoint") or d.get("sampler_checkpoint") or "")
')"
if [ ! -f "{gate_dir_rel}/canary_gate.json" ]; then
  echo "[{stage}-rl] Running mandatory Canary Gate v2 on $FINAL_CKPT"
  GATE_RC=0
  .venv-tinker/bin/python tools/eval-canary-gate.py \\
    --label "inkling-v17-{stage}-rl-final" \\
    --checkpoint "$FINAL_CKPT" \\
    --phase rl \\
    --allow-state-note \\
    --include-stage6-canary \\
    --include-stage7-8a-canary \\
    --concurrency 10 \\
    --output-dir "{gate_dir_rel}" || GATE_RC=$?
  if [ ! -f "{gate_dir_rel}/canary_gate.json" ]; then
    echo "[{stage}-rl] Canary Gate crashed before writing canary_gate.json (exit=$GATE_RC)"
    exit "$GATE_RC"
  fi
  echo "[{stage}-rl] Canary Gate v2 finished cleanly (verdict exit=$GATE_RC; report at {gate_dir_rel}/canary_gate.md)"
else
  echo "[{stage}-rl] Canary Gate report already exists ({gate_dir_rel}/canary_gate.json); done."
fi
"""


def update_checkpoint_fields(
    config_path: Path,
    *,
    weights_uri: str | None = None,
    sampler_uri: str | None = None,
    canary_gate_rel: str | None = None,
) -> dict[str, Any]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if weights_uri:
        cfg["initial_checkpoint"] = weights_uri
    if canary_gate_rel and "canary_gate" in cfg:
        cfg["canary_gate"] = canary_gate_rel
    if sampler_uri:
        if "downstream_executor_checkpoint" in cfg:
            cfg["downstream_executor_checkpoint"] = sampler_uri
        specs = cfg.get("specialist_teacher_checkpoints")
        if isinstance(specs, dict):
            for k in ("source:stage5_specialize_vloop", "source:stage5_futamura_f23_vloop"):
                if k in specs:
                    specs[k] = sampler_uri
    config_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=sorted(STAGE_SPEC.keys()))
    ap.add_argument("--rl-weights-uri", default=None, help="Finished RL training weights URI for polish config")
    ap.add_argument("--champion-weights-uri", default=None, help="Gated Polish champion weights URI for NEXT stage RL")
    ap.add_argument("--champion-sampler-uri", default=None, help="Gated Polish champion sampler URI for NEXT stage RL")
    ap.add_argument("--skip-filter", action="store_true")
    ap.add_argument("--skip-prefix-repair", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    spec = STAGE_SPEC[args.stage]
    py_bin = str(REPO_ROOT / ".venv-tinker/bin/python")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"}

    # 1. Zero-loop filter finished stage's distill trajectories (uc <=3/10k, ultrashort <=2/7.5k, strict top1 <=1/6k)
    distill_src = REPO_ROOT / spec["rl_dir"] / "distill_trajectories.jsonl"
    uc_dst = REPO_ROOT / spec["uc_dir"] / f"{args.stage}_distill_uc.jsonl"
    us_dst = REPO_ROOT / spec["uc_dir"] / f"{args.stage}_distill_ultrashort.jsonl"
    top1_dst = REPO_ROOT / spec["uc_dir"] / f"{args.stage}_distill_top1.jsonl"
    if not args.skip_filter and distill_src.is_file():
        for dst_path, mtl, mch in ((uc_dst, "3", "10000"), (us_dst, "2", "7500"), (top1_dst, "1", "6000")):
            cmd = [
                py_bin,
                str(REPO_ROOT / "tools/filter-zero-loop-sft.py"),
                "--src",
                str(distill_src),
                "--dst",
                str(dst_path),
                "--max-top-line",
                mtl,
                "--max-chars",
                mch,
            ]
            print(f"[{'DRY-RUN' if args.dry_run else 'EXEC'}] {' '.join(cmd)}")
            if not args.dry_run:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)

    # 2. Rebuild Pass@k=0% prefix-repair pool for the next stage
    if not args.skip_prefix_repair and spec["next_prefix_dir"]:
        cmd = [
            py_bin,
            str(REPO_ROOT / "tools/build-onpolicy-prefix-repair-ll.py"),
            "--out-dir",
            spec["next_prefix_dir"],
            "--suite-name",
            f"{spec['next_stage']}-onpolicy-prefix-repair",
            "--max-total-rows",
            str(spec["max_prefix_rows"]),
        ]
        print(f"[{'DRY-RUN' if args.dry_run else 'EXEC'}] {' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=True)

    # 3. Update Polish config & write RAM-capped launcher
    polish_cfg_path = REPO_ROOT / spec["polish_config"]
    if polish_cfg_path.is_file():
        if args.rl_weights_uri and not args.dry_run:
            update_checkpoint_fields(polish_cfg_path, weights_uri=args.rl_weights_uri)
        p_cfg = json.loads(polish_cfg_path.read_text(encoding="utf-8"))
        polish_runner = REPO_ROOT / spec["polish_dir"] / f"run_{args.stage}_polish.sh"
        script = render_polish_runner_script(
            args.stage,
            spec["polish_config"],
            spec["polish_dir"],
            spec["polish_gate_dir"],
            final_step=int(p_cfg.get("total_steps", 6)),
        )
        if not args.dry_run:
            polish_runner.parent.mkdir(parents=True, exist_ok=True)
            polish_runner.write_text(script, encoding="utf-8")
            polish_runner.chmod(0o755)
        print(
            f"[READY] Polish launcher: setsid -f systemd-run --user --scope "
            f"--unit=lm-exe-{args.stage}-polish -p MemoryHigh=3G -p MemoryMax=4.5G "
            f"bash -c 'exec bash {polish_runner} </dev/null >> {REPO_ROOT / spec['polish_dir'] / 'runner.log'} 2>&1'"
        )

    # 4. Update NEXT stage RL config & write RAM-capped launcher
    if spec["next_rl_config"]:
        next_cfg_path = REPO_ROOT / spec["next_rl_config"]
        if next_cfg_path.is_file():
            if (args.champion_weights_uri or args.champion_sampler_uri) and not args.dry_run:
                update_checkpoint_fields(
                    next_cfg_path,
                    weights_uri=args.champion_weights_uri,
                    sampler_uri=args.champion_sampler_uri,
                    canary_gate_rel=f"{spec['polish_gate_dir']}/canary_gate.json",
                )
            rl_runner = REPO_ROOT / spec["next_rl_dir"] / f"run_{spec['next_stage']}_rl.sh"
            rl_script = render_rl_runner_script(
                spec["next_stage"],
                spec["next_rl_config"],
                spec["next_rl_dir"],
                spec["next_rl_gate_dir"],
            )
            if not args.dry_run:
                rl_runner.parent.mkdir(parents=True, exist_ok=True)
                rl_runner.write_text(rl_script, encoding="utf-8")
                rl_runner.chmod(0o755)
            print(
                f"[READY] Next RL launcher: setsid -f systemd-run --user --scope "
                f"--unit=lm-exe-{spec['next_stage']}-rl -p MemoryHigh=3G -p MemoryMax=4.5G "
                f"bash -c 'exec bash {rl_runner} </dev/null >> {REPO_ROOT / spec['next_rl_dir'] / 'runner.log'} 2>&1'"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
