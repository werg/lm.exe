#!/usr/bin/env bash
# Ready-to-launch Stage 16 Anti-Saturation + Loop-Breaker Rank-64 RL launcher.
# Starts from Stage 15B's final checkpoint (auto-read from runs/inkling-v17-stage15b-rank64-proof-patch-rl/summary.json,
# or override via STAGE15B_FINAL_WEIGHTS / STAGE15B_FINAL_SAMPLER).
# Do NOT launch while lm-exe-stage15b-rank64-rl.service is still active on Account A!
set -euo pipefail

cd "/home/werg/lm.exe"
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

DRY_RUN=""
REFRESH_CONFIG=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN="--dry-run" ;;
    --refresh-config) REFRESH_CONFIG=1 ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

STAGE15B_DIR="runs/inkling-v17-stage15b-rank64-proof-patch-rl"
STAGE15B_SUMMARY="$STAGE15B_DIR/summary.json"
STAGE15B_STATE="$STAGE15B_DIR/state.json"
STAGE15B_CONFIG="training/configs/inkling-v17-stage15b-rank64-proof-patch-rl.json"

STAGE16_DIR="runs/inkling-v17-stage16-antisat-rl"
STAGE16_CONFIG="training/configs/inkling-v17-stage16-antisat-rl.json"

if [ -z "${DRY_RUN}" ]; then
  if systemctl --user is-active --quiet lm-exe-stage15b-rank64-rl.service 2>/dev/null; then
    echo "[stage16-antisat-rl] REFUSING TO START: lm-exe-stage15b-rank64-rl.service is still active on Account A!" >&2
    exit 1
  fi
  export TINKER_API_KEY="$(tr -d '\r\n ' < "$HOME/tinker")"
  export TINKER_AUX_API_KEY="$(tr -d '\r\n ' < "$HOME/tinker2")"
fi

if [ ! -f "$STAGE16_CONFIG" ] || [ "$REFRESH_CONFIG" -eq 1 ]; then
  STAGE15B_WEIGHTS="${STAGE15B_FINAL_WEIGHTS:-}"
  STAGE15B_SAMPLER="${STAGE15B_FINAL_SAMPLER:-}"
  if [ -z "$STAGE15B_WEIGHTS" ]; then
    if [ ! -f "$STAGE15B_SUMMARY" ]; then
      echo "[stage16-antisat-rl] Missing $STAGE15B_SUMMARY (Stage 15B not finished yet). Set STAGE15B_FINAL_WEIGHTS to override." >&2
      exit 1
    fi
    STAGE15B_WEIGHTS="$(.venv-tinker/bin/python -c '
import json, pathlib
d = json.loads(pathlib.Path("runs/inkling-v17-stage15b-rank64-proof-patch-rl/summary.json").read_text())
print(d.get("final_training_checkpoint") or d.get("weights_checkpoint") or d.get("training_checkpoint") or "")
')"
    STAGE15B_SAMPLER="$(.venv-tinker/bin/python -c '
import json, pathlib
d = json.loads(pathlib.Path("runs/inkling-v17-stage15b-rank64-proof-patch-rl/summary.json").read_text())
print(d.get("final_sampler_checkpoint") or d.get("sampler_checkpoint") or "")
')"
  fi
  if [ -z "$STAGE15B_WEIGHTS" ]; then
    echo "[stage16-antisat-rl] Could not resolve Stage 15B final weights URI." >&2
    exit 1
  fi
  if [ -z "$STAGE15B_SAMPLER" ]; then
    STAGE15B_SAMPLER="${STAGE15B_WEIGHTS/\/weights\//\/sampler_weights\/}"
  fi
  .venv-tinker/bin/python - "$STAGE15B_CONFIG" "$STAGE16_CONFIG" "$STAGE15B_WEIGHTS" "$STAGE15B_SAMPLER" "$STAGE16_DIR" "$STAGE15B_STATE" <<'PY'
import json
import pathlib
import sys

src_cfg, dst_cfg, weights_uri, sampler_uri, out_dir, state_path = sys.argv[1:7]
cfg = json.loads(pathlib.Path(src_cfg).read_text(encoding="utf-8"))
cfg["initial_checkpoint"] = weights_uri
cfg["downstream_executor_checkpoint"] = sampler_uri
cfg["canary_gate"] = "runs/eval-v17-stage15b-rank64-rl-canary-gate/canary_gate.json"
cfg["output_dir"] = out_dir
cfg["rl_steps"] = 12
cfg["antisat_ema_threshold"] = 0.90
cfg["antisat_cap_weight"] = 0.05
cfg["weak_track_boost"] = 2.5
cfg["weak_track_ema_threshold"] = 0.25
cfg["init_track_stats_from"] = state_path
cfg["loop_penalty_scale"] = 1.75
cfg["mid_rollout_loop_guard"] = True
if isinstance(cfg.get("specialist_teacher_checkpoints"), dict):
    for k in ("source:stage5_specialize_vloop", "source:stage5_futamura_f23_vloop"):
        if k in cfg["specialist_teacher_checkpoints"]:
            cfg["specialist_teacher_checkpoints"][k] = sampler_uri
pathlib.Path(dst_cfg).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
print(f"[stage16-antisat-rl] wrote {dst_cfg} (init={weights_uri})")
PY
fi

mkdir -p "$STAGE16_DIR"

if [ ! -f "$STAGE16_DIR/summary.json" ]; then
  RESUME=""
  if [ -f "$STAGE16_DIR/state.json" ]; then
    RESUME="--resume"
  fi
  echo "[$(date -Iseconds)] [stage16-antisat-rl] Starting 12-step Anti-Saturation + Loop-Breaker Rank-64 RL (resume=${RESUME:-none}, dry_run=${DRY_RUN:-no})"
  .venv-tinker/bin/python -m tinker_js.stage17b_unified_rl \
    --config "$STAGE16_CONFIG" \
    --antisat-ema-threshold 0.90 \
    --antisat-cap-weight 0.05 \
    --weak-track-boost 2.5 \
    --weak-track-ema-threshold 0.25 \
    --init-track-stats-from "$STAGE15B_STATE" \
    --loop-penalty-scale 1.75 \
    --mid-rollout-loop-guard \
    $RESUME $DRY_RUN
fi

if [ -n "${DRY_RUN}" ]; then
  exit 0
fi

FINAL_CKPT="$(.venv-tinker/bin/python -c '
import json, pathlib
p = pathlib.Path("runs/inkling-v17-stage16-antisat-rl/summary.json")
if not p.is_file():
    print("")
else:
    d = json.loads(p.read_text())
    print(d.get("final_sampler_checkpoint") or d.get("sampler_checkpoint") or "")
')"
if [ ! -f "runs/eval-v17-stage16-antisat-rl-canary-gate/canary_gate.json" ] && [ -n "$FINAL_CKPT" ]; then
  echo "[$(date -Iseconds)] [stage16-antisat-rl] Running mandatory 9/9 Canary Gate v2 on $FINAL_CKPT"
  .venv-tinker/bin/python tools/eval-canary-gate.py \
    --label "inkling-v17-stage16-antisat-rl-final" \
    --checkpoint "$FINAL_CKPT" \
    --phase rl --allow-state-note --include-stage6-canary --include-stage7-8a-canary \
    --concurrency 10 \
    --output-dir "runs/eval-v17-stage16-antisat-rl-canary-gate" || true
fi
