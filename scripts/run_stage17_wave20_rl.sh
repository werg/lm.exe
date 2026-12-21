#!/usr/bin/env bash
set -euo pipefail
cd /home/werg/lm.exe
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TINKER_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker | sed 's/^[^=]*=//')"
export TINKER_AUX_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker2 | sed 's/^[^=]*=//')"
echo 500 > /proc/self/oom_score_adj 2>/dev/null || true

OUT_DIR="runs/inkling-v17-stage17-wave20-rl"
RESUME_FLAG=""
if [ -f "${OUT_DIR}/state.json" ]; then
  RESUME_FLAG="--resume"
fi

echo "[$(date -Is)] [stage17-wave20-rl] Starting Stage 17 Wave-20 Frontier Stretch RL (16 steps, Rank-64 from d89cd714, resume=${RESUME_FLAG:-none})..."
.venv-tinker/bin/python -m tinker_js.stage17b_unified_rl \
  --config training/configs/inkling-v17-stage17-wave20-rl.json \
  ${RESUME_FLAG}

CKPT=$(python3 -c 'import json; d=json.load(open("runs/inkling-v17-stage17-wave20-rl/summary.json")); print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or d["final_sampler_path"])')
echo "[$(date -Is)] [stage17-wave20-rl] RL complete! sampler=$CKPT — running raw Canary Gate v2..."
GATE_RC=0
.venv-tinker/bin/python tools/eval-canary-gate.py \
  --label "inkling-v17-stage17-wave20-rl-step16" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 10 \
  --output-dir "runs/eval-v17-stage17-wave20-rl-canary-gate" || GATE_RC=$?
echo "[$(date -Is)] [stage17-wave20-rl] Raw Canary Gate v2 finished (exit=$GATE_RC)"
exit 0
