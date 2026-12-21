#!/usr/bin/env bash
set -euo pipefail
cd /home/werg/lm.exe
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TINKER_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker | sed 's/^[^=]*=//')"
export TINKER_AUX_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker2 | sed 's/^[^=]*=//')"
echo 500 > /proc/self/oom_score_adj 2>/dev/null || true

echo "[$(date -Is)] [stage16b-polish] Starting Stage 16b Rank-64 Champion Polish (36 steps, lr=1.4e-6)..."
.venv-tinker/bin/python -m tinker_js.multimodal_stage17 \
  --config training/configs/inkling-v17-stage16b-champion-polish.json

CKPT=$(python3 -c 'import json; d=json.load(open("runs/inkling-v17-stage16b-champion-polish/summary.json")); print(d["sampler_checkpoint"])')
echo "[$(date -Is)] [stage16b-polish] Training complete! sampler_checkpoint=$CKPT — running mandatory 9/9 Canary Gate v2..."
GATE_RC=0
.venv-tinker/bin/python tools/eval-canary-gate.py \
  --label "inkling-v17-stage16b-champion-polish-step36" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 10 \
  --output-dir "runs/eval-v17-stage16b-champion-polish-canary-gate" || GATE_RC=$?
echo "[$(date -Is)] [stage16b-polish] Canary Gate v2 finished (exit=$GATE_RC)"
exit $GATE_RC
