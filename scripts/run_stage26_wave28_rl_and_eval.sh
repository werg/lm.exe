#!/usr/bin/env bash
set -euo pipefail
cd /home/werg/lm.exe
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TINKER_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker | sed 's/^[^=]*=//')"
export TINKER_AUX_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker2 | sed 's/^[^=]*=//')"
PY=.venv-tinker/bin/python
MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free"

echo "[$(date -Is)] [stage26-wave28-rl] Starting 4-step Stage 26 from Stage 25 (4bd93807, P1=62.5%, P4=58.3%) + Wave 28 (48 Mathlib4 + 30 real OSS Bridge + 8 SciPy/NumPy/Gonum/Nalgebra) + boosted Wave34 retention (rl_lr=5e-8, ref_kl=0.75, seed=2600) on Account A..."
$PY -m tinker_js.stage17b_unified_rl \
  --config training/configs/inkling-v17-stage26-wave28-rl.json

if [ -s runs/inkling-v17-stage26-wave28-rl/distill_trajectories.jsonl ]; then
  rclone copyto runs/inkling-v17-stage26-wave28-rl/distill_trajectories.jsonl \
    gdrive:chunky-lm-exe-transfer/stage26_wave28_rl_distill_trajectories.jsonl || true
fi

CKPT=$(python3 -c 'import json; d=json.load(open("runs/inkling-v17-stage26-wave28-rl/summary.json")); print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or d["final_sampler_path"])')
echo "[$(date -Is)] [stage26-wave28-rl] Saved sampler=$CKPT — running mandatory 9/9 Canary Gate v2 (clean P1)..."
$PY tools/eval-canary-gate.py \
  --label "inkling-v17-stage26-wave28-rl-step4" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 10 \
  --output-dir "runs/eval-v17-stage26-wave28-rl-canary-gate"

echo "[$(date -Is)] [stage26-wave28-rl] Canary Gate v2 PASSED! Running Untouched External Benchmarks (BugRes v2 -> miniF2F-Lean4 -> PSB -> Engine 1/specialize)..."
$PY -u tools/eval-bug-resilience-v2.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode both --concurrency 6 --label "stage26-r64-wave28-rl" --resume \
  --output-dir runs/eval-stage26-r64-bug-resilience-v2

$PY -u tools/eval-minif2f-time-to-proof.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode all --k 4 --max-turns 4 --concurrency 6 \
  --label "stage26-r64-wave28-rl" --resume \
  --output-dir runs/eval-stage26-r64-minif2f

$PY -u tools/eval-promptable-software-bench.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --concurrency 6 --label "stage26-r64-wave28-rl" --resume \
  --output-dir runs/eval-stage26-r64-promptable-software

$PY -u tools/eval-stage5-operators.py \
  --label "stage26-r64-wave28-engine1-specialize" \
  --model "$MODEL" --checkpoint "$CKPT" \
  --operators stage8a_numerical,specialize,futamura_f23 \
  --expanded --max-tokens 6144 --max-turns 24 --concurrency 8 --resume \
  --output-dir runs/eval-stage26-r64-engine1-specialize

echo "[$(date -Is)] [stage26-wave28-rl] ALL STAGE 26 RL + CANARY GATE + FRONTIER BENCHMARKS COMPLETE!"
