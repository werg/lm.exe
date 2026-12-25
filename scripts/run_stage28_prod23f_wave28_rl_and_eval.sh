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

echo "[$(date -Is)] [stage28-prod23f-wave28] Starting 4-step Stage 28 directly from PROD 23f (cae132d7, pub=True) on 121 unseen real-world OSS Wave 28 tasks + balanced BugRes/PSB/Lean4/Engine1 preservation (rl_lr=4.5e-8, ref_kl=0.85, seed=2800) on Account A..."
$PY -m tinker_js.stage17b_unified_rl \
  --config training/configs/inkling-v17-stage28-prod23f-wave28-rl.json

if [ -s runs/inkling-v17-stage28-prod23f-wave28-rl/distill_trajectories.jsonl ]; then
  rclone copyto runs/inkling-v17-stage28-prod23f-wave28-rl/distill_trajectories.jsonl \
    gdrive:chunky-lm-exe-transfer/stage28_prod23f_wave28_distill_trajectories.jsonl || true
fi

CKPT=$(python3 -c 'import json; d=json.load(open("runs/inkling-v17-stage28-prod23f-wave28-rl/summary.json")); print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or d["final_sampler_path"])')
echo "[$(date -Is)] [stage28-prod23f-wave28] Saved sampler=$CKPT — running mandatory 9/9 Canary Gate v2..."
$PY tools/eval-canary-gate.py \
  --label "inkling-v17-stage28-prod23f-wave28-step4" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 10 \
  --output-dir "runs/eval-v17-stage28-prod23f-wave28-canary-gate"

echo "[$(date -Is)] [stage28-prod23f-wave28] Canary Gate v2 PASSED! Running FULL External Suite (External 450 -> BugRes v2 -> miniF2F -> PSB -> Engine 1 -> Promotion Gate)..."
$PY -u tools/eval-external-benchmarks.py \
  --label "stage28-r64-ext450" --model "$MODEL" --checkpoint "$CKPT" \
  --suites cruxeval_o,cruxeval_i,lcb_exec,humaneval_plus,mbpp_plus,math500,mmlu_pro \
  --limit 50 --suite-limits cruxeval_o=100,cruxeval_i=100 --concurrency 12 --resume \
  --output-dir runs/eval-stage28-r64-external450

$PY -u tools/eval-bug-resilience-v2.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode both --concurrency 6 --label "stage28-r64-prod23f-wave28" --resume \
  --output-dir runs/eval-stage28-r64-bug-resilience-v2

$PY -u tools/eval-minif2f-time-to-proof.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode all --k 4 --max-turns 4 --concurrency 6 \
  --label "stage28-r64-prod23f-wave28" --resume \
  --output-dir runs/eval-stage28-r64-minif2f

$PY -u tools/eval-promptable-software-bench.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --concurrency 6 --label "stage28-r64-prod23f-wave28" --resume \
  --output-dir runs/eval-stage28-r64-promptable-software

$PY -u tools/eval-stage5-operators.py \
  --label "stage28-r64-prod23f-wave28-engine1-specialize" \
  --model "$MODEL" --checkpoint "$CKPT" \
  --operators stage8a_numerical,specialize,futamura_f23 \
  --expanded --max-tokens 6144 --max-turns 24 --concurrency 8 --resume \
  --output-dir runs/eval-stage28-r64-engine1-specialize

$PY -u tools/eval-external-promotion-gate.py \
  --candidate-label "stage28-r64-prod23f-wave28" \
  --candidate-canary runs/eval-v17-stage28-prod23f-wave28-canary-gate/canary_gate.json \
  --candidate-external450 runs/eval-stage28-r64-external450/summary.json \
  --candidate-minif2f runs/eval-stage28-r64-minif2f/summary.json \
  --candidate-bugres runs/eval-stage28-r64-bug-resilience-v2/summary.json \
  --candidate-psb runs/eval-stage28-r64-promptable-software/summary.json \
  --candidate-engine1 runs/eval-stage28-r64-engine1-specialize/summary.json \
  --champion-label "stage23f-r64-prod-cae132d7" \
  --champion-canary runs/eval-v17-stage23f-leanmask-rl-canary-gate/canary_gate.json \
  --champion-external450 runs/eval-stage23f-cae132d7-external450/summary.json \
  --champion-minif2f runs/eval-stage23f-r64-minif2f/summary.json \
  --champion-bugres runs/eval-stage23f-r64-bug-resilience-v2/summary.json \
  --champion-psb runs/eval-stage23f-r64-promptable-software/summary.json \
  --champion-engine1 runs/eval-stage23f-r64-engine1-specialize/summary.json \
  --output-dir runs/eval-stage28-promotion-gate || true

echo "[$(date -Is)] [stage28-prod23f-wave28] ALL STAGE 28 RL + FULL PROMOTION GATE COMPLETE!"
