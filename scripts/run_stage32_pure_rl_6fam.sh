#!/usr/bin/env bash
set -euo pipefail
cd /home/werg/lm.exe
mkdir -p runs
exec >> /home/werg/lm.exe/runs/stage32-pure-rl-6fam.log 2>&1
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TINKER_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker)"
unset TINKER_AUX_API_KEY
PY=.venv-tinker/bin/python
MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free"

echo "[$(date -Is)] [stage32] Starting 3-step Pure-RL 6-Family Run from prod 23f (ALL 2-turn BugRes/specialize/fenced-lean LL & replay poison removed; replay_lr=2.5e-8 bs=8 every 2 steps; vloop=6/step across BugRes/specialize/numerical/PSB/Lean4; 23f-lineage delta ledger)..."
$PY -m tinker_js.stage17b_unified_rl \
  --config training/configs/inkling-v17-stage32-pure-rl-6fam.json

if [ -s runs/inkling-v17-stage32-pure-rl-6fam/distill_trajectories.jsonl ]; then
  rclone copyto runs/inkling-v17-stage32-pure-rl-6fam/distill_trajectories.jsonl \
    gdrive:chunky-lm-exe-transfer/stage32_pure_rl_6fam_distill_trajectories.jsonl || true
fi

CKPT=$($PY -c 'import json; d=json.load(open("runs/inkling-v17-stage32-pure-rl-6fam/summary.json")); print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or d["final_sampler_path"])')
echo "[$(date -Is)] [stage32] Saved sampler=$CKPT — running gentle Canary Gate v2 (conc=4)..."
$PY tools/eval-canary-gate.py \
  --label "inkling-v17-stage32-pure-rl-step3" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 4 \
  --output-dir "runs/eval-v17-stage32-pure-rl-canary-gate"

echo "[$(date -Is)] [stage32] Canary Gate v2 PASSED! Running FULL Apples-to-Apples External Suite (gentle conc=4)..."
$PY -u tools/eval-bug-resilience-v2.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode both --concurrency 4 --label "stage32-r64-pure-rl" --resume \
  --output-dir runs/eval-stage32-r64-bug-resilience-v2

$PY -u tools/eval-stage5-operators.py \
  --label "stage32-r64-pure-rl-engine1" \
  --model "$MODEL" --checkpoint "$CKPT" \
  --operators stage8a_numerical,specialize,futamura_f23 \
  --expanded --max-tokens 6144 --max-turns 24 --concurrency 4 --resume \
  --output-dir runs/eval-stage32-r64-engine1-specialize

$PY -u tools/eval-external-benchmarks.py \
  --label "stage32-r64-ext450" --model "$MODEL" --checkpoint "$CKPT" \
  --suites cruxeval_o,cruxeval_i,lcb_exec,humaneval_plus,mbpp_plus,math500,mmlu_pro \
  --limit 50 --suite-limits cruxeval_o=100,cruxeval_i=100 --concurrency 6 --resume \
  --output-dir runs/eval-stage32-r64-external450

$PY -u tools/eval-minif2f-time-to-proof.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode all --k 4 --max-turns 4 --concurrency 4 \
  --label "stage32-r64-pure-rl" --resume \
  --output-dir runs/eval-stage32-r64-minif2f

$PY -u tools/eval-promptable-software-bench.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --concurrency 4 --label "stage32-r64-pure-rl" --resume \
  --output-dir runs/eval-stage32-r64-promptable-software

$PY -u tools/eval-external-promotion-gate.py \
  --candidate-label "stage32-r64-pure-rl" \
  --candidate-canary runs/eval-v17-stage32-pure-rl-canary-gate/canary_gate.json \
  --candidate-external450 runs/eval-stage32-r64-external450/summary.json \
  --candidate-minif2f runs/eval-stage32-r64-minif2f/summary.json \
  --candidate-bugres runs/eval-stage32-r64-bug-resilience-v2/summary.json \
  --candidate-psb runs/eval-stage32-r64-promptable-software/summary.json \
  --candidate-engine1 runs/eval-stage32-r64-engine1-specialize/summary.json \
  --champion-label "stage23f-r64-prod-cae132d7-all-post49ab236" \
  --champion-canary runs/eval-v17-stage23f-leanmask-rl-canary-gate/canary_gate.json \
  --champion-external450 runs/eval-stage23f-cae132d7-external450/summary.json \
  --champion-minif2f runs/eval-stage23f-r64-minif2f-post49ab236/summary.json \
  --champion-bugres runs/eval-stage23f-r64-bug-resilience-v2-post49ab236/summary.json \
  --champion-psb runs/eval-stage23f-r64-promptable-software-post49ab236/summary.json \
  --champion-engine1 runs/eval-stage23f-r64-engine1-specialize-post49ab236/summary.json \
  --output-dir runs/eval-stage32-promotion-gate || true

cat runs/eval-stage32-promotion-gate/promotion_gate.md || true
echo "[$(date -Is)] [stage32] ALL STAGE 32 RL + FULL PROMOTION GATE COMPLETE!"
