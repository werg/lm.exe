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

echo "[$(date -Is)] [stage27-recovery] Starting 3-step Stage 27 from Stage 26 (e185e4f7: Ext450 90.89%, Engine1 41.6%, miniF2F loop 53.5%) recovering BugRes A-D bold-healing + PSB + 1-shot Lean4 (rl_lr=4e-8, ref_kl=0.80, seed=2700) on Account A..."
$PY -m tinker_js.stage17b_unified_rl \
  --config training/configs/inkling-v17-stage27-bugres-psb-recovery-rl.json

if [ -s runs/inkling-v17-stage27-bugres-psb-recovery-rl/distill_trajectories.jsonl ]; then
  rclone copyto runs/inkling-v17-stage27-bugres-psb-recovery-rl/distill_trajectories.jsonl \
    gdrive:chunky-lm-exe-transfer/stage27_bugres_psb_recovery_distill_trajectories.jsonl || true
fi

CKPT=$(python3 -c 'import json; d=json.load(open("runs/inkling-v17-stage27-bugres-psb-recovery-rl/summary.json")); print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or d["final_sampler_path"])')
echo "[$(date -Is)] [stage27-recovery] Saved sampler=$CKPT — running mandatory 9/9 Canary Gate v2..."
$PY tools/eval-canary-gate.py \
  --label "inkling-v17-stage27-recovery-step3" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 10 \
  --output-dir "runs/eval-v17-stage27-recovery-canary-gate"

echo "[$(date -Is)] [stage27-recovery] Canary Gate v2 PASSED! Running FULL External Suite (External 450 -> BugRes v2 -> miniF2F -> PSB -> Engine 1 -> Promotion Gate)..."
$PY -u tools/eval-external-benchmarks.py \
  --label "stage27-r64-ext450" --model "$MODEL" --checkpoint "$CKPT" \
  --suites cruxeval_o,cruxeval_i,lcb_exec,humaneval_plus,mbpp_plus,math500,mmlu_pro \
  --limit 50 --suite-limits cruxeval_o=100,cruxeval_i=100 --concurrency 12 --resume \
  --output-dir runs/eval-stage27-r64-external450

$PY -u tools/eval-bug-resilience-v2.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode both --concurrency 6 --label "stage27-r64-recovery" --resume \
  --output-dir runs/eval-stage27-r64-bug-resilience-v2

$PY -u tools/eval-minif2f-time-to-proof.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode all --k 4 --max-turns 4 --concurrency 6 \
  --label "stage27-r64-recovery" --resume \
  --output-dir runs/eval-stage27-r64-minif2f

$PY -u tools/eval-promptable-software-bench.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --concurrency 6 --label "stage27-r64-recovery" --resume \
  --output-dir runs/eval-stage27-r64-promptable-software

$PY -u tools/eval-stage5-operators.py \
  --label "stage27-r64-recovery-engine1-specialize" \
  --model "$MODEL" --checkpoint "$CKPT" \
  --operators stage8a_numerical,specialize,futamura_f23 \
  --expanded --max-tokens 6144 --max-turns 24 --concurrency 8 --resume \
  --output-dir runs/eval-stage27-r64-engine1-specialize

$PY -u tools/eval-external-promotion-gate.py \
  --candidate-label "stage27-r64-recovery" \
  --candidate-canary runs/eval-v17-stage27-recovery-canary-gate/canary_gate.json \
  --candidate-external450 runs/eval-stage27-r64-external450/summary.json \
  --candidate-minif2f runs/eval-stage27-r64-minif2f/summary.json \
  --candidate-bugres runs/eval-stage27-r64-bug-resilience-v2/summary.json \
  --candidate-psb runs/eval-stage27-r64-promptable-software/summary.json \
  --candidate-engine1 runs/eval-stage27-r64-engine1-specialize/summary.json \
  --champion-label "stage23f-r64-prod-cae132d7" \
  --champion-canary runs/eval-v17-stage23f-leanmask-rl-canary-gate/canary_gate.json \
  --champion-external450 runs/eval-stage23f-cae132d7-external450/summary.json \
  --champion-minif2f runs/eval-stage23f-r64-minif2f/summary.json \
  --champion-bugres runs/eval-stage23f-r64-bug-resilience-v2/summary.json \
  --champion-psb runs/eval-stage23f-r64-promptable-software/summary.json \
  --champion-engine1 runs/eval-stage23f-r64-engine1-specialize/summary.json \
  --output-dir runs/eval-stage27-promotion-gate || true

echo "[$(date -Is)] [stage27-recovery] ALL STAGE 27 RL + FULL PROMOTION GATE COMPLETE!"
