#!/usr/bin/env bash
set -euo pipefail
cd /home/werg/lm.exe
mkdir -p runs
exec >> /home/werg/lm.exe/runs/stage37-clean-e397387-rl.log 2>&1
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TINKER_API_KEY="$(tr -d '\r\n ' < /home/werg/tinker)"
unset TINKER_AUX_API_KEY
PY=.venv-tinker/bin/python
MODEL="thinkingmachines/Inkling-2-Mini:peft:65536:free"

echo "[$(date -Is)] [stage37] Starting 1-step surgical BugRes+miniF2F-4096 on-policy recovery RL from Stage 33 (c595e415), ref-KL=0.45->Stage33 num_every=0 state_note_anchor=0 wave24a+wave24b+e397387 (ll=0, replay=0, rl_lr=5e-8, bridge=4, single=2, vloop=2, replay=0 PURE ON-POLICY BugRes+Lean4 OPSD 2-step, stage33-lineage delta ledger)..."
$PY -m tinker_js.stage17b_unified_rl \
  --config training/configs/inkling-v17-stage37-clean-e397387-rl.json

if [ -s runs/inkling-v17-stage37-clean-e397387-rl/distill_trajectories.jsonl ]; then
  rclone copyto runs/inkling-v17-stage37-clean-e397387-rl/distill_trajectories.jsonl \
    gdrive:chunky-lm-exe-transfer/stage37_clean_e397387_rl_distill_trajectories.jsonl || true
fi

CKPT=$($PY -c 'import json; d=json.load(open("runs/inkling-v17-stage37-clean-e397387-rl/summary.json")); print(d.get("sampler_checkpoint") or d.get("final_sampler_checkpoint") or d["final_sampler_path"])')
echo "[$(date -Is)] [stage37] Saved sampler=$CKPT — running gentle Canary Gate v2 (conc=4)..."
$PY tools/eval-canary-gate.py \
  --label "inkling-v17-stage37-onpolicy-step2" \
  --checkpoint "$CKPT" \
  --phase rl \
  --allow-state-note \
  --include-stage6-canary \
  --include-stage7-8a-canary \
  --concurrency 4 \
  --output-dir "runs/eval-v17-stage37-onpolicy-canary-gate"

echo "[$(date -Is)] [stage37] Canary Gate v2 PASSED! Running FULL Apples-to-Apples External Suite (gentle conc=4)..."
$PY -u tools/eval-bug-resilience-v2.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode both --concurrency 4 --label "stage37-r64-onpolicy" --resume \
  --output-dir runs/eval-stage37-r64-bug-resilience-v2

$PY -u tools/eval-stage5-operators.py \
  --label "stage37-r64-onpolicy-engine1" \
  --model "$MODEL" --checkpoint "$CKPT" \
  --operators stage8a_numerical,specialize,futamura_f23 \
  --expanded --max-tokens 6144 --max-turns 24 --concurrency 4 --resume \
  --output-dir runs/eval-stage37-r64-engine1-specialize

$PY -u tools/eval-external-benchmarks.py \
  --label "stage37-r64-ext450" --model "$MODEL" --checkpoint "$CKPT" \
  --suites cruxeval_o,cruxeval_i,lcb_exec,humaneval_plus,mbpp_plus,math500,mmlu_pro \
  --limit 50 --suite-limits cruxeval_o=100,cruxeval_i=100 --concurrency 6 --resume \
  --output-dir runs/eval-stage37-r64-external450

$PY -u tools/eval-minif2f-time-to-proof.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --mode all --k 4 --max-turns 4 --concurrency 4 \
  --label "stage37-r64-onpolicy" --resume \
  --output-dir runs/eval-stage37-r64-minif2f

$PY -u tools/eval-promptable-software-bench.py \
  --model "$MODEL" --checkpoint "$CKPT" \
  --concurrency 4 --label "stage37-r64-onpolicy" --resume \
  --output-dir runs/eval-stage37-r64-promptable-software

$PY -u tools/eval-external-promotion-gate.py \
  --candidate-label "stage37-r64-onpolicy" \
  --candidate-canary runs/eval-v17-stage37-onpolicy-canary-gate/canary_gate.json \
  --candidate-external450 runs/eval-stage37-r64-external450/summary.json \
  --candidate-minif2f runs/eval-stage37-r64-minif2f/summary.json \
  --candidate-bugres runs/eval-stage37-r64-bug-resilience-v2/summary.json \
  --candidate-psb runs/eval-stage37-r64-promptable-software/summary.json \
  --candidate-engine1 runs/eval-stage37-r64-engine1-specialize/summary.json \
  --champion-label "stage23f-r64-prod-cae132d7-all-post49ab236" \
  --champion-canary runs/eval-v17-stage23f-leanmask-rl-canary-gate/canary_gate.json \
  --champion-external450 runs/eval-stage23f-cae132d7-external450/summary.json \
  --champion-minif2f runs/eval-stage23f-r64-minif2f-post49ab236/summary.json \
  --champion-bugres runs/eval-stage23f-r64-bug-resilience-v2-post49ab236/summary.json \
  --champion-psb runs/eval-stage23f-r64-promptable-software-post49ab236/summary.json \
  --champion-engine1 runs/eval-stage23f-r64-engine1-specialize-post49ab236/summary.json \
  --output-dir runs/eval-stage37-promotion-gate || true

cat runs/eval-stage37-promotion-gate/promotion_gate.md || true
echo "[$(date -Is)] [stage37] ALL STAGE 35 RL + FULL PROMOTION GATE COMPLETE!"
