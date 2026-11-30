# `lm.exe` — Session Handover & Next-Stage Plan

*Updated: 2026-11-30 · Repo: `/home/werg/lm.exe` (`https://github.com/werg/lm.exe`)*

> **New session quickstart**: Read this file and [AGENTS.md](AGENTS.md), then jump straight to [Section 5: Immediate Next Steps](#5-immediate-next-steps).

---

## 1. North Star & Non-Negotiable Constraints

Train and benchmark **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** (strictly free Tinker tier, `65,536`-token context ceiling) so it accurately and token-efficiently executes **100% real open-source programs** and **natural-language behavioral specifications (`spec_to_exec`)** across **all 18 programming languages** with verified OS-level side effects, multi-file on-demand code browsing (`code.list`/`code.search`/`code.load`), parallel batched `tool_calls`, and multi-window `context.handover` compaction.

- **Real OSS programs ONLY**: never fabricate synthetic toy programs for training or evaluation.
- **100% semantic verification**: flat semantic values, semantic JSON HTTP bodies, case-insensitive & transport-default HTTP headers, live virtual world grading (`worldMode: "stateful"`). No `$ref` pointer ceremony; historical comparability is NOT required.
- **Tinker API key**: `TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")"` (never print, log, or commit).
- **Python env**: `.venv-tinker/bin/python` with `PYTHONPATH=training` (Node deps in `node_modules/`).
- **Scheduled timers**: ALWAYS **`<= 45 minutes` (`<= 2700s`)** for prompt-cache reasons.
- **Safety**: never mutate tracked code files while a training/eval run is reading them; auto-prune superseded recovery checkpoints; keep commits small and push promptly.

---

## 2. Current Best Checkpoints & Benchmark Leaderboard

| Checkpoint | Tinker Path | `core_260` | `RealPolyglotBench v2` (15 langs, 150 tasks) | `SpecExecBench v2` (18 langs, 208 tasks) | Notes |
|---|---|---:|---:|---:|---|
| **`Stage15B-RL60`** *(current best)* | `tinker://04caaddc-17b9-5a3e-a6ff-56a88f65c726:train:0/{weights,sampler_weights}/rl-000060` | **`206/260` (`79.2%`)** ★ | **`86/150` (`57.3%`)** ★ (pairs `48.6%`) | *(not yet run)* | New all-time `core_260` & `RPBv2` highs; `11/300` `tool_call_schema_error` from pre-fix RL scale spikes (to be healed by Stage 16A SFT) |
| `Stage15A-SFT31` | `tinker://bf416d37-d37c-5c80-b6a6-24af300e8797:train:0/{weights,sampler_weights}/sft-final-000031` | `200/260` (`76.9%`) | `53/150` (`35.3%`, pre-fix) | — | Clean schema (`2` errors) |
| `Stage14B-RL15` | `tinker://484ba4ab-1cbd-57c8-a5fd-5d47924b7710:train:0/{weights,sampler_weights}/rl-000015` | — | — | `39/208` (`18.8%`) | Baseline `SpecExecBench v2` |
| `Stage14A-SFT69` | `tinker://cdd1fcb2-5f5d-53d6-b86c-70e661121b58:train:0/{weights,sampler_weights}/sft-final-000069` | `205/260` (`78.8%`) | `55/150` (`36.7%`, pre-fix) | — | Previous `core_260` high |

### `RealPolyglotBench v2` Per-Language Breakdown (`Stage15B-RL60`, post-fix `86/150 = 57.3%`)
- **Strong (`70–100%`)**: `sql` `100%`, `jq` `90%`, `racket` `90%`, `perl` `80%` *(was `0%`)*, `cpp` `80%` *(was `40%`)*, `rust` `80%`, `java` `70%`
- **Mid (`40–60%`)**: `c` `50%` *(was `0%`)*, `bash` `40%`, `awk` `40%`, `tcl` `40%`
- **Weak / Next Targets (`20–30%`)**: `zig` `20%` *(+40 pp expected immediately now that `zig-yaml` debug stderr noise is fixed!)*, `haskell` `20%` *(+20 pp expected immediately now that GHC warning stderr noise is fixed!)*, `lua` `30%` *(4/10 are 160-round SHA1 truncation)*, `wasm` `30%` *(disassembled loop truncation)*
- **Handover usage**: `0/26` on `RPBv2` (when `handover_pressure_tokens=null`); Wave 20B (`96` deep 24–60 file real-OSS repos) is now in Stage 16 to strengthen natural long-repo handover.

---

## 3. Recent Root-Cause Fixes Already Landed in `lm.exe`

All verified (`88/88` JS tests + `407/407` Python tests fixed & verified + `npm run check` 36/36):

1. **Weak Spot 1 Verifier & Capture Fixes** (`RPBv2` jumped `35.3% → 57.3%` before even retraining):
   - **Wave 20 semantic HTTP header matcher** (`src/training/tinker-execution.js`, `training/tinker_py/execution.py`, shared by `tinker_multilang`): case-insensitive header keys (`Content-Type`, `Authorization`, `Cookie`) + omitted transport-default `content-type` (`application/x-www-form-urlencoded`, `text/plain`) on body requests (`curl --data` / `HTTP::Tiny`).
   - **C/C++ `inet_pton` → POSIX `getaddrinfo`** (`tools/wave17a_lang_c.py`, `tools/wave17a_lang_cpp.py`, `tools/wave19_lang_c.py`, plus all existing C/C++ JSONLs patched & `strace -f` verified): fixed `api.local` hostname failure in C/C++ HTTP clients (`0` `inet_pton` remaining).
   - **Zig `-O ReleaseSafe` & Haskell GHC warning stripping** (`training/tinker_multilang/execution.py`): eliminated `6.3 KB` Zig Debug tokenizer logs (`rpbv2-zig-yaml-*`) and `1.7 KB` GHC `[GHC-98887]` compile warnings (`rpbv2-hs-hsyaml-*`, `w17a-hs-*`) from `expectedCli.stderr` (`8` RPBv2 + `8` Wave 17A rows cleanly re-exported to `stderr == ""`).
2. **RL Trough & Schema-Error Root-Cause Fixes** (`training/tinker_js/{adapter.py,learning.py,runner.py}`):
   - **Clamped trajectory length scaling**: `rl_length_norm_floor_tokens=64`, `rl_max_length_scale=4.0`, `rl_min_length_scale=0.25` — eliminates the `597×` unclamped advantage spikes (`+862 / -465` on 5-token turns) that overwhelmed KL by `>100,000×` and caused `tool_call_schema_error` to jump `2 → 12 → 11` in Stage 15B.
   - **Capped `difficulty_sampling.max_weight=8.0`**: stops compounding multiplicative boosts (`595×`!) from letting `spec_to_exec` hijack `73.1%` of RL rollouts.
   - **Centered OPSD deltas (`opsd_center_deltas=true`) + disabled empty-thinking failure anchors (`multiturn_failure_anchor_weight=0.0`)**: removes uniform `-KL` negative bias (`97.2%` negative deltas) and stops `score_rollout_turn_failure` from rewarding empty-thinking tool blurts.

---

## 4. Data & Frozen Benchmarks in `runs/` (Zero-Leakage)

- **7 Frozen Benchmarks (NEVER train on any overlapping id/family/sourceHash/repo)**:
  - `runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl` (`150` tasks, `15` non-JS/TS/Py langs)
  - `runs/spec-exec-bench-v2/benchmark.jsonl` (`208` tasks, all `18` langs)
  - `runs/spec-exec-bench-v1/benchmark.jsonl` (`89` tasks)
  - `runs/realexecbench-v1/benchmark.jsonl` (`256` tasks)
  - `runs/polyglot-bench-v1/benchmark.jsonl`, `polyglot-bench-v1-ext/`, `polyglot-bench-v1-fp/`
- **Pre-Built Stage 16 Corpora** (`runs/messy-v14-stage16/`, `0` leaks, `0` dropped >65K, `split_examples` verified):
  - `stage16a-sft.jsonl`: **`800` train + `300` val** (Wave 20B `96` deep 65K handover + Wave 20A `258` Wave 19 stateful `spec_to_exec` + patched Wave 19 `194` + patched Wave 17A `72` + `180` clean JS/TS/Py syntax-healing anchor).
  - `stage16b-rl.jsonl`: **`8,753` train + `300` val** across all `18` languages (`1,610` `spec_to_exec`, `338` handover).
- **Ready Configs**:
  - `training/configs/inkling-v14-stage16a-sft.json` (warm-starts from `Stage15B-RL60`, `1 epoch`, `LR=8e-6`)
  - `training/configs/inkling-v14-stage16b-rl.json` (update `initial_sft_checkpoint` to Stage 16A final checkpoint before launching! `90 steps`, `LR=2.5e-6`, `KL=0.08`, `opsd_coef=0.20`, `opsd_center_deltas=true`, `multiturn_failure_anchor_weight=0.0`, `rl_max_length_scale=4.0`, `max_weight=8.0`).

---

## 5. Immediate Next Steps

### Step 1 — Launch Stage 16A Surgical SFT on Tinker (~15–25 min)
Heals `Stage15B-RL60`'s `11` tool-call schema errors while absorbing Wave 20A (`258` stateful `spec_to_exec`), Wave 20B (`96` deep 24–60 file handover repos), and patched C/C++/Haskell `strace -f` rows:
```bash
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training .venv-tinker/bin/python -m tinker_js run \
  --config training/configs/inkling-v14-stage16a-sft.json
```
Check validation (`core_260` + `spec_40` + `tool_call_schema_error <= 3`) upon completion.

### Step 2 — Launch Stage 16B Stabilized Hybrid KL-RL on Tinker
Update `initial_sft_checkpoint` in `training/configs/inkling-v14-stage16b-rl.json` to Stage 16A's saved `sft-final-*` checkpoint, commit, and launch:
```bash
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training .venv-tinker/bin/python -m tinker_js run \
  --config training/configs/inkling-v14-stage16b-rl.json
```
Verify during Steps 1–15 that:
- `spec_to_exec` rollout share stays balanced (~`25–35%`, NOT `73%`),
- `tool_call_schema_error` stays low (`<= 4`),
- validation improves monotonically without the Stage 15B Step 45 trough!
*(Always set check-in timers to `<= 45 min` / `<= 2700s`.)*

### Step 3 — Benchmark Stage 16A & Stage 16B on Frozen Suites
Evaluate on:
1. **`RealPolyglotBench v2`** (`150` tasks, now with clean Zig & Haskell `stderr`!)
2. **`SpecExecBench v2`** (`208` tasks, 18 langs — measure progress vs `Stage14B-RL15`'s `18.8%`)
3. **`RealExecBench v1`** (`tools/eval-realexecbench.py`)

```bash
TINKER_API_KEY="$(tr -d '[:space:]' < "$HOME/tinker")" \
  PYTHONPATH=training .venv-tinker/bin/python tools/eval-polyglot-bench.py run \
    --model thinkingmachines/Inkling-2-Mini:peft:65536:free \
    --benchmark runs/real-polyglot-bench-v2/benchmark_full_15lang.jsonl \
    --checkpoint <tinker_sampler_path> \
    --output-dir runs/real-polyglot-bench-v2/eval-stage16 \
    --label stage16 --concurrency 10 --seed 17 --effort 0.5 --temperature 1.0 \
    --max-tokens 20480 --max-generated-tokens 49152 --max-turns 48
```

### Step 4 — Parallel Local CPU Data Collection (Wave 21) While Stage 16B Trains
Analyze remaining bottlenecks from `RealPolyglotBench v2` + `SpecExecBench v2` and harvest disjoint real-OSS GitHub repos for **Wave 21**:
- **Haskell (`rpbv2-hs-tar-*` `world-state-mismatch`)**, **Tcl (`rpbv2-tcl-crypto-*`)**, **Bash (`shunit`)**, **AWK (`wrong-stdout`)**, **Zig (`ws` framing)**, and **compact WASM / Lua loops** (avoiding >20K crypto-hash traps like 160-round SHA-1).
- **Stateful `spec_to_exec` v2** across JS/TS/Py/multi-file repos + targeted RFT (`tools/tinker-rft-collect.py`) on newly solved Stage 16B tasks!
