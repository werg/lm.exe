# `lm.exe` (`Futamura-26B`) — Operational Handover (2026-12-25)

*Updated: 2026-12-25 · Repo: `/home/werg/lm.exe` (`origin/main HEAD = acf610d`)*

> **New agent quickstart:**
> 1. Read [AGENTS.md](AGENTS.md), [/home/werg/FLEET_HANDOVER.md](file:///home/werg/FLEET_HANDOVER.md), and this handover end-to-end.
> 2. Check the active Stage 25 service:
>    ```bash
>    systemctl --user status lm-exe-stage25-clean-single-epoch-rl.service --no-pager -n 10
>    ```
> 3. Respect all non-negotiable constraints below — especially **HF repo `gabrielpickard/futamura-26b` (NEVER `vitamin-browser`)**, **100% real-world OSS tasks only**, **strict `<= 1.00x` single-epoch RL**, and **detached `systemd-run --user` `.service` units with `OOMPolicy=continue`**.

---

## 1. North Star & Non-Negotiable Rules

**`Futamura-26B` / `lm.exe`** is a single unified LoRA adapter on Tinker `:free` (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, `65,536`-token context ceiling) acting as a general-purpose, semantic, differentiable runtime across:
1. **Polyglot Real-OSS Execution** (20+ languages via Bridge, `code.load`, `context.handover`, `scratch.mem`, `coro.*`), graded 100% semantically on native OS/FS/HTTP/SQLite/socket/DOM effects.
2. **Higher-Order Meta-Computation & Promptable Software** (whole-codebase transpilation, Futamura F1/F2/F3 specialization, Semantic Futamura F1, Promptable Software `17A–17D`).
3. **Bug-Resilient Execution (`BugResilienceBench v2`)** (Direct Resilient Execution + Bold Semantic Healing Execute-and-Patch Families A–D + Family E No-Over-Healing).
4. **Faster-Than-Classical Numerical & Formal Domains** (`training/tinker_num/` Track G/H continuous solvers, Engine 1 `NumericalOptLoopEnv`, NP-hard combinatorial heuristics, and `miniF2F-Lean4` Time-to-Proof).
5. **Downstream `~/chunky` Transfer & Publication** (`gdrive:chunky-lm-exe-transfer/` via `rclone copy`, HF `gabrielpickard/futamura-26b`, and `paper/main.tex`).

### Strict Operating Constraints
- **Hugging Face Repo:** **`gabrielpickard/futamura-26b`** (**NEVER** publish `lm.exe` / `Futamura-26B` to `vitamin-browser`!).
- **Tinker `push-hf` Invariant:** Upload HF `README.md` FIRST (with exact `weights/` URI as the FIRST `tinker://` URI via `/home/werg/hf_tok`), then `tinker checkpoint push-hf --public --no-model-card`.
- **100% Real-World OSS Data ONLY:** Zero fabricated or synthetic toy tasks in training or evaluation. Any OSS license is permitted; zero eval leakage across all held-out eval IDs and Blind Lockboxes.
- **Strict `<= 1.00x` Single-Epoch RL & Anti-Overfitting Safeguard #3 (`1f47020` / `acf610d`):**
  - **`seen_task_ledger.py`**: Tracks every seen task across stages and enforces strict single-epoch RL and replay caps. Never re-train on already-seen tasks to inflate internal metrics.
  - **`eval-external-promotion-gate.py`**: Mandatory external zero-shot non-regression promotion gate alongside Canary Gate v2 & Frontier Benchmarks before promoting any new champion live.
  - Aggregate-only discipline on all blind lockboxes (never inspect or print individual blind lockbox tasks/traces).
- **Detached Services & NO Single-Slot / RAM-Guard Pausing:**
  - Launch all training/polish/eval jobs as detached `systemd-run --user --unit=<name>` **`.service`** units (NOT `--scope`!) with **`OOMPolicy=continue`** and explicit `MemoryHigh`/`MemoryMax` (plus `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MALLOC_ARENA_MAX=2`, `TOKENIZERS_PARALLELISM=false`).
  - Do NOT impose single-slot locks or RAM-guard pausing across the fleet (`VITAMIN_MIN_FREE_GB=0`).
- **Tinker Account Hygiene (< 100 GB per account):**
  - Account A (`~/tinker`): primary `lm.exe` training.
  - Account B (`~/tinker2`): `TINKER_AUX_API_KEY` for read-only OPSD teachers, reference KL sampler, downstream executor (`aux_offloaded`), and read-only benchmarks (shared with `Smeagol-26B` and `Athelas-26B`).
  - **NEVER** print or commit API keys; **NEVER** delete `pub=True`, `seg-*`, `smeagol*`, `athelas*`, `rl-*`, or specialist anchors (`ee80cf83`, `fdbf675e`). Only prune superseded private `lm.exe` checkpoints.
- **Chunky GDrive Sync:** Always use **`rclone copy`** (NEVER `rclone sync`) to `gdrive:chunky-lm-exe-transfer/`.

### Standard Environment
```bash
export PATH="$HOME/.local/bin:$HOME/.local/go/bin:$HOME/.nix-profile/bin:$PATH"
export PYTHONPATH=training:tools
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TINKER_API_KEY="$(tr -d '\r\n' < "$HOME/tinker" | sed 's/^[^=]*=//')"
export TINKER_AUX_API_KEY="$(tr -d '\r\n' < "$HOME/tinker2" | sed 's/^[^=]*=//')"
# Python binary: /home/werg/lm.exe/.venv-tinker/bin/python
```

---

## 2. Live Production State (as of 2026-12-25)

| Field | Value |
| :--- | :--- |
| **Repo Commit** | `acf610d` (`Fix static-audit bugs & principled RL/engine upgrades across lm.exe`, building on `1f47020` Safeguard #3) |
| **Hugging Face Prod** | `gabrielpickard/futamura-26b` (**NEVER** `vitamin-browser`) |
| **Live Prod Champion** | **Stage 23f (`cae132d7`)** |
| **Safeguard #3 Tooling** | `seen_task_ledger.py` (single-epoch RL & replay caps) + `eval-external-promotion-gate.py` (external promotion gate) |
| **Active Detached Service** | **`lm-exe-stage25-clean-single-epoch-rl.service`** (`OOMPolicy=continue`, running `scripts/run_stage25_clean_rl_and_eval.sh` on **4,441 unseen real-world tasks**) |

---

## 3. Supervision & Promotion Playbook (Stage 25+)

### Step 1 — Monitor Stage 25 Clean Single-Epoch RL
```bash
systemctl --user status lm-exe-stage25-clean-single-epoch-rl.service --no-pager -n 10
journalctl --user -u lm-exe-stage25-clean-single-epoch-rl.service -n 30 --no-pager
```
- Verify zero seen-task overlap via `seen_task_ledger.py` and clean single-epoch progression across the 4,441 unseen real-world tasks.
- Inspect rollout logs on any stalled track to separate harness/canonicalization bugs from genuine model capability gaps.

### Step 2 — Full Bit-Identical Promotion Gate (Before Touching HF)
A candidate checkpoint may only replace live prod **Stage 23f (`cae132d7`)** if ALL gates pass bit-identically on the exact candidate checkpoint:
1. **Canary Gate v2 (`9/9 PASS`)**: Strict `<= 12%` loops, zero empty outputs, strong `P1–P7` retention.
2. **External Promotion Gate (`eval-external-promotion-gate.py`)**: Zero-shot non-regression vs live prod `cae132d7`.
3. **Frontier Benchmarks**: Net win across `BugResilienceBench v2` (Bold Semantic Healing Families A–D + Family E), `PromptableSoftwareBench` (`17A/C/D`), and `miniF2F-Lean4` Time-to-Proof.

### Step 3 — Promote Champion & Hygiene
1. Update repo `README.md` and HF `gabrielpickard/futamura-26b` `README.md` FIRST (with exact `weights/` URI as the FIRST `tinker://` URI).
2. Publish via `tools/publish-champion-release.py` (first `--dry-run`, then live) to Tinker + HF `gabrielpickard/futamura-26b` (`tinker checkpoint push-hf --public --no-model-card`) + Chunky (`rclone copy` to `gdrive:chunky-lm-exe-transfer/`).
3. Record all newly trained Stage 25 tasks in `seen_task_ledger.py`.
4. Prune superseded private `lm.exe` checkpoints on Account A (keep live prod, specialist anchors `ee80cf83`/`fdbf675e`, and non-`lm.exe` projects untouched).
5. Commit and push verified changes cleanly to `origin/main`.
