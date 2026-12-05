# Staged operator warm-up

Run the phases in order and initialize each phase from the preceding training
checkpoint. The recipe uses exact row IDs and SHA-256 pins from the existing
operator bundle. It emits ordinary Stage 17 SFT and Stage 17B RL/OPSD configs.
The broader specialist recipes can still run from the same bundle.

| Phase | Rows | Focus |
| --- | ---: | --- |
| `returns` | 51 | Native CLI exit and exception, M4 shell status and streams, and shared-IR ordered call outcomes |
| `effects` | 102 | Sparse filesystem changes alongside the 51 complete same-input anchors |
| `full` | 51 | Complete observations for those exact programs, invocations, and starting worlds |
| `whole` | 62 | Keep the 51 complete anchors and add 11 linked compile, encode and Apply rows, including multifile CommonJS packages |

The CLI lanes include archived mawk and Mustache ports, the python-dotenv
upstream fix, partial Apply behavior from Git and GNU coreutils, and paired
upstream revisions of mkdirp and toml-sort. The revision exercises cover cases
that exit with the same status and different exception behavior, as well as
failures that preserve an empty or unchanged tree or leave partial writes.
Each CLI observation triple matches the same fixture hash, implementation or
binary, and variant. [Native revision corpus and held scorer](executor/README.md)

The package lane matches the complete prompt input and frozen artifact. The M4 lane uses the captured seeded-world full view. In `whole`, its
compiler links to that same residual and its existing empty-world Apply case.
Whole-package rows link the existing encoder and executor by their frozen
artifact, native corpus ID, and output digest. They remain separate trainer
rows connected by the verified artifact handoff.

From the repository root, restore the canonical sources once if needed, then
generate and dry-run all four phases with the cached tokenizer.

```sh
python3 tools/operator_portfolio/data_bundle.py restore --runs runs/warmup-sources
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/operator_portfolio/attainability/recipe.py \
  --runs runs/warmup-sources --out runs/operator-warmup --trainer-dry-run
```

The recipe picks up the train-only policy from a restored bundle. It checks each
source against the admitted bundle and native receipt, checks project and
language holdouts, and verifies that the trainer loader selects every declared
ID. The generated JSON files contain source references and row IDs. The receipt
records the matched observations, artifact handoffs, source digests, and the
actual trainer dry-run results.

Run an individual trainer config through its normal CLI.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python -m tinker_js.multimodal_stage17 \
  --config runs/operator-warmup/returns-sft.json --dry-run
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python -m tinker_js.stage17b_unified_rl \
  --config runs/operator-warmup/effects-rl.json --dry-run
```

For checkpoint handoffs, regenerate a single phase with `--phase effects`
(or `full` or `whole`) and `--initial-checkpoint` set to the preceding training
checkpoint URI. `--steps` controls the duration of a phase. The emitted SFT
configs use supervised targets. The RL configs preserve the registered
single-turn and likelihood/OPSD pools, so executable-answer rows keep their
verifiers and native trace rows retain their existing likelihood routes.

The clean-restore run passed all eight trainer dry-runs. With
`--trainer-dry-run`, the recipe also produced nonempty SFT targets for all 164
unique rows and likelihood targets for all 26 unique rows assigned to that
pool. The longest rendered context used 15,104 tokens of the 24,576-token limit.
[Dry-run evidence, row IDs, and input mappings](observed.json)
