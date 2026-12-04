# Alternating shared-vocabulary recipe

Both Stage17 recipes use the matching public native pairs for visible-answer SFT
replay and reasoning-only OPSD. The builder checks the paired native IDs,
repository revisions and observation hashes. It restores each encoder SFT
artifact and parses each executor prompt's compact module block to ensure both
roles use the same executable tree. A native VM trace belongs only in the
privileged teacher context. The verification checks every row on both roles
using the production renderer, including replay datums, constrained-action
target length, and the privileged teacher's available reasoning budget. A
failure blocks the pair and writes an objective `context-preflight.json`.
Pool paths and hashes are frozen in the resulting configs.

```bash
.venv-tinker/bin/python tools/operational_semantics/downstream_rl/alternating.py \
  --public runs/shared-vocabulary --out runs/shared-vocabulary/alternating-qualified \
  --dry-run
```

Set `--encoder-initial` and `--executor-initial` to the intended previous
training-state checkpoints. Select frozen teacher samplers through
`--encoder-teacher` and `--executor-teacher`, and the KL reference via
`--anchor`. Each teacher is routed only to its own role's source name.
The optional `--workspace` and `--counterpart` pair adds the encoder
environment with exact-artifact downstream reward against the named frozen
executor. Checkpoints default to the base model for inspection. After an
encoder phase, publish and verify the new artifacts on the public tasks,
regenerate the paired supervision, and then build the next executor recipe.
The builder and its dry-run never schedule training or paid sampling.

## Cross-play protocol

Seal independent held cases from project-disjoint development artifact routes
with `alternating_panel.py --public … --dev … --out panel.private.json`.
The panel locks original package source, entry, fixture, native output and
upstream provenance. Re-run the native panel with
`alternating_crossplay.py --public … --panel panel.private.json --out …`.
When no frozen model artifacts have been supplied this reports native coverage
and missing matrix evidence.

The cross-play bundle is a JSON object with these fields:

- `encoders` and `executors` map the three labels `previous`, `current`, and
  `anchor` to distinct immutable identities, as a named `base:<model>` or
  a Tinker `/sampler_weights/` URI. The anchor must be independently chosen.
- `artifacts[package_id][arm]` is the frozen encoder artifact, with `entry` and
  `modules` mapping paths to full `lm.pseudo/1` module trees.
- `wrong_artifacts[case_id]` has the same shape. Its VM output must differ from
  native on that exact case, and its digest must differ from all correct-arm
  artifacts for that case.

Supply the bundle with `--bundle bundle.json`. This recomputes native and VM
outputs and freezes `requests.private.jsonl`. Only its `prompt` field should
be sent to the designated executor. To score captured replies, pass
`--evidence replies.jsonl`. Each reply repeats the request fields except
`prompt`, adds a `prediction` string, and can declare `status: "unavailable"`
for a missing transport result. The scorer binds every reply to its exact
native case, checkpoint, artifact and prompt hash. It rejects duplicate or
mismatched receipts. Panel data, requests and replies are held-out material
and do not belong in train manifests.

Each cell requires correct VM execution and an executor match to native calls
and final filesystem. Call and filesystem tallies remain separate. The
current executor must follow the wrong artifact's altered behavior on at least
three quarters of the controls and must never guess the native result on those
controls. Readiness requires the complete nine-cell and wrong-artifact matrix
on at least 12 distinct cases across three repositories. The optional
advancement indicator additionally requires at least three paired gains
over previous/previous, gains across two projects, and no paired loss. These
are prespecified collection criteria. They do not establish population
accuracy or a learned gain.

## Expanded public release

The canonical course provides 68 aligned role pairs over 65 root repositories.
The original 47 examples per role retain their exact bytes. The new cohort adds
20 independent roots, including the signed `npm/ini` loop workload, and one
separate downstream application of the already represented `is-path-inside`
artifact. Canonical encoder sampling keeps one row per artifact. Executor
sampling keeps both distinct public worlds. The joined files preserve both role
records for paired auditing and replay. Native execution and the shared IR agree
on all 21 added public scenarios and 162 concealed training worlds. Native
outcome summaries and VM control counters from the public run are visible to
the privileged teacher. The role prompts contain no concealed cases or answers.

Restore the Stage 5 data bundle to obtain `runs/shared-vocabulary-expanded-final`.
Use it as `--public` with a fresh `--out` for the recipe builder. The published
renderer receipt covers all 68 pairs with both visible-target SFT and privileged
OPSD. Existing held projects and the reserved temporal project stay excluded.
[Native receipt](shared-vocabulary-expanded-observed.json) ·
[Renderer receipt](shared-vocabulary-expanded-context.json).

To regenerate from the immutable original `runs/shared-vocabulary` release
and the already verified task files:

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/shared_vocabulary.py \
  --out runs/shared-vocabulary-expanded-final \
  --extend runs/ir-bulk-packages/consumer-expansion-frozen/train.jsonl \
  --extend runs/ir-bulk-packages/consumer-dynamic/train.jsonl \
  --extend runs/ir-bulk-packages/lexical-for-frozen/train.jsonl
```

The same `--extend` arguments drive `free_course.py` with its own output
directory. Both commands check the previously frozen holdout digest and reject
overlapping source or dependency lineages.

## Named control release

The next release joins 14 independently pinned package roots with the original
68 pairs. The encoder and executor prompts explain named `switch`, `sequence`,
and `doWhile` objects when the verified module contains them. This preserves the
earlier positional encodings and every previously frozen prompt. The 14 new
public worlds and 174 concealed training worlds agree with native execution.
The combined role files have 82 aligned pairs across 79 roots and 81 distinct
encoder artifacts. The canonical Stage 5 pool deduplicates the encoder
artifact and retains all distinct executor worlds.

Use the restored `runs/shared-vocabulary-control` as the alternating builder's
`--public` directory. [Native receipt](shared-vocabulary-control-observed.json)
· [Renderer receipt](shared-vocabulary-control-context.json).
