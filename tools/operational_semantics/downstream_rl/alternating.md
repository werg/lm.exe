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

## Model-produced handoff

The handoff binds each producer response to the pinned source, immutable
sampler, prompt, and sampling settings. An existing capture can be replayed
without paid sampling. The default sample format is a complete positional IR
module map. The CommonJS modes instead deterministically lower every source
string from the captured model response and preserve what the producer
actually emitted. The report distinguishes full-package samples, samples
whose IR equals the reference, and the historical JSONFile component
reconstructed inside its unchanged upstream package.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/handoff.py \
  --tasks runs/universal-ir-package-routes-v2/train.jsonl \
  --task package-to-ir-is-plain-object --sample-form commonjs-guards \
  --out runs/operational-model-handoff/is-plain-object-guards --max-output 1150 --sample

PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/alternating.py \
  --public runs/operational-model-handoff/is-plain-object-guards \
  --out runs/operational-model-handoff/preflight --preflight-only
```

Public and concealed cases replay from untouched native source twice. The
complete sampled IR must match every native call and final filesystem, then
pass the ordinary artifact verifier. Promotion into the next executor's
SFT and OPSD pool uses public observations only. The encoder target and
executor prompt share the exact newly admitted artifact. A rejected sample
retains its capture and does not create eligible rows. Omit `--sample` to
recheck the same sealed response.

Use `handoff.py --held-case` with a checkpoint to capture a model's IR for
a package from the reserved panel. It writes the response, reconstructed
artifact, and independent native comparisons into its own evaluation
directory. A full cross-play bundle can supply those exact captured
requests and responses at `producer_samples[package_id][arm]`. Use
`--require-sampled-producers` to require this binding. For a live bounded
slice of the prepared matrix, use `--sample-limit`, `--model`, and
`--evidence` with the existing bundle. The sampler freezes its settings
and appends each response receipt atomically. Request selectors limit new
calls while the full readiness denominator remains in force.

The [captured train request and response](captures/is-plain-object-guards)
produce an IR tree distinct from the original compiler reference. Copy the
two capture files to the example output directory to rerun its verification
without sampling. [Observed handoff and held diagnostics](handoff-observed.json)
distinguish the sampled IR, VM agreement, and actual executor responses.

The focused held Path Root diagnostic uses two frozen executor identities
and a real producer capture. Its altered return also runs in native Node,
so the wrong-artifact oracle is independent of the IR runtime. The held VM
panel includes four authored calls and the sampled cross-play uses one.
This focused check leaves the full readiness and advancement gates closed.

In the recorded run, a base-model CommonJS rewrite supplied both modules of
the training package. The resulting tree differs from the compiler
reference and passes the original public and concealed native cases. The
historical JSONFile component and an exact-reference package sample were
replayed as provenance controls. Only the distinct full-package pair enters
the incremental training registry.

On the held diagnostic, the sampled producer reproduced all four native VM
queries and its source was equivalent to the upstream source after
trimming. The base and Tier 3C executors truncated on both original prompt
arms. After explicitly separating mounted package files from the observed
filesystem, the Tier 3C replay still truncated on both arms. These
measurements provide no advancement evidence.

## Alternating Stage17 round

`alternating_round.py` starts with digest-pinned encoder and executor configs
and a digest-pinned train task manifest. `--execute` runs the encoder phase,
samples the declared full-package tasks from its new sampler, and asks the
native handoff to qualify each result. The executor trains both SFT and OPSD
on the admitted model artifacts. A successful round writes the previous,
current, and anchor sampler IDs in `crossplay-checkpoints.json`.

Reinvoke the same command with the same output directory to resume. The
trainer continues from its committed recovery state and completed phases reuse
their checkpoint receipts. Failed producer attempts keep their logs and captured
responses. Use `--retry-failed` to append a fresh attempt. The executor waits
until the specified minimum number of distinct artifacts qualifies.

Run this offline rehearsal after restoring the digest-pinned inputs listed in
the [round spec](captures/alternating-rehearsal/round.json).

```bash
.venv-tinker/bin/python tools/operational_semantics/downstream_rl/alternating_round.py \
  --spec tools/operational_semantics/downstream_rl/captures/alternating-rehearsal/round.json \
  --out runs/alternating-round-rehearsal --rehearse
```

The recorded rehearsal used the completed Tier 3C checkpoint to bind both
phase configs. The stored base-model producer capture passed one public case
and one concealed case against native execution. The production trainer
dry-ran both phases and checked both objective paths. A repeat invocation
returned identical results. Both current sampler IDs are null and no weights
were updated. [Rehearsal receipt](alternating-round-observed.json).
