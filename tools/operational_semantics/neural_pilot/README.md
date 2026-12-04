# Neural IR Apply training pilot

This pilot fine-tunes the gated Tier3C checkpoint to interpret a frozen shared
`lm.pseudo/1` module in text. The model receives the interpreter, OSS source,
and input, and directly predicts the native JSON observation. The harness
executes the reference IR for evidence during preparation. Sampling itself gives
the model no execution tools.

Each domain contributes five public training cases and five repository-disjoint
held-out cases. Every case has two otherwise equivalent prompts, one with the
positional JSON encoding and one with its lossless compact text rendering. Both
encode the same IR tree. jq and JSON Pointer use the existing qualified frozen
encoders and public answer records from
`runs/neural-interpreter-apply/train.jsonl`. gettext uses the public-selected
semantics-rung interpreter and native catalog observations.

| Domain | Training lineage | Held-out lineage |
| --- | --- | --- |
| jq | jqlang/jq | itchyny/gojq |
| JSON Pointer | slackapi/slack-api-specs | twilio/twilio-oai |
| gettext | django/django | git/git |

Preparation verifies public labels against the frozen interpreter and source
records. It checks disjoint repositories and concrete inputs. Held-out cases
are selected by the hash of the source and input key before grading. The native
gold answer grades both checkpoints, even when the frozen interpreter disagrees.
Reports count this agreement separately so that model accuracy is not confused
with interpreter coverage.

From the repository root, with the run artifacts listed above and a configured
Tinker credential in the environment:

```sh
.venv-tinker/bin/python tools/operational_semantics/neural_pilot/run.py prepare
.venv-tinker/bin/python tools/operational_semantics/neural_pilot/run.py train
.venv-tinker/bin/python tools/operational_semantics/neural_pilot/run.py parent
.venv-tinker/bin/python tools/operational_semantics/neural_pilot/run.py trained
.venv-tinker/bin/python tools/operational_semantics/neural_pilot/run.py compare
```

All commands default to `runs/neural-ir-apply-pilot`. Preparation freezes the
cohort and checks its hashes on every subsequent command. The only dataset fed
to the trainer is `verified-train.jsonl`. Training updates all 30 answers in
each of two supervised steps with a base learning rate of 0.000015. Evaluation uses the
same visible answer prefix, low reasoning effort, and 2,048-token completion cap
for both checkpoints and both renderings. The amount of input text varies with
rendering. Native grading preserves JSON types and nested values. Successful
sample responses are reused on retries. The final comparison requires a
transport-successful response and matching prompt hashes for every pair. Keep
the held-out file and raw sample files private. The protocol, checkpoints, and
aggregate results can be shared without those files.

This measures a small in-distribution Apply adaptation on new source and input
from disjoint repositories. The interpreter artifacts are shared between the
training and evaluation partitions.

## Public course export

The trained comparison remains incomplete. The optimizer client was stopped
while waiting for allocation after the task was narrowed to dataset work.
The archived parent receipt describes the completed baseline only.

After preparation, run
`.venv-tinker/bin/python tools/operational_semantics/neural_pilot/run.py course`
to export `runs/neural-ir-apply-pilot/course-train.jsonl`. This command
validates the frozen public cohort hash and loads only the public data.
Each row has pinned source and license metadata, one native answer, and the
existing `neural_interpreter_apply` verifier. The exported cohort overlaps the
older positional jq and pointer families. Its 30 rows represent 15 distinct
public tasks with paired renderings. Existing frozen inputs remain valid.
