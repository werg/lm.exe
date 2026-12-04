# Stage17 encoder downstream reward

The optional Stage17B visual-loop reward trains the source-to-IR policy on
whether a frozen downstream model can execute its submitted CommonJS shared-IR
package. Use a named source of train-only `repo_transform_cli` rows targeting
`lm.pseudo/1` and the `pseudo_apply` CommonJS ABI. Keep concealed cases in
`verifier.private_cases` and public examples in `verifier.public_cases`.

Merge these keys into a Stage17B configuration with a positive
`vloop_tasks_per_step`:

```json
{
  "visual_loop_sources": [
    {"name": "encoder-native", "path": "runs/example-encoder-tasks/train.jsonl", "repeat": 1}
  ],
  "downstream_encoder_sources": ["encoder-native"],
  "downstream_executor_checkpoint": "base",
  "downstream_executor_max_tokens": 2048
}
```

`base` selects the immutable base model. An explicit `tinker://…/sampler_weights/…`
URI selects a frozen checkpoint. The optional `downstream_executor_model`
configures its renderer when the model differs from the encoder model.
`downstream_encoder_sources` defaults to empty. The trainer's `--dry-run`
validates the selected source and checks its normal workspace entry point
without creating a sampler or optimizer client.

Each selected encoder must publish a package that passes the usual native
verification. The trainer checks out that exact immutable artifact and
re-executes its compact IR on the concealed training cases. If the VM matches
the trusted native observations, the trainer sends one fresh, independent
completion request per case to the frozen executor. It supplies the complete
IR module graph, entry point and initial inputs. No case IDs, native answers,
source program, encoder trajectory, or prior executor answers enter that
request. Native call outcomes, filesystem contents and root mode must match
for every case before the episode can earn positive reward or advantage.
Public tool scores are excluded from shaping for these rows.

Per-step `encoder_downstream` metrics count VM and executor native agreement,
call matches, filesystem matches, executor fidelity to the submitted IR,
tokens and completion statuses. Trajectories record those diagnostics
without hidden fixtures or answers. An unavailable executor sample excludes
the episode from the update. A malformed, truncated or incorrect completion
earns no semantic reward. A prompt over the configured budget is also
ineligible. Selected rows do not change the behavior of other pools.

When the complete deterministic IR exceeds the executor's context, Stage17 opens
the same read-only paged package interface used for Round 1 and free-pseudocode
Apply. It charges every sampled search/read and observation turn and records
the page and context-reset counts alongside semantic accuracy. A native/VM
mismatch still ends the episode before any downstream call.
