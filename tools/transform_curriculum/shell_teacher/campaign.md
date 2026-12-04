# Native writing campaign

The campaign reuses native-qualified train tasks from the pinned input groups
in [campaign-sources.json](campaign-sources.json). It balances source
repository, semantic domain, source size, and target language. It preserves
the original accepted native public and concealed panels.

```bash
export PYTHONPATH=training
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/campaign.py prepare
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/campaign.py init
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/campaign.py collect
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/campaign.py replay
```

All four commands are local. Preparation uses the cached Inkling tokenizer to
measure the complete one-shot packet and the ordinary-shell starting packet
independently. The one-shot cutoff reserves 8,192 generated tokens inside a
32,768-token window. A fit is a prompt budget result. The previously unseen
answer still needs to fit the reserve. Archive-backed workspaces and packets
over budget go to the paged learner.

To use the ordinary-shell teacher for oversized jobs, pass `--paged-shell`
to both `init` and `collect` in a separate `--out` campaign directory.
The eight complete-context jobs retain both writing views. The four oversized
jobs use the shell recorder's paged mode and export verified incremental
windows. A paged teacher can issue `PAGE` requests for bounded public listings,
search matches and read ranges. The recorder requires a successful source read
before the first write and reruns the navigation during qualification.

The local paged replay uses the archived Ruby CSV shell writes and reads the
public source ranges inspected by that teacher. It checks the original artifact
identity, public and concealed verification, and the window handoff.
[Replay receipt](paged-observed.json)

```bash
paged_replay_dir=$(mktemp -d)
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/paged_replay.py --out "$paged_replay_dir"
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/paged_replay.py --publish-replay "$paged_replay_dir"
```

Publication checks the shard against the verified receipt and writes the train
rows, report, and registry under `runs/shell-paged-native-release`.

The initializer opens the ordinary shell recorder with its mounted public
fixtures. Its status file lists the session and optional standalone sampling
commands for ordinary shell and paged routes. These commands require separate
authorization for remote sampling. A developer can also write through
`record.py exec`, run `record.py public`, and seal with `record.py finish`.
Repeat `init` or `collect` against the same output directory to resume.
Independent failure stays with its task and completed sessions remain intact.

The collector archives verified ordinary-shell transcripts and training views,
or verified paged window views, under `qualified/`. Its counts distinguish
opened sessions, actual attempts, and accepted submissions. The offline replay
restores the recorded Chevron archive and checks native qualification, exact
artifact identity, and the digest of the reproduced views.

The checked [campaign manifest](campaign-manifest.json) measures 36 native
tasks. Of those, 20 fit the complete prompt budget and 16 need paging. The
first cohort uses 12 distinct source repositories, with eight ordinary-shell
tasks and four paged tasks spanning the three measured source-size bands.
Each proposed sampler session is capped at ten turns and 8,192 generated
tokens. The optional paged command also inherits its 131,072-token cumulative
prompt limit.

## Bounded sampling and native adjudication

`sample_batch.py plan` prints a fixed selection and the generated-token allocation without connecting to a sampler. The `sample` action runs it one task at a time, saves each result independently, and reuses a saved response when resuming an interrupted job. An issued call with no recoverable response stays unresolved so that a retry cannot silently double-charge its allowance. Use a fresh campaign output to compare different sampling protocols. The main model receives no optimizer updates from this collector.

```bash
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/sample_batch.py plan \
    --campaign runs/shell-teacher-campaign-final --tasks 8 --generated-tokens 64000
```

By default the batch includes the complete-context shell routes and limits individual replies to 1,800 tokens. A truncated script leaves the workspace intact. The teacher can issue a shorter command with its remaining budget. Use `--include-paged` on a campaign prepared for paged shell projection to include larger closures. The budget counts generated tokens. Prompt processing and provider prices are separate.

After a run, `sampled_results.py --campaign DIR --out RESULTS --check-last-tree` reconciles the actual returned samples with their prompt digests and verifies the last recorded filesystem in a fresh replay. A passing workspace reached without a teacher submission is labeled separately. The output contains one row per verified view, and it emits a registry fragment when it finds qualifying work.
