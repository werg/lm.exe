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
