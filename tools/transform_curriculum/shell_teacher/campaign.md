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

Fresh shell sessions put the complete UTF-8 source and starter file contents in
`/task.txt` when their JSON representation fits 64 KiB. Larger or non-text
trees include commands for ordered file listings, line ranges and byte ranges.
The standalone sampler measures its rendered first prompt with the response
reserve and omits the entire file section when it would exceed the context
window. All source remains available under `/src`. The teacher gets readable
worked public examples and exact fixtures under `/public`. The
`--expose-public-worlds` flag controls fixture access in the projected learner
episode. Campaign preparation records the starting token counts for both shell
routes.

To use the ordinary-shell teacher for oversized jobs, pass `--paged-shell`
to both `init` and `collect` in a separate `--out` campaign directory.
The eight complete-context jobs retain both writing views. The four oversized
jobs use the shell recorder's paged mode and export verified incremental
windows. A fresh paged teacher can issue `NEXT` for the next source range,
starting at the source entry and continuing through the remaining files in
path order. `PAGE` can still request bounded public listings, search matches
and arbitrary read ranges. The recorder requires a successful source read
before the first write and reruns the navigation during qualification.

An agent using the normal shell can fetch several sequential pages in one call.
For example, run `.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/record.py read-next --session "$session" --pages 8`.
The command streams source text directly. Each page has its own replayable read
in the student trajectory. Repeat the command to continue from the saved
position or use a targeted read to inspect another file. The recorder accepts
up to 16 pages per call and reports `"done": true` at the end of the source.
For a teacher using the recorder directly, pipe `{"tool":"next"}` to
`record.py page --session SESSION`.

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

The paged ordinary-shell sampler binds its context and cumulative input budget
to the session. Its defaults are 16,384 tokens per window and 131,072 input
tokens across calls. A handover retains the task, changed paths, recent source
pages and the last public result for the recorded target tree. The teacher can
reopen any source page or target file. A local production-renderer replay of
the CSV archive exercised four handovers across 28 turns using a 9,000-token
test window. It reproduced every prompt digest when resumed against the final
workspace. Lowering the cumulative input budget to 24,000 stopped the replay
at 22,694 tokens. [Handover receipt](paged-prompt-observed.json)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/paged_prompt_replay.py \
  --session "$paged_replay_dir"
```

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

The historical [campaign manifest](campaign-manifest.json) measures 36 native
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

After a run, `sampled_results.py --campaign DIR --out RESULTS --check-last-tree --replay-prompts` renders the prompts again with the cached tokenizer, checks each actual response against its original input and budget, and verifies the last recorded filesystem in a fresh replay. A passing workspace reached without a teacher submission is labeled separately. The output contains one row per verified view, and it emits a registry fragment when it finds qualifying work.

### Public feedback during authoring

Fresh shell campaigns give the teacher the exact target entry point, any required source-copy paths, and an instruction to complete a small runnable piece early. The recorder runs the existing native public verifier whenever a shell command changes the target tree. It returns the verdict alongside the shell output, including a build error or the first public behavioral difference. Reads and edits that leave the same bytes and modes incur no verification cost. A successful check belongs to the exact tree it verified. Submission still runs concealed verification and replays the projected student edits.

For a matched comparison, prepare a second output directory with `campaign.py prepare --no-public-after-write --out DIR`. This control uses the previous guidance and teacher-requested public checks. Each campaign records its mode in the manifest. Prepare and initialize each directory before running its batch. Keep the teacher checkpoint, tasks, seeds, token limits and grading fixtures fixed. Report completed hidden-verified ports per task, first changed tree, first public verdict and remaining repair budget. The two arms measure the combined guidance and feedback change.

## Eight-task base-model pilot

The base Inkling model used its full allowance of 8,000 generated tokens on each of eight pinned OSS tasks. Across 174 calls the sampler recorded 1,509,552 input tokens including repeated context. The longest single prompt was 28,068 tokens. Six tasks changed the target workspace, two ended without a write, and none reached a submission. Independent native grading of all six changed workspaces also yielded zero complete ports. The original batch therefore supplied zero positive whole-port demonstrations. [Per-task results and protocol digests](eight-task-observed.json)

The outcomes identify different points where writing broke down.

| Observed last workspace | Tasks |
| --- | --- |
| No write | JavaScript JSON Patch → Go and mawk |
| No runnable entry point | Python TOML → Go |
| Build failed | C zlib → Go and Ruby Hana → Go |
| Required source license missing at the first public check | Three Mustache engine ports targeting Python, JavaScript and Ruby |

This pilot changed the harness during collection. The original parser rejected ten consecutive replies on each of three tasks. The corrected parser recognizes the base renderer's literal shell argument envelope. Continuations reused the already sampled tokens, original prompts, and feedback. Four later tasks also received explicit instructions to write one component per command. Seven tasks continued past the initial ten-turn ceiling with their original token budgets. The final Ruby continuation capped individual replies at 1,800 tokens. These differences prevent a controlled comparison of the two prompts. [Per-task continuation boundaries](eight-task-observed.json)

Three offline repairs now supply incremental teacher targets. The Python Hogan scanner/parser repair reproduces native token positions and syntax trees on 144 training templates and partials and 43 held ones. The Go zlib repair passes 15 native comparisons, including error exits. The Ruby Mustache renderer passes 130 official templates and 39 independent held templates, including filesystem effects. Each task starts with the sampled implementation and exposes its failure before the correction. [Hogan component repair](../mustache/repair_component.py) · [zlib native comparisons and replay](../zlib_sampled/README.md) · [Ruby renderer qualification](../mustache/repair_ruby.py)
