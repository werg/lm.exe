# Bounded repository edits and observed mawk repair

The seven bounded views reconstruct the exact target trees and published artifact
identities of the [ordinary-shell Sol cohort](../ordinary_ports/observed.json).
The original recordings and views are preserved. Each reconstructed view uses
the original public task and source context, then splits the recorded shell
write into repository edits. Large text files use unique temporary markers to
append complete line ranges. The last replacement removes the marker. Replay
checks the target tree before native grading, compares public feedback with the
original observation, runs the concealed suite and checks the published
artifact again after checkout.

The production Inkling 2 Mini SFT and OPSD renderers check all supervised action
positions. Six original first edits exceed 1,800 rendered tokens. The seven
reconstructions use 20 edits, from one to five per task, with a maximum of
1,749 rendered tokens across edits, public test requests and final submissions.
The largest SFT context is 29,857 tokens. The seven recordings all passed their
first write. [Bounded receipt](observed.json)

The mawk continuation starts from the [released faulty Inkling C artifact](../faulty_apply/observed.json).
The manual sampler had exhausted its budget. The repair teacher first ran the
native public verifier on that exact tree and received a stdout mismatch
starting at byte 40 in the upstream `ct_length.awk` fixture. It read the pinned
AWK script and the student's C through the ordinary-shell recorder. The original
branch printed the whole suffix inside parentheses and subsequently processed
the same suffix again. The repair changes that branch to emit literal `($0)`
while preserving the student's existing scan of the suffix. Both public batches
then passed, followed by both concealed batches. The repaired artifact has its
own identity. The projected prefix masks all three student writes. The observed
failure check, localized replacement and passing check carry loss, and the
qualification harness seal is omitted from training. [Repair receipt](mawk-observed.json)

Run from the repository root with the Stage 5 source bundle restored, the Inkling
tokenizer cached and the native toolchains installed.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/bounded_ports/replay.py
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/bounded_ports/repair.py
```

Each command accepts `--runs` for the restored source tree and `--out` for the
generated shard, report and registry. The original and reconstructed Sol views
share a task and artifact identity in the course registry. The mawk repair
uses a distinct artifact and continuation training row.
