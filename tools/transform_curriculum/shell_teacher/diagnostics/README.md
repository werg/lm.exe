# Mustache notice-only replay

The three Mustache worktrees in the eight-task shell teacher batch failed the
same source notice check. The replay verifies the archived campaign manifest,
teacher results, final target snapshots, and protected source snapshots, then
reproduces each original public rejection. It copies `src://LICENSE` byte for
byte to `dst://source-notices/LICENSE` in a temporary directory and reruns the
same public grader.

From the repository root, with the archived campaign under
`runs/shell-teacher-campaign-final` and the Tinker environment installed:

```bash
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/mustache_notices.py
```

[Recorded replay](mustache-notices-observed.json)

| Port | Archived components | Failure after copying notice |
| --- | --- | --- |
| Hogan.js to Chevron | `modules/hogan.py` | Required CLI `main.py` missing |
| Mustache Ruby to Hogan.js | `modules/parser.mjs` | Required CLI `main.mjs` missing |
| Mustache.js to Mustache Ruby | `main.rb` imports `lib/mustache.rb` | Wrong final file contents at `generated/1/result`, the official delimiter fixture `specs/delimiters.json/Pair Behavior` |

Zero of three notice-only replays passed public grading. The replay did not
run concealed cases, export training examples, or edit the archive.

## Where the original eight attempts spent their turns

The original recorder rejected 30 tool responses and passed another 39 JSON tool envelopes literally to Bash. The current decoder recovers the inner script in all 69 recorded cases. Among the six tasks with a write, the first filesystem change landed between turns 14 and 26. Each teacher had spent 853 to 1,094 generated tokens before starting that first write. The two remaining tasks never changed the target. All eight final replies reached the token limit without a committed action. Seven of those replies contained unfinished source writes. Across the batch the teachers made zero explicit native public check or submission requests. A teacher could still run its own shell tests. [Per-task measurements](eight-task-writes-observed.json)

Run `.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/eight_task_writes.py` from the repository root to reproduce the measurements from the frozen campaign.

## Fresh JavaScript to Go authoring trial

A Codex Sol teacher ported the pinned Starcounter-Jack JSON Patch workload in a fresh ordinary shell. It received the public task, source, public fixtures and feedback on its own writes. Initial source inspection also used the public source checkout before recording. The target started empty. The teacher used two read-only recorded commands and one command that created two Go files and the upstream notice. That command built and exercised the target. The recorder returned a pass on the four public fixtures, and independent qualification passed 36 concealed fixtures across eight batches. The one-shot and incremental student views reproduced the same artifact. [Qualification receipt](json-patch-pilot.json)

The original Inkling attempt on this workload ended during its first large write. The fresh teacher used a different model and budget, and its first recorded write already passed. This trial establishes that the authoring and distillation path works on this workload. Measuring the change in Inkling completion rate needs matched runs. [Matched campaign procedure](../campaign.md#public-feedback-during-authoring)

After restoring the Stage 5 training bundle, run `.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/replay_json_patch.py`. The replay reconstructs the target from its archived shell transitions, reruns the original verifiers, compares the student views byte for byte and checks that removing either Go module breaks the build. [Public shell archive](json-patch-shell.json.gz)

## Matched Inkling writing feedback trial

The manual and automatic campaigns each allocate 8,000 generated tokens, 30 turns and at most 1,800 tokens per reply on each of the same eight tasks. The automatic campaign adds task-specific writing instructions and a native public check after each changed target tree. The manual campaign gives teachers the same public fixtures and runs the native check when they request it.

Run the prompt audit and independent last-tree grading after sampling either arm. Each arm writes its own export and verification receipts:

```bash
for arm in manual automatic; do
  campaign="runs/shell-write-feedback-check/$arm"
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/sampled_results.py \
    --campaign "$campaign" --out "$campaign/export" --check-last-tree --replay-prompts
done
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/paired_write_feedback.py \
  --out runs/shell-write-feedback-check/matched-report.json
```

The matched report binds both frozen plans and counts recorded generation even for unfinished jobs. Unresolved reservations are reported separately from observed responses. First-write and first-verdict measurements include the turn, tokens already spent when the turn began and repair tokens available after the turn.

| Observed outcome | Manual | Automatic |
| --- | ---: | ---: |
| Completed sampling tasks | 8 | 8 |
| Calls replayed offline | 176 | 182 |
| Generated tokens | 51,504 | 49,946 |
| Prompt tokens | 2,628,616 | 2,735,905 |
| Changing writes | 9 across 6 tasks | 19 across 5 tasks |
| Teacher-visible public checks | 0 | 19 |
| Teacher submissions | 0 | 0 |
| Independently verified final trees | 0 | 0 |

Every changed final tree failed its independent native public check, leaving zero trees eligible for concealed grading and zero verified training views. The six changed manual trees failed on two missing entry points, two builds, one missing upstream notice and one semantic mismatch. The five changed automatic trees failed on three missing entry points, one build and one semantic mismatch. Every teacher-visible public check failed. The trial used 101,450 generated tokens against its 128,000-token allocation, and all 358 calls were reconciled. [Matched per-task receipts](paired-write-feedback-observed.json)
