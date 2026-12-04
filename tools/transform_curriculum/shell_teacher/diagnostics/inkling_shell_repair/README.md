# Inkling JSON Patch repair

Inkling-2-Mini wrote two partial Go revisions of the pinned Starcounter-Jack JSON Patch workload. Both automatic public builds failed, and the sampled run ended without submitting a target. A fresh ordinary-shell GPT-6.2 Sol agent took over the exact target tree after event 15 and worked from the public task, the source checkout, and the public tests. Its recorded change completed validation and the CLI entry point. The sealed target passed 4 public and 36 concealed fixtures.

The archive contains both actors’ shell logs and filesystem transitions, the frozen student protocol, state and disposition, and the student’s visible commands and tool feedback. Its receipt maps projected messages to recorder events and sampled student turns. The training row retains the student’s two edits and two public checks as masked context. The production SFT renderer and OPSD extractor supervise only the teacher’s projected edit and public check. The projection omits shell read-only commands and the verifier harness's submission text.

Restore the ordinary bulk-ports training bundle, then run this from the repository root to verify the archived evidence and regenerate the shard and registry fragment.

```bash
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/inkling_shell_repair/replay.py
```

Replaying uses the pinned training task from `runs/bulk-ports/curriculum/train.jsonl` with its native verifier. The output is written to `runs/shell-write-feedback-check/inkling-shell-repair/`.
