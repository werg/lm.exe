# Verified interpreter-component teachers

The teacher receives an upstream operational packet, a scaffold and public examples. It proposes bodies for the missing operations. Public execution can supply feedback for a second proposal. The collector fixes the public-passing answer before the independent native queries are evaluated. The training export contains the public packet and accepted answer.

A small base-model pilot filled the stream-combination operation in a jq shared-IR interpreter. Its second answer used array spread, which the shared compiler initially rejected. After implementing array spread with iterator and sparse-array semantics, the **unchanged** answer passed all 19 public checks and nine previously unseen checks. Two unseen checks exercise the changed component directly and seven test preservation of other behavior. This is scaffolded component synthesis in an upstream jq workload. [Regrade receipt](observed.json)

The eight-turn Ruby Hana → Go JSON Patch pilot yielded no accepted repository. It spent 7,000 generated tokens, reached edits, and exhausted its budget before a verified submission. Its attempts stay out of supervised success data.

Run this pilot with the project Tinker environment and the imported interpreter task data, for example:

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/component_teacher/collect.py --rows runs/jq-interpreter-ladder-final/train.jsonl --id jq-fade-lm.pseudo-stream-operation-train --out runs/new-teacher-jq
```

For a frozen historical session that failed public checks before query reveal, `regrade.py --session SESSION --out NEW_OUT` binds the response hash, renderer-prompt receipt, original task hash and current IR implementation. It replays public and private checks without sampling again.
