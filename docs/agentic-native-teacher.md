# Agentic teacher for oversized native repositories

The agentic teacher uses the existing dual-tree tools on native transformation rows. It gives the model the target contract and a bounded source view, supports revision-aware paged and batched reads, and runs public builds in fresh isolated checkouts. It tracks per-request context and completion limits separately from cumulative prompt tokens, cumulative completion tokens and turns.

Each private completion is saved before its action is applied. A saved environment checkpoint captures the target tree, tool history and current window. Resuming the same output directory checks the row, model and budget protocol, restores the checkpoint, and reuses a saved completion only when its prompt hash and token cap agree. The environment carries work notes, target signatures and recent public evidence through handover. Private verification occurs only after a passing public test on the current target. Supervised windows are emitted only after final private verification on a training row.

Two live gated Tier3C runs used the pinned 11-file libyaml source closure, totaling 385,552 bytes. The target contract called for an offline standalone Go event-stream parser.

| Run | Context cap | Prompt tokens across calls | Completion tokens | What happened |
| --- | ---: | ---: | ---: | --- |
| Navigation-first | 12,288 | 76,984 | 1,237 | Seven paged reads, two automatic handovers, no target edits |
| Build-first | 24,576 | 130,632 | 2,467 | Twelve paged reads, one handover, three edited files and a real public build failure for an unused Go variable |

The two runs differ in both context budget and build guidance. Both exhausted the 16-turn budget and emitted zero distillation rows. A separate local check on the same libyaml checkout read two files in a single batch, requested handover, resumed in a fresh environment, and continued the original source cursor against the restored revision. A checkpoint from the navigation-first live run also restored its six tool turns and source-read accounting.

The checked-in protocols and result receipts omit private completions. Reproduction requires the native closure rows and the Tinker profile used for the selected sampler.

```bash
.venv-tinker/bin/python tools/transform_curriculum/agent_teacher.py \
  --id w53-libyaml-0 --visible-channel --output runs/agent-teacher-libyaml-local \
  --turns 16 --context 24576 --step-tokens 6144 --generated-tokens 32000 --prompt-tokens 155648
```

[Navigation-first protocol](../runs/agent-teacher-libyaml/protocol.json), [navigation-first result](../runs/agent-teacher-libyaml/result.json), [build-first protocol](../runs/agent-teacher-libyaml-build-first/protocol.json), [build-first result](../runs/agent-teacher-libyaml-build-first/result.json)
