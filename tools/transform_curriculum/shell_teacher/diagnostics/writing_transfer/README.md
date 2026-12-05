# Held writing transfer after one matched SFT update

The gated Inkling checkpoint and the bounded-demonstration pilot each qualified zero of two final trees. The original-demonstration pilot qualified one. All six attempts reproduced the five concealed CLI batches. Five attempts failed the public omitted-argument case when the independent Python consumer called the library directly. None submitted a passing tree within six turns. [Checkpoint and native execution receipts](observed.json)

| Checkpoint | Supervised tokens in update | Library rung qualified | Whole-package rung qualified |
| --- | ---: | --- | --- |
| Gated starting checkpoint | 0 | No | No |
| Original incremental demonstrations | 6,858 | Yes | No |
| Bounded incremental demonstrations | 7,116 | No | No |

Both pilot clients started from the same frozen weights and took one optimizer step at the same learning rate on the same Hogan and Hana target artifacts. The edited texts and tool exchanges differ between arms. Their token counts therefore differ. Each evaluation allowed six turns, 2,600 total generated tokens and at most 1,750 tokens per response. No pilot checkpoint was promoted.

All six attempts used all six turns and generated 845–1,045 tokens of the 2,600-token allowance. The qualifying original-demonstration library attempt spent its last three turns on context handovers and never submitted. These receipts support measuring the ability to finish a passing tree separately from the ability to produce it.

The two rungs share one reserved development repository, syntax-tree/unist-util-position, commit `f7e6a973448608b0b9b20fdbc48a7b32f7630644`. Its original Node tests ran twice with calls forwarded to the real implementation. Three functions on seven distinct argument lists produced 21 native observations. The same two groups were public and five were concealed in all arms. The library rung supplies the Python CLI consumer. The whole-package rung starts with an empty target. Qualification checks the CLI and an independent import of the library, including the zero-argument call. A candidate also has to preserve the license and filesystem behavior. These overlapping rungs measure a single development workload.

From the repository root, replay the visible actions, rebuild all six final workspaces and run their graders locally. The first run fetches the pinned upstream tree if it is absent from the local cache.

```bash
PYTHONPATH=training HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-tinker/bin/python \
  tools/transform_curriculum/shell_teacher/diagnostics/writing_transfer/replay.py
```

The archive contains public model actions and their prompt digests. The replay checks the rendered prompts before every action. `fit.py` and `pilot.py` are the separate remote entry points for the isolated update and sampling measurements. [Upstream source and tests](https://github.com/syntax-tree/unist-util-position/tree/f7e6a973448608b0b9b20fdbc48a7b32f7630644) · [MIT notice](upstream-license.txt)
