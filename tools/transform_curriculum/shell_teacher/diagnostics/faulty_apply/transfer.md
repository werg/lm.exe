# Revision-pair transfer pilot

The isolated experiment compares one SFT update on the existing Apply course with
one on new upstream revision pairs. Both clients start at the same gated Inkling
training checkpoint. The frozen parent supplies a third scoring arm.

Each update uses two native revision pairs from different train repositories.
Each pair contributes both full observations, a status answer for one revision
and a filesystem delta for the other. The second pair reverses the two shorter
assignments. Each arm gets eight equally weighted examples, one update at
0.000015, a 24,576-token limit per sequence, a 98,304-token batch context
budget and a 3,072-token batch supervision budget. Among feasible targeted
batches, selection maximizes coverage of same-exit exception changes,
different final worlds, failures after a write and empty final worlds.
Selection then minimizes the difference in supervised tokens between the
two arms, followed by the difference in context tokens. The receipt gives
actual tokens, which can differ while retaining whole native answers.

Every arm receives the same original full-observation request, temperature,
seed and 768-token response cap. The evaluation takes the first differing
native pair in lexicographic fixture order per fresh held repository for
which both answers fit. It also takes the first eligible agreement pair
across the panel when one exists. Selection uses native receipts before
examining any predictions. All revisions run twice in fresh worlds.
The raw answer must match the full observation. Pair accuracy requires both
revision-specific answers. The scorer also evaluates reciprocal answer swaps
and the always-successful, unchanged-world answer on those same requests.

## Observed transfer

| Checkpoint | Supervised tokens | Full observations | Both members correct | Correct final worlds |
| --- | ---: | ---: | ---: | ---: |
| Gated parent | 0 | 4/6 | 1/3 | 4/6 |
| One update on the prior course | 949 | 3/6 | 1/3 | 4/6 |
| One update on new revision pairs | 863 | 2/6 | 1/3 | 3/6 |

Both updates received four full targets, two short targets and two delta targets.
Their batches used 49,179 and 35,961 context tokens respectively. All 18 held
answers parsed as complete JSON. None included a visible read-only source path.
All arms reproduced the agreeing pair and missed at least one member of both
divergent pairs. The targeted arm included a nonexistent `missing.py` in
both final worlds for the unify invocation and predicted success for both
add-trailing-comma revisions when both actually exited 1. This was a
development measurement on two repositories. Both checkpoints stayed isolated.
[Visible answers, per-field and pair scores, and frozen protocol](transfer-observed.json)

The frozen pilot training inputs are archived with the experiment. The shipped
course subsequently added verbatim, pinned TOML dependency source to 42 prompts.
All 66 task IDs, native targets and verifiers are identical across the two
versions. The pilot measures the original prompts. [Current native source and notices](../../../../operator_portfolio/attainability/executor/README.md)

From the repository root, restore the standard course, reproduce the held
native panel with the referenced collector, and replay the recorded visible
answers using the cached tokenizer. These commands do not call a model service.

```bash
python3 tools/operator_portfolio/data_bundle.py restore --runs runs
export PYTHONPATH=training HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv-tinker/bin/python tools/operator_portfolio/attainability/executor/revisions.py --split heldout
dir=tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply
for arm in frozen control targeted; do
  .venv-tinker/bin/python "$dir/transfer.py" replay --arm "$arm" \
    --held runs/executor-revision-pairs/held.jsonl --archive "$dir/transfer-observed.json" \
    --out runs/operator-repair-transfer/portable-replay
done
```

## Matched dependency-context follow-up

The follow-up uses the shipped, dependency-enriched training shard. It fixes
the original eight training IDs and their order, all 863 supervised tokens,
the initial checkpoint, learning rate, optimizer step, decoding, and six held
requests. The actual training context grows from 35,961 to 94,901 tokens
under the same 98,304-token batch limit. The launcher checks every native
target and verifier against the frozen input shard before it fits the
isolated checkpoint. The original control and gated measurements are reused.

The dependency-enriched checkpoint matched 2/6 full observations, 3/6 final worlds and 1/3 pairs. The six per-row field verdicts matched the original targeted update. Every reply parsed, and the sole fully correct pair was the agreement fixture. [Grounded checkpoint, replies and scores](grounded-transfer-observed.json)

Replay the enriched checkpoint's answers from the same directory and environment.

```bash
.venv-tinker/bin/python "$dir/transfer.py" replay --arm targeted --grounded-followup \
  --train runs/executor-revision-pairs/train.jsonl --held runs/executor-revision-pairs/held.jsonl \
  --archive "$dir/grounded-transfer-observed.json" --out runs/operator-repair-transfer/grounded-replay
```
