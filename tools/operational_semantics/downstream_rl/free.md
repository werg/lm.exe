# Free-form pseudocode encoder and Apply

The opt-in Stage17 phase accepts a directory of plain-text modules, an entry and the CommonJS call interface. The encoder writes the repository through the ordinary filesystem tools. Each frozen executor receives the exact submitted text plus the initial world and calls. Source code, fixture names and native expected outputs are withheld from both pseudocode executions. The grader independently compares ordered call outcomes, errors, file contents, modes and symlink targets with the native observations.

A full prompt is used when it fits. For larger packages the executor receives an entry page and a file index and can request more pages using revision-bound cursors, or hand over a bounded state note. Retrieval, repeated prefixes and handovers are charged to the inference record. The raw-source comparison uses the same retrieval protocol.

Both separately identified frozen models must match every scored world. The compression term uses the encoder tokenizer and counts the serialized candidate files including paths and text assets. The execution-cost term compares generated tokens against a matched, correctly executed raw-source run on every case. The scorer records downstream time separately. An unavailable sampler is recorded as a transport failure. A structurally valid artifact alone earns zero.

The portable native pool contains 45 real packages and 418 concealed native worlds. The source programs and notices are included in the hash-checked archive. All rows can be restored and opened by the normal trainer. This phase stays separate from the default deterministic-IR course while cross-play mastery is unestablished. [Native evidence](free-observed.json) · [Trainer dry run](free-dry-run.json)

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/free_course.py --restore
PYTHONPATH=training .venv-tinker/bin/python -m tinker_js.stage17b_unified_rl --dry-run --config runs/free-pseudo/stage17.json
```

A base-model writer encoded the two-module is-plain-object package using only the source. Its first application under each frozen model failed the output contract. With the same artifact and a prompt specifying the filesystem array, both executors passed the public batch. Both matched the filesystem but missed a concealed return value. When given the upstream isobject dependency as a control, both reproduced that dependency's native outputs and disagreed with the original package on the discriminating input. These are repeated measurements on one training package. The hidden observations were withheld from all model prompts. [Original pilot](free-pilot-observed.json) · [Same-artifact schema comparison](free-schema-pilot-observed.json)

## Expanded opt-in release

The expanded archive adds 21 native-checked objectives across 20 independent
roots and one new world family for an existing root. It contains 66 objectives
over 65 roots and 580 concealed native worlds. All 183 new source-and-world
combinations passed native replay. The original 45 rows retain their exact bytes.
These are native task qualifications. The regular Stage 5 optimizer pools
exclude both free-form archives.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/downstream_rl/free_course.py \
  --restore-expanded --out runs/free-pseudo-expanded-restored
PYTHONPATH=training .venv-tinker/bin/python -m tinker_js.stage17b_unified_rl \
  --dry-run --config runs/free-pseudo-expanded-restored/stage17.json
```

[Native receipt](free-expanded-observed.json) ·
[Separate trainer dry run](free-expanded-dry-run.json).

The named control release adds 14 qualified package roots and 188 replayed
source-and-world combinations to the previous opt-in archive. It contains 80
objectives across 79 roots and 754 concealed native worlds. Restore it with
`free_course.py --restore-control --out runs/free-pseudo-control-restored`.
The canonical course records only its inventory receipt.
[Native receipt](free-control-observed.json) · [Trainer dry run](free-control-dry-run.json).

Live free-form producer optimization requires held-out Round 1 predictions from
its configured frozen downstream executor. Supply those predictions when generating
the recipe with `--round1-predictions`. Dry runs and frozen diagnostic sampling
can exercise this interface before the executor reaches the roadmap threshold.
[Panel and scoring protocol](round1/README.md).
