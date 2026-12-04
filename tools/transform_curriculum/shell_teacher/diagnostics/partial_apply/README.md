# Native CLI partial effects

The training shards replay literal regression fixtures from two independent
upstream projects. Every command starts in a fresh sandbox. The producer
checks the materialized input against the fixture, records the exit code and
exact streams and final filesystem bytes, and repeats the whole invocation.
Each shard uses the shared status, filesystem delta and complete observation
graders. The model prompt provides the command, initial bytes and relevant
documentation or implementation excerpts. These are CLI behavior tasks.

| Upstream test | Native versions | Observed contrasts |
| --- | --- | --- |
| [Git mixed-hunk Apply](https://github.com/git/git/blob/67ad42147a7acc2af6074753ebd03d904476118f/t/t4117-apply-reject.sh) | 2.53.0 and 2.46.0 | Both mixed modes exit 1. Atomic mode leaves the world unchanged. Reject mode applies the matching hunk and writes a reject file. The mixed rename also removes the old path and writes the new path. Both modes agree on the clean patch. |
| [GNU coreutils same-basename copies and moves](https://github.com/coreutils/coreutils/blob/c0f8514d989184921d9b12a4d103a7b23abc5af8/tests/mv/childproof.sh) | 9.12 and 9.8 | Plain `cp` and `mv` commit the first transfer, reject the second, and exit 1. Numbered-backup `cp` succeeds and preserves the earlier destination bytes in its backup. |

For Git, setup reproduces the upstream patch construction and runs `git apply`
on the resulting files outside the setup repository. The negative reject
invocations are checked both exactly as in the upstream test and under the
verbose mode used for the paired observations. The clean reject comparator and
atomic rename comparator use the same upstream fixtures under the alternate
mode. For coreutils, the producer extracts the setup and first three command
operands directly from the upstream script and supplies the same files to both
releases. The producer omits the later hard-link-specific cases.

The Git add-on exports 18 rows. The coreutils add-on exports 12 rows. All own
answers are accepted. Swaps are accepted only when the two observations agree
at the requested grade. The runtime receipts preserve both exact executable
pins and pinned upstream notices. [Git receipt](observed.json) · [Coreutils
receipt](coreutils-observed.json)

Run from the repository root with the pinned Ubuntu/Nix programs, bubblewrap,
and the cached Inkling tokenizer.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/partial_apply/git_apply.py
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/partial_apply/coreutils.py
```

The commands independently reproduce the checked-in evidence and write shards,
registries, and notices under `runs/partial-native-apply` and
`runs/partial-native-coreutils`. Both accept `--out` for a clean destination.
