# Native Apply pairs for the archived mawk and Mustache ports

`public-inputs.json.gz` preserves the recorded final artifact trees, pinned public train
fixtures and publication notices for two Inkling shell campaign sessions and their
qualified Sol counterparts. All four artifacts are model-derived ports of the pinned
OSS workloads. The archive identifies the upstream repositories and revisions and
preserves the historical session and qualification identities. It omits concealed
fixtures, session transcripts, model turns and private verifier inputs.

| Workload | Public fixture | Paired observation |
| --- | --- | --- |
| C port of mawk's `ct_length.awk` | `examples/ct_length.awk` | Both exit 0. Only stdout differs. |
| C port of mawk's `ct_length.awk` | `examples/eatc.awk` | Both exit 0 with identical streams and final world. |
| Ruby port of mustache.js | Six train cases from mustache/spec | Inkling exits 1 with `NameError` and leaves the input files intact. Sol exits 0 and writes all six results. |

From the repository root, render and verify the train-only export locally with the
cached Inkling tokenizer, bubblewrap, a static C toolchain and Ruby 3.4.13 from Nix.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply/collect.py
```

The producer restores the authenticated artifact trees, runs each pair twice in fresh
sandboxes and checks the corrected artifacts against the original public oracles.
The prompt supplies each implementation and its fixture. The answer records exact UTF-8
streams, the exit code, the Ruby exception class when applicable, and every final path,
file content and permission mode under `/world`. The process environment is cleared by
the CLI sandbox before its fixed defaults and any case overrides are set. The export
excludes execution time, machine-local paths and filesystem metadata outside this
observation. The pinned Ruby version preserves the exact exception diagnostic format.

The Stage 17 verifier accepts each artifact's measured result, accepts the substituted
answer on the agreement pair, and rejects it on both disagreement pairs. It also
rejects a changed exit code and, when there is a world file, a changed file body.
The producer checks that each row has a supervised target within the 24,576-token budget.

The command writes `apply-train.jsonl`, `apply-report.json`, `registry.json` and
the digested notice files to `runs/faulty-apply`. The checked-in `observed.json` records
the corresponding run. With the original local sessions and fixture repositories
available, `--capture` also reconstructs the pinned input archive.
