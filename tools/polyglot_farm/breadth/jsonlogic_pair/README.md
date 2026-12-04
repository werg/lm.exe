# Paired JSON Logic interpreter training

JSON Logic encodes application rules as JSON. This slice covers scope
lookup, lazy branches, comparisons, reductions, array traversal and
missing field checks. It builds complete host JavaScript and positional
`lm.pseudo/1` evaluators for the admitted fragment. Encode prompts contain
public native examples. Apply prompts use the corresponding reusable
artifact and a separate rule and data argument.

The verified release contains 318 Stage17 rows from 116 authored public
workloads. Four rows teach complete Encode targets and 314 teach Apply.
Forty-nine project-held workloads produce 196 answer-free prompts across
the two dialects and two artifact forms. The native panel has four public
outcome-changing dialect contrasts and one held contrast.
[Native receipt](observed.json) · [Source manifest](source-manifest.json) · [Registry entries](registry-entries.json)

The two dialects come from pinned independent implementations. The
original JavaScript interpreter executes JSON Logic, and Panzi's Python
implementation executes CertLogic. Training rules come from a pinned Go
implementation's public compatibility suites. Held rules come from the
generic operator tests in the separate upstream CertLogic specification
project. The collector filters exact rule overlap before replay.

For each admitted rule, the native evaluator must reproduce its authored
expectation where available, and both portable artifacts must match the
complete native JSON value. An authored held conditional evaluates an
empty object as true in JSON Logic and false in CertLogic. Replacing the
artifact changes the returned branch. Stage17 rejects the wrong dialect
answer and rejects a positional artifact that disagrees with the prompt's
binding.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 UV_THREADPOOL_SIZE=1 \
  nice -n 19 ionice -c3 .venv-tinker/bin/python \
  tools/polyglot_farm/breadth/jsonlogic_pair/build.py
```

The default output is `runs/jsonlogic-paired/`. Native workers run
serially in fresh network-isolated worlds. Held prompts and oracles are
separate. No model calls or training runs are part of the collector.

If interrupted after native validation, rerun with
`--resume-native-sha256` set to the SHA-256 of `native.jsonl`. The
collector validates the frozen artifacts and each pinned fixture before
rendering the cached machine qualification. Use the existing
`encoder_campaign/course_views.py` with this source manifest to regenerate
the exact Encode and Apply registry views.
