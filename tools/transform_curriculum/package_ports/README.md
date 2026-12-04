# Whole-package SemVer and Base58 translation

This tranche supplies empty-target Stage17 tasks and verified incremental
reference trajectories in both directions among JavaScript, Go, and Python.
Each task supplies the pinned source runtime closure. Each reference installs a
different, independently maintained upstream implementation behind a thin
native file adapter. The trajectory demonstrates one runnable target for the
shared behavior. It makes no claim that the peer repository was produced by
translating the source.

| Profile | JavaScript | Go | Python |
| --- | --- | --- | --- |
| SemVer parsing, precedence and range membership | [npm/node-semver](https://github.com/npm/node-semver) | [Masterminds/semver](https://github.com/Masterminds/semver) | [python-semanticversion](https://github.com/rbarrois/python-semanticversion) |
| Bitcoin-alphabet Base58 encoding and decoding | [base-x](https://github.com/cryptocoinjs/base-x) | [mr-tron/base58](https://github.com/mr-tron/base58) | [keis/base58](https://github.com/keis/base58) |

SemVer preserves npm's multi-file CLI and library closure, including classes,
comparison and parsing functions, internal modules, range routines, and the
grammar. Each sandboxed process reads authored requests from nested input
paths, writes compact results to nested output paths, and leaves inputs intact.
The native verifier compares the final directory tree and process streams.

Authored operations from each pinned JavaScript suite are used for public and
concealed training panels. Authored Go and Python operations are held separately.
An operation occurring in both pools goes to held. Three native implementations
must agree before an operation is admitted. Divergent dialects and options stay
outside the shared profile. The release includes the selected operations with
their upstream fixture file hashes and includes the notices for all three
implementations. The held JSONL is for independent evaluation.

Run the generator with the repository's native Go, Node, and Python runtimes.
It fetches the pinned revisions when they are missing and performs builds and
fixture execution inside the existing sandbox.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/package_ports/collect.py
```

By default, each family writes its train and held shards, qualification
receipt, and registry to its own directory below `runs/whole-package-ports`.
Use `--family semver` or `--family base58` to qualify one family.

## JMESPath

The JMESPath tranche supplies complete source runtimes for the pinned
JavaScript, Python, Go and Ruby implementations that pass all original
consumer-held pages. Training uses the Apache-licensed compliance files
vendored by the JavaScript project, including authored syntax and execution
errors. Native semantic JSON comparison preserves the distinction between a
valid null result and a query error. Every invocation also reads fixture files,
preserves them, and writes a real status journal.

All 15 original Botocore and AWS CLI pages are held outside the training
shards. Their five exact query strings are excluded from compliance training.
Each retained closure reproduces the four Botocore paginator aggregates.
References open bounded lexer, parser, interpreter and function-runtime source
pages before writing the independent peer package and adapter.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/package_ports/jmespath_ports.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/package_ports/preflight.py --family jmespath
```

The registry, compliance counts and witnesses, held cases, and exact upstream
runtime and consumer notices are written under `runs/whole-package-ports/jmespath`.
