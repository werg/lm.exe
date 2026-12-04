# Re-executed operator cohort from Waves 32, 35, 36 and 37

The cohort reuses pinned training workloads for state machines, SQLite
analytics and audit logs, parsers and interpreters, codecs, geometry and
persistent stores. The builder checks source repository and commit against
the locally available frozen evaluation JSONL inputs before execution.

```bash
.venv-tinker/bin/python tools/train-operator-reuse.py --output runs/operator-reuse
```

The builder uses Linux bubblewrap, Python 3 and a static GCC toolchain. It
restores the source files and runtime inputs from existing train prompts and
runs an allowlisted invocation in a fresh sandbox. It compares stdout as
semantic JSON to the corpus oracle. Independently, it compiles Python to
CPython bytecode or emits GCC `-O2` assembly, assembles and links that assembly,
and runs the result in a separate sandbox without the original source.
Compiled execution must match the reference JSON, exit status, stderr and
complete final filesystem snapshot. SQLite files and the other persisted
effects are present in that snapshot.

Each qualified row has another executed case from the same pinned lineage
whose JSON output the comparator rejects if substituted. Effectful cases
also show that the unchanged initial filesystem snapshot fails the final
state comparison. The skipped rows and their diagnostics are retained in the
manifest. Per-operator counts describe the actual reruns, and the same
source case can qualify for both execution and compilation.

The output directory contains:

- `manifest.json` with the evaluated split inputs, native and compiled observations, lineage and operator counts, toolchain versions, controls and excluded cases.
- `artifacts/` with the executable, assembly or bytecode, associated digests and each case's execution receipt.
- `train.jsonl` with reverified source-to-execution supervision. The compilation results are executable evidence available through the manifest.

This cohort uses existing training lineages. Fresh evaluation remains with
the separate held-out lineages.
