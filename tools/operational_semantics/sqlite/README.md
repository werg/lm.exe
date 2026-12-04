# SQLite stateful semantic Apply

The public side replays the pinned SQLite 3.46.1 savepoint and trigger
conformance tests. It checks the original Tcl expected values and records
native writer and separate committed-reader snapshots. The blind side
captures the actual SQLite calls emitted by pinned SQLite-utils and
Peewee tests. It runs their original assertions against a file-backed
database and replays the captured operations independently on a fresh
database. The application driver mode remains part of each wire contract.

The panel covers nested savepoint rollback and release, outer rollback
after release, trigger updates during a script inside an outer transaction,
and a rollback trigger that destroys nested savepoints. Each case checks
intermediate transaction state, the writer's rows, the independent reader's
visible rows, visible trigger names and the symbolic SQLite error. Every
case rejects a native mutation and a stale intermediate forecast with
the correct final checkpoint.

Run from the repository root with Bubblewrap, Git and SQLite-enabled
CPython. The build downloads immutable upstream commits into its own cache
and records the actual SQLite source ID and source licenses.

```bash
uv pip install --target runs/operational-sqlite/vendor --python .venv-tinker/bin/python \
  -r tools/operational_semantics/sqlite/requirements.txt
.venv-tinker/bin/python tools/operational_semantics/sqlite/build.py
.venv-tinker/bin/python tools/operational_semantics/sqlite/sample.py
```

The sampling command uses the configured Tinker credential and a passing
Tier3C canary. Add `--check` to validate the sealed prompts and native receipts
without sampling. Input-only blind JSONL, private receipts, model samples
and the generated report stay in the local evaluation directory. This is
direct semantic forecasting over real SQL calls. It does not generate a
translated implementation.

## Measured result

The native panel qualified two public and six blind programs. The native
receipts hold 34 public and 71 blind checkpoints. The two sides use distinct
upstream repositories.

The gated Tier3C direct check passed one of four blind tasks and matched
7 of 45 checkpoints by semantic state. On the passing task it identified
the seven checkpoints by their unique exact SQL statement text. The strict
integer-index score was zero of four. The other three samples reached the
8,192-token limit without a complete JSON answer. Sampling used 3,862 prompt
tokens and 28,743 completion tokens across the four cases. Full results are
in `runs/operational-sqlite/model-report.json`.
