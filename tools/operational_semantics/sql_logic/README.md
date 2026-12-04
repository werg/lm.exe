# SQLite conformance continuations

This collection uses source-project-disjoint SQLite programs. Training comes from the public-domain SQLite Tcl conformance suite. Development comes from MIT-licensed DuckDB SQLLogicTest fixtures compatible with SQLite. The fixtures ran on SQLite 3.46.1 and SQLite 3.50.4 in separate, fresh Bubblewrap worlds. DuckDB is a source project in this collection. The runtime evidence covers one SQL dialect and two builds of SQLite.

The collector extracts literal upstream SQL and intact assertions. Tcl is parsed as text and its test bodies are never executed. Known runner-only directives are omitted. An unknown directive or nonliteral setup stops that file's extraction. A native candidate can include setup changes in the original order, a target write or query block, and a following upstream check. Unsupported engine features, nondeterministic functions, excessive work or output, incompatible expectations, and cross-engine disagreements are excluded. It caps repeated templates and groups from the same source file, and checks for exact SQL overlap across splits.

Both SQLite builds must independently satisfy the upstream assertions and agree on the typed query cells, column labels, row ordering, SQL errors, and transaction state. The answer includes writer and separate committed-reader snapshots before and after each target block, and the final world after the writer closes. Snapshots include schema objects, table column metadata and typed table contents. DuckDB's explicitly unordered comparisons are canonicalized as specified in the prompt. The source projects' authored assertions and the independent SQLite build checks serve separate roles.

The public shard has the Stage17 conversation contract and the strict `neural_interpreter_apply` JSON verifier. The development shard has answer-free prompts and a separate local oracle. The grader rejects changed row order, storage-class tags, schema, transaction state, or committed data. It treats JSON object ordering as insignificant.

```sh
.venv-tinker/bin/python tools/operational_semantics/sql_logic/collect.py
.venv-tinker/bin/python tools/operational_semantics/sql_logic/collect.py --grade candidate.json
```

The optional `--reference-library` takes a compatible native SQLite shared library. The default uses the available Nix SQLite 3.50.4 path. The collector records both exact engine source IDs, project pins, license hashes, and per-case lineage. In the default output directory, `dev-oracles.private.jsonl` contains the reference answers and remains local. The aggregate candidate file maps each dev case ID to its full observation object.

[SQLite upstream conformance source](https://github.com/sqlite/sqlite/tree/f3d536d37825302e31ed0eddd811c689f38f85a3/test) · [DuckDB upstream SQLLogicTest source](https://github.com/duckdb/duckdb/tree/6ddac802ffa9bcfbcc3f5f0d71de5dff9b0bc250/test/sql)

## Observed collection

The run selected 228 training programs from 79 SQLite conformance files and 180 held-out programs from 96 DuckDB conformance files. Across the 408 programs, 372 full answers were distinct, 124 changed the final committed state, and 31 included an observed open transaction. The pass included joins, subqueries, recursive CTEs, window functions, aggregates, ordered results, DDL, writes and rollback.

Candidate replay attempted 422 SQLite-source programs and 1,198 DuckDB-source programs. Candidate execution used 5,275,437,682 ns of process CPU in SQLite 3.46.1 and 5,298,031,473 ns in SQLite 3.50.4. The full collection took 92.924 s wall time. The most common native exclusions were 499 DuckDB-source setup assertion mismatches and 356 DuckDB-source target assertion mismatches. Another 143 otherwise eligible DuckDB-source programs exceeded the held-out cap. The receipt includes additional discovery, duplicate and template exclusions.

[Train shard](evidence/train.jsonl) · [Answer-free development shard](evidence/dev.jsonl) · [Native verification receipt](evidence/verification.json) · [SQLite notice](evidence/sqlite-LICENSE.txt) · [DuckDB notice](evidence/duckdb-LICENSE.txt)

The Stage17 renderer accepted all 228 training conversations under a 24,576-token limit. The largest used 6,904 tokens. The existing strict semantic verifier accepted every exact training answer and rejected each duplicate-key and changed-world control. The separate dev grader accepted all 180 independently replayed reference answers and rejected a candidate with one altered storage-class tag in the final committed database.

[Stage17 renderer and shared grader receipt](evidence/renderer.json)
