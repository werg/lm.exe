# Port a file-backed SQLite application

The upstream Python application exports tables to NDJSON and metadata files, converts those files to JSON objects, and loads tables back into SQLite. The course ports the three operations to Node's native SQLite API. The source oracle runs the actual pinned sqlite-diffable and sqlite-utils code. The capture uses database files checked into seven upstream projects. Inputs for load and objects come from the upstream application's own dump output.

The shell teacher wrote five required JavaScript modules. Its first submission left shared-memory and WAL files after reading WAL-mode databases. One failing training case became a public example for a second session. The transcript records that public failure, the file edit and a successful public retry. Each rendered trajectory reconstructs the sealed tree. That tree passed 46 training worlds and all eight cases from two additional fixture projects, RSQLite and node-sqlite3. Dropping each JavaScript module independently failed its control. These figures measure transfers across input databases for one application.

The native grader compares process streams, file names, modes and file bytes. Cases which create or replace a database reopen a private copy through a separate SQLite connection. They compare schema objects, typed values, observable row identifiers and persistent database properties. The test corpus includes already-existing tables, replacement, exclusion, binary values, real numbers, mixed column types and write-ahead logging. Supported commands and options are recorded in the task prompt.

Run the following from the repository root with the repository's Python environment, Node and Bubblewrap. The collector caches pinned observations and records individual failures. The release step restores the archived teacher, verifies its source and target trees, reruns the held databases, and builds three incremental module tasks alongside the whole-project task.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/sqlite_diffable/collect.py
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/sqlite_diffable/release.py
```

[Verification receipt](observed.json) · [Database fixture pins](fixtures.json)
