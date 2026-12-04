# Pinned upstream polyglot execution farm

The farm runs reviewed upstream suites against source trees pinned by Git commit. Each case names its native command, source license notice, and output checks in `cases.json`. Some suites also require specific filesystem changes or syscall observations. The package inventory is a starting point for adding more cases.

## Replay

Run from the repository root with Python 3.12+, Git, Bubblewrap, strace, and the selected case's native toolchain. Each source commit is cached locally after the first fetch. Network access is required for the initial fetch. During the run each suite has its own writable source tree, home and temporary directories, and a private network namespace with loopback. Git exports the pinned commit tree, including upstream tests marked `export-ignore`.

```sh
python3 tools/polyglot_farm/farm.py --case luaunit --case tcllib-json
python3 tools/polyglot_farm/farm.py --case sql-sqlean --tool-dir /path/to/sqlite
python3 -m unittest discover -s tools/polyglot_farm -v
```

Omit `--case` to select the entire registry. Use `--jobs 1` for memory-intensive builds. Repeat `--tool-dir` to mount the roots of additional prebuilt toolchains read-only. The runner prepends each toolchain's `bin/` directory, or the root itself, to PATH. For Java Hamcrest, include the directory containing `junit4.jar`. Use `--out` and `--cache` to override the ignored paths under `runs/`. The Nix store can supply SQLite, gfortran, Dune, Nim, Erlang/Elixir, Emacs, and other toolchains without installing them globally.

Each case writes a result JSON file and a raw strace log. The JSON file records the source revision, hash of the license notice, executable paths and hashes, output, exit status, syscall counts, and changes to regular files and symlinks in the source tree. Results are saved independently, so interruption preserves completed cases. A matching verified result is reused across calls with the same case, runner and tool directory inputs. Remove an individual result JSON to force a fresh run. The aggregate manifest covers the cases selected on that invocation.

The verdict combines upstream assertions, checked CLI output, and any case-specific filesystem or syscall requirements. For example, gorilla/mux exercises real loopback listeners and clients, and Sqlean's upstream SQL suites check return values, touch native files and databases, and remove temporary state. Syscall tracing captures calls and arguments selected by strace's file, process and network groups. It provides limited evidence about file content, HTTP bodies, and process-local state. The farm's outputs are suite observations. Building evaluation or training trajectories from them still requires per-task semantic oracles and a leakage audit.

## Package leads

`inventory.json` contains 400 deduplicated upstream leads across eight Nixpkgs package ecosystems. Each lead links to its package metadata at a pinned Nixpkgs revision and records the homepage, version, and SPDX identifiers. Ecosystems reflect package-set membership. Multiple packages in an ecosystem can use the same language, and mixed-language sets such as Vim plugins can contain more than one language.

```sh
python3 tools/polyglot_farm/inventory.py
```

The optional `--nixpkgs` argument accepts the local checkout of the recorded Nixpkgs tarball. Promote a lead into `cases.json` only after identifying the implementation language, pinning an upstream source revision, reviewing the license notice and native command, and replaying the chosen upstream workload. The frozen AlienLangBench languages are excluded from the execution registry.
