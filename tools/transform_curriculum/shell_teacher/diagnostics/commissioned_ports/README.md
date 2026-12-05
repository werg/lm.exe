# Commissioned ordinary-shell package ports

Three empty-target tasks reproduce the behavior of pinned JavaScript runtime
packages in independent, standard-library Python implementations. The shell
recordings retain bounded source reads, the original commands, content-addressed
target snapshots and native public feedback after every write. Earlier target
snapshots show work in progress. The released teaching rows replay through the
repository editor and publish the exact sealed artifacts.

| Source package | Qualified scope | Public operations | Concealed operations | Held operations |
| --- | --- | ---: | ---: | ---: |
| [strip-json-comments](https://github.com/sindresorhus/strip-json-comments/tree/fb80504e71684a1e61eafc619edd8ba357c05470) | Comment stripping, UTF-16 offset preservation and optional trailing comma removal | 21 | 229 | 13 |
| [ini](https://github.com/npm/ini/tree/3c96c74fd42584bd655e17a4e63e2ef0a3b406ee) | Parsing and encoding, escaping, sections, duplicate keys and formatting options | 3 | 19 | 10 |
| [mkdirp](https://github.com/isaacs/node-mkdirp/tree/b694079b54a0a59ef150c54b29c7c24e90d642f5) | POSIX CLI directory creation, modes, output and argument handling | 2 | 4 | 7 |

The public and concealed panels use original upstream cases. The native
JavaScript adapters produce the reference result arrays. The evaluator compares
JSON values semantically and fingerprints the complete final fixture tree.
The mkdirp task compares the original CLI's process streams and actual directory
tree, including the permissions. Its scope is the POSIX CLI and the reusable
directory-creation operation that CLI requires. The JavaScript callback and
injected-filesystem interfaces are outside this scope.

Held checks include complete [VS Code configuration files](https://github.com/microsoft/vscode/tree/bf9252a2fb45be6893dd8870c0bf37e2e1766d61)
and the [PHP development and production configurations](https://github.com/php/php-src/tree/b437f2b32eb364c9496d24abcc734272e5c9c980)
as external inputs to the pinned source packages. The mkdirp held panel
also adapts directory names and pre-existing state from its upstream library
suite. The verifier checks the dependencies of each sealed target by removing
each Python module in turn. The original source notices are copied byte for
byte into each target. [Qualification receipt](observed.json)

The strip-json-comments extraction executed the original Node test assertions.
The INI extractor records the operations of the upstream Tap suites through a
minimal collector and separately measures each result with the native library.
Its Tap assertions do not run in that extraction. Public and concealed refer to
the mounted fixture packets and verifier responses. The upstream test files
remain publicly available.

Run the portable replay from the repository root with the Inkling tokenizer
cached and the native sandbox and interpreters available.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/commissioned_ports/release.py
```

The replay writes the training shard, package notices and portfolio registry
fragment under `runs/stage5-commissioned-ports`. Shell and grading archives
in this directory provide the frozen inputs to the replay. Use `prepare.py`
and `held.py` to rebuild the grading panels from the pinned upstream sources.
