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

## Duration parsing and formatting in Go

A fourth ordinary-shell teacher port implements [vercel/ms 2.1.3](https://github.com/vercel/ms/tree/1c6264b795492e8fdecbc82cb8802fcfbfc08d26)
in standard-library Go. The two shell writes first produce a runnable parser,
then implement both formatting modes. The sealed artifact passes 8 public,
71 concealed and 11 separately held input operations. The held inputs include
two original string `maxAge` values from [pillarjs/send](https://github.com/pillarjs/send/tree/4d246b3429f3ea44bb3a3193ef30d4497400f8ef)
and nine upstream README examples. The replay runs those values through the
pinned source and port's duration contract.

The parse-only checkpoint passes both parsing batches, covering 31 authored
operations. The native public formatting failure ends the prefix. This
trajectory has no final submission or artifact claim in its row. Its optional
registry has structural evidence and records the exact native scope of the
checkpoint. [Duration qualification receipt](ms-observed.json)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/commissioned_ports/ms_port.py replay
```

The replay writes the complete row and its registry in
`runs/stage5-commissioned-ms`, alongside `prefix.jsonl` and its separate
registry. Registry activation can select either evidence scope.

### Held HTTP consumer

The published Go duration port also runs under the actual pinned `pillarjs/send` server. The collector builds the sealed three-file Go artifact, injects it at the server's existing `ms` dependency, and issues six upstream requests to `/name.txt` over a loopback socket. It compares status, all response headers and exact body against the original JavaScript duration implementation. The fixture tree is identical before and after each run. Three requests call the duration parser. A zero-duration substitute fails all three, including the immutable directive and one-year cap. The server disables its clock-derived Date header uniformly for these comparisons.

These are separately held integration observations. The `send` source revision, target tree, package-integrity lock, original requests, responses and control failures are in [the consumer receipt](send_consumer/observed.json). After replaying the ms collection, run `.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/commissioned_ports/send_consumer/collect.py` from the repository root.

## Filesystem removal and HTTP field parsers

Three additional empty-target shell tasks produce independent Python ports.
They use two recorded writes per task and replay the sealed multi-file artifacts
through the repository editor.

| Source package | Qualified scope | Public | Concealed | Held |
| --- | --- | ---: | ---: | ---: |
| [rimraf](https://github.com/isaacs/rimraf/tree/8c10fb8d685d5cc35708e0ffc4dac9ec5dd5b444) | POSIX literal recursive CLI with absent paths, glob-like filenames and preserved siblings | 2 worlds | 2 worlds | 4 worlds |
| [content-type](https://github.com/jshttp/content-type/tree/6115a4064e4dfd9845241c3f89c233ee2423deeb) | Header parsing and formatting, quoted values, request and response adapters, and exact diagnostics | 2 calls | 42 calls | 9 calls |
| [range-parser](https://github.com/jshttp/range-parser/tree/0f56ff8d4b579599f9f225f0a19f4ef1628c585f) | Inclusive bounds, clipping, suffix and open ranges, merge order, and malformed or unsatisfiable fields | 3 calls | 15 calls | 15 calls |

The rimraf fixture captures the real final filesystem. A second native check
replays removal of a valid link, a dangling link and a repeated operand.
It checks that the original regular file and its sibling survive. Glob
expansion and Windows fallbacks are outside the literal POSIX profile.

The HTTP adapters compare the returned JSON values and preserve exact formatted
field strings and error messages. The Content-Type adapter uses Node's
`IncomingMessage` and `ServerResponse`. Held inputs use original
[body-parser headers](https://github.com/expressjs/body-parser/tree/ce0ae132c13fc9d38ee19e4abaa41575408ba3fa)
and [send Range fields paired with the original fixture sizes](https://github.com/pillarjs/send/tree/4d246b3429f3ea44bb3a3193ef30d4497400f8ef).
Those caller fixtures exercise the parsed header contract. The original HTTP
servers are outside this replay. [Qualification receipt](extension-observed.json)

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/commissioned_ports/extension.py replay
```

The replay writes the three training rows and their registry under
`runs/stage5-commissioned-extensions`.
