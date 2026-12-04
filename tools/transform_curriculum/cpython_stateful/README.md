# CPython stateful workload translations

These two exercises supply pinned CPython 3.13 modules and their Python JSON adapters. The references are independent three-file Node.js ports that use native filesystem calls. [Pinned CPython source](https://github.com/python/cpython/tree/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7)

| Workload | Behavior graded |
| --- | --- |
| `fileinput` | Read across multiple files and stdin, preserve binary bytes, normalize text newlines, retain line status after skips and EOF, rewrite files in place, remove or retain backup paths, and preserve permissions |
| `filecmp` | Compare native stat signatures and file bytes, clear cached comparisons, group missing paths, filter directory entries, and emit the Python-format single-directory and recursive reports |

Fixture commands come from the upstream regression tests. The held inputs also exercise `compileall -i` file-list and stdin handling and byte comparisons over real `unittest` and `_strptime` files from two pinned CPython releases. The source and port run against separate fixture trees. The verifier checks semantic JSON, exit status, stderr and the complete final filesystem digest. The generator reconstructs the expected world independently from the authored fixture outcomes. [FileInput tests](https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Lib/test/test_fileinput.py) · [FileCmp tests](https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Lib/test/test_filecmp.py) · [Compileall tests](https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Lib/test/test_compileall.py) · [Pinned 3.12 source](https://github.com/python/cpython/tree/0fb18b02c8ad56299d6a2910be0bab8ad601ef24)

Each workload has one full translation task and a second task with the core target module removed. The incremental offline teacher views run a deliberately incomplete implementation, receive a semantic mismatch in the normal repo environment, repair it and resubmit. The full tasks also have successful one-shot teacher views. The local development rows exercise held fixtures, with independent checks that suppressing a binary rewrite or omitting recursive reports fails on the corresponding holdout.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/cpython_stateful/course.py
```

The train registry is generated at `runs/cpython-stateful/release/registry.json`, with held development rows at `runs/cpython-stateful/dev.private.jsonl`. [Native receipt](observed.json)
