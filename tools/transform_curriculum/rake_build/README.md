# Rake serial build workflow translation

This course ports a serial Ruby Rake workload to a four-file Python implementation. The source workspace contains the pinned Rake runtime and a JSON adapter for task declarations, invocations, timestamp changes and reenables. The Python translation follows Rake's prerequisite lookup, argument inheritance, file rebuild decisions, invocation caching and dry runs. It launches real child processes for build actions and records their exit status and streams. [Pinned Rake source](https://github.com/ruby/rake/tree/d84f6ef7f3540a1d0e95fabe451ea3a16157791b)

Training fixtures adapt Rake's authored regression tests for cyclic and shared dependencies, namespaced tasks, failures, reenable, timestamp scheduling and subprocesses. The build-chain fixture runs the functional test's three file transformations as same-runtime subprocesses. The directory fixture exercises the upstream regression that a newer directory creation task must leave its dependent outputs alone. [Rake functional tests](https://github.com/ruby/rake/blob/d84f6ef7f3540a1d0e95fabe451ea3a16157791b/test/test_rake_functional.rb) · [Rake's authored fixture definitions](https://github.com/ruby/rake/blob/d84f6ef7f3540a1d0e95fabe451ea3a16157791b/test/support/rakefile_definitions.rb)

The held task exercises Racc's actual `srcs` build and its `lib/racc/parser-text.rb` file rule on the pinned parser and metadata modules. The generator independently runs the authored Ruby callback to establish the output bytes. The paired Python callback runs in a Python child. The three held fixtures check initial generation, skipping a current artifact and regenerating a stale artifact. The verifier compares semantic JSON, exit status, stderr and the complete final filesystem digest. [Pinned Racc Rakefile](https://github.com/ruby/racc/blob/f2e9dc6ccaa7d24e7cc569e6e81c6842b9a2ac21/Rakefile)

The course publishes a full translation task and a second task with the graph module removed. The incremental offline teacher views run a port with incorrect directory timestamps, observe the failed semantic check through `repo.run_test`, repair the implementation and submit it through the ordinary repo environment. The full translation also has a verified one-shot view.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/rake_build/course.py
```

The train registry is generated at `runs/rake-build/release/registry.json` and the held development row at `runs/rake-build/dev.private.jsonl`. [Native receipt](observed.json)
