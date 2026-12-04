# Python dotenv file and environment translation

The task supplies the complete Python runtime closure for six operations from
python-dotenv 1.1.1. A batch driver calls the upstream parser, stream-based
value resolution, file reads, sets, unsets and environment loading. Its target
is a standalone three-file Node.js implementation written from the Python
source. The Click frontend and IPython extension are outside this workload.
[Upstream source](https://github.com/theskumar/python-dotenv/tree/16e660d384b942b11879b44500afbbe021650448)

The inputs come from the upstream parser, library and CLI tests. The verifier
checks the semantic JSON returns, exact stderr and exit status, and final file
bytes and modes. Parsing preserves original spans, source line numbers,
errors and line endings. Mutation cases cover quoting, export declarations,
missing files, replacement of existing lines, appending after a missing final
newline and Latin-1. Loading exercises precedence between pre-existing process
variables and the file. The driver reports the actual process environment
after each load.

The curriculum includes a translation from an empty target and two smaller
tasks with the parser or file-handling module removed. The references submit
through the ordinary repository environment, using full-source one-shot and
incremental writing for the empty target. Two separate held workloads use
Flask's real test configuration files and its authored assertions. Reversing
the two file loads changes the final value of `FOO` and fails the held
comparison. [Native receipt](observed.json) · [Flask tests](https://github.com/pallets/flask/blob/49943b5a94413a530761350f04e896f76e8d620e/tests/test_cli.py)

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/dotenv_port/course.py
```

The train registry is written to `runs/dotenv-workload/release/registry.json`.
The two consumer verifiers are grouped in a project-held development row under
`runs/dotenv-workload/dev.private.jsonl`.
