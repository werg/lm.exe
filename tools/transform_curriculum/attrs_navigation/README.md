# Native attrs repository navigation and repair

This Stage 5 task opens the full 134-file attrs tree at the parent of the
upstream generator-setter change. The reference trajectory uses the normal
repository tools to list the package, locate the generated setter, read
both implementation modules, apply the upstream edits, run the public tests,
and submit. The task exercises repository repair in Python. [Starting revision](https://github.com/python-attrs/attrs/tree/d3a98cf05ab15769003dcca3eae91cdd6504b83b) · [Upstream implementation and tests](https://github.com/python-attrs/attrs/commit/4b5b295bb815bf845fa3570bf63781a88212db40)

The public and held graders compile 19 package modules and run original
upstream test methods using native pytest in separate Bubblewrap processes.
The fixtures load 11 attrs modules from the checkout. The upstream patch
matches both changed files byte-for-byte and passes 3 public and 6 held
checks. A partial fix that skips the post-yield code passes all 3 public
checks and fails 3 held checks. The unmodified parent passes one public
check and zero held checks.

Run with Git, Bubblewrap, the repository Python environment, and pytest
installed for the system Python used inside the sandbox.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/attrs_navigation/course.py
```

[Registry fragment](../../../runs/inkling-v17-stage5-attrs-navigation/registry.json) · [Native verification receipt](../../../runs/inkling-v17-stage5-attrs-navigation/report.json)
