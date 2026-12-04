# Encoding a reusable host-language interpreter

This cohort uses the pinned Hakerh400/esolangs collection. Each admitted target is the upstream JavaScript package implementing a language. Its normal Stage17 repository task supplies the package ABI, authored examples, grammar material where available, and a browsable shared runtime. The student writes the missing files to disk. The grader runs the submitted package on additional upstream guest programs.

The shared starter archive contains the common parser and encoding libraries, npm dependencies and their notices. The source language packages, example programs and upstream test answers are absent. A per-task registry names the selected language. Only the submitted package's files can be edited. The learner can inspect shared helper source through repository navigation. The same starter archive is stored once in the portable course.

Native capture executes the upstream test vectors twice in separate namespaces, reversing their order. Output bytes must agree with the authored expectation both times. Training requires separate public and concealed guest source. A second check reconstructs the target from its submitted files through the normal training environment and executes both sets of cases. The conditional Apply rows supply the installed package's source and the actual guest with input. Standalone Apply prompts refer to the named shared upstream APIs. The interactive task supplies their full implementation.

The native sweep witnessed 52 language labels and 212 native cases from **one implementation collection**. Twenty-eight packages supply training tasks and seven supply language-disjoint development tasks. These share the upstream runtime and fixture project. Thirty substitutions of a different genuine interpreter package produced a reproducibly different output on the same guest and input. Only substitutions that produced bytes in both arms count. See the [native receipts and controls](observed.json).

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/breadth/native_host_packages/native.py
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/breadth/native_host_packages/course.py
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/breadth/native_host_packages/controls.py
PYTHONPATH=training .venv-tinker/bin/python tools/polyglot_farm/breadth/native_host_packages/release.py
```

The first command fetches the exact upstream revision and installs locked npm dependencies with lifecycle scripts disabled. The release includes 28 interactive interpreter writes, 28 supervised Encode examples and 91 Apply examples in the training split. Held packages and substitution outputs stay in the development evidence.
