# PathSpec to shared IR

The course translates PathSpec's portable string-pattern and filesystem matching runtime into executable `lm.pseudo/1`. Its 12 target modules follow the actual Python paths for package dispatch, PathSpec and GitIgnoreSpec construction, pattern search, path normalization and traversal, backend preparation and selection, both simple backends, and the shared, basic and Git-compatible glob grammars. The source workspace includes the complete upstream Python tree. The JSON boundary selects the simple backend and covers plain string patterns and regular files. [Pinned PathSpec runtime](https://github.com/cpburnz/python-pathspec/tree/a7c783059e9bfaf89cc10583c205762fb44c6bf2)

The authored panels check strict filename endings, bracket and POSIX character classes, original path order, pattern indices, whitespace in streamed policy files, and reinclusion beneath excluded directories. Two held panels read Black's real `.gitignore` policies, traverse its pinned upstream test trees and reproduce the authored included Python file lists. The Python oracle and the shared IR run in fresh worlds and must agree on every semantic result and the final filesystem. [PathSpec tests](https://github.com/cpburnz/python-pathspec/tree/a7c783059e9bfaf89cc10583c205762fb44c6bf2/tests) · [Black's held tests](https://github.com/psf/black/blob/8a737e727ac5ab2f1d4cf5876720ed276dc8dc4b/tests/test_black.py)

All 12 modules appear in the traced call graph. Omitting each module independently fails verification. A separate runnable control that disables strict ancestor lookup also fails. The course publishes bounded repository windows, two encoder windows targeting disjoint groups of complete modules, and Apply views sharing the published package and native public observations. The encoder targets reassemble the exact IR module map, and the bounded repository edits reproduce the published bytes. The local trainer formatter checks every supervised action and its loss weight. The held cases use a separate development artifact. [Qualification receipt](observed.json)

```sh
.venv-tinker/bin/python tools/universal_ir/python_pathspec/course.py
```

The train registry is generated at `runs/pathspec-ir/windowed/registry-entries.json` and the private held row at `runs/pathspec-ir/windowed/dev.private.jsonl`.
