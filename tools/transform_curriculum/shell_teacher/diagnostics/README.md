# Mustache notice-only replay

The three Mustache worktrees in the eight-task shell teacher batch failed the
same source notice check. The replay verifies the archived campaign manifest,
teacher results, final target snapshots, and protected source snapshots, then
reproduces each original public rejection. It copies `src://LICENSE` byte for
byte to `dst://source-notices/LICENSE` in a temporary directory and reruns the
same public grader.

From the repository root, with the archived campaign under
`runs/shell-teacher-campaign-final` and the Tinker environment installed:

```bash
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/mustache_notices.py
```

[Recorded replay](mustache-notices-observed.json)

| Port | Archived components | Failure after copying notice |
| --- | --- | --- |
| Hogan.js to Chevron | `modules/hogan.py` | Required CLI `main.py` missing |
| Mustache Ruby to Hogan.js | `modules/parser.mjs` | Required CLI `main.mjs` missing |
| Mustache.js to Mustache Ruby | `main.rb` imports `lib/mustache.rb` | Wrong final file contents at `generated/1/result`, the official delimiter fixture `specs/delimiters.json/Pair Behavior` |

Zero of three notice-only replays passed public grading. The replay did not
run concealed cases, export training examples, or edit the archive.
