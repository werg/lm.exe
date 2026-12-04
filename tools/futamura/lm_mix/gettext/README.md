# Jed plural-form specialization

The replay lambda-lifts the pinned Jed interpreter and retains each case of its AST dispatch. Jed parses each pinned catalog's Plural-Forms header before specialization. F1 runs the mixer on the lifted interpreter with the AST fixed. F2 specializes the mixer to the interpreter and runs that compiler. F3 runs the frozen compiler generator on the interpreter and runs the generated compiler. The count remains the sole residual parameter.

The replay compiles each unmodified upstream .po with GNU msgfmt and calls libintl dngettext on a translated plural message whose forms are distinct. It checks both the exact numeric index and the exact translated text for 207 counts per catalog. Each of the 10 catalogs produced identical residual bytes across all three routes. The two compiler routes also produced identical bytes. On 204 private counts per catalog, a different catalog's residual from the same split failed each of the 10 substitution controls.

The Stage17 course has five Django train tasks with verified teacher trajectories and four Git tasks in whole-project-held development. The constant Git catalog passed native replay and was excluded from the dynamic course. All five teacher trajectories include reads of the lifted interpreter and the fixed Plural-Forms input. The largest rendered Stage17 trajectory was 8,848 tokens. The catalog paths and attribution come from the upstream .po files. The published course notices cover its training inputs, including the Jed source header, the Django license and the Django catalog attribution excerpts.

## Reproduce

From the repository root, use the pinned interpreter-encoder source cache at `runs/interpreter-encoder/upstream-cache` and its `public.jsonl` and `blind.jsonl`. Those catalog selections can be rebuilt using [the corpus tool](../../../interpreter_encoder/corpus.py) with the pinned Django and Git source trees and GNU msgfmt. The replay uses the cached msgfmt and its libraries, an installed en_US.UTF-8 locale, Node with the repository dependencies, and bubblewrap.

```sh
node tools/futamura/lm_mix/gettext/replay.mjs
.venv-tinker/bin/python tools/futamura/lm_mix/gettext/course.py
```

The `runs/lm-mix-gettext` directory receives the native `report.json`, projection artifacts, `course.json`, training and development shards, and a `registry.json` fragment. The full native report and development shard remain local to the evaluator.
